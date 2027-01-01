"""Semantic resume search over a local Chroma index (M2).

We embed `profile_text`, not the raw resume: MiniLM only reads ~256 tokens.
"""

from __future__ import annotations

import json
import logging
import threading

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.tools import BaseTool, ToolException, tool

from matcher.config import Settings, get_settings
from matcher.loaders import text_hash
from matcher.profiles import profile_text
from matcher.schemas import CandidateMatch, CandidateProfile, canonical_skill

log = logging.getLogger(__name__)

COLLECTION = "resumes"
_MIN_QUERY, _MAX_QUERY = 2, 500


class SearchError(ValueError):
    """A search request was refused (bad query or arguments)."""


class ResumeIndex:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            COLLECTION,
            embedding_function=DefaultEmbeddingFunction(),
            configuration={"hnsw": {"space": "cosine"}},
        )
        self._lock = threading.Lock()

    def count(self) -> int:
        return self._collection.count()

    def sync(self, profiles: dict[str, CandidateProfile]) -> dict[str, int]:
        """Make the index match `profiles`: embed new or changed ones, drop the rest."""
        with self._lock:
            existing = self._collection.get(include=["metadatas"])
            current = {
                cid: (meta or {}).get("sha")
                for cid, meta in zip(existing["ids"], existing["metadatas"], strict=True)
            }
            docs = {cid: profile_text(p) for cid, p in profiles.items()}
            changed = [cid for cid, doc in docs.items() if current.get(cid) != text_hash(doc)]
            stale = [cid for cid in current if cid not in profiles]

            if changed:
                self._collection.upsert(
                    ids=changed,
                    documents=[docs[cid] for cid in changed],
                    metadatas=[_metadata(profiles[cid], docs[cid]) for cid in changed],
                )
            if stale:
                self._collection.delete(ids=stale)

        stats = {
            "upserted": len(changed),
            "deleted": len(stale),
            "unchanged": len(docs) - len(changed),
        }
        log.info("index_synced %s", " ".join(f"{k}={v}" for k, v in stats.items()))
        return stats

    def search(
        self,
        query: str,
        k: int = 10,
        *,
        min_years: float | None = None,
        skills: list[str] | None = None,
    ) -> list[CandidateMatch]:
        query = (query or "").strip()
        if not _MIN_QUERY <= len(query) <= _MAX_QUERY:
            raise SearchError(f"query must be {_MIN_QUERY}-{_MAX_QUERY} characters")
        if not 1 <= k <= self.settings.search_max_results:
            raise SearchError(f"k must be between 1 and {self.settings.search_max_results}")
        if min_years is not None and not 0 <= min_years <= 50:
            raise SearchError("min_years must be between 0 and 50")
        wanted = {canonical_skill(s) for s in skills or [] if s.strip()}

        total = self.count()
        if total == 0:
            return []
        where = {"total_years": {"$gte": float(min_years)}} if min_years else None
        # Chroma can't do "contains all of" on a string field, so skill filtering happens
        # here; over-fetch everything in that case (cheap at this corpus size).
        n = total if wanted else min(k, total)
        result = self._collection.query(
            query_texts=[query], n_results=n, where=where, include=["metadatas", "distances"]
        )

        matches = []
        for cid, meta, dist in zip(
            result["ids"][0], result["metadatas"][0], result["distances"][0], strict=True
        ):
            if wanted and not wanted <= set(meta["skills"].strip("|").split("|")):
                continue
            matches.append(
                CandidateMatch(candidate_id=cid, semantic_similarity=min(max(1 - dist, 0), 1))
            )
            if len(matches) == k:
                break
        log.info("rag_search k=%d returned=%d filtered=%s", k, len(matches), bool(where or wanted))
        return matches

    def similarities(self, query: str) -> dict[str, float]:
        """Similarity for every indexed resume, so ranking never treats "not in top k" as 0."""
        query = (query or "").strip()
        if not _MIN_QUERY <= len(query) <= _MAX_QUERY:
            raise SearchError(f"query must be {_MIN_QUERY}-{_MAX_QUERY} characters")
        total = self.count()
        if total == 0:
            return {}
        result = self._collection.query(query_texts=[query], n_results=total, include=["distances"])
        return {
            cid: min(max(1 - dist, 0), 1)
            for cid, dist in zip(result["ids"][0], result["distances"][0], strict=True)
        }


def _metadata(p: CandidateProfile, doc: str) -> dict:
    return {
        "total_years": float(p.total_years_experience),
        "skills": "|" + "|".join(p.skills) + "|",
        "sha": text_hash(doc),
    }


def make_rag_tools(index: ResumeIndex) -> list[BaseTool]:
    @tool
    def search_resumes(
        query: str,
        k: int = 10,
        min_years: float | None = None,
        required_skills: list[str] | None = None,
    ) -> str:
        """Semantic search over all resumes, e.g. "senior React frontend engineer".

        Optional filters: min_years (total experience) and required_skills (every one must
        be on the candidate's profile). Returns JSON with candidate_id and similarity (0-1),
        best match first.
        """
        try:
            matches = index.search(query, k, min_years=min_years, skills=required_skills)
        except SearchError as exc:
            raise ToolException(str(exc)) from exc
        return json.dumps(
            [
                {"candidate_id": m.candidate_id, "similarity": round(m.semantic_similarity, 3)}
                for m in matches
            ]
        )

    search_resumes.handle_tool_error = True
    return [search_resumes]
