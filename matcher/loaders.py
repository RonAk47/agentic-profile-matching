"""Turn resume and JD files (pdf, docx, md, txt) into clean, redacted text."""

from __future__ import annotations

import hashlib
import logging
import re
import string
import unicodedata
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import docx
import pypdf
from docx.table import Table
from docx.text.paragraph import Paragraph

from matcher.config import StorageSettings, get_settings

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = frozenset({".pdf", ".docx", ".md", ".txt"})


class LoaderError(Exception):
    pass


class UnsupportedFormatError(LoaderError):
    pass


class FileTooLargeError(LoaderError):
    pass


class CorruptFileError(LoaderError):
    pass


class EmptyDocumentError(LoaderError):
    pass


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    doc_id: str  # derived from the file name, see `doc_id_for`
    fmt: str  # "pdf" | "docx" | "md" | "txt"
    text: str  # normalised and (by default) redacted
    quality: float  # 0..1, see `text_quality`
    low_quality: bool
    warnings: tuple[str, ...] = ()


_ID_UNSAFE = re.compile(r"[^a-z0-9]+")


def doc_id_for(path: Path) -> str:
    """ "Jane Doe-CV.pdf" -> "jane_doe_cv"; "" if nothing usable is left."""
    return _ID_UNSAFE.sub("_", path.stem.lower()).strip("_")[:64].rstrip("_")


# C0 controls except \t \n, plus DEL. \r is handled separately.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Zero-width and bidi-override characters: invisible, and used to hide injected text.
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """NFKC, drop control/invisible characters, collapse runs of spaces and blank lines."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub(" ", text)
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


_WORD_SHAPE = re.compile(r"[a-z]+|[A-Z][a-z]+|[A-Z]+")
_STRIP = string.punctuation + "•–—‘’“”"  # noqa: RUF001 - typographic quotes are intended


def text_quality(text: str) -> float:
    """Share of alphabetic tokens that look like ordinary words (lower, Title or UPPER case).

    Clean resumes score 0.8-0.97; PDFs with broken font maps produce tokens such as
    "6EERMATAJIJAbAI4ECHNOLOgICAL" and score near 0.1. Returns 0.0 for no words.
    """
    words = [t.strip(_STRIP) for t in text.split()]
    words = [w for w in words if any(c.isalpha() for c in w)]
    if not words:
        return 0.0
    ok = sum(1 for w in words if len(w) <= 20 and _WORD_SHAPE.fullmatch(w))
    return ok / len(words)


# Bounded quantifiers keep matching linear on adversarial input.
_URL = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']{1,2000}"
    r"|\b(?:linkedin\.com|github\.com|gitlab\.com)/[^\s<>\"']{1,200}",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,8}")
_PHONE_CANDIDATE = re.compile(r"(?<![\w+])\+?\(?\d[\d \t().-]{5,22}\d(?![\w])")
_LOCAL_PHONE = re.compile(r"\d{3}[-.]\d{4}")  # 456-7890: area code split off by layout


def _phone_or_keep(match: re.Match[str]) -> str:
    s = match.group(0)
    digits = sum(c.isdigit() for c in s)
    # 10-15 digits is a full phone number; "+" marks an international number even when
    # short (e.g. +1-555-0142). Year ranges like "2019 - 2021" have 8 digits and no "+".
    if 10 <= digits <= 15 or (s.startswith("+") and digits >= 7) or _LOCAL_PHONE.fullmatch(s):
        return "[PHONE]"
    return s


def redact_contacts(text: str) -> str:
    """Replace emails, URLs and phone numbers. Names are kept."""
    text = _URL.sub("[URL]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    return _PHONE_CANDIDATE.sub(_phone_or_keep, text)


def wrap_untrusted(kind: str, doc_id: str, text: str) -> str:
    """Wrap untrusted text in `<kind id="...">` tags for prompts (D9).

    Any `<kind` or `</kind` already inside the text is escaped, so a document cannot
    close its own block and smuggle instructions outside it.
    """
    if not re.fullmatch(r"[a-z_]{1,32}", kind):
        raise ValueError(f"invalid tag name {kind!r}")
    if not re.fullmatch(r"[a-z0-9_]{1,64}", doc_id):
        raise ValueError(f"invalid document id {doc_id!r}")
    safe = re.sub(rf"<(\s*/?\s*{kind})", r"&lt;\1", text, flags=re.IGNORECASE)
    return f'<{kind} id="{doc_id}">\n{safe}\n</{kind}>'


def unwrap_untrusted(kind: str, wrapped: str) -> str:
    """Undo wrap_untrusted, also dropping any header line before the opening tag."""
    match = re.search(rf'<{kind} id="[a-z0-9_]{{1,64}}">\n(.*)\n</{kind}>\Z', wrapped, re.DOTALL)
    if match is None:
        raise ValueError(f"not a wrapped {kind}")
    return re.sub(rf"&lt;(\s*/?\s*{kind})", r"<\1", match[1], flags=re.IGNORECASE)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _read_pdf(path: Path, settings: StorageSettings, warnings: list[str]) -> str:
    try:
        reader = pypdf.PdfReader(path)
        if reader.is_encrypted and reader.decrypt("") == pypdf.PasswordType.NOT_DECRYPTED:
            raise CorruptFileError(f"{path.name}: PDF is password protected")
        total = len(reader.pages)
        if total > settings.max_pdf_pages:
            warnings.append(f"pdf_pages_truncated:{total}>{settings.max_pdf_pages}")
        pages = (reader.pages[i] for i in range(min(total, settings.max_pdf_pages)))
        return "\n".join(page.extract_text() or "" for page in pages)
    except LoaderError:
        raise
    except Exception as exc:  # pypdf raises many types on malformed input
        raise CorruptFileError(f"{path.name}: unreadable PDF ({type(exc).__name__})") from exc


def _check_zip_size(path: Path, limit: int) -> None:
    """Reject archives whose declared uncompressed size is too large (zip-bomb guard)."""
    try:
        with zipfile.ZipFile(path) as zf:
            total = sum(info.file_size for info in zf.infolist())
    except (zipfile.BadZipFile, OSError) as exc:
        raise CorruptFileError(f"{path.name}: not a valid .docx archive") from exc
    if total > limit:
        raise FileTooLargeError(f"{path.name}: uncompressed size {total} exceeds {limit}")


def _docx_blocks(container, seen: set) -> Iterator[str]:
    """Yield paragraph text in body order, descending into (nested) tables."""
    for block in container.iter_inner_content():
        if isinstance(block, Paragraph):
            yield block.text
        elif isinstance(block, Table):
            for row in block.rows:
                for cell in row.cells:
                    # Merged cells are returned once per grid position; read each once.
                    if cell._tc in seen:
                        continue
                    seen.add(cell._tc)
                    yield from _docx_blocks(cell, seen)


def _read_docx(path: Path, settings: StorageSettings, warnings: list[str]) -> str:
    _check_zip_size(path, settings.max_docx_uncompressed_bytes)
    try:
        document = docx.Document(str(path))
        return "\n".join(_docx_blocks(document, set()))
    except Exception as exc:  # python-docx / lxml raise many types on malformed input
        raise CorruptFileError(f"{path.name}: unreadable .docx ({type(exc).__name__})") from exc


def _read_plain(path: Path, settings: StorageSettings, warnings: list[str]) -> str:
    try:
        text = path.read_bytes().decode("utf-8-sig", errors="replace")
    except OSError as exc:
        raise CorruptFileError(f"{path.name}: cannot read file") from exc
    if "\ufffd" in text:
        warnings.append("invalid_utf8_replaced")
    return text


_PARSERS: dict[str, Callable[[Path, StorageSettings, list[str]], str]] = {
    ".pdf": _read_pdf,
    ".docx": _read_docx,
    ".md": _read_plain,
    ".txt": _read_plain,
}


def load_document(
    path: Path, *, settings: StorageSettings | None = None, redact: bool = True
) -> ExtractedDocument:
    """Extract, normalise and (by default) redact one file. Raises `LoaderError`."""
    settings = settings or get_settings()
    suffix = path.suffix.lower()
    parser = _PARSERS.get(suffix)
    if parser is None:
        raise UnsupportedFormatError(f"{path.name}: unsupported format {suffix or '(none)'}")
    doc_id = doc_id_for(path)
    if not doc_id:
        raise UnsupportedFormatError(f"{path.name}: file name gives no usable id")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise LoaderError(f"{path.name}: cannot access file") from exc
    if size > settings.max_file_bytes:
        raise FileTooLargeError(f"{path.name}: {size} bytes exceeds {settings.max_file_bytes}")

    warnings: list[str] = []
    text = normalize_text(parser(path, settings, warnings))
    if len(text) > settings.max_text_chars:
        warnings.append(f"text_truncated:{len(text)}>{settings.max_text_chars}")
        text = text[: settings.max_text_chars]
    if not text:
        raise EmptyDocumentError(f"{path.name}: no extractable text (scanned or blank?)")
    if redact:
        text = redact_contacts(text)

    quality = text_quality(text)
    low_quality = quality < settings.low_quality_threshold
    if low_quality:
        warnings.append(f"low_quality_extraction:{quality:.2f}")
    log.debug(
        "loaded doc_id=%s fmt=%s chars=%d quality=%.2f warnings=%d",
        doc_id, suffix[1:], len(text), quality, len(warnings),
    )  # fmt: skip
    return ExtractedDocument(
        doc_id=doc_id,
        fmt=suffix[1:],
        text=text,
        quality=round(quality, 3),
        low_quality=low_quality,
        warnings=tuple(warnings),
    )
