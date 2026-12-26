"""The committed state-machine doc must match the graph the code actually builds."""

from scripts.render_graph import DOC_PATH, mermaid, render_markdown


def test_state_machine_doc_is_up_to_date():
    assert DOC_PATH.read_text(encoding="utf-8") == render_markdown(mermaid()), (
        "docs/state_machine.md is stale; run: .venv/bin/python scripts/render_graph.py"
    )


def test_every_node_is_in_the_legend():
    doc = DOC_PATH.read_text(encoding="utf-8")
    for node in [
        "route_intent",
        "parse_jd",
        "extract",
        "update_requirements",
        "search",
        "rank",
        "deep_analysis",
        "decide",
        "report",
        "answer",
        "human_feedback",
        "goodbye",
    ]:
        assert f"| `{node}` |" in doc
