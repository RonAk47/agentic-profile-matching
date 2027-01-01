"""The walkthrough used in the demo video must keep working."""

from scripts.mcp_demo import main


def test_demo_runs_offline(capsys):
    assert main() == 0
    out = capsys.readouterr().out
    for expected in (
        "batch_process",
        "watch_directory",
        "platform_dev",
        "-32002",
        "query_candidates",
    ):
        assert expected in out
    assert "Done." in out
