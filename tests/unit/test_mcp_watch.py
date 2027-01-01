import json
import os

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session as connect

from matcher.filesystem_mcp_server import create_server
from tests.unit.test_mcp_server import INITIALIZE, INITIALIZED, exchange

SETTLE = 0.3


@pytest.fixture
def resumes(tmp_path):
    folder = tmp_path / "resumes"
    folder.mkdir()
    for name in ("alice", "bob"):
        (folder / f"{name}.md").write_text(f"{name} writes Python")
    return folder


@pytest.fixture
def run(resumes, make_settings):
    """Run `scenario(watch, session)` against a live server; watch returns (result, body)."""

    def runner(scenario, **overrides):
        limits = {"watch_poll_seconds": 0.05, "watch_settle_seconds": SETTLE, **overrides}
        settings = make_settings(data_dir=resumes.parent, **limits)

        async def main():
            with anyio.fail_after(30):
                async with connect(create_server(settings)) as session:

                    async def watch(cursor=None, timeout=5):
                        result = await session.call_tool(
                            "watch_directory", {"cursor": cursor, "timeout_seconds": timeout}
                        )
                        return json.loads(result.content[0].text) if not result.isError else result

                    return await scenario(watch, session)

        return anyio.run(main)

    return runner


def changes(body):
    return body["added"], body["changed"], body["removed"]


def test_reports_changes_made_between_calls(run, resumes):
    async def scenario(watch, _):
        start = await watch(timeout=0)
        assert changes(start) == ([], [], [])
        (resumes / "carol.md").write_text("carol")
        (resumes / "alice.md").write_text("alice now writes Go as well")
        (resumes / "bob.md").unlink()
        first = await watch(start["cursor"])
        again = await watch(start["cursor"])  # same cursor: the response may have been lost
        after = await watch(first["cursor"], timeout=0)
        return first, again, after

    first, again, after = run(scenario)
    assert changes(first) == (["carol"], ["alice"], ["bob"])
    assert first["timed_out"] is False
    assert changes(again) == changes(first)
    assert changes(after) == ([], [], [])


def test_file_being_copied_is_held_back(run, resumes):
    async def scenario(watch, _):
        start = await watch(timeout=0)
        target = resumes / "dave.md"

        async def copy_slowly():
            for _ in range(12):
                with target.open("a") as fh:
                    fh.write("more text ")
                await anyio.sleep(0.1)

        async with anyio.create_task_group() as group:
            group.start_soon(copy_slowly)
            partial = await watch(start["cursor"], timeout=0.7)
            size_then = target.stat().st_size
        return partial, size_then, target.stat().st_size, await watch(partial["cursor"])

    partial, size_then, final_size, done = run(scenario)
    assert size_then < final_size
    assert (partial["added"], partial["pending"], partial["timed_out"]) == ([], 1, True)
    assert done["added"] == ["dave"]


def test_instant_checks_still_make_progress(run, resumes):
    async def scenario(watch, _):
        start = await watch(timeout=0)
        (resumes / "erin.md").write_text("erin")
        seen = await watch(start["cursor"], timeout=0)
        await anyio.sleep(SETTLE + 0.1)
        return seen, await watch(seen["cursor"], timeout=0)

    seen, settled = run(scenario)
    assert (seen["added"], seen["pending"]) == ([], 1)
    assert (settled["added"], settled["pending"]) == (["erin"], 0)


def test_undone_change_is_not_reported(run, resumes):
    path = resumes / "alice.md"

    async def scenario(watch, _):
        start = await watch(timeout=0)
        stat, text = path.stat(), path.read_text()
        path.unlink()
        gone = await watch(start["cursor"], timeout=0)
        path.write_text(text)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        return gone, await watch(gone["cursor"], timeout=SETTLE * 2)

    gone, back = run(scenario)
    assert gone["pending"] == 1
    assert (changes(back), back["pending"]) == (([], [], []), 0)


@pytest.mark.parametrize("timeout", [-5, 3600])
def test_timeout_is_clamped(run, timeout):
    async def scenario(watch, _):
        with anyio.fail_after(5):
            return await watch(timeout=timeout)

    assert run(scenario, watch_max_seconds=0.2)["timed_out"] is True


def test_unknown_cursor(run):
    async def scenario(watch, _):
        return await watch("nope")

    result = run(scenario)
    assert result.isError
    assert result.meta["error_code"] == "not_found"


def test_missing_folder_is_an_error_not_a_mass_removal(run, resumes):
    async def scenario(watch, _):
        start = await watch(timeout=0)
        resumes.rename(resumes.parent / "unmounted")
        lost = await watch(start["cursor"])
        (resumes.parent / "unmounted").rename(resumes)
        return lost, await watch(start["cursor"], timeout=0)

    lost, back = run(scenario)
    assert lost.isError
    assert (changes(back), back["pending"]) == (([], [], []), 0)


def test_other_calls_are_served_during_a_watch(run):
    async def scenario(watch, session):
        finished = []

        async def long_watch():
            await watch(timeout=1)
            finished.append("watch")

        async with anyio.create_task_group() as group:
            group.start_soon(long_watch)
            await anyio.sleep(0.1)
            await session.call_tool("list_resumes", {})
            finished.append("list")
        return finished

    assert run(scenario) == ["list", "watch"]


def test_server_exits_cleanly_during_a_watch(resumes):
    watch = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "watch_directory", "arguments": {"timeout_seconds": 50}},
    }
    ping = {"jsonrpc": "2.0", "id": 3, "method": "ping"}
    # exchange() fails if the server needs more than 20 s to exit.
    responses, _ = exchange(resumes.parent, INITIALIZE, INITIALIZED, watch, ping, wanted=2)
    assert responses.keys() == {INITIALIZE["id"], 3}
