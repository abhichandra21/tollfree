import asyncio
import os
import signal
import time

import pytest

from tollfree import process
from tollfree.errors import TollfreeError

pytestmark = pytest.mark.anyio


def env_for(fake_bin, **extra):
    return process.build_env({"PATH": fake_bin.path, **extra})


def assert_gone(pid: int, within_s: float = 2.0) -> None:
    """The pid no longer exists. Orphans are reaped by init, so allow it a moment."""
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    raise AssertionError(f"process {pid} is still running")


# Fakes that ignore SIGTERM loop for 30 s, not forever: if pytest itself is killed mid-test, no
# cleanup runs, and a leaked fake must still exit on its own.
_STUBBORN_LOOP = "i=0\nwhile [ $i -lt 30 ]; do sleep 1; i=$((i + 1)); done\n"


# Timing margins are 2 s or more: on a loaded machine a fake CLI's shell can take over 0.5 s to
# reach its first line, which made sub-second deadlines flaky.


async def wait_for_file(path, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not (path.exists() and path.read_text().strip()):
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} never written")
        await asyncio.sleep(0.02)
    return [int(p) for p in path.read_text().split()]


async def test_stdin_in_stdout_and_stderr_out(fake_bin, tmp_path):
    fake_bin.write("claude", 'cat\necho "to stderr" >&2\nexit 3\n')
    result = await process.run(
        ["claude", "-p"], stdin=b"the prompt", env=env_for(fake_bin), cwd=tmp_path, timeout_s=5
    )
    assert result.stdout == b"the prompt"
    assert result.stderr == b"to stderr\n"
    assert result.returncode == 3


async def test_prompt_is_not_in_argv(fake_bin, tmp_path):
    fake_bin.write("claude", 'printf "%s\\n" "$@"\n')
    result = await process.run(
        ["claude", "-p"], stdin=b"secret prompt", env=env_for(fake_bin), cwd=tmp_path, timeout_s=5
    )
    assert result.stdout == b"-p\n"


async def test_large_stdin_and_stdout(fake_bin, tmp_path):
    # Larger than a pipe buffer in both directions, so a naive write-then-read would deadlock.
    fake_bin.write("claude", "cat\n")
    payload = os.urandom(4 * 1024 * 1024)
    result = await process.run(["claude"], stdin=payload, env=env_for(fake_bin), cwd=tmp_path, timeout_s=10)
    assert result.stdout == payload


async def test_cli_that_ignores_stdin(fake_bin, tmp_path):
    fake_bin.write("claude", "exit 0\n")
    result = await process.run(
        ["claude"], stdin=os.urandom(1024 * 1024), env=env_for(fake_bin), cwd=tmp_path, timeout_s=5
    )
    assert result.returncode == 0


async def test_missing_binary_is_provider_missing(fake_bin, tmp_path):
    with pytest.raises(TollfreeError) as err:
        await process.run(["codex", "exec"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=5)
    assert err.value.type == "provider_missing"


async def test_deadline_kills_group(fake_bin, tmp_path):
    pidfile = tmp_path / "pids"
    # Keeps printing, so only the run deadline (not the idle limit) can stop it.
    fake_bin.write("agy", f'echo $$ > {pidfile}\nwhile true; do echo tick; sleep 0.1; done\n')
    started = time.monotonic()
    with pytest.raises(TollfreeError, match="deadline") as err:
        await process.run(
            ["agy"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=2, idle_timeout_s=10
        )
    assert err.value.type == "timeout"
    assert time.monotonic() - started < 6
    for pid in await wait_for_file(pidfile):
        assert_gone(pid)


async def test_idle_timeout(fake_bin, tmp_path):
    pidfile = tmp_path / "pids"
    fake_bin.write("claude", f'echo $$ > {pidfile}\necho started\nsleep 30\n')
    with pytest.raises(TollfreeError, match="no output") as err:
        await process.run(
            ["claude"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=10, idle_timeout_s=2
        )
    assert err.value.type == "timeout"
    for pid in await wait_for_file(pidfile):
        assert_gone(pid)


async def test_idle_limit_off_waits_for_quiet_cli(fake_bin, tmp_path):
    fake_bin.write("agy", 'sleep 0.6\necho done\n')
    result = await process.run(
        ["agy"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=5, idle_timeout_s=None
    )
    assert result.stdout == b"done\n"


async def test_output_resets_idle_timer(fake_bin, tmp_path):
    # 2.5 s of output in 0.5 s gaps outlasts the 2 s idle limit only if each line resets it.
    fake_bin.write("claude", 'for i in 1 2 3 4 5; do echo $i; sleep 0.5; done\n')
    result = await process.run(
        ["claude"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=10, idle_timeout_s=2
    )
    assert result.stdout == b"1\n2\n3\n4\n5\n"


async def test_cancel_kills_group(fake_bin, tmp_path):
    """A caller disconnect cancels the task running the CLI."""
    pidfile = tmp_path / "pids"
    fake_bin.write("claude", f'sleep 30 &\necho $$ $! > {pidfile}\nwait\n')
    task = asyncio.create_task(
        process.run(["claude"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=30)
    )
    pids = await wait_for_file(pidfile)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(pids) == 2
    for pid in pids:
        assert_gone(pid)


async def test_stubborn_child_ignoring_sigterm_is_killed(fake_bin, tmp_path):
    pidfile = tmp_path / "pids"
    # SIGTERM stays ignored across fork and exec, so both the script and its child ignore it.
    fake_bin.write(
        "codex",
        f"trap '' TERM\nsleep 30 &\necho $$ $! > {pidfile}\n{_STUBBORN_LOOP}",
    )
    started = time.monotonic()
    with pytest.raises(TollfreeError) as err:
        await process.run(
            ["codex"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=2, kill_grace_s=0.5
        )
    assert err.value.type == "timeout"
    pids = await wait_for_file(pidfile)
    assert len(pids) == 2
    for pid in pids:
        assert_gone(pid)
    assert time.monotonic() - started < 6


async def test_cancel_during_sigterm_grace_still_sends_sigkill(fake_bin, tmp_path):
    """The deadline starts the kill; the caller disconnects while SIGTERM's grace is running."""
    pidfile = tmp_path / "pids"
    fake_bin.write(
        "codex",
        f"trap '' TERM\nsleep 30 &\necho $$ $! > {pidfile}\n{_STUBBORN_LOOP}",
    )
    task = asyncio.create_task(
        process.run(["codex"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=2, kill_grace_s=3)
    )
    pids = await wait_for_file(pidfile)
    try:
        await asyncio.sleep(3)  # past the 2 s deadline, inside the 3 s grace
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(pids) == 2
        for pid in pids:
            assert_gone(pid)
    finally:
        # On failure the stubborn script would loop forever; kill exactly what this test started.
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


async def test_child_left_behind_after_normal_exit_is_killed(fake_bin, tmp_path):
    pidfile = tmp_path / "pids"
    # The leader exits at once; its child keeps running with stdout closed.
    fake_bin.write("agy", f"sleep 30 >/dev/null 2>&1 &\necho $! > {pidfile}\necho ok\n")
    result = await process.run(["agy"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=5)
    assert result.stdout == b"ok\n"
    for pid in await wait_for_file(pidfile):
        assert_gone(pid)


async def test_child_env_is_allowlisted(fake_bin, tmp_path, monkeypatch):
    leaked = {
        "ANTHROPIC_API_KEY": "sk-ant-test",
        "ANTHROPIC_AUTH_TOKEN": "tok",
        "ANTHROPIC_BASE_URL": "http://relay.invalid",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CODE_USE_VERTEX": "1",
        "CLAUDE_CODE_USE_FOUNDRY": "1",
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_BASE_URL": "http://relay.invalid",
        "GEMINI_API_KEY": "g-test",
        "GOOGLE_API_KEY": "g-test",
        "SOMETHING_ELSE": "x",
    }
    for name, value in leaked.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LANG", "C.UTF-8")
    monkeypatch.setenv("TZ", "UTC")
    fake_bin.write("claude", "env\n")
    result = await process.run(
        ["claude"],
        stdin=b"",
        env=process.build_env({"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")}),
        cwd=tmp_path,
        timeout_s=5,
    )
    child = dict(line.split("=", 1) for line in result.stdout.decode().splitlines() if "=" in line)
    for name in leaked:
        assert name not in child
    assert child["PATH"] == fake_bin.path
    assert child["HOME"] == str(tmp_path)
    assert child["LANG"] == "C.UTF-8"
    assert child["TZ"] == "UTC"
    assert child["CLAUDE_CONFIG_DIR"] == str(tmp_path / "cfg")
    # /bin/sh may add PWD, SHLVL and _ itself; nothing else may appear.
    assert set(child) - {"PWD", "SHLVL", "_"} == {"PATH", "HOME", "LANG", "TZ", "CLAUDE_CONFIG_DIR"}


def test_build_env_takes_only_allowlisted_names(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("HOME", "/nonexistent-home")
    monkeypatch.delenv("TZ", raising=False)
    env = process.build_env({"CODEX_HOME": "/nonexistent-codex"})
    assert "OPENAI_API_KEY" not in env
    assert "TZ" not in env
    assert env["HOME"] == "/nonexistent-home"
    assert env["CODEX_HOME"] == "/nonexistent-codex"


async def test_stop_on_line_kills_the_group_and_keeps_output(fake_bin, tmp_path):
    pidfile = tmp_path / "pids"
    # Prints two lines, then keeps going (with a child) as if it would spend more quota.
    fake_bin.write(
        "claude",
        f"sleep 30 &\necho $$ $! > {pidfile}\necho first\necho STOP\nwhile true; do echo more; sleep 0.1; done\n",
    )
    seen = []

    def stop_on(line):
        seen.append(line)
        return line == b"STOP"

    started = time.monotonic()
    result = await process.run(
        ["claude"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=10, stop_on_line=stop_on
    )
    assert result.stopped is True
    assert result.stdout.startswith(b"first\nSTOP\n")
    assert seen == [b"first", b"STOP"]  # not called again after it said stop
    assert time.monotonic() - started < 6
    for pid in await wait_for_file(pidfile):
        assert_gone(pid)


async def test_stop_on_line_sees_lines_split_across_reads(fake_bin, tmp_path):
    fake_bin.write("claude", "printf 'par'; sleep 0.2; printf 'tial\\nnext\\n'\n")
    seen = []
    result = await process.run(
        ["claude"], stdin=b"", env=env_for(fake_bin), cwd=tmp_path, timeout_s=5,
        stop_on_line=lambda line: seen.append(line) or False,
    )
    assert result.stopped is False
    assert seen == [b"partial", b"next"]


def test_status_command_timeout_kills_its_children(fake_bin, tmp_path, monkeypatch):
    """A status command that hangs past its limit is killed with everything it started."""
    monkeypatch.setattr(process, "STATUS_TIMEOUT_S", 2)
    pidfile = tmp_path / "pids"
    fake_bin.write("codex", f"sleep 30 &\necho $$ $! > {pidfile}\nwait\n")
    pids = []
    try:
        assert process.run_status(["codex", "login", "status"], env_for(fake_bin)) is None
        pids = [int(p) for p in pidfile.read_text().split()]
        assert len(pids) == 2
        for pid in pids:
            assert_gone(pid)
    finally:
        for pid in pids or [int(p) for p in pidfile.read_text().split()]:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_status_command_answer_is_returned(fake_bin):
    fake_bin.write("codex", 'echo "Logged in using ChatGPT"\nexit 0\n')
    ran = process.run_status(["codex", "login", "status"], env_for(fake_bin))
    assert (ran.returncode, ran.stdout) == (0, b"Logged in using ChatGPT\n")


def test_status_command_missing_binary_is_none(fake_bin):
    assert process.run_status(["codex", "login", "status"], env_for(fake_bin)) is None
