"""Run one CLI process in its own process group, with a deadline, a read-idle limit and a clean kill.

Shared by the providers.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tollfree.errors import TollfreeError

# Only these are taken from tollfree's own environment. Everything else a CLI
# sees comes from the caller's extras, so no API key or base URL can leak through.
ALLOWED_ENV = ("PATH", "HOME", "LANG", "TZ")

DEFAULT_IDLE_TIMEOUT_S = 180.0
DEFAULT_KILL_GRACE_S = 5.0
# For short status commands: `--version`, `claude auth status`, `codex login status`.
STATUS_TIMEOUT_S = 10
# Linux caps one argv string at MAX_ARG_STRLEN (128 KiB, counting its NUL); longer fails with E2BIG.
MAX_ARG_BYTES = 128 * 1024 - 1
_POLL_S = 0.05
_READ_CHUNK_BYTES = 65536


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    stdout: bytes
    stderr: bytes
    # True when stop_on_line asked to end the run early; the group was then killed.
    stopped: bool = False


def build_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {name: os.environ[name] for name in ALLOWED_ENV if name in os.environ}
    env.update(extra or {})
    return env


def run_status(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess | None:
    """Run a short status command that makes no model call. None if the binary is missing or it
    did not answer within STATUS_TIMEOUT_S. Blocking: call it from a thread in async code.

    Its own process group, so a timeout kills whatever it started, not only the direct child."""
    try:
        proc = subprocess.Popen(
            argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError:
        return None
    with proc:  # on leaving: pipes closed, leader reaped
        try:
            stdout, stderr = proc.communicate(timeout=STATUS_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            _signal_group(proc.pid, signal.SIGKILL)
            return None
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)


def version(argv: list[str], env: dict[str, str]) -> str | None:
    """First line of a CLI's `--version` output, or None if it gave none."""
    ran = run_status(argv, env)
    if ran is None or ran.returncode != 0:
        return None
    lines = ran.stdout.decode(errors="replace").strip().splitlines()
    return lines[0].strip() if lines else None


async def run(
    argv: list[str],
    *,
    stdin: bytes,
    env: dict[str, str],
    cwd: str | Path,
    timeout_s: float,
    idle_timeout_s: float | None = DEFAULT_IDLE_TIMEOUT_S,
    kill_grace_s: float = DEFAULT_KILL_GRACE_S,
    stop_on_line: Callable[[bytes], bool] | None = None,
) -> ProcessResult:
    """Run argv with `stdin` as its input and return its output once it exits.

    `env` is passed as is; build it with build_env(). `idle_timeout_s=None` turns the read-idle
    limit off (for CLIs that print only at the end). Raises TollfreeError `timeout` on the deadline
    or idle limit and `provider_missing` if the binary is not found. On any exit from this function,
    including cancellation, the whole process group is killed (SIGTERM, then SIGKILL after
    `kill_grace_s`) and the leader is reaped.

    `stop_on_line` is called with each complete stdout line as it arrives; returning True ends the
    run at once (the group is killed) and the result has `stopped=True`.
    """
    loop = asyncio.get_running_loop()
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            cwd=cwd,
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise TollfreeError("provider_missing", f"{argv[0]} is not installed or not on PATH") from exc

    pgid = proc.pid  # start_new_session makes the child its own group leader
    start = last_output = loop.time()
    stdout_buf, stderr_buf = bytearray(), bytearray()
    stop = asyncio.Event()
    scanned = 0  # stdout offset up to which complete lines were given to stop_on_line

    async def pump(stream: asyncio.StreamReader, buf: bytearray) -> None:
        nonlocal last_output, scanned
        while chunk := await stream.read(_READ_CHUNK_BYTES):
            buf += chunk
            last_output = loop.time()
            if buf is stdout_buf and stop_on_line is not None:
                while not stop.is_set() and (end := buf.find(b"\n", scanned)) != -1:
                    line, scanned = bytes(buf[scanned:end]), end + 1
                    if stop_on_line(line):
                        stop.set()

    async def feed() -> None:
        try:
            proc.stdin.write(stdin)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the CLI exited or closed stdin without reading it all; its exit status tells the rest
        finally:
            proc.stdin.close()

    readers = [
        asyncio.create_task(pump(proc.stdout, stdout_buf)),
        asyncio.create_task(pump(proc.stderr, stderr_buf)),
    ]
    writer = asyncio.create_task(feed())
    exited = asyncio.create_task(proc.wait())
    stopped = asyncio.create_task(stop.wait())
    try:
        while not exited.done() and not stop.is_set():
            now = loop.time()
            remaining = start + timeout_s - now
            if remaining <= 0:
                raise TollfreeError("timeout", f"{argv[0]} ran past its {timeout_s:g} s deadline")
            if idle_timeout_s is not None:
                idle_remaining = last_output + idle_timeout_s - now
                if idle_remaining <= 0:
                    raise TollfreeError("timeout", f"{argv[0]} produced no output for {idle_timeout_s:g} s")
                remaining = min(remaining, idle_remaining)
            await asyncio.wait({exited, stopped}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Runs on normal exit too: children the leader left behind are killed, not orphaned.
        await _to_the_end(_cleanup(proc, pgid, kill_grace_s, stopped, [*readers, writer, exited]))

    return ProcessResult(proc.returncode, bytes(stdout_buf), bytes(stderr_buf), stopped=stop.is_set())


async def _cleanup(
    proc: asyncio.subprocess.Process, pgid: int, grace_s: float, stopped: asyncio.Task, others: list[asyncio.Task]
) -> None:
    await _kill_group(proc, pgid, grace_s)
    stopped.cancel()  # never completes on its own unless a stop was asked for
    tasks = [*others, stopped]
    # Pipes reach EOF once every holder is dead; bound the wait in case one escaped the group.
    _, pending = await asyncio.wait(tasks, timeout=grace_s)
    for task in pending:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _to_the_end(coro) -> None:
    """Await `coro` to completion even if this task is cancelled meanwhile, then re-raise the cancel.
    A cancel that lands during the SIGTERM grace (a caller gone after a timeout) must not skip SIGKILL."""
    task = asyncio.ensure_future(coro)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


async def _kill_group(proc: asyncio.subprocess.Process, pgid: int, grace_s: float) -> None:
    if proc.returncode is not None and not _group_alive(pgid):
        return
    _signal_group(pgid, signal.SIGTERM)
    if await _wait_group_gone(proc, pgid, grace_s):
        return
    _signal_group(pgid, signal.SIGKILL)
    await _wait_group_gone(proc, pgid, grace_s)


async def _wait_group_gone(proc: asyncio.subprocess.Process, pgid: int, timeout_s: float) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while True:
        # returncode is set once asyncio's child watcher reaps the leader.
        if proc.returncode is not None and not _group_alive(pgid):
            return True
        if asyncio.get_running_loop().time() >= deadline:
            return False
        await asyncio.sleep(_POLL_S)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pgid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
