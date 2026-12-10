"""Test harness: fake claude/codex/agy executables, and a PATH that can only reach them.

Every test runs with os.environ["PATH"] replaced by <fake bin dir> plus the system dirs a
shell needs. The inherited PATH is never used, so no test can reach a real CLI.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

import pytest

# Directories a /bin/sh script needs for sleep, cat, etc. Never a per-user directory.
SYSTEM_DIRS = ("/usr/bin", "/bin")
CLI_NAMES = ("claude", "codex", "agy")


class FakeBin:
    def __init__(self, directory: Path):
        self.dir = directory
        self.path = os.pathsep.join((str(directory), *SYSTEM_DIRS))

    def write(self, name: str, script: str) -> Path:
        """Write an executable /bin/sh script named `name` (for example "claude")."""
        exe = self.dir / name
        exe.write_text("#!/bin/sh\n" + script)
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe


@pytest.fixture(scope="session", autouse=True)
def _system_dirs_have_no_real_cli():
    system_path = os.pathsep.join(SYSTEM_DIRS)
    for name in CLI_NAMES:
        found = shutil.which(name, path=system_path)
        assert found is None, f"a real {name} is in a system dir ({found}); tests would not be isolated"


@pytest.fixture(autouse=True)
def fake_bin(tmp_path_factory, monkeypatch) -> FakeBin:
    fb = FakeBin(tmp_path_factory.mktemp("fakebin"))
    monkeypatch.setenv("PATH", fb.path)
    return fb


@pytest.fixture
def anyio_backend():
    return "asyncio"
