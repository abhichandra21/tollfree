"""deploy/: unit templates, install.sh and uninstall.sh, run offline against a temp HOME.

install.sh runs as the current user with --user naming that same user (so discovery runs
directly, without sudo), fake CLIs laid out like a real host (symlinks into install folders
under HOME), TOLLFREE_UNIT_DIR pointing into the temp folder instead of /etc/systemd/system, and a
stub systemctl that only records its arguments. Nothing touches systemd or the real HOME.
"""

from __future__ import annotations

import getpass
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DEPLOY = REPO / "deploy"
TEMPLATES = ("tollfree.service.in", "tollfree-smoke.service.in", "tollfree-smoke.timer")
SANDBOXED = ("tollfree.service", "tollfree-smoke.service")
USER = getpass.getuser()
CONFIG = """\
api_key_file: ~/.config/tollfree/api-key
{state}
models:
  claude/haiku-5-5:
    provider: claude
    native: claude-haiku-5-5
    max_tokens: enforced
    thinking: [off]
    default_thinking: off
    json_schema: true
    images: true
"""


def _exe(path: Path, body: str = "exit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def _link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


class Host:
    """A temp HOME with fake claude, codex (node script in an npm package), agy and node."""

    def __init__(self, root: Path):
        self.home = root / "home"
        self.stub = root / "stub"
        self.units = root / "units"
        self.log = root / "systemctl.log"
        h = self.home
        # claude: ~/.local/bin/claude -> ~/.local/share/claude/versions/<version>
        _link(h / ".local/bin/claude", _exe(h / ".local/share/claude/versions/9.9.9"))
        # agy: a plain binary in ~/.local/bin, login folders under ~/.gemini and ~/.config
        _exe(h / ".local/bin/agy")
        (h / ".gemini/antigravity-cli").mkdir(parents=True)
        (h / ".config/antigravity").mkdir(parents=True)
        # codex: ~/.npm-global/bin/codex -> ../lib/node_modules/@openai/codex/bin/codex.js
        pkg = h / ".npm-global/lib/node_modules/@openai/codex"
        _exe(pkg / "bin/codex.js")
        _exe(pkg / "node_modules/@openai/codex-linux-x64/vendor/codex")
        _link(h / ".npm-global/bin/codex", Path("../lib/node_modules/@openai/codex/bin/codex.js"))
        # node under HOME, nvm style: ~/.nvm/versions/node/v1/bin/node
        _exe(h / ".nvm/versions/node/v1/bin/node")
        # tollfree config, key and state
        (h / ".config/tollfree").mkdir(parents=True)
        (h / ".config/tollfree/api-key").write_text("test-key\n")
        (h / ".local/share/tollfree/claude").mkdir(parents=True)
        self.config = h / ".config/tollfree/config.yaml"
        self.config.write_text(CONFIG.format(state=""))
        # a tollfree checkout under HOME: deploy/ copied in, and a venv python that runs the real one
        self.repo = h / "tollfree"
        shutil.copytree(DEPLOY, self.repo / "deploy")
        self.python = _exe(self.repo / ".venv/bin/python", f'exec "{REPO / ".venv/bin/python"}" "$@"\n')
        # stub systemctl that records each call
        _exe(self.stub / "systemctl", f'echo "$*" >> "{self.log}"\n')
        self.path = os.pathsep.join(
            (str(self.stub), str(h / ".npm-global/bin"), str(h / ".nvm/versions/node/v1/bin"), "/usr/bin", "/bin")
        )

    def run(self, script: str, *args: str) -> subprocess.CompletedProcess:
        env = {"HOME": str(self.home), "PATH": self.path, "LANG": "C", "TOLLFREE_UNIT_DIR": str(self.units)}
        return subprocess.run(
            ["bash", str(self.repo / "deploy" / script), *args], env=env, capture_output=True, text=True, timeout=60
        )

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []

    def unit(self, name: str) -> str:
        return (self.units / name).read_text()

    def install(self, *args: str) -> subprocess.CompletedProcess:
        return self.run("install.sh", "--user", USER, "--config", str(self.config), *args)


def _directive(text: str, key: str) -> list[str]:
    return [line.split("=", 1)[1] for line in text.splitlines() if line.startswith(key + "=")]


@pytest.fixture
def host(tmp_path: Path) -> Host:
    # realpath: on macOS the temp dir is behind a /var -> /private/var symlink.
    return Host(Path(os.path.realpath(tmp_path)))


@pytest.fixture
def installed(host: Host) -> Host:
    result = host.install()
    assert result.returncode == 0, result.stderr
    return host


def test_install_without_enable_only_reloads(installed: Host):
    assert installed.calls() == ["daemon-reload"]


def test_install_with_enable_enables_and_starts(host: Host):
    result = host.install("--enable")
    assert result.returncode == 0, result.stderr
    assert host.calls() == ["daemon-reload", "enable --now tollfree.service tollfree-smoke.timer"]


def test_install_prints_what_it_wrote(installed: Host):
    out = installed.install().stdout
    for name in ("tollfree.service", "tollfree-smoke.service", "tollfree-smoke.timer"):
        assert str(installed.units / name) in out


def test_install_needs_a_user(host: Host):
    result = host.run("install.sh", "--config", str(host.config))
    assert result.returncode != 0 and "--user" in result.stderr
    assert host.calls() == [] and not host.units.exists()


def test_install_refuses_root(host: Host):
    result = host.run("install.sh", "--user", "root", "--config", str(host.config))
    assert result.returncode != 0 and "root" in result.stderr
    assert host.calls() == [] and not host.units.exists()


@pytest.mark.parametrize("name", SANDBOXED)
def test_runs_as_the_user_with_explicit_home_paths(installed: Host, name: str):
    text = installed.unit(name)
    assert _directive(text, "User") == [USER]
    assert _directive(text, "Group") == [subprocess.run(["id", "-gn", USER], capture_output=True, text=True).stdout.strip()]
    assert "%h" not in text  # %h is root's home in a system unit
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert not re.search(r"@[A-Z_]+@", body)  # every placeholder filled in


def test_install_targets(installed: Host):
    assert _directive(installed.unit("tollfree.service"), "WantedBy") == ["multi-user.target"]
    assert _directive(installed.unit("tollfree-smoke.timer"), "WantedBy") == ["timers.target"]
    assert _directive(installed.unit("tollfree-smoke.service"), "After") == ["tollfree.service"]


@pytest.mark.parametrize("name", SANDBOXED)
def test_sandbox_directives(installed: Host, name: str):
    text = installed.unit(name)
    assert _directive(text, "ProtectHome") == ["tmpfs"]
    assert _directive(text, "PrivateTmp") == ["yes"]
    (guard,) = _directive(text, "ExecStartPre")
    assert f"findmnt -n -o FSTYPE -T {installed.home})" in guard and "= tmpfs" in guard and "exit 1" in guard


def test_service_binds_are_exactly_the_allowed_paths(installed: Host):
    h = installed.home
    text = installed.unit("tollfree.service")
    (ro,) = _directive(text, "BindReadOnlyPaths")
    (rw,) = _directive(text, "BindPaths")
    assert set(ro.split()) == {
        str(h / "tollfree"),
        str(h / ".config/tollfree"),
        str(h / ".local/bin"),
        str(h / ".local/share/claude/versions"),
        str(h / ".npm-global/bin"),
        str(h / ".npm-global/lib/node_modules/@openai/codex"),
        str(h / ".nvm/versions/node/v1"),  # node's prefix; its bin folder is covered by it
    }
    assert set(rw.split()) == {
        str(h / ".local/share/tollfree"),
        str(h / ".gemini/antigravity-cli"),
        str(h / ".config/antigravity"),
    }
    assert str(h) not in ro.split() + rw.split()


def test_smoke_binds_only_repo_and_config(installed: Host):
    text = installed.unit("tollfree-smoke.service")
    (ro,) = _directive(text, "BindReadOnlyPaths")
    assert set(ro.split()) == {str(installed.home / "tollfree"), str(installed.home / ".config/tollfree")}
    assert _directive(text, "BindPaths") == []


def test_path_includes_cli_folders(installed: Host):
    h = installed.home
    (env,) = _directive(installed.unit("tollfree.service"), "Environment")
    assert env.startswith("PATH=")
    parts = env.removeprefix("PATH=").split(":")
    for d in (h / ".local/bin", h / ".npm-global/bin", h / ".nvm/versions/node/v1/bin", "/usr/bin", "/bin"):
        assert str(d) in parts


def test_execstart_uses_repo_venv_and_config(installed: Host):
    python = installed.python
    assert _directive(installed.unit("tollfree.service"), "ExecStart") == [
        f"{python} -m tollfree --config {installed.config}"
    ]
    smoke = installed.unit("tollfree-smoke.service")
    assert _directive(smoke, "ExecStart") == [
        f"{python} -m tollfree.smoke --config {installed.config} --model claude/haiku-5-5 --model codex/gpt-5.6-luna"
    ]
    assert _directive(smoke, "EnvironmentFile") == [f"-{installed.home}/.config/tollfree/pushover.env"]
    assert _directive(smoke, "Type") == ["oneshot"]


def test_custom_state_dir_from_config_is_bound(host: Host):
    state = host.home / "elsewhere/state"
    state.mkdir(parents=True)
    host.config.write_text(CONFIG.format(state=f"state_dir: {state}"))
    assert host.install().returncode == 0
    (rw,) = _directive(host.unit("tollfree.service"), "BindPaths")
    assert str(state) in rw.split()
    assert str(host.home / ".local/share/tollfree") not in rw.split()


def test_missing_state_dir_fails(host: Host):
    (host.home / ".local/share/tollfree/claude").rmdir()
    (host.home / ".local/share/tollfree").rmdir()
    result = host.install()
    assert result.returncode != 0 and "state_dir" in result.stderr
    assert host.calls() == []


def test_config_in_home_root_is_refused(host: Host):
    config = host.home / "tollfree.yaml"
    config.write_text(host.config.read_text())
    result = host.run("install.sh", "--user", USER, "--config", str(config))
    assert result.returncode != 0 and "HOME" in result.stderr
    assert host.calls() == []


def test_missing_cli_is_skipped(host: Host):
    (host.home / ".local/bin/agy").unlink()
    result = host.install()
    assert result.returncode == 0, result.stderr
    assert "agy" in result.stdout.split("Not found", 1)[1].splitlines()[0]
    (rw,) = _directive(host.unit("tollfree.service"), "BindPaths")
    assert str(host.home / ".gemini/antigravity-cli") not in rw


def test_timer_is_daily_persistent_and_clear_of_other_jobs():
    text = (DEPLOY / "tollfree-smoke.timer").read_text()
    assert _directive(text, "Persistent") == ["true"]
    (cal,) = _directive(text, "OnCalendar")
    m = re.fullmatch(r"\*-\*-\* (\d\d):(\d\d):00 America/Chicago", cal)
    assert m, cal
    hour = int(m.group(1))
    assert hour not in (7, 12, 17) and hour != 4  # Threshold ingest windows, Streamline rebuild


def test_templates_have_no_host_values():
    for name in (*TEMPLATES, "install.sh", "uninstall.sh"):
        text = (DEPLOY / name).read_text()
        assert not re.search(r"/home/|/Users/|abhishek|\b\d{1,3}(\.\d{1,3}){3}\b", text), name


def test_scripts_are_bash():
    for name in ("install.sh", "uninstall.sh"):
        assert (DEPLOY / name).read_text().startswith("#!/bin/bash\n")
        subprocess.run(["bash", "-n", str(DEPLOY / name)], check=True)


def test_uninstall_disables_and_removes(installed: Host):
    installed.log.unlink()
    result = installed.run("uninstall.sh")
    assert result.returncode == 0, result.stderr
    assert installed.calls() == [
        "disable --now tollfree-smoke.timer",
        "disable --now tollfree-smoke.service",
        "disable --now tollfree.service",
        "daemon-reload",
    ]
    assert not list(installed.units.iterdir())
