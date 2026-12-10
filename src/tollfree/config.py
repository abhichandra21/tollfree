"""Load tollfree's YAML config: listen address, API key file, provider settings, model registry."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tollfree import PROVIDERS
from tollfree.models import ConfigError, ModelEntry, parse_registry

DEFAULT_LISTEN = "127.0.0.1:8096"
# tollfree's own CLI login folders live under here: <state_dir>/claude, <state_dir>/codex.
DEFAULT_STATE_DIR = "~/.local/share/tollfree"

# Provider defaults: usage cutoff, queue and run deadline.
DEFAULT_TIMEOUT_S = {"claude": 300.0, "codex": 300.0, "agy": 600.0}
DEFAULT_STOP_AT_PERCENT = 80
DEFAULT_MAX_CONCURRENT = 1
DEFAULT_QUEUE_TIMEOUT_S = 60.0

_TOP_FIELDS = {"listen", "api_key_file", "state_dir", "providers", "models"}
_PROVIDER_FIELDS = {"stop_at_percent", "max_concurrent", "queue_timeout_s", "timeout_s"}


class _Loader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 booleans: only true/false, so `thinking: [off, low]` stays a string."""


_Loader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)


@dataclass(frozen=True)
class ProviderSettings:
    stop_at_percent: float | None
    max_concurrent: int
    queue_timeout_s: float
    timeout_s: float


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    api_key_file: Path
    state_dir: Path
    providers: dict[str, ProviderSettings]
    models: dict[str, ModelEntry]


def load_config(path: str | Path) -> Config:
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc.strerror}") from exc
    try:
        raw = yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"config {path} is not valid YAML: {exc}") from exc
    return parse_config(raw)


def parse_config(raw: Any) -> Config:
    if not isinstance(raw, dict):
        raise ConfigError("config: must be a mapping")
    unknown = sorted(set(raw) - _TOP_FIELDS)
    if unknown:
        raise ConfigError(f"config: unknown field(s) {', '.join(unknown)}")

    host, port = _parse_listen(raw.get("listen", DEFAULT_LISTEN))

    key_file = raw.get("api_key_file")
    if not isinstance(key_file, str) or not key_file:
        raise ConfigError("api_key_file: required; path to a file holding the API key, outside the repo")

    state_dir = raw.get("state_dir", DEFAULT_STATE_DIR)
    if not isinstance(state_dir, str) or not state_dir:
        raise ConfigError("state_dir: must be a path")

    providers = _parse_providers(raw.get("providers") or {})
    models = parse_registry(raw.get("models"), {name: s.timeout_s for name, s in providers.items()})
    return Config(
        host=host,
        port=port,
        api_key_file=Path(key_file).expanduser(),
        state_dir=Path(state_dir).expanduser(),
        providers=providers,
        models=models,
    )


def read_api_key(path: Path) -> str:
    try:
        key = path.read_text().strip()
    except OSError as exc:
        raise ConfigError(f"cannot read api_key_file {path}: {exc.strerror}") from exc
    if not key:
        raise ConfigError(f"api_key_file {path} is empty")
    return key


def _parse_listen(value: Any) -> tuple[str, int]:
    if not isinstance(value, str) or ":" not in value:
        raise ConfigError(f"listen: {value!r} must be 'host:port'")
    host, _, port_text = value.rpartition(":")
    host = host.strip("[]")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ConfigError(f"listen: host {host!r} must be a loopback address")
    if not port_text.isdigit() or not 0 < int(port_text) < 65536:
        raise ConfigError(f"listen: port {port_text!r} must be 1-65535")
    return host, int(port_text)


def _parse_providers(raw: Any) -> dict[str, ProviderSettings]:
    if not isinstance(raw, dict):
        raise ConfigError("providers: must be a mapping")
    unknown = sorted(set(raw) - set(PROVIDERS))
    if unknown:
        raise ConfigError(f"providers: unknown provider(s) {', '.join(map(str, unknown))}; expected {', '.join(PROVIDERS)}")
    settings = {}
    for name in PROVIDERS:
        fields = raw.get(name) or {}
        where = f"providers.{name}"
        if not isinstance(fields, dict):
            raise ConfigError(f"{where}: must be a mapping")
        bad = sorted(set(fields) - _PROVIDER_FIELDS)
        if bad:
            raise ConfigError(f"{where}: unknown field(s) {', '.join(bad)}")
        stop = fields.get("stop_at_percent", DEFAULT_STOP_AT_PERCENT)
        if stop is not None and (not _is_number(stop) or not 0 < stop <= 100):
            raise ConfigError(f"{where}.stop_at_percent: must be a number in (0, 100] or null")
        max_concurrent = fields.get("max_concurrent", DEFAULT_MAX_CONCURRENT)
        if type(max_concurrent) is not int or max_concurrent < 1:
            raise ConfigError(f"{where}.max_concurrent: must be a positive integer")
        settings[name] = ProviderSettings(
            stop_at_percent=stop,
            max_concurrent=max_concurrent,
            queue_timeout_s=_positive(fields, "queue_timeout_s", DEFAULT_QUEUE_TIMEOUT_S, where),
            timeout_s=_positive(fields, "timeout_s", DEFAULT_TIMEOUT_S[name], where),
        )
    return settings


def _positive(fields: dict, key: str, default: float, where: str) -> float:
    value = fields.get(key, default)
    if not _is_number(value) or value <= 0:
        raise ConfigError(f"{where}.{key}: must be a positive number of seconds")
    return float(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
