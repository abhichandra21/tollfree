"""Model registry: load entries from config and resolve prefixed ids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tollfree import PROVIDERS

MAX_TOKENS_MODES = ("enforced", "hint", "unsupported")

_FIELDS = {"provider", "native", "max_tokens", "thinking", "default_thinking", "json_schema", "images", "timeout_s"}


class ConfigError(ValueError):
    """Raised when the config file or model registry is invalid."""


@dataclass(frozen=True)
class ModelEntry:
    id: str
    provider: str
    native: str
    max_tokens: str
    thinking: tuple[str, ...]
    default_thinking: str
    json_schema: bool
    images: bool
    timeout_s: float


def parse_registry(raw: Any, provider_timeout_s: dict[str, float]) -> dict[str, ModelEntry]:
    """Validate the `models` mapping. `provider_timeout_s` supplies each provider's default timeout_s."""
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("models: must be a non-empty mapping of '<provider>/<model>' ids")
    registry = {}
    for model_id, fields in raw.items():
        registry[model_id] = _parse_entry(model_id, fields, provider_timeout_s)
    return registry


def _parse_entry(model_id: Any, fields: Any, provider_timeout_s: dict[str, float]) -> ModelEntry:
    if not isinstance(model_id, str) or "/" not in model_id:
        raise ConfigError(f"models: id {model_id!r} must be '<provider>/<model>'; bare ids are not allowed")
    prefix, _, name = model_id.partition("/")
    if not prefix or not name or "/" in name or name.strip() != name:
        raise ConfigError(f"models: id {model_id!r} must be '<provider>/<model>' with a non-empty provider and model name")
    if prefix not in PROVIDERS:
        raise ConfigError(f"models: id {model_id!r} has unknown provider {prefix!r}; expected one of {', '.join(PROVIDERS)}")
    where = f"models.{model_id}"
    if not isinstance(fields, dict):
        raise ConfigError(f"{where}: must be a mapping")
    unknown = sorted(set(fields) - _FIELDS)
    if unknown:
        raise ConfigError(f"{where}: unknown field(s) {', '.join(unknown)}")

    provider = _require(fields, "provider", str, where)
    if provider != prefix:
        raise ConfigError(f"{where}.provider: {provider!r} does not match the id prefix {prefix!r}")
    native = _require(fields, "native", str, where)
    if not native:
        raise ConfigError(f"{where}.native: must not be empty")
    max_tokens = _require(fields, "max_tokens", str, where)
    if max_tokens not in MAX_TOKENS_MODES:
        raise ConfigError(f"{where}.max_tokens: {max_tokens!r} must be one of {', '.join(MAX_TOKENS_MODES)}")
    thinking = _require(fields, "thinking", list, where)
    if not thinking or not all(isinstance(level, str) and level for level in thinking):
        raise ConfigError(f"{where}.thinking: must be a non-empty list of level names")
    default_thinking = _require(fields, "default_thinking", str, where)
    if default_thinking not in thinking:
        raise ConfigError(f"{where}.default_thinking: {default_thinking!r} is not in thinking {thinking}")
    json_schema = _require(fields, "json_schema", bool, where)
    images = _require(fields, "images", bool, where)
    timeout_s = fields.get("timeout_s", provider_timeout_s[provider])
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        raise ConfigError(f"{where}.timeout_s: must be a positive number of seconds")

    return ModelEntry(
        id=model_id,
        provider=provider,
        native=native,
        max_tokens=max_tokens,
        thinking=tuple(thinking),
        default_thinking=default_thinking,
        json_schema=json_schema,
        images=images,
        timeout_s=float(timeout_s),
    )


def _require(fields: dict, key: str, kind: type, where: str) -> Any:
    if key not in fields:
        raise ConfigError(f"{where}: missing required field {key}")
    value = fields[key]
    # bool is a subclass of int; keep the check exact so `json_schema: 1` is rejected.
    if type(value) is not kind:
        raise ConfigError(f"{where}.{key}: must be a {kind.__name__}")
    return value
