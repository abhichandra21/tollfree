import copy
import subprocess
import sys
from pathlib import Path

import pytest

from tollfree.config import load_config, parse_config, read_api_key
from tollfree.models import ConfigError

EXAMPLE = Path(__file__).resolve().parent.parent / "config.example.yaml"

# A sample registry entry, used as test data only.
SONNET = {
    "provider": "claude",
    "native": "claude-sonnet-5-5",
    "max_tokens": "enforced",
    "thinking": ["off", "low", "medium", "high"],
    "default_thinking": "off",
    "json_schema": True,
    "images": True,
    "timeout_s": 300,
}


def base(**overrides):
    raw = {"api_key_file": "keyfile", "models": {"claude/sonnet-5-5": copy.deepcopy(SONNET)}}
    raw.update(overrides)
    return raw


def test_example_config_loads():
    config = load_config(EXAMPLE)
    assert set(config.models) == {"claude/haiku-5-5", "claude/sonnet-5-5", "codex/gpt-5.6-luna"}
    entry = config.models["claude/sonnet-5-5"]
    assert entry.thinking == ("low", "medium", "high", "xhigh", "max")
    assert entry.default_thinking == "low"
    assert config.models["codex/gpt-5.6-luna"].max_tokens == "hint"
    assert (config.host, config.port) == ("127.0.0.1", 8096)


def test_unquoted_off_in_yaml_is_a_string(tmp_path):
    # YAML 1.1 reads a bare `off` as False; the loader must keep the design's `thinking: [off, ...]`.
    path = tmp_path / "config.yaml"
    path.write_text(
        "api_key_file: keyfile\n"
        "models:\n"
        "  codex/m:\n"
        "    provider: codex\n"
        "    native: m\n"
        "    max_tokens: hint\n"
        "    thinking: [off, low]\n"
        "    default_thinking: off\n"
        "    json_schema: true\n"
        "    images: false\n"
    )
    entry = load_config(path).models["codex/m"]
    assert entry.thinking == ("off", "low")
    assert entry.default_thinking == "off"


def test_defaults():
    config = parse_config(base())
    assert (config.host, config.port) == ("127.0.0.1", 8096)
    assert {n: s.timeout_s for n, s in config.providers.items()} == {"claude": 300, "codex": 300, "agy": 600}
    for settings in config.providers.values():
        assert settings.stop_at_percent == 80
        assert settings.max_concurrent == 1
        assert settings.queue_timeout_s == 60


def test_model_timeout_defaults_to_provider_timeout():
    entry = dict(SONNET, provider="agy")
    del entry["timeout_s"]
    config = parse_config(base(models={"agy/gemini-x": entry}))
    assert config.models["agy/gemini-x"].timeout_s == 600


def test_stop_at_percent_null_turns_cutoff_off():
    config = parse_config(base(providers={"codex": {"stop_at_percent": None}}))
    assert config.providers["codex"].stop_at_percent is None


@pytest.mark.parametrize("bad_id", ["sonnet-5-5", "claude-sonnet-5-5", "claude/", "/sonnet", "claude/a/b"])
def test_bare_or_malformed_id_fails(bad_id):
    with pytest.raises(ConfigError, match="provider>/<model"):
        parse_config(base(models={bad_id: SONNET}))


def test_unknown_provider_in_id_fails():
    with pytest.raises(ConfigError, match="unknown provider 'openai'"):
        parse_config(base(models={"openai/gpt-x": dict(SONNET, provider="openai")}))


def test_provider_field_must_match_prefix():
    with pytest.raises(ConfigError, match="does not match"):
        parse_config(base(models={"codex/sonnet": SONNET}))


def test_unknown_provider_settings_section_fails():
    with pytest.raises(ConfigError, match="unknown provider"):
        parse_config(base(providers={"gemini": {}}))


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("max_tokens", "sometimes", "max_tokens"),
        ("default_thinking", "max", "default_thinking"),
        ("thinking", [], "thinking"),
        ("json_schema", "yes", "json_schema"),
        ("timeout_s", 0, "timeout_s"),
        ("surprise", 1, "unknown field"),
    ],
)
def test_bad_entry_fields_fail(field, value, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(base(models={"claude/sonnet-5-5": dict(SONNET, **{field: value})}))


def test_missing_entry_field_fails():
    entry = dict(SONNET)
    del entry["native"]
    with pytest.raises(ConfigError, match="missing required field native"):
        parse_config(base(models={"claude/sonnet-5-5": entry}))


@pytest.mark.parametrize("listen", ["0.0.0.0:8096", "192.0.2.1:8096", "example.com:80", "127.0.0.1:0", "8096"])
def test_listen_must_be_loopback_host_port(listen):
    with pytest.raises(ConfigError, match="listen"):
        parse_config(base(listen=listen))


def test_unknown_top_level_field_fails():
    with pytest.raises(ConfigError, match="unknown field"):
        parse_config(base(fallback="paid"))


def test_unknown_provider_fails_from_yaml_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(EXAMPLE.read_text().replace("claude/sonnet-5-5:", "bard/sonnet-5-5:"))
    with pytest.raises(ConfigError, match="unknown provider 'bard'"):
        load_config(path)


def test_read_api_key(tmp_path):
    key = tmp_path / "key"
    key.write_text("secret-value\n")
    assert read_api_key(key) == "secret-value"
    key.write_text("  \n")
    with pytest.raises(ConfigError, match="empty"):
        read_api_key(key)


def test_cli_exits_nonzero_on_bad_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(EXAMPLE.read_text().replace("claude/sonnet-5-5:", "sonnet-5-5:"))
    proc = subprocess.run([sys.executable, "-m", "tollfree", "--config", str(path)], capture_output=True, text=True)
    assert proc.returncode == 2
    assert "bare ids are not allowed" in proc.stderr
