"""Run tollfree: python -m tollfree --config <path>."""

from __future__ import annotations

import argparse
import logging
import sys

import uvicorn

from tollfree.app import create_app
from tollfree.config import Config, load_config, read_api_key
from tollfree.guard import Guard
from tollfree.models import ConfigError
from tollfree.providers import claude
from tollfree.providers.codex import CodexProvider


def build_providers(config: Config) -> tuple[Guard, dict]:
    """One guard for the whole process, shared by the providers and /health."""
    guard = Guard()
    guard.add_scope(claude.SCOPE, provider="claude", stop_at_percent=config.providers["claude"].stop_at_percent)
    # codex output carries no usage data, so its cutoff is inactive.
    guard.add_scope("codex", provider="codex", stop_at_percent=config.providers["codex"].stop_at_percent, reports_usage=False)
    providers = {
        "claude": claude.ClaudeProvider(config.state_dir / "claude", guard),
        "codex": CodexProvider(config.state_dir / "codex"),
    }
    return guard, providers


def main() -> int:
    parser = argparse.ArgumentParser(prog="tollfree")
    parser.add_argument("--config", required=True, help="path to the YAML config file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(levelname)s %(name)s %(message)s")
    try:
        config = load_config(args.config)
        guard, providers = build_providers(config)
        app = create_app(config, read_api_key(config.api_key_file), providers, guard)
    except ConfigError as exc:
        print(f"tollfree: {exc}", file=sys.stderr)
        return 2
    uvicorn.run(app, host=config.host, port=config.port, log_config=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
