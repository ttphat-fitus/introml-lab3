"""Configuration loading and repository path helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when a project configuration is missing or inconsistent."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = repository_root() / config_path
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file not found: {config_path}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration must be a YAML mapping: {config_path}")
    data["_config_path"] = str(config_path)
    return data


def configured_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    env_root = os.environ.get("LAB3_DATA_DIR")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return (repository_root() / path).resolve()
