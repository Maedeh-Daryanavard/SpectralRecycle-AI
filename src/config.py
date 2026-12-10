
"""Configuration utilities for SpectralRecycle AI."""

from pathlib import Path
from typing import Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str) -> Path:
    """Resolve absolute or project-relative paths."""

    path = Path(path).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def load_config(
    config_path: Optional[str] = None
) -> dict:
    """Load project configuration from a YAML file."""

    if config_path is None:

        local_config = (
            PROJECT_ROOT / "configs" / "config.local.yaml"
        )

        default_config = (
            PROJECT_ROOT / "configs" / "config.yaml"
        )

        config_path = (
            local_config
            if local_config.exists()
            else default_config
        )

    else:
        config_path = resolve_path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid configuration file.")

    return config


def create_output_directories(config: dict) -> None:
    """Create project output directories."""

    for directory in config["paths"].values():

        output_path = resolve_path(directory)

        output_path.mkdir(
            parents=True,
            exist_ok=True
        )
