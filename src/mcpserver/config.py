"""Load non-empty dotenv settings from the project and its parent directories."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values


def load_environment() -> None:
    """Load nearest non-empty .env values without overriding process settings."""
    project_directory = Path(__file__).resolve().parents[2]
    for directory in (project_directory, project_directory.parent):
        env_file = directory / ".env"
        if not env_file.is_file():
            continue
        for key, value in dotenv_values(env_file).items():
            if value and not os.getenv(key):
                os.environ[key] = value
