from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass
class Settings:
    """Global configuration for the agentic_ai package."""

    openai_api_key: str
    openai_model: str = "gpt-4.1-mini"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    # Load from .env if present
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it in your environment or in a .env file."
        )

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    return Settings(openai_api_key=api_key, openai_model=model)

