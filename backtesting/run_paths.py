from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

CACHE_ROOT = Path("data/cache")


def make_run_id(timestamp: datetime | None = None) -> str:
    """Return a compact timestamp run id for grouping run artifacts."""
    value = timestamp or datetime.now()
    return f"run_{value.strftime('%Y%m%d_%H%M%S')}"


def default_market_cache_db() -> Path:
    return CACHE_ROOT / "market" / "algotrade.db"


def default_llm_cache_path() -> Path:
    return CACHE_ROOT / "llm" / "analyst_llm_cache.json"


def historical_replay_run_dir(
    symbol: str,
    start: str,
    end: str,
    run_id: str | None = None,
) -> Path:
    return (
        CACHE_ROOT
        / "runs"
        / "historical_replay"
        / sanitize_path_part(symbol)
        / date_range_key(start, end)
        / sanitize_path_part(run_id or make_run_id())
    )


def ablation_run_dir(
    symbol: str,
    start: str,
    end: str,
    run_id: str | None = None,
) -> Path:
    return (
        CACHE_ROOT
        / "runs"
        / "ablation"
        / sanitize_path_part(symbol)
        / date_range_key(start, end)
        / sanitize_path_part(run_id or make_run_id())
    )


def config_jsonable(values: dict[str, Any]) -> dict[str, Any]:
    """Convert config dictionaries containing paths/datetimes into JSON-safe values."""
    converted: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, Path):
            converted[key] = str(value)
        elif isinstance(value, datetime):
            converted[key] = value.isoformat()
        else:
            converted[key] = value
    return converted


def date_range_key(start: str, end: str) -> str:
    return f"{sanitize_path_part(start)}_to_{sanitize_path_part(end)}"


def sanitize_path_part(value: object) -> str:
    text = str(value).strip().upper() if str(value).strip().isalpha() else str(value).strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = text.strip("._-")
    return text or "unknown"
