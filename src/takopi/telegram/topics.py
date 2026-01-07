from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..model import EngineId


@dataclass(slots=True)
class TopicRoute:
    path: Path
    engine: EngineId | None = None


def topic_key(chat_id: int, topic_id: int | None) -> str:
    if topic_id is None:
        return str(chat_id)
    return f"{chat_id}.{topic_id}"


def _parse_entry(key: str, raw: Any) -> tuple[str, TopicRoute] | None:
    if not isinstance(raw, dict):
        return None
    path_val = raw.get("path")
    if not isinstance(path_val, str) or not path_val:
        return None
    engine_val = raw.get("engine")
    engine: EngineId | None = None
    if isinstance(engine_val, str) and engine_val.strip():
        engine = EngineId(engine_val.strip())
    return key, TopicRoute(path=Path(path_val), engine=engine)


def load_topic_map(path: Path) -> dict[str, TopicRoute]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except Exception:
        return {}
    routes: dict[str, TopicRoute] = {}
    if not isinstance(raw, dict):
        return routes
    for key, value in raw.items():
        parsed = _parse_entry(str(key), value)
        if parsed is None:
            continue
        route_key, route = parsed
        routes[route_key] = route
    return routes


def save_topic_map(path: Path, routes: dict[str, TopicRoute]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        key: {"path": str(route.path), "engine": route.engine}
        for key, route in routes.items()
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
