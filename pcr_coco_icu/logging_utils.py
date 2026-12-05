from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional


def json_dumps(obj: Any) -> str:
    """Serialize to JSON with stable sort and separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class JSONLogger:
    """Structured JSON logger writing to a file or capturing in memory.

    If `path` is provided, logs append to the file; otherwise, they are stored
    in `buffer` for retrieval by tests/simulator.
    """

    def __init__(self, path: Optional[str] = None) -> None:
        self._path = Path(path) if path else None
        self._buffer: list[str] = []

    def log(self, record: Dict[str, Any]) -> None:
        payload = json_dumps(record)
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as f:
                f.write(payload + "\n")
        else:
            self._buffer.append(payload)

    def buffer(self) -> list[str]:
        return list(self._buffer)

    def flush(self) -> None:
        self._buffer.clear()

