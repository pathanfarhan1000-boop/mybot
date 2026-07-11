"""Append-only log for skipped / rejected signals (forgone alpha tracking)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any


class SkippedSignalsLog:
    """JSONL log of signals that were not traded."""

    def __init__(self, path: str = "data/skipped_signals.jsonl") -> None:
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def log(
        self,
        reason: str,
        regime: str = "",
        price: float | None = None,
        features: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "ts": time.time(),
            "iso": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "regime": regime,
            "price": price,
            "features": features or {},
        }
        with open(self.path, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(entry) + "\n")
