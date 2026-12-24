"""The record of what was sent to the SuperConductor client.

Each entry is one HTTP request: the path, the exact body, why it was sent, and whether
the client took it. `now` holds the last body the client accepted for each input, so it is
what the client is working from.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from composer.model import READY_WEIGHT

KEEP = 200


class Ledger:
    def __init__(self):
        self._lock = threading.Lock()
        self._entries: deque[dict] = deque(maxlen=KEEP)
        self._n = 0
        self.now: dict[str, dict] = {}   # lane -> {"n", "t", "value"}

    def add(self, path: str, body: dict | None, why: list[str], ok: bool, error: str = "") -> None:
        with self._lock:
            self._n += 1
            entry = {"n": self._n, "t": time.time(), "path": path, "body": body,
                     "summary": summary(path, body), "why": list(dict.fromkeys(why)), "ok": ok, "error": error}
            self._entries.append(entry)
            if ok:
                self._accept(entry)

    def _accept(self, entry: dict) -> None:
        path, body = entry["path"], entry["body"] or {}

        def put(lane: str, value) -> None:
            self.now[lane] = {"n": entry["n"], "t": entry["t"], "value": value}

        if path == "/pattern":
            for lane in ("notes", "drums"):
                if lane in body:
                    put(lane, body[lane])
        elif path == "/controls":
            old = dict((self.now.get("controls") or {}).get("value") or {})
            scales = {**(old.get("cfg_scales") or {}), **(body.get("cfg_scales") or {})}
            put("controls", {**old, **body, "cfg_scales": {k: v for k, v in scales.items() if v is not None}})
        elif path in ("/prompts", "/recipe"):
            put("prompts", {"path": path, "weights": {k: v for k, v in body.items() if v > READY_WEIGHT},
                            "ready": [k for k, v in body.items() if 0 < v <= READY_WEIGHT]})

    def lost(self) -> None:
        """The connection to the server dropped: it starts again from its defaults."""
        with self._lock:
            self.now = {}

    def since(self, n: int) -> dict:
        """The entries after number n, oldest first, and what the client has now."""
        with self._lock:
            return {"last": self._n, "entries": [e for e in self._entries if e["n"] > n], "now": dict(self.now)}


def seconds(frames: int) -> str:
    return f"{frames / 25:.1f} s"


def summary(path: str, body: dict | None) -> str:
    """One line a person can read."""
    body = body or {}
    if path == "/pattern":
        parts = []
        for lane in ("notes", "drums"):
            if lane not in body:
                continue
            value = body[lane]
            if value is None:
                parts.append(f"{lane}: cleared, the model chooses")
                continue
            steps = value["steps"]
            frames = sum(s["frames"] for s in steps)
            kind = "loop" if value["loop"] else "once"
            if lane == "notes":
                what = f"{sum(1 for s in steps if 2 in s['pitches'].values())} attacks"
            else:
                hits = sum(1 for s in steps if s["first"] == 1)
                values = {v for s in steps for v in (s["first"], s["rest"])}
                what = f"{hits} hits" if hits else {(0,): "silent", (-1,): "the model chooses"}.get(tuple(values), "no hits")
            parts.append(f"{lane}: {what}, {kind} of {seconds(frames)}")
        return " · ".join(parts)
    if path == "/controls":
        flat = {k: v for k, v in body.items() if k != "cfg_scales"}
        flat.update({f"cfg_scales.{k}": v for k, v in (body.get("cfg_scales") or {}).items()})
        return " · ".join(f"{k} {'default' if v is None else format(v, 'g')}" for k, v in flat.items())
    weights = [f"{k} {v:g}" for k, v in body.items() if v > READY_WEIGHT] or ["no prompts"]
    ready = sum(1 for v in body.values() if 0 < v <= READY_WEIGHT)
    return " · ".join(weights + ([f"{ready} kept ready"] if ready else []))
