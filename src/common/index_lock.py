from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class IndexLockInfo:
    pid: int
    host: str
    acquired_at: float
    acquired_at_iso: str


class IndexLock:
    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._fd: int | None = None

    @staticmethod
    def default(lock_path: str | None = None) -> "IndexLock":
        path = Path(lock_path or os.getenv("INDEX_LOCK_PATH", "data/.index.lock"))
        return IndexLock(path)

    @staticmethod
    def _utc_iso(ts: float) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))

    def acquire(self, blocking: bool = True, timeout_sec: float | None = None, poll_interval: float = 0.2) -> bool:
        start = time.time()
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                now = time.time()
                payload = {
                    "pid": os.getpid(),
                    "host": socket.gethostname(),
                    "acquired_at": now,
                    "acquired_at_iso": self._utc_iso(now),
                }
                os.write(fd, json.dumps(payload, ensure_ascii=True).encode("utf-8"))
                os.fsync(fd)
                self._fd = fd
                return True
            except FileExistsError:
                if not blocking:
                    return False
                if timeout_sec is not None and (time.time() - start) >= float(timeout_sec):
                    return False
                time.sleep(max(0.05, float(poll_interval)))

    def release(self) -> None:
        try:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
        finally:
            try:
                if self.lock_path.exists():
                    self.lock_path.unlink()
            except FileNotFoundError:
                pass

    def is_locked(self) -> bool:
        return self.lock_path.exists()

    def read_info(self) -> dict[str, Any] | None:
        if not self.lock_path.exists():
            return None
        try:
            raw = self.lock_path.read_text(encoding="utf-8").strip()
            if not raw:
                return {}
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            return {"raw": raw}
        except Exception:
            return {"raw": "<unreadable>"}

    def __enter__(self) -> "IndexLock":
        ok = self.acquire(blocking=True, timeout_sec=None)
        if not ok:
            raise RuntimeError("Failed to acquire index lock")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
