"""Heartbeat watchdog with coarse module restart hooks."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from utils.logger import get_logger

log = get_logger("health_monitor")


class HealthMonitor:
    """Supervise long-running threads and emit Telegram alerts on stalls."""

    def __init__(self, telegram_bot: Any, check_interval: int = 30) -> None:
        self.modules: dict[str, dict[str, Any]] = {}
        self.telegram = telegram_bot
        self.check_interval = check_interval
        self._watchdog: threading.Thread | None = None
        self._shutdown = threading.Event()

    def register(
        self,
        name: str,
        factory: Callable[[], None],
        stop: Callable[[], None] | None = None,
    ) -> None:
        """
        Register a blocking factory that should run inside its own thread.

        Args:
            name: Logical module name.
            factory: Callable that runs the subsystem (typically blocking).
            stop: Optional graceful shutdown invoked before restart.
        """

        self.modules[name] = {
            "factory": factory,
            "stop": stop,
            "last_alive": time.time(),
            "thread": None,
        }

    def heartbeat(self, name: str) -> None:
        """Mark ``name`` alive (call periodically from that subsystem)."""

        if name in self.modules:
            self.modules[name]["last_alive"] = time.time()

    def _spawn(self, name: str) -> None:
        meta = self.modules[name]

        def runner() -> None:
            log.info("Starting supervised thread %s", name)
            while not self._shutdown.is_set():
                try:
                    meta["factory"]()
                except Exception as exc:
                    log.error("Module %s crashed: %s", name, exc, exc_info=True)
                    try:
                        self.telegram.send_error_alert(f"{name} crashed: {exc}")
                    except Exception:
                        pass
                time.sleep(2)

        t = threading.Thread(target=runner, daemon=True, name=f"mod_{name}")
        meta["thread"] = t
        t.start()

    def _restart(self, name: str) -> None:
        meta = self.modules[name]
        stop = meta.get("stop")
        if callable(stop):
            try:
                stop()
            except Exception as exc:
                log.error("Stop hook failed for %s: %s", name, exc, exc_info=True)
        time.sleep(2)

    def start(self) -> None:
        """Spawn supervised threads and watchdog."""

        for name in self.modules:
            self._spawn(name)

        def watch() -> None:
            stale_after = 600.0
            while not self._shutdown.wait(self.check_interval):
                now = time.time()
                for name, meta in self.modules.items():
                    if now - float(meta["last_alive"]) > stale_after:
                        log.warning(
                            "%s heartbeat stale > %ds — restarting",
                            name,
                            int(stale_after),
                        )
                        self._restart(name)
                        meta["last_alive"] = time.time()

        self._watchdog = threading.Thread(target=watch, daemon=True, name="health_watchdog")
        self._watchdog.start()

    def stop(self) -> None:
        """Signal watchdog shutdown."""

        self._shutdown.set()
