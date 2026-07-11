"""Telegram alerts and interactive command handling."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

import requests

from config import Config
from utils.logger import get_logger

log = get_logger("telegram")

# Long-poll: Telegram holds the connection up to this many seconds.
_POLL_TIMEOUT_SEC = 25
# HTTP read timeout must exceed poll timeout or getUpdates always times out.
_HTTP_CONNECT_SEC = 10
_HTTP_READ_SEC = _POLL_TIMEOUT_SEC + 15


class TelegramBot:
    """Outgoing alerts plus lightweight command polling."""

    COMMANDS: dict[str, str] = {
        "/status": "Show bot status, current positions, daily P&L",
        "/pause": "Pause signal generation (emergency stop)",
        "/resume": "Resume signal generation",
        "/trades": "Show today's trade log",
        "/price": "Get current XAU/USD price",
        "/moon": "Get current lunar phase data",
        "/news": "Get latest sentiment score + top headlines",
        "/risk": "Show current risk stats (daily P&L, positions)",
        "/goal": "Show $100 → $3000 growth progress",
        "/nextmoon": "Show next full/new moon dates",
        "/help": "List all commands",
        "/start": "Connect this chat to the bot",
    }

    def __init__(
        self,
        cfg: Config,
        bot_state: dict[str, Any],
        price_getter: Callable[[], float | None] | None = None,
        astro_getter: Callable[[], dict[str, Any]] | None = None,
        news_getter: Callable[[], dict[str, Any]] | None = None,
        moon_events_getter: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.state = bot_state
        self._chat_id = cfg.TELEGRAM_CHAT_ID.strip()
        self.last_update_id = 0
        self._running = False
        self._poll_thread: threading.Thread | None = None
        self._chat_warned = False
        self._price_getter = price_getter or (lambda: None)
        self._astro_getter = astro_getter or (lambda: {})
        self._news_getter = news_getter or (lambda: {})
        self._moon_events_getter = moon_events_getter or (lambda: [])

    def _timeouts(self, long_poll: bool = False) -> tuple[float, float]:
        read = _HTTP_READ_SEC if long_poll else float(self.cfg.HTTP_TIMEOUT_SEC)
        return (_HTTP_CONNECT_SEC, read)

    def _request(
        self,
        method: str,
        *,
        params: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        long_poll: bool = False,
    ) -> dict[str, Any]:
        if not self.cfg.TELEGRAM_TOKEN:
            return {}
        url = f"https://api.telegram.org/bot{self.cfg.TELEGRAM_TOKEN}/{method}"
        try:
            if data is not None:
                resp = requests.post(url, data=data, timeout=self._timeouts(long_poll))
            else:
                resp = requests.get(url, params=params or {}, timeout=self._timeouts(long_poll))
            body = resp.json() if resp.content else {}
            if not resp.ok or not body.get("ok", True):
                desc = body.get("description", resp.text[:200])
                log.warning("Telegram %s failed (%s): %s", method, resp.status_code, desc)
                return {"ok": False, "description": desc, "error_code": body.get("error_code")}
            return body
        except requests.exceptions.Timeout:
            if long_poll:
                return {"ok": True, "result": []}
            log.warning("Telegram %s timed out", method)
            return {}
        except Exception as exc:
            log.warning("Telegram %s error: %s", method, exc)
            return {}

    def _default_chat(self) -> str:
        return self._chat_id or self.cfg.TELEGRAM_CHAT_ID

    def _chat_id_hint(self) -> str:
        return (
            "Telegram chat not linked yet.\n"
            "1) Open your bot in Telegram\n"
            "2) Tap START or send /start\n"
            "3) Confirm TELEGRAM_CHAT_ID in .env matches @userinfobot\n"
            "4) Restart: python main.py"
        )

    def discover_chat_id(self) -> str | None:
        """Use pending getUpdates to learn chat id after user sends /start."""
        data = self._request(
            "getUpdates",
            params={"offset": self.last_update_id + 1, "limit": 10},
        )
        for upd in data.get("result", []) or []:
            self.last_update_id = max(self.last_update_id, int(upd["update_id"]))
            msg = upd.get("message") or upd.get("edited_message") or {}
            chat = msg.get("chat") or {}
            cid = chat.get("id")
            if cid is not None:
                return str(cid)
        return None

    def verify_connection(self) -> bool:
        """Validate token and chat on startup; log actionable hints."""
        if not self.cfg.TELEGRAM_TOKEN:
            log.info("Telegram disabled (no TELEGRAM_TOKEN).")
            return False

        me = self._request("getMe")
        if not me.get("ok"):
            log.error("Invalid TELEGRAM_TOKEN — recreate bot via @BotFather")
            return False

        username = (me.get("result") or {}).get("username", "?")
        chat_id = self._chat_id
        if not chat_id:
            found = self.discover_chat_id()
            if found:
                log.info("Auto-detected TELEGRAM_CHAT_ID=%s from recent /start", found)
                self._chat_id = found
                chat_id = found
            else:
                log.warning(
                    "TELEGRAM_CHAT_ID empty. Open @%s → START, then set chat id in .env",
                    username,
                )
                return False

        test = self._request(
            "sendMessage",
            data={"chat_id": chat_id, "text": "✅ XAU bot connected. Send /help for commands."},
        )
        if test.get("ok"):
            log.info("Telegram connected (@%s → chat %s)", username, chat_id)
            return True

        desc = str(test.get("description", ""))
        if "chat not found" in desc.lower():
            found = self.discover_chat_id()
            if found and found != chat_id:
                log.warning(
                    "TELEGRAM_CHAT_ID=%s invalid; detected %s from /start — update .env",
                    chat_id,
                    found,
                )
            elif not self._chat_warned:
                log.warning(self._chat_id_hint())
                self._chat_warned = True
        return False

    def send_message(self, chat_id: str, text: str) -> bool:
        """Send plain-text Telegram message."""

        if not self.cfg.TELEGRAM_TOKEN or not chat_id:
            log.warning("Telegram not configured; skipping send_message")
            return False
        body = self._request(
            "sendMessage",
            data={"chat_id": chat_id.strip(), "text": text[:4000]},
        )
        if body.get("ok"):
            return True
        desc = str(body.get("description", ""))
        if "chat not found" in desc.lower() and not self._chat_warned:
            log.warning(self._chat_id_hint())
            self._chat_warned = True
        return False

    def send_signal_alert(self, signal: dict[str, Any]) -> None:
        """Notify configured chat about a fresh setup."""

        qty_lbl = signal.get("qty_label", "units")
        fill = signal.get("fill_entry", signal.get("entry"))
        smc = signal.get("smc") or {}
        smc_line = ""
        if smc:
            smc_line = (
                f"\nSMC: {smc.get('bias', '?')} | {smc.get('entry_tf', '?')} | "
                f"{', '.join(smc.get('reasons', []))}"
            )
        msg = (
            f"🔔 XAU/USD {signal.get('mode', 'signal').upper()} {signal.get('direction')} "
            f"score {signal.get('score')}\n"
            f"Fill {fill:.2f} | SL {signal.get('sl'):.2f}\n"
            f"T1 {signal.get('t1'):.2f} | T2 {signal.get('t2'):.2f} | "
            f"{signal.get('qty')} {qty_lbl}"
            f"{smc_line}"
        )
        self.send_message(self._default_chat(), msg)

    def send_daily_summary(self, stats: dict[str, Any]) -> None:
        """End-of-day recap."""

        self.send_message(
            self._default_chat(),
            f"📊 Daily summary:\n{json.dumps(stats, indent=2, default=str)}",
        )

    def send_error_alert(self, error: str) -> None:
        """Operational error path."""

        self.send_message(self._default_chat(), f"⚠️ Error: {error[:3500]}")

    def send_risk_alert(self, message: str) -> None:
        """Risk-specific banner."""

        self.send_message(self._default_chat(), f"🛑 Risk: {message}")

    def send_moon_report(self, astro_data: dict[str, Any]) -> None:
        """Moon dashboard."""

        self.send_message(
            self._default_chat(),
            f"🌙 Moon report:\n{json.dumps(astro_data, indent=2, default=str)}",
        )

    def send_news_briefing(self, sentiment: dict[str, Any]) -> None:
        """News / sentiment snapshot."""

        self.send_message(
            self._default_chat(),
            f"📰 News sentiment:\n{json.dumps(sentiment, indent=2, default=str)}",
        )

    def handle_command(self, command: str, chat_id: str) -> None:
        """Dispatch Telegram commands."""

        cmd = command.split()[0].lower().strip()
        if cmd in {"/start", "/help"}:
            if cmd == "/start":
                self.send_message(
                    chat_id,
                    "✅ Connected! Paper XAU/USD bot is running.\nSend /help for commands.",
                )
            lines = "\n".join(f"{k}: {v}" for k, v in self.COMMANDS.items() if k != "/start")
            self.send_message(chat_id, f"Commands:\n{lines}")
        elif cmd == "/status":
            cap = float(self.state.get("capital", self.cfg.CAPITAL))
            prog = self.cfg.growth_progress(cap)
            body = {
                "paused": self.state.get("is_paused"),
                "goal_reached": self.state.get("goal_reached", False),
                "daily_pnl": self.state.get("daily_pnl"),
                "daily_trades": self.state.get("daily_trades"),
                "open_positions": len(self.state.get("open_positions", [])),
                "capital": cap,
                "target": prog["target"],
                "progress_pct": round(prog["pct"], 1),
            }
            self.send_message(chat_id, json.dumps(body, indent=2))
        elif cmd == "/pause":
            self.state["is_paused"] = True
            self.send_message(chat_id, "Paused signal generation.")
        elif cmd == "/resume":
            self.state["is_paused"] = False
            self.send_message(chat_id, "Resumed signal generation.")
        elif cmd == "/trades":
            self.send_message(
                chat_id,
                json.dumps(self.state.get("open_positions", [])[-10:], indent=2, default=str),
            )
        elif cmd == "/price":
            px = self._price_getter()
            self.send_message(chat_id, f"Last price: {px}")
        elif cmd == "/moon":
            self.send_moon_report(self._astro_getter())
        elif cmd == "/news":
            self.send_news_briefing(self._news_getter())
        elif cmd == "/risk":
            msg = (
                f"Daily PnL: {self.state.get('daily_pnl')}\n"
                f"Daily trades: {self.state.get('daily_trades')}\n"
                f"Capital: {self.state.get('capital')}"
            )
            self.send_message(chat_id, msg)
        elif cmd == "/goal":
            cap = float(self.state.get("capital", self.cfg.CAPITAL))
            p = self.cfg.growth_progress(cap)
            self.send_message(
                chat_id,
                f"🎯 Growth goal\n"
                f"Start: ${p['start']:,.2f}\n"
                f"Now:   ${p['current']:,.2f}\n"
                f"Target: ${p['target']:,.2f}\n"
                f"Progress: {p['pct']:.1f}%\n"
                f"Remaining: ${p['remaining']:,.2f}",
            )
        elif cmd == "/nextmoon":
            ev = self._moon_events_getter()
            self.send_message(chat_id, json.dumps(ev[:6], indent=2))
        else:
            self.send_message(chat_id, "Unknown command. Try /help")

    def _poll_loop(self) -> None:
        while self._running:
            if not self.cfg.TELEGRAM_TOKEN:
                time.sleep(10)
                continue
            try:
                data = self._request(
                    "getUpdates",
                    params={"offset": self.last_update_id + 1, "timeout": _POLL_TIMEOUT_SEC},
                    long_poll=True,
                )
                for upd in data.get("result", []) or []:
                    self.last_update_id = max(self.last_update_id, int(upd["update_id"]))
                    msg = upd.get("message") or upd.get("edited_message") or {}
                    text = msg.get("text") or ""
                    chat = msg.get("chat") or {}
                    chat_id = str(chat.get("id") or self._default_chat())
                    if text.startswith("/"):
                        self.handle_command(text, chat_id)
            except Exception as exc:
                log.warning("Polling error: %s", exc)
            time.sleep(1)

    def start_polling(self) -> None:
        """Launch background polling thread."""

        if self._running:
            return
        if not self.cfg.TELEGRAM_TOKEN:
            log.info("Telegram polling not started (no TELEGRAM_TOKEN).")
            return
        self._running = True
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="telegram_poll",
        )
        self._poll_thread.start()

    def stop_polling(self) -> None:
        """Stop polling loop."""

        self._running = False
