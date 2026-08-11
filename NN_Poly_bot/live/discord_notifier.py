"""
Discord webhook notifier for the PolyBot live trader.

Sends trade alerts, settlements, and periodic 12-hour bankroll charts.

Config: set DISCORD_WEBHOOK_URL environment variable to your webhook URL.

Dependencies (optional but needed for charts):
  pip install requests matplotlib
"""
from __future__ import annotations

import io
import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    _HAS_MATPLOTLIB = True
except ImportError:
    _HAS_MATPLOTLIB = False


class DiscordNotifier:
    """Posts live-trader events to a Discord channel via webhook."""

    def __init__(
        self,
        webhook_url: str,
        history_file: Path,
        bot_label: str = "Live Trader",
    ) -> None:
        self.webhook_url = webhook_url
        self.history_file = Path(history_file)
        self.bot_label = bot_label
        self._stop_event = threading.Event()
        self._chart_thread: Optional[threading.Thread] = None

        if not _HAS_REQUESTS:
            print("[Discord] WARNING: 'requests' not installed — notifications disabled.")
        if not _HAS_MATPLOTLIB:
            print("[Discord] WARNING: 'matplotlib' not installed — chart sending disabled.")

    # ── Internal HTTP helper ───────────────────────────────────────────────────

    def _post(self, payload: dict, files: Optional[dict] = None) -> bool:
        if not _HAS_REQUESTS:
            return False
        try:
            if files:
                resp = requests.post(
                    self.webhook_url,
                    data={"payload_json": json.dumps(payload)},
                    files=files,
                    timeout=10,
                )
            else:
                resp = requests.post(self.webhook_url, json=payload, timeout=10)
            return resp.status_code in (200, 204)
        except Exception as exc:
            print(f"[Discord] POST failed: {exc}")
            return False

    # ── Public notify methods ──────────────────────────────────────────────────

    def notify_trade(
        self,
        direction: str,
        slug: str,
        price: float,
        shares: float,
        cost: float,
        bankroll: float,
    ) -> None:
        """Send an embed when a trade order is placed."""
        is_long = direction == "LONG"
        color = 0x00CC44 if is_long else 0x5599FF
        icon = "BUY YES" if is_long else "BUY NO"
        title = f"{icon}  Order Placed"

        embed = {
            "title": title,
            "color": color,
            "fields": [
                {"name": "Market", "value": f"`{slug}`", "inline": False},
                {"name": "Direction", "value": direction, "inline": True},
                {"name": "Price", "value": f"{price:.4f}", "inline": True},
                {"name": "Shares", "value": f"{shares:.1f}", "inline": True},
                {"name": "Cost", "value": f"${cost:.2f}", "inline": True},
                {"name": "Bankroll", "value": f"${bankroll:.2f}", "inline": True},
            ],
            "footer": {"text": self.bot_label},
            "timestamp": datetime.utcnow().isoformat(),
        }
        threading.Thread(
            target=self._post, args=({"embeds": [embed]},), daemon=True
        ).start()

    def notify_settlement(
        self,
        slug: str,
        direction: str,
        invested: float,
        payout: float,
        pnl: float,
        bankroll: float,
    ) -> None:
        """Send an embed when a market settles."""
        won = pnl >= 0
        color = 0x00CC44 if won else 0xFF3333
        icon = "WIN" if won else "LOSS"

        embed = {
            "title": f"{icon}  Market Settled",
            "color": color,
            "fields": [
                {"name": "Market", "value": f"`{slug}`", "inline": False},
                {"name": "Direction", "value": direction, "inline": True},
                {"name": "Invested", "value": f"${invested:.2f}", "inline": True},
                {"name": "Payout", "value": f"${payout:.2f}", "inline": True},
                {"name": "PnL", "value": f"${pnl:+.2f}", "inline": True},
                {"name": "Bankroll", "value": f"${bankroll:.2f}", "inline": True},
            ],
            "footer": {"text": self.bot_label},
            "timestamp": datetime.utcnow().isoformat(),
        }
        threading.Thread(
            target=self._post, args=({"embeds": [embed]},), daemon=True
        ).start()

    def send_bankroll_chart(self) -> None:
        """Generate and post a 12-hour bankroll chart as a PNG attachment."""
        if not _HAS_MATPLOTLIB:
            return
        if not self.history_file.exists():
            return

        cutoff = time.time() - 12 * 3600
        times = []
        balances = []

        try:
            for line in self.history_file.read_text("utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    ts = float(obj.get("ts", 0))
                    if ts >= cutoff:
                        times.append(datetime.utcfromtimestamp(ts))
                        balances.append(float(obj.get("balance", 0)))
                except Exception:
                    continue
        except Exception:
            return

        if len(times) < 2:
            return

        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#1e1e2e")
        ax.set_facecolor("#1e1e2e")

        line_color = "#00cc44" if balances[-1] >= balances[0] else "#ff4444"
        ax.plot(times, balances, color=line_color, linewidth=2)
        ax.fill_between(times, balances, balances[0], alpha=0.15, color=line_color)
        ax.axhline(y=balances[0], color="#666666", linewidth=0.8, linestyle="--")

        pnl = balances[-1] - balances[0]
        pct = pnl / balances[0] * 100 if balances[0] > 0 else 0.0
        ax.set_title(
            f"{self.bot_label}  |  ${balances[-1]:.2f}  ({pct:+.1f}%)  |  12h window",
            color="white",
            fontsize=12,
            pad=10,
        )
        ax.set_ylabel("USDC", color="#aaaaaa")
        ax.tick_params(colors="#aaaaaa")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        fig.autofmt_xdate()

        for spine in ax.spines.values():
            spine.set_color("#333333")

        buf = io.BytesIO()
        fig.tight_layout()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), dpi=120)
        plt.close(fig)
        buf.seek(0)

        embed_color = 0x00CC44 if pnl >= 0 else 0xFF3333
        payload = {
            "embeds": [
                {
                    "title": f"12h Bankroll  |  ${balances[-1]:.2f}  ({pct:+.1f}%)",
                    "color": embed_color,
                    "image": {"url": "attachment://bankroll.png"},
                    "footer": {"text": self.bot_label},
                    "timestamp": datetime.utcnow().isoformat(),
                }
            ]
        }
        self._post(payload, files={"file": ("bankroll.png", buf, "image/png")})

    # ── Background chart loop ──────────────────────────────────────────────────

    def start_chart_loop(self, interval_seconds: int = 300) -> None:
        """Start a daemon thread that posts a bankroll chart every interval_seconds."""

        def _loop() -> None:
            time.sleep(30)  # Short delay after startup before first chart
            while not self._stop_event.is_set():
                try:
                    self.send_bankroll_chart()
                except Exception as exc:
                    print(f"[Discord] Chart error: {exc}")
                self._stop_event.wait(interval_seconds)

        self._chart_thread = threading.Thread(target=_loop, daemon=True, name="DiscordChartThread")
        self._chart_thread.start()

    def stop(self) -> None:
        """Signal the chart loop to stop."""
        self._stop_event.set()
