import type { BotState } from "../types/bot";
import PositionValueChart from "./PositionValueChart";
import BtcPriceChart from "./BtcPriceChart";
import PositionSidebar from "./PositionSidebar";

interface Props {
  bot: BotState;
}

export default function BotCard({ bot }: Props) {
  const retPct = ((bot.balance - bot.starting_balance) / bot.starting_balance) * 100;
  const retPos = retPct >= 0;
  const { session_stats: s, current_market: m } = bot;
  const pf = s.profit_factor;

  return (
    <div
      style={{
        background: "var(--surface)",
        border: "1px solid var(--border)",
        opacity: bot.online === false ? 0.5 : 1,
      }}
      className="rounded-2xl shadow-sm overflow-hidden"
    >
      {/* Header */}
      <div
        style={{ borderBottom: "1px solid var(--border)", background: "var(--surface-2)", padding: "0.75rem 1rem" }}
        className="flex items-center justify-between flex-wrap gap-2"
      >
        <div className="flex items-center gap-2">
          <div
            style={{
              width: 8, height: 8, borderRadius: "50%",
              background: bot.online === false ? "var(--muted)" : "var(--green)",
            }}
          />
          <span style={{ fontWeight: 600, color: "var(--text)" }}>{bot.label}</span>
          <span style={{ color: "var(--muted)", fontSize: "0.75rem" }}>#{bot.bot_id}</span>
          {m && (
            <span style={{ color: "var(--muted)", fontSize: "0.78rem" }}>
              — {m.title}
            </span>
          )}
        </div>
        <div className="flex items-center gap-4 text-sm">
          <span style={{ fontWeight: 700, color: "var(--text)" }}>${bot.balance.toFixed(2)}</span>
          <span style={{ color: retPos ? "var(--green)" : "var(--red)", fontWeight: 600 }}>
            {retPos ? "+" : ""}{retPct.toFixed(1)}%
          </span>
          <span style={{ color: "var(--muted)" }}>
            PF: {pf > 0 ? pf.toFixed(2) : "--"} &nbsp;|&nbsp; {s.n_trades}T
          </span>
        </div>
      </div>

      {/* Body */}
      <div className="flex gap-0" style={{ padding: "0.75rem 1rem" }}>
        {/* Charts */}
        <div className="flex-1 flex flex-col gap-3 min-w-0">
          <div>
            <div style={{ color: "var(--muted)", fontSize: "0.72rem", marginBottom: 4 }}>Position Value</div>
            <PositionValueChart history={m?.position_history ?? []} />
          </div>
          <div>
            <div style={{ color: "var(--muted)", fontSize: "0.72rem", marginBottom: 4 }}>BTC Price</div>
            <BtcPriceChart history={m?.btc_history ?? []} entryPrice={m?.btc_entry_price ?? null} />
          </div>
        </div>

        {/* Open positions sidebar */}
        <div style={{ width: 150, flexShrink: 0, paddingLeft: "0.75rem", borderLeft: "1px solid var(--border)", marginLeft: "0.75rem" }}>
          <div style={{ color: "var(--muted)", fontSize: "0.72rem", marginBottom: 6 }}>Open Positions</div>
          <PositionSidebar positions={m?.open_positions ?? []} />
        </div>
      </div>

      {/* Stats footer */}
      <div
        style={{ borderTop: "1px solid var(--border)", padding: "0.5rem 1rem", fontSize: "0.75rem", color: "var(--muted)" }}
        className="flex gap-4 flex-wrap"
      >
        <span>W: <span style={{ color: "var(--green)" }}>{s.n_wins}</span></span>
        <span>L: <span style={{ color: "var(--red)" }}>{s.n_losses}</span></span>
        <span>DD: {s.drawdown_pct.toFixed(1)}%</span>
        <span>Ticks: {s.tick_count}</span>
        {m && <span>YES: {m.yes_price.toFixed(3)}</span>}
        {m?.btc_price && <span>BTC: ${m.btc_price.toLocaleString()}</span>}
      </div>
    </div>
  );
}
