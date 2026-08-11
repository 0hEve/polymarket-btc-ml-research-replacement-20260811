import { useEffect, useState, useMemo, CSSProperties } from "react";
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, Tooltip,
  CartesianGrid, ResponsiveContainer, AreaChart, Area,
} from "recharts";
import type { BotState, TradeRecord, HistoryPoint } from "../types/bot";

interface AnalyticsProps {
  bots: BotState[];
}

const PAGE_SIZE = 25;

function fmtTs(ts: number) {
  return new Date(ts * 1000).toLocaleString([], {
    month: "short", day: "numeric",
    hour: "2-digit", minute: "2-digit",
  });
}

function fmtDuration(s: number) {
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  return `${(s / 3600).toFixed(1)}h`;
}

function computeRollingSharpe(trades: TradeRecord[], window = 20): { idx: number; sharpe: number }[] {
  const result: { idx: number; sharpe: number }[] = [];
  const sorted = [...trades].sort((a, b) => a.ts_close - b.ts_close);
  for (let i = window - 1; i < sorted.length; i++) {
    const slice = sorted.slice(i - window + 1, i + 1).map((t) => t.pnl_pct);
    const mean = slice.reduce((a, b) => a + b, 0) / window;
    const variance = slice.reduce((a, b) => a + (b - mean) ** 2, 0) / window;
    const std = Math.sqrt(variance);
    result.push({ idx: i, sharpe: std > 0 ? (mean / std) * Math.sqrt(window) : 0 });
  }
  return result;
}

function computeDrawdownHistory(history: HistoryPoint[]): { ts: number; dd: number }[] {
  let peak = 0;
  return history.map((p) => {
    if (p.balance > peak) peak = p.balance;
    const dd = peak > 0 ? ((peak - p.balance) / peak) * 100 : 0;
    return { ts: p.ts, dd: Math.round(dd * 100) / 100 };
  });
}

function winRateByHour(trades: TradeRecord[]): { hour: number; wr: number; count: number }[] {
  const hours = Array.from({ length: 24 }, (_, i) => ({ hour: i, wins: 0, total: 0 }));
  for (const t of trades) {
    const h = new Date(t.ts_close * 1000).getUTCHours();
    hours[h].total++;
    if (t.pnl > 0) hours[h].wins++;
  }
  return hours.map(({ hour, wins, total }) => ({
    hour,
    wr: total > 0 ? Math.round((wins / total) * 100) : 0,
    count: total,
  }));
}

export default function Analytics({ bots }: AnalyticsProps) {
  const [selectedBotId, setSelectedBotId] = useState<string>("");
  const [trades, setTrades] = useState<TradeRecord[]>([]);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [page, setPage] = useState(0);
  const [loading, setLoading] = useState(false);

  // Pick first bot if none selected
  useEffect(() => {
    if (!selectedBotId && bots.length > 0) {
      setSelectedBotId(bots[0].bot_id);
    }
  }, [bots, selectedBotId]);

  // Fetch trades + history when bot changes
  useEffect(() => {
    if (!selectedBotId) return;
    setLoading(true);
    Promise.all([
      fetch(`/api/bots/${selectedBotId}/trades`).then((r) => r.json()),
      fetch(`/api/bots/${selectedBotId}/history`).then((r) => r.json()),
    ])
      .then(([t, h]) => {
        setTrades(t as TradeRecord[]);
        setHistory(h as HistoryPoint[]);
        setPage(0);
      })
      .catch(() => {
        setTrades([]);
        setHistory([]);
      })
      .finally(() => setLoading(false));
  }, [selectedBotId]);

  const selectedBot = bots.find((b) => b.bot_id === selectedBotId);

  // Sorted oldest-first for sequential metrics
  const sortedTrades = useMemo(
    () => [...trades].sort((a, b) => a.ts_close - b.ts_close),
    [trades]
  );

  // Pagination (trades array is newest-first from API)
  const paginatedTrades = trades.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const totalPages = Math.ceil(trades.length / PAGE_SIZE);

  // Analytics computed values
  const totalTrades = trades.length;
  const wins = trades.filter((t) => t.pnl > 0).length;
  const winRate = totalTrades > 0 ? (wins / totalTrades) * 100 : 0;
  const avgPnl = totalTrades > 0 ? trades.reduce((s, t) => s + t.pnl, 0) / totalTrades : 0;
  const bestSlug = trades.reduce((best, t) => (!best || t.pnl > best.pnl ? t : best), trades[0] as TradeRecord | undefined);
  const worstSlug = trades.reduce((worst, t) => (!worst || t.pnl < worst.pnl ? t : worst), trades[0] as TradeRecord | undefined);
  const avgKelly = totalTrades > 0 ? trades.reduce((s, t) => s + t.kelly_fraction, 0) / totalTrades : 0;
  const avgHold = totalTrades > 0 ? trades.reduce((s, t) => s + t.hold_time_s, 0) / totalTrades : 0;

  const rollingSharpe = useMemo(() => computeRollingSharpe(sortedTrades), [sortedTrades]);
  const drawdownData = useMemo(() => computeDrawdownHistory(history), [history]);
  const hourlyWr = useMemo(() => winRateByHour(sortedTrades), [sortedTrades]);

  const maxDD = drawdownData.reduce((m, d) => Math.max(m, d.dd), 0);
  const currentDD = selectedBot?.current_drawdown_pct ?? 0;
  const sessionStats = selectedBot?.session_stats;
  const modelInfo = (selectedBot as any)?.model_info;

  const surface: CSSProperties = {
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: "1rem",
    padding: "1.25rem",
  };
  const sectionTitle: CSSProperties = {
    fontWeight: 600,
    fontSize: "0.95rem",
    marginBottom: "0.75rem",
    color: "var(--text)",
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      {/* Bot selector */}
      {bots.length > 1 && (
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Bot:</span>
          <select
            value={selectedBotId}
            onChange={(e) => setSelectedBotId(e.target.value)}
            style={{
              background: "var(--surface)", color: "var(--text)",
              border: "1px solid var(--border)", borderRadius: "0.5rem",
              padding: "0.35rem 0.6rem", fontSize: "0.85rem",
            }}
          >
            {bots.map((b) => (
              <option key={b.bot_id} value={b.bot_id}>{b.label} ({b.bot_id})</option>
            ))}
          </select>
        </div>
      )}

      {bots.length === 0 && (
        <div style={{ ...surface, color: "var(--muted)", textAlign: "center", padding: "2.5rem" }}>
          No bots running — start a paper trader first.
        </div>
      )}

      {bots.length > 0 && (
        <>
          {/* ── Section 1: Trade Log Table ────────────────────────────────── */}
          <div style={surface}>
            <div style={sectionTitle}>Trade Log {totalTrades > 0 && <span style={{ color: "var(--muted)", fontWeight: 400 }}>({totalTrades} trades)</span>}</div>
            {loading && <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>Loading...</div>}
            {!loading && trades.length === 0 && (
              <div style={{ color: "var(--muted)", fontSize: "0.85rem" }}>
                No closed trades yet. Trades appear here once positions resolve.
              </div>
            )}
            {!loading && trades.length > 0 && (
              <>
                <div style={{ overflowX: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.82rem" }}>
                    <thead>
                      <tr style={{ color: "var(--muted)", borderBottom: "1px solid var(--border)" }}>
                        {["Time", "Market", "Dir", "Entry $", "Exit $", "P&L $", "P&L %", "Kelly %"].map((h) => (
                          <th key={h} style={{ textAlign: "left", padding: "0.4rem 0.6rem", fontWeight: 500 }}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {paginatedTrades.map((t, i) => {
                        const win = t.pnl >= 0;
                        return (
                          <tr
                            key={i}
                            style={{
                              borderBottom: "1px solid var(--border)",
                              background: win ? "rgba(34,197,94,0.05)" : "rgba(239,68,68,0.05)",
                            }}
                          >
                            <td style={{ padding: "0.4rem 0.6rem", color: "var(--muted)" }}>{fmtTs(t.ts_close)}</td>
                            <td style={{ padding: "0.4rem 0.6rem", fontFamily: "monospace", fontSize: "0.75rem" }}>
                              {t.market_slug.length > 28 ? t.market_slug.slice(-22) : t.market_slug}
                            </td>
                            <td style={{ padding: "0.4rem 0.6rem", color: t.direction === "LONG" ? "var(--green)" : "var(--red)", fontWeight: 600 }}>
                              {t.direction}
                            </td>
                            <td style={{ padding: "0.4rem 0.6rem" }}>${t.entry_price.toFixed(3)}</td>
                            <td style={{ padding: "0.4rem 0.6rem" }}>${t.exit_price.toFixed(0)}</td>
                            <td style={{ padding: "0.4rem 0.6rem", color: win ? "var(--green)" : "var(--red)", fontWeight: 600 }}>
                              {t.pnl >= 0 ? "+" : ""}${t.pnl.toFixed(3)}
                            </td>
                            <td style={{ padding: "0.4rem 0.6rem", color: win ? "var(--green)" : "var(--red)" }}>
                              {t.pnl_pct >= 0 ? "+" : ""}{t.pnl_pct.toFixed(1)}%
                            </td>
                            <td style={{ padding: "0.4rem 0.6rem", color: "var(--muted)" }}>
                              {(t.kelly_fraction * 100).toFixed(1)}%
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {totalPages > 1 && (
                  <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", marginTop: "0.75rem", justifyContent: "flex-end" }}>
                    <button
                      onClick={() => setPage((p) => Math.max(0, p - 1))}
                      disabled={page === 0}
                      style={{
                        background: "var(--surface-2)", border: "1px solid var(--border)",
                        color: "var(--muted)", borderRadius: "0.4rem", padding: "0.25rem 0.6rem",
                        cursor: page === 0 ? "not-allowed" : "pointer", opacity: page === 0 ? 0.4 : 1,
                      }}
                    >Prev</button>
                    <span style={{ color: "var(--muted)", fontSize: "0.82rem" }}>
                      {page + 1} / {totalPages}
                    </span>
                    <button
                      onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                      disabled={page === totalPages - 1}
                      style={{
                        background: "var(--surface-2)", border: "1px solid var(--border)",
                        color: "var(--muted)", borderRadius: "0.4rem", padding: "0.25rem 0.6rem",
                        cursor: page === totalPages - 1 ? "not-allowed" : "pointer",
                        opacity: page === totalPages - 1 ? 0.4 : 1,
                      }}
                    >Next</button>
                  </div>
                )}
              </>
            )}
          </div>

          {/* ── Section 2: Per-Market Stats ───────────────────────────────── */}
          <div style={surface}>
            <div style={sectionTitle}>Per-Market Stats</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1.25rem" }}>
              {/* Win rate by hour chart */}
              <div>
                <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginBottom: "0.5rem" }}>Win rate by hour (UTC)</div>
                <ResponsiveContainer width="100%" height={180}>
                  <BarChart data={hourlyWr} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="hour" tick={{ fontSize: 10, fill: "var(--muted)" }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: "var(--muted)" }} />
                    <Tooltip
                      formatter={(v: number, _: string, entry: any) =>
                        [`${v}% (${entry.payload.count} trades)`, "Win rate"]
                      }
                      contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", fontSize: "0.78rem" }}
                    />
                    <Bar dataKey="wr" fill="var(--brand)" radius={[2, 2, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Summary stats */}
              <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", justifyContent: "center" }}>
                {[
                  ["Total trades", totalTrades],
                  ["Win rate", `${winRate.toFixed(1)}%`],
                  ["Avg P&L per trade", `$${avgPnl.toFixed(3)}`],
                  ["Best trade", bestSlug ? `+$${bestSlug.pnl.toFixed(3)} (${bestSlug.market_slug.slice(-14)})` : "—"],
                  ["Worst trade", worstSlug ? `-$${Math.abs(worstSlug.pnl).toFixed(3)} (${worstSlug.market_slug.slice(-14)})` : "—"],
                ].map(([label, value]) => (
                  <div key={String(label)} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.85rem" }}>
                    <span style={{ color: "var(--muted)" }}>{label}</span>
                    <span style={{ color: "var(--text)", fontWeight: 500 }}>{String(value)}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ── Section 3: Risk Metrics ───────────────────────────────────── */}
          <div style={surface}>
            <div style={sectionTitle}>Risk Metrics</div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1.25rem", marginBottom: "1rem" }}>
              {/* Rolling Sharpe */}
              <div>
                <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginBottom: "0.5rem" }}>Rolling 20-trade Sharpe</div>
                <ResponsiveContainer width="100%" height={160}>
                  <LineChart data={rollingSharpe} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="idx" hide />
                    <YAxis tick={{ fontSize: 10, fill: "var(--muted)" }} />
                    <Tooltip
                      formatter={(v: number) => [v.toFixed(2), "Sharpe"]}
                      contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", fontSize: "0.78rem" }}
                    />
                    <Line type="monotone" dataKey="sharpe" stroke="var(--brand)" dot={false} strokeWidth={1.5} />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Drawdown */}
              <div>
                <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginBottom: "0.5rem" }}>Drawdown timeline (%)</div>
                <ResponsiveContainer width="100%" height={160}>
                  <AreaChart data={drawdownData} margin={{ top: 4, right: 4, left: -20, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="ts" hide />
                    <YAxis reversed tick={{ fontSize: 10, fill: "var(--muted)" }} />
                    <Tooltip
                      formatter={(v: number) => [`${v.toFixed(1)}%`, "Drawdown"]}
                      contentStyle={{ background: "var(--surface)", border: "1px solid var(--border)", fontSize: "0.78rem" }}
                    />
                    <Area type="monotone" dataKey="dd" stroke="var(--red, #ef4444)" fill="rgba(239,68,68,0.15)" strokeWidth={1.5} dot={false} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Stats row */}
            <div style={{ display: "flex", gap: "1.5rem", flexWrap: "wrap" }}>
              {[
                ["Max DD", `${maxDD.toFixed(1)}%`],
                ["Current DD", `${Math.abs(currentDD).toFixed(1)}%`],
                ["Avg Kelly", `${(avgKelly * 100).toFixed(1)}%`],
                ["Avg hold time", fmtDuration(Math.round(avgHold))],
              ].map(([label, value]) => (
                <div key={String(label)} style={{ fontSize: "0.85rem" }}>
                  <div style={{ color: "var(--muted)", fontSize: "0.75rem" }}>{label}</div>
                  <div style={{ color: "var(--text)", fontWeight: 600 }}>{String(value)}</div>
                </div>
              ))}
            </div>
          </div>

          {/* ── Section 4: ML Model Insights ─────────────────────────────── */}
          <div style={surface}>
            <div style={sectionTitle}>ML Model Insights</div>
            <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap" }}>
              {[
                ["Profit Factor", sessionStats?.profit_factor != null ? sessionStats.profit_factor.toFixed(2) : "—"],
                ["Session DD", sessionStats?.drawdown_pct != null ? `${sessionStats.drawdown_pct.toFixed(1)}%` : "—"],
                ["Ensemble Members", modelInfo?.ensemble_size ?? "—"],
                ["Edge Estimate", modelInfo?.meta_learner_edge_estimate != null
                  ? `${(modelInfo.meta_learner_edge_estimate * 100).toFixed(1)}%` : "—"],
                ["Abstention Threshold", modelInfo?.abstention_threshold != null
                  ? `${(modelInfo.abstention_threshold * 100).toFixed(1)}%` : "—"],
                ["Temperature", modelInfo?.current_temperature != null
                  ? modelInfo.current_temperature.toFixed(3) : "—"],
              ].map(([label, value]) => (
                <div
                  key={String(label)}
                  style={{
                    background: "var(--surface-2)", border: "1px solid var(--border)",
                    borderRadius: "0.75rem", padding: "0.75rem 1rem", minWidth: "130px",
                  }}
                >
                  <div style={{ color: "var(--muted)", fontSize: "0.72rem", marginBottom: "0.25rem" }}>{label}</div>
                  <div style={{ color: "var(--text)", fontSize: "1.1rem", fontWeight: 700 }}>{String(value)}</div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
