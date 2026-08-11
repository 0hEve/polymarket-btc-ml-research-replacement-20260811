import {
  AreaChart, Area, XAxis, YAxis, Tooltip, CartesianGrid,
  Legend, ResponsiveContainer,
} from "recharts";
import type { BotState, HistoryPoint } from "../types/bot";
import { useEffect, useState } from "react";

const COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)"];

interface BankrollChartProps {
  bots: BotState[];
}

interface ChartRow {
  ts: number;
  label: string;
  [botId: string]: number | string;
}

function fmtTime(ts: number) {
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export default function BankrollChart({ bots }: BankrollChartProps) {
  // Historical data loaded once from REST on first appearance of each bot
  const [histories, setHistories] = useState<Record<string, HistoryPoint[]>>({});
  // Live points accumulated from SSE balance changes (separate so REST load doesn't overwrite them)
  const [livePoints, setLivePoints] = useState<Record<string, HistoryPoint[]>>({});

  // Load REST history once per new bot_id
  const botIdKey = bots.map((b) => b.bot_id).join(",");
  useEffect(() => {
    bots.forEach((bot) => {
      if (!(bot.bot_id in histories)) {
        fetch(`/api/bots/${bot.bot_id}/history`)
          .then((r) => r.json())
          .then((data: HistoryPoint[]) =>
            setHistories((prev) => ({ ...prev, [bot.bot_id]: data }))
          )
          .catch(() => {});
      }
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [botIdKey]);

  // Accumulate a new live point whenever any bot's balance changes
  const balanceKey = bots.map((b) => `${b.bot_id}:${b.balance.toFixed(4)}`).join(",");
  useEffect(() => {
    const now = Date.now() / 1000;
    setLivePoints((prev) => {
      const next = { ...prev };
      let changed = false;
      bots.forEach((bot) => {
        const pts = prev[bot.bot_id] ?? [];
        const last = pts[pts.length - 1];
        if (!last || Math.abs(last.balance - bot.balance) > 0.001) {
          next[bot.bot_id] = [...pts, { ts: now, balance: bot.balance }];
          changed = true;
        }
      });
      return changed ? next : prev;
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [balanceKey]);

  // Merge historical + live points into a single timeline
  const allTs = new Set<number>();
  const histMap: Record<string, Record<number, number>> = {};
  bots.forEach((bot) => {
    const hist = histories[bot.bot_id] ?? [];
    const live = livePoints[bot.bot_id] ?? [];
    histMap[bot.bot_id] = {};
    [...hist, ...live].forEach((p) => {
      allTs.add(p.ts);
      histMap[bot.bot_id][p.ts] = p.balance;
    });
  });

  const sortedTs = Array.from(allTs).sort();
  const data: ChartRow[] = sortedTs.map((ts) => {
    const row: ChartRow = { ts, label: fmtTime(ts) };
    bots.forEach((bot) => {
      const val = histMap[bot.bot_id]?.[ts];
      if (val !== undefined) row[bot.bot_id] = val;
    });
    return row;
  });

  // Y domain for tooltip proximity calculation
  const allBalances = bots.flatMap((bot) =>
    [...(histories[bot.bot_id] ?? []), ...(livePoints[bot.bot_id] ?? [])].map((p) => p.balance)
  );
  const yMin = allBalances.length > 0 ? Math.min(...allBalances) : 0;
  const yMax = allBalances.length > 0 ? Math.max(...allBalances) : 100;

  // Custom tooltip: find the series whose line is closest to cursor Y and show only that one
  function renderTooltip(props: any) {
    const { active, payload, label, coordinate, viewBox } = props;
    if (!active || !payload?.length || !coordinate || !viewBox?.height) return null;

    const range = yMax - yMin || 1;
    const vY: number = viewBox.y ?? 0;
    const vH: number = viewBox.height ?? 1;

    let closest = payload[0];
    let minDist = Infinity;
    for (const entry of payload) {
      if (entry.value == null) continue;
      // Convert data value to pixel Y in SVG space
      const pixelY = vY + vH * (1 - (entry.value - yMin) / range);
      const dist = Math.abs(pixelY - coordinate.y);
      if (dist < minDist) {
        minDist = dist;
        closest = entry;
      }
    }

    return (
      <div style={{
        background: "var(--surface-2)",
        border: "1px solid var(--border)",
        borderRadius: 8,
        padding: "6px 10px",
        fontSize: 11,
        pointerEvents: "none",
      }}>
        <div style={{ color: "var(--muted)", marginBottom: 3 }}>{label}</div>
        <div style={{ color: closest.color ?? "var(--text)", fontWeight: 600 }}>
          {closest.name}: ${(closest.value as number).toFixed(2)}
        </div>
      </div>
    );
  }

  if (bots.length === 0) {
    return (
      <div
        style={{ background: "var(--surface)", border: "1px solid var(--border)", color: "var(--muted)" }}
        className="rounded-2xl p-8 text-center text-sm"
      >
        No active bots. Start a paper trader to see data here.
      </div>
    );
  }

  return (
    <div style={{ background: "var(--surface)", border: "1px solid var(--border)" }} className="rounded-2xl p-4">
      <h2 style={{ color: "var(--text)", fontWeight: 600, marginBottom: "1rem" }}>Bankroll (7-day)</h2>
      <ResponsiveContainer width="100%" height={220}>
        <AreaChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
          <defs>
            {bots.map((bot, i) => (
              <linearGradient key={bot.bot_id} id={`grad-${i}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor={COLORS[i % COLORS.length]} stopOpacity={0.3} />
                <stop offset="95%" stopColor={COLORS[i % COLORS.length]} stopOpacity={0} />
              </linearGradient>
            ))}
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis
            dataKey="label"
            tick={{ fill: "var(--muted)", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            interval="preserveStartEnd"
          />
          <YAxis
            tick={{ fill: "var(--muted)", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            tickFormatter={(v) => `$${v.toFixed(0)}`}
            width={52}
          />
          <Tooltip content={renderTooltip} />
          <Legend wrapperStyle={{ fontSize: 12, color: "var(--muted)" }} />
          {bots.map((bot, i) => (
            <Area
              key={bot.bot_id}
              type="monotone"
              dataKey={bot.bot_id}
              name={bot.label}
              stroke={COLORS[i % COLORS.length]}
              fill={`url(#grad-${i})`}
              strokeWidth={2}
              dot={false}
              connectNulls
              isAnimationActive
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
