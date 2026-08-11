import {
  LineChart, Line, XAxis, YAxis, Tooltip,
  CartesianGrid, ReferenceLine, ResponsiveContainer,
} from "recharts";
import type { BtcRecord } from "../types/bot";

function fmtTime(ts: number) {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function fmtDelta(v: number) {
  return `${v >= 0 ? "+" : ""}$${v.toFixed(0)}`;
}

interface Props {
  history: BtcRecord[];
  entryPrice?: number | null;
}

export default function BtcPriceChart({ history }: Props) {
  if (history.length === 0) {
    return (
      <div style={{ color: "var(--muted)" }} className="flex items-center justify-center h-full text-sm">
        No BTC data yet
      </div>
    );
  }

  const basePrice = history[0].price;

  const data = history.map((p) => ({
    label: fmtTime(p.ts),
    price: p.price,
    delta: p.price - basePrice,
  }));

  // Compute y-axis domain: always includes 0, grows dynamically with a min ±$10 buffer
  const deltas = data.map((d) => d.delta);
  const minDelta = Math.min(0, ...deltas);
  const maxDelta = Math.max(0, ...deltas);
  const range = maxDelta - minDelta;
  const buffer = Math.max(10, range * 0.1);
  const yDomain: [number, number] = [minDelta - buffer, maxDelta + buffer];

  return (
    <ResponsiveContainer width="100%" height={140}>
      <LineChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
        <XAxis dataKey="label" tick={{ fill: "var(--muted)", fontSize: 10 }} tickLine={false} axisLine={false} interval="preserveStartEnd" />
        <YAxis
          domain={yDomain}
          tick={{ fill: "var(--muted)", fontSize: 10 }}
          tickLine={false}
          axisLine={false}
          tickFormatter={fmtDelta}
          width={58}
        />
        <Tooltip
          contentStyle={{ background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 8 }}
          labelStyle={{ color: "var(--muted)", fontSize: 10 }}
          formatter={(v: number) => [`$${(basePrice + v).toLocaleString()} (${fmtDelta(v)})`]}
        />
        {/* Thicker zero line marks the market-open price */}
        <ReferenceLine y={0} stroke="var(--muted)" strokeWidth={2} strokeDasharray="5 3" strokeOpacity={0.5} />
        <Line type="monotone" dataKey="delta" name="BTC" stroke="var(--chart-3)" strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
}
