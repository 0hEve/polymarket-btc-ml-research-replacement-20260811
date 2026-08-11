import {
  LineChart, Line, XAxis, YAxis, Tooltip,
  CartesianGrid, ReferenceLine, ResponsiveContainer,
} from "recharts";
import type { PositionRecord } from "../types/bot";

function fmtTime(ts: number) {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

interface Props {
  history: PositionRecord[];
}

export default function PositionValueChart({ history }: Props) {
  if (history.length === 0) {
    return (
      <div style={{ color: "var(--muted)" }} className="flex items-center justify-center h-full text-sm">
        No position data yet
      </div>
    );
  }

  const data = history.map((p) => ({
    label: fmtTime(p.ts),
    value: p.value,
    breakeven: p.invested,
  }));

  return (
    <ResponsiveContainer width="100%" height={140}>
      <LineChart data={data} margin={{ top: 4, right: 4, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
        <XAxis dataKey="label" tick={{ fill: "var(--muted)", fontSize: 10 }} tickLine={false} axisLine={false} interval="preserveStartEnd" />
        <YAxis tick={{ fill: "var(--muted)", fontSize: 10 }} tickLine={false} axisLine={false} tickFormatter={(v) => `$${v.toFixed(2)}`} width={46} />
        <Tooltip
          contentStyle={{ background: "var(--surface-2)", border: "1px solid var(--border)", borderRadius: 8 }}
          labelStyle={{ color: "var(--muted)", fontSize: 10 }}
          formatter={(v: number, name: string) => [`$${v.toFixed(4)}`, name]}
        />
        <Line type="monotone" dataKey="value" name="Value" stroke="var(--green)" strokeWidth={2} dot={false} isAnimationActive />
        <Line type="monotone" dataKey="breakeven" name="Cost" stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="4 3" dot={false} isAnimationActive />
      </LineChart>
    </ResponsiveContainer>
  );
}
