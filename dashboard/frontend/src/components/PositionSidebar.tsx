import type { OpenPosition } from "../types/bot";

interface Props {
  positions: OpenPosition[];
}

export default function PositionSidebar({ positions }: Props) {
  if (positions.length === 0) {
    return (
      <div style={{ color: "var(--muted)", fontSize: "0.8rem" }} className="flex items-center justify-center h-full">
        FLAT
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {positions.map((pos, i) => {
        const isLong = pos.direction === "LONG";
        const pnlPos = pos.pnl >= 0;
        return (
          <div
            key={i}
            style={{
              background: "var(--surface-2)",
              border: "1px solid var(--border)",
              borderLeft: `3px solid ${isLong ? "var(--green)" : "var(--red)"}`,
              borderRadius: "0.5rem",
              padding: "0.5rem 0.75rem",
              fontSize: "0.78rem",
            }}
          >
            <div style={{ fontWeight: 600, color: isLong ? "var(--green)" : "var(--red)" }}>
              {pos.direction}
            </div>
            <div style={{ color: "var(--muted)", marginTop: 2 }}>
              {isLong ? `${pos.yes_shares} YES` : `${pos.no_shares} NO`}
            </div>
            <div style={{ color: "var(--muted)" }}>
              Entry: ${pos.entry_price.toFixed(3)} → ${pos.current_price.toFixed(3)}
            </div>
            <div style={{ color: pnlPos ? "var(--green)" : "var(--red)", fontWeight: 600, marginTop: 2 }}>
              {pnlPos ? "+" : ""}${pos.pnl.toFixed(3)} ({pnlPos ? "+" : ""}{pos.pnl_pct.toFixed(1)}%)
            </div>
          </div>
        );
      })}
    </div>
  );
}
