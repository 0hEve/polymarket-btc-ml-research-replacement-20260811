interface PricingProps {
  onContact: () => void;
}

const TIERS = [
  {
    name: "Starter",
    bankroll: "up to $250",
    monthly: "$29",
    profit: "20%",
    highlights: ["1 managed bot", "Daily performance reports", "Email support"],
    popular: false,
  },
  {
    name: "Growth",
    bankroll: "up to $1,000",
    monthly: "$79",
    profit: "15%",
    highlights: ["1 managed bot", "Real-time dashboard access", "Priority email support"],
    popular: false,
  },
  {
    name: "Pro",
    bankroll: "up to $5,000",
    monthly: "$199",
    profit: "10%",
    highlights: ["1 managed bot", "Analytics tab access", "Priority support", "Custom threshold tuning"],
    popular: true,
  },
  {
    name: "Institutional",
    bankroll: "$25,000+",
    monthly: "$499",
    profit: "8%",
    highlights: ["Custom configuration", "Dedicated support", "Multi-bot deployment", "Private reporting"],
    popular: false,
  },
];

export default function Pricing({ onContact }: PricingProps) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.5rem" }}>
      {/* Header */}
      <div style={{ textAlign: "center", padding: "1rem 0 0.5rem" }}>
        <h2 style={{ fontSize: "1.6rem", fontWeight: 700, color: "var(--text)", marginBottom: "0.5rem" }}>
          Managed Bot Pricing
        </h2>
        <p style={{ color: "var(--muted)", fontSize: "0.95rem", maxWidth: 520, margin: "0 auto" }}>
          We trade your capital using the same NN-powered Polymarket bot shown on this dashboard.
          Fixed monthly fee plus a share of profits — no profits, no share.
        </p>
      </div>

      {/* Tier cards */}
      <div style={{
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
        gap: "1rem",
      }}>
        {TIERS.map((tier) => (
          <div
            key={tier.name}
            style={{
              background: "var(--surface)",
              border: tier.popular ? "2px solid var(--brand)" : "1px solid var(--border)",
              borderRadius: "1rem",
              padding: "1.5rem",
              display: "flex",
              flexDirection: "column",
              gap: "0.75rem",
              position: "relative",
            }}
          >
            {tier.popular && (
              <div style={{
                position: "absolute", top: "-13px", left: "50%", transform: "translateX(-50%)",
                background: "var(--brand)", color: "#fff", fontSize: "0.72rem",
                fontWeight: 700, padding: "0.2rem 0.75rem", borderRadius: "999px",
                letterSpacing: "0.05em",
              }}>
                MOST POPULAR
              </div>
            )}

            <div>
              <div style={{ fontSize: "1.1rem", fontWeight: 700, color: "var(--text)" }}>{tier.name}</div>
              <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: "0.15rem" }}>
                Max bankroll: {tier.bankroll}
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "baseline", gap: "0.25rem" }}>
              <span style={{ fontSize: "2rem", fontWeight: 800, color: "var(--brand)" }}>{tier.monthly}</span>
              <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>/mo</span>
            </div>

            <div style={{
              background: "var(--surface-2)", borderRadius: "0.5rem",
              padding: "0.5rem 0.75rem", fontSize: "0.85rem",
              display: "flex", justifyContent: "space-between", alignItems: "center",
            }}>
              <span style={{ color: "var(--muted)" }}>Profit share</span>
              <span style={{ color: "var(--text)", fontWeight: 700 }}>{tier.profit}</span>
            </div>

            <ul style={{ listStyle: "none", padding: 0, margin: 0, display: "flex", flexDirection: "column", gap: "0.4rem" }}>
              {tier.highlights.map((h) => (
                <li key={h} style={{ fontSize: "0.83rem", color: "var(--muted)", display: "flex", gap: "0.4rem", alignItems: "flex-start" }}>
                  <span style={{ color: "var(--green, #22c55e)", fontWeight: 700, marginTop: "0.05rem" }}>+</span>
                  {h}
                </li>
              ))}
            </ul>

            <button
              onClick={onContact}
              style={{
                marginTop: "auto",
                background: tier.popular ? "var(--brand)" : "var(--surface-2)",
                color: tier.popular ? "#fff" : "var(--text)",
                border: tier.popular ? "none" : "1px solid var(--border)",
                borderRadius: "0.6rem",
                padding: "0.6rem",
                fontWeight: 600,
                fontSize: "0.875rem",
                cursor: "pointer",
                transition: "opacity 0.15s",
              }}
              onMouseEnter={(e) => (e.currentTarget.style.opacity = "0.85")}
              onMouseLeave={(e) => (e.currentTarget.style.opacity = "1")}
            >
              Get Started
            </button>
          </div>
        ))}
      </div>

      {/* Footnote */}
      <div style={{
        textAlign: "center", color: "var(--muted)", fontSize: "0.8rem",
        padding: "0.5rem 1rem",
        border: "1px solid var(--border)", borderRadius: "0.75rem",
        background: "var(--surface)",
      }}>
        Profit share is calculated on net monthly gains only. <strong style={{ color: "var(--text)" }}>No profits = no share.</strong>
        {" "}Minimum 1-month commitment. Capital is never pooled — your bankroll is managed in a separate account.
      </div>
    </div>
  );
}
