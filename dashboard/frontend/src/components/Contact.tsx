import { useState, FormEvent, CSSProperties } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

const FORMSPREE_ENDPOINT = import.meta.env.VITE_FORMSPREE_ENDPOINT?.trim() ?? "";

const TIERS = ["Starter ($29/mo)", "Growth ($79/mo)", "Pro ($199/mo)", "Institutional ($499/mo)"];

const FAQS = [
  {
    q: "How does profit share work?",
    a: "At the end of each calendar month, if the bot generated a net profit on your bankroll, a percentage of that profit is shared (see tier). If the month ends flat or negative, no share is taken.",
  },
  {
    q: "What markets do you trade?",
    a: "The bot exclusively trades Polymarket BTC 5-minute up/down markets — binary prediction markets on whether Bitcoin will be higher or lower than its opening price in each 5-minute window.",
  },
  {
    q: "How do I withdraw profits?",
    a: "Your capital stays in your own Polymarket account. At the end of each month we settle the profit share via invoice and you retain full control over your wallet at all times.",
  },
  {
    q: "Is there a minimum commitment period?",
    a: "The minimum initial commitment is 1 calendar month. After that, you can pause or cancel with 7 days notice.",
  },
  {
    q: "How is the bot monitored?",
    a: "The bot runs continuously and its performance is visible on this dashboard in real time. You can watch the same metrics we use internally — balance, open positions, profit factor, and drawdown.",
  },
];

export default function Contact() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [tier, setTier] = useState(TIERS[2]);
  const [message, setMessage] = useState("");
  const [openFaq, setOpenFaq] = useState<number | null>(null);
  const [status, setStatus] = useState<"idle" | "sending" | "success" | "error">("idle");

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();

    if (!FORMSPREE_ENDPOINT) {
      setStatus("error");
      return;
    }

    setStatus("sending");
    try {
      const res = await fetch(FORMSPREE_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          name,
          email,
          _replyto: email,
          tier,
          message,
          _subject: `PolyView Managed Bot Inquiry — ${tier}`,
        }),
      });
      if (res.ok) {
        setStatus("success");
        setName(""); setEmail(""); setTier(TIERS[2]); setMessage("");
      } else {
        setStatus("error");
      }
    } catch {
      setStatus("error");
    }
  };

  const inputStyle: CSSProperties = {
    width: "100%",
    background: "var(--surface-2)",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    padding: "0.6rem 0.75rem",
    color: "var(--text)",
    fontSize: "0.875rem",
    boxSizing: "border-box",
    outline: "none",
  };

  const labelStyle: CSSProperties = {
    fontSize: "0.8rem",
    color: "var(--muted)",
    marginBottom: "0.3rem",
    display: "block",
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1.5rem", alignItems: "start" }}>
      {/* Left: Contact form */}
      <div style={{
        background: "var(--surface)", border: "1px solid var(--border)",
        borderRadius: "1rem", padding: "1.5rem",
      }}>
        <h3 style={{ fontSize: "1.1rem", fontWeight: 700, color: "var(--text)", marginBottom: "1rem" }}>
          Get Started
        </h3>
        <form onSubmit={handleSubmit} style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
          <div>
            <label style={labelStyle}>Name</label>
            <input
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Your name"
              style={inputStyle}
            />
          </div>
          <div>
            <label style={labelStyle}>Email</label>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              style={inputStyle}
            />
          </div>
          <div>
            <label style={labelStyle}>Bankroll Tier</label>
            <select
              value={tier}
              onChange={(e) => setTier(e.target.value)}
              style={inputStyle}
            >
              {TIERS.map((t) => (
                <option key={t} value={t}>{t}</option>
              ))}
            </select>
          </div>
          <div>
            <label style={labelStyle}>Message</label>
            <textarea
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              placeholder="Tell us about your bankroll size, goals, or any questions..."
              rows={5}
              style={{ ...inputStyle, resize: "vertical" }}
            />
          </div>
          {user ? (
            <button
              type="submit"
              disabled={status === "sending"}
              style={{
                background: "var(--brand)", color: "#fff",
                border: "none", borderRadius: "0.6rem",
                padding: "0.7rem", fontWeight: 700, fontSize: "0.9rem",
                cursor: status === "sending" ? "not-allowed" : "pointer",
                transition: "opacity 0.15s",
                opacity: status === "sending" ? 0.7 : 1,
              }}
              onMouseEnter={(e) => { if (status !== "sending") e.currentTarget.style.opacity = "0.85"; }}
              onMouseLeave={(e) => { if (status !== "sending") e.currentTarget.style.opacity = "1"; }}
            >
              {status === "sending" ? "Sending..." : "Send Inquiry"}
            </button>
          ) : (
            <button
              type="button"
              onClick={() => navigate("/login", { state: { from: { pathname: "/" } } })}
              style={{
                background: "var(--brand)", color: "#fff",
                border: "none", borderRadius: "0.6rem",
                padding: "0.7rem", fontWeight: 700, fontSize: "0.9rem",
                cursor: "pointer",
              }}
            >
              Sign in to Send Inquiry
            </button>
          )}
          {status === "success" && (
            <p style={{ color: "var(--green, #22c55e)", fontSize: "0.85rem", textAlign: "center", margin: 0, fontWeight: 600 }}>
              Message sent! We'll be in touch soon.
            </p>
          )}
          {status === "error" && (
            <p style={{ color: "#ef4444", fontSize: "0.85rem", textAlign: "center", margin: 0 }}>
              Something went wrong. Please try again.
            </p>
          )}
        </form>
      </div>

      {/* Right: FAQ */}
      <div style={{
        background: "var(--surface)", border: "1px solid var(--border)",
        borderRadius: "1rem", padding: "1.5rem",
      }}>
        <h3 style={{ fontSize: "1.1rem", fontWeight: 700, color: "var(--text)", marginBottom: "1rem" }}>
          FAQ
        </h3>
        <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
          {FAQS.map((faq, i) => (
            <div
              key={i}
              style={{
                border: "1px solid var(--border)", borderRadius: "0.6rem",
                overflow: "hidden",
              }}
            >
              <button
                onClick={() => setOpenFaq(openFaq === i ? null : i)}
                style={{
                  width: "100%", textAlign: "left", background: "none",
                  padding: "0.75rem 1rem", cursor: "pointer",
                  display: "flex", justifyContent: "space-between", alignItems: "center",
                  color: "var(--text)", fontSize: "0.875rem", fontWeight: 500, border: "none",
                }}
              >
                <span>{faq.q}</span>
                <span style={{ color: "var(--muted)", fontSize: "1rem", lineHeight: 1 }}>
                  {openFaq === i ? "−" : "+"}
                </span>
              </button>
              {openFaq === i && (
                <div style={{
                  padding: "0 1rem 0.75rem",
                  color: "var(--muted)", fontSize: "0.83rem", lineHeight: 1.6,
                }}>
                  {faq.a}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
