import { FormEvent, useState } from "react";
import { Link } from "react-router-dom";

export default function ForgotPassword() {
  const [email, setEmail] = useState("");
  const [sent, setSent] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await fetch("/auth/forgot-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email }),
      });
      setSent(true);
    } catch {
      setError("Something went wrong. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.logo}>PolyView</div>
        <h1 style={styles.title}>Reset password</h1>

        {sent ? (
          <div>
            <div style={styles.successBox}>
              If that email exists, a reset link has been sent. Check your inbox.
            </div>
            <Link to="/login" style={styles.backLink}>
              Back to sign in
            </Link>
          </div>
        ) : (
          <>
            <p style={styles.subtitle}>
              Enter your email and we'll send you a link to reset your password.
            </p>
            {error && <div style={styles.errorBox}>{error}</div>}
            <form onSubmit={handleSubmit} style={styles.form}>
              <label style={styles.label}>Email</label>
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                required
                autoFocus
                style={styles.input}
                placeholder="you@example.com"
              />
              <button type="submit" disabled={loading} style={styles.btn}>
                {loading ? "Sending..." : "Send reset link"}
              </button>
            </form>
            <Link to="/login" style={styles.backLink}>
              Back to sign in
            </Link>
          </>
        )}
      </div>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  page: {
    minHeight: "100vh",
    background: "var(--bg)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    padding: "1rem",
  },
  card: {
    width: "100%",
    maxWidth: 420,
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: "1rem",
    padding: "2rem",
  },
  logo: {
    color: "var(--brand)",
    fontWeight: 700,
    fontSize: "1.25rem",
    letterSpacing: "-0.02em",
    marginBottom: "1.25rem",
  },
  title: { color: "var(--fg, #fff)", fontSize: "1.5rem", fontWeight: 600, margin: "0 0 0.5rem" },
  subtitle: { color: "var(--muted)", fontSize: "0.875rem", marginBottom: "1.25rem" },
  form: { display: "flex", flexDirection: "column" },
  label: { color: "var(--muted)", fontSize: "0.8rem", marginBottom: "0.3rem", fontWeight: 500 },
  input: {
    background: "var(--surface-2, var(--surface))",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    color: "var(--fg, #fff)",
    padding: "0.6rem 0.75rem",
    fontSize: "0.9rem",
    marginBottom: "0.9rem",
    outline: "none",
    width: "100%",
    boxSizing: "border-box",
  },
  btn: {
    background: "var(--brand)",
    color: "#fff",
    border: "none",
    borderRadius: "0.5rem",
    padding: "0.7rem",
    fontWeight: 600,
    fontSize: "0.9rem",
    cursor: "pointer",
  },
  backLink: {
    display: "block",
    textAlign: "center",
    marginTop: "1rem",
    color: "var(--muted)",
    textDecoration: "none",
    fontSize: "0.875rem",
  },
  errorBox: {
    background: "rgba(239,68,68,0.1)",
    border: "1px solid rgba(239,68,68,0.4)",
    borderRadius: "0.5rem",
    color: "#EF4444",
    padding: "0.6rem 0.75rem",
    fontSize: "0.85rem",
    marginBottom: "1rem",
  },
  successBox: {
    background: "rgba(16,185,129,0.1)",
    border: "1px solid rgba(16,185,129,0.4)",
    borderRadius: "0.5rem",
    color: "#10B981",
    padding: "0.6rem 0.75rem",
    fontSize: "0.85rem",
    marginBottom: "1rem",
  },
};
