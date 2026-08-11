import { FormEvent, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";

export default function ResetPassword() {
  const [params] = useSearchParams();
  const token = params.get("token") || "";
  const navigate = useNavigate();

  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    if (!token) {
      setError("Invalid or missing reset token.");
      return;
    }
    if (password.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    if (password !== confirm) {
      setError("Passwords don't match.");
      return;
    }
    setLoading(true);
    try {
      const resp = await fetch("/auth/reset-password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token, new_password: password }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Reset failed");
      navigate("/login", { state: { message: "Password reset. You can now sign in." } });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Reset failed");
    } finally {
      setLoading(false);
    }
  };

  if (!token) {
    return (
      <div style={styles.page}>
        <div style={styles.card}>
          <div style={styles.logo}>PolyView</div>
          <div style={styles.errorBox}>Invalid reset link. Please request a new one.</div>
          <Link to="/forgot-password" style={styles.link}>
            Request new link
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.logo}>PolyView</div>
        <h1 style={styles.title}>New password</h1>

        {error && <div style={styles.errorBox}>{error}</div>}

        <form onSubmit={handleSubmit} style={styles.form}>
          <label style={styles.label}>New password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
            autoFocus
            style={styles.input}
            placeholder="Min. 8 characters"
          />

          <label style={styles.label}>Confirm password</label>
          <input
            type="password"
            value={confirm}
            onChange={(e) => setConfirm(e.target.value)}
            required
            style={styles.input}
            placeholder="Repeat password"
          />

          <button type="submit" disabled={loading} style={styles.btn}>
            {loading ? "Saving..." : "Set new password"}
          </button>
        </form>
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
  title: { color: "var(--fg, #fff)", fontSize: "1.5rem", fontWeight: 600, margin: "0 0 1.25rem" },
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
  link: { color: "var(--brand)", textDecoration: "none", display: "block", marginTop: "1rem" },
  errorBox: {
    background: "rgba(239,68,68,0.1)",
    border: "1px solid rgba(239,68,68,0.4)",
    borderRadius: "0.5rem",
    color: "#EF4444",
    padding: "0.6rem 0.75rem",
    fontSize: "0.85rem",
    marginBottom: "1rem",
  },
};
