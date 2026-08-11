import { FormEvent, useState } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

function PasswordStrength({ password }: { password: string }) {
  const len = password.length;
  const strength = len === 0 ? 0 : len < 8 ? 1 : len < 12 ? 2 : 3;
  const colors = ["transparent", "#EF4444", "#F59E0B", "#10B981"];
  const labels = ["", "Weak", "Fair", "Strong"];
  return (
    <div style={{ marginBottom: "0.75rem" }}>
      <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
        {[1, 2, 3].map((i) => (
          <div
            key={i}
            style={{
              flex: 1,
              height: 3,
              borderRadius: 2,
              background: strength >= i ? colors[strength] : "var(--border)",
              transition: "background 0.2s",
            }}
          />
        ))}
      </div>
      {password && (
        <span style={{ fontSize: "0.75rem", color: colors[strength] }}>{labels[strength]}</span>
      )}
    </div>
  );
}

export default function Register() {
  const { user, oauthConfig, loginWithToken } = useAuth();
  const navigate = useNavigate();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  if (user) return <Navigate to="/" replace />;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    if (password.length < 8) {
      setError("Password must be at least 8 characters");
      return;
    }
    setLoading(true);
    try {
      const resp = await fetch("/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ email, password, display_name: displayName || undefined }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Registration failed");
      // Auto-login and store token as page-refresh fallback for verify-email
      loginWithToken(data.access_token, data.user);
      if (data.user.isVerified) {
        navigate("/");
      } else {
        sessionStorage.setItem("reg_token", data.access_token);
        navigate("/verify-email");
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Registration failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.logo}>PolyView</div>
        <h1 style={styles.title}>Create account</h1>

        {error && <div style={styles.errorBox}>{error}</div>}

        <form onSubmit={handleSubmit} style={styles.form}>
          <label style={styles.label}>Display name (optional)</label>
          <input
            type="text"
            value={displayName}
            onChange={(e) => setDisplayName(e.target.value)}
            style={styles.input}
            placeholder="Your name"
            autoFocus
          />

          <label style={styles.label}>Email</label>
          <input
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            required
            style={styles.input}
            placeholder="you@example.com"
          />

          <label style={styles.label}>Password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
            style={styles.input}
            placeholder="Min. 8 characters"
          />
          <PasswordStrength password={password} />

          <button type="submit" disabled={loading} style={styles.btn}>
            {loading ? "Creating account..." : "Create account"}
          </button>
        </form>

        {oauthConfig.google && (
          <>
            <div style={styles.divider}>
              <span style={styles.dividerText}>or</span>
            </div>
            <a href="/auth/google" style={styles.oauthBtn}>
              Sign up with Google
            </a>
          </>
        )}

        <p style={styles.footer}>
          Already have an account?{" "}
          <Link to="/login" style={styles.link}>
            Sign in
          </Link>
        </p>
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
  title: {
    color: "var(--fg, #fff)",
    fontSize: "1.5rem",
    fontWeight: 600,
    margin: "0 0 1.25rem",
  },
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
  oauthBtn: {
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    gap: "0.6rem",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    padding: "0.6rem",
    color: "var(--fg, #fff)",
    textDecoration: "none",
    fontSize: "0.875rem",
    fontWeight: 500,
    background: "var(--surface-2, var(--surface))",
  },
  divider: {
    display: "flex",
    alignItems: "center",
    gap: "0.75rem",
    margin: "1.25rem 0",
    borderTop: "1px solid var(--border)",
    position: "relative",
    textAlign: "center",
  },
  dividerText: {
    position: "absolute",
    left: "50%",
    transform: "translateX(-50%)",
    background: "var(--surface)",
    padding: "0 0.5rem",
    color: "var(--muted)",
    fontSize: "0.8rem",
  },
  footer: { textAlign: "center", marginTop: "1.25rem", color: "var(--muted)", fontSize: "0.85rem" },
  link: { color: "var(--brand)", textDecoration: "none" },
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
