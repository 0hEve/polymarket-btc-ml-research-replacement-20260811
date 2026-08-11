import { FormEvent, useEffect, useState } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

const OAUTH_ERRORS: Record<string, string> = {
  google_not_configured: "Google sign-in is not configured on this server.",
  google_oauth_failed: "Google sign-in failed. Please try again.",
  google_oauth_cancelled: "Google sign-in was cancelled.",
};

export default function Login() {
  const { user, login, oauthConfig } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: { pathname: string } })?.from?.pathname || "/";

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const params = new URLSearchParams(location.search);
    const oauthError = params.get("error");
    if (oauthError) {
      setError(OAUTH_ERRORS[oauthError] ?? "Sign-in failed. Please try again.");
      // Clean the error from URL without re-navigating
      window.history.replaceState({}, "", location.pathname);
    }
  }, []);

  if (user) return <Navigate to={from} replace />;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await login(email, password);
      navigate(from, { replace: true });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Login failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.logo}>PolyView</div>
        <h1 style={styles.title}>Sign in</h1>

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

          <label style={styles.label}>Password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            required
            style={styles.input}
            placeholder="••••••••"
          />

          <div style={{ textAlign: "right", marginTop: "-0.25rem", marginBottom: "0.5rem" }}>
            <Link to="/forgot-password" style={styles.link}>
              Forgot password?
            </Link>
          </div>

          <button type="submit" disabled={loading} style={styles.btn}>
            {loading ? "Signing in..." : "Sign in"}
          </button>
        </form>

        {oauthConfig.google && (
          <>
            <div style={styles.divider}>
              <span style={styles.dividerText}>or</span>
            </div>
            <a href="/auth/google" style={styles.oauthBtn}>
              <GoogleIcon /> Sign in with Google
            </a>
          </>
        )}

        <p style={styles.footer}>
          Don't have an account?{" "}
          <Link to="/register" style={styles.link}>
            Sign up
          </Link>
        </p>
      </div>
    </div>
  );
}

function GoogleIcon() {
  return (
    <svg width="18" height="18" viewBox="0 0 18 18">
      <path fill="#4285F4" d="M17.64 9.2c0-.637-.057-1.251-.164-1.84H9v3.481h4.844c-.209 1.125-.843 2.078-1.796 2.716v2.259h2.908c1.702-1.567 2.684-3.875 2.684-6.615z"/>
      <path fill="#34A853" d="M9 18c2.43 0 4.467-.806 5.956-2.18l-2.908-2.259c-.806.54-1.837.86-3.048.86-2.344 0-4.328-1.584-5.036-3.711H.957v2.332C2.438 15.983 5.482 18 9 18z"/>
      <path fill="#FBBC05" d="M3.964 10.71c-.18-.54-.282-1.117-.282-1.71s.102-1.17.282-1.71V4.958H.957C.347 6.173 0 7.548 0 9s.348 2.827.957 4.042l3.007-2.332z"/>
      <path fill="#EA4335" d="M9 3.58c1.321 0 2.508.454 3.44 1.345l2.582-2.58C13.463.891 11.426 0 9 0 5.482 0 2.438 2.017.957 4.958L3.964 6.29C4.672 4.163 6.656 3.58 9 3.58z"/>
    </svg>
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
    marginTop: "0.25rem",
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
    cursor: "pointer",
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
