import { FormEvent, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

const RESEND_COOLDOWN = 60;

export default function VerifyEmail() {
  const { user, authFetch, refreshUser, loginWithToken } = useAuth();
  const navigate = useNavigate();

  const [code, setCode] = useState<string[]>(Array(6).fill(""));
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [loading, setLoading] = useState(false);
  const [cooldown, setCooldown] = useState(0);
  const inputRefs = useRef<(HTMLInputElement | null)[]>([]);

  useEffect(() => {
    if (user?.isVerified) navigate("/", { replace: true });
  }, [user, navigate]);

  // Re-hydrate context from sessionStorage token if page was refreshed
  useEffect(() => {
    const regToken = sessionStorage.getItem("reg_token");
    if (regToken && !user) {
      fetch("/auth/me", { headers: { Authorization: `Bearer ${regToken}` } })
        .then((r) => r.ok ? r.json() : null)
        .then((u) => { if (u) loginWithToken(regToken, u); })
        .catch(() => {});
    }
  }, []);

  useEffect(() => {
    if (cooldown <= 0) return;
    const t = setTimeout(() => setCooldown((c) => c - 1), 1000);
    return () => clearTimeout(t);
  }, [cooldown]);

  const handleChange = (i: number, val: string) => {
    if (!/^\d*$/.test(val)) return;
    const next = [...code];
    next[i] = val.slice(-1);
    setCode(next);
    if (val && i < 5) inputRefs.current[i + 1]?.focus();
  };

  const handleKeyDown = (i: number, e: React.KeyboardEvent) => {
    if (e.key === "Backspace" && !code[i] && i > 0) {
      inputRefs.current[i - 1]?.focus();
    }
  };

  const handlePaste = (e: React.ClipboardEvent) => {
    const digits = e.clipboardData.getData("text").replace(/\D/g, "").slice(0, 6);
    if (digits.length === 6) {
      setCode(digits.split(""));
      inputRefs.current[5]?.focus();
    }
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const fullCode = code.join("");
    if (fullCode.length < 6) {
      setError("Please enter all 6 digits");
      return;
    }
    setError("");
    setLoading(true);
    try {
      const resp = await authFetch("/auth/verify-email", {
        method: "POST",
        body: JSON.stringify({ code: fullCode }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Invalid code");
      sessionStorage.removeItem("reg_token");
      await refreshUser();
      navigate("/", { replace: true });
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Verification failed");
    } finally {
      setLoading(false);
    }
  };

  const handleResend = async () => {
    if (cooldown > 0) return;
    try {
      const resp = await authFetch("/auth/resend-verification", { method: "POST" });
      if (resp.ok) {
        setSuccess("A new code has been sent.");
        setCooldown(RESEND_COOLDOWN);
      }
    } catch {
      // ignore
    }
  };

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        <div style={styles.logo}>PolyView</div>
        <h1 style={styles.title}>Verify your email</h1>
        <p style={styles.subtitle}>
          We sent a 6-digit code to your email. Enter it below to continue.
        </p>

        {error && <div style={styles.errorBox}>{error}</div>}
        {success && <div style={styles.successBox}>{success}</div>}

        <form onSubmit={handleSubmit}>
          <div style={styles.codeRow} onPaste={handlePaste}>
            {code.map((digit, i) => (
              <input
                key={i}
                ref={(el) => { inputRefs.current[i] = el; }}
                type="text"
                inputMode="numeric"
                maxLength={1}
                value={digit}
                onChange={(e) => handleChange(i, e.target.value)}
                onKeyDown={(e) => handleKeyDown(i, e)}
                autoFocus={i === 0}
                style={styles.codeInput}
              />
            ))}
          </div>

          <button type="submit" disabled={loading} style={styles.btn}>
            {loading ? "Verifying..." : "Verify"}
          </button>
        </form>

        <button onClick={handleResend} disabled={cooldown > 0} style={styles.resendBtn}>
          {cooldown > 0 ? `Resend code in ${cooldown}s` : "Resend code"}
        </button>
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
    margin: "0 0 0.5rem",
  },
  subtitle: { color: "var(--muted)", fontSize: "0.875rem", marginBottom: "1.5rem" },
  codeRow: {
    display: "flex",
    gap: "0.5rem",
    marginBottom: "1.25rem",
    justifyContent: "center",
  },
  codeInput: {
    width: 48,
    height: 56,
    textAlign: "center",
    fontSize: "1.5rem",
    fontWeight: 700,
    background: "var(--surface-2, var(--surface))",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    color: "var(--fg, #fff)",
    outline: "none",
  },
  btn: {
    width: "100%",
    background: "var(--brand)",
    color: "#fff",
    border: "none",
    borderRadius: "0.5rem",
    padding: "0.7rem",
    fontWeight: 600,
    fontSize: "0.9rem",
    cursor: "pointer",
  },
  resendBtn: {
    width: "100%",
    background: "none",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    padding: "0.6rem",
    color: "var(--muted)",
    fontSize: "0.875rem",
    cursor: "pointer",
    marginTop: "0.75rem",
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
