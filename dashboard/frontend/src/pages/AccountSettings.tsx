import { FormEvent, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

interface Session {
  id: string;
  userAgent: string | null;
  createdAt: string | null;
  expiresAt: string;
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div style={s.section}>
      <h2 style={s.sectionTitle}>{title}</h2>
      {children}
    </div>
  );
}

function SuccessMsg({ msg }: { msg: string }) {
  return msg ? <div style={s.successBox}>{msg}</div> : null;
}

function ErrorMsg({ msg }: { msg: string }) {
  return msg ? <div style={s.errorBox}>{msg}</div> : null;
}

export default function AccountSettings() {
  const { user, authFetch, refreshUser, logout } = useAuth();
  const navigate = useNavigate();

  // Profile
  const [displayName, setDisplayName] = useState(user?.displayName || "");
  const [avatarUrl, setAvatarUrl] = useState(user?.avatarUrl || "");
  const [profileMsg, setProfileMsg] = useState("");
  const [profileErr, setProfileErr] = useState("");

  // Password
  const [curPw, setCurPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [pwMsg, setPwMsg] = useState("");
  const [pwErr, setPwErr] = useState("");

  // Email change
  const [newEmail, setNewEmail] = useState("");
  const [emailCode, setEmailCode] = useState("");
  const [emailStep, setEmailStep] = useState<"form" | "verify">("form");
  const [emailMsg, setEmailMsg] = useState("");
  const [emailErr, setEmailErr] = useState("");

  // Sessions
  const [sessions, setSessions] = useState<Session[]>([]);

  // Delete account
  const [deleteConfirm, setDeleteConfirm] = useState("");
  const [deletePw, setDeletePw] = useState("");
  const [deleteErr, setDeleteErr] = useState("");

  useEffect(() => {
    authFetch("/account/sessions")
      .then((r) => (r.ok ? r.json() : []))
      .then(setSessions)
      .catch(() => {});
  }, []);

  const saveProfile = async (e: FormEvent) => {
    e.preventDefault();
    setProfileMsg("");
    setProfileErr("");
    const resp = await authFetch("/account/profile", {
      method: "PUT",
      body: JSON.stringify({ display_name: displayName, avatar_url: avatarUrl }),
    });
    const data = await resp.json();
    if (resp.ok) {
      setProfileMsg(data.message);
      refreshUser();
    } else {
      setProfileErr(data.detail || "Update failed");
    }
  };

  const changePassword = async (e: FormEvent) => {
    e.preventDefault();
    setPwMsg("");
    setPwErr("");
    if (newPw.length < 8) {
      setPwErr("New password must be at least 8 characters");
      return;
    }
    const resp = await authFetch("/account/password", {
      method: "PUT",
      body: JSON.stringify({ current_password: curPw, new_password: newPw }),
    });
    const data = await resp.json();
    if (resp.ok) {
      setPwMsg(data.message);
      setCurPw("");
      setNewPw("");
    } else {
      setPwErr(data.detail || "Failed to change password");
    }
  };

  const requestEmailChange = async (e: FormEvent) => {
    e.preventDefault();
    setEmailMsg("");
    setEmailErr("");
    const resp = await authFetch("/account/change-email", {
      method: "POST",
      body: JSON.stringify({ new_email: newEmail }),
    });
    const data = await resp.json();
    if (resp.ok) {
      setEmailStep("verify");
      setEmailMsg(data.message);
    } else {
      setEmailErr(data.detail || "Failed");
    }
  };

  const confirmEmailChange = async (e: FormEvent) => {
    e.preventDefault();
    setEmailMsg("");
    setEmailErr("");
    const resp = await authFetch("/account/verify-email-change", {
      method: "POST",
      body: JSON.stringify({ code: emailCode }),
    });
    const data = await resp.json();
    if (resp.ok) {
      setEmailMsg(data.message);
      setEmailStep("form");
      setNewEmail("");
      setEmailCode("");
      refreshUser();
    } else {
      setEmailErr(data.detail || "Invalid code");
    }
  };

  const revokeSession = async (id: string) => {
    await authFetch(`/account/sessions/${id}`, { method: "DELETE" });
    setSessions((prev) => prev.filter((s) => s.id !== id));
  };

  const deleteAccount = async (e: FormEvent) => {
    e.preventDefault();
    setDeleteErr("");
    if (deleteConfirm !== user?.email) {
      setDeleteErr("Email doesn't match");
      return;
    }
    const resp = await authFetch("/account", {
      method: "DELETE",
      body: JSON.stringify({ password: deletePw || null }),
    });
    const data = await resp.json();
    if (resp.ok) {
      await logout();
      navigate("/login");
    } else {
      setDeleteErr(data.detail || "Delete failed");
    }
  };

  return (
    <div style={s.page}>
      <div style={s.container}>
        <h1 style={s.pageTitle}>Account Settings</h1>

        {/* Profile */}
        <Section title="Profile">
          <SuccessMsg msg={profileMsg} />
          <ErrorMsg msg={profileErr} />
          <form onSubmit={saveProfile} style={s.form}>
            <label style={s.label}>Display name</label>
            <input
              style={s.input}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="Your name"
            />
            <label style={s.label}>Avatar URL</label>
            <input
              style={s.input}
              value={avatarUrl}
              onChange={(e) => setAvatarUrl(e.target.value)}
              placeholder="https://..."
            />
            <label style={s.label}>Email</label>
            <input style={{ ...s.input, opacity: 0.6 }} value={user?.email || ""} readOnly />
            <button type="submit" style={s.btn}>
              Save profile
            </button>
          </form>
        </Section>

        {/* Password */}
        {user?.hasPassword && (
          <Section title="Change password">
            <SuccessMsg msg={pwMsg} />
            <ErrorMsg msg={pwErr} />
            <form onSubmit={changePassword} style={s.form}>
              <label style={s.label}>Current password</label>
              <input
                type="password"
                style={s.input}
                value={curPw}
                onChange={(e) => setCurPw(e.target.value)}
                required
              />
              <label style={s.label}>New password</label>
              <input
                type="password"
                style={s.input}
                value={newPw}
                onChange={(e) => setNewPw(e.target.value)}
                required
                placeholder="Min. 8 characters"
              />
              <button type="submit" style={s.btn}>
                Change password
              </button>
            </form>
          </Section>
        )}

        {/* Email change */}
        <Section title="Change email">
          <SuccessMsg msg={emailMsg} />
          <ErrorMsg msg={emailErr} />
          {emailStep === "form" ? (
            <form onSubmit={requestEmailChange} style={s.form}>
              <label style={s.label}>New email address</label>
              <input
                type="email"
                style={s.input}
                value={newEmail}
                onChange={(e) => setNewEmail(e.target.value)}
                required
                placeholder="new@example.com"
              />
              <button type="submit" style={s.btn}>
                Send verification code
              </button>
            </form>
          ) : (
            <form onSubmit={confirmEmailChange} style={s.form}>
              <label style={s.label}>6-digit code sent to {newEmail}</label>
              <input
                style={s.input}
                value={emailCode}
                onChange={(e) => setEmailCode(e.target.value)}
                maxLength={6}
                placeholder="000000"
                inputMode="numeric"
              />
              <button type="submit" style={s.btn}>
                Confirm email change
              </button>
              <button
                type="button"
                onClick={() => { setEmailStep("form"); setEmailErr(""); setEmailMsg(""); }}
                style={s.ghostBtn}
              >
                Cancel
              </button>
            </form>
          )}
        </Section>

        {/* Connected accounts */}
        <Section title="Connected accounts">
          <div style={s.row}>
            <span style={s.label}>Google</span>
            <span style={{ color: user?.googleLinked ? "var(--green)" : "var(--muted)", fontSize: "0.85rem" }}>
              {user?.googleLinked ? "Connected" : "Not connected"}
            </span>
          </div>
        </Section>

        {/* Sessions */}
        <Section title="Active sessions">
          {sessions.length === 0 ? (
            <p style={{ color: "var(--muted)", fontSize: "0.875rem" }}>No active sessions</p>
          ) : (
            sessions.map((sess) => (
              <div key={sess.id} style={s.sessionRow}>
                <div>
                  <div style={{ fontSize: "0.8rem", color: "var(--fg, #fff)" }}>
                    {sess.userAgent?.slice(0, 60) || "Unknown device"}
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 2 }}>
                    Expires {new Date(sess.expiresAt).toLocaleDateString()}
                  </div>
                </div>
                <button onClick={() => revokeSession(sess.id)} style={s.dangerGhostBtn}>
                  Revoke
                </button>
              </div>
            ))
          )}
        </Section>

        {/* Danger zone */}
        <Section title="Danger zone">
          <p style={{ color: "var(--muted)", fontSize: "0.875rem", marginBottom: "1rem" }}>
            This permanently deletes your account and all associated data.
          </p>
          <ErrorMsg msg={deleteErr} />
          <form onSubmit={deleteAccount} style={s.form}>
            <label style={s.label}>Type your email to confirm: {user?.email}</label>
            <input
              style={s.input}
              value={deleteConfirm}
              onChange={(e) => setDeleteConfirm(e.target.value)}
              placeholder={user?.email || ""}
            />
            {user?.hasPassword && (
              <>
                <label style={s.label}>Your password</label>
                <input
                  type="password"
                  style={s.input}
                  value={deletePw}
                  onChange={(e) => setDeletePw(e.target.value)}
                  required
                />
              </>
            )}
            <button type="submit" style={s.deleteBtn}>
              Permanently delete account
            </button>
          </form>
        </Section>
      </div>
    </div>
  );
}

const s: Record<string, React.CSSProperties> = {
  page: { minHeight: "100vh", background: "var(--bg)", padding: "2rem 1rem" },
  container: { maxWidth: 600, margin: "0 auto", display: "flex", flexDirection: "column", gap: "1.5rem" },
  pageTitle: { color: "var(--fg, #fff)", fontSize: "1.5rem", fontWeight: 700, margin: "0 0 0.5rem" },
  section: {
    background: "var(--surface)",
    border: "1px solid var(--border)",
    borderRadius: "0.75rem",
    padding: "1.25rem",
  },
  sectionTitle: { color: "var(--fg, #fff)", fontSize: "1rem", fontWeight: 600, margin: "0 0 1rem" },
  form: { display: "flex", flexDirection: "column" },
  label: { color: "var(--muted)", fontSize: "0.8rem", marginBottom: "0.3rem", fontWeight: 500 },
  input: {
    background: "var(--surface-2, var(--bg))",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    color: "var(--fg, #fff)",
    padding: "0.6rem 0.75rem",
    fontSize: "0.875rem",
    marginBottom: "0.75rem",
    outline: "none",
    width: "100%",
    boxSizing: "border-box",
  },
  btn: {
    background: "var(--brand)",
    color: "#fff",
    border: "none",
    borderRadius: "0.5rem",
    padding: "0.6rem",
    fontWeight: 600,
    fontSize: "0.875rem",
    cursor: "pointer",
    alignSelf: "flex-start",
  },
  ghostBtn: {
    background: "none",
    border: "1px solid var(--border)",
    borderRadius: "0.5rem",
    padding: "0.5rem 0.75rem",
    color: "var(--muted)",
    fontSize: "0.875rem",
    cursor: "pointer",
    marginTop: "0.5rem",
    alignSelf: "flex-start",
  },
  deleteBtn: {
    background: "rgba(239,68,68,0.15)",
    border: "1px solid rgba(239,68,68,0.4)",
    borderRadius: "0.5rem",
    padding: "0.6rem",
    color: "#EF4444",
    fontWeight: 600,
    fontSize: "0.875rem",
    cursor: "pointer",
    alignSelf: "flex-start",
    marginTop: "0.25rem",
  },
  dangerGhostBtn: {
    background: "none",
    border: "1px solid rgba(239,68,68,0.4)",
    borderRadius: "0.375rem",
    padding: "0.25rem 0.6rem",
    color: "#EF4444",
    fontSize: "0.8rem",
    cursor: "pointer",
  },
  row: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "0.5rem 0",
    borderBottom: "1px solid var(--border)",
  },
  sessionRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "0.6rem 0",
    borderBottom: "1px solid var(--border)",
  },
  errorBox: {
    background: "rgba(239,68,68,0.1)",
    border: "1px solid rgba(239,68,68,0.4)",
    borderRadius: "0.5rem",
    color: "#EF4444",
    padding: "0.6rem 0.75rem",
    fontSize: "0.85rem",
    marginBottom: "0.75rem",
  },
  successBox: {
    background: "rgba(16,185,129,0.1)",
    border: "1px solid rgba(16,185,129,0.4)",
    borderRadius: "0.5rem",
    color: "#10B981",
    padding: "0.6rem 0.75rem",
    fontSize: "0.85rem",
    marginBottom: "0.75rem",
  },
};
