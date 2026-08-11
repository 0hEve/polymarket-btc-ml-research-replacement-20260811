import { useRef, useState } from "react";
import { Moon, Radio, Sun, User } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useAuth } from "../contexts/AuthContext";

export type TabId = "dashboard" | "analytics" | "pricing" | "contact";

const BASE_TABS: { id: TabId; label: string; adminOnly?: boolean }[] = [
  { id: "dashboard", label: "Dashboard" },
  { id: "analytics", label: "Analytics", adminOnly: true },
  { id: "pricing", label: "Pricing" },
  { id: "contact", label: "Contact" },
];

interface HeaderProps {
  dark: boolean;
  onToggleTheme: () => void;
  connected: boolean;
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
}

export default function Header({ dark, onToggleTheme, connected, activeTab, onTabChange }: HeaderProps) {
  const { user, isLoading, logout } = useAuth();
  const navigate = useNavigate();
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const dropdownRef = useRef<HTMLDivElement>(null);

  const tabs = BASE_TABS.filter((t) => !t.adminOnly || user?.isAdmin);

  const handleLogout = async () => {
    setDropdownOpen(false);
    await logout();
    navigate("/login");
  };

  const initials = user?.displayName
    ? user.displayName.split(" ").map((w) => w[0]).join("").toUpperCase().slice(0, 2)
    : user?.email?.[0]?.toUpperCase() ?? "?";

  return (
    <header
      style={{ borderBottom: "1px solid var(--border)", background: "var(--surface)" }}
      className="sticky top-0 z-10 px-6 py-0 flex items-center justify-between"
    >
      {/* Left: branding + tabs */}
      <div className="flex items-center gap-6">
        <div className="flex items-center gap-3 py-3">
          <span
            style={{ color: "var(--brand)", fontWeight: 700, fontSize: "1.25rem", letterSpacing: "-0.02em" }}
          >
            PolyView
          </span>
          <div className="flex items-center gap-1.5">
            <Radio
              size={12}
              style={{ color: connected ? "var(--green)" : "var(--muted)" }}
              className={connected ? "animate-pulse" : ""}
            />
            <span style={{ color: "var(--muted)", fontSize: "0.75rem" }}>
              {connected ? "Live" : "Connecting..."}
            </span>
          </div>
        </div>

        {/* Tabs */}
        <nav className="flex items-center gap-1">
          {tabs.map((tab) => (
            <button
              key={tab.id}
              onClick={() => onTabChange(tab.id)}
              style={{
                color: activeTab === tab.id ? "var(--brand)" : "var(--muted)",
                borderBottom: activeTab === tab.id ? "2px solid var(--brand)" : "2px solid transparent",
                background: "none",
                fontWeight: activeTab === tab.id ? 600 : 400,
                fontSize: "0.875rem",
                padding: "0.75rem 0.75rem",
                cursor: "pointer",
                transition: "color 0.15s, border-color 0.15s",
              }}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </div>

      {/* Right: theme toggle + user menu / sign-in */}
      <div className="flex items-center gap-2">
        <button
          onClick={onToggleTheme}
          style={{ color: "var(--muted)", background: "var(--surface-2)", border: "1px solid var(--border)" }}
          className="rounded-lg p-2 hover:opacity-80 transition-opacity"
        >
          {dark ? <Sun size={16} /> : <Moon size={16} />}
        </button>

        {!user && !isLoading && (
          <div style={{ display: "flex", gap: "0.4rem" }}>
            <button
              onClick={() => navigate("/login")}
              style={{
                background: "none",
                border: "1px solid var(--border)",
                borderRadius: "0.5rem",
                color: "var(--fg, #fff)",
                padding: "0.3rem 0.75rem",
                fontSize: "0.8rem",
                fontWeight: 500,
                cursor: "pointer",
              }}
            >
              Sign in
            </button>
            <button
              onClick={() => navigate("/register")}
              style={{
                background: "var(--brand)",
                border: "none",
                borderRadius: "0.5rem",
                color: "#fff",
                padding: "0.3rem 0.75rem",
                fontSize: "0.8rem",
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              Sign up
            </button>
          </div>
        )}

        {user && (
          <div ref={dropdownRef} style={{ position: "relative" }}>
            <button
              onClick={() => setDropdownOpen((o) => !o)}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.4rem",
                background: "var(--surface-2)",
                border: "1px solid var(--border)",
                borderRadius: "0.5rem",
                padding: "0.3rem 0.6rem",
                cursor: "pointer",
                color: "var(--fg, #fff)",
              }}
            >
              {user.avatarUrl ? (
                <img
                  src={user.avatarUrl}
                  alt="avatar"
                  style={{ width: 24, height: 24, borderRadius: "50%", objectFit: "cover" }}
                />
              ) : (
                <div
                  style={{
                    width: 24,
                    height: 24,
                    borderRadius: "50%",
                    background: "var(--brand)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    fontSize: "0.65rem",
                    fontWeight: 700,
                    color: "#fff",
                  }}
                >
                  {initials}
                </div>
              )}
              <span style={{ fontSize: "0.8rem", fontWeight: 500, maxWidth: 100, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {user.displayName || user.email}
              </span>
            </button>

            {dropdownOpen && (
              <div
                style={{
                  position: "absolute",
                  right: 0,
                  top: "calc(100% + 0.4rem)",
                  background: "var(--surface)",
                  border: "1px solid var(--border)",
                  borderRadius: "0.625rem",
                  minWidth: 180,
                  boxShadow: "0 8px 24px rgba(0,0,0,0.35)",
                  zIndex: 100,
                  overflow: "hidden",
                }}
              >
                <div style={{ padding: "0.6rem 0.75rem", borderBottom: "1px solid var(--border)" }}>
                  <div style={{ fontSize: "0.8rem", fontWeight: 600, color: "var(--fg, #fff)" }}>
                    {user.displayName || "User"}
                  </div>
                  <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 2 }}>
                    {user.email}
                  </div>
                </div>
                <button
                  onClick={() => { setDropdownOpen(false); navigate("/account"); }}
                  style={dropdownItemStyle}
                >
                  <User size={14} /> Account settings
                </button>
                <button onClick={handleLogout} style={{ ...dropdownItemStyle, color: "#EF4444" }}>
                  Sign out
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </header>
  );
}

const dropdownItemStyle: React.CSSProperties = {
  display: "flex",
  alignItems: "center",
  gap: "0.5rem",
  width: "100%",
  padding: "0.6rem 0.75rem",
  background: "none",
  border: "none",
  color: "var(--fg, #fff)",
  fontSize: "0.85rem",
  cursor: "pointer",
  textAlign: "left",
};
