import { lazy, Suspense, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./contexts/AuthContext";
import { useSSE } from "./hooks/useSSE";

import Header, { TabId } from "./components/Header";
import ProtectedRoute from "./components/ProtectedRoute";
const Analytics = lazy(() => import("./components/Analytics"));
const BankrollChart = lazy(() => import("./components/BankrollChart"));
const BotCard = lazy(() => import("./components/BotCard"));
const Contact = lazy(() => import("./components/Contact"));
const Pricing = lazy(() => import("./components/Pricing"));
const AccountSettings = lazy(() => import("./pages/AccountSettings"));
const ForgotPassword = lazy(() => import("./pages/ForgotPassword"));
const Login = lazy(() => import("./pages/Login"));
const Register = lazy(() => import("./pages/Register"));
const ResetPassword = lazy(() => import("./pages/ResetPassword"));
const VerifyEmail = lazy(() => import("./pages/VerifyEmail"));

function LoadingView() {
  return (
    <div style={{ padding: "2rem", textAlign: "center", color: "var(--muted)" }}>
      Loading…
    </div>
  );
}

// ── Main dashboard (all 4 tabs) ────────────────────────────────────────────────
function DashboardView() {
  const { user } = useAuth();
  const [dark, setDark] = useState(true);
  const [activeTab, setActiveTab] = useState<TabId>("dashboard");
  const { bots, connected } = useSSE();

  const handleTabChange = (tab: TabId) => {
    if (tab === "analytics" && !user?.isAdmin) return;
    setActiveTab(tab);
  };

  return (
    <div className={dark ? "" : "light"} style={{ minHeight: "100vh", background: "var(--bg)" }}>
      <Header
        dark={dark}
        onToggleTheme={() => setDark((d) => !d)}
        connected={connected}
        activeTab={activeTab}
        onTabChange={handleTabChange}
      />

      {/* Email verification banner */}
      {user && !user.isVerified && (
        <div
          style={{
            background: "rgba(245,158,11,0.12)",
            borderBottom: "1px solid rgba(245,158,11,0.35)",
            padding: "0.6rem 1rem",
            color: "#F59E0B",
            fontSize: "0.85rem",
            textAlign: "center",
          }}
        >
          Please verify your email address.{" "}
          <a href="/verify-email" style={{ color: "#F59E0B", fontWeight: 600 }}>
            Verify now
          </a>
        </div>
      )}

      <main
        style={{ maxWidth: 1200, margin: "0 auto", padding: "1.25rem 1rem" }}
        className="flex flex-col gap-5"
      >
        <Suspense fallback={<LoadingView />}>
          {activeTab === "dashboard" && (
            <>
              <BankrollChart bots={bots} />

              {bots.length === 0 && (
                <div
                  style={{ color: "var(--muted)", border: "1px solid var(--border)", background: "var(--surface)" }}
                  className="rounded-2xl p-10 text-center text-sm"
                >
                  Waiting for bots to connect...
                  <br />
                  <span style={{ fontSize: "0.75rem", opacity: 0.6 }}>
                    Start a paper trader: <code>python -m NN_Poly_bot.live.paper_trader</code>
                  </span>
                </div>
              )}

              {bots.map((bot) => (
                <BotCard key={bot.bot_id} bot={bot} />
              ))}
            </>
          )}

          {activeTab === "analytics" && user?.isAdmin && <Analytics bots={bots} />}
          {activeTab === "pricing" && <Pricing onContact={() => setActiveTab("contact")} />}
          {activeTab === "contact" && <Contact />}
        </Suspense>
      </main>
    </div>
  );
}

// ── Root with routing ──────────────────────────────────────────────────────────
export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Suspense fallback={<LoadingView />}>
          <Routes>
            <Route path="/login" element={<Login />} />
            <Route path="/register" element={<Register />} />
            <Route path="/verify-email" element={<VerifyEmail />} />
            <Route path="/forgot-password" element={<ForgotPassword />} />
            <Route path="/reset-password" element={<ResetPassword />} />
            <Route
              path="/account"
              element={
                <ProtectedRoute>
                  <AccountSettings />
                </ProtectedRoute>
              }
            />
            <Route path="/" element={<DashboardView />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </AuthProvider>
  );
}
