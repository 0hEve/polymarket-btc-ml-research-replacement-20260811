import { createContext, useContext, useEffect, useRef, useState, ReactNode } from "react";

export interface AuthUser {
  id: string;
  email: string;
  displayName: string | null;
  avatarUrl: string | null;
  isAdmin: boolean;
  isVerified: boolean;
  hasPassword: boolean;
  googleLinked: boolean;
}

export interface OAuthConfig {
  google: boolean;
}

interface AuthContextType {
  user: AuthUser | null;
  isLoading: boolean;
  oauthConfig: OAuthConfig;
  login: (email: string, password: string) => Promise<void>;
  loginWithToken: (token: string, userData: AuthUser) => void;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
  authFetch: (url: string, options?: RequestInit) => Promise<Response>;
}

const AuthContext = createContext<AuthContextType | null>(null);
const TOKEN_KEY = "polyview_token";

export function useAuth(): AuthContextType {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [oauthConfig, setOauthConfig] = useState<OAuthConfig>({ google: false });
  const tokenRef = useRef<string | null>(null);

  useEffect(() => {
    fetch("/auth/config")
      .then((r) => r.ok ? r.json() : null)
      .then((data) => { if (data) setOauthConfig(data); })
      .catch(() => {});
  }, []);

  // Authenticated fetch — always injects Bearer token
  const authFetch = (url: string, options: RequestInit = {}): Promise<Response> => {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...(options.headers as Record<string, string>),
    };
    if (tokenRef.current) {
      headers["Authorization"] = `Bearer ${tokenRef.current}`;
    }
    return fetch(url, { ...options, headers, credentials: "include" });
  };

  const _saveToken = (token: string) => {
    tokenRef.current = token;
    try { localStorage.setItem(TOKEN_KEY, token); } catch {}
  };

  const _clearToken = () => {
    tokenRef.current = null;
    try { localStorage.removeItem(TOKEN_KEY); } catch {}
  };

  const fetchMe = async (token?: string): Promise<AuthUser | null> => {
    if (token) tokenRef.current = token;
    try {
      const resp = await authFetch("/auth/me");
      if (resp.ok) {
        const data: AuthUser = await resp.json();
        setUser(data);
        return data;
      }
    } catch {
      // network error
    }
    return null;
  };

  const tryRefresh = async (): Promise<boolean> => {
    try {
      const resp = await fetch("/auth/refresh", {
        method: "POST",
        credentials: "include",
      });
      if (resp.ok) {
        const data = await resp.json();
        _saveToken(data.access_token);
        setUser(data.user);
        return true;
      }
    } catch {
      // network error or no cookie
    }
    return false;
  };

  // On mount: restore session via localStorage → cookie refresh → give up
  useEffect(() => {
    const restore = async () => {
      // 1. OAuth callback token in URL
      const params = new URLSearchParams(window.location.search);
      const urlToken = params.get("access_token");
      if (urlToken) {
        window.history.replaceState({}, "", window.location.pathname);
        const u = await fetchMe(urlToken);
        if (u) { _saveToken(urlToken); setIsLoading(false); return; }
      }

      // 2. Stored access token (survives page refresh and browser restart)
      const stored = (() => { try { return localStorage.getItem(TOKEN_KEY); } catch { return null; } })();
      if (stored) {
        const u = await fetchMe(stored);
        if (u) { setIsLoading(false); return; }
        _clearToken(); // token expired or invalid, discard it
      }

      // 3. Cookie-based refresh token (long-term persistence)
      await tryRefresh();
      setIsLoading(false);
    };
    restore();
  }, []);

  // Proactively refresh access token every 55 minutes (before 60-min expiry)
  useEffect(() => {
    if (!user) return;
    const interval = setInterval(async () => {
      const ok = await tryRefresh();
      if (!ok && tokenRef.current) {
        // Cookie refresh failed, but token still in memory — fine until it expires
      }
    }, 55 * 60 * 1000);
    return () => clearInterval(interval);
  }, [user]);

  const loginWithToken = (token: string, userData: AuthUser): void => {
    _saveToken(token);
    setUser(userData);
  };

  const login = async (email: string, password: string): Promise<void> => {
    const resp = await fetch("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify({ email, password }),
    });
    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || "Login failed");
    }
    const data = await resp.json();
    _saveToken(data.access_token);
    setUser(data.user);
  };

  const logout = async (): Promise<void> => {
    try {
      await authFetch("/auth/logout", { method: "POST" });
    } catch {
      // ignore errors
    }
    _clearToken();
    setUser(null);
  };

  const refreshUser = async (): Promise<void> => {
    await fetchMe();
  };

  return (
    <AuthContext.Provider value={{ user, isLoading, oauthConfig, login, loginWithToken, logout, refreshUser, authFetch }}>
      {children}
    </AuthContext.Provider>
  );
}
