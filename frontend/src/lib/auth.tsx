import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { Navigate, useLocation } from "react-router-dom";
import { fetchAuthConfig, fetchMe, signOut as apiSignOut, type AuthConfig, type User } from "@/api/auth";

/** Who is signed in, for the whole app (#155). Asked once at start; the pages that change it (sign in, sign out,
 * account) update it here so the header and guards follow at once. */

type Status = "loading" | "signed-in" | "signed-out";

interface AuthState {
  status: Status;
  user: User | null;
  config: AuthConfig | null;
  /** True when this server does not use accounts (the token model); the guards then let everyone through. */
  open: boolean;
  setUser: (user: User | null) => void;
  signOut: () => Promise<void>;
  refresh: () => Promise<void>;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUserState] = useState<User | null>(null);
  const [config, setConfig] = useState<AuthConfig | null>(null);
  const [status, setStatus] = useState<Status>("loading");

  const refresh = useCallback(async () => {
    try {
      const [loadedConfig, me] = await Promise.all([fetchAuthConfig(), fetchMe()]);
      setConfig(loadedConfig);
      setUserState(me);
      setStatus(me ? "signed-in" : "signed-out");
    } catch {
      // The API is unreachable: treat as signed out, so the public pages still work and the sign-in page can say so.
      setUserState(null);
      setStatus("signed-out");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const setUser = useCallback((next: User | null) => {
    setUserState(next);
    setStatus(next ? "signed-in" : "signed-out");
  }, []);

  const signOut = useCallback(async () => {
    try {
      await apiSignOut();
    } finally {
      setUser(null);
    }
  }, [setUser]);

  const value = useMemo<AuthState>(
    () => ({ status, user, config, open: config?.accounts_required === false, setUser, signOut, refresh }),
    [status, user, config, setUser, signOut, refresh]
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

/** The auth state where a provider exists, null otherwise (components rendered alone in tests). */
export function useOptionalAuth(): AuthState | null {
  return useContext(AuthContext);
}

/** True when this server uses accounts: project keys are then not shown or used (#155). */
export function useAccountsMode(): boolean {
  const auth = useContext(AuthContext);
  return Boolean(auth && auth.config?.accounts_required);
}

export function useAuth(): AuthState {
  const context = useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used inside AuthProvider");
  return context;
}

/** Where to go after signing in. Only a path on this site: `//evil.example` or `https://...` in the address would
 * otherwise send someone who just typed their password to another site. */
export function safeNext(next: string | null | undefined, fallback = "/start"): string {
  if (!next || !next.startsWith("/") || next.startsWith("//") || next.startsWith("/\\")) return fallback;
  return next;
}

/** Wraps the tool's pages: signed-out visitors go to sign in, and come back here afterwards. */
export function RequireAuth({ children }: { children: ReactNode }) {
  const { status, open, config } = useAuth();
  const location = useLocation();
  // No accounts on this server; or the API could not be reached, in which case the page's own requests say so. The
  // server checks every request either way: this guard only spares a signed-out visitor a page of errors.
  if (open || (status === "signed-out" && config === null)) return <>{children}</>;
  if (status === "loading") {
    return (
      <div role="status" className="mx-auto max-w-md px-4 py-24 text-center text-sm text-muted-foreground">
        Checking your sign-in...
      </div>
    );
  }
  if (status === "signed-out") {
    const next = `${location.pathname}${location.search}`;
    return <Navigate to={`/login?next=${encodeURIComponent(next)}`} replace />;
  }
  return <>{children}</>;
}
