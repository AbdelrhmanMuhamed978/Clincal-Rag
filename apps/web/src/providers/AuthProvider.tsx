"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  get,
  post,
  refreshAccessToken,
  setAccessToken,
} from "@/lib/api";
import type { AuthResponse, User } from "@/lib/types";

interface AuthContextValue {
  user: User | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<User>;
  register: (email: string, password: string, displayName?: string) => Promise<User>;
  logout: () => Promise<void>;
  refresh: () => Promise<User | null>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      // On public auth pages there is no session to refresh; skipping avoids a
      // noisy 401 request before the user signs in.
      const publicPaths = ["/login", "/register", "/verify-email", "/forgot-password", "/reset-password"];
      if (publicPaths.some((path) => window.location.pathname.startsWith(path))) {
        setLoading(false);
        return;
      }
      try {
        const refreshed = await refreshAccessToken();
        if (refreshed && !cancelled) {
          const me = await get<User>("/auth/me");
          if (!cancelled) setUser(me);
        }
      } catch {
        if (!cancelled) setUser(null);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const login = useCallback(
    async (email: string, password: string) => {
      const data = await post<AuthResponse>("/auth/login", { email, password });
      queryClient.clear();
      setAccessToken(data.accessToken);
      setUser(data.user);
      return data.user;
    },
    [queryClient],
  );

  const register = useCallback(
    async (email: string, password: string, displayName?: string) => {
      const data = await post<AuthResponse>("/auth/register", {
        email,
        password,
        displayName: displayName || undefined,
      });
      queryClient.clear();
      setAccessToken(data.accessToken);
      setUser(data.user);
      return data.user;
    },
    [queryClient],
  );

  const logout = useCallback(async () => {
    try {
      await post("/auth/logout");
    } catch {
      // best effort
    } finally {
      setAccessToken(null);
      setUser(null);
      queryClient.clear();
    }
  }, [queryClient]);

  const refresh = useCallback(async () => {
    const refreshed = await refreshAccessToken();
    if (!refreshed) {
      setUser(null);
      return null;
    }
    const me = await get<User>("/auth/me");
    setUser(me);
    return me;
  }, []);

  const value = useMemo(
    () => ({ user, loading, login, register, logout, refresh }),
    [user, loading, login, register, logout, refresh],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext);
  if (!value) throw new Error("useAuth must be used inside AuthProvider");
  return value;
}
