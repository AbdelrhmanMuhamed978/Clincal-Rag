import { auth } from "./firebase";

const BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:5100";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

export async function api<T = any>(path: string, init?: RequestInit): Promise<T> {
  const token = await auth.currentUser?.getIdToken();
  const headers: Record<string, string> = {};
  if (token) headers.Authorization = `Bearer ${token}`;
  // Always set Content-Type for non-FormData bodies
  const isFormData = init?.body instanceof FormData;
  if (!isFormData) headers["Content-Type"] = "application/json";
  if (init?.headers) {
    for (const [k, v] of Object.entries(init.headers)) headers[k] = v;
  }
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new ApiError(res.status, text || res.statusText);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const get = <T = any>(p: string) => api<T>(p);
export const post = <T = any>(p: string, body?: any) => api<T>(p, { method: "POST", body: body ? JSON.stringify(body) : undefined });
export const postForm = <T = any>(p: string, formData: FormData) => api<T>(p, { method: "POST", body: formData });
export const patch = <T = any>(p: string, body?: any) => api<T>(p, { method: "PATCH", body: body ? JSON.stringify(body) : undefined });
export const del = <T = any>(p: string) => api<T>(p, { method: "DELETE" });
