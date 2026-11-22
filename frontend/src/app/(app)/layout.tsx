"use client";
import { useEffect } from "react";
import { useAuth } from "@/providers/AuthProvider";
import { useRouter, usePathname } from "next/navigation";
import Link from "next/link";
import { Button } from "@/components/ui/button";

const NAV = [
  { label: "Documents", suffix: "documents" },
  { label: "Workflow", suffix: "workflow" },
  { label: "Rules", suffix: "rules" },
  { label: "Tests", suffix: "tests" },
  { label: "Playground", suffix: "playground" },
  { label: "Settings", suffix: "settings" },
];

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  const router = useRouter();
  const pathname = usePathname();
  useEffect(() => { if (!loading && !user) router.push("/login"); }, [loading, user, router]);
  if (loading || !user) return <div className="p-8">Loading…</div>;

  // extract workspaceId from path
  const m = pathname?.match(/\/w\/([^/]+)/);
  const ws = m?.[1];

  return (
    <div className="flex min-h-screen">
      <aside className="w-56 border-r p-4 space-y-2">
        <Link href="/workspaces" className="block font-bold mb-4">Workspaces</Link>
        {ws && NAV.map(n => (
          <Link key={n.suffix} href={`/w/${ws}/${n.suffix}`}
            className={`block px-2 py-1 rounded hover:bg-accent ${pathname?.endsWith(n.suffix) ? "bg-accent" : ""}`}>
            {n.label}
          </Link>
        ))}
        <div className="pt-4 text-xs text-muted-foreground truncate">{user.email}</div>
        <Button variant="ghost" size="sm" onClick={() => { /* signout */ }} className="w-full justify-start">Sign out</Button>
      </aside>
      <main className="flex-1 p-6">{children}</main>
    </div>
  );
}
