"use client";
import { useState } from "react";
import { signInWithEmailAndPassword } from "firebase/auth";
import { auth } from "@/lib/firebase";
import { useRouter } from "next/navigation";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export default function LoginPage() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState("");
  const router = useRouter();
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    try { await signInWithEmailAndPassword(auth, email, password); router.push("/workspaces"); }
    catch (e: any) { setErr(e.message); }
  }
  return (
    <div className="flex min-h-screen items-center justify-center p-4">
      <Card className="w-full max-w-md">
        <CardHeader><CardTitle>Sign in</CardTitle></CardHeader>
        <CardContent>
          <form onSubmit={submit} className="space-y-4">
            <div><Label>Email</Label><Input value={email} onChange={e=>setEmail(e.target.value)} type="email" required/></div>
            <div><Label>Password</Label><Input value={password} onChange={e=>setPassword(e.target.value)} type="password" required/></div>
            {err && <p className="text-sm text-red-500">{err}</p>}
            <Button type="submit" className="w-full">Sign in</Button>
            <p className="text-sm text-center"><a href="/signup" className="underline">Create account</a></p>
          </form>
        </CardContent>
      </Card>
    </div>
  );
}
