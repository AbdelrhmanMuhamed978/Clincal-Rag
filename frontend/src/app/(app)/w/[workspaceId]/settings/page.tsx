"use client";
import { useParams } from "next/navigation";
import { useState } from "react";
import { get } from "@/lib/api";
import { useQuery } from "@tanstack/react-query";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export default function SettingsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const { data: health } = useQuery({ queryKey: ["colab-health"], queryFn: () => get("/api/colab/health") });
  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold">Settings</h1>
      <Card>
        <CardHeader><CardTitle>Colab backend</CardTitle></CardHeader>
        <CardContent className="space-y-2">
          <p className="text-sm">Health: {JSON.stringify(health)}</p>
          <Label>API base</Label>
          <Input value={process.env.NEXT_PUBLIC_API_BASE || ""} readOnly />
        </CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Workspace</CardTitle></CardHeader>
        <CardContent><p className="text-sm font-mono">{workspaceId}</p></CardContent>
      </Card>
    </div>
  );
}
