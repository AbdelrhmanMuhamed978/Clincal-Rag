import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { get, post } from "@/lib/api";
import type { Workspace } from "@/lib/types";
import { useAuth } from "@/providers/AuthProvider";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { Badge } from "@/components/ui/badge";
import { formatDate } from "@/lib/utils";

export function WorkspacesPage() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [name, setName] = useState("");
  const [error, setError] = useState("");

  const { data, isLoading } = useQuery<Workspace[]>({
    queryKey: ["workspaces"],
    queryFn: () => get<Workspace[]>("/workspaces"),
  });

  const create = useMutation({
    mutationFn: (workspaceName: string) =>
      post<Workspace>("/workspaces", { name: workspaceName }),
    onSuccess: (workspace) => {
      setName("");
      queryClient.invalidateQueries({ queryKey: ["workspaces"] });
      navigate(`/w/${workspace.id}/documents`);
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not create workspace"),
  });

  return (
    <div>
      <PageHeader
        title="Workspaces"
        description={`Signed in as ${user?.email || "clinician"}. Each workspace has its own guideline corpus and configuration.`}
      />

      <Card className="mb-6">
        <CardHeader>
          <CardTitle>Create a workspace</CardTitle>
        </CardHeader>
        <CardContent>
          <form
            className="flex flex-col gap-3 sm:flex-row sm:items-end"
            onSubmit={(event) => {
              event.preventDefault();
              setError("");
              if (name.trim()) create.mutate(name.trim());
            }}
          >
            <div className="flex-1">
              <Label htmlFor="workspace-name">Name</Label>
              <Input
                id="workspace-name"
                placeholder="ICU guidelines"
                value={name}
                onChange={(event) => setName(event.target.value)}
              />
            </div>
            <Button type="submit" disabled={create.isPending || !name.trim()}>
              {create.isPending ? <Spinner /> : <Plus className="h-4 w-4" />}
              Create
            </Button>
          </form>
          <div className="mt-3">
            <ErrorText>{error}</ErrorText>
          </div>
        </CardContent>
      </Card>

      {isLoading ? (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Spinner /> Loading workspaces…
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2">
          {(data || []).map((workspace) => (
            <Card key={workspace.id} className="transition hover:-translate-y-0.5 hover:shadow-md">
              <CardHeader className="flex flex-row items-start justify-between">
                <CardTitle className="text-base">{workspace.name}</CardTitle>
                {workspace.role && <Badge tone="info">{workspace.role}</Badge>}
              </CardHeader>
              <CardContent>
                <div className="mb-3 text-xs text-slate-500">
                  Created {formatDate(workspace.createdAt)}
                </div>
                <Button asChild variant="outline" size="sm">
                  <Link to={`/w/${workspace.id}/documents`}>Open workspace</Link>
                </Button>
              </CardContent>
            </Card>
          ))}
          {data?.length === 0 && (
            <div className="sm:col-span-2 rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center">
              <p className="text-sm font-medium text-slate-700">No workspaces yet</p>
              <p className="mt-1 text-sm text-slate-500">
                Create one above, then upload a guideline PDF.
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
