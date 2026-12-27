import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Check, RefreshCw, Save, ShieldCheck, Trash2, UserPlus } from "lucide-react";
import { del, get, patch, post } from "@/lib/api";
import type {
  InferenceHealth,
  InferenceSettings,
  Member,
  ModelCatalog,
  ProviderName,
  Role,
  Workspace,
} from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { formatDate } from "@/lib/utils";

export function SettingsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [provider, setProvider] = useState<ProviderName>("colab");
  const [model, setModel] = useState("");
  const [email, setEmail] = useState("");
  const [role, setRole] = useState<Role>("viewer");
  const [error, setError] = useState("");

  const workspaceQuery = useQuery<Workspace>({
    queryKey: ["workspace", workspaceId],
    queryFn: () => get<Workspace>(`/workspaces/${workspaceId}`),
    enabled: Boolean(workspaceId),
  });
  const settingsQuery = useQuery<InferenceSettings>({
    queryKey: ["inference-settings", workspaceId],
    queryFn: () => get<InferenceSettings>(`/workspaces/${workspaceId}/settings/inference`),
    enabled: Boolean(workspaceId),
  });
  const healthQuery = useQuery<InferenceHealth>({
    queryKey: ["inference-health", workspaceId],
    queryFn: () => get<InferenceHealth>(`/workspaces/${workspaceId}/inference/health`),
    enabled: Boolean(workspaceId),
    staleTime: 30_000,
  });
  const membersQuery = useQuery<Member[]>({
    queryKey: ["members", workspaceId],
    queryFn: () => get<Member[]>(`/workspaces/${workspaceId}/members`),
    enabled: Boolean(workspaceId),
  });

  useEffect(() => {
    if (!settingsQuery.data) return;
    const saved = settingsQuery.data;
    setProvider(saved.provider);
    // Persisted workspace selection only; never auto-pick a fallback model.
    setModel(saved.model || "");
  }, [settingsQuery.data]);

  const modelsFor = (name: ProviderName) =>
    name === "colab"
      ? []
      : (name === "groq" ? settingsQuery.data?.groqModels : settingsQuery.data?.externalModels) || [];

  const modelsError =
    provider === "groq"
      ? settingsQuery.data?.groqModelsError
      : provider === "external"
        ? settingsQuery.data?.externalModelsError
        : null;

  const canEdit = workspaceQuery.data?.role === "owner" || workspaceQuery.data?.role === "editor";
  const isOwner = workspaceQuery.data?.role === "owner";

  const saveSettings = useMutation({
    mutationFn: () =>
      patch<InferenceSettings>(`/workspaces/${workspaceId}/settings/inference`, {
        provider,
        model: provider !== "colab" ? model : undefined,
      }),
    onSuccess: () => {
      setError("");
      toast.success("Inference settings saved");
      queryClient.invalidateQueries({ queryKey: ["inference-settings", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["inference-health", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["models", workspaceId] });
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not save settings"),
  });

  const refreshModels = useMutation({
    mutationFn: () =>
      get<ModelCatalog>(`/workspaces/${workspaceId}/models?refresh=true`),
    onSuccess: (catalog) => {
      queryClient.invalidateQueries({ queryKey: ["models", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["inference-settings", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["inference-health", workspaceId] });
      const count = catalog.models.filter((m) => m.provider !== "colab").length;
      toast.success(`Refreshed models (${count} discovered)`);
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not refresh models"),
  });

  const addMember = useMutation({
    mutationFn: () =>
      post<Member>(`/workspaces/${workspaceId}/members`, { email, role }),
    onSuccess: () => {
      setEmail("");
      setError("");
      queryClient.invalidateQueries({ queryKey: ["members", workspaceId] });
      toast.success("Member added");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not add member"),
  });

  const updateRole = useMutation({
    mutationFn: ({ userId, nextRole }: { userId: string; nextRole: Role }) =>
      patch(`/workspaces/${workspaceId}/members/${userId}`, { role: nextRole }),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["members", workspaceId] }),
    onError: (err) => setError(err instanceof Error ? err.message : "Could not update role"),
  });

  const removeMember = useMutation({
    mutationFn: (userId: string) => del(`/workspaces/${workspaceId}/members/${userId}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["members", workspaceId] });
      toast.success("Member removed");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Could not remove member"),
  });

  return (
    <div>
      <PageHeader
        title="Settings"
        description="Inference provider, workspace members and service health."
      />

      <ErrorText>{error}</ErrorText>

      <div className="grid gap-5 lg:grid-cols-12">
        <div className="space-y-5 lg:col-span-7">
          <Card>
            <CardHeader>
              <CardTitle>Inference provider</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <Label>Provider</Label>
                <select
                  className="input"
                  value={provider}
                  onChange={(event) => {
                    const next = event.target.value as ProviderName;
                    setProvider(next);
                    setError("");
                    setModel(
                      settingsQuery.data?.provider === next
                        ? settingsQuery.data?.model || ""
                        : "",
                    );
                  }}
                  disabled={!canEdit}
                >
                  <option value="colab">Colab (local inference server)</option>
                  <option value="external" disabled={!settingsQuery.data?.externalConfigured}>
                    External LLM {settingsQuery.data?.externalConfigured ? "" : "(not configured)"}
                  </option>
                  <option value="groq" disabled={!settingsQuery.data?.groqConfigured}>
                    Groq {settingsQuery.data?.groqConfigured ? "" : "(not configured)"}
                  </option>
                </select>
              </div>
              {provider !== "colab" && (
                <div className="space-y-2">
                  <div className="flex items-end gap-2">
                    <div className="min-w-0 flex-1">
                      <Label>Model (live from GET /v1/models)</Label>
                      <select
                        className="input"
                        value={model}
                        onChange={(event) => setModel(event.target.value)}
                        disabled={!canEdit || modelsFor(provider).length === 0}
                      >
                        <option value="">
                          {modelsFor(provider).length === 0
                            ? "No models discovered"
                            : "Select a discovered model…"}
                        </option>
                        {model && !modelsFor(provider).includes(model) && (
                          <option value={model}>{model} (not in current /v1/models)</option>
                        )}
                        {modelsFor(provider).map((name) => (
                          <option key={name} value={name}>
                            {name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => refreshModels.mutate()}
                      disabled={refreshModels.isPending}
                    >
                      {refreshModels.isPending ? <Spinner /> : <RefreshCw className="h-3.5 w-3.5" />}
                      Refresh models
                    </Button>
                  </div>
                  {modelsFor(provider).length === 0 && (
                    <p className="rounded-md border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800">
                      No models discovered for {provider}.{" "}
                      {modelsError ||
                        "Check the provider key/base URL on the server, then press Refresh models."}
                    </p>
                  )}
                  {settingsQuery.data?.model && !settingsQuery.data.modelAvailable && (
                    <p className="text-xs text-amber-700">
                      Saved model {settingsQuery.data.model} is not available from the provider's
                      current /v1/models list. Refresh models and choose another.
                    </p>
                  )}
                </div>
              )}
              <div className="flex items-center gap-2">
                <Button
                  onClick={() => saveSettings.mutate()}
                  disabled={
                    !canEdit ||
                    saveSettings.isPending ||
                    (provider !== "colab" &&
                      (!model || !modelsFor(provider).includes(model)))
                  }
                >
                  {saveSettings.isPending ? <Spinner /> : <Save className="h-4 w-4" />} Save
                </Button>
                <span className="text-xs text-slate-500">
                  API keys stay on the server. Model selection is stored per workspace. Embeddings
                  and rerank always use the local inference server.
                </span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Provider health</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-3 sm:grid-cols-2">
              {(["colab", "external", "groq"] as const).map((name) => {
                const health = healthQuery.data?.[name];
                const active = name === provider;
                return (
                  <div
                    key={name}
                    className={`rounded-lg border p-3 ${
                      active ? "border-teal-300 bg-teal-50/40" : "border-slate-200"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-semibold capitalize">
                        {name}
                        {active && <span className="ml-1 text-[10px] text-teal-700">(active)</span>}
                      </span>
                      <Badge tone={health?.ok ? "success" : health?.configured ? "danger" : "neutral"}>
                        {health?.ok ? "online" : health?.configured ? "offline" : "not configured"}
                      </Badge>
                    </div>
                    <div className="mt-2 break-words text-xs text-slate-500">
                      {health?.model || (active ? "No model selected" : "No model selected")}
                    </div>
                    {health?.detail && (
                      <div className="mt-1 break-words text-[11px] text-slate-400">{health.detail}</div>
                    )}
                  </div>
                );
              })}
              {healthQuery.isLoading && (
                <div className="flex items-center gap-2 text-sm text-slate-500">
                  <Spinner /> Checking providers…
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        <div className="space-y-5 lg:col-span-5">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4" /> Workspace
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-sm text-slate-600">
              <div className="flex justify-between">
                <span className="text-slate-500">Name</span>
                <span className="font-medium">{workspaceQuery.data?.name}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Your role</span>
                <Badge tone="info">{workspaceQuery.data?.role || "—"}</Badge>
              </div>
              <div className="flex justify-between gap-4">
                <span className="text-slate-500">ID</span>
                <span className="truncate font-mono text-[11px]">{workspaceId}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Created</span>
                <span>{formatDate(workspaceQuery.data?.createdAt)}</span>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Members</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                {membersQuery.data?.map((member) => (
                  <div key={member.userId} className="flex flex-wrap items-center gap-2 border-b border-slate-100 pb-2 text-sm">
                    <div className="min-w-0 flex-1">
                      <div className="truncate font-medium text-slate-800">{member.displayName || member.email}</div>
                      <div className="truncate text-xs text-slate-500">{member.email}</div>
                    </div>
                    {isOwner ? (
                      <select
                        className="input w-24 py-1 text-xs"
                        value={member.role}
                        onChange={(event) =>
                          updateRole.mutate({ userId: member.userId, nextRole: event.target.value as Role })
                        }
                      >
                        <option value="owner">owner</option>
                        <option value="editor">editor</option>
                        <option value="viewer">viewer</option>
                      </select>
                    ) : (
                      <Badge tone="neutral">{member.role}</Badge>
                    )}
                    {isOwner && (
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => {
                          if (window.confirm(`Remove ${member.email}?`)) removeMember.mutate(member.userId);
                        }}
                      >
                        <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                      </Button>
                    )}
                  </div>
                ))}
                {membersQuery.data?.length === 0 && (
                  <p className="text-sm text-slate-500">No members listed.</p>
                )}
              </div>

              {isOwner && (
                <div className="space-y-2 rounded-lg border border-slate-200 p-3">
                  <div className="text-xs font-semibold text-slate-600">Add an existing user</div>
                  <Input
                    placeholder="clinician@example.com"
                    type="email"
                    value={email}
                    onChange={(event) => setEmail(event.target.value)}
                  />
                  <div className="flex gap-2">
                    <select
                      className="input w-28"
                      value={role}
                      onChange={(event) => setRole(event.target.value as Role)}
                    >
                      <option value="viewer">viewer</option>
                      <option value="editor">editor</option>
                      <option value="owner">owner</option>
                    </select>
                    <Button
                      onClick={() => addMember.mutate()}
                      disabled={!email.trim() || addMember.isPending}
                    >
                      {addMember.isPending ? <Spinner /> : <UserPlus className="h-4 w-4" />} Add
                    </Button>
                  </div>
                  <p className="text-[11px] text-slate-500">
                    The user must already have an account. Invitations are a future step.
                  </p>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
