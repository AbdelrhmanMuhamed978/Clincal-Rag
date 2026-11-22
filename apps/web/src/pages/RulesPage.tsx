import { useState } from "react";
import { useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { Pencil, Plus, Trash2 } from "lucide-react";
import { del, get, patch, post } from "@/lib/api";
import type { Rule } from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";

const DEFAULT_APPLIES = '{"any":[{"field":"sbp","op":"<","value":90}]}';

export function RulesPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [editingId, setEditingId] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [level, setLevel] = useState("individual_review");
  const [message, setMessage] = useState("");
  const [caveat, setCaveat] = useState("");
  const [linkTerms, setLinkTerms] = useState("");
  const [drugClasses, setDrugClasses] = useState("");
  const [caseLevel, setCaseLevel] = useState(false);
  const [appliesWhen, setAppliesWhen] = useState(DEFAULT_APPLIES);
  const [error, setError] = useState("");

  const rulesQuery = useQuery<Rule[]>({
    queryKey: ["rules", workspaceId],
    queryFn: () => get<Rule[]>(`/workspaces/${workspaceId}/rules`),
    enabled: Boolean(workspaceId),
  });

  function resetForm() {
    setEditingId(null);
    setTitle("");
    setLevel("individual_review");
    setMessage("");
    setCaveat("");
    setLinkTerms("");
    setDrugClasses("");
    setCaseLevel(false);
    setAppliesWhen(DEFAULT_APPLIES);
    setError("");
  }

  function startEdit(rule: Rule) {
    setEditingId(rule.id);
    setTitle(rule.title);
    setLevel(rule.level || "individual_review");
    setMessage(rule.message || "");
    setCaveat(rule.caveat || "");
    setLinkTerms(rule.linkTerms || "");
    setDrugClasses((rule.drugClasses || []).join(", "));
    setCaseLevel(rule.caseLevel);
    setAppliesWhen(JSON.stringify(rule.appliesWhen || { any: [] }, null, 2));
    setError("");
  }

  function payload() {
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(appliesWhen || "{}");
    } catch {
      throw new Error("appliesWhen must be valid JSON");
    }
    return {
      title,
      level,
      message,
      caveat,
      linkTerms,
      drugClasses: drugClasses.split(",").map((item) => item.trim()).filter(Boolean),
      caseLevel,
      appliesWhen: parsed,
    };
  }

  const create = useMutation({
    mutationFn: () => post<Rule>(`/workspaces/${workspaceId}/rules`, payload()),
    onSuccess: () => {
      resetForm();
      queryClient.invalidateQueries({ queryKey: ["rules", workspaceId] });
      toast.success("Rule created");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Create failed"),
  });

  const update = useMutation({
    mutationFn: () => patch<Rule>(`/workspaces/${workspaceId}/rules/${editingId}`, payload()),
    onSuccess: () => {
      resetForm();
      queryClient.invalidateQueries({ queryKey: ["rules", workspaceId] });
      toast.success("Rule updated");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Update failed"),
  });

  const remove = useMutation({
    mutationFn: (ruleId: string) => del(`/workspaces/${workspaceId}/rules/${ruleId}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["rules", workspaceId] });
      toast.success("Rule deleted");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Delete failed"),
  });

  return (
    <div>
      <PageHeader
        title="Clinical rules"
        description="Deterministic patient flags. The RAG pipeline loads reviewed rules from MongoDB and attaches them to matching statements."
      />

      <div className="grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-5">
          <Card>
            <CardHeader>
              <CardTitle>{editingId ? "Edit rule" : "New rule"}</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <div>
                <Label>Title</Label>
                <Input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="ACE inhibitor during hypotension" />
              </div>
              <div>
                <Label>Level</Label>
                <Input value={level} onChange={(e) => setLevel(e.target.value)} placeholder="consider_withholding" />
              </div>
              <div>
                <Label>Message</Label>
                <Textarea rows={3} value={message} onChange={(e) => setMessage(e.target.value)} />
              </div>
              <div>
                <Label>Caveat</Label>
                <Textarea rows={2} value={caveat} onChange={(e) => setCaveat(e.target.value)} />
              </div>
              <div>
                <Label>Drug classes (comma separated)</Label>
                <Input value={drugClasses} onChange={(e) => setDrugClasses(e.target.value)} placeholder="acei_arb, nsaid" />
              </div>
              <div>
                <Label>Link terms (regex)</Label>
                <Input value={linkTerms} onChange={(e) => setLinkTerms(e.target.value)} placeholder="angiotensin|ACE|ARB" />
              </div>
              <div>
                <Label>Applies when (JSON)</Label>
                <Textarea rows={6} className="font-mono text-xs" value={appliesWhen} onChange={(e) => setAppliesWhen(e.target.value)} />
              </div>
              <label className="flex items-center gap-2 text-xs text-slate-600">
                <input type="checkbox" checked={caseLevel} onChange={(e) => setCaseLevel(e.target.checked)} />
                Case-level rule (not tied to a drug class)
              </label>
              <ErrorText>{error}</ErrorText>
              <div className="flex gap-2">
                <Button
                  onClick={() => (editingId ? update.mutate() : create.mutate())}
                  disabled={!title.trim() || create.isPending || update.isPending}
                >
                  {create.isPending || update.isPending ? <Spinner /> : <Plus className="h-4 w-4" />}
                  {editingId ? "Save rule" : "Add rule"}
                </Button>
                {editingId && (
                  <Button variant="outline" onClick={resetForm}>
                    Cancel
                  </Button>
                )}
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="space-y-3 lg:col-span-7">
          {rulesQuery.isLoading ? (
            <div className="flex items-center gap-2 text-sm text-slate-500">
              <Spinner /> Loading rules…
            </div>
          ) : (
            rulesQuery.data?.map((rule) => (
              <Card key={rule.id}>
                <CardHeader className="flex flex-row items-start justify-between gap-2">
                  <div>
                    <CardTitle className="text-base">{rule.title}</CardTitle>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs">
                      <Badge tone="info">{rule.ruleId}</Badge>
                      <Badge tone="neutral">{rule.level || "individual_review"}</Badge>
                      {rule.caseLevel && <Badge tone="warning">case-level</Badge>}
                      <Badge tone="neutral">{rule.sources?.length || 0} sources</Badge>
                    </div>
                  </div>
                  <div className="flex gap-1">
                    <Button size="sm" variant="ghost" onClick={() => startEdit(rule)}>
                      <Pencil className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => {
                        if (window.confirm(`Delete rule ${rule.title}?`)) remove.mutate(rule.id);
                      }}
                    >
                      <Trash2 className="h-3.5 w-3.5 text-rose-600" />
                    </Button>
                  </div>
                </CardHeader>
                <CardContent className="space-y-2 text-sm text-slate-600">
                  <p>{rule.message}</p>
                  {rule.caveat && <p className="text-xs italic text-slate-500">{rule.caveat}</p>}
                  <details className="text-xs">
                    <summary className="cursor-pointer font-medium text-slate-500">Rule details</summary>
                    <pre className="mt-2 overflow-auto rounded-md bg-slate-50 p-3 font-mono text-[11px]">
                      {JSON.stringify(
                        { appliesWhen: rule.appliesWhen, drugClasses: rule.drugClasses, linkTerms: rule.linkTerms, sources: rule.sources },
                        null,
                        2,
                      )}
                    </pre>
                  </details>
                </CardContent>
              </Card>
            ))
          )}
          {rulesQuery.data?.length === 0 && (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center text-sm text-slate-500">
              No rules yet. Seed rules are copied into each workspace at creation.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
