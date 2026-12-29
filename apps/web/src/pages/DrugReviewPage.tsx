import { useState } from "react";
import { useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { CheckCircle2, Pill, Search, XCircle } from "lucide-react";
import { get, post } from "@/lib/api";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ErrorText, Spinner } from "@/components/ui/feedback";

interface DoseRule {
  ruleId: string;
  drugId: string;
  canonicalName?: string | null;
  indication?: string | null;
  population?: { ageGroup?: string; weightBased?: boolean; weightBasis?: string | null };
  route?: string | null;
  dose?: { amount?: number; unit?: string; text?: string; amountText?: string; perKg?: boolean };
  frequency?: string | null;
  duration?: string | null;
  maxDose?: { amount?: string; unit?: string } | null;
  renalBands?: Array<{ minGfr?: number; maxGfr?: number | null; gfrUnit?: string; dose?: string }>;
  source?: { source?: string; sourceDocId?: number | string; fieldLabel?: string; quote?: string };
  review?: {
    status?: string;
    reviewer?: string | null;
    reviewedAt?: string | null;
    note?: string | null;
  };
  verificationIssues?: Array<{ path?: string; code?: string; message?: string }>;
}

interface DoseRuleListResponse {
  items: DoseRule[];
  total: number;
  limit: number;
  offset: number;
}

interface ResolveResult {
  input: string;
  status: string;
  drugId?: string | null;
  canonicalName?: string | null;
  drugIds?: string[];
  requires_human_confirmation?: boolean;
}

interface ResolveResponse {
  results: ResolveResult[];
  unresolved: string[];
}

interface DrugProfileResponse {
  drugId: string;
  canonicalName?: string | null;
  sources?: string[];
  populations?: string[];
  dosingSections?: Array<{ sectionLabel?: string; source?: string }>;
  safetySections?: Array<{ sectionLabel?: string; source?: string }>;
  doseRules?: DoseRule[];
  approvedDoseRules?: DoseRule[];
  reviewStatus?: string;
  warnings?: string[];
}

const STATUS_FILTERS = [
  { value: "", label: "All statuses" },
  { value: "unreviewed", label: "Unreviewed" },
  { value: "pharmacist_approved", label: "Pharmacist approved" },
  { value: "rejected", label: "Rejected" },
];

function reviewTone(status?: string): "success" | "danger" | "warning" | "neutral" {
  if (status === "pharmacist_approved") return "success";
  if (status === "rejected") return "danger";
  if (status === "unreviewed") return "warning";
  return "neutral";
}

function ruleDoseText(rule: DoseRule): string {
  if (rule.dose?.text) return rule.dose.text;
  const parts = [
    rule.dose?.amount != null ? String(rule.dose.amount) : "",
    rule.dose?.unit || "",
    rule.route || "",
    rule.frequency || "",
    rule.duration || "",
  ];
  return parts.filter(Boolean).join(" ") || "—";
}

export function DrugReviewPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [lookupName, setLookupName] = useState("");
  const [lookupTerm, setLookupTerm] = useState("");
  const [selectedDrugId, setSelectedDrugId] = useState("");
  const [statusFilter, setStatusFilter] = useState("unreviewed");
  const [drugFilter, setDrugFilter] = useState("");
  const [offset, setOffset] = useState(0);
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const limit = 20;

  const resolveQuery = useQuery<ResolveResponse>({
    queryKey: ["drug-resolve", workspaceId, lookupTerm],
    queryFn: () =>
      get<ResolveResponse>(
        `/workspaces/${workspaceId}/drugs/resolve?name=${encodeURIComponent(lookupTerm)}`,
      ),
    enabled: Boolean(workspaceId && lookupTerm),
  });

  const profileQuery = useQuery<DrugProfileResponse>({
    queryKey: ["drug-profile", workspaceId, selectedDrugId],
    queryFn: () =>
      get<DrugProfileResponse>(
        `/workspaces/${workspaceId}/drugs/${encodeURIComponent(selectedDrugId)}/profile`,
      ),
    enabled: Boolean(workspaceId && selectedDrugId),
  });

  const rulesQuery = useQuery<DoseRuleListResponse>({
    queryKey: ["dose-rules", workspaceId, statusFilter, drugFilter, offset],
    queryFn: () => {
      const params = new URLSearchParams();
      if (statusFilter) params.set("status", statusFilter);
      if (drugFilter.trim()) params.set("drugId", drugFilter.trim());
      params.set("limit", String(limit));
      params.set("offset", String(offset));
      return get<DoseRuleListResponse>(
        `/workspaces/${workspaceId}/drug-dose-rules?${params.toString()}`,
      );
    },
    enabled: Boolean(workspaceId),
  });

  const review = useMutation({
    mutationFn: (payload: { ruleId: string; decision: "pharmacist_approved" | "rejected" }) =>
      post<DoseRule>(
        `/workspaces/${workspaceId}/drug-dose-rules/${encodeURIComponent(payload.ruleId)}/review`,
        { decision: payload.decision, note: notes[payload.ruleId]?.trim() || undefined },
      ),
    onSuccess: (rule) => {
      setError("");
      setNotes((current) => {
        const next = { ...current };
        delete next[rule.ruleId];
        return next;
      });
      queryClient.invalidateQueries({ queryKey: ["dose-rules", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["drug-profile", workspaceId] });
      toast.success(`Rule ${rule.ruleId} → ${rule.review?.status}`);
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Review failed"),
  });

  const runLookup = () => {
    const term = lookupName.trim();
    if (!term) return;
    setError("");
    setSelectedDrugId("");
    setLookupTerm(term);
  };

  const selectDrug = (drugId: string) => {
    setSelectedDrugId(drugId);
    setDrugFilter(drugId);
    setOffset(0);
  };

  const rules = rulesQuery.data?.items || [];
  const total = rulesQuery.data?.total || 0;
  const profile = profileQuery.data;
  const resolution = resolveQuery.data;

  return (
    <div>
      <PageHeader
        title="Drugs & dose rules"
        description="Look up canonical drugs and review seeded dose rules. Only pharmacist_approved rules can be used by the treatment-plan builder."
      />
      {error && <ErrorText>{error}</ErrorText>}

      <div className="mb-6 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Search className="h-4 w-4 text-sky-600" /> Drug lookup
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex flex-wrap items-end gap-2">
              <div className="min-w-[220px] flex-1">
                <Label htmlFor="drug-lookup">Name, brand or salt</Label>
                <Input
                  id="drug-lookup"
                  value={lookupName}
                  onChange={(event) => setLookupName(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") runLookup();
                  }}
                  placeholder="e.g. ceftriaxone, concor, amoxicillin-clavulanate"
                />
              </div>
              <Button onClick={runLookup} disabled={resolveQuery.isFetching || !lookupName.trim()}>
                {resolveQuery.isFetching ? <Spinner /> : <Search className="h-4 w-4" />} Resolve
              </Button>
            </div>
            {resolution && (
              <div className="space-y-2 text-xs">
                {resolution.results.map((result, index) => (
                  <div
                    key={index}
                    className="flex flex-wrap items-center gap-2 rounded border border-slate-200 bg-white px-2 py-1.5"
                  >
                    <span className="font-mono text-slate-500">{result.input}</span>
                    <Badge
                      tone={
                        result.status === "resolved"
                          ? "success"
                          : result.status === "combo"
                            ? "info"
                            : "warning"
                      }
                    >
                      {result.status}
                    </Badge>
                    {result.canonicalName && (
                      <span className="font-semibold text-slate-800">
                        {result.canonicalName}
                      </span>
                    )}
                    {(result.drugId ? [result.drugId] : result.drugIds || []).map((drugId) => (
                      <button
                        key={drugId}
                        type="button"
                        className="rounded bg-sky-50 px-2 py-0.5 font-mono text-sky-700 hover:bg-sky-100"
                        onClick={() => selectDrug(drugId)}
                      >
                        {drugId}
                      </button>
                    ))}
                    {result.requires_human_confirmation && (
                      <Badge tone="warning">requires human confirmation</Badge>
                    )}
                  </div>
                ))}
                {resolution.unresolved.length > 0 && (
                  <p className="text-amber-700">
                    Unresolved: {resolution.unresolved.join(", ")} — never guessed.
                  </p>
                )}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Pill className="h-4 w-4 text-emerald-600" /> Drug profile
              {profile && (
                <Badge tone={profile.reviewStatus === "pharmacist_approved" ? "success" : "warning"}>
                  {profile.reviewStatus || "unreviewed"}
                </Badge>
              )}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            {!selectedDrugId && (
              <p className="text-slate-500">Select a resolved drug id to see its profile.</p>
            )}
            {profileQuery.isFetching && <Spinner />}
            {profile && (
              <>
                <div className="text-sm font-semibold text-slate-800">
                  {profile.canonicalName || profile.drugId}{" "}
                  <span className="font-mono text-xs font-normal text-slate-500">
                    {profile.drugId}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {(profile.sources || []).map((source) => (
                    <Badge key={source} tone="info">
                      {source}
                    </Badge>
                  ))}
                  {(profile.populations || []).map((population) => (
                    <Badge key={population} tone="neutral">
                      {population}
                    </Badge>
                  ))}
                </div>
                <div className="text-slate-600">
                  Dosing sections: {profile.dosingSections?.length || 0} · Safety sections:{" "}
                  {profile.safetySections?.length || 0} · Approved rules:{" "}
                  {profile.approvedDoseRules?.length || 0}/{profile.doseRules?.length || 0}
                </div>
                {(profile.warnings || []).map((warning, index) => (
                  <p key={index} className="text-amber-700">
                    {warning}
                  </p>
                ))}
              </>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
          <CardTitle className="text-base">Dose rule review queue</CardTitle>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Badge tone="neutral">{total} rules</Badge>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                queryClient.invalidateQueries({ queryKey: ["dose-rules", workspaceId] });
              }}
            >
              Refresh
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <div>
              <Label htmlFor="rule-status">Review status</Label>
              <select
                id="rule-status"
                value={statusFilter}
                onChange={(event) => {
                  setStatusFilter(event.target.value);
                  setOffset(0);
                }}
                className="mt-1 block h-9 rounded-md border border-slate-200 bg-white px-2 text-sm"
              >
                {STATUS_FILTERS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="min-w-[220px] flex-1">
              <Label htmlFor="rule-drug">Drug id filter</Label>
              <Input
                id="rule-drug"
                value={drugFilter}
                onChange={(event) => {
                  setDrugFilter(event.target.value);
                  setOffset(0);
                }}
                placeholder="drug:ceftriaxone"
              />
            </div>
          </div>

          {rulesQuery.isLoading && <Spinner />}
          {rulesQuery.error && (
            <ErrorText>
              {rulesQuery.error instanceof Error
                ? rulesQuery.error.message
                : "Could not load dose rules"}
            </ErrorText>
          )}
          {!rulesQuery.isLoading && rules.length === 0 && (
            <p className="text-xs text-slate-500">No dose rules match these filters.</p>
          )}

          <div className="space-y-3">
            {rules.map((rule) => {
              const status = rule.review?.status || "unreviewed";
              const issues = rule.verificationIssues || [];
              return (
                <div
                  key={rule.ruleId}
                  className="rounded-lg border border-slate-200 bg-white p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono font-semibold text-slate-800">{rule.ruleId}</span>
                    <Badge tone={reviewTone(status)}>{status.replaceAll("_", " ")}</Badge>
                    <span className="font-semibold text-slate-700">
                      {rule.canonicalName || rule.drugId}
                    </span>
                    <span className="font-mono text-slate-400">{rule.drugId}</span>
                    {rule.population?.ageGroup && (
                      <Badge tone="neutral">{rule.population.ageGroup}</Badge>
                    )}
                    {rule.population?.weightBased && (
                      <Badge tone="neutral">weight-based</Badge>
                    )}
                    {issues.length > 0 && (
                      <Badge tone="danger">{issues.length} verification issue(s)</Badge>
                    )}
                  </div>
                  <div className="mt-2 grid gap-1 md:grid-cols-2">
                    <div>
                      <span className="text-slate-500">Indication: </span>
                      {rule.indication || "—"}
                    </div>
                    <div>
                      <span className="text-slate-500">Dose: </span>
                      {ruleDoseText(rule)}
                      {rule.maxDose?.amount ? (
                        <span className="text-slate-500">
                          {" "}
                          (max {rule.maxDose.amount} {rule.maxDose.unit})
                        </span>
                      ) : null}
                    </div>
                    <div className="md:col-span-2">
                      <span className="text-slate-500">Source quote: </span>
                      <span className="font-mono text-[11px] text-slate-600">
                        {rule.source?.quote || "—"}
                      </span>
                    </div>
                    {rule.source?.source && (
                      <div className="text-slate-500">
                        Source: {rule.source.source}
                        {rule.source.sourceDocId != null ? `:${rule.source.sourceDocId}` : ""}
                        {rule.source.fieldLabel ? ` · ${rule.source.fieldLabel}` : ""}
                      </div>
                    )}
                  </div>
                  {issues.length > 0 && (
                    <ul className="mt-2 list-disc space-y-0.5 pl-4 text-rose-700">
                      {issues.map((issue, index) => (
                        <li key={index}>
                          <span className="font-mono">{issue.code}</span>: {issue.message}
                        </li>
                      ))}
                    </ul>
                  )}
                  {status === "unreviewed" ? (
                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <Input
                        value={notes[rule.ruleId] || ""}
                        onChange={(event) =>
                          setNotes((current) => ({
                            ...current,
                            [rule.ruleId]: event.target.value,
                          }))
                        }
                        placeholder="Review note (optional)"
                        className="min-w-[220px] flex-1"
                        aria-label={`Review note for ${rule.ruleId}`}
                      />
                      <Button
                        size="sm"
                        onClick={() =>
                          review.mutate({
                            ruleId: rule.ruleId,
                            decision: "pharmacist_approved",
                          })
                        }
                        disabled={review.isPending}
                      >
                        <CheckCircle2 className="h-4 w-4" /> Approve
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() =>
                          review.mutate({ ruleId: rule.ruleId, decision: "rejected" })
                        }
                        disabled={review.isPending}
                      >
                        <XCircle className="h-4 w-4" /> Reject
                      </Button>
                    </div>
                  ) : (
                    <div className="mt-2 text-slate-500">
                      Reviewed by {rule.review?.reviewer || "—"}
                      {rule.review?.reviewedAt ? ` at ${rule.review.reviewedAt}` : ""}
                      {rule.review?.note ? ` — ${rule.review.note}` : ""}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="text-slate-500">
              Showing {rules.length === 0 ? 0 : offset + 1}–{offset + rules.length} of {total}
            </span>
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - limit))}
              >
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                disabled={offset + limit >= total}
                onClick={() => setOffset(offset + limit)}
              >
                Next
              </Button>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
