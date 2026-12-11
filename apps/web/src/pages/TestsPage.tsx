import { useState } from "react";
import { useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { CheckCircle2, FlaskConical, Play, Trash2, XCircle } from "lucide-react";
import { del, get, post } from "@/lib/api";
import type { TestCase, TestRunRef } from "@/lib/types";
import { PageHeader } from "@/components/PageHeader";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { ErrorText, Spinner } from "@/components/ui/feedback";
import { formatDate, truncate } from "@/lib/utils";

const DEFAULT_EXPECTED = '{\n  "must_include_problems": ["septic shock"],\n  "must_not_include": []\n}';

export function TestsPage() {
  const { workspaceId } = useParams<{ workspaceId: string }>();
  const queryClient = useQueryClient();
  const [name, setName] = useState("");
  const [inputText, setInputText] = useState("");
  const [expected, setExpected] = useState(DEFAULT_EXPECTED);
  const [error, setError] = useState("");

  const testsQuery = useQuery<TestCase[]>({
    queryKey: ["tests", workspaceId],
    queryFn: () => get<TestCase[]>(`/workspaces/${workspaceId}/tests`),
    enabled: Boolean(workspaceId),
  });

  const create = useMutation({
    mutationFn: () => {
      let parsed: Record<string, unknown> | null = null;
      try {
        parsed = expected.trim() ? JSON.parse(expected) : null;
      } catch {
        throw new Error("Expected JSON must be valid");
      }
      return post<TestCase>(`/workspaces/${workspaceId}/tests`, {
        name,
        inputText,
        expected: parsed,
      });
    },
    onSuccess: () => {
      setName("");
      setInputText("");
      setExpected(DEFAULT_EXPECTED);
      queryClient.invalidateQueries({ queryKey: ["tests", workspaceId] });
      toast.success("Test case created");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Create failed"),
  });

  const run = useMutation({
    mutationFn: (testIds?: string[]) =>
      post<{ runs: TestRunRef[] }>(`/workspaces/${workspaceId}/tests/run`, { testIds }),
    onSuccess: (data) => {
      queryClient.invalidateQueries({ queryKey: ["tests", workspaceId] });
      queryClient.invalidateQueries({ queryKey: ["runs", workspaceId] });
      toast.success(`Queued ${data.runs.length} test run(s)`);
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Run failed"),
  });

  const remove = useMutation({
    mutationFn: (testId: string) => del(`/workspaces/${workspaceId}/tests/${testId}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["tests", workspaceId] });
      toast.success("Test case deleted");
    },
    onError: (err) => setError(err instanceof Error ? err.message : "Delete failed"),
  });

  return (
    <div>
      <PageHeader
        title="Evaluation tests"
        description="Run real clinical cases through the pipeline and record pass/fail against expected problems."
        actions={
          <Button onClick={() => run.mutate(undefined)} disabled={run.isPending || !testsQuery.data?.length}>
            {run.isPending ? <Spinner /> : <Play className="h-4 w-4" />} Run all
          </Button>
        }
      />

      <div className="grid gap-5 lg:grid-cols-12">
        <div className="lg:col-span-5">
          <Card>
            <CardHeader>
              <CardTitle>New test case</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <div>
                <Label>Name</Label>
                <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="Septic shock case" />
              </div>
              <div>
                <Label>Case text</Label>
                <Textarea
                  rows={8}
                  className="font-mono text-xs"
                  value={inputText}
                  onChange={(e) => setInputText(e.target.value)}
                  placeholder="Paste a full case…"
                />
              </div>
              <div>
                <Label>Expected JSON</Label>
                <Textarea
                  rows={6}
                  className="font-mono text-xs"
                  value={expected}
                  onChange={(e) => setExpected(e.target.value)}
                />
                <p className="mt-1 text-[11px] text-slate-500">
                  Supported keys: <code>must_include_problems</code>, <code>must_not_include</code>.
                </p>
              </div>
              <ErrorText>{error}</ErrorText>
              <Button
                onClick={() => create.mutate()}
                disabled={!name.trim() || !inputText.trim() || create.isPending}
              >
                {create.isPending ? <Spinner /> : <FlaskConical className="h-4 w-4" />} Add case
              </Button>
            </CardContent>
          </Card>
        </div>

        <div className="space-y-3 lg:col-span-7">
          {testsQuery.isLoading ? (
            <div className="flex items-center gap-2 text-sm text-slate-500">
              <Spinner /> Loading tests…
            </div>
          ) : (
            testsQuery.data?.map((test) => {
              const lastRun = (test.lastRun || {}) as Record<string, unknown>;
              const passed = lastRun.passed;
              return (
                <Card key={test.id}>
                  <CardHeader className="flex flex-row items-start justify-between gap-2">
                    <div>
                      <CardTitle className="text-base">{test.name}</CardTitle>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs">
                        {typeof passed === "boolean" ? (
                          <Badge tone={passed ? "success" : "danger"}>
                            {passed ? <CheckCircle2 className="h-3 w-3" /> : <XCircle className="h-3 w-3" />}
                            {passed ? "passed" : "failed"}
                          </Badge>
                        ) : (
                          <Badge tone="neutral">not run</Badge>
                        )}
                        <span className="text-slate-500">Created {formatDate(test.createdAt)}</span>
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <Button size="sm" variant="outline" onClick={() => run.mutate([test.id])} disabled={run.isPending}>
                        <Play className="h-3.5 w-3.5" /> Run
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        disabled={remove.isPending}
                        onClick={() => {
                          if (window.confirm(`Delete test case “${test.name}”?`)) {
                            remove.mutate(test.id);
                          }
                        }}
                      >
                        <Trash2 className="h-3.5 w-3.5" /> Delete
                      </Button>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-2 text-sm text-slate-600">
                    <p className="font-mono text-xs text-slate-500">{truncate(test.inputText, 220)}</p>
                    <details className="text-xs">
                      <summary className="cursor-pointer font-medium text-slate-500">Expected and last result</summary>
                      <pre className="mt-2 overflow-auto rounded-md bg-slate-50 p-3 font-mono text-[11px]">
                        {JSON.stringify({ expected: test.expected, lastRun: test.lastRun, lastRunAt: test.lastRunAt }, null, 2)}
                      </pre>
                    </details>
                  </CardContent>
                </Card>
              );
            })
          )}
          {testsQuery.data?.length === 0 && (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white/60 p-8 text-center text-sm text-slate-500">
              No test cases yet. Add one with a case and expected problem titles.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
