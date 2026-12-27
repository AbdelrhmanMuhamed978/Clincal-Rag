import { useQuery } from "@tanstack/react-query";
import { get } from "@/lib/api";
import type { Job } from "@/lib/types";

export function useJob(workspaceId?: string, jobId?: string | null) {
  return useQuery<Job>({
    queryKey: ["job", workspaceId, jobId],
    queryFn: () => get<Job>(`/workspaces/${workspaceId}/jobs/${jobId}`),
    enabled: Boolean(workspaceId && jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "done" || status === "failed" || status === "canceled" ? false : 1500;
    },
  });
}
