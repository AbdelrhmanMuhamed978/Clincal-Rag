import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { del, patch, post } from "@/lib/api";
import type { Chunk } from "@/lib/types";

export function useChunkActions(
  workspaceId?: string,
  documentId?: string,
  onChanged?: () => void,
) {
  const queryClient = useQueryClient();

  const failure = (error: unknown) => {
    toast.error(error instanceof Error ? error.message : "Chunk action failed");
  };

  const invalidate = () => {
    queryClient.invalidateQueries({ queryKey: ["chunks", workspaceId, documentId] });
    queryClient.invalidateQueries({ queryKey: ["page-chunks", workspaceId, documentId] });
    queryClient.invalidateQueries({ queryKey: ["document", workspaceId, documentId] });
    queryClient.invalidateQueries({ queryKey: ["chunk-qa", workspaceId, documentId] });
    queryClient.invalidateQueries({ queryKey: ["highlight", workspaceId] });
    onChanged?.();
  };

  const review = useMutation({
    mutationFn: ({ id, status }: { id: string; status: string }) =>
      patch<Chunk>(`/workspaces/${workspaceId}/chunks/${id}`, { status }),
    onSuccess: invalidate,
    onError: failure,
  });

  const saveText = useMutation({
    mutationFn: ({ id, text }: { id: string; text: string }) =>
      patch<Chunk>(`/workspaces/${workspaceId}/chunks/${id}`, { text }),
    onSuccess: invalidate,
    onError: failure,
  });

  const remove = useMutation({
    mutationFn: (id: string) =>
      del<{ message: string }>(`/workspaces/${workspaceId}/chunks/${id}`),
    onSuccess: invalidate,
    onError: failure,
  });

  const merge = useMutation({
    mutationFn: (ids: string[]) =>
      post<Chunk>(`/workspaces/${workspaceId}/chunks/merge`, { ids }),
    onSuccess: invalidate,
    onError: failure,
  });

  return { review, saveText, remove, merge, invalidate };
}
