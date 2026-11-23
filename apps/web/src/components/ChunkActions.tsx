import { Check, Pencil, RotateCcw, Trash2, X } from "lucide-react";
import { Button } from "@/components/ui/button";

interface ChunkActionsProps {
  busy?: boolean;
  status?: string;
  onAccept?: () => void;
  onReject?: () => void;
  onReset?: () => void;
  onEdit?: () => void;
  onDelete?: () => void;
}

export function ChunkActions({
  busy,
  status,
  onAccept,
  onReject,
  onReset,
  onEdit,
  onDelete,
}: ChunkActionsProps) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      {onAccept && (
        <Button
          size="sm"
          onClick={onAccept}
          disabled={busy || status === "accepted"}
        >
          <Check className="h-3.5 w-3.5" /> Accept
        </Button>
      )}
      {onReject && (
        <Button
          size="sm"
          variant="danger"
          onClick={onReject}
          disabled={busy || status === "rejected"}
        >
          <X className="h-3.5 w-3.5" /> Reject
        </Button>
      )}
      {onReset && (
        <Button
          size="sm"
          variant="ghost"
          onClick={onReset}
          disabled={busy || status === "pending"}
        >
          <RotateCcw className="h-3.5 w-3.5" /> Reset
        </Button>
      )}
      {onEdit && (
        <Button size="sm" variant="ghost" onClick={onEdit} disabled={busy}>
          <Pencil className="h-3.5 w-3.5" /> Edit
        </Button>
      )}
      {onDelete && (
        <Button size="sm" variant="ghost" onClick={onDelete} disabled={busy}>
          <Trash2 className="h-3.5 w-3.5" /> Archive
        </Button>
      )}
    </div>
  );
}
