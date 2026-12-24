import { CheckCircle2, CircleSlash, FileSpreadsheet, Flag } from "lucide-react";
import type { ActionLogEntry } from "@/api/client";
import { OPERATION_LABELS } from "@/lib/operations";
import { cn } from "@/lib/utils";

/** The cleaning run as one sequence from the original file to the cleaned one (#161): each applied step in order,
 * with what it changed in rows, gaps and distinct values. Built from the action log the page already has; undo stays
 * on the list below. A step that was undone is shown crossed out where it ran. */

function change(before: number | undefined, after: number | undefined, noun: string): string | null {
  if (before === undefined || after === undefined || before === after) return null;
  const diff = after - before;
  return `${diff > 0 ? "+" : "−"}${Math.abs(diff).toLocaleString()} ${noun}`;
}

function effects(action: ActionLogEntry): string[] {
  const b = action.before_stats ?? {};
  const a = action.after_stats ?? {};
  return [
    change(b.row_count, a.row_count, "rows"),
    change(b.null_count, a.null_count, "missing"),
    change(b.unique_value_count, a.unique_value_count, "distinct values"),
  ].filter((x): x is string => x !== null);
}

export function CleaningPipeline({ actions }: { actions: ActionLogEntry[] }) {
  const ran = actions.filter((a) => a.status === "applied" || a.status === "undone");
  if (ran.length === 0) return null;
  const first = ran[0].before_stats?.row_count;
  const lastApplied = [...ran].reverse().find((a) => a.status === "applied");
  const finalRows = lastApplied?.after_stats?.row_count ?? first;
  const appliedCount = ran.filter((a) => a.status === "applied").length;

  return (
    <section aria-labelledby="pipeline-heading" className="rounded-xl border border-border bg-card p-5 shadow-soft">
      <h2 id="pipeline-heading" className="text-base font-semibold">What happened to your file</h2>
      <p className="text-xs text-muted-foreground">
        {appliedCount} step{appliedCount === 1 ? "" : "s"} applied, in this order. Your original file is never changed.
      </p>
      <ol className="mt-4 space-y-0">
        <li className="relative flex gap-3 pb-4">
          <span className="absolute left-[11px] top-6 h-full w-px bg-border" aria-hidden />
          <FileSpreadsheet className="relative h-6 w-6 shrink-0 rounded-full bg-muted p-1 text-muted-foreground" aria-hidden />
          <div className="text-sm">
            <p className="font-medium">Original file</p>
            {first !== undefined && <p className="text-xs text-muted-foreground">{first.toLocaleString()} rows</p>}
          </div>
        </li>
        {ran.map((action, index) => {
          const undone = action.status === "undone";
          const changed = effects(action);
          return (
            <li key={action.action_id} className="relative flex gap-3 pb-4">
              <span className="absolute left-[11px] top-6 h-full w-px bg-border" aria-hidden />
              {undone ? (
                <CircleSlash className="relative h-6 w-6 shrink-0 rounded-full bg-muted p-1 text-muted-foreground" aria-hidden />
              ) : (
                <CheckCircle2 className="relative h-6 w-6 shrink-0 rounded-full bg-primary/10 p-0.5 text-primary" aria-hidden />
              )}
              <div className={cn("text-sm", undone && "text-muted-foreground")}>
                <p className={cn("font-medium", undone && "line-through")}>
                  <span className="sr-only">Step {index + 1}: </span>
                  {OPERATION_LABELS[action.operation] ?? action.operation}
                  {action.column_name && <span className="font-normal text-muted-foreground"> · {action.column_name}</span>}
                </p>
                <p className="text-xs text-muted-foreground">
                  {undone ? "Undone" : changed.length > 0 ? changed.join(" · ") : "Changed values in place; counts unchanged"}
                </p>
              </div>
            </li>
          );
        })}
        <li className="flex gap-3">
          <Flag className="h-6 w-6 shrink-0 rounded-full bg-primary p-1 text-primary-foreground" aria-hidden />
          <div className="text-sm">
            <p className="font-medium">Cleaned file</p>
            {finalRows !== undefined && <p className="text-xs text-muted-foreground">{finalRows.toLocaleString()} rows</p>}
          </div>
        </li>
      </ol>
    </section>
  );
}
