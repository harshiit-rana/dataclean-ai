import { Check } from "lucide-react";
import { useParams } from "react-router-dom";
import { cn } from "@/lib/utils";

/** Where this session is in the flow (#150). Shown, not clickable: going back to a step can restart work that
 * step does on arrival (profiling, for one), so moving between steps stays with each page's own buttons. */
export const STEPS = [
  { key: "upload", label: "Upload" },
  { key: "review", label: "Review" },
  { key: "clean", label: "Clean" },
  { key: "model", label: "Model" },
  { key: "export", label: "Export" },
  { key: "apply", label: "Apply" },
] as const;

export function StepIndicator() {
  const { step } = useParams();
  const current = STEPS.findIndex((s) => s.key === step);
  if (current < 0) return null;

  return (
    <nav aria-label="Progress" className="mx-auto max-w-6xl px-4 pt-6 sm:px-6">
      <ol className="flex items-center gap-1 overflow-x-auto pb-1 text-xs sm:gap-2 sm:text-sm">
        {STEPS.map((s, index) => {
          const done = index < current;
          const active = index === current;
          return (
            <li key={s.key} className="flex shrink-0 items-center gap-1 sm:gap-2" aria-current={active ? "step" : undefined}>
              <span
                className={cn(
                  "flex items-center gap-2 rounded-full px-2.5 py-1 transition-colors",
                  active && "bg-primary/10 font-medium text-foreground ring-1 ring-primary/30",
                  done && "text-foreground",
                  !active && !done && "text-muted-foreground"
                )}
              >
                <span
                  className={cn(
                    "flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-semibold",
                    active && "bg-primary text-primary-foreground",
                    done && "bg-foreground text-background",
                    !active && !done && "border border-border"
                  )}
                  aria-hidden
                >
                  {done ? <Check className="h-3 w-3" /> : index + 1}
                </span>
                {s.label}
                {done && <span className="sr-only">(done)</span>}
              </span>
              {index < STEPS.length - 1 && (
                <span className={cn("h-px w-4 sm:w-8", done ? "bg-foreground/40" : "bg-border")} aria-hidden />
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
