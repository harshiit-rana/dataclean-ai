import { useState } from "react";
import { Check, RotateCcw, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/** The landing page's working example (#151): a small messy table and one suggestion card, laid out as the app lays
 * them out. Approve it and the dates are rewritten; decline it and the reason is kept. Sample data, no backend. */

const ROWS = [
  { name: "Ana Ruiz", raw: "03/14/2024", clean: "2024-03-14", plan: "Pro" },
  { name: "Wei Zhang", raw: "2024-02-29", clean: "2024-02-29", plan: "Team" },
  { name: "Sam Ola", raw: "14 Jan 2024", clean: "2024-01-14", plan: "Pro" },
  { name: "Lea Novak", raw: "2024.05.02", clean: "2024-05-02", plan: "Free" },
  { name: "Omar Haddad", raw: "Jun 3, 2024", clean: "2024-06-03", plan: "Team" },
];

type State = "open" | "approved" | "declined";

export function DemoCard() {
  const [state, setState] = useState<State>("open");
  const [reason, setReason] = useState("");

  return (
    <div className="grid gap-4 lg:grid-cols-[1.05fr_1fr]">
      {/* The data */}
      <div className="overflow-hidden rounded-xl border border-border bg-card shadow-soft">
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <span className="text-xs font-medium text-muted-foreground">customers.csv</span>
          <span className="text-xs text-muted-foreground">5 of 1,200 rows</span>
        </div>
        <table className="w-full text-left text-sm">
          <caption className="sr-only">Sample rows; the signup_date column changes when the fix is approved</caption>
          <thead className="text-xs text-muted-foreground">
            <tr>
              <th scope="col" className="px-4 py-2 font-medium">customer</th>
              <th scope="col" className="px-4 py-2 font-medium">signup_date</th>
              <th scope="col" className="px-4 py-2 font-medium">plan</th>
            </tr>
          </thead>
          <tbody>
            {ROWS.map((row, index) => {
              const changed = state === "approved" && row.raw !== row.clean;
              const flagged = state !== "approved" && row.raw !== row.clean;
              return (
                <tr key={row.name} className="border-t border-border/70">
                  <td className="px-4 py-2.5">{row.name}</td>
                  <td className="px-4 py-2.5 font-mono text-[13px]">
                    <span
                      className={cn(
                        "rounded px-1.5 py-0.5 transition-colors duration-500",
                        flagged && "bg-amber-500/15 text-amber-800 dark:text-amber-300",
                        changed && "bg-primary/15 text-foreground"
                      )}
                      style={{ transitionDelay: changed ? `${index * 80}ms` : undefined }}
                    >
                      {state === "approved" ? row.clean : row.raw}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-muted-foreground">{row.plan}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* The card */}
      <div className="flex flex-col rounded-xl border border-border bg-card p-5 shadow-lift">
        <div className="flex items-center justify-between">
          <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-800 dark:text-amber-300">
            Medium
          </span>
          <span className="text-xs text-muted-foreground">Suggestion 3 of 7</span>
        </div>

        <dl className="mt-4 space-y-3 text-sm">
          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Found</dt>
            <dd className="mt-0.5">signup_date is written five different ways in 312 rows.</dd>
          </div>
          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Proposed</dt>
            <dd className="mt-0.5">Rewrite every date as YYYY-MM-DD.</dd>
          </div>
          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Why</dt>
            <dd className="mt-0.5">Mixed formats are read as text, so the column can't be sorted or used by a model.</dd>
          </div>
          <div>
            <dt className="text-xs font-medium uppercase tracking-wide text-muted-foreground">Tradeoff</dt>
            <dd className="mt-0.5">4 values like 03/04/2024 could be March or April; they are flagged, not guessed.</dd>
          </div>
        </dl>

        <div className="mt-auto pt-5" aria-live="polite">
          {state === "open" && (
            <div className="flex gap-2">
              <Button onClick={() => setState("approved")} className="flex-1">
                <Check className="h-4 w-4" aria-hidden /> Approve
              </Button>
              <Button variant="outline" onClick={() => setState("declined")} className="flex-1">
                <X className="h-4 w-4" aria-hidden /> Decline
              </Button>
            </div>
          )}
          {state === "approved" && (
            <div className="flex items-center justify-between rounded-lg bg-primary/10 px-3 py-2.5 text-sm">
              <span className="flex items-center gap-2 font-medium">
                <Check className="h-4 w-4 text-primary" aria-hidden /> Applied to 312 rows, logged in the audit report.
              </span>
              <Button variant="ghost" size="sm" onClick={() => setState("open")} aria-label="Reset the example">
                <RotateCcw className="h-4 w-4" aria-hidden />
              </Button>
            </div>
          )}
          {state === "declined" && (
            <div className="space-y-2">
              <label htmlFor="demo-reason" className="text-xs font-medium text-muted-foreground">
                Why not? (kept word for word in the report)
              </label>
              <div className="flex gap-2">
                <input
                  id="demo-reason"
                  value={reason}
                  onChange={(event) => setReason(event.target.value)}
                  placeholder="Dates come from the billing system as-is"
                  className="h-9 flex-1 rounded-lg border border-border bg-background px-3 text-sm focus-visible:border-primary focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-primary/15"
                />
                <Button variant="ghost" size="sm" onClick={() => { setState("open"); setReason(""); }} aria-label="Reset the example">
                  <RotateCcw className="h-4 w-4" aria-hidden />
                </Button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
