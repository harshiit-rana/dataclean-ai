import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import { fetchQuality, type HealthDimension, type HealthReport, type QualityResponse } from "@/api/client";
import { cn } from "@/lib/utils";

/** The file's health in four measured parts (#157). Every number opens onto the columns and counts behind it, and the
 * overall score is never shown without its parts. Words carry the verdict as well as colour. */

const verdict = (score: number | null) =>
  score === null ? "Not measured" : score >= 95 ? "Good" : score >= 80 ? "Needs a look" : "Needs work";

const tone = (score: number | null) =>
  score === null
    ? "bg-muted-foreground/30"
    : score >= 95
      ? "bg-emerald-600 dark:bg-emerald-500"
      : score >= 80
        ? "bg-amber-500"
        : "bg-red-600 dark:bg-red-500";

const pct = (n: number | null) => (n === null ? "–" : `${n.toFixed(n === 100 ? 0 : 1)}%`);

function DimensionRow({ dimension, before }: { dimension: HealthDimension; before?: HealthDimension }) {
  const [open, setOpen] = useState(false);
  const id = `health-${dimension.key}`;
  const changed = before && before.score !== null && dimension.score !== null && before.score !== dimension.score;
  return (
    <li className="border-t border-border first:border-t-0">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-controls={id}
        className="flex w-full items-center gap-3 py-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
      >
        <span className="w-28 shrink-0 text-sm font-medium">{dimension.label}</span>
        <span className="relative h-2 flex-1 overflow-hidden rounded-full bg-muted" aria-hidden>
          <span className={cn("absolute inset-y-0 left-0 rounded-full", tone(dimension.score))} style={{ width: `${dimension.score ?? 0}%` }} />
        </span>
        <span className="w-32 shrink-0 text-right text-sm tabular-nums">
          {changed && <span className="mr-1 text-muted-foreground line-through">{pct(before!.score)}</span>}
          <strong>{pct(dimension.score)}</strong>
        </span>
        <span className="hidden w-24 shrink-0 text-xs text-muted-foreground sm:inline">{verdict(dimension.score)}</span>
        <ChevronDown className={cn("h-4 w-4 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")} aria-hidden />
      </button>
      {open && (
        <div id={id} className="pb-4 pl-1 text-sm">
          <p className="text-muted-foreground">
            {dimension.formula}:{" "}
            <span className="tabular-nums text-foreground">
              {dimension.passing.toLocaleString()} of {dimension.checked.toLocaleString()}
            </span>
            .
          </p>
          {dimension.note && <p className="mt-1 text-muted-foreground">{dimension.note}</p>}
          {dimension.columns.length > 0 ? (
            <table className="mt-3 w-full max-w-md text-left text-sm">
              <caption className="sr-only">Columns that lower {dimension.label.toLowerCase()}</caption>
              <thead className="text-xs text-muted-foreground">
                <tr>
                  <th scope="col" className="py-1 font-medium">Column</th>
                  <th scope="col" className="py-1 text-right font-medium">Failing</th>
                  <th scope="col" className="py-1 text-right font-medium">Checked</th>
                </tr>
              </thead>
              <tbody>
                {dimension.columns.slice(0, 10).map((c) => (
                  <tr key={c.column} className="border-t border-border/60">
                    <td className="py-1 font-mono text-xs">{c.column}</td>
                    <td className="py-1 text-right tabular-nums">{c.failing.toLocaleString()}</td>
                    <td className="py-1 text-right tabular-nums text-muted-foreground">{c.checked.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            dimension.checked > 0 && <p className="mt-2 text-muted-foreground">Nothing fails this check.</p>
          )}
        </div>
      )}
    </li>
  );
}

export function DataHealthView({ report, before }: { report: HealthReport; before?: HealthReport | null }) {
  const overallChanged = before && before.score !== null && report.score !== null && before.score !== report.score;
  return (
    <section aria-labelledby="health-heading" className="rounded-xl border border-border bg-card p-5 shadow-soft">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h2 id="health-heading" className="text-base font-semibold">Data health</h2>
          <p className="text-xs text-muted-foreground">
            {report.rows.toLocaleString()} rows · {report.columns} columns · open a line to see what lowers it
          </p>
        </div>
        <div className="text-right">
          <p className="text-3xl font-semibold tabular-nums">
            {overallChanged && <span className="mr-2 text-lg text-muted-foreground line-through">{pct(before!.score)}</span>}
            {pct(report.score)}
          </p>
          <p className="text-xs text-muted-foreground">{verdict(report.score)} · {report.score_formula.toLowerCase()}</p>
        </div>
      </div>
      <ul className="mt-3">
        {report.dimensions.map((d) => (
          <DimensionRow key={d.key} dimension={d} before={before?.dimensions.find((b) => b.key === d.key)} />
        ))}
      </ul>
    </section>
  );
}

/** Fetches and shows the health of a session's file; once cleaned, beside the original's. */
export function DataHealthCard({ sessionId, refreshKey }: { sessionId: string; refreshKey?: unknown }) {
  const [data, setData] = useState<QualityResponse | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    fetchQuality(sessionId).then(
      (d) => live && setData(d),
      () => live && setFailed(true)
    );
    return () => {
      live = false;
    };
  }, [sessionId, refreshKey]);
  if (failed) return null; // the rest of the page still works; the score is an extra
  if (!data) return <div role="status" className="h-24 animate-pulse rounded-xl border border-border bg-muted/40"><span className="sr-only">Measuring data health...</span></div>;
  return <DataHealthView report={data.current} before={data.original} />;
}
