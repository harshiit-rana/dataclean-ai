import { useEffect, useState } from "react";
import { fetchWhatIf, type WhatIfAlternative, type WhatIfReport } from "@/api/client";
import { Button } from "@/components/ui/button";
import { OPERATION_LABELS } from "@/lib/operations";
import { cn } from "@/lib/utils";

/** Compare the fixes for one finding before applying any (#165): each run on a copy of the file, side by side, with
 * what it would change and its trade-off in words. Picking one makes it this card's fix; nothing changes until the
 * cards are approved and the cleaning runs. */

const fmt = (n: number | undefined) => (n === undefined ? "–" : Math.abs(n) >= 1000 ? n.toLocaleString(undefined, { maximumFractionDigits: 0 }) : String(Number(n.toPrecision(4))));

function Spark({ counts, max }: { counts: number[] | null | undefined; max: number }) {
  if (!counts || counts.length === 0) return null;
  return (
    <div className="flex h-8 items-end gap-px" aria-hidden>
      {counts.map((c, i) => <div key={i} className="flex-1 rounded-t-sm bg-primary/60" style={{ height: `${Math.max(2, (c / max) * 100)}%` }} />)}
    </div>
  );
}

function Option({ alt, report, chosen, current, onChoose, max }: {
  alt: WhatIfAlternative; report: WhatIfReport; chosen: boolean; current: boolean; onChoose: () => void; max: number;
}) {
  const name = OPERATION_LABELS[alt.operation] ?? alt.label;
  if (alt.error) {
    return (
      <li className="rounded-lg border border-border p-3 text-sm">
        <p className="font-medium">{name}</p>
        <p className="mt-1 text-xs text-muted-foreground">Cannot run here: {alt.error}</p>
      </li>
    );
  }
  const balance = alt.answers_kept ? Object.entries(alt.answers_kept).filter(([, v]) => v.after !== v.before) : [];
  return (
    <li className={cn("flex flex-col gap-2 rounded-lg border p-3 text-sm", chosen ? "border-primary ring-1 ring-primary/30" : "border-border")}>
      <div className="flex items-start justify-between gap-2">
        <p className="font-medium">{name}</p>
        {current && !chosen && <span className="shrink-0 text-xs text-muted-foreground">suggested</span>}
        {chosen && <span className="shrink-0 text-xs font-medium text-primary">chosen</span>}
      </div>
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-xs">
        <dt className="text-muted-foreground">Rows kept</dt>
        <dd className="text-right tabular-nums">{(alt.rows_after ?? 0).toLocaleString()} of {(alt.rows_before ?? 0).toLocaleString()}</dd>
        <dt className="text-muted-foreground">Values changed</dt>
        <dd className="text-right tabular-nums">{(alt.values_changed ?? 0).toLocaleString()}</dd>
        {alt.after?.mean !== undefined && (
          <>
            <dt className="text-muted-foreground">Mean, before → after</dt>
            <dd className="text-right tabular-nums">{fmt(report.before.mean)} → {fmt(alt.after.mean)}</dd>
            <dt className="text-muted-foreground">Spread (std)</dt>
            <dd className="text-right tabular-nums">{fmt(report.before.std)} → {fmt(alt.after.std)}</dd>
          </>
        )}
      </dl>
      <Spark counts={alt.histogram_after} max={max} />
      {balance.length > 0 && (
        <p className="text-xs text-amber-700 dark:text-amber-400">
          Answers lost: {balance.map(([k, v]) => `${k} ${v.before - v.after} of ${v.before}`).join(", ")}
        </p>
      )}
      {alt.trade_off && <p className="text-xs text-muted-foreground">{alt.trade_off}</p>}
      <Button size="sm" variant={chosen ? "default" : "outline"} onClick={onChoose} aria-pressed={chosen}>
        {chosen ? "Using this fix" : "Use this fix"}
      </Button>
    </li>
  );
}

export function WhatIfView({ report, current, chosen, onChoose }: {
  report: WhatIfReport; current: string | null; chosen: string | null; onChoose: (operation: string | null) => void;
}) {
  const max = Math.max(1, ...(report.histogram_before ?? []), ...report.alternatives.flatMap((a) => a.histogram_after ?? []));
  return (
    <div className="space-y-3">
      {report.histogram_before && (
        <div className="max-w-xs">
          <p className="text-xs text-muted-foreground">The column as it is now</p>
          <Spark counts={report.histogram_before} max={max} />
        </div>
      )}
      {report.is_target && (
        <p className="text-xs text-muted-foreground">This is the column you are predicting, so it is never filled in: only dropping the rows is offered.</p>
      )}
      <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {report.alternatives.map((alt) => (
          <Option key={alt.operation} alt={alt} report={report} max={max}
            current={alt.operation === current} chosen={alt.operation === (chosen ?? current)}
            onChoose={() => onChoose(alt.operation === current ? null : alt.operation)} />
        ))}
      </ul>
    </div>
  );
}

export function WhatIfPanel({ sessionId, column, issueType, current, chosen, onChoose }: {
  sessionId: string; column: string; issueType: string; current: string | null; chosen: string | null;
  onChoose: (operation: string | null) => void;
}) {
  const [open, setOpen] = useState(false);
  const [report, setReport] = useState<WhatIfReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!open || report) return;
    fetchWhatIf(sessionId, column, issueType).then(setReport, () => setError("The fixes could not be compared."));
  }, [open, report, sessionId, column, issueType]);
  return (
    <div className="mt-2">
      <Button size="sm" variant="ghost" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        {open ? "Hide the comparison" : "Compare other fixes"}
      </Button>
      {chosen && !open && <span className="ml-2 text-xs text-primary">Using: {OPERATION_LABELS[chosen] ?? chosen}</span>}
      {open && (
        <div className="mt-2 rounded-lg border border-border bg-muted/20 p-3">
          {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          {!report && !error && <p role="status" className="text-sm text-muted-foreground">Trying each fix on a copy of your file...</p>}
          {report && <WhatIfView report={report} current={current} chosen={chosen} onChoose={onChoose} />}
        </div>
      )}
    </div>
  );
}
