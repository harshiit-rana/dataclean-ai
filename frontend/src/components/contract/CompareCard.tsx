import { useState } from "react";
import { ApiError, compareFile, type CompareReport } from "@/api/client";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";

/** A newer file compared with this session's (#167): rows added, removed and changed, matched on a key column. */

export function CompareReportView({ report }: { report: CompareReport }) {
  return (
    <div className="space-y-3 text-sm">
      <p role="status" className="rounded-md border border-border bg-muted/30 p-3">
        <strong>{report.file_name}</strong> against the {report.against} file, matched on {report.matched_on}:{" "}
        {report.only_new.toLocaleString()} row{report.only_new === 1 ? "" : "s"} added, {report.only_old.toLocaleString()} removed
        {report.changed !== null && `, ${report.changed.toLocaleString()} changed`}.
        {report.columns_added.length > 0 && ` New columns: ${report.columns_added.join(", ")}.`}
        {report.columns_removed.length > 0 && ` Columns gone: ${report.columns_removed.join(", ")}.`}
      </p>
      {report.key_refused && <p className="text-amber-700 dark:text-amber-400">{report.key_refused}</p>}
      {report.changed === null && !report.key_refused && (
        <p className="text-muted-foreground">No column identifies each row in both files, so whole rows were compared: a changed row counts as one removed and one added.</p>
      )}
      {report.changes_by_column.length > 0 && (
        <table className="w-full max-w-md text-left">
          <caption className="sr-only">Changed values by column</caption>
          <thead className="text-xs text-muted-foreground"><tr><th scope="col" className="py-1 font-medium">Column</th><th scope="col" className="py-1 text-right font-medium">Rows changed</th></tr></thead>
          <tbody>
            {report.changes_by_column.map((c) => (
              <tr key={c.column} className="border-t border-border/60"><td className="py-1 font-mono text-xs">{c.column}</td><td className="py-1 text-right tabular-nums">{c.changed.toLocaleString()}</td></tr>
            ))}
          </tbody>
        </table>
      )}
      {report.examples.length > 0 && (
        <div>
          <p className="text-xs font-medium text-muted-foreground">For example</p>
          <ul className="mt-1 space-y-0.5 text-xs">
            {report.examples.map((e, i) => (
              <li key={i}><span className="font-mono">{e.key}</span> · {e.column}: <span className="line-through">{e.old || "(blank)"}</span> → <strong>{e.new || "(blank)"}</strong></li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export function CompareCard({ sessionId }: { sessionId: string }) {
  const [key, setKey] = useState("");
  const [against, setAgainst] = useState<"original" | "cleaned">("original");
  const [report, setReport] = useState<CompareReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async (file: File) => {
    setBusy(true);
    setError(null);
    setReport(null);
    try {
      setReport(await compareFile(sessionId, file, { key: key.trim() || undefined, against }));
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "That didn't work. Try again.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Compare with a newer file</CardTitle>
        <p className="text-sm text-muted-foreground">What was added, removed and changed since this file, record by record.</p>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap items-end gap-3">
          <div className="space-y-1.5">
            <Label htmlFor="compare-key">Key column <span className="font-normal text-muted-foreground">(optional)</span></Label>
            <Input id="compare-key" name="compare-key" value={key} onChange={(e) => setKey(e.target.value)} placeholder="e.g. customer_id…"
              autoComplete="off" spellCheck={false} className="w-52" />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="compare-against">Compare against</Label>
            <Select id="compare-against" name="compare-against" value={against} className="w-52"
              onChange={(e) => setAgainst(e.target.value as "original" | "cleaned")}>
              <option value="original">the file as uploaded</option>
              <option value="cleaned">the cleaned file</option>
            </Select>
          </div>
          <label className="inline-flex h-10 cursor-pointer items-center rounded-md border border-border px-3 text-sm font-medium hover:bg-muted focus-within:ring-2 focus-within:ring-primary">
            {busy ? "Comparing…" : "Choose the newer file"}
            <input type="file" accept=".csv,.xlsx" className="sr-only" disabled={busy}
              onChange={(e) => { const f = e.target.files?.[0]; if (f) void run(f); e.target.value = ""; }} />
          </label>
        </div>
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
        {report && <CompareReportView report={report} />}
      </CardContent>
    </Card>
  );
}
