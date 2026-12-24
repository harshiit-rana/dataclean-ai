import { useEffect, useState } from "react";
import { CheckCircle2, CircleAlert, CircleX, MinusCircle } from "lucide-react";
import {
  ApiError,
  checkContract,
  fetchContract,
  saveContract,
  type ContractLine,
  type ContractReport,
  type DataContract,
} from "@/api/client";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

/** Data contracts (#162): save what this file looks like, then check next month's file against it, line by line.
 * Every status is said in words beside its icon. */

const STATUS = {
  pass: { label: "Passed", icon: CheckCircle2, tone: "text-emerald-700 dark:text-emerald-400" },
  fail: { label: "Failed", icon: CircleX, tone: "text-red-700 dark:text-red-400" },
  warn: { label: "Changed", icon: CircleAlert, tone: "text-amber-700 dark:text-amber-400" },
  not_checked: { label: "Not checked", icon: MinusCircle, tone: "text-muted-foreground" },
} as const;

const EXPECTATION: Record<string, string> = {
  present: "Column is present",
  required: "No blanks",
  missing_share: "Share of blanks",
  type: "Type",
  range: "Range",
  allowed: "Known values",
  unique: "No repeats",
  rule: "Business rule",
};

function download(contract: DataContract) {
  const blob = new Blob([JSON.stringify(contract, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "data-contract.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function Line({ line }: { line: ContractLine }) {
  const status = STATUS[line.status];
  const Icon = status.icon;
  return (
    <tr className="border-t border-border/60 align-top">
      <td className="py-1.5 pr-2">
        <span className={cn("inline-flex items-center gap-1 whitespace-nowrap text-xs font-medium", status.tone)}>
          <Icon className="h-3.5 w-3.5" aria-hidden /> {status.label}
        </span>
      </td>
      <td className="py-1.5 pr-2 font-mono text-xs">{line.column ?? "–"}</td>
      <td className="py-1.5 pr-2 text-xs text-muted-foreground">{EXPECTATION[line.expectation] ?? line.expectation}</td>
      <td className="py-1.5 text-xs">
        {line.detail}
        {line.example_rows.length > 0 && (
          <span className="text-muted-foreground"> Rows {line.example_rows.join(", ")}{line.rows > line.example_rows.length ? ", ..." : ""}.</span>
        )}
      </td>
    </tr>
  );
}

export function ContractReportView({ report }: { report: ContractReport }) {
  const [showPassed, setShowPassed] = useState(false);
  const shown = report.lines.filter((l) => showPassed || l.status !== "pass");
  return (
    <div className="space-y-3">
      <p role="status" className={cn("rounded-md border p-3 text-sm", report.passed ? "border-emerald-500/40 bg-emerald-500/5" : "border-red-500/40 bg-red-500/5")}>
        <strong>{report.passed ? "Meets the contract" : "Breaks the contract"}</strong>: {report.file_name}, {report.rows.toLocaleString()} rows.{" "}
        {report.counts.fail} failed, {report.counts.warn} changed, {report.counts.pass} passed
        {report.counts.not_checked ? `, ${report.counts.not_checked} not checked` : ""}.
        {report.new_columns.length > 0 && ` New columns the contract does not know: ${report.new_columns.join(", ")}.`}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-left">
          <caption className="sr-only">Each expectation of the contract and what this file did</caption>
          <thead className="text-xs text-muted-foreground">
            <tr>
              <th scope="col" className="py-1 font-medium">Result</th>
              <th scope="col" className="py-1 font-medium">Column</th>
              <th scope="col" className="py-1 font-medium">Expectation</th>
              <th scope="col" className="py-1 font-medium">What was found</th>
            </tr>
          </thead>
          <tbody>{shown.map((l, i) => <Line key={i} line={l} />)}</tbody>
        </table>
      </div>
      <Button size="sm" variant="ghost" onClick={() => setShowPassed((s) => !s)}>
        {showPassed ? "Hide what passed" : `Show what passed (${report.counts.pass})`}
      </Button>
    </div>
  );
}

export function ContractCard({ sessionId }: { sessionId: string }) {
  const [contract, setContract] = useState<DataContract | null | undefined>(undefined);
  const [report, setReport] = useState<ContractReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchContract(sessionId).then(setContract, () => setContract(null));
  }, [sessionId]);

  const fail = (err: unknown) => setError(err instanceof ApiError ? err.detail : "That didn't work. Try again.");

  const save = async () => {
    setBusy(true);
    setError(null);
    try {
      setContract(await saveContract(sessionId));
    } catch (err) {
      fail(err);
    } finally {
      setBusy(false);
    }
  };

  const check = async (file: File) => {
    setBusy(true);
    setError(null);
    setReport(null);
    try {
      setReport(await checkContract(sessionId, file));
    } catch (err) {
      fail(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Data contract</CardTitle>
        <p className="text-sm text-muted-foreground">
          Save what this file looks like (its columns, types, ranges, known values and your rules), then check next
          month's file against it to see exactly what changed.
        </p>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        {contract === undefined ? null : contract === null ? (
          <Button onClick={save} disabled={busy}>{busy ? "Saving..." : "Save a contract from this file"}</Button>
        ) : (
          <>
            <p className="text-muted-foreground">
              Saved from {contract.source}: {contract.columns.length} columns, {contract.reference_rows.toLocaleString()} rows
              {contract.rules.length ? `, ${contract.rules.length} rule${contract.rules.length === 1 ? "" : "s"}` : ""}.
            </p>
            <div className="flex flex-wrap gap-2">
              <label className="inline-flex cursor-pointer items-center rounded-md border border-border px-3 py-1.5 text-sm font-medium hover:bg-muted focus-within:ring-2 focus-within:ring-primary">
                {busy ? "Checking..." : "Check a file against it"}
                <input
                  type="file"
                  accept=".csv,.xlsx"
                  className="sr-only"
                  disabled={busy}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void check(file);
                    e.target.value = "";
                  }}
                />
              </label>
              <Button size="sm" variant="outline" onClick={() => download(contract)}>Download as JSON</Button>
              <Button size="sm" variant="ghost" onClick={save} disabled={busy}>Save again from this file</Button>
            </div>
          </>
        )}
        {error && <p role="alert" className="text-destructive">{error}</p>}
        {report && <ContractReportView report={report} />}
      </CardContent>
    </Card>
  );
}
