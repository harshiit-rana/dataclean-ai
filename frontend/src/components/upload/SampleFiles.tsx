import { useState } from "react";
import { Button } from "@/components/ui/button";

/** For someone without a file to hand: two real, deliberately messy files that ship with the app, uploaded exactly
 * as if chosen from disk, so everything after is the same path. */
export const SAMPLES = [
  {
    file: "subscription_churn.csv",
    title: "Subscription churn",
    about: "1,218 customers: mixed date formats, four spellings of each plan, gaps, duplicates. Predict churned.",
  },
  {
    file: "retail_orders.csv",
    title: "Retail orders",
    about: "614 orders: totals to check against price and quantity, dates to compare. Predict returned.",
  },
] as const;

export function SampleFiles({ onFile, disabled }: { onFile: (file: File) => void; disabled?: boolean }) {
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const pick = async (name: string) => {
    setLoading(name);
    setError(null);
    try {
      const response = await fetch(`${import.meta.env.BASE_URL}samples/${name}`);
      if (!response.ok) throw new Error(String(response.status));
      onFile(new File([await response.blob()], name, { type: "text/csv" }));
    } catch {
      setError("The sample file could not be loaded.");
    } finally {
      setLoading(null);
    }
  };

  return (
    <div className="mt-4 border-t border-border pt-4">
      <p className="text-sm font-medium">No file to hand? Try a sample</p>
      <ul className="mt-2 grid gap-2 sm:grid-cols-2">
        {SAMPLES.map((s) => (
          <li key={s.file} className="rounded-lg border border-border p-3">
            <p className="text-sm font-medium">{s.title}</p>
            <p className="mt-0.5 text-xs text-muted-foreground">{s.about}</p>
            <Button
              size="sm"
              variant="outline"
              className="mt-2"
              disabled={disabled || loading !== null}
              onClick={() => pick(s.file)}
              aria-label={`Use the ${s.title.toLowerCase()} sample`}
            >
              {loading === s.file ? "Loading..." : "Use this sample"}
            </Button>
          </li>
        ))}
      </ul>
      {error && <p role="alert" className="mt-2 text-xs text-destructive">{error}</p>}
    </div>
  );
}
