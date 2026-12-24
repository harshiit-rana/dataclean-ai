import { useEffect, useState } from "react";
import { ShieldAlert, ShieldCheck } from "lucide-react";
import { fetchPrivacy, type PrivacyResponse } from "@/api/client";

const PROVIDERS: Record<string, string> = { anthropic: "Anthropic", groq: "Groq" };

/** Which columns look personal, and what the AI provider is sent, from this server's real settings (#159). Never says
 * a file is safe: only what the checks found. */
export function PrivacyView({ data }: { data: PrivacyResponse }) {
  const provider = PROVIDERS[data.provider] ?? data.provider;
  const found = data.sensitive_columns;
  return (
    <details className="group rounded-xl border border-border bg-card p-4 text-sm shadow-soft">
      <summary className="flex cursor-pointer list-none items-start gap-3 rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary">
        {found.length > 0 ? (
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-500" aria-hidden />
        ) : (
          <ShieldCheck className="mt-0.5 h-5 w-5 shrink-0 text-muted-foreground" aria-hidden />
        )}
        <span className="flex-1">
          <span className="font-medium">
            {found.length > 0
              ? `Privacy: ${found.length} column${found.length === 1 ? "" : "s"} look${found.length === 1 ? "s" : ""} personal`
              : "Privacy: no column matched the personal-data checks"}
          </span>
          <span className="block text-muted-foreground">
            {found.length > 0 && data.masking
              ? `Values from ${found.map((c) => c.column).join(", ")} are masked before anything is sent to ${provider}.`
              : found.length > 0
                ? `Masking is off on this server: values these columns' issues quote are sent to ${provider} as they are.`
                : `Your rows are never sent to ${provider}. Open for what is.`}
          </span>
        </span>
        <span className="text-xs text-muted-foreground group-open:hidden">Details</span>
      </summary>
      <div className="mt-4 grid gap-4 sm:grid-cols-2">
        {found.length > 0 && (
          <div className="sm:col-span-2">
            <table className="w-full text-left">
              <caption className="sr-only">Columns that look personal</caption>
              <thead className="text-xs text-muted-foreground">
                <tr>
                  <th scope="col" className="py-1 font-medium">Column</th>
                  <th scope="col" className="py-1 font-medium">Looks like</th>
                  <th scope="col" className="py-1 font-medium">Why</th>
                  <th scope="col" className="py-1 font-medium">Example, masked</th>
                </tr>
              </thead>
              <tbody>
                {found.map((c) => (
                  <tr key={c.column} className="border-t border-border/60">
                    <td className="py-1.5 font-mono text-xs">{c.column}</td>
                    <td className="py-1.5">{c.label}</td>
                    <td className="py-1.5 text-muted-foreground">
                      {c.basis === "values" ? `${Math.round((c.share ?? 0) * 100)}% of values match` : "its name"}
                    </td>
                    <td className="py-1.5 font-mono text-xs">{c.example ?? "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <div>
          <p className="font-medium">Sent to {provider}</p>
          <ul className="mt-1 list-disc space-y-0.5 pl-5 text-muted-foreground">
            {data.sent_to_provider.map((s) => <li key={s}>{s}</li>)}
          </ul>
        </div>
        <div>
          <p className="font-medium">Never sent</p>
          <ul className="mt-1 list-disc space-y-0.5 pl-5 text-muted-foreground">
            {data.never_sent.map((s) => <li key={s}>{s}</li>)}
          </ul>
        </div>
        <p className="text-xs text-muted-foreground sm:col-span-2">
          Checked: email, phone, card (Luhn), IBAN, IP and US SSN patterns in the values, and names, addresses, dates
          of birth and ID numbers by column name. A column not listed was only not matched by these checks.
        </p>
      </div>
    </details>
  );
}

export function PrivacyPanel({ sessionId }: { sessionId: string }) {
  const [data, setData] = useState<PrivacyResponse | null>(null);
  useEffect(() => {
    let live = true;
    fetchPrivacy(sessionId).then((d) => live && setData(d), () => undefined);
    return () => {
      live = false;
    };
  }, [sessionId]);
  return data ? <PrivacyView data={data} /> : null;
}
