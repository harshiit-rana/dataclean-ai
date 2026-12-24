import { useEffect, useState } from "react";
import { fetchColumnProfile, type ColumnProfile } from "@/api/client";

/** The whole-file profile of one column (#158): what it seems to hold, its commonest values, its spread and where in
 * the file its gaps are. Bars always come with the numbers, and the histogram with a table for screen readers. */

const fmt = (n: number | null | undefined) =>
  n === null || n === undefined ? "–" : Math.abs(n) >= 1000 ? n.toLocaleString(undefined, { maximumFractionDigits: 0 }) : String(Number(n.toPrecision(4)));

export function ColumnProfileBody({ profile }: { profile: ColumnProfile }) {
  const maxTop = Math.max(1, ...profile.top_values.map((t) => t.count));
  const maxBin = Math.max(1, ...(profile.histogram ?? []).map((b) => b.count));
  return (
    <div className="flex flex-col gap-4">
      <p>
        <span className="text-xs text-muted-foreground">Looks like </span>
        <strong>{profile.meaning_label}</strong>
        <span className="text-xs text-muted-foreground"> (from {profile.meaning_basis}; a guess, not a rule)</span>
      </p>

      {profile.numbers && (
        <dl className="grid grid-cols-3 gap-2 sm:grid-cols-6">
          {(["min", "p25", "median", "p75", "max", "mean"] as const).map((k) => (
            <div key={k}>
              <dt className="text-xs text-muted-foreground">{k === "p25" ? "25th pct." : k === "p75" ? "75th pct." : k[0].toUpperCase() + k.slice(1)}</dt>
              <dd className="font-medium tabular-nums">{fmt(profile.numbers![k])}</dd>
            </div>
          ))}
        </dl>
      )}

      {profile.histogram && profile.histogram.length > 1 && (
        <figure>
          <figcaption className="mb-1 text-xs text-muted-foreground">How the values spread, from {fmt(profile.numbers?.min)} to {fmt(profile.numbers?.max)}</figcaption>
          <div className="flex h-20 items-end gap-px" aria-hidden>
            {profile.histogram.map((b, i) => (
              <div key={i} className="flex-1 rounded-t-sm bg-primary/70" style={{ height: `${Math.max(2, (b.count / maxBin) * 100)}%` }} title={`${fmt(b.from)}–${fmt(b.to)}: ${b.count}`} />
            ))}
          </div>
          <table className="sr-only">
            <caption>Values by range</caption>
            <thead><tr><th scope="col">Range</th><th scope="col">Rows</th></tr></thead>
            <tbody>{profile.histogram.map((b, i) => <tr key={i}><td>{fmt(b.from)} to {fmt(b.to)}</td><td>{b.count}</td></tr>)}</tbody>
          </table>
        </figure>
      )}

      {profile.top_values.length > 0 && (
        <div>
          <p className="mb-1 font-medium">Commonest values</p>
          <ul className="space-y-1">
            {profile.top_values.map((t) => (
              <li key={t.value} className="grid grid-cols-[minmax(0,1fr)_4rem] items-center gap-2 sm:grid-cols-[12rem_minmax(0,1fr)_4rem]">
                <span className="truncate font-mono text-xs" title={t.value}>{JSON.stringify(t.value)}</span>
                <span className="relative hidden h-1.5 rounded-full bg-muted sm:block" aria-hidden>
                  <span className="absolute inset-y-0 left-0 rounded-full bg-primary/60" style={{ width: `${(t.count / maxTop) * 100}%` }} />
                </span>
                <span className="text-right tabular-nums text-muted-foreground">{t.count.toLocaleString()}</span>
              </li>
            ))}
          </ul>
          {profile.other_values > 0 && (
            <p className="mt-1 text-xs text-muted-foreground">and {profile.other_values.toLocaleString()} more rows with other values</p>
          )}
        </div>
      )}

      {profile.gaps_clustered && profile.gaps_by_position && (
        <p className="rounded-md border border-amber-500/40 bg-amber-500/5 p-2 text-sm">
          The missing values sit together: {(() => {
            const worst = [...profile.gaps_by_position].sort((a, b) => b.missing - a.missing)[0];
            return `${worst.missing.toLocaleString()} of rows ${worst.from_row.toLocaleString()}–${worst.to_row.toLocaleString()} are empty`;
          })()}. A file cut or joined at that point often looks like this.
        </p>
      )}
    </div>
  );
}

export function ColumnProfileView({ sessionId, column }: { sessionId: string; column: string }) {
  const [profile, setProfile] = useState<ColumnProfile | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    setProfile(null);
    setFailed(false);
    fetchColumnProfile(sessionId, column).then((p) => live && setProfile(p), () => live && setFailed(true));
    return () => {
      live = false;
    };
  }, [sessionId, column]);
  if (failed) return null;
  if (!profile) return <p role="status" className="text-sm text-muted-foreground">Profiling the whole column...</p>;
  return <ColumnProfileBody profile={profile} />;
}
