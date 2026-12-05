import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { FolderOpen, Plus } from "lucide-react";
import { claimProject, fetchMyProjects, type OwnedProject } from "@/api/auth";
import { ApiError } from "@/api/client";
import { Button, buttonClasses } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { START_PATH } from "@/lib/routes";

const PROJECT_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const when = (seconds: number) =>
  new Date(seconds * 1000).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });

/** Everything the signed-in user owns, from the server (#155): kept projects, and sessions still within their day. */
export function ProjectsPage() {
  const [projects, setProjects] = useState<OwnedProject[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () =>
    fetchMyProjects()
      .then(setProjects)
      .catch((err) => setError(err instanceof ApiError ? err.detail : "Couldn't load your projects."));

  useEffect(() => {
    void load();
  }, []);

  return (
    <div className="mx-auto max-w-4xl space-y-8 px-4 py-10 sm:px-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Your projects</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Kept projects stay until you delete them. Others are removed a day after you last use them.
          </p>
        </div>
        <Link to={START_PATH} className={buttonClasses("default", "sm")}>
          <Plus className="h-4 w-4" aria-hidden /> New session
        </Link>
      </div>

      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      {projects === null && !error && <p role="status" className="text-sm text-muted-foreground">Loading...</p>}

      {projects && projects.length === 0 && (
        <div className="rounded-xl border border-dashed border-border p-10 text-center">
          <FolderOpen className="mx-auto h-8 w-8 text-muted-foreground" aria-hidden />
          <p className="mt-3 font-medium">No projects yet</p>
          <p className="mt-1 text-sm text-muted-foreground">Upload a CSV to start one.</p>
        </div>
      )}

      {projects && projects.length > 0 && (
        <ul className="divide-y divide-border overflow-hidden rounded-xl border border-border bg-card">
          {projects.map((p) => {
            const title = p.name ?? p.file_name ?? "Untitled";
            return (
              <li key={p.session_id} className="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
                <div className="min-w-0">
                  <p className="truncate font-medium">{title}</p>
                  <p className="text-xs text-muted-foreground">
                    {[
                      p.kept ? "Kept" : "Temporary",
                      p.row_count != null && `${p.row_count.toLocaleString()} rows`,
                      p.target_column && `predicting ${p.target_column}`,
                      `started ${when(p.created_at)}`,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                  </p>
                </div>
                <Link to={`/review/${p.session_id}`} className={buttonClasses("outline", "sm")} aria-label={`Open ${title}`}>
                  Open
                </Link>
              </li>
            );
          })}
        </ul>
      )}

      <ClaimCard onClaimed={load} />
    </div>
  );
}

/** For a project kept before accounts were turned on: its id and old key move it into this account, once. */
function ClaimCard({ onClaimed }: { onClaimed: () => void }) {
  const [id, setId] = useState("");
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    const sessionId = id.trim();
    if (!PROJECT_ID.test(sessionId)) {
      setMessage({ ok: false, text: "A project id looks like 1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed." });
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      await claimProject(sessionId, key.trim());
      setMessage({ ok: true, text: "Added to your projects." });
      setId("");
      setKey("");
      onClaimed();
    } catch (err) {
      setMessage({ ok: false, text: err instanceof ApiError ? err.detail : "That didn't work. Try again." });
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Have a project key from before accounts?</CardTitle>
      </CardHeader>
      <CardContent>
        <form onSubmit={submit} className="grid gap-3 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
          <div className="space-y-1.5">
            <Label htmlFor="claim-id">Project id</Label>
            <Input id="claim-id" value={id} onChange={(e) => setId(e.target.value)} autoComplete="off" />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="claim-key">Project key</Label>
            <Input id="claim-key" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="off" type="password" />
          </div>
          <Button type="submit" variant="outline" disabled={busy || !id.trim() || !key.trim()}>
            {busy ? "Adding..." : "Add to my projects"}
          </Button>
        </form>
        {message && (
          <p role={message.ok ? "status" : "alert"} className={`mt-3 text-sm ${message.ok ? "text-primary" : "text-destructive"}`}>
            {message.text}
          </p>
        )}
      </CardContent>
    </Card>
  );
}
