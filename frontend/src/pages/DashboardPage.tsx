import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, FileSpreadsheet, FolderOpen, ShieldCheck, Sparkles, Target } from "lucide-react";
import { fetchMyProjects, type OwnedProject } from "@/api/auth";
import { buttonClasses } from "@/components/ui/button";
import { useOptionalAuth } from "@/lib/auth";
import { START_PATH } from "@/lib/routes";
import { listKeptProjects } from "@/lib/sessionToken";
import { RecipesSection } from "@/components/recipes/Recipes";
import { cn } from "@/lib/utils";

/** The signed-in home (#164): start something, pick up where you left off, and the few things worth knowing. */

interface Card {
  id: string;
  title: string;
  detail: string;
  kept: boolean;
  target: string | null;
}

const when = (seconds: number) =>
  new Date(seconds * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });

function fromServer(p: OwnedProject): Card {
  return {
    id: p.session_id,
    title: p.name ?? p.file_name ?? "Untitled",
    detail: [
      p.row_count != null && `${p.row_count.toLocaleString()} rows`,
      p.column_count != null && `${p.column_count} columns`,
      `started ${when(p.created_at)}`,
    ].filter(Boolean).join(" · "),
    kept: p.kept,
    target: p.target_column,
  };
}

export function DashboardPage() {
  const auth = useOptionalAuth();
  const accounts = Boolean(auth?.config?.accounts_required);
  const [cards, setCards] = useState<Card[] | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!auth || auth.status === "loading") return;
    if (accounts) {
      fetchMyProjects().then((projects) => setCards(projects.map(fromServer)), () => setFailed(true));
    } else {
      setCards(listKeptProjects().map((p) => ({ id: p.id, title: p.name, detail: "Kept in this browser", kept: true, target: null })));
    }
  }, [auth, accounts]);

  const name = auth?.user?.name?.split(" ")[0];
  const recent = (cards ?? []).slice(0, 6);

  return (
    <div className="mx-auto max-w-6xl space-y-8 px-4 py-8 sm:px-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">{name ? `Welcome back, ${name}` : "Your workspace"}</h1>
          <p className="mt-1 text-sm text-muted-foreground">From messy data to data you can trust: understand it, fix it, check it, use it.</p>
        </div>
        <Link to={START_PATH} className={cn(buttonClasses("default"), "gap-2")}>
          New session <ArrowRight className="h-4 w-4" aria-hidden />
        </Link>
      </div>

      <section aria-labelledby="steps-heading" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <h2 id="steps-heading" className="sr-only">What the app does</h2>
        {[
          { icon: FileSpreadsheet, title: "Understand", text: "A health score you can trace, and every column profiled." },
          { icon: Sparkles, title: "Improve", text: "Suggested fixes, each approved by you before anything changes." },
          { icon: ShieldCheck, title: "Check", text: "Business rules, a data contract for next month's file, privacy." },
          { icon: Target, title: "Use", text: "Clean files, reports, and models checked against held-out rows." },
        ].map(({ icon: Icon, title, text }) => (
          <div key={title} className="rounded-xl border border-border bg-card p-4">
            <Icon className="h-5 w-5 text-primary" aria-hidden />
            <p className="mt-2 text-sm font-medium">{title}</p>
            <p className="mt-0.5 text-xs text-muted-foreground">{text}</p>
          </div>
        ))}
      </section>

      {accounts && <RecipesSection />}

      <section aria-labelledby="recent-heading" className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 id="recent-heading" className="text-base font-semibold">Recent projects</h2>
          {accounts && cards && cards.length > 6 && (
            <Link to="/projects" className="text-sm text-muted-foreground hover:text-foreground">See all {cards.length}</Link>
          )}
        </div>
        {failed && <p role="alert" className="text-sm text-destructive">Your projects could not be loaded.</p>}
        {cards === null && !failed && (
          <div role="status" className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <span className="sr-only">Loading your projects...</span>
            {[0, 1, 2].map((i) => <div key={i} className="h-28 animate-pulse rounded-xl border border-border bg-muted/40" />)}
          </div>
        )}
        {cards && cards.length === 0 && (
          <div className="rounded-xl border border-dashed border-border p-8 text-center">
            <FolderOpen className="mx-auto h-8 w-8 text-muted-foreground" aria-hidden />
            <p className="mt-3 font-medium">Nothing here yet</p>
            <p className="mt-1 text-sm text-muted-foreground">
              Upload a CSV or Excel file to start, or try one of the sample files on the next page.
            </p>
            <Link to={START_PATH} className={cn(buttonClasses("outline", "sm"), "mt-4")}>Start a session</Link>
          </div>
        )}
        {recent.length > 0 && (
          <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {recent.map((card) => (
              <li key={card.id}>
                <Link
                  to={`/review/${card.id}`}
                  className="group block h-full rounded-xl border border-border bg-card p-4 transition-colors hover:border-primary/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
                >
                  <div className="flex items-start justify-between gap-2">
                    <p className="truncate font-medium">{card.title}</p>
                    <span className={cn("shrink-0 rounded-full px-2 py-0.5 text-xs", card.kept ? "bg-primary/10 text-primary" : "bg-muted text-muted-foreground")}>
                      {card.kept ? "Kept" : "Temporary"}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-muted-foreground">{card.detail}</p>
                  {card.target && <p className="mt-2 text-xs">Predicting <span className="font-mono">{card.target}</span></p>}
                  <p className="mt-3 inline-flex items-center gap-1 text-xs text-muted-foreground group-hover:text-foreground">
                    Open <ArrowRight className="h-3 w-3" aria-hidden />
                  </p>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
