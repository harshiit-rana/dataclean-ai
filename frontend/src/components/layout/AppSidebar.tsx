import { Link, NavLink, matchPath, useLocation } from "react-router-dom";
import { FolderOpen, LayoutDashboard, LogOut, Plus, UserRound } from "lucide-react";
import { Logo } from "@/components/layout/Logo";
import { STEPS } from "@/components/layout/StepIndicator";
import { ThemeToggle } from "@/components/ui/theme-toggle";
import { useOptionalAuth } from "@/lib/auth";
import { DASHBOARD_PATH, START_PATH } from "@/lib/routes";
import { cn } from "@/lib/utils";

/** The app's own navigation (#164): where to go, and where the open project is in its flow. The steps are shown,
 * not linked, for the reason StepIndicator gives: arriving at a step can restart work it does on arrival. */
export function AppSidebar({ onNavigate }: { onNavigate?: () => void }) {
  const { pathname } = useLocation();
  const auth = useOptionalAuth();
  const accounts = Boolean(auth?.config?.accounts_required);
  const session = matchPath("/:step/:sessionId", pathname);
  const current = session ? STEPS.findIndex((s) => s.key === session.params.step) : -1;

  const item = ({ isActive }: { isActive: boolean }) =>
    cn(
      "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
      isActive ? "bg-primary/10 font-medium text-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground"
    );

  return (
    <div className="flex h-full flex-col gap-6 p-4">
      <Link to={DASHBOARD_PATH} onClick={onNavigate} aria-label="DataClean AI, dashboard" className="rounded-md px-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary">
        <Logo />
      </Link>

      <nav aria-label="App" className="flex flex-col gap-1">
        <NavLink to={DASHBOARD_PATH} end className={item} onClick={onNavigate}>
          <LayoutDashboard className="h-4 w-4" aria-hidden /> Dashboard
        </NavLink>
        <NavLink to={START_PATH} className={item} onClick={onNavigate}>
          <Plus className="h-4 w-4" aria-hidden /> New session
        </NavLink>
        <NavLink to={accounts ? "/projects" : `${START_PATH}#projects`} className={item} onClick={onNavigate}>
          <FolderOpen className="h-4 w-4" aria-hidden /> Projects
        </NavLink>
        {accounts && (
          <NavLink to="/account" className={item} onClick={onNavigate}>
            <UserRound className="h-4 w-4" aria-hidden /> Account
          </NavLink>
        )}
      </nav>

      {current >= 0 && (
        <section aria-labelledby="sidebar-project" className="rounded-lg border border-border p-3">
          <h2 id="sidebar-project" className="text-xs font-medium uppercase tracking-wide text-muted-foreground">This session</h2>
          <ol className="mt-2 space-y-1 text-sm">
            {STEPS.map((step, index) => (
              <li key={step.key} aria-current={index === current ? "step" : undefined}
                className={cn("flex items-center gap-2", index === current ? "font-medium text-foreground" : index < current ? "text-foreground" : "text-muted-foreground")}>
                <span aria-hidden className={cn("h-1.5 w-1.5 rounded-full", index === current ? "bg-primary" : index < current ? "bg-foreground/50" : "bg-border")} />
                {step.label}
                {index < current && <span className="sr-only">(done)</span>}
                {index === current && <span className="sr-only">(current step)</span>}
              </li>
            ))}
          </ol>
        </section>
      )}

      <div className="mt-auto flex flex-col gap-3 border-t border-border pt-4">
        {auth?.user && (
          <div className="min-w-0 px-1">
            {auth.user.name && <p className="truncate text-sm font-medium">{auth.user.name}</p>}
            <p className="truncate text-xs text-muted-foreground">{auth.user.email}</p>
          </div>
        )}
        <div className="flex items-center justify-between gap-2">
          <ThemeToggle />
          {auth?.user && (
            <button
              type="button"
              onClick={() => void auth.signOut()}
              className="inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 text-sm text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
            >
              <LogOut className="h-4 w-4" aria-hidden /> Sign out
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
