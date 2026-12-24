import { Link, useLocation } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import { buttonClasses } from "@/components/ui/button";
import { ThemeToggle } from "@/components/ui/theme-toggle";
import { Logo } from "@/components/layout/Logo";
import { DASHBOARD_PATH, START_PATH } from "@/lib/routes";
import { cn } from "@/lib/utils";
import { useOptionalAuth } from "@/lib/auth";
import { UserMenu } from "@/components/layout/UserMenu";

const LANDING_LINKS = [
  { href: "#how", label: "How it works" },
  { href: "#features", label: "Features" },
  { href: "#results", label: "Results" },
];

/** The bar on every page (#150): the name, the landing page's sections or the way back to a new session, the theme. */
export function SiteHeader() {
  const { pathname } = useLocation();
  const onLanding = pathname === "/";
  const auth = useOptionalAuth();
  const accounts = Boolean(auth?.config?.accounts_required);
  const signedIn = auth?.status === "signed-in";
  const projectsHref = accounts ? "/projects" : `${START_PATH}#projects`;

  return (
    <div className="border-b border-border/70 bg-background/75 backdrop-blur-xl supports-[backdrop-filter]:bg-background/60">
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <Link to="/" className="rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary" aria-label="DataClean AI, home">
          <Logo />
        </Link>

        <nav aria-label="Site" className="flex items-center gap-1 sm:gap-2">
          {onLanding ? (
            <ul className="hidden items-center gap-1 md:flex">
              {LANDING_LINKS.map((link) => (
                <li key={link.href}>
                  <a
                    href={link.href}
                    className="rounded-md px-3 py-2 text-sm text-muted-foreground transition-colors hover:text-foreground"
                  >
                    {link.label}
                  </a>
                </li>
              ))}
            </ul>
          ) : (
            <Link
              to={projectsHref}
              className="hidden rounded-md px-3 py-2 text-sm text-muted-foreground transition-colors hover:text-foreground sm:inline-block"
            >
              Projects
            </Link>
          )}
          <ThemeToggle />
          {accounts && !signedIn && auth?.status === "signed-out" && (
            <Link to="/login" className="rounded-md px-3 py-2 text-sm text-muted-foreground transition-colors hover:text-foreground">
              Sign in
            </Link>
          )}
          <Link
            to={signedIn ? DASHBOARD_PATH : START_PATH}
            className={cn(buttonClasses("default", "sm"), "ml-1 rounded-full px-4")}
          >
            {onLanding ? "Open the app" : "New session"}
            <ArrowRight className="h-3.5 w-3.5" aria-hidden />
          </Link>
          {accounts && signedIn && auth?.user && <UserMenu user={auth.user} onSignOut={auth.signOut} />}
        </nav>
      </div>
    </div>
  );
}
