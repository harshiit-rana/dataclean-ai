import { Link } from "react-router-dom";
import { LogoMark } from "@/components/layout/Logo";
import { START_PATH } from "@/lib/routes";

/** Version from package.json, set at build time (vite.config.ts). */
const VERSION = import.meta.env.VITE_APP_VERSION ?? "";

export function SiteFooter() {
  return (
    <footer className="mt-24 border-t border-border">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-8 text-sm text-muted-foreground sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div className="flex items-center gap-3">
          <LogoMark className="h-5 w-5" />
          <span>
            DataClean AI{VERSION && <span className="ml-1.5 tabular-nums">v{VERSION}</span>}
          </span>
        </div>
        <p>Runs on your own server. Nothing changes without your approval.</p>
        <nav aria-label="Footer">
          <ul className="flex gap-4">
            <li>
              <Link to="/" className="hover:text-foreground">Home</Link>
            </li>
            <li>
              <Link to={START_PATH} className="hover:text-foreground">Open the app</Link>
            </li>
          </ul>
        </nav>
      </div>
    </footer>
  );
}
