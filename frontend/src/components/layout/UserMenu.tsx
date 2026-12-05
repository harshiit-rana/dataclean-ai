import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { User } from "@/api/auth";

/** The signed-in user's initial in the header; opens a small menu (#155). A disclosure, not an ARIA menu: plain links
 * and a button, reachable with Tab, closed with Escape or a click elsewhere. */
export function UserMenu({ user, onSignOut }: { user: User; onSignOut: () => Promise<void> }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();
  const initial = (user.name || user.email).trim().charAt(0).toUpperCase() || "?";

  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent ? event.key === "Escape" : !ref.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const item = "block w-full rounded-md px-3 py-2 text-left text-sm hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary";

  return (
    <div ref={ref} className="relative ml-1">
      <button
        type="button"
        aria-expanded={open}
        aria-controls="user-menu"
        aria-label={`Account: ${user.email}`}
        onClick={() => setOpen((o) => !o)}
        className="flex h-8 w-8 items-center justify-center rounded-full bg-primary/15 text-sm font-semibold text-primary ring-offset-background hover:bg-primary/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2"
      >
        {initial}
      </button>
      {open && (
        <div id="user-menu" className="absolute right-0 top-10 z-50 w-56 rounded-xl border border-border bg-card p-1.5 shadow-lg">
          <div className="border-b border-border px-3 pb-2 pt-1.5">
            {user.name && <p className="truncate text-sm font-medium">{user.name}</p>}
            <p className="truncate text-xs text-muted-foreground">{user.email}</p>
          </div>
          <div className="pt-1">
            <Link to="/projects" className={item} onClick={() => setOpen(false)}>Your projects</Link>
            <Link to="/account" className={item} onClick={() => setOpen(false)}>Account</Link>
            <button
              type="button"
              className={item}
              onClick={async () => {
                setOpen(false);
                await onSignOut();
                navigate("/");
              }}
            >
              Sign out
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
