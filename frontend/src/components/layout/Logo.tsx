import { cn } from "@/lib/utils";

/** The mark: scattered cells on the left settling into an ordered column on the right -- messy data made tidy. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("h-7 w-7", className)} aria-hidden focusable="false">
      <rect width="32" height="32" rx="8" className="fill-foreground" />
      <rect x="6.5" y="9" width="4" height="4" rx="1" className="fill-background" opacity="0.45" transform="rotate(-14 8.5 11)" />
      <rect x="8" y="18" width="4" height="4" rx="1" className="fill-background" opacity="0.6" transform="rotate(12 10 20)" />
      <rect x="14" y="7" width="4" height="4" rx="1" className="fill-background" opacity="0.75" />
      <rect x="14" y="14" width="4" height="4" rx="1" className="fill-background" opacity="0.85" />
      <rect x="21.5" y="7" width="4" height="4" rx="1" className="fill-primary" />
      <rect x="21.5" y="14" width="4" height="4" rx="1" className="fill-primary" />
      <rect x="21.5" y="21" width="4" height="4" rx="1" className="fill-primary" />
    </svg>
  );
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <LogoMark />
      <span className="text-[15px] font-semibold tracking-tight">DataClean AI</span>
    </span>
  );
}
