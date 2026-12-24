import { Suspense, lazy, type ReactNode } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  Braces,
  CheckCircle2,
  FileSpreadsheet,
  Gauge,
  ListChecks,
  ServerCog,
  ShieldCheck,
  Sparkles,
  Target,
} from "lucide-react";
import { buttonClasses } from "@/components/ui/button";
import { DemoCard } from "@/components/landing/DemoCard";
import { useReveal } from "@/components/landing/useReveal";
import { START_PATH } from "@/lib/routes";
import { cn } from "@/lib/utils";

// The 3D scene pulls in three.js; only this page loads it, in its own chunk, after the page has painted (#152).
const HeroScene = lazy(() => import("@/components/landing/HeroScene"));

/** The landing page (#151). It says what the tool does mostly by showing it: a working suggestion card, small
 * pieces of the real interface, and numbers measured in docs/benchmarks. Nothing here is invented. */
export function LandingPage() {
  return (
    <div className="overflow-x-clip">
      <Hero />
      <Section id="demo" eyebrow="Try it" title="Every fix is a card. You decide.">
        <DemoCard />
      </Section>
      <HowItWorks />
      <Features />
      <Results />
      <ClosingCall />
    </div>
  );
}

function Hero() {
  return (
    <section className="relative">
      <div aria-hidden className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(60%_50%_at_70%_30%,hsl(var(--primary)/0.10),transparent_70%)]" />
      <div className="mx-auto grid max-w-6xl items-center gap-10 px-4 pb-16 pt-16 sm:px-6 md:pt-24 lg:grid-cols-[1.1fr_1fr]">
        <div className="animate-fade-up">
          <p className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1 text-xs text-muted-foreground shadow-soft">
            <span className="h-1.5 w-1.5 rounded-full bg-primary" aria-hidden /> Version 1.0 · runs on your own server
          </p>
          <h1 className="mt-6 text-4xl font-semibold leading-[1.08] tracking-tight sm:text-5xl lg:text-6xl">
            From a messy CSV to a model you can defend.
          </h1>
          <p className="mt-5 max-w-xl text-lg text-muted-foreground">
            DataClean AI finds what's wrong with your data, proposes each fix, and changes only what you approve.
            Then it tells you honestly whether a model is worth trusting.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link to={START_PATH} className={cn(buttonClasses("default", "lg"), "rounded-full")}>
              Clean a CSV <ArrowRight className="h-4 w-4" aria-hidden />
            </Link>
            <a href="#how" className={cn(buttonClasses("outline", "lg"), "rounded-full")}>
              See how it works
            </a>
          </div>
        </div>
        <div className="relative aspect-square w-full max-w-[560px] justify-self-center lg:justify-self-end">
          <Suspense fallback={<SceneFallback />}>
            <HeroScene fallback={<SceneFallback />} />
          </Suspense>
        </div>
      </div>
    </section>
  );
}

/** Shown while the 3D scene loads, and instead of it where WebGL is missing. */
export function SceneFallback() {
  return (
    <div aria-hidden className="absolute inset-0 grid place-items-center">
      <div className="grid grid-cols-6 gap-2 opacity-80 [transform:perspective(900px)_rotateX(52deg)_rotateZ(-38deg)]">
        {Array.from({ length: 36 }, (_, index) => (
          <span
            key={index}
            className={cn("h-7 w-7 rounded-md sm:h-9 sm:w-9", index % 7 === 3 ? "bg-amber-500/70" : index % 5 === 0 ? "bg-primary" : "bg-foreground/10")}
          />
        ))}
      </div>
    </div>
  );
}

function Section({
  id,
  eyebrow,
  title,
  children,
  className,
}: {
  id: string;
  eyebrow: string;
  title: string;
  children: ReactNode;
  className?: string;
}) {
  const { ref, shown } = useReveal<HTMLElement>();
  return (
    <section
      id={id}
      ref={ref}
      aria-labelledby={`${id}-title`}
      className={cn("mx-auto max-w-6xl scroll-mt-24 px-4 py-16 sm:px-6 md:py-24", className)}
    >
      <div className={cn("transition-[opacity,transform] duration-700 motion-reduce:transition-none", shown ? "translate-y-0 opacity-100" : "translate-y-4 opacity-0")}>
        <p className="text-sm font-medium text-primary">{eyebrow}</p>
        <h2 id={`${id}-title`} className="mt-2 max-w-2xl text-3xl font-semibold tracking-tight sm:text-4xl">
          {title}
        </h2>
        <div className="mt-10">{children}</div>
      </div>
    </section>
  );
}

const STEPS = [
  { icon: FileSpreadsheet, title: "Upload", text: "Drop a CSV and say what it's for." },
  { icon: ListChecks, title: "Review", text: "Problems ranked against your goal." },
  { icon: CheckCircle2, title: "Approve", text: "Accept or decline each fix." },
  { icon: Gauge, title: "Model & export", text: "Train, check, and take it with you." },
];

function HowItWorks() {
  return (
    <Section id="how" eyebrow="How it works" title="Four steps, nothing hidden.">
      <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {STEPS.map((step, index) => (
          <li key={step.title} className="group relative rounded-xl border border-border bg-card p-5 shadow-soft transition-shadow hover:shadow-lift">
            <div className="flex items-center justify-between">
              <span className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary">
                <step.icon className="h-5 w-5" aria-hidden />
              </span>
              <span className="text-sm tabular-nums text-muted-foreground" aria-hidden>
                0{index + 1}
              </span>
            </div>
            <h3 className="mt-5 font-semibold">{step.title}</h3>
            <p className="mt-1 text-sm text-muted-foreground">{step.text}</p>
          </li>
        ))}
      </ol>
    </Section>
  );
}

function Tile({ icon: Icon, title, text, children, className }: {
  icon: typeof Sparkles;
  title: string;
  text: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <li className={cn("flex flex-col overflow-hidden rounded-xl border border-border bg-card shadow-soft", className)}>
      <div className="flex-1 border-b border-border bg-surface p-5">{children}</div>
      <div className="p-5">
        <h3 className="flex items-center gap-2 font-semibold">
          <Icon className="h-4 w-4 text-primary" aria-hidden /> {title}
        </h3>
        <p className="mt-1 text-sm text-muted-foreground">{text}</p>
      </div>
    </li>
  );
}

const ISSUES = [
  { label: "Missing values", count: 214, level: "high" },
  { label: "Duplicate rows", count: 38, level: "high" },
  { label: "Mixed date formats", count: 312, level: "medium" },
  { label: "Outliers", count: 9, level: "low" },
] as const;

const LEVEL = {
  high: "bg-red-500/15 text-red-700 dark:text-red-300",
  medium: "bg-amber-500/15 text-amber-800 dark:text-amber-300",
  low: "bg-sky-500/15 text-sky-800 dark:text-sky-300",
};

function Features() {
  return (
    <Section id="features" eyebrow="Features" title="Built to say no when it should.">
      <ul className="grid gap-4 md:grid-cols-6">
        <Tile icon={Sparkles} title="Finds what's wrong" text="Profiles every column and ranks problems by your goal." className="md:col-span-3">
          <ul className="space-y-2">
            {ISSUES.map((issue) => (
              <li key={issue.label} className="flex items-center justify-between rounded-lg bg-card px-3 py-2 text-sm shadow-soft">
                <span>{issue.label}</span>
                <span className={cn("rounded-full px-2 py-0.5 text-xs font-medium tabular-nums", LEVEL[issue.level])}>
                  {issue.count}
                </span>
              </li>
            ))}
          </ul>
        </Tile>

        <Tile icon={Target} title="Cleans toward your target" text="Name the column to predict and it hunts for leaks." className="md:col-span-3">
          <div className="space-y-2 text-sm">
            <div className="rounded-lg border border-destructive/40 bg-destructive/5 px-3 py-2.5">
              <p className="font-medium text-destructive">Gives away the answer</p>
              <p className="mt-0.5 text-muted-foreground">
                <code className="font-mono text-[13px] text-foreground">cancel_reason</code> is only filled in for customers who churned.
              </p>
            </div>
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/5 px-3 py-2.5">
              <p className="font-medium">Same customer on both sides</p>
              <p className="mt-0.5 text-muted-foreground">144 customers span many rows. Keep them together when splitting.</p>
            </div>
          </div>
        </Tile>

        <Tile icon={ShieldCheck} title="Honest scores" text="Sealed test data, repeated checks, plain verdicts." className="md:col-span-2">
          <div className="text-sm">
            <p className="text-xs text-muted-foreground">AUC on held-out rows</p>
            <p className="mt-1 text-3xl font-semibold tabular-nums">0.81</p>
            <div className="relative mt-3 h-2 rounded-full bg-muted" aria-hidden>
              <span className="absolute inset-y-0 left-[58%] right-[12%] rounded-full bg-primary/40" />
              <span className="absolute inset-y-[-3px] left-[72%] w-1 rounded-full bg-primary" />
            </div>
            <p className="mt-2 text-xs text-muted-foreground">Likely between 0.76 and 0.86</p>
          </div>
        </Tile>

        <Tile icon={Braces} title="Reproducible" text="Every run exports a script that rebuilds it." className="md:col-span-2">
          <pre className="overflow-x-auto rounded-lg bg-zinc-950 p-3 font-mono text-[12px] leading-relaxed text-zinc-100 ring-1 ring-white/10">
            <code>{"$ python predict.py new.csv\n✓ 1,200 rows scored\n✓ drift check: no shift"}</code>
          </pre>
        </Tile>

        <Tile icon={ServerCog} title="Stays on your server" text="Your rows never go to the AI provider." className="md:col-span-2">
          <ul className="space-y-1.5 text-sm">
            <li className="flex items-center gap-2"><Check /> Column names and summaries</li>
            <li className="flex items-center gap-2"><Check /> Your goal and the fixes</li>
            <li className="flex items-center gap-2 text-muted-foreground"><Cross /> The file or its rows</li>
          </ul>
        </Tile>
      </ul>
      <p className="mt-4 text-xs text-muted-foreground">Interface examples above use sample data.</p>
    </Section>
  );
}

function Check() {
  return <CheckCircle2 className="h-4 w-4 shrink-0 text-primary" aria-label="Sent:" />;
}

function Cross() {
  return (
    <span className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full border border-border text-[10px]" aria-label="Never sent:">
      ✕
    </span>
  );
}

const RESULTS = [
  { value: "100%", label: "of planted data problems found", note: "6 datasets, 3 seeds; 98% of flags were real" },
  { value: "80 / 81", label: "corrupted columns named", note: "when a messy file reaches a trained model" },
  { value: "On par", label: "with a tuned random forest", note: "accuracy on 24 public benchmark tasks; FLAML leads by a little" },
  { value: "25 s", label: "typical training run", note: "median across the benchmark tasks" },
];

function Results() {
  return (
    <Section id="results" eyebrow="Measured" title="Numbers, including the unflattering ones.">
      <dl className="grid gap-px overflow-hidden rounded-xl border border-border bg-border sm:grid-cols-2 lg:grid-cols-4">
        {RESULTS.map((result) => (
          <div key={result.label} className="flex flex-col bg-card p-6">
            <dt className="order-2 mt-2 text-sm font-medium">{result.label}</dt>
            <dd className="order-1 text-3xl font-semibold tracking-tight tabular-nums">{result.value}</dd>
            <dd className="order-3 mt-1 text-xs text-muted-foreground">{result.note}</dd>
          </div>
        ))}
      </dl>
    </Section>
  );
}

function ClosingCall() {
  return (
    <section className="mx-auto max-w-6xl px-4 sm:px-6" aria-labelledby="cta-title">
      <div className="relative overflow-hidden rounded-2xl bg-zinc-950 px-6 py-14 text-center text-white ring-1 ring-white/10 sm:px-12">
        <div aria-hidden className="pointer-events-none absolute inset-0 bg-[radial-gradient(50%_80%_at_50%_0%,hsl(var(--primary)/0.35),transparent_70%)]" />
        <h2 id="cta-title" className="relative text-3xl font-semibold tracking-tight sm:text-4xl">
          Bring a messy CSV.
        </h2>
        <p className="relative mx-auto mt-3 max-w-md text-zinc-300">
          See what's wrong with it, and fix only what you agree with.
        </p>
        <Link
          to={START_PATH}
          className="relative mt-8 inline-flex h-12 items-center gap-2 rounded-full bg-white px-6 text-[15px] font-medium text-zinc-950 transition-transform hover:-translate-y-0.5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-zinc-950"
        >
          Start now <ArrowRight className="h-4 w-4" aria-hidden />
        </Link>
      </div>
    </section>
  );
}
