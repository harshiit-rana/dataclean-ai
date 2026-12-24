import { useEffect, useState } from "react";
import { BookMarked, Trash2 } from "lucide-react";
import { deleteRecipe, listRecipes, runRecipe, saveRecipe, type Recipe, type RecipeRun } from "@/api/auth";
import { ApiError } from "@/api/client";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { OPERATION_LABELS } from "@/lib/operations";

/** Cleaning recipes (#168): a session's steps saved by name, run on any new file from the dashboard. */

const message = (err: unknown) => (err instanceof ApiError ? err.detail : "That didn't work. Try again.");

function downloadCsv(text: string, name: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

/** On the export page: save this session's applied steps as a recipe. */
export function SaveRecipe({ sessionId, defaultName }: { sessionId: string; defaultName: string }) {
  const [name, setName] = useState(defaultName);
  const [saved, setSaved] = useState<Recipe | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const save = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      setSaved(await saveRecipe(sessionId, name.trim()));
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">Save as a recipe</CardTitle>
        <p className="text-sm text-muted-foreground">Keep these cleaning steps, with the values they learned, to run on next month's file from your dashboard.</p>
      </CardHeader>
      <CardContent>
        {saved ? (
          <p role="status" className="text-sm">Saved “{saved.name}” with {saved.steps.length} step{saved.steps.length === 1 ? "" : "s"}. Run it from your dashboard.</p>
        ) : (
          <form onSubmit={save} className="flex flex-wrap items-end gap-3">
            <div className="space-y-1.5">
              <Label htmlFor="recipe-name">Recipe name</Label>
              <Input id="recipe-name" name="recipe-name" autoComplete="off" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} className="w-64" />
            </div>
            <Button type="submit" variant="outline" disabled={busy || !name.trim()}>{busy ? "Saving…" : "Save recipe"}</Button>
          </form>
        )}
        {error && <p role="alert" className="mt-2 text-sm text-destructive">{error}</p>}
      </CardContent>
    </Card>
  );
}

function RunResult({ run }: { run: RecipeRun }) {
  return (
    <div className="mt-3 space-y-2 rounded-md border border-border bg-muted/20 p-3 text-sm" role="status">
      <p>
        <strong>{run.file_name}</strong>: {run.rows_in.toLocaleString()} rows in, {run.rows_out.toLocaleString()} out
        {run.dropped_count > 0 && ` (${run.dropped_count.toLocaleString()} dropped by its steps)`}.
      </p>
      <ul className="text-xs text-muted-foreground">
        {run.steps.map((s, i) => (
          <li key={i}>
            {s.status === "applied" ? "Applied" : s.status === "skipped" ? "Skipped" : "Failed"}: {OPERATION_LABELS[s.operation] ?? s.operation}
            {s.column ? ` · ${s.column}` : ""}{s.note ? `: ${s.note}` : ""}
          </li>
        ))}
      </ul>
      <Button size="sm" onClick={() => downloadCsv(run.cleaned_csv, `cleaned-${run.file_name.replace(/\.[^.]+$/, "")}.csv`)}>
        Download the cleaned file
      </Button>
    </div>
  );
}

/** On the dashboard: the user's recipes, each runnable on a file. */
export function RecipesSection() {
  const [recipes, setRecipes] = useState<Recipe[] | null>(null);
  const [runs, setRuns] = useState<Record<string, RecipeRun>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Deleting asks once more, on the card itself: a recipe holds learned values that cannot be rebuilt without its session.
  const [confirming, setConfirming] = useState<string | null>(null);

  useEffect(() => {
    listRecipes().then(setRecipes, () => setRecipes([]));
  }, []);

  if (recipes === null || recipes.length === 0) return null;

  const run = async (recipe: Recipe, file: File) => {
    setBusy(recipe.id);
    setError(null);
    try {
      const result = await runRecipe(recipe.id, file);
      setRuns((all) => ({ ...all, [recipe.id]: result }));
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(null);
    }
  };

  const remove = async (recipe: Recipe) => {
    setError(null);
    try {
      await deleteRecipe(recipe.id);
      setRecipes((all) => (all ?? []).filter((r) => r.id !== recipe.id));
    } catch (err) {
      setError(message(err));
    }
  };

  return (
    <section aria-labelledby="recipes-heading" className="space-y-3">
      <h2 id="recipes-heading" className="text-base font-semibold">Cleaning recipes</h2>
      {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      <ul className="grid gap-3 sm:grid-cols-2">
        {recipes.map((recipe) => (
          <li key={recipe.id} className="rounded-xl border border-border bg-card p-4">
            <div className="flex items-start justify-between gap-2">
              <p className="flex items-center gap-2 font-medium"><BookMarked className="h-4 w-4 text-primary" aria-hidden /> {recipe.name}</p>
              {confirming === recipe.id ? (
                <span className="flex items-center gap-1">
                  <Button size="sm" variant="destructive" onClick={() => { setConfirming(null); void remove(recipe); }}>Delete</Button>
                  <Button size="sm" variant="ghost" onClick={() => setConfirming(null)}>Keep</Button>
                </span>
              ) : (
                <button type="button" onClick={() => setConfirming(recipe.id)} aria-label={`Delete the recipe ${recipe.name}`}
                  className="rounded p-1 text-muted-foreground hover:text-destructive focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary">
                  <Trash2 className="h-4 w-4" aria-hidden />
                </button>
              )}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              {recipe.steps.length} step{recipe.steps.length === 1 ? "" : "s"}{recipe.source ? `, from ${recipe.source}` : ""}:{" "}
              {recipe.steps.slice(0, 3).map((s) => OPERATION_LABELS[s.operation] ?? s.operation).join(", ")}
              {recipe.steps.length > 3 ? ", ..." : ""}
            </p>
            <label className="mt-3 inline-flex cursor-pointer items-center rounded-md border border-border px-3 py-1.5 text-sm font-medium hover:bg-muted focus-within:ring-2 focus-within:ring-primary">
              {busy === recipe.id ? "Cleaning…" : "Run on a file"}
              <input type="file" accept=".csv,.xlsx" className="sr-only" disabled={busy !== null}
                aria-label={`Run the recipe ${recipe.name} on a file`}
                onChange={(e) => { const f = e.target.files?.[0]; if (f) void run(recipe, f); e.target.value = ""; }} />
            </label>
            {runs[recipe.id] && <RunResult run={runs[recipe.id]} />}
          </li>
        ))}
      </ul>
    </section>
  );
}
