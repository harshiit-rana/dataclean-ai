import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { axeViolations } from "@/test/axe";
import { RecipesSection, SaveRecipe } from "./Recipes";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
afterEach(() => vi.unstubAllGlobals());

describe("Recipes (#168)", () => {
  it("lists recipes with their steps and runs one on a file", async () => {
    vi.stubGlobal("fetch", vi.fn(async (url: string) => {
      if (String(url).endsWith("/run")) {
        return json({ recipe: { id: "r1", name: "Monthly" }, file_name: "march.csv", rows_in: 3, rows_out: 2,
          steps: [{ operation: "fill_median", column: "spend", status: "applied", note: null, dropped_count: 0 }],
          dropped: [{ row: 3, why: "blank plan" }], dropped_count: 1, cleaned_csv: "a\n1\n" });
      }
      return json({ recipes: [{ id: "r1", name: "Monthly", created_at: 0, source: "jan.csv",
        steps: [{ action_id: "a", operation: "fill_median", column: "spend", params: {} }] }] });
    }));
    render(<main><RecipesSection /></main>);
    expect(await screen.findByText("Monthly")).toBeTruthy();
    expect(screen.getByText(/1 step, from jan.csv/)).toBeTruthy();
    const input = screen.getByLabelText("Run the recipe Monthly on a file") as HTMLInputElement;
    fireEvent.change(input, { target: { files: [new File(["x"], "march.csv")] } });
    expect(await screen.findByText(/3 rows in, 2 out/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Download the cleaned file" })).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("shows nothing until there is a recipe", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ recipes: [] })));
    const { container } = render(<RecipesSection />);
    await new Promise((r) => setTimeout(r, 0));
    expect(container.innerHTML).toBe("");
  });

  it("saving says so, or shows the server's reason", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ error: "Recipe", detail: "This session has no applied cleaning steps to save yet.", code: "no_steps" }, 400)));
    render(<main><SaveRecipe sessionId="s" defaultName="Monthly clean" /></main>);
    fireEvent.click(screen.getByRole("button", { name: "Save recipe" }));
    expect((await screen.findByRole("alert")).textContent).toContain("no applied cleaning steps");
  });
});

describe("Deleting a recipe (#168)", () => {
  it("asks once more before deleting, and keeping it changes nothing", async () => {
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) =>
      init?.method === "DELETE"
        ? new Response(JSON.stringify({ deleted: "r1" }), { status: 200, headers: { "Content-Type": "application/json" } })
        : new Response(JSON.stringify({ recipes: [{ id: "r1", name: "Monthly", created_at: 0, source: "", steps: [] }] }), {
            status: 200, headers: { "Content-Type": "application/json" },
          })
    );
    vi.stubGlobal("fetch", fetchMock);
    render(<RecipesSection />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete the recipe Monthly" }));
    fireEvent.click(screen.getByRole("button", { name: "Keep" }));
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Delete the recipe Monthly" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await screen.findByText((_, el) => el?.tagName === "BODY" && !el.textContent?.includes("Monthly"));
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(true);
  });
});
