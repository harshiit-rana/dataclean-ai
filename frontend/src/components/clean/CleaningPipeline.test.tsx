import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import type { ActionLogEntry } from "@/api/client";
import { CleaningPipeline } from "./CleaningPipeline";

const entry = (id: string, operation: string, status: ActionLogEntry["status"], before: Record<string, number>, after: Record<string, number>): ActionLogEntry => ({
  action_id: id, card_id: null, column_name: "monthly_spend", operation, status, rejection_reason: null, failure_reason: null, before_stats: before, after_stats: after,
});

describe("CleaningPipeline", () => {
  it("lists the steps in order with what each changed, from the original file to the cleaned one", async () => {
    render(
      <main>
        <CleaningPipeline
          actions={[
            entry("a", "drop_duplicates", "applied", { row_count: 1218 }, { row_count: 1200 }),
            entry("b", "impute_median", "applied", { row_count: 1200, null_count: 108 }, { row_count: 1200, null_count: 0 }),
            entry("c", "strip_whitespace", "undone", { row_count: 1200 }, { row_count: 1200 }),
            entry("d", "trim", "rejected", { row_count: 1200 }, { row_count: 1200 }),
          ]}
        />
      </main>
    );
    expect(screen.getByText("1,218 rows")).toBeTruthy();
    expect(screen.getByText("−18 rows")).toBeTruthy();
    expect(screen.getByText("−108 missing")).toBeTruthy();
    expect(screen.getByText("Undone")).toBeTruthy();
    expect(screen.getAllByRole("listitem")).toHaveLength(5); // original, 3 that ran, cleaned
    expect(screen.getByText(/2 steps applied/)).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("shows nothing when no step ran", () => {
    const { container } = render(<CleaningPipeline actions={[]} />);
    expect(container.innerHTML).toBe("");
  });
});
