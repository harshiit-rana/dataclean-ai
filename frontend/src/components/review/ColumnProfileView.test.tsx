import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import { ColumnProfileBody } from "./ColumnProfileView";

const profile = {
  column: "monthly_spend", dtype: "float64", meaning: "number", meaning_label: "Numbers", meaning_basis: "nine in ten values are numbers",
  rows: 100, filled: 90, missing: 10, distinct: 80,
  top_values: [{ value: "12.5", count: 9 }, { value: "30", count: 4 }], other_values: 77,
  numbers: { min: 1, p25: 10, median: 20, p75: 40, max: 250, mean: 27.3, std: 12 },
  histogram: [{ from: 1, to: 50, count: 80 }, { from: 50, to: 250, count: 10 }],
  gaps_by_position: [{ from_row: 1, to_row: 50, missing: 0, rows: 50 }, { from_row: 51, to_row: 100, missing: 10, rows: 50 }],
  gaps_clustered: true,
};

describe("ColumnProfileBody", () => {
  it("shows the meaning as a guess, the spread, values and clustered gaps", async () => {
    render(<main><ColumnProfileBody profile={profile} /></main>);
    expect(screen.getByText("Numbers")).toBeTruthy();
    expect(screen.getByText(/a guess, not a rule/)).toBeTruthy();
    expect(screen.getByText("250")).toBeTruthy();
    expect(screen.getByText('"12.5"')).toBeTruthy();
    expect(screen.getByText(/missing values sit together/)).toBeTruthy();
    expect(screen.getByRole("table", { name: "Values by range" })).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });
});
