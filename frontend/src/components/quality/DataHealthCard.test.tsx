import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import type { HealthReport } from "@/api/client";
import { DataHealthView } from "./DataHealthCard";

const report = (completeness: number, consistency: number | null): HealthReport => ({
  rows: 1218,
  columns: 13,
  score: consistency === null ? completeness : (completeness + consistency) / 2,
  score_formula: "The mean of the dimensions that could be measured, unweighted",
  dimensions: [
    { key: "completeness", label: "Completeness", score: completeness, formula: "Filled cells out of all cells", passing: 98, checked: 100, failing: 2, columns: [{ column: "monthly_spend", failing: 2, checked: 50 }], note: null },
    { key: "uniqueness", label: "Uniqueness", score: 100, formula: "Rows", passing: 10, checked: 10, failing: 0, columns: [], note: null },
    { key: "validity", label: "Validity", score: null, formula: "Values", passing: 0, checked: 0, failing: 0, columns: [], note: "3 column(s) have no single type to check against" },
    { key: "consistency", label: "Consistency", score: consistency, formula: "Text", passing: 1, checked: 2, failing: 1, columns: [{ column: "plan", failing: 1, checked: 2 }], note: null },
  ],
});

describe("DataHealthView", () => {
  it("shows the score with its parts, in words as well as colour", () => {
    render(<main><DataHealthView report={report(98, 50)} /></main>);
    expect(screen.getByRole("heading", { name: "Data health" })).toBeTruthy();
    expect(screen.getByText("74.0%")).toBeTruthy();
    expect(screen.getByText("Not measured")).toBeTruthy(); // validity
    expect(screen.getAllByText("Needs work").length).toBeGreaterThan(0);
  });

  it("opens a dimension onto the columns and counts behind it", async () => {
    render(<main><DataHealthView report={report(98, 50)} /></main>);
    const row = screen.getByRole("button", { name: /Completeness/ });
    expect(row.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(row);
    expect(row.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("monthly_spend")).toBeTruthy();
    expect(screen.getByText(/98 of 100/)).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("after cleaning, shows what it was before", () => {
    render(<main><DataHealthView report={report(100, 100)} before={report(98, 50)} /></main>);
    expect(screen.getByText("74.0%")).toBeTruthy(); // struck-through overall before
    expect(screen.getByText("100%", { selector: "p" })).toBeTruthy();
  });
});
