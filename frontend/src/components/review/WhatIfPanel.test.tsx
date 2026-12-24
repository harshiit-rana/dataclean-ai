import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { axeViolations } from "@/test/axe";
import type { WhatIfReport } from "@/api/client";
import { WhatIfView } from "./WhatIfPanel";

const report: WhatIfReport = {
  column: "spend", issue_type: "missing_values", is_target: false,
  before: { missing: 2, distinct: 8, mean: 43.3, std: 98.1 },
  histogram_edges: [0, 100, 200, 300], histogram_before: [7, 0, 1],
  alternatives: [
    { operation: "fill_median", label: "Fill", trade_off: "Keeps every row.", rows_before: 10, rows_after: 10, rows_dropped: 0, values_changed: 2, after: { missing: 0, distinct: 8, mean: 37.1, std: 87.0 }, histogram_after: [9, 0, 1] },
    { operation: "drop_rows_with_nulls", label: "Drop", trade_off: "Loses the rows.", rows_before: 10, rows_after: 8, rows_dropped: 2, values_changed: 0, after: { missing: 0, distinct: 8, mean: 47.1, std: 101.0 }, histogram_after: [7, 0, 1], answers_kept: { yes: { before: 3, after: 1 }, no: { before: 7, after: 7 } } },
  ],
};

describe("WhatIfView (#165)", () => {
  it("shows each fix side by side, with what it changes and its trade-off", async () => {
    render(<main><WhatIfView report={report} current="fill_median" chosen={null} onChoose={() => {}} /></main>);
    expect(screen.getByText("8 of 10")).toBeTruthy();
    expect(screen.getByText(/Answers lost: yes 2 of 3/)).toBeTruthy();
    expect(screen.getByText("Loses the rows.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Using this fix" }).getAttribute("aria-pressed")).toBe("true");
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("picking another fix reports it, and picking the suggested one again clears the choice", () => {
    const onChoose = vi.fn();
    render(<WhatIfView report={report} current="fill_median" chosen={null} onChoose={onChoose} />);
    fireEvent.click(screen.getByRole("button", { name: "Use this fix" }));
    expect(onChoose).toHaveBeenCalledWith("drop_rows_with_nulls");
    fireEvent.click(screen.getByRole("button", { name: "Using this fix" }));
    expect(onChoose).toHaveBeenLastCalledWith(null);
  });
});
