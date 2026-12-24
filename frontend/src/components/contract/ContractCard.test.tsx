import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import type { ContractReport } from "@/api/client";
import { ContractReportView } from "./ContractCard";

const report: ContractReport = {
  session_id: "s", file_name: "march.csv", passed: false, rows: 1200, reference_rows: 1180, new_columns: ["coupon"],
  counts: { pass: 2, fail: 1, warn: 1, not_checked: 0 },
  lines: [
    { expectation: "present", column: "plan", status: "pass", severity: "fail", detail: "ok", rows: 0, example_rows: [] },
    { expectation: "type", column: "spend", status: "fail", severity: "fail", detail: "3 value(s) are not numbers.", rows: 3, example_rows: [4, 9, 12] },
    { expectation: "allowed", column: "plan", status: "warn", severity: "warn", detail: "2 row(s) hold values the contract never saw: 'enterprise'", rows: 2, example_rows: [7, 8] },
    { expectation: "unique", column: "id", status: "pass", severity: "fail", detail: "Every value is distinct, as before.", rows: 0, example_rows: [] },
  ],
};

describe("ContractReportView", () => {
  it("leads with the verdict in words, lists what failed or changed with rows, and hides what passed", async () => {
    render(<main><ContractReportView report={report} /></main>);
    expect(screen.getByText("Breaks the contract")).toBeTruthy();
    expect(screen.getByText(/New columns the contract does not know: coupon/)).toBeTruthy();
    expect(screen.getByText("Failed")).toBeTruthy();
    expect(screen.getByText("Changed")).toBeTruthy();
    expect(screen.getByText(/Rows 4, 9, 12/)).toBeTruthy();
    expect(screen.queryByText("Every value is distinct, as before.")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show what passed (2)" }));
    expect(screen.getByText("Every value is distinct, as before.")).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });
});
