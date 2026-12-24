import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import { CompareCard, CompareReportView } from "./CompareCard";

describe("CompareReportView (#167)", () => {
  it("says what was added, removed and changed, with examples", async () => {
    render(
      <main>
        <CompareReportView report={{
          session_id: "s", file_name: "march.csv", against: "original", rows_old: 12, rows_new: 12,
          columns_added: ["region"], columns_removed: [], key: "id", matched_on: "the key column 'id'",
          only_old: 1, only_new: 1, matched: 11, changed: 1,
          changes_by_column: [{ column: "plan", changed: 1 }], examples: [{ key: "C03", column: "plan", old: "a", new: "b" }],
        }} />
      </main>
    );
    expect(screen.getByText(/1 row added, 1 removed, 1 changed/)).toBeTruthy();
    expect(screen.getByText(/New columns: region/)).toBeTruthy();
    expect(screen.getByText("C03")).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("has labelled controls", async () => {
    render(<main><CompareCard sessionId="s" /></main>);
    expect(screen.getByLabelText(/Key column/)).toBeTruthy();
    expect(screen.getByLabelText("Compare against")).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });
});
