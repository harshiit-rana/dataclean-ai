import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import { PrivacyView } from "./PrivacyPanel";

const base = {
  session_id: "s",
  provider: "anthropic",
  sent_to_provider: ["the file name and its column names"],
  never_sent: ["the file itself or its rows"],
};

describe("PrivacyView", () => {
  it("names the personal columns and says they are masked", async () => {
    render(
      <main>
        <PrivacyView
          data={{ ...base, masking: true, sensitive_columns: [{ column: "email", kind: "email", label: "Email addresses", basis: "values", share: 1, example: "a**@e******.com" }] }}
        />
      </main>
    );
    expect(screen.getByText("Privacy: 1 column looks personal")).toBeTruthy();
    expect(screen.getByText(/masked before anything is sent to Anthropic/)).toBeTruthy();
    expect(screen.getByText("a**@e******.com")).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("says plainly when masking is off", () => {
    render(<PrivacyView data={{ ...base, masking: false, sensitive_columns: [{ column: "first_name", kind: "name", label: "Person names", basis: "header", share: null, example: "A**" }] }} />);
    expect(screen.getByText(/Masking is off on this server/)).toBeTruthy();
  });

  it("never calls a file safe", () => {
    render(<PrivacyView data={{ ...base, masking: true, sensitive_columns: [] }} />);
    expect(screen.getByText("Privacy: no column matched the personal-data checks")).toBeTruthy();
    expect(screen.queryByText(/safe/i)).toBeNull();
  });
});
