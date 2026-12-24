import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import { DashboardPage } from "./DashboardPage";

beforeEach(() => localStorage.clear());
afterEach(() => localStorage.clear());

describe("DashboardPage (#164)", () => {
  it("says what to do first when there is nothing yet", async () => {
    render(<MemoryRouter><main><DashboardPage /></main></MemoryRouter>);
    expect(screen.getByRole("heading", { name: "Your workspace" })).toBeTruthy();
    expect(screen.getByRole("link", { name: /New session/ }).getAttribute("href")).toBe("/start");
    expect(await axeViolations(document.body)).toEqual([]);
  });
});
