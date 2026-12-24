import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { axeViolations } from "@/test/axe";
import { AppShell } from "./AppShell";

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AppShell><h1>Page</h1></AppShell>
    </MemoryRouter>
  );
}

describe("AppShell (#164)", () => {
  it("has a skip link, navigation and main landmarks, and no accessibility violations", async () => {
    renderAt("/app");
    expect(screen.getByText("Skip to content").getAttribute("href")).toBe("#main");
    expect(screen.getAllByRole("navigation", { name: "App" }).length).toBeGreaterThan(0);
    expect(screen.getByRole("main")).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("opens the drawer on small screens and closes it with Escape", () => {
    renderAt("/app");
    const toggle = screen.getByRole("button", { name: "Open navigation" });
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(document.getElementById("app-drawer")).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(document.getElementById("app-drawer")).toBeNull();
  });

  it("shows where the open session is in its flow, as steps, not links", () => {
    renderAt("/clean/abc");
    const current = screen.getAllByText("Clean").find((el) => el.closest("li")?.getAttribute("aria-current") === "step");
    expect(current).toBeTruthy();
    expect(screen.queryByRole("link", { name: "Clean" })).toBeNull();
  });
});
