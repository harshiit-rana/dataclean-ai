import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { axeViolations } from "@/test/axe";
import { LandingPage } from "./LandingPage";

// jsdom has no WebGL; the scene's own fallback is covered by its test.
vi.mock("@/components/landing/HeroScene", () => ({ default: () => null }));

function renderLanding() {
  return render(
    <MemoryRouter>
      <main>
        <LandingPage />
      </main>
    </MemoryRouter>
  );
}

describe("LandingPage (#151)", () => {
  it("leads to a new session, not back to itself", () => {
    renderLanding();
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("From a messy CSV to a model you can defend.");
    expect(screen.getByRole("link", { name: /Clean a CSV/ })).toHaveAttribute("href", "/start");
    expect(screen.getByRole("link", { name: /Start now/ })).toHaveAttribute("href", "/start");
  });

  it("rewrites the sample dates when the example fix is approved, and keeps a reason when it is declined", () => {
    renderLanding();
    expect(screen.getByText("03/14/2024")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Approve/ }));
    expect(screen.getByText("2024-03-14")).toBeInTheDocument();
    expect(screen.queryByText("03/14/2024")).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Reset the example" }));
    fireEvent.click(screen.getByRole("button", { name: /Decline/ }));
    expect(screen.getByLabelText(/kept word for word/)).toBeInTheDocument();
  });

  it("says nothing it has not measured: every result shown is from docs/benchmarks", () => {
    renderLanding();
    for (const value of ["100%", "80 / 81", "On par", "25 s"]) expect(screen.getByText(value)).toBeInTheDocument();
    expect(screen.queryByText(/open.source/i)).not.toBeInTheDocument();
  });

  it("has no automatic accessibility violations", async () => {
    renderLanding();
    expect(await axeViolations(document.body)).toEqual([]);
  });
});
