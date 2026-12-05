import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { axeViolations } from "@/test/axe";
import { UserMenu } from "@/components/layout/UserMenu";
import { ProjectsPage } from "./ProjectsPage";

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

const PROJECT = {
  session_id: "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed",
  file_name: "churn.csv",
  row_count: 1200,
  column_count: 9,
  kept: true,
  name: "Churn model",
  created_at: 1_765_000_000,
  target_column: "churned",
};

afterEach(() => vi.unstubAllGlobals());

describe("ProjectsPage", () => {
  it("lists the account's projects from the server, with a way into each", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ projects: [PROJECT] })));
    render(<MemoryRouter><main><ProjectsPage /></main></MemoryRouter>);
    const open = await screen.findByRole("link", { name: "Open Churn model" });
    expect(open.getAttribute("href")).toBe(`/review/${PROJECT.session_id}`);
    expect(screen.getByText(/1,200 rows/)).toBeTruthy();
    expect(await axeViolations(document.body)).toEqual([]);
  });

  it("says when there are none", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => json({ projects: [] })));
    render(<MemoryRouter><main><ProjectsPage /></main></MemoryRouter>);
    expect(await screen.findByText("No projects yet")).toBeTruthy();
  });

  it("checks a claimed id is a project id before sending it", async () => {
    const fetchMock = vi.fn(async (_url: string) => json({ projects: [] }));
    vi.stubGlobal("fetch", fetchMock);
    render(<MemoryRouter><main><ProjectsPage /></main></MemoryRouter>);
    await screen.findByText("No projects yet");
    fireEvent.change(screen.getByLabelText("Project id"), { target: { value: "../../etc" } });
    fireEvent.change(screen.getByLabelText("Project key"), { target: { value: "k" } });
    fireEvent.click(screen.getByRole("button", { name: "Add to my projects" }));
    expect((await screen.findByRole("alert")).textContent).toContain("looks like");
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes("/claim"))).toBe(false);
  });
});

describe("UserMenu", () => {
  it("opens with the user's email and links, closes on Escape, and signs out", async () => {
    const signOut = vi.fn(async () => undefined);
    render(
      <MemoryRouter>
        <header>
          <UserMenu user={{ id: "u", email: "ana@example.test", name: "Ana", created_at: 0, email_verified: true }} onSignOut={signOut} />
        </header>
      </MemoryRouter>
    );
    const button = screen.getByRole("button", { name: "Account: ana@example.test" });
    expect(button.textContent).toBe("A");
    fireEvent.click(button);
    expect(button.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByRole("link", { name: "Account" })).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("link", { name: "Account" })).toBeNull();
    fireEvent.click(button);
    fireEvent.click(screen.getByRole("button", { name: "Sign out" }));
    await waitFor(() => expect(signOut).toHaveBeenCalledOnce());
  });
});
