import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { axeViolations } from "@/test/axe";
import { AuthProvider, RequireAuth, safeNext } from "@/lib/auth";
import { LoginPage } from "./LoginPage";
import { RegisterPage } from "./RegisterPage";
import { ResetPasswordPage, VerifyEmailPage } from "./PasswordPages";

const CONFIG = { accounts_required: true, allow_registration: true, email_enabled: true, min_password_length: 10 };
const USER = { id: "u1", email: "ana@example.test", name: "Ana", created_at: 0, email_verified: false };

type Handler = (url: string, init: RequestInit) => Response | undefined;

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/** A fake API: config and /me answered by default, anything else by `handler`. Records every call. */
function mockApi(signedIn: boolean, handler: Handler = () => undefined) {
  const calls: { url: string; init: RequestInit }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit = {}) => {
      calls.push({ url, init });
      const handled = handler(url, init);
      if (handled) return handled;
      if (url.endsWith("/api/auth/config")) return json(CONFIG);
      if (url.endsWith("/api/auth/me")) return signedIn ? json({ user: USER }) : json({ error: "x", detail: "x" }, 401);
      return json({ error: "Not found", detail: "Not found" }, 404);
    })
  );
  return calls;
}

function Where() {
  const location = useLocation();
  return <p data-testid="where">{location.pathname + location.search}</p>;
}

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AuthProvider>
        <main>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route path="/reset-password" element={<ResetPasswordPage />} />
          <Route path="/verify-email" element={<VerifyEmailPage />} />
          <Route path="/start" element={<RequireAuth><p>the tool</p></RequireAuth>} />
          <Route path="/review/:id" element={<RequireAuth><p>review</p></RequireAuth>} />
        </Routes>
        <Where />
        </main>
      </AuthProvider>
    </MemoryRouter>
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("safeNext", () => {
  it.each([
    ["/review/abc", "/review/abc"],
    ["//evil.example", "/start"],
    ["/\\evil.example", "/start"],
    ["https://evil.example", "/start"],
    ["javascript:alert(1)", "/start"],
    [null, "/start"],
  ])("%s -> %s", (input, expected) => {
    expect(safeNext(input)).toBe(expected);
  });
});

describe("the sign-in guard", () => {
  it("sends a signed-out visitor to sign in and remembers where they were going", async () => {
    mockApi(false);
    renderAt("/review/abc?x=1");
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/login?next=%2Freview%2Fabc%3Fx%3D1"));
    expect(screen.queryByText("review")).toBeNull();
  });

  it("lets a signed-in user through", async () => {
    mockApi(true);
    renderAt("/start");
    expect(await screen.findByText("the tool")).toBeTruthy();
  });

  it("lets everyone through when the server does not use accounts", async () => {
    mockApi(false, (url) => (url.endsWith("/api/auth/config") ? json({ ...CONFIG, accounts_required: false }) : undefined));
    renderAt("/start");
    expect(await screen.findByText("the tool")).toBeTruthy();
  });
});

describe("signing in", () => {
  it("sends the header the server requires and the cookie, then goes where the visitor was going", async () => {
    const calls = mockApi(false, (url) => (url.endsWith("/api/auth/login") ? json({ user: USER }) : undefined));
    renderAt("/login?next=%2Freview%2Fabc");
    fireEvent.change(await screen.findByLabelText("Email"), { target: { value: "ana@example.test" } });
    fireEvent.change(screen.getByLabelText(/^Password/), { target: { value: "correct horse battery" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/review/abc"));
    const login = calls.find((c) => c.url.endsWith("/api/auth/login"))!;
    expect(login.init.credentials).toBe("include");
    expect((login.init.headers as Record<string, string>)["X-Requested-With"]).toBe("dataclean");
  });

  it("never follows a next that leaves the site", async () => {
    mockApi(false, (url) => (url.endsWith("/api/auth/login") ? json({ user: USER }) : undefined));
    renderAt("/login?next=%2F%2Fevil.example");
    fireEvent.change(await screen.findByLabelText("Email"), { target: { value: "ana@example.test" } });
    fireEvent.change(screen.getByLabelText(/^Password/), { target: { value: "correct horse battery" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(screen.getByTestId("where").textContent).toBe("/start"));
  });

  it("shows the server's message when the password is wrong", async () => {
    mockApi(false, (url) =>
      url.endsWith("/api/auth/login") ? json({ error: "x", detail: "Wrong email or password." }, 401) : undefined
    );
    renderAt("/login");
    fireEvent.change(await screen.findByLabelText("Email"), { target: { value: "ana@example.test" } });
    fireEvent.change(screen.getByLabelText(/^Password/), { target: { value: "nope nope nope" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Wrong email or password.");
  });

  it("has no accessibility violations", async () => {
    mockApi(false);
    renderAt("/login");
    await screen.findByLabelText("Email");
    expect(await axeViolations(document.body)).toEqual([]);
  });
});

describe("signing up", () => {
  it("refuses a short password before asking the server", async () => {
    const calls = mockApi(false);
    renderAt("/register");
    fireEvent.change(await screen.findByLabelText("Email"), { target: { value: "ana@example.test" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "short" } });
    fireEvent.submit(screen.getByRole("button", { name: "Create account" }).closest("form")!);
    expect((await screen.findByRole("alert")).textContent).toContain("at least 10");
    expect(calls.some((c) => c.url.endsWith("/api/auth/register"))).toBe(false);
  });

  it("says so when sign-up is closed", async () => {
    mockApi(false, (url) => (url.endsWith("/api/auth/config") ? json({ ...CONFIG, allow_registration: false }) : undefined));
    renderAt("/register");
    expect(await screen.findByRole("heading", { name: "Sign-up is closed" })).toBeTruthy();
  });

  it("has no accessibility violations", async () => {
    mockApi(false);
    renderAt("/register");
    await screen.findByLabelText("Email");
    expect(await axeViolations(document.body)).toEqual([]);
  });
});

describe("links from email", () => {
  beforeEach(() => window.history.replaceState(null, "", "/"));

  it("takes the token out of the address bar and uses it once", async () => {
    window.history.replaceState(null, "", "/verify-email?token=secret-token");
    const calls = mockApi(true, (url) => (url.endsWith("/api/auth/verify") ? json({ verified: true }) : undefined));
    await act(async () => {
      renderAt("/verify-email");
    });
    expect(await screen.findByRole("heading", { name: "Email confirmed" })).toBeTruthy();
    expect(window.location.search).toBe("");
    const verify = calls.filter((c) => c.url.endsWith("/api/auth/verify"));
    expect(verify).toHaveLength(1);
    expect(JSON.parse(verify[0].init.body as string)).toEqual({ token: "secret-token" });
  });

  it("reset: checks the two passwords match before sending", async () => {
    window.history.replaceState(null, "", "/reset-password?token=t");
    const calls = mockApi(false);
    renderAt("/reset-password");
    fireEvent.change(await screen.findByLabelText("New password"), { target: { value: "a long new password" } });
    fireEvent.change(screen.getByLabelText("Type it again"), { target: { value: "something else entirely" } });
    fireEvent.click(screen.getByRole("button", { name: "Save the new password" }));
    expect((await screen.findByRole("alert")).textContent).toContain("don't match");
    expect(calls.some((c) => c.url.endsWith("/api/auth/reset"))).toBe(false);
  });
});
