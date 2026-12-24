// Accounts (#155, docs/decisions/0005-accounts.md). The sign-in itself is an HttpOnly cookie the server sets; this
// code never sees it, it only asks who is signed in.

import { apiFetch, handleResponse } from "./client";

export interface User {
  id: string;
  email: string;
  name: string;
  created_at: number;
  email_verified: boolean;
}

export interface AuthConfig {
  accounts_required: boolean;
  allow_registration: boolean;
  email_enabled: boolean;
  min_password_length: number;
}

export interface OwnedProject {
  session_id: string;
  file_name: string | null;
  row_count: number | null;
  column_count: number | null;
  kept: boolean;
  name: string | null;
  created_at: number;
  target_column: string | null;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export async function fetchAuthConfig(): Promise<AuthConfig> {
  return handleResponse(await apiFetch("/api/auth/config"));
}

/** The signed-in user, or null when nobody is. */
export async function fetchMe(): Promise<User | null> {
  const response = await apiFetch("/api/auth/me");
  if (response.status === 401) return null;
  return (await handleResponse<{ user: User }>(response)).user;
}

export async function signUp(email: string, password: string, name: string): Promise<User> {
  return (await handleResponse<{ user: User }>(await apiFetch("/api/auth/register", json({ email, password, name })))).user;
}

export async function signIn(email: string, password: string): Promise<User> {
  return (await handleResponse<{ user: User }>(await apiFetch("/api/auth/login", json({ email, password })))).user;
}

export async function signOut(): Promise<void> {
  await handleResponse(await apiFetch("/api/auth/logout", { method: "POST" }));
}

export async function askForReset(email: string): Promise<void> {
  await handleResponse(await apiFetch("/api/auth/forgot", json({ email })));
}

export async function resetPassword(token: string, password: string): Promise<void> {
  await handleResponse(await apiFetch("/api/auth/reset", json({ token, password })));
}

export async function confirmEmail(token: string): Promise<void> {
  await handleResponse(await apiFetch("/api/auth/verify", json({ token })));
}

export async function resendConfirmation(): Promise<void> {
  await handleResponse(await apiFetch("/api/auth/verify/resend", { method: "POST" }));
}

export async function changePassword(currentPassword: string, newPassword: string): Promise<void> {
  await handleResponse(
    await apiFetch("/api/auth/password", json({ current_password: currentPassword, new_password: newPassword }))
  );
}

export async function updateName(name: string): Promise<User> {
  return (
    await handleResponse<{ user: User }>(
      await apiFetch("/api/auth/me", { ...json({ name }), method: "PATCH" })
    )
  ).user;
}

export async function deleteAccount(password: string): Promise<void> {
  await handleResponse(await apiFetch("/api/auth/account", { ...json({ password }), method: "DELETE" }));
}

export async function fetchMyProjects(): Promise<OwnedProject[]> {
  return (await handleResponse<{ projects: OwnedProject[] }>(await apiFetch("/api/projects"))).projects;
}

export async function claimProject(sessionId: string, key: string): Promise<void> {
  await handleResponse(await apiFetch("/api/projects/claim", json({ session_id: sessionId, key })));
}

// --- Cleaning recipes (#168) ----------------------------------------------------------------

export interface Recipe {
  id: string;
  name: string;
  created_at: number;
  source: string;
  steps: { action_id: string; operation: string; column: string | null; params: Record<string, unknown> }[];
}

export interface RecipeRun {
  recipe: { id: string; name: string };
  file_name: string;
  rows_in: number;
  rows_out: number;
  steps: { operation: string; column: string | null; status: string; note: string | null; dropped_count: number }[];
  dropped: { row: number; why: string }[];
  dropped_count: number;
  cleaned_csv: string;
}

export async function listRecipes(): Promise<Recipe[]> {
  return (await handleResponse<{ recipes: Recipe[] }>(await apiFetch("/api/recipes"))).recipes;
}

export async function saveRecipe(sessionId: string, name: string): Promise<Recipe> {
  return (await handleResponse<{ recipe: Recipe }>(await apiFetch("/api/recipes", json({ session_id: sessionId, name })))).recipe;
}

export async function deleteRecipe(id: string): Promise<void> {
  await handleResponse(await apiFetch(`/api/recipes/${encodeURIComponent(id)}`, { method: "DELETE" }));
}

export async function runRecipe(id: string, file: File): Promise<RecipeRun> {
  const form = new FormData();
  form.append("file", file);
  return handleResponse<RecipeRun>(await apiFetch(`/api/recipes/${encodeURIComponent(id)}/run`, { method: "POST", body: form }));
}
