# ADR 0005: Accounts

- **Status:** accepted, 6 December 2026
- **Replaces:** the identity part of [ADR 0004](0004-platform-architecture.md) ("no accounts yet; the project token
  is the credential"). The rest of 0004 (persistent projects, background workers, resumable jobs, the sweep) stands.
- **Issues:** #154 (backend), #155 (frontend), #156 (compose, CI, docs)

## Context

Until now a session was reached with a 32-byte token issued at upload, and a kept project with the same token,
shown once. There was no way to see your projects on another device, no recovery for a lost key, and nothing to
tell two people apart on a shared instance. The owner decided to add accounts, with these choices:

| Question | Decision |
|---|---|
| How people sign in | Email and password, for now. Other methods may be added later. |
| Required? | Yes: every session and project belongs to an account. |
| Where accounts are stored | One SQLite file (`DATA_DIR/accounts.db`). |
| Email | Through Brevo, over SMTP; any SMTP relay works the same way. |

## Decision

**Storage.** SQLite, opened per call with WAL mode and a busy timeout, so concurrent API requests (and several API processes on one
volume) can share it. Only the API uses it; the worker does not.
The schema is created with `IF NOT EXISTS` inside one write transaction, so two processes starting at once both
succeed (the race that #141 hit in Redis). The file is outside `UPLOAD_DIR`, which the sweep owns.

**Passwords.** `hashlib.scrypt` (n = 2^15, r = 8, p = 1, a 16-byte salt per password), with the parameters stored in
each hash so they can be raised later; compared in constant time. 10 to 256 characters: the upper bound keeps one
request from holding the server while a huge password is hashed. No new dependency.

**Signing in.** An opaque 32-byte token in a cookie that is `HttpOnly` (page scripts cannot read it), `SameSite=Lax`,
and `Secure` except in development. Only its SHA-256 hash is stored. Sign-ins last 30 days of inactivity. Signing out
deletes it on the server. Changing the password ends every other sign-in; resetting it ends all of them.

**Cross-site requests.** A cookie is sent with any request to the site, including a form another site submits. Every
state-changing `/api/` request must carry `X-Requested-With`, which a cross-site form cannot set and a cross-site
script cannot send without passing CORS (which allows only the frontend's origin). `SameSite=Lax` is the second line.

**Guessing.** Ten failures per email, and per client address, in 15 minutes, then refusals with a message. A wrong
email and a wrong password get the same answer and take the same time (an unknown email is hashed against a dummy).
Counted in each API process's memory, like the other limits.

**Ownership.** A table maps each session to its owner, written at upload before the id is returned. The access check
attached to every session router asks one question: is the signed-in user the owner? Anyone else, signed in or not,
gets "not found", which confirms nothing about the id. The per-session tokens are not used when accounts are on.
`test_route_access.py` calls every route in the API description signed out and as a stranger, against a session
someone else owns, and fails if any answers with data.

**Email.** Verification and password-reset links, single-use, stored hashed, expiring (three days and one hour).
Links are built from `PUBLIC_BASE_URL` and never from the request's Host header, so a forged request cannot point a
reset link at another site. "Forgot password" answers the same whether or not the email has an account. Sending is
on a background thread over STARTTLS (or TLS on port 465), and never sends credentials in the clear. Without SMTP
settings nothing is sent: in development the link is logged, otherwise only a warning (never the link).
Verification is offered but not required, unless `REQUIRE_EMAIL_VERIFICATION=true`.

**Moving in.** A project kept before accounts can be claimed into an account once, with its old project key.
Unkept sessions from before are left to expire.

**Administration.** `python -m app.manage create-user | reset-password | list-users`, for a server with sign-up
closed (`ALLOW_REGISTRATION=false`) or without email. Passwords are typed at a prompt, never on the command line.

**Tests.** The existing suite keeps running with accounts off (`ACCOUNTS_REQUIRED=false` in conftest), so the token
model stays covered. Accounts mode is covered by `test_accounts.py`, `test_route_access.py`, and the HTTP end-to-end
test, which now runs the whole journey in both modes.

## Consequences

- Signing in needs HTTPS, or localhost: browsers drop a `Secure` cookie over plain HTTP. The production compose file
  serves HTTP on port 8080, so a real host needs the HTTPS proxy the README already asks for.
- Registration is open by default. On a public instance anyone could sign up and spend the LLM provider's credits;
  set `ALLOW_REGISTRATION=false` and create accounts with `app.manage`, or put sign-up behind something else.
- New assets to protect (`docs/security/threat-model.md`): the accounts database (password hashes, sign-in token
  hashes, emails), the SMTP credentials in `.env`, and reset links in transit by email.
- Not built yet: sharing a project with another account, roles, organisations, single sign-on, two-factor sign-in,
  and an account recovery path that does not go through email.
