"""Admin commands for accounts (#154), for when sign-up is closed or email is not set up:

    python -m app.manage create-user someone@example.com
    python -m app.manage reset-password someone@example.com
    python -m app.manage list-users

The password is asked for twice at the prompt and never echoed or taken from the command line, where it would land
in the shell's history. In Docker: `docker compose exec backend python -m app.manage create-user ...`.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from app.config import get_settings
from app.services import accounts


def _ask_password() -> str:
    while True:
        first = getpass.getpass("New password: ")
        problem = accounts.password_problem(first)
        if problem:
            print(problem)
            continue
        if getpass.getpass("Again: ") != first:
            print("The two did not match.")
            continue
        return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.manage")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-user", help="make an account")
    create.add_argument("email")
    create.add_argument("--name", default="")
    reset = commands.add_parser("reset-password", help="set a new password; signs the user out everywhere")
    reset.add_argument("email")
    commands.add_parser("list-users", help="list accounts")
    args = parser.parse_args(argv)
    data_dir = get_settings().data_dir

    if args.command == "list-users":
        with accounts.connect(data_dir) as db:
            for row in db.execute("SELECT email, name, email_verified_at FROM users ORDER BY created_at"):
                print(f"{row['email']}\t{row['name']}\t{'confirmed' if row['email_verified_at'] else 'unconfirmed'}")
        return 0

    email = accounts.normalise_email(args.email)
    problem = accounts.email_problem(email)
    if problem:
        print(problem, file=sys.stderr)
        return 2

    if args.command == "create-user":
        try:
            user = accounts.create_user(data_dir, email, accounts.hash_password(_ask_password()), args.name)
        except accounts.EmailTakenError:
            print("An account with this email already exists.", file=sys.stderr)
            return 1
        accounts.mark_verified(data_dir, user.id)  # made by an admin, so the address is taken as confirmed
        print(f"Created {user.email}.")
        return 0

    existing = accounts.user_by_email(data_dir, email)
    if existing is None:
        print("No account has that email.", file=sys.stderr)
        return 1
    accounts.set_password(data_dir, existing.id, accounts.hash_password(_ask_password()))
    accounts.end_other_auth_sessions(data_dir, existing.id)
    print(f"Password reset for {existing.email}; signed out everywhere.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
