"""Sending email through an SMTP relay: Brevo, or any other (docs/decisions/0005-accounts.md).

Configured by SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD and MAIL_FROM. Port 465 uses TLS from the first
byte; any other port upgrades with STARTTLS, and refuses to send if the server does not offer it, so a password is
never sent in the clear. Sending happens on a background thread: a slow or failing relay must not hold up or break
the request that asked for the email, and a failure is logged without the message's link.
"""

from __future__ import annotations

import logging
import smtplib
import ssl
import threading
from email.message import EmailMessage

from app.config import Settings

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 20


def build_message(settings: Settings, to: str, subject: str, text: str, html: str) -> EmailMessage:
    message = EmailMessage()
    message["From"] = settings.mail_from
    message["To"] = to
    message["Subject"] = subject
    message.set_content(text)
    message.add_alternative(html, subtype="html")
    return message


def send_now(settings: Settings, message: EmailMessage) -> None:
    context = ssl.create_default_context()
    if settings.smtp_port == 465:
        with smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=TIMEOUT_SECONDS, context=context) as smtp:
            if settings.smtp_username:
                smtp.login(settings.smtp_username, settings.smtp_password)
            smtp.send_message(message)
        return
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=TIMEOUT_SECONDS) as smtp:
        smtp.ehlo()
        smtp.starttls(context=context)  # raises SMTPNotSupportedError rather than send credentials in the clear
        smtp.ehlo()
        if settings.smtp_username:
            smtp.login(settings.smtp_username, settings.smtp_password)
        smtp.send_message(message)


def send_in_background(settings: Settings, message: EmailMessage, what: str) -> threading.Thread:
    def run() -> None:
        try:
            send_now(settings, message)
            logger.info("Sent the %s email", what)
        except Exception:  # noqa: BLE001 -- logged; the request that asked for it has already answered
            logger.warning("Could not send the %s email through %s", what, settings.smtp_host, exc_info=True)

    thread = threading.Thread(target=run, name=f"mail-{what}", daemon=True)
    thread.start()
    return thread
