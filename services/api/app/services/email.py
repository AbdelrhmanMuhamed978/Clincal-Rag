"""Transactional email. Development uses Mailpit; failures are logged, not fatal."""
from __future__ import annotations

from email.message import EmailMessage

import aiosmtplib

from app.core.config import get_settings
from app.core.logging import get_logger

log = get_logger(__name__)


async def send_email(*, to: str, subject: str, text: str, html: str | None = None) -> None:
    settings = get_settings()
    if not settings.smtp_host or settings.smtp_host.lower() in {"log", "none"}:
        log.info("email_logged", to=to, subject=subject, body=text)
        return

    message = EmailMessage()
    message["From"] = settings.smtp_from
    message["To"] = to
    message["Subject"] = subject
    message.set_content(text)
    if html:
        message.add_alternative(html, subtype="html")

    try:
        await aiosmtplib.send(
            message,
            hostname=settings.smtp_host,
            port=settings.smtp_port,
            username=settings.smtp_user or None,
            password=settings.smtp_password or None,
            use_tls=settings.smtp_use_tls,
            timeout=15,
        )
        log.info("email_sent", to=to, subject=subject)
    except Exception as exc:  # pragma: no cover - depends on SMTP availability
        log.warning("email_send_failed", to=to, subject=subject, error=str(exc))


def _link(path: str, token: str) -> str:
    settings = get_settings()
    return f"{settings.web_origin.rstrip('/')}/{path.lstrip('/')}?token={token}"


async def send_verification_email(*, to: str, token: str) -> None:
    link = _link("/verify-email", token)
    await send_email(
        to=to,
        subject="Verify your Clinical RAG account",
        text=(
            "Welcome to Clinical RAG Platform.\n\n"
            f"Verify your email address: {link}\n\n"
            "If you did not create this account, ignore this message."
        ),
        html=f'<p>Welcome to Clinical RAG Platform.</p><p><a href="{link}">Verify your email address</a></p>',
    )


async def send_password_reset_email(*, to: str, token: str) -> None:
    link = _link("/reset-password", token)
    await send_email(
        to=to,
        subject="Reset your Clinical RAG password",
        text=(
            "A password reset was requested for your account.\n\n"
            f"Reset your password: {link}\n\n"
            "The link expires in one hour. If you did not request this, ignore this message."
        ),
        html=f'<p><a href="{link}">Reset your password</a></p><p>The link expires in one hour.</p>',
    )
