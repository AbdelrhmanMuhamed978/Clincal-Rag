"""Authentication routes."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from pymongo.asynchronous.database import AsyncDatabase

from app.api.v1.serializers import user_out
from app.core.config import get_settings
from app.core.deps import get_current_user
from app.core.errors import Unauthorized
from app.core.rate_limit import limiter
from app.db.mongo import get_db
from app.models.schemas import (
    AuthOut,
    ForgotPasswordIn,
    LoginIn,
    MessageOut,
    RegisterIn,
    ResetPasswordIn,
    UserOut,
    VerifyEmailIn,
)
from app.services import auth as auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


def _set_refresh_cookie(response: Response, token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=settings.cookie_samesite,
        max_age=settings.refresh_token_days * 24 * 60 * 60,
        path="/api/v1/auth",
    )


def _clear_refresh_cookie(response: Response) -> None:
    settings = get_settings()
    response.delete_cookie(
        key=settings.refresh_cookie_name,
        path="/api/v1/auth",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )


def _auth_payload(user: dict, tokens) -> dict:
    return {
        "user": UserOut(**user_out(user)),
        "accessToken": tokens.access_token,
        "tokenType": "bearer",
        "expiresIn": tokens.expires_in,
    }


@router.post("/register", response_model=AuthOut, status_code=201)
@limiter.limit("20/minute")
async def register(
    request: Request,
    response: Response,
    body: RegisterIn,
    db: AsyncDatabase = Depends(get_db),
) -> AuthOut:
    user, tokens = await auth_service.register(
        db,
        email=str(body.email),
        password=body.password,
        display_name=body.displayName,
    )
    _set_refresh_cookie(response, tokens.refresh_token)
    return AuthOut(**_auth_payload(user, tokens))


@router.post("/login", response_model=AuthOut)
@limiter.limit("20/minute")
async def login(
    request: Request,
    response: Response,
    body: LoginIn,
    db: AsyncDatabase = Depends(get_db),
) -> AuthOut:
    user, tokens = await auth_service.login(
        db, email=str(body.email), password=body.password
    )
    _set_refresh_cookie(response, tokens.refresh_token)
    return AuthOut(**_auth_payload(user, tokens))


@router.post("/refresh", response_model=AuthOut)
async def refresh(
    request: Request,
    response: Response,
    db: AsyncDatabase = Depends(get_db),
) -> AuthOut:
    settings = get_settings()
    token = request.cookies.get(settings.refresh_cookie_name)
    if not token:
        raise Unauthorized("No refresh token")
    user, tokens = await auth_service.refresh(db, token)
    _set_refresh_cookie(response, tokens.refresh_token)
    return AuthOut(**_auth_payload(user, tokens))


@router.post("/logout", response_model=MessageOut)
async def logout(
    request: Request,
    response: Response,
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    settings = get_settings()
    token = request.cookies.get(settings.refresh_cookie_name)
    if token:
        await auth_service.logout(db, token)
    _clear_refresh_cookie(response)
    return MessageOut(message="Signed out")


@router.get("/me", response_model=UserOut)
async def me(user: dict = Depends(get_current_user)) -> UserOut:
    return UserOut(**user_out(user))


@router.post("/verify-email", response_model=MessageOut)
async def verify_email(body: VerifyEmailIn, db: AsyncDatabase = Depends(get_db)) -> MessageOut:
    await auth_service.verify_email(db, body.token)
    return MessageOut(message="Email verified")


@router.post("/resend-verification", response_model=MessageOut)
async def resend_verification(
    user: dict = Depends(get_current_user),
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    await auth_service.resend_verification(db, user)
    return MessageOut(message="If the account is unverified, a new email has been sent")


@router.post("/forgot-password", response_model=MessageOut, status_code=202)
@limiter.limit("10/minute")
async def forgot_password(
    request: Request,
    body: ForgotPasswordIn,
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    await auth_service.forgot_password(db, str(body.email))
    return MessageOut(message="If an account exists, a reset email has been sent")


@router.post("/reset-password", response_model=MessageOut)
async def reset_password(
    body: ResetPasswordIn,
    db: AsyncDatabase = Depends(get_db),
) -> MessageOut:
    await auth_service.reset_password(
        db, token=body.token, new_password=body.newPassword
    )
    return MessageOut(message="Password updated. Sign in again.")
