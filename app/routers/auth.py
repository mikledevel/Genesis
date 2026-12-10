"""auth routes (split out of app/main.py)."""
import os
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field
from fastapi import APIRouter, Header, Request
from app.api.contracts import CheckoutRequest, LoginRequest, RegisterRequest, SubscriptionCheckoutRequest
from fastapi import Depends, HTTPException, Request
from app.core.auth import create_token, get_current_user_id, hash_password, verify_password
from app.config import settings

router = APIRouter()


def _billing_return_base(request: Request) -> str:
    base = (settings.public_base_url or "").strip().rstrip("/") or str(request.base_url).rstrip("/")
    if not settings.debug and not base.startswith("https://"):
        raise HTTPException(status_code=503, detail="Set PUBLIC_BASE_URL to the public HTTPS site URL to enable billing.")
    return base

def _billing_storage_ready() -> bool:
    # Render's free filesystem is ephemeral: never sell subscriptions against it.
    return bool(settings.database_url) or not os.environ.get("RENDER_EXTERNAL_URL")

def _email_delivery_status():
    from app.core.email_sender import email_provider
    provider=email_provider()
    if not settings.debug and (provider=='dev' or not (settings.public_base_url or '').startswith('https://')):
        raise HTTPException(status_code=503,detail='Email verification is unavailable. The site owner must configure email delivery and the public HTTPS address.')
    return 'development_only' if provider=='dev' else 'queued'


class ProfileUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(min_length=1, max_length=1024)
    new_password: str = Field(min_length=6, max_length=72)


@router.patch("/api/auth/profile")
def update_profile(req: ProfileUpdate, user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    name = req.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Display name cannot be empty")
    db = GenesisDB()
    if not db.get_user_by_id(user_id):
        raise HTTPException(status_code=401, detail="User no longer exists")
    db.update_display_name(user_id, name)
    return {"user": db.get_user_by_id(user_id)}


@router.post("/api/auth/change-password")
def change_account_password(req: PasswordChange, user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    if len(req.new_password.encode("utf-8")) > 72:
        raise HTTPException(status_code=400, detail="Password must be at most 72 UTF-8 bytes")
    db = GenesisDB()
    user = db.get_user_by_id(user_id)
    credentials = db.get_user_by_email(user["email"]) if user else None
    if not credentials or not verify_password(req.current_password, credentials["password_hash"]):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    if not db.change_account_password(user_id, credentials["password_hash"], hash_password(req.new_password)):
        raise HTTPException(status_code=409, detail="Password changed in another session. Sign in again.")
    return {"status": "password_updated", "token": create_token(user_id)}


# ── Auth ──
@router.post("/api/auth/register")
def auth_register(req: RegisterRequest, request: Request):
    if settings.genesis_pilot_enabled:
        raise HTTPException(status_code=403, detail="This staging pilot uses pre-provisioned accounts.")
    delivery_status=_email_delivery_status()
    from app.db.database import GenesisDB
    from app.core.email_sender import send_verification_email
    from app.core import antibot
    from app.core.rate_limit import RateLimitMiddleware
    db = GenesisDB()
    if len(req.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    if not antibot.valid_email_format(req.email.strip()):
        raise HTTPException(status_code=400, detail="Invalid email address")
    if len(req.name) > 100:
        raise HTTPException(status_code=400, detail="Name is too long")
    # Bots first: they must not be able to probe which addresses exist, nor cost us a database lookup.
    antibot.check_signup(req.model_dump(), RateLimitMiddleware._client_ip(request), req.email.strip().lower(), "register")
    if db.get_user_by_email(req.email):
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    if db.canonical_email_exists(antibot.canonical_email(req.email)):      # a+1@gmail.com is the mailbox a@gmail.com already has
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = db.create_user(req.email, hash_password(req.password), req.name)
    token = create_token(user["id"])
    verify_token = db.create_auth_token(user["id"], "verify_email", ttl_seconds=86400)
    send_verification_email(user["email"], verify_token)
    return {"token": token, "user": user, "email_delivery":{"status":delivery_status}}

@router.post("/api/auth/login")
def auth_login(req: LoginRequest):
    from app.db.database import GenesisDB
    db = GenesisDB()
    user = db.get_user_by_email(req.email)
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    token = create_token(user["id"])
    return {"token": token, "user": {"id": user["id"], "email": user["email"], "name": user["name"]}}

@router.get("/api/auth/me")
def auth_me(user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    user = GenesisDB().get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User no longer exists")
    user["email_verified"] = GenesisDB().is_email_verified(user_id)
    user["plan"] = GenesisDB().get_user_plan(user_id)
    user["is_admin"] = GenesisDB().is_admin(user_id)
    return {"user": user}

@router.get("/api/config/public")
def public_config():
    """What the browser needs before login: the (public) Turnstile site key, empty when the captcha is off."""
    from app.core import antibot
    billing_ready = bool(
        settings.stripe_subscriptions_enabled and settings.stripe_secret_key and settings.stripe_webhook_secret and _billing_storage_ready()
        and settings.stripe_price_pro_monthly and settings.stripe_price_business_monthly
        and (settings.debug or (settings.public_base_url or "").strip().startswith("https://"))
    )
    from app.core.crypto_payments import crypto_ready
    from app.core.report_quotes import payments_ready
    return {"turnstile_site_key": settings.turnstile_site_key if antibot.captcha_enabled() else "",
            "stripe_subscriptions_enabled": billing_ready, "crypto_payments_enabled": crypto_ready(),
            "report_payments_enabled":payments_ready()}

@router.get("/api/plans")
def public_plans():
    """The pricing list: only plans marked public, with the same limits the server enforces."""
    from app.core import plans
    return {"plans": plans.public_catalog()}

@router.get("/api/me/plan")
def my_plan(user_id: str = Depends(get_current_user_id)):
    """The caller's plan, effective limits (null = unlimited) and current usage."""
    from app.db.database import GenesisDB
    from app.core import plans
    db = GenesisDB()
    admin = db.is_admin(user_id)
    billing = db.get_billing_user(user_id) or {}
    return {"plan": plans.get_plan(db.get_user_plan(user_id)), "is_admin": admin,
            "crypto": db.get_crypto_access(user_id),
            "effective_limits": plans.limits_for(db, user_id), "usage": plans.usage_for(db, user_id),
            "subscription": {"status": billing.get("stripe_subscription_status"),
                             "current_period_end": billing.get("current_period_end"),
                             "cancel_at_period_end": bool(billing.get("cancel_at_period_end")),
                             "managed_by_stripe": bool(billing.get("stripe_customer_id"))}}

@router.post("/api/auth/verify-email/resend")
def resend_verification_email(user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB as _DB
    if _DB().count_recent_auth_tokens(user_id, "verify_email", 60) >= settings.email_per_address_per_hour:
        raise HTTPException(status_code=429, detail="Too many verification e-mails were requested. Please try again in an hour.")
    from app.db.database import GenesisDB
    from app.core.email_sender import send_verification_email
    db = GenesisDB()
    if db.is_email_verified(user_id):
        return {"status": "already_verified"}
    delivery_status=_email_delivery_status()
    user = db.get_user_by_id(user_id)
    verify_token = db.create_auth_token(user_id, "verify_email", ttl_seconds=86400)
    send_verification_email(user["email"], verify_token)
    return {"status": delivery_status}

@router.post("/api/auth/verify-email/confirm")
def confirm_verification_email(data: dict, authorization: Optional[str] = Header(None)):
    from app.db.database import GenesisDB
    from app.core.auth import decode_token
    db = GenesisDB()
    # An OWNER e-mail (settings.admin_emails) is verified only from a session of that SAME account: it takes both the
    # mailbox (the link) and the password (the session). Without this, someone who registered the owner's address first
    # (with a password of their own) would become admin the moment the real owner clicked the verification mail.
    # If that happened to you, the way in is "forgot password" (it voids the other person's password and sessions).
    pending = db.peek_auth_token(data.get("token", ""), "verify_email")
    if pending:
        owner = db.get_user_by_id(pending)
        if owner and (owner["email"] or "").lower() in db.admin_email_set():
            caller = decode_token(authorization.removeprefix("Bearer ").strip()) if authorization and authorization.startswith("Bearer ") else None
            if caller != pending:
                raise HTTPException(status_code=401, detail="This is an owner account: log in first, then open the verification link "
                                                            "in the same browser. If you did not create this account, use 'forgot password'.")
    user_id = db.consume_auth_token(data.get("token", ""), "verify_email")
    if not user_id:
        raise HTTPException(status_code=400, detail="This verification link is invalid or has expired")
    db.mark_email_verified(user_id)
    # Free starter balance - see settings.signup_credit_cents docstring for why this is tied
    # to verification rather than granted at raw registration. consume_auth_token above
    # already invalidates the token on first use (returns None on any reuse), so this whole
    # block - and therefore the credit grant - can only run once per account.
    if settings.signup_credit_cents > 0:
        db.add_transaction(user_id, "signup_bonus", settings.signup_credit_cents,
                           "Welcome bonus - thanks for verifying your email")
    return {"status": "verified", "credit_cents": settings.signup_credit_cents}

@router.post("/api/auth/password-reset/request")
def request_password_reset(data: dict, request: Request):
    from app.db.database import GenesisDB
    from app.core.email_sender import send_password_reset_email
    from app.core import antibot
    from app.core.rate_limit import RateLimitMiddleware
    db = GenesisDB()
    # A bot can use this endpoint to e-mail-bomb any address and to burn the mail provider's daily quota.
    antibot.check_signup(data, RateLimitMiddleware._client_ip(request), None, "reset")
    email = (data.get("email") or "").lower().strip()
    user = db.get_user_by_email(email)
    # Always return the same response whether or not the email exists - returning a
    # different response for "no account with that email" would let anyone enumerate which
    # emails are registered on the platform just by hitting this endpoint repeatedly.
    # Per-address cap: past it we silently send nothing (the response stays identical).
    if user and db.count_recent_auth_tokens(user["id"], "password_reset", 60) < settings.email_per_address_per_hour:
        reset_token = db.create_auth_token(user["id"], "password_reset", ttl_seconds=3600)
        send_password_reset_email(user["email"], reset_token)
    return {"status": "if_account_exists_email_sent"}

@router.post("/api/auth/password-reset/confirm")
def confirm_password_reset(data: dict):
    from app.db.database import GenesisDB
    db = GenesisDB()
    new_password = data.get("new_password", "")
    if len(new_password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    user_id = db.consume_auth_token(data.get("token", ""), "password_reset")
    if not user_id:
        raise HTTPException(status_code=400, detail="This reset link is invalid or has expired")
    db.update_password(user_id, hash_password(new_password))
    db.invalidate_sessions(user_id)          # a reset means "someone else may have my session": void all existing tokens
    return {"status": "password_updated"}

@router.post("/api/payments/checkout")
def payments_checkout(req: CheckoutRequest, request: Request, user_id: str = Depends(get_current_user_id)):
    from app.core.payments import create_checkout_session, MIN_TOPUP_USD, MAX_TOPUP_USD
    if req.amount_usd < MIN_TOPUP_USD or req.amount_usd > MAX_TOPUP_USD:
        raise HTTPException(status_code=400, detail=f"Amount must be between ${MIN_TOPUP_USD} and ${MAX_TOPUP_USD}")
    base = str(request.base_url).rstrip("/")
    session = create_checkout_session(
        user_id, req.amount_usd,
        success_url=f"{base}/?topup=success",
        cancel_url=f"{base}/?topup=cancelled",
    )
    if not session:
        raise HTTPException(status_code=503, detail="Payments aren't configured yet (missing Stripe keys)")
    return session

@router.post("/api/payments/webhook")
async def payments_webhook(request: Request):
    from app.core.payments import verify_and_parse_webhook
    from app.db.database import GenesisDB
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature", "")
    event = verify_and_parse_webhook(payload, sig_header)
    if not event:
        raise HTTPException(status_code=400, detail="Invalid webhook signature")
    db = GenesisDB()
    import asyncio
    from app.core.payments import dispatch_payment_event
    try:
        result = await asyncio.to_thread(dispatch_payment_event, event, db)
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Payment reconciliation is pending; retry this event") from None
    return {"received": True, "result": result}


@router.post("/api/subscriptions/checkout")
def subscription_checkout(req: SubscriptionCheckoutRequest, request: Request,
                               user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    from app.core.payments import create_subscription_checkout
    if not settings.stripe_subscriptions_enabled:
        raise HTTPException(status_code=503, detail="Stripe subscriptions are disabled.")
    if req.plan_id not in ("pro", "business"):
        raise HTTPException(status_code=400, detail="Choose a paid monthly plan.")
    db = GenesisDB()
    if not db.is_email_verified(user_id):
        raise HTTPException(status_code=403, detail="Verify your email before starting a subscription.")
    if not settings.stripe_secret_key or not settings.stripe_webhook_secret:
        raise HTTPException(status_code=503, detail="Stripe API and webhook keys must be configured before subscriptions can be started.")
    if not _billing_storage_ready():
        raise HTTPException(status_code=503, detail="Persistent subscription storage must be configured before starting payments.")
    base = _billing_return_base(request)
    try:
        session = create_subscription_checkout(
            db, user_id, req.plan_id,
            success_url=f"{base}/?subscription=success&session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{base}/?subscription=cancelled",
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        print(f"[subscriptions] Checkout session creation failed: {e}")
        raise HTTPException(status_code=502, detail="Could not start Stripe Checkout. Please try again.")
    return session


@router.post("/api/subscriptions/portal")
def subscription_portal(request: Request, user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    from app.core.payments import create_customer_portal_session
    base = _billing_return_base(request)
    try:
        return create_customer_portal_session(GenesisDB(), user_id, f"{base}/?subscription=returned")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        print(f"[subscriptions] Billing portal session creation failed: {e}")
        raise HTTPException(status_code=502, detail="Could not open Stripe billing. Please try again.")

@router.get("/api/payments/balance")
def payments_balance(user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    return {"balance_cents": GenesisDB().get_balance(user_id)}

@router.get("/api/payments/transactions")
def payments_transactions(user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    return {"transactions": GenesisDB().get_transactions(user_id)}

@router.post("/api/payments/dev-credit")
def payments_dev_credit(user_id: str = Depends(get_current_user_id)):
    """DEV-ONLY: credits $10 test balance so payment/charging logic can be verified from
    the browser without a working Stripe account. Only works when settings.debug is True -
    set DEBUG=true in .env to enable, and turn it back off before this ever goes live."""
    if not settings.debug:
        raise HTTPException(status_code=403, detail="Dev endpoints are disabled (set DEBUG=true in .env to enable for local testing)")
    from app.db.database import GenesisDB
    db = GenesisDB()
    db.add_transaction(user_id, "topup", 1000, "Dev test credit (not a real payment)")
    return {"balance_cents": db.get_balance(user_id)}

# ── API Keys ──
@router.get("/api/keys")
def list_keys(user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    return {"keys": GenesisDB().list_api_keys(user_id)}

@router.post("/api/keys/create")
def create_key(data: dict, user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    from app.core import plans
    db = GenesisDB()
    _limit = plans.gate_message(db, user_id, "api_key")
    if _limit:
        raise HTTPException(status_code=403, detail=_limit)
    return db.create_api_key(user_id, data.get("user_name", ""), plans.api_key_calls(db, user_id, data.get("calls_limit")))

@router.delete("/api/keys/{api_key}")
def delete_key(api_key: str, user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    if not GenesisDB().delete_api_key(api_key, user_id):
        raise HTTPException(status_code=404, detail="API key not found, or it doesn't belong to you")
    return {"status": "deleted"}

@router.get("/api/usage")
def usage_stats(api_key: str = None, user_id: str = Depends(get_current_user_id)):
    from app.db.database import GenesisDB
    db = GenesisDB()
    # Previously unauthenticated and, with no api_key given, returned every user's usage log
    # platform-wide. Now requires login, and an explicit api_key must actually belong to the
    # caller - otherwise this route would let anyone read another user's usage history just
    # by supplying (or guessing) their key string.
    if api_key and db.get_api_key_owner(api_key) != user_id:
        raise HTTPException(status_code=403, detail="That API key doesn't belong to you")
    if not api_key:
        owned_keys = {k["api_key"] for k in db.list_api_keys(user_id)}
        all_usage = db.get_usage_stats(None)
        return {"usage": [u for u in all_usage if u.get("api_key") in owned_keys]}
    return {"usage": db.get_usage_stats(api_key)}

@router.get("/api/usage/groq")
def groq_usage_stats(user_id: str = Depends(get_current_user_id)):
    """The person's own internal Groq API usage (chat routing, bot builder, codegen,
    pipeline suggestions) - see GenesisDB.log_groq_usage for why this exists and what it
    is/isn't. Scoped to the caller's own usage only, consistent with per-user isolation -
    there is intentionally no cross-user or platform-wide view exposed here. Also includes
    this account's monthly quota status (see app.core.quota) so a person can see WHY they
    might be getting blocked before it happens, not just discover it mid-conversation."""
    from app.db.database import GenesisDB
    from app.core.quota import check_quota
    db = GenesisDB()
    summary = db.get_groq_usage_summary(user_id)
    allowed, used_this_month, limit = check_quota(db, user_id)
    summary["quota"] = {"used_this_month": used_this_month, "limit": limit,
                        "unlimited": limit <= 0, "allowed": allowed}
    return summary
