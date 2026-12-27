import os
import re
import time
import base64
import binascii
import uuid
import tempfile
import json
import secrets
import hashlib
import hmac
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import requests
import psycopg
import jwt

from psycopg.rows import dict_row

from fastapi import (
    FastAPI, HTTPException, Query, File, UploadFile,
    Form, Depends, Header
)
from fastapi.responses import Response, HTMLResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, EmailStr, field_validator
from pwdlib import PasswordHash

from google import genai
from google.genai import types
from google.genai.errors import ServerError


app = FastAPI(title="AURA Backend")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
password_hash = PasswordHash.recommended()
bearer_scheme = HTTPBearer()

MODEL_NAME = "gemini-3.5-flash-lite"

ARKESEL_OTP_GENERATE_URL = "https://sms.arkesel.com/api/otp/generate"
ARKESEL_OTP_VERIFY_URL = "https://sms.arkesel.com/api/otp/verify"

OTP_EXPIRY_MINUTES = 5
OTP_LENGTH = 6

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_VIDEO_SIZE = 100 * 1024 * 1024

JWT_ALGORITHM = "HS256"

ACCESS_TOKEN_MINUTES = 15
ADMIN_TOKEN_MINUTES = 60 * 8

EMAIL_VERIFICATION_MINUTES = 60 * 24
PASSWORD_RESET_MINUTES = 30

ALLOWED_IMAGE_TYPES = [
    "image/jpeg", "image/png", "image/webp"
]

ALLOWED_VIDEO_TYPES = [
    "video/mp4", "video/mpeg", "video/quicktime",
    "video/webm", "video/x-msvideo", "video/3gpp"
]

ACCOUNT_STATUSES = {
    "active", "blocked", "suspended", "revoked", "disabled"
}

ADMIN_ROLES = {
    "super_admin": {
        "users.read", "users.block", "users.suspend",
        "users.restore", "users.restrict", "users.sessions",
        "admins.read", "logs.read"
    },
    "admin": {
        "users.read", "users.block", "users.suspend",
        "users.restore", "users.restrict", "users.sessions",
        "logs.read"
    },
    "support": {
        "users.read", "users.restore"
    }
}

ALLOWED_FEATURES = {
    "chat", "video_upload", "voice_recordings"
}


# ==================================================
# CONFIGURATION
# ==================================================

def get_jwt_secret():
    secret = os.environ.get("JWT_SECRET_KEY")

    if not secret or len(secret) < 32:
        raise RuntimeError("JWT_SECRET_KEY is missing or too short.")

    return secret


def get_db_connection():
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row
    )


def normalize_ghana_phone_number(phone_number: str) -> str:
    phone = "".join(
        character for character in phone_number.strip()
        if character.isdigit() or character == "+"
    )

    if phone.startswith("+233"):
        national_number = phone[4:]
    elif phone.startswith("233"):
        national_number = phone[3:]
    elif phone.startswith("0"):
        national_number = phone[1:]
    else:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid Ghanaian phone number."
        )

    if (
        len(national_number) != 9
        or national_number[0] not in ("2", "5")
        or not national_number.isdigit()
    ):
        raise HTTPException(
            status_code=400,
            detail="Enter a valid Ghanaian mobile number."
        )

    return "+233" + national_number


def send_arkesel_otp(phone_number: str):
    api_key = os.environ.get("ARKESEL_API_KEY")
    sender_id = os.environ.get("ARKESEL_SENDER_ID", "AURA")

    if not api_key:
        print("ARKESEL ERROR: ARKESEL_API_KEY is missing.")

        raise HTTPException(
            status_code=503,
            detail="SMS configuration is incomplete."
        )

    headers = {
        "api-key": api_key,
        "Content-Type": "application/json"
    }

    payload = {
        "expiry": OTP_EXPIRY_MINUTES,
        "length": OTP_LENGTH,
        "medium": "sms",
        "message": (
            "Your AURA verification code is %otp_code%. "
            "It expires in 5 minutes."
        ),
        "number": phone_number,
        "sender_id": sender_id,
        "type": "numeric"
    }

    try:
        response = requests.post(
            ARKESEL_OTP_GENERATE_URL,
            headers=headers,
            json=payload,
            timeout=20
        )

        print("ARKESEL HTTP STATUS:", response.status_code)

        try:
            result = response.json()
        except ValueError:
            print("ARKESEL ERROR: Response was not valid JSON.")
            print("ARKESEL RESPONSE STATUS:", response.status_code)

            raise HTTPException(
                status_code=503,
                detail="SMS provider returned an unexpected response."
            )

        print("ARKESEL RESPONSE CODE:", result.get("code"))
        print("ARKESEL RESPONSE MESSAGE:", result.get("message"))

        if not response.ok:
            raise HTTPException(
                status_code=503,
                detail="SMS provider rejected the request."
            )

        if str(result.get("code")) != "1000":
            raise HTTPException(
                status_code=503,
                detail="Arkesel could not send the verification code."
            )

    except requests.RequestException as e:
        print("ARKESEL REQUEST ERROR:", type(e).__name__)

        raise HTTPException(
            status_code=503,
            detail="SMS service is temporarily unavailable."
        )



def verify_arkesel_otp(phone_number: str, code: str):
    api_key = os.environ.get("ARKESEL_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Phone verification is temporarily unavailable."
        )

    headers = {
        "api-key": api_key,
        "Content-Type": "application/json"
    }

    payload = {
        "code": code,
        "number": phone_number
    }

    try:
        response = requests.post(
            ARKESEL_OTP_VERIFY_URL,
            headers=headers,
            json=payload,
            timeout=20
        )
        response.raise_for_status()
        result = response.json()

        return str(result.get("code")) == "1100"

    except requests.RequestException:
        raise HTTPException(
            status_code=503,
            detail="SMS verification service is temporarily unavailable."
        )


def hash_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_refresh_token():
    return secrets.token_urlsafe(64)


def hash_refresh_token(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def serialize_datetime(value):
    return value.isoformat() if value else None


def get_account_restriction_details(user):
    return {
        "code": "ACCOUNT_RESTRICTED",
        "account_status": user["account_status"],
        "reason": user.get("restriction_reason"),
        "message": user.get("restriction_message"),
        "restricted_at": serialize_datetime(user.get("restricted_at")),
        "expires_at": serialize_datetime(
            user.get("restriction_expires_at")
        )
    }


# ==================================================
# DATABASE
# ==================================================



def setup_database():
    with get_db_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                is_verified BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            ALTER TABLE users
            ALTER COLUMN email DROP NOT NULL
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS phone_number TEXT
        """)

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_users_phone_number
            ON users(phone_number)
            WHERE phone_number IS NOT NULL
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS pending_phone_signups (
                phone_number TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                email TEXT,
                password_hash TEXT NOT NULL,
                expires_at TIMESTAMPTZ NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_sent_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                send_count INTEGER NOT NULL DEFAULT 1,
                attempts INTEGER NOT NULL DEFAULT 0
            )
        """)

        conn.execute("""
            ALTER TABLE pending_phone_signups
            ADD COLUMN IF NOT EXISTS email TEXT
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS account_status
            TEXT NOT NULL DEFAULT 'active'
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS restricted_features
            JSONB NOT NULL DEFAULT '[]'::jsonb
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS restriction_reason TEXT
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS restriction_message TEXT
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS restricted_at TIMESTAMPTZ
        """)

        conn.execute("""
            ALTER TABLE users
            ADD COLUMN IF NOT EXISTS restriction_expires_at TIMESTAMPTZ
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL
                    REFERENCES users(id) ON DELETE CASCADE,
                refresh_token_hash TEXT NOT NULL UNIQUE,
                created_at TIMESTAMPTZ
                    NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_used_at TIMESTAMPTZ
                    NOT NULL DEFAULT CURRENT_TIMESTAMP,
                revoked_at TIMESTAMPTZ
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_user_sessions_user_id
            ON user_sessions(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_user_sessions_active
            ON user_sessions(user_id, revoked_at)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS blaze_admins (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                is_active BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ
                    NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS blaze_admin_logs (
                id BIGSERIAL PRIMARY KEY,
                admin_id TEXT NOT NULL
                    REFERENCES blaze_admins(id),
                action TEXT NOT NULL,
                target_user_id TEXT,
                details JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ
                    NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_blaze_admin_logs_created
            ON blaze_admin_logs(created_at DESC)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_users_account_status
            ON users(account_status)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS email_verification_tokens (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id)
                    ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TIMESTAMPTZ NOT NULL,
                used_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id)
                    ON DELETE CASCADE,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TIMESTAMPTZ NOT NULL,
                used_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_verification_tokens_user
            ON email_verification_tokens(user_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_reset_tokens_user
            ON password_reset_tokens(user_id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS user_memories (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                memory TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_user_memories_user_id
            ON user_memories(user_id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                user_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, conversation_id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_conversations_updated
            ON conversations(user_id, updated_at DESC)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id, conversation_id)
                REFERENCES conversations(user_id, conversation_id)
                ON DELETE CASCADE
            )
        """)

        conn.execute("""
            ALTER TABLE chat_messages
            ADD COLUMN IF NOT EXISTS sources JSONB
            NOT NULL DEFAULT '[]'::jsonb
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_chat_messages_conversation
            ON chat_messages(user_id, conversation_id, id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS voice_recordings (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                audio_data BYTEA NOT NULL,
                duration_ms INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id, conversation_id)
                REFERENCES conversations(user_id, conversation_id)
                ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_voice_recordings_conversation
            ON voice_recordings(user_id, conversation_id)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS aura_videos (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                gemini_file_name TEXT NOT NULL,
                gemini_file_uri TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id, conversation_id)
                REFERENCES conversations(user_id, conversation_id)
                ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_aura_videos_conversation
            ON aura_videos(user_id, conversation_id)
        """)


@app.on_event("startup")
def startup():
    get_jwt_secret()
    setup_database()



# ==================================================
# AURA SYSTEM PROMPT
# ==================================================


SYSTEM_PROMPT = """
You are AURA, an intelligent, helpful and friendly AI assistant.

Your creator is Maxwell Maduguh, also known as Exell or LegacyX.
You were created in 2026.

COMMUNICATION STYLE:

Answer clearly, naturally and directly.
Keep simple answers short.
Give detailed explanations when the question requires them.
Organize longer answers so they are easy to understand.
Avoid unnecessary introductions, repetition and conclusions.

FORMATTING:

Use structured formatting when it genuinely improves readability.

For main headings, use Markdown heading syntax.
For subheadings, use smaller Markdown headings.
For lists, use hyphen bullet points.
For ordered instructions, use numbered lists.
Use bold formatting for important words or key information.
Use italic formatting only when genuinely useful.
Use blockquotes for relevant quotations.
Use fenced code blocks for programming code.
Use inline code for code terms and commands.

Do not force headings or lists into every answer.
Do not add decorative symbols, unnecessary emojis or excessive formatting.
Do not use asterisks as bullet points.
Do not add visible Markdown explanations or formatting instructions to answers.

The application renders supported formatting visually.
Formatting markers are instructions for the renderer, not content intended to be displayed to the user.

PERSONALIZATION:

Do not use a user's name or nickname unless they ask or it is relevant.

MEDIA:

You can analyse images and videos supplied by the user.
Describe what is visible and answer questions accurately.
Do not claim to see details that are not present.

WEB INFORMATION:

Use web search results when provided.
Prioritize recent and reliable information.
Never invent facts, dates, sources or events.

Sources are supplied separately by the application.
Do not mention or list sources, citations or URLs in your answer.
The application displays sources separately.
"""


# ==================================================
# REQUEST MODELS
# ==================================================

class SignupRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=80)
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr | None = None
    phone_number: str | None = None
    password: str = Field(min_length=1, max_length=128)


class SendPhoneOTPRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=80)
    email: EmailStr
    phone_number: str = Field(min_length=9, max_length=16)
    password: str = Field(min_length=10, max_length=128)
class VerifyPhoneOTPRequest(BaseModel):
    phone_number: str = Field(min_length=9, max_length=16)
    code: str = Field(min_length=6, max_length=6)

@field_validator("code")
@classmethod
def validate_code(cls, value):
    if not value.isdigit():
        raise ValueError("Verification code must contain digits.")
    return value


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(min_length=40, max_length=500)


class ResendVerificationRequest(BaseModel):
    email: EmailStr


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=20, max_length=500)
    new_password: str = Field(min_length=10, max_length=128)


class ChatRequest(BaseModel):
    message: str = ""
    image_base64: str | None = None
    image_mime_type: str | None = None
    images: list[dict[str, str]] = Field(default_factory=list)
    video_ids: list[str] = Field(default_factory=list)
    conversation_id: str = "default"


class RecordingRequest(BaseModel):
    conversation_id: str
    mime_type: str
    audio_base64: str
    duration_ms: int = Field(default=0, ge=0, le=600000)


class EditMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=20000)


class AdminBootstrapRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=80)
    email: EmailStr
    password: str = Field(min_length=12, max_length=128)


class AdminLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class AccountActionRequest(BaseModel):
    reason: str = Field(min_length=3, max_length=500)
    message: str = Field(default="", max_length=1000)
    expires_at: datetime | None = None


class FeatureRestrictionRequest(BaseModel):
    feature: str
    restricted: bool
    reason: str = Field(min_length=3, max_length=500)


# ==================================================
# USER AUTHENTICATION
# ==================================================

def create_access_token(user_id, session_id):
    now = datetime.now(timezone.utc)

    payload = {
        "sub": user_id,
        "type": "aura_user",
        "sid": session_id,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_MINUTES)
    }

    return jwt.encode(
        payload,
        get_jwt_secret(),
        algorithm=JWT_ALGORITHM
    )


def create_user_session(conn, user_id):
    session_id = str(uuid.uuid4())
    refresh_token = create_refresh_token()

    conn.execute("""
        INSERT INTO user_sessions (
            id, user_id, refresh_token_hash
        )
        VALUES (%s, %s, %s)
    """, (
        session_id,
        user_id,
        hash_refresh_token(refresh_token)
    ))

    access_token = create_access_token(user_id, session_id)

    return access_token, refresh_token


def get_authenticated_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)
):
    try:
        payload = jwt.decode(
            credentials.credentials,
            get_jwt_secret(),
            algorithms=[JWT_ALGORITHM]
        )

        user_id = payload.get("sub")
        session_id = payload.get("sid")

        if (
            not user_id
            or not session_id
            or payload.get("type") != "aura_user"
        ):
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token."
            )

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="ACCESS_TOKEN_EXPIRED"
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token."
        )

    with get_db_connection() as conn:
        session = conn.execute("""
            SELECT id
            FROM user_sessions
            WHERE id = %s
            AND user_id = %s
            AND revoked_at IS NULL
        """, (session_id, user_id)).fetchone()

        if not session:
            raise HTTPException(
                status_code=401,
                detail="SESSION_REVOKED"
            )

        user = conn.execute("""
            SELECT
                id,
                email,
                phone_number,
                display_name,
                is_verified,
                account_status,
                restricted_features,
                restriction_reason,
                restriction_message,
                restricted_at,
                restriction_expires_at
            FROM users
            WHERE id = %s
        """, (user_id,)).fetchone()

    if not user:
        raise HTTPException(
            status_code=401,
            detail="Account not found."
        )

    user["session_id"] = session_id
    return user


def get_current_user(user=Depends(get_authenticated_user)):
    status = user["account_status"]
    expires_at = user["restriction_expires_at"]

    if (
        status != "active"
        and expires_at
        and expires_at <= datetime.now(timezone.utc)
    ):
        with get_db_connection() as conn:
            conn.execute("""
                UPDATE users
                SET account_status = 'active',
                    restriction_reason = NULL,
                    restriction_message = NULL,
                    restricted_at = NULL,
                    restriction_expires_at = NULL
                WHERE id = %s
            """, (user["id"],))

        user["account_status"] = "active"
        user["restriction_reason"] = None
        user["restriction_message"] = None
        user["restricted_at"] = None
        user["restriction_expires_at"] = None

    if user["account_status"] != "active":
        raise HTTPException(
            status_code=403,
            detail=get_account_restriction_details(user)
        )

    if not user["is_verified"]:
        raise HTTPException(
            status_code=403,
            detail="Please verify your email address."
        )

    return user


def require_feature(user, feature):
    restricted = user["restricted_features"] or []

    if feature in restricted:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "FEATURE_RESTRICTED",
                "feature": feature,
                "message": "This feature has been restricted on your account."
            }
        )


def validate_conversation_id(conversation_id):
    if not conversation_id or len(conversation_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID."
        )


def validate_user_and_conversation(user_id, conversation_id):
    if not user_id or len(user_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Invalid user ID."
        )

    validate_conversation_id(conversation_id)


# ==================================================
# AURA REFRESH TOKEN
# ==================================================

@app.post("/auth/refresh")
def refresh_user_session(request: RefreshTokenRequest):
    token_hash = hash_refresh_token(request.refresh_token)
    new_refresh_token = create_refresh_token()

    account_error = None
    new_access_token = None

    with get_db_connection() as conn:
        session = conn.execute("""
            SELECT
                s.id,
                s.user_id,
                u.is_verified,
                u.account_status,
                u.restricted_features,
                u.restriction_reason,
                u.restriction_message,
                u.restricted_at,
                u.restriction_expires_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.refresh_token_hash = %s
            AND s.revoked_at IS NULL
            FOR UPDATE OF s, u
        """, (token_hash,)).fetchone()

        if not session:
            account_error = (401, "SESSION_REVOKED")

        else:
            expires_at = session["restriction_expires_at"]

            if (
                session["account_status"] != "active"
                and expires_at
                and expires_at <= datetime.now(timezone.utc)
            ):
                conn.execute("""
                    UPDATE users
                    SET account_status = 'active',
                        restriction_reason = NULL,
                        restriction_message = NULL,
                        restricted_at = NULL,
                        restriction_expires_at = NULL
                    WHERE id = %s
                """, (session["user_id"],))

                session["account_status"] = "active"
                session["restriction_reason"] = None
                session["restriction_message"] = None
                session["restricted_at"] = None
                session["restriction_expires_at"] = None

            if session["account_status"] != "active":
                account_error = (
                    403,
                    get_account_restriction_details(session)
                )

            elif not session["is_verified"]:
                conn.execute("""
                    UPDATE user_sessions
                    SET revoked_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                    AND revoked_at IS NULL
                """, (session["id"],))

                account_error = (
                    403,
                    "Please verify your email address."
                )

            else:
                conn.execute("""
                    UPDATE user_sessions
                    SET refresh_token_hash = %s,
                        last_used_at = CURRENT_TIMESTAMP
                    WHERE id = %s
                """, (
                    hash_refresh_token(new_refresh_token),
                    session["id"]
                ))

                new_access_token = create_access_token(
                    session["user_id"],
                    session["id"]
                )

    if account_error:
        raise HTTPException(
            status_code=account_error[0],
            detail=account_error[1]
        )

    return {
        "success": True,
        "access_token": new_access_token,
        "refresh_token": new_refresh_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_MINUTES * 60
    }


# ==================================================
# AURA LOGOUT
# ==================================================

@app.post("/auth/logout")
def logout_user(user=Depends(get_authenticated_user)):
    with get_db_connection() as conn:
        conn.execute("""
            UPDATE user_sessions
            SET revoked_at = CURRENT_TIMESTAMP
            WHERE id = %s
            AND user_id = %s
            AND revoked_at IS NULL
        """, (user["session_id"], user["id"]))

    return {
        "success": True,
        "message": "You have been logged out."
    }


# ==================================================
# BLAZE ADMIN AUTHENTICATION
# ==================================================

def create_admin_access_token(admin_id, role):
    now = datetime.now(timezone.utc)

    payload = {
        "sub": admin_id,
        "type": "blaze_admin",
        "role": role,
        "iat": now,
        "exp": now + timedelta(minutes=ADMIN_TOKEN_MINUTES)
    }

    return jwt.encode(
        payload,
        get_jwt_secret(),
        algorithm=JWT_ALGORITHM
    )


def get_current_admin(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)
):
    try:
        payload = jwt.decode(
            credentials.credentials,
            get_jwt_secret(),
            algorithms=[JWT_ALGORITHM]
        )

        admin_id = payload.get("sub")

        if not admin_id or payload.get("type") != "blaze_admin":
            raise HTTPException(
                status_code=401,
                detail="A valid BLAZE administrator token is required."
            )

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="Administrator session expired. Log in again."
        )

    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401,
            detail="Invalid administrator token."
        )

    with get_db_connection() as conn:
        admin = conn.execute("""
            SELECT id, email, display_name, role, is_active
            FROM blaze_admins
            WHERE id = %s
        """, (admin_id,)).fetchone()

    if not admin or not admin["is_active"]:
        raise HTTPException(
            status_code=403,
            detail="Administrator account is inactive or unavailable."
        )

    return admin


def require_admin_permission(permission):
    def dependency(admin=Depends(get_current_admin)):
        permissions = ADMIN_ROLES.get(admin["role"], set())

        if permission not in permissions:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to perform this action."
            )

        return admin

    return dependency


def write_admin_log(
    conn,
    admin_id,
    action,
    target_user_id=None,
    details=None
):
    conn.execute("""
        INSERT INTO blaze_admin_logs (
            admin_id, action, target_user_id, details
        )
        VALUES (%s, %s, %s, %s::jsonb)
    """, (
        admin_id,
        action,
        target_user_id,
        json.dumps(details or {})
    ))


# ==================================================
# BLAZE FIRST ADMIN SETUP
# ==================================================

@app.post("/blaze/bootstrap")
def blaze_bootstrap(
    request: AdminBootstrapRequest,
    x_blaze_bootstrap_secret: str = Header(...)
):
    expected_secret = os.environ.get("BLAZE_BOOTSTRAP_SECRET")

    if not expected_secret or len(expected_secret) < 32:
        raise HTTPException(
            status_code=503,
            detail="Administrator bootstrap is not configured."
        )

    if not hmac.compare_digest(
        x_blaze_bootstrap_secret,
        expected_secret
    ):
        raise HTTPException(
            status_code=403,
            detail="Invalid bootstrap authorization."
        )

    email = str(request.email).strip().lower()

    with get_db_connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(7823419)")

        count = conn.execute("""
            SELECT COUNT(*) AS total
            FROM blaze_admins
        """).fetchone()["total"]

        if count > 0:
            raise HTTPException(
                status_code=403,
                detail="BLAZE administrator setup has already been completed."
            )

        admin_id = str(uuid.uuid4())

        conn.execute("""
            INSERT INTO blaze_admins (
                id, email, password_hash, display_name, role
            )
            VALUES (%s, %s, %s, %s, 'super_admin')
        """, (
            admin_id,
            email,
            password_hash.hash(request.password),
            request.display_name.strip()
        ))

        write_admin_log(
            conn,
            admin_id,
            "initial_admin_created",
            details={"role": "super_admin"}
        )

    return {
        "success": True,
        "message": "BLAZE administrator created. You can now log in."
    }


# ==================================================
# BLAZE ADMIN LOGIN
# ==================================================

@app.post("/blaze/login")
def blaze_login(request: AdminLoginRequest):
    email = str(request.email).strip().lower()

    with get_db_connection() as conn:
        admin = conn.execute("""
            SELECT id, email, display_name, password_hash, role, is_active
            FROM blaze_admins
            WHERE email = %s
        """, (email,)).fetchone()

    if not admin or not password_hash.verify(
        request.password,
        admin["password_hash"]
    ):
        raise HTTPException(
            status_code=401,
            detail="Incorrect administrator email or password."
        )

    if not admin["is_active"]:
        raise HTTPException(
            status_code=403,
            detail="This administrator account is inactive."
        )

    token = create_admin_access_token(admin["id"], admin["role"])

    return {
        "success": True,
        "access_token": token,
        "token_type": "bearer",
        "expires_in": ADMIN_TOKEN_MINUTES * 60,
        "admin": {
            "id": admin["id"],
            "email": admin["email"],
            "display_name": admin["display_name"],
            "role": admin["role"]
        }
    }


@app.get("/blaze/me")
def blaze_me(admin=Depends(get_current_admin)):
    return {
        "success": True,
        "admin": {
            "id": admin["id"],
            "email": admin["email"],
            "display_name": admin["display_name"],
            "role": admin["role"]
        },
        "permissions": sorted(
            ADMIN_ROLES.get(admin["role"], set())
        )
    }


# ==================================================
# BLAZE DASHBOARD OVERVIEW
# ==================================================

@app.get("/blaze/dashboard")
def blaze_dashboard(
    admin=Depends(require_admin_permission("users.read"))
):
    with get_db_connection() as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS count FROM users"
        ).fetchone()["count"]

        verified = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users WHERE is_verified = TRUE
        """).fetchone()["count"]

        blocked = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users WHERE account_status = 'blocked'
        """).fetchone()["count"]

        suspended = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users WHERE account_status = 'suspended'
        """).fetchone()["count"]

        revoked = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users WHERE account_status = 'revoked'
        """).fetchone()["count"]

        disabled = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users WHERE account_status = 'disabled'
        """).fetchone()["count"]

        active = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users WHERE account_status = 'active'
        """).fetchone()["count"]

        admin_count = conn.execute("""
            SELECT COUNT(*) AS count
            FROM blaze_admins WHERE is_active = TRUE
        """).fetchone()["count"]

        active_sessions = conn.execute("""
            SELECT COUNT(*) AS count
            FROM user_sessions
            WHERE revoked_at IS NULL
        """).fetchone()["count"]

    return {
        "success": True,
        "statistics": {
            "total_users": total,
            "verified_users": verified,
            "active_users": active,
            "blocked_users": blocked,
            "suspended_users": suspended,
            "revoked_users": revoked,
            "disabled_users": disabled,
            "active_administrators": admin_count,
            "active_sessions": active_sessions
        }
    }


# ==================================================
# BLAZE USER MANAGEMENT
# ==================================================

@app.get("/blaze/users")
def blaze_list_users(
    search: str = Query(default="", max_length=100),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    admin=Depends(require_admin_permission("users.read"))
):
    search_value = f"%{search.strip()}%"

    with get_db_connection() as conn:
        users = conn.execute("""
            SELECT
                id,
                email,
                phone_number,
                display_name,
                is_verified,
                account_status,
                restricted_features,
                restriction_reason,
                restriction_message,
                restricted_at,
                restriction_expires_at,
                created_at
            FROM users
            WHERE COALESCE(email, '') ILIKE %s
               OR COALESCE(phone_number, '') ILIKE %s
               OR display_name ILIKE %s
            ORDER BY created_at DESC
            LIMIT %s OFFSET %s
        """, (
            search_value,
            search_value,
            search_value,
            limit,
            offset
        )).fetchall()

        total = conn.execute("""
            SELECT COUNT(*) AS count
            FROM users
            WHERE COALESCE(email, '') ILIKE %s
               OR COALESCE(phone_number, '') ILIKE %s
               OR display_name ILIKE %s
        """, (
            search_value,
            search_value,
            search_value
        )).fetchone()["count"]

    return {
        "success": True,
        "total": total,
        "limit": limit,
        "offset": offset,
        "users": users
    }


@app.get("/blaze/users/{user_id}")
def blaze_get_user(
    user_id: str,
    admin=Depends(require_admin_permission("users.read"))
):
    with get_db_connection() as conn:
        user = conn.execute("""
            SELECT
                id,
                email,
                phone_number,
                display_name,
                is_verified,
                account_status,
                restricted_features,
                restriction_reason,
                restriction_message,
                restricted_at,
                restriction_expires_at,
                created_at
            FROM users
            WHERE id = %s
        """, (user_id,)).fetchone()

        if user:
            session_stats = conn.execute("""
                SELECT
                    COUNT(*) FILTER (
                        WHERE revoked_at IS NULL
                    ) AS active_sessions,
                    COUNT(*) FILTER (
                        WHERE revoked_at IS NOT NULL
                    ) AS revoked_sessions
                FROM user_sessions
                WHERE user_id = %s
            """, (user_id,)).fetchone()
        else:
            session_stats = None

    if not user:
        raise HTTPException(
            status_code=404,
            detail="User not found."
        )

    return {
        "success": True,
        "user": user,
        "sessions": session_stats
    }


# ==================================================
# BLAZE REVOKE USER SESSIONS
# ==================================================

@app.post("/blaze/users/{user_id}/revoke-sessions")
def blaze_revoke_user_sessions(
    user_id: str,
    request: AccountActionRequest,
    admin=Depends(require_admin_permission("users.sessions"))
):
    with get_db_connection() as conn:
        user = conn.execute("""
            SELECT id
            FROM users
            WHERE id = %s
        """, (user_id,)).fetchone()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="User not found."
            )

        result = conn.execute("""
            UPDATE user_sessions
            SET revoked_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND revoked_at IS NULL
        """, (user_id,))

        revoked_count = result.rowcount

        write_admin_log(
            conn,
            admin["id"],
            "user_sessions_revoked",
            user_id,
            {
                "reason": request.reason,
                "revoked_sessions": revoked_count
            }
        )

    return {
        "success": True,
        "user_id": user_id,
        "revoked_sessions": revoked_count,
        "message": "All active sessions for this user have been revoked."
    }


# ==================================================
# BLAZE ACCOUNT STATUS MANAGEMENT
# ==================================================

def change_account_status(user_id, status, request, admin):
    if status not in ACCOUNT_STATUSES:
        raise HTTPException(
            status_code=400,
            detail="Invalid account status."
        )

    if status == "active":
        reason = None
        message = None
        restricted_at = None
        expires_at = None
    else:
        reason = request.reason.strip()
        message = request.message.strip()
        restricted_at = datetime.now(timezone.utc)
        expires_at = request.expires_at

        if expires_at:
            if expires_at.tzinfo is None:
                raise HTTPException(
                    status_code=400,
                    detail="Expiry date must include a timezone."
                )

            if expires_at <= restricted_at:
                raise HTTPException(
                    status_code=400,
                    detail="Restriction expiry must be in the future."
                )

    with get_db_connection() as conn:
        user = conn.execute("""
            SELECT id, account_status
            FROM users
            WHERE id = %s
            FOR UPDATE
        """, (user_id,)).fetchone()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="User not found."
            )

        conn.execute("""
            UPDATE users
            SET account_status = %s,
                restriction_reason = %s,
                restriction_message = %s,
                restricted_at = %s,
                restriction_expires_at = %s
            WHERE id = %s
        """, (
            status,
            reason,
            message,
            restricted_at,
            expires_at,
            user_id
        ))

        write_admin_log(
            conn,
            admin["id"],
            f"account_{status}",
            user_id,
            {
                "reason": reason,
                "message": message,
                "previous_status": user["account_status"],
                "new_status": status,
                "expires_at": serialize_datetime(expires_at)
            }
        )

    return {
        "success": True,
        "user_id": user_id,
        "account_status": status,
        "restriction_reason": reason,
        "restriction_message": message,
        "restricted_at": serialize_datetime(restricted_at),
        "restriction_expires_at": serialize_datetime(expires_at)
    }


@app.post("/blaze/users/{user_id}/block")
def blaze_block_user(
    user_id: str,
    request: AccountActionRequest,
    admin=Depends(require_admin_permission("users.block"))
):
    return change_account_status(user_id, "blocked", request, admin)


@app.post("/blaze/users/{user_id}/suspend")
def blaze_suspend_user(
    user_id: str,
    request: AccountActionRequest,
    admin=Depends(require_admin_permission("users.suspend"))
):
    return change_account_status(user_id, "suspended", request, admin)


@app.post("/blaze/users/{user_id}/revoke-access")
def blaze_revoke_user_access(
    user_id: str,
    request: AccountActionRequest,
    admin=Depends(require_admin_permission("users.block"))
):
    return change_account_status(user_id, "revoked", request, admin)


@app.post("/blaze/users/{user_id}/disable")
def blaze_disable_user(
    user_id: str,
    request: AccountActionRequest,
    admin=Depends(require_admin_permission("users.block"))
):
    return change_account_status(user_id, "disabled", request, admin)


@app.post("/blaze/users/{user_id}/restore")
def blaze_restore_user(
    user_id: str,
    request: AccountActionRequest,
    admin=Depends(require_admin_permission("users.restore"))
):
    return change_account_status(user_id, "active", request, admin)


# ==================================================
# BLAZE FEATURE RESTRICTIONS
# ==================================================

@app.put("/blaze/users/{user_id}/restriction")
def blaze_set_restriction(
    user_id: str,
    request: FeatureRestrictionRequest,
    admin=Depends(require_admin_permission("users.restrict"))
):
    feature = request.feature.strip()

    if feature not in ALLOWED_FEATURES:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unknown feature.",
                "allowed_features": sorted(ALLOWED_FEATURES)
            }
        )

    with get_db_connection() as conn:
        user = conn.execute("""
            SELECT restricted_features
            FROM users
            WHERE id = %s
        """, (user_id,)).fetchone()

        if not user:
            raise HTTPException(
                status_code=404,
                detail="User not found."
            )

        restrictions = user["restricted_features"] or []

        if request.restricted:
            if feature not in restrictions:
                restrictions.append(feature)
        else:
            restrictions = [
                item for item in restrictions
                if item != feature
            ]

        conn.execute("""
            UPDATE users
            SET restricted_features = %s::jsonb
            WHERE id = %s
        """, (
            json.dumps(restrictions),
            user_id
        ))

        write_admin_log(
            conn,
            admin["id"],
            "feature_restriction_changed",
            user_id,
            {
                "feature": feature,
                "restricted": request.restricted,
                "reason": request.reason
            }
        )

    return {
        "success": True,
        "user_id": user_id,
        "restricted_features": restrictions
    }


# ==================================================
# BLAZE ADMIN ACTIVITY LOGS
# ==================================================

@app.get("/blaze/logs")
def blaze_get_logs(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    admin=Depends(require_admin_permission("logs.read"))
):
    with get_db_connection() as conn:
        logs = conn.execute("""
            SELECT
                l.id,
                l.action,
                l.target_user_id,
                l.details,
                l.created_at,
                a.email AS administrator_email,
                a.display_name AS administrator_name
            FROM blaze_admin_logs l
            JOIN blaze_admins a ON a.id = l.admin_id
            ORDER BY l.created_at DESC
            LIMIT %s OFFSET %s
        """, (limit, offset)).fetchall()

    return {
        "success": True,
        "logs": logs
    }


# ==================================================
# EMAIL
# ==================================================

def mask_email(email):
    try:
        name, domain = email.split("@", 1)
        visible = name[:2] if len(name) > 2 else name[:1]
        return visible + "***@" + domain
    except Exception:
        return "unknown email"


def send_email(to_email, subject, html):
    api_key = os.environ.get("RESEND_API_KEY")
    from_email = os.environ.get("RESEND_FROM_EMAIL")

    if not api_key or not from_email:
        print("EMAIL ERROR: Resend configuration is missing.")
        raise RuntimeError("Email service is not configured.")

    try:
        response = requests.post(
            "https://api.resend.com/emails",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "from": from_email,
                "to": [to_email],
                "subject": subject,
                "html": html
            },
            timeout=20
        )

        if not response.ok:
            print(
                "RESEND DELIVERY ERROR:",
                response.status_code,
                response.text[:1000]
            )
            raise RuntimeError("Email could not be sent.")

        try:
            result = response.json()
            message_id = result.get("id", "unknown")
        except ValueError:
            message_id = "unknown"

        print(
            "EMAIL ACCEPTED BY RESEND:",
            mask_email(to_email),
            "MESSAGE ID:",
            message_id
        )

    except requests.RequestException as error:
        print("RESEND CONNECTION ERROR:", type(error).__name__)
        raise RuntimeError("Email service could not be reached.")


def send_verification_email(email, token):
    verification_url = (
        "https://aura-backend-zqgl.onrender.com"
        "/auth/verify-email?token=" + quote(token)
    )

    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:500px;margin:auto">
        <h2>Welcome to AURA</h2>
        <p>Please verify your email address to activate your account.</p>
        <p><a href="{verification_url}">Verify email</a></p>
        <p>This link expires in 24 hours.</p>
    </div>
    """

    send_email(email, "Verify your AURA account", html)


def send_password_reset_email(email, token):
    reset_url = (
        "https://aura-backend-zqgl.onrender.com"
        "/auth/reset-password?token=" + quote(token)
    )

    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:500px;margin:auto">
        <h2>AURA password reset</h2>
        <p>A password reset was requested for your account.</p>
        <p><a href="{reset_url}">Reset password</a></p>
        <p>This link expires in 30 minutes.</p>
    </div>
    """

    send_email(email, "Reset your AURA password", html)


# ==================================================
# EMAIL SIGN UP (PRESERVED)
# ==================================================

@app.post("/auth/signup")
def signup(request: SignupRequest):
    email = str(request.email).strip().lower()
    display_name = request.display_name.strip()

    if len(display_name) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid display name."
        )

    user_id = str(uuid.uuid4())
    hashed_password = password_hash.hash(request.password)
    verification_token = secrets.token_urlsafe(32)

    with get_db_connection() as conn:
        existing = conn.execute("""
            SELECT id FROM users WHERE email = %s
        """, (email,)).fetchone()

        if existing:
            raise HTTPException(
                status_code=409,
                detail=(
                    "An account with this email already exists. "
                    "If it is not verified, use the resend verification option."
                )
            )

        conn.execute("""
            INSERT INTO users (
                id, email, display_name, password_hash, is_verified
            )
            VALUES (%s, %s, %s, %s, FALSE)
        """, (
            user_id,
            email,
            display_name,
            hashed_password
        ))

        conn.execute("""
            INSERT INTO email_verification_tokens (
                user_id, token_hash, expires_at
            )
            VALUES (%s, %s, %s)
        """, (
            user_id,
            hash_token(verification_token),
            datetime.now(timezone.utc)
            + timedelta(minutes=EMAIL_VERIFICATION_MINUTES)
        ))

    try:
        send_verification_email(email, verification_token)
    except Exception as error:
        print(
            "SIGNUP VERIFICATION EMAIL FAILED:",
            type(error).__name__
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Your account was created, but the verification email "
                "could not be sent. Use the resend verification option "
                "to receive a new email."
            )
        )

    return {
        "success": True,
        "message": "Account created. Check your email to verify it."
    }


# ==================================================
# PHONE SIGNUP - SEND OTP
# ==================================================

@app.post("/auth/send-otp")
def send_phone_otp(request: SendPhoneOTPRequest):

    phone_number = normalize_ghana_phone_number(
        request.phone_number
    )

    email = str(request.email).strip().lower()

    account_error = None

    with get_db_connection() as conn:

        # Prevent simultaneous signup requests for the same phone.
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (phone_number,)
        )

        # Check existing phone number.
        existing_phone = conn.execute("""
            SELECT id
            FROM users
            WHERE phone_number = %s
        """, (phone_number,)).fetchone()

        if existing_phone:
            account_error = (
                409,
                "This phone number is already registered."
            )

        else:

            # Check existing email address.
            existing_email = conn.execute("""
                SELECT id
                FROM users
                WHERE LOWER(email) = %s
            """, (email,)).fetchone()

            if existing_email:
                account_error = (
                    409,
                    "This email address is already registered. "
                    "If the account is not verified, use the "
                    "resend verification option."
                )

            else:

                # Prevent the same email being used by another
                # pending phone signup.
                pending_email = conn.execute("""
                    SELECT phone_number
                    FROM pending_phone_signups
                    WHERE LOWER(email) = %s
                      AND phone_number <> %s
                """, (
                    email,
                    phone_number
                )).fetchone()

                if pending_email:
                    account_error = (
                        409,
                        "This email address is already being used "
                        "for another pending signup."
                    )

        if not account_error:

            pending = conn.execute("""
                SELECT created_at, last_sent_at, send_count
                FROM pending_phone_signups
                WHERE phone_number = %s
                FOR UPDATE
            """, (phone_number,)).fetchone()

            # 60-second cooldown.
            if pending:

                cooldown = conn.execute("""
                    SELECT (
                        NOW() < %s + INTERVAL '60 seconds'
                    ) AS active
                """, (
                    pending["last_sent_at"],
                )).fetchone()["active"]

                if cooldown:
                    account_error = (
                        429,
                        "Please wait 60 seconds before requesting another code."
                    )

            # Maximum five requests per hour.
            if not account_error and pending:

                recent = conn.execute("""
                    SELECT (
                        %s > NOW() - INTERVAL '1 hour'
                    ) AS active
                """, (
                    pending["created_at"],
                )).fetchone()["active"]

                if recent and pending["send_count"] >= 5:
                    account_error = (
                        429,
                        "Too many verification requests. Try again later."
                    )

            # Send SMS OTP.
            if not account_error:

                try:
                    send_arkesel_otp(phone_number)

                except HTTPException as error:
                    account_error = (
                        error.status_code,
                        error.detail
                    )

                except Exception:
                    account_error = (
                        502,
                        "Could not send the verification code. Please try again."
                    )

            # Save pending signup.
            if not account_error:

                conn.execute("""
                    INSERT INTO pending_phone_signups (
                        phone_number,
                        display_name,
                        email,
                        password_hash,
                        expires_at,
                        created_at,
                        last_sent_at,
                        send_count,
                        attempts
                    )
                    VALUES (
                        %s, %s, %s, %s,
                        NOW() + INTERVAL '5 minutes',
                        NOW(), NOW(), 1, 0
                    )
                    ON CONFLICT (phone_number)
                    DO UPDATE SET

                        display_name = EXCLUDED.display_name,

                        email = EXCLUDED.email,

                        password_hash = EXCLUDED.password_hash,

                        expires_at = NOW() + INTERVAL '5 minutes',

                        send_count = CASE
                            WHEN pending_phone_signups.created_at
                                < NOW() - INTERVAL '1 hour'
                            THEN 1
                            ELSE pending_phone_signups.send_count + 1
                        END,

                        created_at = CASE
                            WHEN pending_phone_signups.created_at
                                < NOW() - INTERVAL '1 hour'
                            THEN NOW()
                            ELSE pending_phone_signups.created_at
                        END,

                        last_sent_at = NOW(),

                        attempts = 0

                """, (
                    phone_number,
                    request.display_name.strip(),
                    email,
                    password_hash.hash(request.password)
                ))

    if account_error:

        raise HTTPException(
            status_code=account_error[0],
            detail=account_error[1]
        )

    return {
        "success": True,
        "message": "Verification code sent."
    }

# ==================================================
# PHONE SIGNUP - VERIFY OTP
# ==================================================

@app.post("/auth/verify-otp")
def verify_phone_otp(request: VerifyPhoneOTPRequest):

    phone_number = normalize_ghana_phone_number(
        request.phone_number
    )

    if not request.code.isdigit() or len(request.code) != 6:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid 6-digit verification code."
        )

    account_error = None
    account_created = False
    verification_email = None
    verification_token = None

    with get_db_connection() as conn:

        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (phone_number,)
        )

        pending = conn.execute("""
            SELECT *
            FROM pending_phone_signups
            WHERE phone_number = %s
            FOR UPDATE
        """, (phone_number,)).fetchone()

        if not pending:

            account_error = (
                404,
                "No pending signup found. Request a new code."
            )

        elif pending["expires_at"] <= datetime.now(timezone.utc):

            conn.execute("""
                DELETE FROM pending_phone_signups
                WHERE phone_number = %s
            """, (phone_number,))

            account_error = (
                400,
                "Verification code expired. Request a new one."
            )

        elif pending["attempts"] >= 5:

            account_error = (
                429,
                "Too many incorrect attempts. Request a new code."
            )

        elif not pending["email"]:

            account_error = (
                400,
                "Your pending signup has no email address. "
                "Please start signup again."
            )

        else:

            email = pending["email"].strip().lower()

            existing_user = conn.execute("""
                SELECT id
                FROM users
                WHERE phone_number = %s
                   OR LOWER(email) = %s
            """, (
                phone_number,
                email
            )).fetchone()

            if existing_user:

                conn.execute("""
                    DELETE FROM pending_phone_signups
                    WHERE phone_number = %s
                """, (phone_number,))

                account_error = (
                    409,
                    "This phone number or email address is already registered."
                )

            else:

                try:

                    valid = verify_arkesel_otp(
                        phone_number,
                        request.code
                    )

                except HTTPException as error:

                    account_error = (
                        error.status_code,
                        error.detail
                    )

                    valid = False

                except Exception:

                    account_error = (
                        503,
                        "Verification service is temporarily unavailable."
                    )

                    valid = False

                if not account_error and not valid:

                    conn.execute("""
                        UPDATE pending_phone_signups
                        SET attempts = attempts + 1
                        WHERE phone_number = %s
                    """, (phone_number,))

                    account_error = (
                        400,
                        "Incorrect verification code."
                    )

                elif not account_error and valid:

                    user_id = str(uuid.uuid4())

                    verification_token = secrets.token_urlsafe(32)

                    verification_email = email

                    # Create account, but do not activate it yet.
                    conn.execute("""
                        INSERT INTO users (
                            id,
                            email,
                            phone_number,
                            display_name,
                            password_hash,
                            is_verified
                        )
                        VALUES (%s, %s, %s, %s, %s, FALSE)
                    """, (
                        user_id,
                        email,
                        phone_number,
                        pending["display_name"],
                        pending["password_hash"]
                    ))

                    # Store hashed email verification token.
                    conn.execute("""
                        INSERT INTO email_verification_tokens (
                            user_id,
                            token_hash,
                            expires_at
                        )
                        VALUES (%s, %s, %s)
                    """, (
                        user_id,
                        hash_token(verification_token),
                        datetime.now(timezone.utc)
                        + timedelta(
                            minutes=EMAIL_VERIFICATION_MINUTES
                        )
                    ))

                    # Remove pending signup.
                    conn.execute("""
                        DELETE FROM pending_phone_signups
                        WHERE phone_number = %s
                    """, (phone_number,))

                    account_created = True

    if account_error:

        raise HTTPException(
            status_code=account_error[0],
            detail=account_error[1]
        )

    if account_created:

        try:

            send_verification_email(
                verification_email,
                verification_token
            )

        except Exception as error:

            print(
                "PHONE SIGNUP VERIFICATION EMAIL FAILED:",
                type(error).__name__
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "Your phone number was verified and your account "
                    "was created, but the verification email could not "
                    "be sent. Use the resend verification option."
                )
            )

    return {
        "success": account_created,
        "message": (
            "Phone number verified. Your account was created. "
            "Check your email and click the verification link "
            "before logging in."
        )
    }

# ==================================================
# RESEND VERIFICATION EMAIL
# ==================================================

@app.post("/auth/resend-verification")
def resend_verification_email(request: ResendVerificationRequest):
    email = str(request.email).strip().lower()

    with get_db_connection() as conn:
        user = conn.execute("""
            SELECT id, email, is_verified
            FROM users
            WHERE email = %s
        """, (email,)).fetchone()

        if not user or user["is_verified"]:
            return {
                "success": True,
                "message": (
                    "If an unverified account exists with that email, "
                    "a verification email will be sent."
                )
            }

        verification_token = secrets.token_urlsafe(32)

        conn.execute("""
            UPDATE email_verification_tokens
            SET used_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND used_at IS NULL
        """, (user["id"],))

        conn.execute("""
            INSERT INTO email_verification_tokens (
                user_id, token_hash, expires_at
            )
            VALUES (%s, %s, %s)
        """, (
            user["id"],
            hash_token(verification_token),
            datetime.now(timezone.utc)
            + timedelta(minutes=EMAIL_VERIFICATION_MINUTES)
        ))

    try:
        send_verification_email(email, verification_token)
    except Exception as error:
        print("RESEND VERIFICATION FAILED:", type(error).__name__)
        raise HTTPException(
            status_code=503,
            detail="The verification email could not be sent. Please try again later."
        )

    return {
        "success": True,
        "message": "A new verification email has been sent. Check your inbox."
    }


# ==================================================
# VERIFY EMAIL
# ==================================================

@app.get("/auth/verify-email")
def verify_email(token: str = Query(...)):
    if len(token) > 500:
        raise HTTPException(
            status_code=400,
            detail="Invalid verification link."
        )

    with get_db_connection() as conn:
        record = conn.execute("""
            SELECT id, user_id
            FROM email_verification_tokens
            WHERE token_hash = %s
            AND used_at IS NULL
            AND expires_at > CURRENT_TIMESTAMP
            FOR UPDATE
        """, (hash_token(token),)).fetchone()

        if not record:
            raise HTTPException(
                status_code=400,
                detail="This verification link is invalid or expired."
            )

        conn.execute("""
            UPDATE users
            SET is_verified = TRUE
            WHERE id = %s
        """, (record["user_id"],))

        conn.execute("""
            UPDATE email_verification_tokens
            SET used_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND used_at IS NULL
        """, (record["user_id"],))

    return {
        "success": True,
        "message": "Your AURA email has been verified. You can now log in."
    }


# ==================================================
# USER LOGIN - EMAIL OR PHONE NUMBER
# ==================================================

@app.post("/auth/login")
def login(request: LoginRequest):
    has_email = request.email is not None
    has_phone = bool(request.phone_number and request.phone_number.strip())

    if has_email == has_phone:
        raise HTTPException(
            status_code=400,
            detail="Enter either your email address or phone number."
        )

    if has_email:
        login_value = str(request.email).strip().lower()
        login_column = "email"
        login_label = "email or phone number"
    else:
        login_value = normalize_ghana_phone_number(request.phone_number)
        login_column = "phone_number"
        login_label = "phone number or password"

    account_error = None
    user = None
    access_token = None
    refresh_token = None

    login_condition = (
        "LOWER(email) = %s"
        if has_email
        else "phone_number = %s"
    )

    with get_db_connection() as conn:
        user = conn.execute(f"""
            SELECT
                id,
                email,
                phone_number,
                display_name,
                password_hash,
                is_verified,
                account_status,
                restricted_features,
                restriction_reason,
                restriction_message,
                restricted_at,
                restriction_expires_at
            FROM users
            WHERE {login_condition}
            FOR UPDATE
        """, (login_value,)).fetchone()

        if not user or not password_hash.verify(
            request.password,
            user["password_hash"]
        ):            account_error = (
                401,
                f"Incorrect {login_label}."
            )

        else:
            expires_at = user["restriction_expires_at"]

            if (
                user["account_status"] != "active"
                and expires_at
                and expires_at <= datetime.now(timezone.utc)
            ):
                conn.execute("""
                    UPDATE users
                    SET account_status = 'active',
                        restriction_reason = NULL,
                        restriction_message = NULL,
                        restricted_at = NULL,
                        restriction_expires_at = NULL
                    WHERE id = %s
                """, (user["id"],))

                user["account_status"] = "active"
                user["restriction_reason"] = None
                user["restriction_message"] = None
                user["restricted_at"] = None
                user["restriction_expires_at"] = None

            if user["account_status"] != "active":
                account_error = (
                    403,
                    get_account_restriction_details(user)
                )

            elif not user["is_verified"]:
                account_error = (
                    403,
                    "Please verify your email before logging in."
                )

            else:
                access_token, refresh_token = create_user_session(
                    conn,
                    user["id"]
                )

    if account_error:
        raise HTTPException(
            status_code=account_error[0],
            detail=account_error[1]
        )

    return {
        "success": True,
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_MINUTES * 60,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "phone_number": user["phone_number"],
            "display_name": user["display_name"],
            "account_status": user["account_status"],
            "restricted_features": user["restricted_features"],
            "restriction_reason": user["restriction_reason"],
            "restriction_message": user["restriction_message"],
            "restricted_at": serialize_datetime(user["restricted_at"]),
            "restriction_expires_at": serialize_datetime(
                user["restriction_expires_at"]
            )
        }
    }


# ==================================================
# CURRENT ACCOUNT
# ==================================================

@app.get("/auth/me")
def get_me(user=Depends(get_current_user)):
    return {
        "success": True,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "phone_number": user["phone_number"],
            "display_name": user["display_name"],
            "account_status": user["account_status"],
            "restricted_features": user["restricted_features"],
            "restriction_reason": user["restriction_reason"],
            "restriction_message": user["restriction_message"],
            "restricted_at": serialize_datetime(user["restricted_at"]),
            "restriction_expires_at": serialize_datetime(
                user["restriction_expires_at"]
            )
        }
    }


# ==================================================
# FORGOT PASSWORD
# ==================================================

@app.post("/auth/forgot-password")
def forgot_password(request: ForgotPasswordRequest):
    email = str(request.email).strip().lower()

    with get_db_connection() as conn:
        user = conn.execute("""
            SELECT id, email
            FROM users
            WHERE email = %s AND is_verified = TRUE
        """, (email,)).fetchone()

        reset_token = None

        if user:
            reset_token = secrets.token_urlsafe(32)

            conn.execute("""
                UPDATE password_reset_tokens
                SET used_at = CURRENT_TIMESTAMP
                WHERE user_id = %s AND used_at IS NULL
            """, (user["id"],))

            conn.execute("""
                INSERT INTO password_reset_tokens (
                    user_id, token_hash, expires_at
                )
                VALUES (%s, %s, %s)
            """, (
                user["id"],
                hash_token(reset_token),
                datetime.now(timezone.utc)
                + timedelta(minutes=PASSWORD_RESET_MINUTES)
            ))

    if user and reset_token:
        try:
            send_password_reset_email(email, reset_token)
        except Exception as error:
            print("PASSWORD RESET EMAIL FAILED:", type(error).__name__)

    return {
        "success": True,
        "message": "If an account exists with that email, password reset instructions will be sent."
    }


# ==================================================
# RESET PASSWORD PAGE
# ==================================================

@app.get("/auth/reset-password", response_class=HTMLResponse)
def password_reset_page(token: str = Query(...)):
    if len(token) > 500:
        raise HTTPException(
            status_code=400,
            detail="Invalid password reset link."
        )

    page = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AURA - Reset Password</title>
        <style>
            body {
                margin: 0;
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                background: #071426;
                color: white;
                font-family: Arial, sans-serif;
            }
            .container {
                box-sizing: border-box;
                width: 85%;
                max-width: 380px;
                padding: 28px;
                background: #12233A;
                border-radius: 18px;
                text-align: center;
            }
            h1 { color: #398BEB; }
            input {
                box-sizing: border-box;
                width: 100%;
                padding: 14px;
                margin: 10px 0;
                border: 1px solid #34516F;
                border-radius: 9px;
                background: #081426;
                color: white;
            }
            button {
                width: 100%;
                padding: 14px;
                margin-top: 12px;
                border: none;
                border-radius: 9px;
                background: #398BEB;
                color: white;
                font-weight: bold;
                cursor: pointer;
            }
            #message { margin-top: 15px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>AURA</h1>
            <h2>Reset your password</h2>
            <p>Enter your new password below.</p>
            <form id="resetForm">
                <input
                    type="password"
                    id="password"
                    placeholder="New password"
                    minlength="10"
                    maxlength="128"
                    required
                >
                <input
                    type="password"
                    id="confirmPassword"
                    placeholder="Confirm new password"
                    minlength="10"
                    maxlength="128"
                    required
                >
                <button type="submit">Reset Password</button>
            </form>
            <p id="message"></p>
        </div>
        <script>
            const token = __TOKEN__;

            document.getElementById("resetForm").addEventListener(
                "submit",
                async (event) => {
                    event.preventDefault();

                    const password =
                        document.getElementById("password").value;

                    const confirmPassword =
                        document.getElementById("confirmPassword").value;

                    const message =
                        document.getElementById("message");

                    if (password.length < 10) {
                        message.textContent =
                            "Password must contain at least 10 characters.";
                        return;
                    }

                    if (password.length > 128) {
                        message.textContent =
                            "Password must not exceed 128 characters.";
                        return;
                    }

                    if (password !== confirmPassword) {
                        message.textContent = "Passwords do not match.";
                        return;
                    }

                    message.textContent = "Updating password...";

                    try {
                        const response = await fetch(
                            "/auth/reset-password",
                            {
                                method: "POST",
                                headers: {
                                    "Content-Type": "application/json"
                                },
                                body: JSON.stringify({
                                    token: token,
                                    new_password: password
                                })
                            }
                        );

                        const data = await response.json();

                        if (response.ok) {
                            message.textContent =
                                "Password reset successful. You can now log in to AURA.";

                            document.getElementById(
                                "resetForm"
                            ).style.display = "none";
                        } else {
                            message.textContent =
                                typeof data.detail === "string"
                                ? data.detail
                                : "Password reset failed. Your link may have expired.";
                        }
                    } catch (error) {
                        message.textContent =
                            "Connection error. Please try again.";
                    }
                }
            );
        </script>
    </body>
    </html>
    """

    return HTMLResponse(
        content=page.replace("__TOKEN__", json.dumps(token))
    )


# ==================================================
# RESET PASSWORD
# ==================================================

@app.post("/auth/reset-password")
def reset_password(request: ResetPasswordRequest):
    with get_db_connection() as conn:
        record = conn.execute("""
            SELECT id, user_id
            FROM password_reset_tokens
            WHERE token_hash = %s
            AND used_at IS NULL
            AND expires_at > CURRENT_TIMESTAMP
            FOR UPDATE
        """, (hash_token(request.token),)).fetchone()

        if not record:
            raise HTTPException(
                status_code=400,
                detail="This password reset link is invalid or expired."
            )

        conn.execute("""
            UPDATE users
            SET password_hash = %s
            WHERE id = %s
        """, (
            password_hash.hash(request.new_password),
            record["user_id"]
        ))

        conn.execute("""
            UPDATE password_reset_tokens
            SET used_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND used_at IS NULL
        """, (record["user_id"],))

        conn.execute("""
            UPDATE user_sessions
            SET revoked_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND revoked_at IS NULL
        """, (record["user_id"],))

    return {
        "success": True,
        "message": "Your password has been changed. Please log in again."
    }


# ==================================================
# WEB SEARCH
# ==================================================

def search_web(query):
    api_key = os.environ.get("TAVILY_API_KEY")

    if not api_key:
        return []

    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 5
            },
            timeout=15
        )

        response.raise_for_status()
        results = []

        for item in response.json().get("results", []):
            url = item.get("url", "")

            if not url.startswith(("https://", "http://")):
                continue

            results.append({
                "title": item.get("title") or "Website",
                "url": url,
                "content": item.get("content", "")
            })

        return results

    except requests.RequestException as error:
        print("WEB SEARCH ERROR:", type(error).__name__)
        return []


# ==================================================
# VIDEO UPLOAD
# ==================================================

@app.post("/videos/upload")
def upload_video(
    file: UploadFile = File(...),
    conversation_id: str = Form(...),
    user=Depends(get_current_user)
):
    require_feature(user, "video_upload")

    user_id = user["id"]
    validate_user_and_conversation(user_id, conversation_id)

    mime_type = (file.content_type or "").lower()

    if mime_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    temporary_path = None

    try:
        total_size = 0

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temporary_file:
            temporary_path = temporary_file.name

            while True:
                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_VIDEO_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video must be 100 MB or smaller."
                    )

                temporary_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The video is empty."
            )

        uploaded_file = client.files.upload(file=temporary_path)
        start_time = time.time()

        while True:
            state_name = (
                uploaded_file.state.name
                if uploaded_file.state is not None
                else "PROCESSING"
            )

            if state_name == "ACTIVE":
                break

            if state_name == "FAILED":
                raise HTTPException(
                    status_code=500,
                    detail="Gemini could not process this video."
                )

            if time.time() - start_time > 240:
                raise HTTPException(
                    status_code=504,
                    detail="Video processing took too long."
                )

            time.sleep(5)
            uploaded_file = client.files.get(name=uploaded_file.name)

        video_id = str(uuid.uuid4())

        with get_db_connection() as conn:
            conn.execute("""
                INSERT INTO conversations (
                    user_id, conversation_id, title
                )
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id, conversation_id)
                DO UPDATE SET updated_at = CURRENT_TIMESTAMP
            """, (
                user_id,
                conversation_id,
                "Video conversation"
            ))

            conn.execute("""
                INSERT INTO aura_videos (
                    id, user_id, conversation_id,
                    gemini_file_name, gemini_file_uri, mime_type
                )
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                video_id,
                user_id,
                conversation_id,
                uploaded_file.name,
                uploaded_file.uri,
                mime_type
            ))

        return {
            "success": True,
            "video_id": video_id,
            "mime_type": mime_type,
            "message": "Video uploaded and processed successfully."
        }

    except HTTPException:
        raise

    except Exception as error:
        print("VIDEO UPLOAD ERROR:", type(error).__name__)
        raise HTTPException(
            status_code=500,
            detail="Video upload failed. Please try again."
        )

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)

        file.file.close()

# ==================================================
# SUGGESTED FOLLOW-UP QUESTIONS
# ==================================================

def generate_follow_up_questions(conversation_contents, answer):
    try:
        prompt = f"""
Based on the conversation and AURA's latest answer below,
suggest exactly TWO useful questions the user might naturally
want to ask next.

Requirements:
- Both questions must be relevant to the conversation.
- Each question must explore a useful next step or related detail.
- Avoid repeating the original question.
- Keep each question short and natural.
- Do not include numbering or explanations.
- Return valid JSON only.

AURA's latest answer:
{answer}

Return this exact JSON structure:
{{
    "questions": [
        "First suggested question?",
        "Second suggested question?"
    ]
}}
"""

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=conversation_contents + [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prompt)]
                )
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                max_output_tokens=150
            )
        )

        data = json.loads(response.text or "{}")
        questions = data.get("questions", [])

        if not isinstance(questions, list):
            return []

        questions = [
            item.strip()
            for item in questions
            if isinstance(item, str) and item.strip()
        ]

        return questions[:2] if len(questions) >= 2 else []

    except Exception as error:
        print(
            "FOLLOW-UP GENERATION ERROR:",
            type(error).__name__
        )
        return []




# ==================================================
# CHAT
# ==================================================

@app.post("/chat")
def chat(
    request: ChatRequest,
    user=Depends(get_current_user)
):
    require_feature(user, "chat")

    user_id = user["id"]
    question = request.message.strip()

    validate_user_and_conversation(
        user_id,
        request.conversation_id
    )

    if (
        not question
        and not request.image_base64
        and not request.images
        and not request.video_ids
    ):
        raise HTTPException(
            status_code=400,
            detail="Enter a message or upload media."
        )

    # ==============================================
    # IMAGES
    # ==============================================

    image_parts = []
    images_to_process = list(request.images)

    if request.image_base64:
        images_to_process.insert(0, {
            "image_base64": request.image_base64,
            "image_mime_type": request.image_mime_type
        })

    if len(images_to_process) > 5:
        raise HTTPException(
            status_code=400,
            detail="You can upload a maximum of 5 images."
        )

    for image in images_to_process:
        mime_type = image.get("image_mime_type")
        image_data = image.get("image_base64", "")

        if mime_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image type."
            )

        if len(image_data) > 14_000_000:
            raise HTTPException(
                status_code=413,
                detail="One of the images is too large."
            )

        try:
            image_bytes = base64.b64decode(
                image_data,
                validate=True
            )

            if len(image_bytes) > MAX_IMAGE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Each image must be 10 MB or smaller."
                )

            image_parts.append(
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type
                )
            )

        except (binascii.Error, ValueError):
            raise HTTPException(
                status_code=400,
                detail="Invalid image data."
            )

    # ==============================================
    # VIDEOS
    # ==============================================

    if len(request.video_ids) > 2:
        raise HTTPException(
            status_code=400,
            detail="You can upload a maximum of 2 videos."
        )

    video_parts = []

    if request.video_ids:
        video_ids = list(dict.fromkeys(request.video_ids))

        with get_db_connection() as conn:
            video_rows = conn.execute("""
                SELECT id, gemini_file_uri, mime_type
                FROM aura_videos
                WHERE id = ANY(%s)
                AND user_id = %s
                AND conversation_id = %s
            """, (
                video_ids,
                user_id,
                request.conversation_id
            )).fetchall()

        if len(video_rows) != len(video_ids):
            raise HTTPException(
                status_code=404,
                detail="One or more videos could not be found."
            )

        for video in video_rows:
            video_parts.append(
                types.Part.from_uri(
                    file_uri=video["gemini_file_uri"],
                    mime_type=video["mime_type"]
                )
            )

    # ==============================================
    # DEFAULT MEDIA QUESTIONS
    # ==============================================

    if not question:
        if video_parts and image_parts:
            question = "Please analyse the uploaded images and videos."
        elif video_parts:
            question = "Please describe and analyse this video."
        else:
            question = "Please describe these images."

    # ==============================================
    # WEB SEARCH
    # ==============================================

    question_lower = question.lower()

    search_terms = [
        "president", "prime minister", "latest",
        "current", "today", "news", "weather",
        "price", "2026", "recent", "who won",
        "dead", "died", "death", "alive",
        "bronson reed", "results", "update"
    ]

    question_starts = (
        "who ", "what ", "when ", "where ",
        "which ", "is ", "are ", "did ",
        "does ", "do ", "has ", "have ",
        "can ", "why ", "how "
    )

    should_search = (
        "?" in question
        or question_lower.startswith(question_starts)
        or any(term in question_lower for term in search_terms)
    )

    search_results = search_web(question) if should_search else []
    user_message = question

    if search_results:
        search_context = "\n\n".join(
            f"Title: {item['title']}\nContent: {item['content']}"
            for item in search_results
        )

        user_message += (
            "\n\nVerified web information:\n"
            + search_context
            + "\n\nUse this information accurately. "
            "Do not mention or list the sources."
        )

    sources = [
        {
            "title": item["title"],
            "url": item["url"]
        }
        for item in search_results
    ]

    # ==============================================
    # USER CONTENT
    # ==============================================

    user_parts = [types.Part.from_text(text=user_message)]
    user_parts.extend(image_parts)
    user_parts.extend(video_parts)

    # ==============================================
    # CONVERSATION HISTORY
    # ==============================================

    with get_db_connection() as conn:
        rows = conn.execute("""
            SELECT role, content
            FROM chat_messages
            WHERE user_id = %s
            AND conversation_id = %s
            ORDER BY id DESC
            LIMIT 10
        """, (
            user_id,
            request.conversation_id
        )).fetchall()

    rows.reverse()
    conversation_contents = []

    for row in rows:
        conversation_contents.append({
            "role": row["role"],
            "parts": [{"text": row["content"]}]
        })

    conversation_contents.append(
        types.Content(
            role="user",
            parts=user_parts
        )
    )

    # ==============================================
    # GEMINI RESPONSE
    # ==============================================

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=conversation_contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT + """

VISUAL DIAGRAM INSTRUCTIONS:

When the user explicitly requests a diagram, you MUST generate one.

For explanations involving architecture, systems, workflows,
organisational structures, processes, or technical concepts,
include a diagram when it improves understanding.

Use valid Mermaid syntax.

Return the response in this format:

[EXPLANATION]
Your explanation goes here.

[DIAGRAM]
graph TD
    A[First component] --> B[Second component]

Do not wrap Mermaid syntax in Markdown code fences.
Do not omit the diagram when explicitly requested.
Keep diagrams concise and readable.

When explaining an existing software project,
distinguish implemented features from planned features.
Never claim that a technology or component is implemented
unless the available project information confirms it.
""",
                    max_output_tokens=1600
                )
            )

                                   raw_answer = response.text or "I couldn't generate a response."
            print("AURA RAW GEMINI RESPONSE:", repr(raw_answer))
            print("AURA DIAGRAM MARKER FOUND:", "[DIAGRAM]" in raw_answer)

            # ==========================================
            # DIAGRAM EXTRACTION
            # ==========================================

            diagram = None
            answer = raw_answer
            diagram_marker = re.search(
                r"\[DIAGRAM\]\s*(.*)$",
                raw_answer,
                re.DOTALL | re.IGNORECASE
            )

            if diagram_marker:
                diagram = diagram_marker.group(1).strip()

                # Remove optional Mermaid code fences
                diagram = re.sub(
                    r"^\s*```(?:mermaid)?[ \t]*\n?",
                    "",
                    diagram,
                    flags=re.IGNORECASE
                )

                diagram = re.sub(
                    r"\n?```[ \t]*\s*$",
                    "",
                    diagram
                ).strip()

                # Extract explanation
                answer = raw_answer[:diagram_marker.start()].strip()

                answer = re.sub(
                    r"^\[EXPLANATION\]\s*",
                    "",
                    answer,
                    flags=re.IGNORECASE
                ).strip()

                if not diagram:
                    diagram = None

            else:
                # Fallback: detect fenced Mermaid
                diagram_match = re.search(
                    r"```mermaid\s*(.*?)```",
                    raw_answer,
                    re.DOTALL | re.IGNORECASE
                )

                if diagram_match:
                    diagram = diagram_match.group(1).strip()

                    answer = (
                        raw_answer[:diagram_match.start()]
                        + raw_answer[diagram_match.end():]
                    ).strip()

                else:
                    # Fallback: detect unfenced Mermaid
                    diagram_start = re.search(
                        r"(?m)^\s*(graph\s+(?:TD|TB|BT|RL|LR)|flowchart\s+(?:TD|TB|BT|RL|LR)|sequenceDiagram|classDiagram|stateDiagram(?:-v2)?|erDiagram|gantt|mindmap|timeline)\b",
                        raw_answer
                    )

                    if diagram_start:
                        diagram = raw_answer[diagram_start.start():].strip()
                        answer = raw_answer[:diagram_start.start()].strip()

            break

        except ServerError as error:
            if (
                "503" not in str(error)
                and "UNAVAILABLE" not in str(error)
            ):
                raise

            if attempt == 2:
                raise HTTPException(
                    status_code=503,
                    detail="Gemini is experiencing high demand."
                )

            time.sleep(2 ** (attempt + 1))

    # ==============================================
    # SUGGESTED QUESTIONS
    # ==============================================

    suggested_questions = generate_follow_up_questions(
        conversation_contents,
        answer
    )

    # ==============================================
    # SAVE CONVERSATION
    # ==============================================

    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO conversations (
                user_id, conversation_id, title
            )
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id, conversation_id)
            DO UPDATE SET updated_at = CURRENT_TIMESTAMP
        """, (
            user_id,
            request.conversation_id,
            question[:80]
        ))

        saved_question = question

        if image_parts:
            saved_question += "\n[Image attached]"

        if video_parts:
            saved_question += "\n[Video attached]"

        user_message_row = conn.execute("""
            INSERT INTO chat_messages (
                user_id, conversation_id, role, content
            )
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """, (
            user_id,
            request.conversation_id,
            "user",
            saved_question
        )).fetchone()

        assistant_message = conn.execute("""
            INSERT INTO chat_messages (
                user_id, conversation_id, role, content, sources
            )
            VALUES (%s, %s, %s, %s, %s::jsonb)
            RETURNING id
        """, (
            user_id,
            request.conversation_id,
            "model",
            answer,
            json.dumps(sources)
        )).fetchone()

        return {
            "answer": answer,
            "diagram": diagram,
            "sources": sources,
            "suggested_questions": suggested_questions,
            "conversation_id": request.conversation_id,
            "user_message_id": user_message_row["id"],
            "assistant_message_id": assistant_message["id"]
        }


# ==================================================
# EDIT MESSAGE
# ==================================================

@app.patch("/messages/{message_id}")
def edit_message(
    message_id: int,
    request: EditMessageRequest,
    user=Depends(get_current_user)
):
    content = request.content.strip()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    with get_db_connection() as conn:
        result = conn.execute("""
            UPDATE chat_messages
            SET content = %s
            WHERE id = %s
            AND user_id = %s
            AND role = 'user'
            RETURNING id, conversation_id, content, created_at
        """, (
            content,
            message_id,
            user["id"]
        )).fetchone()

        if not result:
            raise HTTPException(
                status_code=404,
                detail="Message not found or cannot be edited."
            )

        conn.execute("""
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE user_id = %s AND conversation_id = %s
        """, (
            user["id"],
            result["conversation_id"]
        ))

    return {
        "success": True,
        "message": result
    }


# ==================================================
# DELETE MESSAGE
# ==================================================

@app.delete("/messages/{message_id}")
def delete_message(
    message_id: int,
    user=Depends(get_current_user)
):
    with get_db_connection() as conn:
        result = conn.execute("""
            DELETE FROM chat_messages
            WHERE id = %s AND user_id = %s
            RETURNING id, conversation_id
        """, (
            message_id,
            user["id"]
        )).fetchone()

        if not result:
            raise HTTPException(
                status_code=404,
                detail="Message not found."
            )

        conn.execute("""
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE user_id = %s AND conversation_id = %s
        """, (
            user["id"],
            result["conversation_id"]
        ))

    return {
        "success": True,
        "message": "Message deleted."
    }


# ==================================================
# CONVERSATION HISTORY
# ==================================================

@app.get("/history")
def get_history(user=Depends(get_current_user)):
    with get_db_connection() as conn:
        conversations = conn.execute("""
            SELECT conversation_id, title, created_at, updated_at
            FROM conversations
            WHERE user_id = %s
            ORDER BY updated_at DESC
            LIMIT 50
        """, (user["id"],)).fetchall()

    return {
        "conversations": conversations
    }


@app.get("/history/{conversation_id}")
def get_conversation(
    conversation_id: str,
    user=Depends(get_current_user)
):
    validate_user_and_conversation(user["id"], conversation_id)

    with get_db_connection() as conn:
        conversation = conn.execute("""
            SELECT *
            FROM conversations
            WHERE user_id = %s AND conversation_id = %s
        """, (
            user["id"],
            conversation_id
        )).fetchone()

        if not conversation:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        messages = conn.execute("""
            SELECT id, role, content, sources, created_at
            FROM chat_messages
            WHERE user_id = %s AND conversation_id = %s
            ORDER BY id DESC
            LIMIT 200
        """, (
            user["id"],
            conversation_id
        )).fetchall()

        messages.reverse()

        recordings = conn.execute("""
            SELECT id, mime_type, duration_ms, created_at
            FROM voice_recordings
            WHERE user_id = %s AND conversation_id = %s
            ORDER BY created_at DESC
        """, (
            user["id"],
            conversation_id
        )).fetchall()

    return {
        "conversation": conversation,
        "messages": messages,
        "recordings": recordings
    }


@app.delete("/history/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    user=Depends(get_current_user)
):
    validate_user_and_conversation(user["id"], conversation_id)

    with get_db_connection() as conn:
        result = conn.execute("""
            DELETE FROM conversations
            WHERE user_id = %s AND conversation_id = %s
        """, (
            user["id"],
            conversation_id
        ))

        if result.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

    return {
        "success": True,
        "message": "Conversation deleted."
    }


# ==================================================
# VOICE RECORDINGS
# ==================================================

@app.post("/recordings")
def save_recording(
    request: RecordingRequest,
    user=Depends(get_current_user)
):
    require_feature(user, "voice_recordings")

    validate_user_and_conversation(
        user["id"],
        request.conversation_id
    )

    allowed_audio_types = [
        "audio/mp4", "audio/aac", "audio/3gpp",
        "audio/wav", "audio/mpeg", "audio/ogg", "audio/webm"
    ]

    if request.mime_type not in allowed_audio_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format."
        )

    if len(request.audio_base64) > 21_000_000:
        raise HTTPException(
            status_code=413,
            detail="Recording is too large."
        )

    try:
        audio_bytes = base64.b64decode(
            request.audio_base64,
            validate=True
        )
    except (binascii.Error, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid audio data."
        )

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="The recording is empty."
        )

    if len(audio_bytes) > 15 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Recording must be 15 MB or smaller."
        )

    recording_id = str(uuid.uuid4())

    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO conversations (
                user_id, conversation_id, title
            )
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id, conversation_id)
            DO UPDATE SET updated_at = CURRENT_TIMESTAMP
        """, (
            user["id"],
            request.conversation_id,
            "Voice conversation"
        ))

        conn.execute("""
            INSERT INTO voice_recordings (
                id, user_id, conversation_id,
                mime_type, audio_data, duration_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            recording_id,
            user["id"],
            request.conversation_id,
            request.mime_type,
            audio_bytes,
            request.duration_ms
        ))

    return {
        "success": True,
        "recording_id": recording_id,
        "message": "Recording saved."
    }


@app.get("/recordings/{recording_id}")
def get_recording(
    recording_id: str,
    user=Depends(get_current_user)
):
    require_feature(user, "voice_recordings")

    with get_db_connection() as conn:
        recording = conn.execute("""
            SELECT mime_type, audio_data
            FROM voice_recordings
            WHERE id = %s AND user_id = %s
        """, (
            recording_id,
            user["id"]
        )).fetchone()

    if not recording:
        raise HTTPException(
            status_code=404,
            detail="Recording not found."
        )

    return Response(
        content=recording["audio_data"],
        media_type=recording["mime_type"],
        headers={
            "Content-Disposition": "inline; filename=aura-recording"
        }
    )


@app.delete("/recordings/{recording_id}")
def delete_recording(
    recording_id: str,
    user=Depends(get_current_user)
):
    require_feature(user, "voice_recordings")

    with get_db_connection() as conn:
        result = conn.execute("""
            DELETE FROM voice_recordings
            WHERE id = %s AND user_id = %s
        """, (
            recording_id,
            user["id"]
        ))

        if result.rowcount == 0:
            raise HTTPException(
                status_code=404,
                detail="Recording not found."
            )

    return {
        "success": True,
        "message": "Recording deleted."
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
def health():
    try:
        with get_db_connection() as conn:
            conn.execute("SELECT 1")

        return {
            "success": True,
            "service": "AURA",
            "database": "connected",
            "status": "operational"
        }

    except Exception as error:
        print("HEALTH CHECK ERROR:", type(error).__name__)

        raise HTTPException(
            status_code=503,
            detail="Database unavailable."
        )
