import os
import time
import base64
import binascii
import uuid
import tempfile
import json
import secrets
import hashlib
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import requests
import psycopg
import jwt

from psycopg.rows import dict_row

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    File,
    UploadFile,
    Form,
    Depends,
    Header
)
from fastapi.responses import Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, EmailStr
from pwdlib import PasswordHash

from google import genai
from google.genai import types
from google.genai.errors import ServerError


app = FastAPI()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

password_hash = PasswordHash.recommended()
bearer_scheme = HTTPBearer()

MODEL_NAME = "gemini-3.5-flash-lite"

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_VIDEO_SIZE = 100 * 1024 * 1024

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 60 * 24 * 7

EMAIL_VERIFICATION_MINUTES = 60 * 24
PASSWORD_RESET_MINUTES = 30

ALLOWED_IMAGE_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
]

ALLOWED_VIDEO_TYPES = [
    "video/mp4",
    "video/mpeg",
    "video/quicktime",
    "video/webm",
    "video/x-msvideo",
    "video/3gpp"
]


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def get_jwt_secret():

    secret = os.environ.get("JWT_SECRET_KEY")

    if not secret or len(secret) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY is missing or too short."
        )

    return secret


def get_db_connection():

    return psycopg.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row
    )


# --------------------------------------------------
# DATABASE
# --------------------------------------------------

def setup_database():

    with get_db_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                email TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                is_verified BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
            )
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


# --------------------------------------------------
# AURA SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are AURA, an intelligent and friendly AI assistant.

Your creator is Maxwell Maduguh, also known as Exell or LegacyX.
You were created in 2026.

Answer clearly, directly and naturally.

Do not use a user's name or nickname unless they ask
or it is relevant to the conversation.

FORMATTING RULES:

Never use asterisks for emphasis or formatting.
Do not use **bold**, *italic*, or asterisk-based bullet points.

When emphasis is genuinely necessary, use double quotation marks
around the emphasized word or phrase.

Do not overuse quotation marks.
Keep formatting clean, simple and readable.

Do not use unnecessary Markdown formatting.

MEDIA:

You can analyse images and videos supplied by the user.

For images:
Describe what is visible and answer questions about them.

For videos:
Understand the visual content, actions, scenes and events.
Answer questions about the video accurately.
Do not claim to see details that are not present.

Do not pretend to see media if none was supplied.

WEB INFORMATION:

Use web search results when provided.

For current events and changing facts, prioritize recent
and reliable search results over older knowledge.

Never invent facts, dates, sources or events.
If reliable information is unavailable, say so.

Sources are supplied separately by the application.
Do not mention sources, citations, reference lists or URLs
in your actual answer.

Never say phrases such as:
"According to my sources"
"According to the website"
"Here are my sources"
"I found this source"

Simply answer the user's question directly.

The application displays sources separately below your answer.
Do not include a separate Sources or References section
in your response.
"""


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class SignupRequest(BaseModel):

    display_name: str = Field(
        min_length=2,
        max_length=80
    )

    email: EmailStr

    password: str = Field(
        min_length=10,
        max_length=128
    )


class LoginRequest(BaseModel):

    email: EmailStr

    password: str = Field(
        min_length=1,
        max_length=128
    )


class ForgotPasswordRequest(BaseModel):

    email: EmailStr


class ResetPasswordRequest(BaseModel):

    token: str = Field(min_length=20, max_length=500)

    new_password: str = Field(
        min_length=10,
        max_length=128
    )


class ChatRequest(BaseModel):

    message: str = ""

    image_base64: str | None = None
    image_mime_type: str | None = None

    images: list[dict[str, str]] = Field(
        default_factory=list
    )

    video_ids: list[str] = Field(
        default_factory=list
    )

    conversation_id: str = "default"


class RecordingRequest(BaseModel):

    conversation_id: str

    mime_type: str
    audio_base64: str

    duration_ms: int = Field(
        default=0,
        ge=0,
        le=600000
    )


class EditMessageRequest(BaseModel):

    content: str = Field(
        min_length=1,
        max_length=20000
    )


# --------------------------------------------------
# AUTHENTICATION HELPERS
# --------------------------------------------------

def hash_token(token):

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


def create_access_token(user_id):

    now = datetime.now(timezone.utc)

    payload = {
        "sub": user_id,
        "iat": now,
        "exp": now + timedelta(
            minutes=ACCESS_TOKEN_MINUTES
        )
    }

    return jwt.encode(
        payload,
        get_jwt_secret(),
        algorithm=JWT_ALGORITHM
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(
        bearer_scheme
    )
):

    token = credentials.credentials

    try:

        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[JWT_ALGORITHM]
        )

        user_id = payload.get("sub")

        if not user_id:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication token."
            )

    except jwt.ExpiredSignatureError:

        raise HTTPException(
            status_code=401,
            detail="Your session has expired. Please log in again."
        )

    except jwt.InvalidTokenError:

        raise HTTPException(
            status_code=401,
            detail="Invalid authentication token."
        )

    with get_db_connection() as conn:

        user = conn.execute("""
            SELECT id, email, display_name, is_verified
            FROM users
            WHERE id = %s
        """, (user_id,)).fetchone()

    if not user:

        raise HTTPException(
            status_code=401,
            detail="Account not found."
        )

    if not user["is_verified"]:

        raise HTTPException(
            status_code=403,
            detail="Please verify your email address."
        )

    return user


def validate_conversation_id(conversation_id):

    if (
        not conversation_id
        or len(conversation_id) > 100
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID."
        )


# --------------------------------------------------
# EMAIL
# --------------------------------------------------

def send_email(to_email, subject, html):

    api_key = os.environ.get("RESEND_API_KEY")
    from_email = os.environ.get("RESEND_FROM_EMAIL")

    if not api_key or not from_email:

        raise RuntimeError(
            "Email service is not configured."
        )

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
            "EMAIL SERVICE ERROR:",
            response.status_code
        )

        raise RuntimeError(
            "Email could not be sent."
        )


def send_verification_email(email, token):

    verification_url = (
        "https://aura-backend-zqgl.onrender.com"
        "/auth/verify-email?token="
        + quote(token)
    )

    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:500px;margin:auto">
        <h2>Welcome to AURA</h2>
        <p>Please verify your email address to activate your account.</p>
        <p>
            <a href="{verification_url}"
               style="background:#008CFF;color:white;padding:12px 20px;
               text-decoration:none;border-radius:8px">
                Verify email
            </a>
        </p>
        <p>This link expires in 24 hours.</p>
        <p>If you did not create an AURA account, ignore this email.</p>
    </div>
    """

    send_email(
        email,
        "Verify your AURA account",
        html
    )


def send_password_reset_email(email, token):

    reset_url = (
        "https://aura-backend-zqgl.onrender.com"
        "/auth/reset-password?token="
        + quote(token)
    )

    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:500px;margin:auto">
        <h2>AURA password reset</h2>
        <p>A password reset was requested for your account.</p>
        <p>
            <a href="{reset_url}"
               style="background:#008CFF;color:white;padding:12px 20px;
               text-decoration:none;border-radius:8px">
                Reset password
            </a>
        </p>
        <p>This link expires in 30 minutes.</p>
        <p>If you did not request this, ignore this email.</p>
    </div>
    """

    send_email(
        email,
        "Reset your AURA password",
        html
    )


# --------------------------------------------------
# SIGN UP
# --------------------------------------------------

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

    hashed_password = password_hash.hash(
        request.password
    )

    verification_token = secrets.token_urlsafe(32)

    token_hash = hash_token(
        verification_token
    )

    with get_db_connection() as conn:

        existing = conn.execute("""
            SELECT id
            FROM users
            WHERE email = %s
        """, (email,)).fetchone()

        if existing:

            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists."
            )

        conn.execute("""
            INSERT INTO users (
                id,
                email,
                display_name,
                password_hash,
                is_verified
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
                user_id,
                token_hash,
                expires_at
            )
            VALUES (%s, %s, %s)
        """, (
            user_id,
            token_hash,
            datetime.now(timezone.utc)
            + timedelta(minutes=EMAIL_VERIFICATION_MINUTES)
        ))

    try:

        send_verification_email(
            email,
            verification_token
        )

    except Exception:

        print("VERIFICATION EMAIL COULD NOT BE SENT.")

        raise HTTPException(
            status_code=503,
            detail=(
                "Your account was created, but the verification "
                "email could not be sent. Please contact support."
            )
        )

    return {
        "success": True,
        "message": "Account created. Check your email to verify it."
    }


# --------------------------------------------------
# VERIFY EMAIL
# --------------------------------------------------

@app.get("/auth/verify-email")
def verify_email(token: str = Query(...)):

    if len(token) > 500:

        raise HTTPException(
            status_code=400,
            detail="Invalid verification link."
        )

    token_hash = hash_token(token)

    with get_db_connection() as conn:

        record = conn.execute("""
            SELECT id, user_id
            FROM email_verification_tokens
            WHERE token_hash = %s
            AND used_at IS NULL
            AND expires_at > CURRENT_TIMESTAMP
        """, (token_hash,)).fetchone()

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
            WHERE id = %s
        """, (record["id"],))

    return {
        "success": True,
        "message": "Your AURA email has been verified. You can now log in."
    }


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

@app.post("/auth/login")
def login(request: LoginRequest):

    email = str(request.email).strip().lower()

    with get_db_connection() as conn:

        user = conn.execute("""
            SELECT id, email, display_name,
                   password_hash, is_verified
            FROM users
            WHERE email = %s
        """, (email,)).fetchone()

    if not user or not password_hash.verify(
        request.password,
        user["password_hash"]
    ):

        raise HTTPException(
            status_code=401,
            detail="Incorrect email or password."
        )

    if not user["is_verified"]:

        raise HTTPException(
            status_code=403,
            detail="Please verify your email before logging in."
        )

    token = create_access_token(
        user["id"]
    )

    return {
        "success": True,
        "access_token": token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_MINUTES * 60,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "display_name": user["display_name"]
        }
    }


# --------------------------------------------------
# CURRENT ACCOUNT
# --------------------------------------------------

@app.get("/auth/me")
def get_me(user=Depends(get_current_user)):

    return {
        "success": True,
        "user": {
            "id": user["id"],
            "email": user["email"],
            "display_name": user["display_name"]
        }
    }


# --------------------------------------------------
# FORGOT PASSWORD
# --------------------------------------------------

@app.post("/auth/forgot-password")
def forgot_password(request: ForgotPasswordRequest):

    email = str(request.email).strip().lower()

    with get_db_connection() as conn:

        user = conn.execute("""
            SELECT id, email
            FROM users
            WHERE email = %s
            AND is_verified = TRUE
        """, (email,)).fetchone()

        if user:

            reset_token = secrets.token_urlsafe(32)

            conn.execute("""
                UPDATE password_reset_tokens
                SET used_at = CURRENT_TIMESTAMP
                WHERE user_id = %s
                AND used_at IS NULL
            """, (user["id"],))

            conn.execute("""
                INSERT INTO password_reset_tokens (
                    user_id,
                    token_hash,
                    expires_at
                )
                VALUES (%s, %s, %s)
            """, (
                user["id"],
                hash_token(reset_token),
                datetime.now(timezone.utc)
                + timedelta(minutes=PASSWORD_RESET_MINUTES)
            ))

        else:

            reset_token = None

    if user and reset_token:

        try:

            send_password_reset_email(
                email,
                reset_token
            )

        except Exception:

            print("PASSWORD RESET EMAIL COULD NOT BE SENT.")

    return {
        "success": True,
        "message": (
            "If an account exists with that email, "
            "password reset instructions will be sent."
        )
    }


# --------------------------------------------------
# RESET PASSWORD
# --------------------------------------------------

@app.post("/auth/reset-password")
def reset_password(request: ResetPasswordRequest):

    token_hash = hash_token(request.token)

    with get_db_connection() as conn:

        record = conn.execute("""
            SELECT id, user_id
            FROM password_reset_tokens
            WHERE token_hash = %s
            AND used_at IS NULL
            AND expires_at > CURRENT_TIMESTAMP
        """, (token_hash,)).fetchone()

        if not record:

            raise HTTPException(
                status_code=400,
                detail="This password reset link is invalid or expired."
            )

        new_hash = password_hash.hash(
            request.new_password
        )

        conn.execute("""
            UPDATE users
            SET password_hash = %s
            WHERE id = %s
        """, (
            new_hash,
            record["user_id"]
        ))

        conn.execute("""
            UPDATE password_reset_tokens
            SET used_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND used_at IS NULL
        """, (record["user_id"],))

    return {
        "success": True,
        "message": "Your password has been changed. Please log in."
    }


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_user_and_conversation(user_id, conversation_id):

    if not user_id or len(user_id) > 100:

        raise HTTPException(
            status_code=400,
            detail="Invalid user ID."
        )

    validate_conversation_id(conversation_id)


# --------------------------------------------------
# WEB SEARCH
# --------------------------------------------------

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

        data = response.json()

        results = []

        for item in data.get("results", []):

            url = item.get("url", "")

            if not url.startswith(("https://", "http://")):
                continue

            results.append({
                "title": item.get("title") or "Website",
                "url": url,
                "content": item.get("content", "")
            })

        return results

    except requests.RequestException as e:

        print("WEB SEARCH ERROR:", str(e))
        return []


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

@app.post("/videos/upload")
def upload_video(
    file: UploadFile = File(...),
    conversation_id: str = Form(...),
    user=Depends(get_current_user)
):

    user_id = user["id"]

    validate_user_and_conversation(
        user_id,
        conversation_id
    )

    mime_type = (file.content_type or "").lower()

    if mime_type not in ALLOWED_VIDEO_TYPES:

        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    suffix = os.path.splitext(
        file.filename or "video.mp4"
    )[1]

    if not suffix:
        suffix = ".mp4"

    temporary_path = None
    uploaded_file = None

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

        uploaded_file = client.files.upload(
            file=temporary_path
        )

        start_time = time.time()

        while True:

            state = uploaded_file.state

            state_name = (
                state.name
                if state is not None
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
                    detail="Video processing took too long. Please try again."
                )

            time.sleep(5)

            uploaded_file = client.files.get(
                name=uploaded_file.name
            )

        video_id = str(uuid.uuid4())

        with get_db_connection() as conn:

            conn.execute("""
                INSERT INTO conversations (
                    user_id,
                    conversation_id,
                    title
                )
                VALUES (%s, %s, %s)

                ON CONFLICT (user_id, conversation_id)
                DO UPDATE SET
                    updated_at = CURRENT_TIMESTAMP
            """, (
                user_id,
                conversation_id,
                "Video conversation"
            ))

            conn.execute("""
                INSERT INTO aura_videos (
                    id,
                    user_id,
                    conversation_id,
                    gemini_file_name,
                    gemini_file_uri,
                    mime_type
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

    except Exception as e:

        print("VIDEO UPLOAD ERROR:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Video upload failed. Please try again."
        )

    finally:

        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)

        file.file.close()


# --------------------------------------------------
# CHAT
# --------------------------------------------------

@app.post("/chat")
def chat(
    request: ChatRequest,
    user=Depends(get_current_user)
):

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

    # PROCESS IMAGES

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

    # PROCESS VIDEOS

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
                SELECT
                    id,
                    gemini_file_name,
                    gemini_file_uri,
                    mime_type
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

    if not question:

        if video_parts and image_parts:
            question = "Please analyse the uploaded images and videos."

        elif video_parts:
            question = "Please describe and analyse this video."

        else:
            question = "Please describe these images."

    # WEB SEARCH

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

    search_results = []

    if should_search:
        search_results = search_web(question)

    user_message = question

    if search_results:

        search_context = "\n\n".join(
            (
                f"Title: {item['title']}\n"
                f"Content: {item['content']}"
            )
            for item in search_results
        )

        user_message += (
            "\n\nVerified web information:\n"
            + search_context
            + "\n\nUse this information to answer accurately. "
            "Do not mention or list the sources in your answer. "
            "The application will display sources separately."
        )

    sources = [
        {
            "title": item["title"],
            "url": item["url"]
        }
        for item in search_results
        if item.get("url", "").startswith(("https://", "http://"))
    ]

    # BUILD USER MESSAGE

    user_parts = [
        types.Part.from_text(text=user_message)
    ]

    user_parts.extend(image_parts)
    user_parts.extend(video_parts)

    # LOAD CONVERSATION HISTORY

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
            "parts": [
                {"text": row["content"]}
            ]
        })

    conversation_contents.append(
        types.Content(
            role="user",
            parts=user_parts
        )
    )

    # GEMINI RESPONSE

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=conversation_contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=1000
                )
            )

            answer = (
                response.text
                or "I couldn't generate a response."
            )

            # SAVE CONVERSATION

            with get_db_connection() as conn:

                title = question[:80]

                conn.execute("""
                    INSERT INTO conversations (
                        user_id,
                        conversation_id,
                        title
                    )
                    VALUES (%s, %s, %s)

                    ON CONFLICT (user_id, conversation_id)
                    DO UPDATE SET
                        updated_at = CURRENT_TIMESTAMP
                """, (
                    user_id,
                    request.conversation_id,
                    title
                ))

                saved_question = question

                if image_parts:
                    saved_question += "\n[Image attached]"

                if video_parts:
                    saved_question += "\n[Video attached]"

                user_message_row = conn.execute("""
                    INSERT INTO chat_messages (
                        user_id,
                        conversation_id,
                        role,
                        content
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
                        user_id,
                        conversation_id,
                        role,
                        content,
                        sources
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
                "sources": sources,
                "conversation_id": request.conversation_id,
                "user_message_id": user_message_row["id"],
                "assistant_message_id": assistant_message["id"]
            }

        except ServerError as e:

            if (
                "503" not in str(e)
                and "UNAVAILABLE" not in str(e)
            ):
                raise

            if attempt == 2:

                raise HTTPException(
                    status_code=503,
                    detail="Gemini is experiencing high demand."
                )

            time.sleep(2 ** (attempt + 1))


# --------------------------------------------------
# EDIT INDIVIDUAL MESSAGES
# --------------------------------------------------

@app.patch("/messages/{message_id}")
def edit_message(
    message_id: int,
    request: EditMessageRequest,
    user=Depends(get_current_user)
):

    user_id = user["id"]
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
            user_id
        )).fetchone()

        if not result:

            raise HTTPException(
                status_code=404,
                detail="Message not found or cannot be edited."
            )

        conn.execute("""
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND conversation_id = %s
        """, (
            user_id,
            result["conversation_id"]
        ))

    return {
        "success": True,
        "message": result
    }


# --------------------------------------------------
# DELETE INDIVIDUAL MESSAGES
# --------------------------------------------------

@app.delete("/messages/{message_id}")
def delete_message(
    message_id: int,
    user=Depends(get_current_user)
):

    user_id = user["id"]

    with get_db_connection() as conn:

        result = conn.execute("""
            DELETE FROM chat_messages
            WHERE id = %s
            AND user_id = %s
            RETURNING id, conversation_id
        """, (
            message_id,
            user_id
        )).fetchone()

        if not result:

            raise HTTPException(
                status_code=404,
                detail="Message not found."
            )

        conn.execute("""
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE user_id = %s
            AND conversation_id = %s
        """, (
            user_id,
            result["conversation_id"]
        ))

    return {
        "success": True,
        "message": "Message deleted."
    }


# --------------------------------------------------
# LIST SAVED CONVERSATIONS
# --------------------------------------------------

@app.get("/history")
def get_history(
    user=Depends(get_current_user)
):

    user_id = user["id"]

    with get_db_connection() as conn:

        conversations = conn.execute("""
            SELECT
                conversation_id,
                title,
                created_at,
                updated_at
            FROM conversations
            WHERE user_id = %s
            ORDER BY updated_at DESC
            LIMIT 50
        """, (user_id,)).fetchall()

    return {
        "conversations": conversations
    }


# --------------------------------------------------
# OPEN A SAVED CONVERSATION
# --------------------------------------------------

@app.get("/history/{conversation_id}")
def get_conversation(
    conversation_id: str,
    user=Depends(get_current_user)
):

    user_id = user["id"]

    validate_user_and_conversation(
        user_id,
        conversation_id
    )

    with get_db_connection() as conn:

        conversation = conn.execute("""
            SELECT *
            FROM conversations
            WHERE user_id = %s
            AND conversation_id = %s
        """, (
            user_id,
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
            WHERE user_id = %s
            AND conversation_id = %s
            ORDER BY id DESC
            LIMIT 200
        """, (
            user_id,
            conversation_id
        )).fetchall()

        messages.reverse()

        recordings = conn.execute("""
            SELECT
                id,
                mime_type,
                duration_ms,
                created_at
            FROM voice_recordings
            WHERE user_id = %s
            AND conversation_id = %s
            ORDER BY created_at DESC
        """, (
            user_id,
            conversation_id
        )).fetchall()

    return {
        "conversation": conversation,
        "messages": messages,
        "recordings": recordings
    }


# --------------------------------------------------
# DELETE A CONVERSATION
# --------------------------------------------------

@app.delete("/history/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    user=Depends(get_current_user)
):

    user_id = user["id"]

    validate_user_and_conversation(
        user_id,
        conversation_id
    )

    with get_db_connection() as conn:

        result = conn.execute("""
            DELETE FROM conversations
            WHERE user_id = %s
            AND conversation_id = %s
        """, (
            user_id,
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


# --------------------------------------------------
# SAVE A VOICE RECORDING
# --------------------------------------------------

@app.post("/recordings")
def save_recording(
    request: RecordingRequest,
    user=Depends(get_current_user)
):

    user_id = user["id"]

    validate_user_and_conversation(
        user_id,
        request.conversation_id
    )

    allowed_audio_types = [
        "audio/mp4",
        "audio/aac",
        "audio/3gpp",
        "audio/wav",
        "audio/mpeg",
        "audio/ogg",
        "audio/webm"
    ]

    if request.mime_type not in allowed_audio_types:

        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format."
        )

    if len(request.audio_base64) > 21_000_000:

        raise HTTPException(
            status_code=413,
            detail="Recording is too large. Maximum size is 15 MB."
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
                user_id,
                conversation_id,
                title
            )
            VALUES (%s, %s, %s)

            ON CONFLICT (user_id, conversation_id)
            DO UPDATE SET
                updated_at = CURRENT_TIMESTAMP
        """, (
            user_id,
            request.conversation_id,
            "Voice conversation"
        ))

        conn.execute("""
            INSERT INTO voice_recordings (
                id,
                user_id,
                conversation_id,
                mime_type,
                audio_data,
                duration_ms
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            recording_id,
            user_id,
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


# --------------------------------------------------
# PLAY / DOWNLOAD A RECORDING
# --------------------------------------------------

@app.get("/recordings/{recording_id}")
def get_recording(
    recording_id: str,
    user=Depends(get_current_user)
):

    user_id = user["id"]

    with get_db_connection() as conn:

        recording = conn.execute("""
            SELECT mime_type, audio_data
            FROM voice_recordings
            WHERE id = %s
            AND user_id = %s
        """, (
            recording_id,
            user_id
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


# --------------------------------------------------
# DELETE A RECORDING
# --------------------------------------------------

@app.delete("/recordings/{recording_id}")
def delete_recording(
    recording_id: str,
    user=Depends(get_current_user)
):

    user_id = user["id"]

    with get_db_connection() as conn:

        result = conn.execute("""
            DELETE FROM voice_recordings
            WHERE id = %s
            AND user_id = %s
        """, (
            recording_id,
            user_id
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
