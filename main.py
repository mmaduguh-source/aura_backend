
import os
import time
import base64
import binascii
import uuid

import requests
import psycopg

from psycopg.rows import dict_row

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from google import genai
from google.genai import types
from google.genai.errors import ServerError


app = FastAPI()


# --------------------------------------------------
# DATABASE CONNECTION
# --------------------------------------------------

def get_db_connection():
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row
    )


def setup_database():
    with get_db_connection() as conn:

        # Existing AURA memory table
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

        # Conversations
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

        # Individual messages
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
            CREATE INDEX IF NOT EXISTS
            idx_chat_messages_conversation
            ON chat_messages(user_id, conversation_id, id)
        """)

        # Saved voice recordings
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


@app.on_event("startup")
def startup():
    setup_database()


# --------------------------------------------------
# GEMINI
# --------------------------------------------------

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


SYSTEM_PROMPT = """
You are AURA, an intelligent and friendly AI assistant.

Your creator is Maxwell Maduguh, also known as Exell or LegacyX.
You were created in 2026.

Answer clearly, directly and naturally.

Do not use a user's name or nickname unless they ask
or it is relevant to the conversation.

You can analyse images supplied by the user.
Describe what is visible and answer questions about the image.
Do not pretend to see an image if none was supplied.

Use web search results when provided.
For current events and changing facts, prioritize recent
and reliable search results over older knowledge.

Never invent facts, dates, sources or events.
If reliable information is unavailable, say so.

Include source links when web results are used.
"""


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatRequest(BaseModel):
    message: str = ""

    image_base64: str | None = None
    image_mime_type: str | None = None

    images: list[dict[str, str]] = Field(default_factory=list)

    user_id: str = "anonymous"
    conversation_id: str = "default"


class RecordingRequest(BaseModel):
    user_id: str = "anonymous"
    conversation_id: str

    mime_type: str
    audio_base64: str

    duration_ms: int = Field(
        default=0,
        ge=0,
        le=600000
    )


# --------------------------------------------------
# VALIDATION HELPERS
# --------------------------------------------------

def validate_user_and_conversation(user_id, conversation_id):

    if not user_id or len(user_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Invalid user ID."
        )

    if not conversation_id or len(conversation_id) > 100:
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID."
        )


# --------------------------------------------------
# WEB SEARCH
# --------------------------------------------------

def search_web(query):

    api_key = os.environ.get("TAVILY_API_KEY")

    if not api_key:
        return ""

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

            results.append(
                f"Title: {item.get('title')}\n"
                f"Content: {item.get('content')}\n"
                f"Source: {item.get('url')}"
            )

        return "\n\n".join(results)

    except requests.RequestException:
        return ""


# --------------------------------------------------
# HOME
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "status": "AURA server is running"
    }


# --------------------------------------------------
# CHAT
# --------------------------------------------------

@app.post("/chat")
def chat(request: ChatRequest):

    question = request.message.strip()

    validate_user_and_conversation(
        request.user_id,
        request.conversation_id
    )

    if not question and not request.image_base64 and not request.images:

        raise HTTPException(
            status_code=400,
            detail="Enter a message or upload an image."
        )

    # Prepare images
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

    allowed_image_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    for image in images_to_process:

        mime_type = image.get("image_mime_type")
        image_data = image.get("image_base64", "")

        if mime_type not in allowed_image_types:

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

            if len(image_bytes) > 10 * 1024 * 1024:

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

    if not question:
        question = "Please describe these images."

    # Decide whether to search the web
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

    search_results = ""

    if should_search:
        search_results = search_web(question)

    user_message = question

    if search_results:

        user_message += (
            "\n\nWeb search results:\n"
            + search_results
            + "\n\nUse these results to answer accurately. "
            "Include relevant source links."
        )

    user_parts = [{"text": user_message}]
    user_parts.extend(image_parts)

    # Load this conversation's previous messages
    with get_db_connection() as conn:

        rows = conn.execute("""
            SELECT role, content
            FROM chat_messages
            WHERE user_id = %s
            AND conversation_id = %s
            ORDER BY id DESC
            LIMIT 10
        """, (
            request.user_id,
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

    # Add the current message
    conversation_contents.append({
        "role": "user",
        "parts": user_parts
    })

    # Ask Gemini
    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=conversation_contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=1000
                )
            )

            answer = response.text or "I couldn't generate a response."

            # Save conversation and messages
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
                    request.user_id,
                    request.conversation_id,
                    title
                ))

                conn.execute("""
                    INSERT INTO chat_messages (
                        user_id,
                        conversation_id,
                        role,
                        content
                    )
                    VALUES (%s, %s, %s, %s)
                """, (
                    request.user_id,
                    request.conversation_id,
                    "user",
                    question
                ))

                conn.execute("""
                    INSERT INTO chat_messages (
                        user_id,
                        conversation_id,
                        role,
                        content
                    )
                    VALUES (%s, %s, %s, %s)
                """, (
                    request.user_id,
                    request.conversation_id,
                    "model",
                    answer
                ))

            return {
                "answer": answer,
                "conversation_id": request.conversation_id
            }

        except ServerError as e:

            if "503" not in str(e) and "UNAVAILABLE" not in str(e):
                raise

            if attempt == 2:

                raise HTTPException(
                    status_code=503,
                    detail="Gemini is experiencing high demand."
                )

            time.sleep(2 ** (attempt + 1))


# --------------------------------------------------
# LIST SAVED CONVERSATIONS
# --------------------------------------------------

@app.get("/history")
def get_history(
    user_id: str = Query(default="anonymous")
):

    if not user_id or len(user_id) > 100:

        raise HTTPException(
            status_code=400,
            detail="Invalid user ID."
        )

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
    user_id: str = Query(default="anonymous")
):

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
            SELECT id, role, content, created_at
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
    user_id: str = Query(default="anonymous")
):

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
def save_recording(request: RecordingRequest):

    validate_user_and_conversation(
        request.user_id,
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

        # Create the conversation if it does not exist yet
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
            request.user_id,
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
            request.user_id,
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
    user_id: str = Query(default="anonymous")
):

    if not user_id or len(user_id) > 100:

        raise HTTPException(
            status_code=400,
            detail="Invalid user ID."
        )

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
    user_id: str = Query(default="anonymous")
):

    if not user_id or len(user_id) > 100:

        raise HTTPException(
            status_code=400,
            detail="Invalid user ID."
        )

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
