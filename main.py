
import os
import time
import base64
import binascii
import requests
import psycopg
from psycopg.rows import dict_row

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from google.genai.errors import ServerError

app = FastAPI()
def get_db_connection():
    return psycopg.connect(
        os.environ["DATABASE_URL"],
        row_factory=dict_row
    )


def setup_database():
    with get_db_connection() as conn:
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


@app.on_event("startup")
def startup():
    setup_database()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

conversation_history = []

SYSTEM_PROMPT = """
You are AURA, an intelligent and friendly AI assistant.
Your creator is Maxwell Maduguh, also known as Exell or LegacyX.
You were created in 2026.

Answer clearly, directly and naturally.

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

from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    message: str = ""
    image_base64: str | None = None
    image_mime_type: str | None = None
    images: list[dict[str, str]] = Field(default_factory=list)
    user_id: str = "anonymous"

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


@app.get("/")
def home():
    return {"status": "AURA server is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    global conversation_history

        question = request.message.strip()

    if not question and not request.image_base64 and not request.images:
        raise HTTPException(
            status_code=400,
            detail="Enter a message or upload an image."
        )
            status_code=400,
            detail="Enter a message or upload an image."
        )

    image_parts = []

    # Keep support for the original single-image format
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

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    for image in images_to_process:
        mime_type = image.get("image_mime_type")
        image_data = image.get("image_base64", "")

        if mime_type not in allowed_types:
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
        question = "Please describe this image."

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

    conversation_history.append({
        "role": "user",
        "parts": user_parts
    })

    conversation_history = conversation_history[-10:]

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=conversation_history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=1000
                )
            )

            answer = response.text or "I couldn't generate a response."

            conversation_history.append({
                "role": "model",
                "parts": [{"text": answer}]
            })

            return {"answer": answer}

        except ServerError as e:
            if "503" not in str(e) and "UNAVAILABLE" not in str(e):
                raise

            if attempt == 2:
                raise HTTPException(
                    status_code=503,
                    detail="Gemini is experiencing high demand."
                )

            time.sleep(2 ** (attempt + 1))
