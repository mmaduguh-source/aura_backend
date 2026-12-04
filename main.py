import os
import time
import requests

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types
from google.genai.errors import ServerError

app = FastAPI()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

conversation_history = []

SYSTEM_PROMPT = """
You are AURA, an intelligent and friendly AI assistant.
Your creator is Maxwell Maduguh, also known as Exell or LegacyX.
You were created in 2026.

Answer clearly, directly and naturally.

Use web search results when provided.
For current events and changing facts, prioritize recent
and reliable search results over older knowledge.

Never invent facts, dates, sources or events.
If reliable information is unavailable, say so.
Include source links when web results are used.
"""

class ChatRequest(BaseModel):
    message: str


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
    question_lower = question.lower()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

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

    conversation_history.append({
        "role": "user",
        "parts": [{"text": user_message}]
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
