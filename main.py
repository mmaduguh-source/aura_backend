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
Remember the conversation context.
"""

class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {"status": "AURA server is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    global conversation_history

    conversation_history.append({
        "role": "user",
        "parts": [{"text": request.message}]
    })

    conversation_history = conversation_history[-10:]

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=conversation_history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=200
                )
            )

            answer = response.text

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
                    detail="Gemini is experiencing high demand. Please try again."
                )

            time.sleep(2 ** (attempt + 1))
