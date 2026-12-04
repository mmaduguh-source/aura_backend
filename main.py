import time
from fastapi import HTTPException
from google.genai.errors import ServerError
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
                model="gemini-3.8-flash",
                contents=conversation_history,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=300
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
