"""
TEMPLATE: LLM Integration
PURPOSE: Wire Claude (or GPT-4o) into any existing app via a clean FastAPI endpoint.
TIER: $150–$400 | Deliver in 3–5h
CUSTOMIZE: Replace SYSTEM_PROMPT with client's use case. Swap model if needed.
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AI Integration API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

# ── CUSTOMIZE THIS PER CLIENT ─────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a helpful assistant for [CLIENT COMPANY NAME].
Your job is to [DESCRIBE WHAT THE ASSISTANT DOES].
Always be concise and professional."""

MODEL = "claude-sonnet-4-6"  # or "claude-haiku-4-5-20251001" for cheaper/faster
MAX_TOKENS = 1024
# ─────────────────────────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []  # [{"role": "user"/"assistant", "content": "..."}]


class ChatResponse(BaseModel):
    reply: str
    model: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    messages = req.history + [{"role": "user", "content": req.message}]

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )

    return ChatResponse(
        reply=response.content[0].text,
        model=MODEL,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
