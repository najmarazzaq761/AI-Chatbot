
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIError

from system_prompt import SYSTEM_PROMPT

# Load environment variables
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
model = "openai/gpt-oss-20b"

if not api_key:
    raise RuntimeError("GROQ_API_KEY is missing")

# Initialize Groq
client = Groq(api_key=api_key, timeout=30.0)

# Create FastAPI application
app = FastAPI(title="AI Assistant")

# Allow the Next.js frontend to access the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ai-chatbot-ecru-three-19.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"https://ai-chatbot.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# Define the structure of each message
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


# Define the incoming chat request
class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


# Define the API response
class ChatResponse(BaseModel):
    reply: str


# Health check endpoint
@app.get("/")
def home():
    return {"message": "Chatbot backend is running"}


# Main chatbot endpoint
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if request.messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail="The last message must be from the user."
        )

    # Add the system prompt
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    # Add recent conversation history
    messages.extend(
        message.model_dump()
        for message in request.messages[-20:]
    )

    try:
        # Send messages to Groq
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.5,
            max_completion_tokens=2048
        )

        # Extract the AI-generated response
        reply = completion.choices[0].message.content

        if not reply:
            raise HTTPException(
                status_code=502,
                detail="The AI returned an empty response."
            )

        return ChatResponse(reply=reply)

    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="API limit reached. Please try again later."
        )

    except APIError:
        raise HTTPException(
            status_code=502,
            detail="Unable to connect to the AI service."
        )
