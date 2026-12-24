import sys
from pathlib import Path

# Ensure backend/ modules resolve cleanly whether run from root (`backend.main:app`)
# or directly inside backend/ (`main:app`).
_BACKEND_DIR = str(Path(__file__).resolve().parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from config import CORS_ORIGIN_REGEX, CORS_ORIGINS, get_groq_api_key  # noqa: E402
from routes.chat import router as chat_router  # noqa: E402
from routes.databiqs import router as databiqs_router  # noqa: E402
from routes.files import router as files_router  # noqa: E402

# Validate required startup key
get_groq_api_key()

app = FastAPI(title="AI Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(files_router)
app.include_router(databiqs_router)
