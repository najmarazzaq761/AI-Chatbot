import os
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables from backend/.env (and fallback to current working dir)
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DOCUMENT_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2-preview"
)

PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "chatbot-rag")
PINECONE_INDEX_NAME2 = os.getenv("PINECONE_INDEX_NAME2", "databiqs-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
DEFAULT_EMBEDDING_DIMENSION = int(os.getenv("PINECONE_DIMENSION", "768"))

DATABIQS_BASE_URL = os.getenv("DATABIQS_BASE_URL", "https://www.databiqs.com/")
DATABIQS_NAMESPACE = "databiqs"
PINECONE_INDEX_NAME2 = os.getenv("PINECONE_INDEX_NAME2", "databiqs-rag")

CORS_ORIGINS = [
    "https://ai-chatbot-ecru-three-19.vercel.app",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
CORS_ORIGIN_REGEX = r"https://ai-chatbot.*\.vercel\.app"


class ConfigurationError(RuntimeError):
    """Raised when a required API key or service configuration is missing."""


class FileProcessingError(ValueError):
    """Raised when an uploaded file cannot be parsed or contains no readable text."""


def get_gemini_api_key() -> str:
    """Return the configured Google Gemini API key or raise ConfigurationError."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise ConfigurationError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is missing in environment variables."
        )
    return key


def get_groq_api_key() -> str:
    """Return the configured Groq API key or raise ConfigurationError."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ConfigurationError("GROQ_API_KEY is missing in environment variables.")
    return key
