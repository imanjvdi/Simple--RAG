from pydantic import BaseModel
from dotenv import load_dotenv, find_dotenv
import os

_ = load_dotenv(find_dotenv(usecwd=True), override=True)

class Settings(BaseModel):
    chunk_size: int = int(os.getenv("CHUNK_SIZE", 700))
    overlap: int = int(os.getenv("OVERLAP", 120))
    k: int = int(os.getenv("K", 5))
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    persist_dir: str = os.getenv("PERSIST_DIR", "./rag_store")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    google_api_key: str | None = os.getenv("GOOGLE_API_KEY")

settings = Settings()
