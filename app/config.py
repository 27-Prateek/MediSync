# app/config.py
import os
from dotenv import load_dotenv

load_dotenv()

# Model
OLLAMA_MODEL = "mistral-nemo:12b-instruct-2407-q4_K_M"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ChromaDB — reads from Docker env or falls back to local
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_DB_PATH = "./data/chroma_db"

# Embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_RESULTS = 5

# LLM
LLM_TEMPERATURE = 0.15
LLM_MAX_TOKENS = 2048
CONFIDENCE_THRESHOLD = 0.65

# Drug API
OPENFDA_BASE_URL = "https://api.fda.gov/drug"
