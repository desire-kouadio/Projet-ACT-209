from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
    DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
    DATA_CHUNKS: Path = PROJECT_ROOT / "data" / "chunks"
    DATA_EVAL: Path = PROJECT_ROOT / "data" / "evaluation"
    CHROMA_DB_PATH: Path = PROJECT_ROOT / "data" / "chroma_db"

    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""

    DEFAULT_CHUNK_SIZE: int = 512
    DEFAULT_CHUNK_OVERLAP: int = 50
    DEFAULT_TOP_K: int = 5
    DEFAULT_TEMPERATURE: float = 0.3
    DEFAULT_EMBEDDING_MODEL: str = "text-embedding-3-small"
    DEFAULT_LLM: str = "gpt-4o-mini"


settings = Settings()
