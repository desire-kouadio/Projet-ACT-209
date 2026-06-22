import numpy as np
from openai import OpenAI

from src.config import settings


AVAILABLE_MODELS = {
    "text-embedding-3-small": {"dim": 1536, "description": "OpenAI — Rapide et économique"},
    "text-embedding-3-large": {"dim": 3072, "description": "OpenAI — Haute précision"},
}


class EmbeddingManager:
    def __init__(self, model_name: str = "text-embedding-3-small"):
        self.model_name = model_name
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.dimension = AVAILABLE_MODELS.get(model_name, {}).get("dim", 1536)

    def embed(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(model=self.model_name, input=batch)
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)
            print(f"  Embedded {min(i + batch_size, len(texts))}/{len(texts)}")
        return np.array(all_embeddings)

    def embed_query(self, query: str) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model_name, input=[query])
        return np.array(response.data[0].embedding)
