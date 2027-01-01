import numpy as np
from sentence_transformers import SentenceTransformer


def encode_documents(
    documents: list[str],
    embed: SentenceTransformer,
) -> np.ndarray:
    return np.asarray(
        embed.encode_document(documents, normalize_embeddings=True)
    )


def encode_query(
    query: str,
    embed: SentenceTransformer,
) -> np.ndarray:
    return np.asarray(
        embed.encode_query(query, normalize_embeddings=True)
    )
