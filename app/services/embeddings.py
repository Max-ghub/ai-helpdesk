from sentence_transformers import SentenceTransformer


def encode_documents(
    document: list[str],
    embed: SentenceTransformer,
):
    return embed.encode_document(document, normalize_embeddings=True)


def encode_query(
    query: str,
    embed: SentenceTransformer,
):
    return embed.encode_query(query, normalize_embeddings=True)
