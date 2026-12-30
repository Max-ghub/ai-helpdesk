from qdrant_client import AsyncQdrantClient
from qdrant_client.models import VectorParams, Distance

COLLECTION_NAME = 'polka_docs'


async def ensure_collection(qdrant: AsyncQdrantClient, vector_size: int) -> None:
    vectors_config = VectorParams(
        size=vector_size,
        distance=Distance.COSINE,
    )

    if not await qdrant.collection_exists(COLLECTION_NAME):
        await qdrant.create_collection(COLLECTION_NAME, vectors_config=vectors_config)
        return

    collection = await qdrant.get_collection(COLLECTION_NAME)
    actual_config = collection.config.params.vectors
    if actual_config.size != vectors_config.size:
        raise RuntimeError(
            f"Несовпадение размерности векторов: "
            f"ожидалось {vectors_config.size}, получено {actual_config.size}"
        )
    elif actual_config.distance != vectors_config.distance:
        raise RuntimeError(
            f"Несовпадение дистанции векторов: "
            f"ожидалось {vectors_config.distance}, получено {actual_config.distance}"
        )
