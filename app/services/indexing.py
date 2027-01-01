import re
import numpy as np
from uuid import uuid5, NAMESPACE_URL
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import AsyncQdrantClient
from qdrant_client.http.models import PointStruct
from sentence_transformers import SentenceTransformer

from app.services.embeddings import encode_documents
from app.services.qdrant import COLLECTION_NAME


@dataclass
class Chunk:
    section_id: str
    filename: str
    title: str
    text: str


DOCS_DIR: Path = Path(__file__).resolve().parents[2] / 'docs'


def _load_sections(text: str) -> list[str]:
    sections = re.split(r"^##[ \t]+", text, flags=re.MULTILINE)
    return [s.strip() for s in sections[1:] if s.strip()]


def _parse_section(section: str, filename: str) -> Chunk:
    header, _, content = section.partition("\n")
    section_id, title = header.split(maxsplit=1)
    return Chunk(
        section_id=section_id,
        filename=filename,
        title=title,
        text=content.strip(),
    )


def load_chunks() -> list[Chunk]:
    paths = list(DOCS_DIR.rglob('*.md'))

    chunks = []

    for path in paths:
        text = path.read_text()
        for section in _load_sections(text):
            chunks.append(
                _parse_section(section, path.name)
            )

    return chunks


async def upsert_chunks(
    chunks: list[Chunk],
    vectors: np.ndarray,
    qdrant: AsyncQdrantClient,
) -> None:
    points = []

    for chunk, vector in zip(chunks, vectors, strict=True):
        point = PointStruct(
            id=str(uuid5(NAMESPACE_URL, f"{chunk.filename}:{chunk.section_id}")),
            vector=vector.tolist(),
            payload={
                "section_id": chunk.section_id,
                "filename": chunk.filename,
                "title": chunk.title,
                "text": chunk.text,
            },
        )
        points.append(point)

    await qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )


async def index_documents(
    qdrant: AsyncQdrantClient,
    embed: SentenceTransformer,
) -> None:
    chunks = load_chunks()

    documents = [f"{chunk.title}\n{chunk.text}" for chunk in chunks]
    vectors = encode_documents(documents, embed)

    await upsert_chunks(chunks, vectors, qdrant)
