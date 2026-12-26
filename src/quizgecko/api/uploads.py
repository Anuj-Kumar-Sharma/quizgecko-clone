import logging
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from langchain_qdrant import QdrantVectorStore

from quizgecko import storage
from quizgecko.db import queries
from quizgecko.ingestion.pipeline import ingest_file
from quizgecko.multimodal.audio import AUDIO_EXTENSIONS
from quizgecko.multimodal.document import DOCUMENT_TYPES
from quizgecko.multimodal.image import IMAGE_TYPES
from quizgecko.rag.vector_store import delete_vectors

logger = logging.getLogger(__name__)

# extension -> source type
SOURCE_TYPES = {
    **{suffix: kind for suffix, (kind, _) in DOCUMENT_TYPES.items()},
    **{suffix: "image" for suffix in IMAGE_TYPES},
    **{suffix: "audio" for suffix in AUDIO_EXTENSIONS},
}

def source_id_for(workspace_id: UUID, filename: str) -> UUID:
    """The same file name in the same workspace is the same source."""
    return uuid5(NAMESPACE_URL, f"{workspace_id}/{filename}")



def add_source(workspace_id: UUID, path: Path, store: QdrantVectorStore) -> dict:
    """Index and save the file at `path`. A failed new upload leaves nothing behind."""
    suffix = path.suffix.lower()
    source_id = source_id_for(workspace_id, path.name)
    prefix = f"{workspace_id}/{source_id}/"
    is_new = queries.find_source(source_id, workspace_id) is None
    # The file's own name plus a few characters of its source ID. They look random
    # but stay the same, so uploading the file again overwrites the stored copy.
    key = f"{prefix}{path.stem}-{source_id.hex[:6]}{suffix}"

    try:
        ingest_file(path, str(workspace_id), str(source_id), store)
        storage.save_file(key, path)
        logger.info("Original file saved to MinIO")
        source = queries.save_source(
            source_id,
            workspace_id,
            path.name,
            SOURCE_TYPES[suffix],
            key,
        )
    except Exception:
        logger.warning("Upload of %s failed", path.name)
        if is_new:  # a failed re-upload keeps the earlier version
            delete_vectors(store.client, str(workspace_id), str(source_id))
            storage.delete_files(prefix)
        raise

    logger.info("Source recorded in PostgreSQL")
    queries.delete_blueprint(workspace_id)
    logger.info("Old blueprint cleared, because the material changed")
    return source
