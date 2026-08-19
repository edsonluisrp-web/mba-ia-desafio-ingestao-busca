import os
import time
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from config import DATABASE_URL, PDF_PATH, PG_VECTOR_COLLECTION_NAME, get_embeddings

load_dotenv()

INGEST_BATCH_SIZE = int(os.getenv("INGEST_BATCH_SIZE", "20"))
INGEST_BATCH_DELAY_SECONDS = float(os.getenv("INGEST_BATCH_DELAY_SECONDS", "2"))


def _is_rate_limit_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "429" in message or "resource_exhausted" in message or "quota" in message


@retry(
    retry=retry_if_exception(_is_rate_limit_error),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    stop=stop_after_attempt(6),
)
def _add_batch(store: PGVector, batch, batch_ids):
    store.add_documents(documents=batch, ids=batch_ids)


def ingest_pdf():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF não encontrado em: {PDF_PATH}")

    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Nenhum chunk foi gerado a partir do PDF.")

    ids = [str(uuid4()) for _ in chunks]

    embeddings = get_embeddings()

    store = PGVector(
        embeddings=embeddings,
        collection_name=PG_VECTOR_COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    total = len(chunks)
    for start in range(0, total, INGEST_BATCH_SIZE):
        end = min(start + INGEST_BATCH_SIZE, total)
        _add_batch(store, chunks[start:end], ids[start:end])
        print(f"  {end}/{total} chunks enviados...")
        if end < total:
            time.sleep(INGEST_BATCH_DELAY_SECONDS)

    print(
        f"Ingestão concluída: {len(chunks)} chunks armazenados na coleção "
        f"'{PG_VECTOR_COLLECTION_NAME}'."
    )


if __name__ == "__main__":
    ingest_pdf()
