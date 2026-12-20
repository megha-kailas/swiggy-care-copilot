"""Policy chunking, sentence embeddings and cosine retrieval for Part D."""

import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.text import sentence_embeddings

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "data" / "raw" / "policies.md"
PROCESSED_DIR = ROOT / "data" / "processed"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_policy_text(path=POLICY_PATH):
    """Load the policy handbook without changing its original text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Policy handbook not found: {path}")
    return path.read_text(encoding="utf-8")


def section_chunker(text):
    """Return one original-text chunk for each policy section P01 to P12."""
    pattern = r"(?m)^##\s+(P\d{2})\s*-\s*(.+?)\s*$"
    matches = list(re.finditer(pattern, text))

    chunks = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        policy_id = match.group(1)
        section_text = text[start:end].strip()

        chunks.append({
            "chunk_id": policy_id,
            "policy_id": policy_id,
            "text": section_text
        })

    return chunks


def fixed_size_chunker(text, chunk_size=200):
    """Split the complete handbook into consecutive 200-character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    chunks = []
    for start in range(0, len(text), chunk_size):
        chunk_text = text[start:start + chunk_size]
        chunks.append({
            "chunk_id": f"FIXED_{len(chunks) + 1:03d}",
            "policy_id": None,
            "text": chunk_text,
            "start_char": start,
            "end_char": start + len(chunk_text)
        })

    return chunks


def cosine_sim(a, b):
    """Compute cosine similarity using dot product and vector magnitudes."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()

    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def embed_chunks(chunks):
    """Embed chunk texts with the Part C MiniLM helper."""
    texts = [chunk["text"] for chunk in chunks]
    vectors = sentence_embeddings(texts)

    assert vectors.ndim == 2
    assert vectors.shape == (len(chunks), 384)

    return vectors


def persist_store(chunks, vectors, output_path):
    """Persist each chunk ID, original text and embedding vector as JSONL."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(chunks) != len(vectors):
        raise ValueError("Chunk and vector counts do not match.")

    with output_path.open("w", encoding="utf-8") as file:
        for chunk, vector in zip(chunks, vectors):
            record = {
                "chunk_id": chunk["chunk_id"],
                "policy_id": chunk.get("policy_id"),
                "text": chunk["text"],
                "vector": np.asarray(vector, dtype=float).tolist()
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_store(store_path):
    """Load a JSONL chunk store and validate its vectors."""
    records = []
    with Path(store_path).open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    for record in records:
        if len(record["vector"]) != 384:
            raise ValueError(f"Invalid vector size in {record['chunk_id']}")

    return records


def retrieve(query, k=3, store=None):
    """Return the top-k chunks ranked by cosine similarity."""
    if not query or not str(query).strip():
        raise ValueError("Query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be positive.")
    if store is None:
        store = PROCESSED_DIR / "section_chunk_store.jsonl"

    records = load_store(store)
    if not records:
        return []

    query_vector = sentence_embeddings([str(query)])[0]

    results = []
    for record in records:
        score = cosine_sim(query_vector, record["vector"])
        results.append({
            "chunk_id": record["chunk_id"],
            "policy_id": record.get("policy_id"),
            "text": record["text"],
            "score": score
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:min(k, len(results))]


def verify_cosine_similarity(vectors, pairs=20):
    """Compare the custom cosine function with sklearn on vector pairs."""
    if len(vectors) < 2:
        raise ValueError("At least two vectors are required.")

    comparisons = []
    count = min(pairs, len(vectors) * (len(vectors) - 1) // 2)

    for i in range(count):
        a_index = i % len(vectors)
        b_index = (i + 1 + i // len(vectors)) % len(vectors)

        if a_index == b_index:
            b_index = (b_index + 1) % len(vectors)

        ours = cosine_sim(vectors[a_index], vectors[b_index])
        sklearn_value = float(
            cosine_similarity(
                vectors[a_index].reshape(1, -1),
                vectors[b_index].reshape(1, -1)
            )[0, 0]
        )

        comparisons.append(abs(ours - sklearn_value))

    largest_difference = max(comparisons)
    assert largest_difference <= 1e-6, (
        f"Cosine verification failed: {largest_difference}"
    )

    return {
        "pairs_checked": len(comparisons),
        "largest_absolute_difference": largest_difference
    }


def build_chunk_stores():
    """Build, embed and persist section and fixed-size stores."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    handbook = load_policy_text()

    section_chunks = section_chunker(handbook)
    fixed_chunks = fixed_size_chunker(handbook, chunk_size=200)

    assert len(section_chunks) == 12, (
        f"Expected 12 policy sections, found {len(section_chunks)}"
    )

    print(f"Section chunks: {len(section_chunks)}")
    print(f"Fixed-size chunks: {len(fixed_chunks)}")

    section_vectors = embed_chunks(section_chunks)
    fixed_vectors = embed_chunks(fixed_chunks)

    print("Section embedding shape:", section_vectors.shape)
    print("Fixed-size embedding shape:", fixed_vectors.shape)

    cosine_check = verify_cosine_similarity(section_vectors, pairs=20)
    print("Cosine verification:", cosine_check)

    section_path = PROCESSED_DIR / "section_chunk_store.jsonl"
    fixed_path = PROCESSED_DIR / "fixed_size_chunk_store.jsonl"

    persist_store(section_chunks, section_vectors, section_path)
    persist_store(fixed_chunks, fixed_vectors, fixed_path)

    return {
        "section_chunks": section_chunks,
        "fixed_chunks": fixed_chunks,
        "section_vectors": section_vectors,
        "fixed_vectors": fixed_vectors,
        "cosine_check": cosine_check,
        "section_path": section_path,
        "fixed_path": fixed_path
    }
