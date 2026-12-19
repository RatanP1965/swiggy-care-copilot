import os
import glob
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

POLICY_DIRS = [os.path.join("data", "raw", "policies")]
CHROMA_DIR = os.path.join("vectorstore", "chroma_db")
COLLECTION_NAME = "swiggy_policies"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

_EMBEDDER = None
_COLLECTION = None


def _get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer(EMBED_MODEL_NAME)
    return _EMBEDDER


def _find_policy_files() -> list[str]:
    files = []
    for d in POLICY_DIRS:
        if os.path.isdir(d):
            files.extend(glob.glob(os.path.join(d, "*.md")))
            files.extend(glob.glob(os.path.join(d, "*.txt")))
    return sorted(set(files))


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 25) -> list[str]:
    """Word-based sliding window chunking with overlap."""
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Manual cosine similarity between two 1D vectors."""
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def build_index(chunk_size: int = 120, overlap: int = 25):
    """Load policy docs, chunk them, embed, and store in ChromaDB."""
    files = _find_policy_files()
    if not files:
        raise FileNotFoundError(
            f"No policy .md/.txt files found in {POLICY_DIRS}. Check your policy folder path."
        )

    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    embedder = _get_embedder()
    ids, docs, metadatas = [], [], []
    for fpath in files:
        fname = os.path.basename(fpath)
        with open(fpath, "r", encoding="utf-8") as f:
            content = f.read().strip()
        for idx, ch in enumerate(chunk_text(content, chunk_size=chunk_size, overlap=overlap)):
            ids.append(f"{fname}_chunk_{idx}")
            docs.append(ch)
            metadatas.append({"source": fname, "chunk_index": idx})

    embeddings = embedder.encode(docs, convert_to_numpy=True).tolist()
    collection.add(ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings)

    print(f"Indexed {len(docs)} chunks from {len(files)} policy files into {CHROMA_DIR}")
    return collection, docs, metadatas


def retrieve_policy(query: str, top_k: int = 3) -> list[dict]:
    """Reusable retrieval function for Parts E & F."""
    global _COLLECTION
    if _COLLECTION is None:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _COLLECTION = client.get_collection(COLLECTION_NAME)

    embedder = _get_embedder()
    q_emb = embedder.encode([query], convert_to_numpy=True).tolist()
    res = _COLLECTION.query(query_embeddings=q_emb, n_results=top_k)

    results = []
    for i in range(len(res["ids"][0])):
        dist = res["distances"][0][i]
        results.append({
            "id": res["ids"][0][i],
            "source": res["metadatas"][0][i]["source"],
            "score": round(1.0 - float(dist), 4),
            "text": res["documents"][0][i],
        })
    return results


def main():
    collection, docs, metadatas = build_index(chunk_size=120, overlap=25)

    test_queries = [
        "When is a customer eligible for a refund on a late delivery?",
        "What should I do if an item is missing from the order?",
        "Payment was deducted from my card but the order failed.",
    ]

    print("\n=== Retrieval Evaluation ===")
    for q in test_queries:
        print(f"\nQuery: {q}")
        hits = retrieve_policy(q, top_k=3)
        for rank, h in enumerate(hits, 1):
            print(f"  [{rank}] score={h['score']:.4f} | source={h['source']} | {h['text'][:120]}...")

    # Manual cosine similarity sanity check
    embedder = _get_embedder()
    q_vec = embedder.encode([test_queries[0]], convert_to_numpy=True)[0]
    d_vec = embedder.encode([docs[0]], convert_to_numpy=True)[0]
    print(f"\nManual cosine similarity (Query 1 vs Chunk 0): {cosine_similarity(q_vec, d_vec):.4f}")


if __name__ == "__main__":
    main()