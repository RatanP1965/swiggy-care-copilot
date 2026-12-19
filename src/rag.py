import json
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

POLICY_PATH = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.json")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

IN_SCOPE_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]

_model = None


def get_embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def load_policies_text(path: str = POLICY_PATH) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def section_chunk(text: str) -> list[dict]:
    """Split handbook into 12 chunks, one per policy section (P01–P12)."""
    parts = re.split(r"(?=^##\s+P\d{2}\b)", text, flags=re.MULTILINE)
    chunks = []
    for part in parts:
        part = part.strip()
        m = re.match(r"^##\s+(P\d{2})\s*[-–]\s*(.+)", part)
        if m:
            pid = m.group(1)
            chunks.append({"id": pid, "policy_id": pid, "text": part})
    return chunks


def fixed_size_chunk(text: str, chunk_size: int = 200) -> list[dict]:
    """Split the full handbook text into fixed-size 200-character chunks."""
    chunks = []
    for i in range(0, len(text), chunk_size):
        piece = text[i : i + chunk_size]
        chunks.append({"id": f"F{i // chunk_size + 1:02d}", "text": piece})
    return chunks


def cosine_sim(a, b) -> float:
    """Manual cosine similarity using dot product and vector magnitudes."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    assert vecs.shape[1] == 384, f"Expected 384-dim embeddings, got {vecs.shape[1]}"
    return vecs


def build_and_save_store(policy_path: str = POLICY_PATH, store_path: str = STORE_PATH) -> list[dict]:
    text = load_policies_text(policy_path)
    chunks = section_chunk(text)
    vecs = embed_texts([c["text"] for c in chunks])
    store = []
    for c, v in zip(chunks, vecs):
        store.append({"id": c["id"], "policy_id": c["policy_id"], "text": c["text"], "vector": v.tolist()})
    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(store, f)
    return store


def load_store(store_path: str = STORE_PATH) -> list[dict]:
    if not os.path.exists(store_path):
        return build_and_save_store(store_path=store_path)
    with open(store_path, "r", encoding="utf-8") as f:
        return json.load(f)


def retrieve(query: str, k: int = 3, store: list[dict] | None = None) -> list[dict]:
    """Embed query and return top-k chunks sorted by descending cosine similarity."""
    if store is None:
        store = load_store()
    q_vec = embed_texts([query])[0]
    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append({"id": entry["id"], "text": entry["text"], "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(query: str, chunks: list[dict], k: int = 3) -> list[dict]:
    """Baseline keyword scorer: count of non-stopword query terms present in chunk."""
    q_words = [
        w for w in re.findall(r"[a-z0-9]+", query.lower())
        if w not in ENGLISH_STOP_WORDS
    ]
    scored = []
    for c in chunks:
        c_lower = c["text"].lower()
        hits = sum(1 for w in q_words if w in c_lower)
        scored.append({"id": c["id"], "text": c["text"], "score": float(hits)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def main():
    raw_text = load_policies_text()
    sec_chunks = section_chunk(raw_text)
    fix_chunks = fixed_size_chunk(raw_text, chunk_size=200)

    print(f"Section chunks: {len(sec_chunks)}")
    print(f"Fixed-size (200-char) chunks: {len(fix_chunks)}")

    print("\n--- Sample Fixed-Size Chunks (showing mid-word/mid-sentence cuts) ---")
    for c in fix_chunks[:3]:
        print(f"[{c['id']}] {repr(c['text'])}")

    # Embed both and verify 384 dims
    sec_vecs = embed_texts([c["text"] for c in sec_chunks])
    fix_vecs = embed_texts([c["text"] for c in fix_chunks])
    print(f"\nSection embeddings shape: {sec_vecs.shape}")
    print(f"Fixed embeddings shape:   {fix_vecs.shape}")

    # Verify manual cosine_sim vs sklearn on 20 pairs
    diffs = []
    for i in range(20):
        a = sec_vecs[i % len(sec_vecs)]
        b = sec_vecs[(i + 1) % len(sec_vecs)]
        manual = cosine_sim(a, b)
        lib = float(sk_cosine_similarity([a], [b])[0, 0])
        diffs.append(abs(manual - lib))
    max_diff = max(diffs)
    assert max_diff < 1e-6, f"cosine_sim mismatch: {max_diff}"
    print(f"Max abs diff (manual vs sklearn cosine_similarity over 20 pairs): {max_diff:.2e}")

    # Persist section store
    store = build_and_save_store()
    print(f"Saved section store to {STORE_PATH} ({len(store)} entries)")

    # Build fixed-size store with overlapping policy IDs for hit evaluation
    fix_store = []
    for c, v in zip(fix_chunks, fix_vecs):
        # map chunk to any section whose text overlaps it
        matched_pids = set()
        for sc in sec_chunks:
            if sc["text"][:40] in c["text"] or c["text"][:40] in sc["text"] or any(
                line.strip() and line.strip() in sc["text"]
                for line in c["text"].splitlines()
                if len(line.strip()) > 15
            ):
                matched_pids.add(sc["id"])
        fix_store.append({"id": c["id"], "text": c["text"], "vector": v.tolist(), "pids": matched_pids})

    # Evaluate 12 in-scope questions
    sec_h1 = sec_h3 = 0
    fix_h1 = fix_h3 = 0
    kw_h1 = kw_h3 = 0

    print("\n--- Retrieval Evaluation (12 in-scope questions) ---")
    print("| # | Question | Target | Section top-1 | Fixed top-1 | Keyword top-1 |")
    print("|---:|---|---|---|---|---|")
    for idx, (q, target) in enumerate(IN_SCOPE_QUESTIONS, 1):
        s_res = retrieve(q, k=3, store=store)
        f_res = retrieve(q, k=3, store=fix_store)
        k_res = keyword_retrieve(q, sec_chunks, k=3)

        s_ids = [r["id"] for r in s_res]
        kw_ids = [r["id"] for r in k_res]
        f_map = {e["id"]: e["pids"] for e in fix_store}

        if s_ids[0] == target:
            sec_h1 += 1
        if target in s_ids:
            sec_h3 += 1
        if target in f_map[f_res[0]["id"]]:
            fix_h1 += 1
        if any(target in f_map[r["id"]] for r in f_res):
            fix_h3 += 1
        if kw_ids[0] == target:
            kw_h1 += 1
        if target in kw_ids:
            kw_h3 += 1

        print(f"| {idx} | {q} | {target} | {s_ids[0]} ({s_res[0]['score']:.3f}) | {f_res[0]['id']} ({f_res[0]['score']:.3f}) | {kw_ids[0]} ({k_res[0]['score']:.0f}) |")

    print(f"\nSection Chunker: hit@1 = {sec_h1}/12 ({sec_h1/12:.1%}), hit@3 = {sec_h3}/12 ({sec_h3/12:.1%})")
    print(f"Fixed Chunker:   hit@1 = {fix_h1}/12 ({fix_h1/12:.1%}), hit@3 = {fix_h3}/12 ({fix_h3/12:.1%})")
    print(f"Keyword Base:    hit@1 = {kw_h1}/12 ({kw_h1/12:.1%}), hit@3 = {kw_h3}/12 ({kw_h3/12:.1%})")

if __name__ == "__main__":
    main()