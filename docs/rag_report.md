# Policy RAG Report (Part D)

## 1. Indexing Summary (`src/rag.py`)

* **Policy directory:** `data/raw/policies/`
* **Documents indexed:** 3 (`late_delivery.md`, `missing_item.md`, `payment_failure.md`)
* **Chunking strategy:** Word-based sliding window (`chunk_size = 120`, `overlap = 25`)
* **Total chunks stored:** `3`
* **Embedding model:** `all-MiniLM-L6-v2` (384-dim)
* **Vector store:** Persistent ChromaDB (`vectorstore/chroma_db`, collection: `swiggy_policies`, metric: `cosine`)

---

## 2. Retrieval Evaluation

| Query | Rank 1 Source | Score | Rank 2 Source | Score | Rank 3 Source | Score |
|---|---|---:|---|---:|---|---:|
| When is a customer eligible for a refund on a late delivery? | `late_delivery.md` | 0.6720 | `missing_item.md` | 0.5536 | `payment_failure.md` | 0.4469 |
| What should I do if an item is missing from the order? | `missing_item.md` | 0.6760 | `late_delivery.md` | 0.3814 | `payment_failure.md` | 0.3147 |
| Payment was deducted from my card but the order failed. | `payment_failure.md` | 0.5437 | `missing_item.md` | 0.3855 | `late_delivery.md` | 0.3121 |

**Top-1 accuracy:** **3 / 3 (100%)**

---

## 3. Manual Cosine Similarity Check

* **Query 1 vs Chunk 0 (`late_delivery.md`):**
  * Manual `cosine_similarity(q_vec, d_vec)` = **`0.6720`**
  * ChromaDB `1 - cosine_distance` = **`0.6720`**
* The two values match exactly, confirming ChromaDB is storing and querying normalized cosine similarity properly.