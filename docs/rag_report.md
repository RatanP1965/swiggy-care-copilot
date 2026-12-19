# Policy RAG & Grounded Answers Report (Part D)

## 1. Chunking Comparison (`src/rag.py`)

* **Policy source:** `data/raw/policies.md` (12 policies: `P01` to `P12`)
* **Section chunker:** **12 chunks** (one per policy section, preserving the `P01`–`P12` ID with each chunk)
* **Fixed-size chunker (200 chars):** **15 chunks**

### Three Fixed-Size Chunks Cut Mid-Word / Mid-Sentence

1. **`[F01]`:** `'# Care Policy Handbook\n\n## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or'`
2. **`[F02]`:** `' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'`
3. **`[F03]`:** `'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'`

**Impact on meaning:** Cutting blindly at 200 characters splits words in half (`paym` / `ent`, `pl` / `aced`) and separates a rule from its condition (`60 minutes or` / `more after the promised ETA`). This destroys semantic coherence for embeddings and breaks policy attribution when the retrieved chunk omits its `## Pxx` heading.

---

## 2. Embeddings & Manual Cosine Similarity Verification

* **Embedding model:** `all-MiniLM-L6-v2` (384 dimensions)
* **Section embeddings shape:** `(12, 384)`
* **Fixed-size embeddings shape:** `(15, 384)`
* **Manual `cosine_sim(a, b)` vs `sklearn.metrics.pairwise.cosine_similarity`:**
  * Checked across **20 vector pairs**
  * **Max absolute difference:** `5.59e-08` (passes `< 1e-6` threshold)
* **Persisted store:** `data/processed/policy_store.json` (12 entries with `id`, `policy_id`, `text`, and 384-dim `vector`)

---

## 3. Retrieval Evaluation (12 In-Scope Questions)

| # | Question | Target | Section Top-1 | Fixed Top-1 | Keyword Top-1 |
|---:|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.446) | F05 (0.410) | P04 (2) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.534) | F03 (0.482) | P05 (1) |
| 3 | They forgot to include my raita | P03 | P03 (0.308) | F04 (0.274) | P01 (0) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.276) | F05 (0.249) | P04 (1) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.519) | F06 (0.471) | P02 (2) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.551) | F08 (0.499) | P02 (2) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.409) | F09 (0.478) | P07 (3) |
| 8 | Can I use two coupons together? | P08 | P08 (0.425) | F10 (0.380) | P06 (1) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.491) | F11 (0.365) | P09 (2) |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.531) | F13 (0.411) | P02 (1) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.662) | F08 (0.484) | P11 (4) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.332) | F15 (0.304) | P02 (1) |

### Summary Metrics

| Method | hit@1 | hit@3 |
|---|---:|---:|
| **Section Chunker (`P01`–`P12`)** | **10 / 12 (83.3%)** | **11 / 12 (91.7%)** |
| Fixed-Size Chunker (200 chars) | 10 / 12 (83.3%) | 11 / 12 (91.7%) |
| Keyword Baseline | 4 / 12 (33.3%) | 9 / 12 (75.0%) |

### Vocabulary Gaps (Keyword Fails, Semantic Succeeds)

* **Q2 (`P02`):** Uses *"money is back in my bank account"* instead of the policy term *"refunds"*.
* **Q3 (`P03`):** Uses *"forgot to include my raita"* instead of *"missing or incorrect item"*.
* **Q5 (`P05`):** Matches `P02` on generic words (*"UPI"*, *"order"*) rather than the semantic meaning *"debited ... did not go through"* (`P05`).
* **Q6 (`P06`):** Uses *"pay by cash"* instead of the exact phrase *"Cash on Delivery"*.
* **Q8 (`P08`):** Uses *"coupons"* instead of the policy term *"promo code"*.
* **Q10 (`P10`):** Generic word *"order"* / *"app"* overlap pushed `P02` above the true app-crash policy (`P10`).

### Semantic Retrieval Failures

* **Q1 (`P01` → retrieved `P04`, `0.446`):** Colloquial phrasing (*"reached after an hour"*, *"wait"*) lacked strong lexical/semantic cues like *"late"* or *"promised ETA"*, causing slight overlap with food-delivery complaints in `P04`.
* **Q12 (`P12` → retrieved `P03`, `0.332`):** Uses *"three days"* and *"nobody solved my issue"* instead of *"unresolved for 48 hours"* or *"escalated"*.

---

## 4. Hallucination Check (`MIN_SCORE = 0.35`)

* **Threshold choice:** `MIN_SCORE = 0.35` was chosen because all three out-of-scope queries scored between **`0.0207`** and **`0.1381`**, leaving a wide safety margin below `0.35`.

| Type | Target | Top Retrieved | Top-1 Score | Refused? | Query |
|---|---|---|---|---|---|
| IN | P01 | P04 | 0.4460 | False | My food reached after an hour, do I get anything for the wait? |
| IN | P02 | P02 | 0.5340 | False | How long until the money is back in my bank account after cancelling? |
| IN | P03 | P03 | 0.3080 | True | They forgot to include my raita |
| IN | P04 | P04 | 0.2763 | True | The biryani was stone cold and soggy when it arrived |
| IN | P05 | P05 | 0.5190 | False | Amount debited from my UPI but the order did not go through |
| IN | P06 | P06 | 0.5507 | False | Can I pay by cash for a 3000 rupee order? |
| IN | P07 | P07 | 0.4088 | False | I changed my mind right after placing the order, any charge? |
| IN | P08 | P08 | 0.4246 | False | Can I use two coupons together? |
| IN | P09 | P09 | 0.4905 | False | I got a new SIM and need to update my registered number |
| IN | P10 | P10 | 0.5306 | False | The app freezes whenever I open the cart |
| IN | P11 | P11 | 0.6623 | False | Do Gold members pay delivery fee on small orders? |
| IN | P12 | P03 | 0.3322 | True | Nobody solved my issue for three days, who do I talk to? |
| OOS | — | P11 | 0.0207 | **True** | What is the capital of Australia? |
| OOS | — | P10 | 0.1381 | **True** | Recommend a good laptop under 60000 rupees |
| OOS | — | P02 | 0.0462 | **True** | How do I invest in mutual funds? |

* **In-scope correct policy cited:** **8 / 12** (wrongly refused: **3 / 12** — `P03`, `P04`, and `P12`, which scored `0.3080`, `0.2763`, and `0.3322` respectively)
* **Out-of-scope correctly refused:** **3 / 3** (`No policy found for this question.`)

---

## 5. RAG vs. Fine-Tuning

A care policy handbook changes frequently—operational thresholds such as the 30-minute (50 INR) and 60-minute (100 INR) late-delivery credits, refund windows, or Cash on Delivery caps are routinely updated. With **RAG (retrieval-augmented generation)**, updating a rule only requires editing `data/raw/policies.md` and re-indexing 12 chunks in seconds, with zero retraining cost. Retrieval also forces the assistant to quote the exact governing policy ID (`[P01]`–`[P12]`), preventing hallucinated rules and providing an audit trail for care managers. In contrast, fine-tuning bakes policies into model weights, making them slow to update, prone to catastrophic forgetting, and unable to cite the live source text reliably.

Where a **trained model** is strictly better than retrieval in this project is **Part B's refund-risk prediction** (`XGBClassifier` on tabular features) and **Part C's ticket routing** (`ticket_mlp_v1.pt` / `ticket_tfidf_v1.pkl`). Predicting a refund probability from numeric order signals (`delay_min`, `restaurant_rating`, `payment_mode`, `customer_tenure_days`) requires learning statistical decision boundaries across thousands of labeled examples—something text retrieval cannot perform.