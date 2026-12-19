# Ticket Text Classification Report (Part C)

## 1. Text Preprocessing (`src/text.py`)

`clean_text(s)` lowercases text and removes URLs, `@mentions`, `#hashtags`, order references (`#ORD...`), punctuation, and digits. `preprocess(s)` additionally removes English stop words and applies lightweight suffix stemming.

| # | Original Ticket | Cleaned | Preprocessed (Stemmed) |
|---|---|---|---|
| 1 | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` | `promis refund come account disappoint` |
| 2 | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | `got paneer instead of chicken wrong item delivered this is urgent` | `got paneer instead chicken wrong item deliver urgent` |
| 3 | `CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT` | `card was charged and the app says payment pending this is urgent` | `card charg app says payment pend urgent` |
| 4 | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` | `incomplete order deliver raita absent` |
| 5 | `order delayed by almost an hour, nobody is updating me, thanks` | `order delayed by almost an hour nobody is updating me thanks` | `order delay hour updat thank` |

---

## 2. Bag of Words, TF-IDF & Manual Calculation

* **Vocabulary size:** `174` unique terms
* **BoW matrix shape:** `(900, 174)` | **Zero cells:** `96.18%`
* **TF-IDF matrix shape:** `(900, 174)` | **Zero cells:** `96.18%`

### Manual TF-IDF Check (`doc_index = 0`, term = `'refund'`)

Preprocessed text: `promis refund come account disappoint` (5 terms, `'refund'` appears 1 time)

* `TF` = `1 / 5` = **`0.200000`**
* `DF` = `129 / 900` documents
* `IDF` = `log(900 / 129)` = **`1.942582`**
* **`TF-IDF`** = `0.200000 * 1.942582` = **`0.388516`**

**Top 5 terms in ticket 0 (manual TF-IDF):**
1. `come`: `0.716704`
2. `promis`: `0.562682`
3. `account`: `0.522548`
4. `disappoint`: `0.507943`
5. `refund`: `0.388516`

---

## 3. Class Balance (`data/raw/tickets.csv`, 900 rows)

| Category | Count |
|---|---:|
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |

The dataset is perfectly balanced (150 tickets per class; 80/20 stratified split gives 720 train / 180 test with 30 test tickets per class).

---

## 4. Classifier Comparison (Test Set, n = 180)

### Classifier 1: TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)

* **Macro-F1:** **`0.9500`** | **Accuracy:** `0.9500` | **Total Errors:** `9`

| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |

### Classifier 2: `all-MiniLM-L6-v2` (384-dim) + PyTorch MLP (`models/ticket_mlp_v1.pt`)

* **Architecture:** `Linear(384 -> 128) -> ReLU -> Dropout(0.3) -> Linear(128 -> 6)`
* **Training:** `CrossEntropyLoss`, Adam (`lr=1e-3`, `weight_decay=1e-4`), 100 epochs, batch size 32
* **Loss Curve:** Dropped smoothly from **`1.7182`** (epoch 1) → `0.1625` (epoch 10) → `0.0202` (epoch 50) → **`0.0106`** (epoch 100)
* **Macro-F1:** **`0.9779`** | **Accuracy:** `0.9778` | **Total Errors:** `4`

| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `app_or_account` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `food_quality` | 1.0000 | 0.9667 | 0.9831 | 30 |
| `late_delivery` | 1.0000 | 0.9667 | 0.9831 | 30 |
| `payment_failure` | 0.9677 | 1.0000 | 0.9836 | 30 |
| `refund_status` | 0.9667 | 0.9667 | 0.9667 | 30 |
| `wrong_or_missing_item` | 1.0000 | 1.0000 | 1.0000 | 30 |

### Why Embeddings + MLP Outperforms TF-IDF + LR Here

* **TF-IDF + LR (`0.9500` macro-F1)** relies on exact lexical overlap in a small 174-word vocabulary and easily gets pulled toward whichever secondary issue contains higher-IDF keywords.
* **Sentence Embeddings + PyTorch MLP (`0.9779` macro-F1)** captures semantic meaning across the whole sentence, cutting errors more than in half (from 9 down to 4) and achieving a perfect 1.0000 F1 on `wrong_or_missing_item`.
* **Choice for `classify_ticket()` in production (Parts E & F):** We keep **TF-IDF + LR** in `classify_ticket()` for fast, zero-dependency, low-latency CPU inference (~1 ms per ticket) while documenting **Embeddings + MLP** as the higher-accuracy deep-learning benchmark.

---

## 5. Error Analysis

Every single misclassification across both models occurred on **multi-issue tickets** containing the word **"also"** connecting two distinct complaints:

1. **[TF-IDF + LR]** True=`refund_status` | Pred=`wrong_or_missing_item` — *"Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!"*
2. **[TF-IDF + LR]** True=`refund_status` | Pred=`payment_failure` — *"refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks"*
3. **[TF-IDF + LR]** True=`refund_status` | Pred=`app_or_account` — *"cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice"*
4. **[TF-IDF + LR]** True=`wrong_or_missing_item` | Pred=`late_delivery` — *"MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice"*
5. **[Embeddings + MLP]** True=`food_quality` | Pred=`refund_status` — *"The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!"*

**Takeaway:** In real support operations, these tickets genuinely belong to *two* categories simultaneously. A single-label classifier is forced to pick one winner; a multi-label classifier or secondary-tag detector would handle `"..., also ..."` tickets cleanly.

## 6. Sanity Check

`classify_ticket('my order has not arrived and it is late')` → **`('late_delivery', 0.4620)`**