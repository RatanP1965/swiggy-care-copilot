import os
import re
import math
import joblib
import numpy as np
import pandas as pd
from collections import Counter

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sentence_transformers import SentenceTransformer

TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
MODELS_DIR = "models"
TFIDF_MODEL_PATH = os.path.join(MODELS_DIR, "ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = os.path.join(MODELS_DIR, "ticket_mlp_v1.pt")

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Task 1: Text Cleaning & Preprocessing
# ---------------------------------------------------------------------------

def clean_text(s: str) -> str:
    """Lowercase; strip URLs, mentions, hashtags, order refs, punctuation, digits."""
    if not isinstance(s, str):
        return ""
    s = s.lower()
    # Remove web addresses
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    # Remove user mentions and hashtags
    s = re.sub(r"@\w+|#\w+", " ", s)
    # Remove order references like order #ORD000123 or #ORD000123
    s = re.sub(r"\border\s*#?ord\d+\b", " ", s)
    s = re.sub(r"\bord\d+\b", " ", s)
    # Remove punctuation and digits (keep only a-z and whitespace)
    s = re.sub(r"[^a-z\s]", " ", s)
    # Collapse whitespace
    tokens = s.split()
    return " ".join(tokens)


def _simple_stem(word: str) -> str:
    """Lightweight suffix stripper (stemming) without external downloads."""
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            if suffix == "ies":
                return word[:-3] + "y"
            return word[:-len(suffix)]
    return word


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and apply stemming."""
    cleaned = clean_text(s)
    tokens = [w for w in cleaned.split() if w not in ENGLISH_STOP_WORDS]
    stemmed = [_simple_stem(w) for w in tokens]
    return " ".join(stemmed)


# ---------------------------------------------------------------------------
# Task 2: Manual TF-IDF Function
# ---------------------------------------------------------------------------

def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """
    Compute TF-IDF manually for a single term in corpus[doc_index]:
      TF  = (count of term in doc) / (total terms in doc)
      IDF = log(total docs / docs containing term)
      TF-IDF = TF * IDF
    """
    docs_tokens = [doc.split() for doc in corpus]
    target_tokens = docs_tokens[doc_index]
    if not target_tokens:
        return 0.0
    term_count = target_tokens.count(term)
    tf = term_count / len(target_tokens)
    n_docs = len(docs_tokens)
    df_count = sum(1 for toks in docs_tokens if term in toks)
    if df_count == 0 or term_count == 0:
        return 0.0
    idf = math.log(n_docs / df_count)
    return tf * idf


# ---------------------------------------------------------------------------
# Task 5: PyTorch MLP Definition
# ---------------------------------------------------------------------------

class TicketMLP(nn.Module):
    def __init__(self, in_dim: int = 384, hidden_dim: int = 128, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Inference Function for Parts E & F
# ---------------------------------------------------------------------------

_CACHED_TFIDF = None

def classify_ticket(text: str) -> tuple[str, float]:
    """Return (predicted_category, confidence) using the chosen TF-IDF + LR pipeline."""
    global _CACHED_TFIDF
    if _CACHED_TFIDF is None:
        _CACHED_TFIDF = joblib.load(TFIDF_MODEL_PATH)
    cleaned = preprocess(text)
    probs = _CACHED_TFIDF.predict_proba([cleaned])[0]
    idx = int(np.argmax(probs))
    category = str(_CACHED_TFIDF.classes_[idx])
    confidence = float(probs[idx])
    return category, confidence


# ---------------------------------------------------------------------------
# Main Training & Reporting Script
# ---------------------------------------------------------------------------

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = pd.read_csv(TICKETS_PATH)

    # Task 1: Show 5 examples of cleaning
    df["clean_text"] = df["ticket_text"].apply(clean_text)
    df["preprocessed"] = df["ticket_text"].apply(preprocess)

    print("=== Task 1: Sample Cleaned Tickets ===")
    for i in range(5):
        print(f"[{i+1}] Original : {df['ticket_text'].iloc[i]}")
        print(f"    Cleaned  : {df['clean_text'].iloc[i]}")
        print(f"    Stemmed  : {df['preprocessed'].iloc[i]}")

    # Task 2: Bag of Words and TF-IDF matrix stats
    corpus = df["preprocessed"].tolist()
    bow_vec = CountVectorizer()
    X_bow = bow_vec.fit_transform(corpus)
    tfidf_vec = TfidfVectorizer()
    X_tfidf = tfidf_vec.fit_transform(corpus)

    bow_zeros = (1.0 - X_bow.nnz / (X_bow.shape[0] * X_bow.shape[1])) * 100
    tfidf_zeros = (1.0 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])) * 100

    print("\n=== Task 2: BoW & TF-IDF Matrix Stats ===")
    print(f"Vocabulary size : {len(bow_vec.vocabulary_)}")
    print(f"BoW shape       : {X_bow.shape} | Zero cells: {bow_zeros:.2f}%")
    print(f"TF-IDF shape    : {X_tfidf.shape} | Zero cells: {tfidf_zeros:.2f}%")

    # Manual TF-IDF demonstration on a ticket containing 'refund'
    refund_indices = [i for i, doc in enumerate(corpus) if "refund" in doc.split()]
    doc_idx = refund_indices[0] if refund_indices else 0
    term_demo = "refund" if refund_indices else corpus[doc_idx].split()[0]
    toks = corpus[doc_idx].split()
    tf_val = toks.count(term_demo) / len(toks)
    df_val = sum(1 for d in corpus if term_demo in d.split())
    idf_val = math.log(len(corpus) / df_val)
    manual_score = tfidf_manual(corpus, doc_idx, term_demo)

    print(f"\n--- Manual TF-IDF Demo (doc_index={doc_idx}, term='{term_demo}') ---")
    print(f"Preprocessed text: {corpus[doc_idx]}")
    print(f"Total terms in doc: {len(toks)} | Count('{term_demo}'): {toks.count(term_demo)}")
    print(f"TF  = {toks.count(term_demo)} / {len(toks)} = {tf_val:.6f}")
    print(f"DF  = {df_val} / {len(corpus)} docs")
    print(f"IDF = log({len(corpus)} / {df_val}) = {idf_val:.6f}")
    print(f"TF-IDF = {manual_score:.6f}")

    term_scores = {t: tfidf_manual(corpus, doc_idx, t) for t in set(toks)}
    top5 = sorted(term_scores.items(), key=lambda x: x[1], reverse=True)[:5]
    print("Top 5 terms in this ticket (manual TF-IDF):")
    for t, sc in top5:
        print(f"  {t:15s}: {sc:.6f}")

    # Task 3: Class balance
    print("\n=== Task 3: Class Balance ===")
    print(df["category"].value_counts().sort_index().to_string())

    # Task 4: Stratified 80/20 split
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["category"]
    )
    categories = sorted(df["category"].unique())
    cat_to_idx = {c: i for i, c in enumerate(categories)}

    print("\n=== Task 4: Classifier 1 (TF-IDF + Logistic Regression) ===")
    from sklearn.pipeline import Pipeline
    tfidf_pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    tfidf_pipe.fit(train_df["preprocessed"], train_df["category"])
    pred_tfidf = tfidf_pipe.predict(test_df["preprocessed"])
    macro_f1_tfidf = f1_score(test_df["category"], pred_tfidf, average="macro")

    print(f"Macro-F1 (TF-IDF + LR): {macro_f1_tfidf:.4f}")
    print(classification_report(test_df["category"], pred_tfidf, digits=4))
    cm_tfidf = confusion_matrix(test_df["category"], pred_tfidf, labels=categories)
    print("Confusion Matrix (TF-IDF + LR):")
    print(pd.DataFrame(cm_tfidf, index=categories, columns=categories).to_string())
    joblib.dump(tfidf_pipe, TFIDF_MODEL_PATH)
    print(f"Saved {TFIDF_MODEL_PATH}")

    # Task 5: Classifier 2 (all-MiniLM-L6-v2 + PyTorch MLP)
    print("\n=== Task 5: Classifier 2 (Sentence Embeddings + PyTorch MLP) ===")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    X_train_emb = embedder.encode(train_df["clean_text"].tolist(), convert_to_numpy=True)
    X_test_emb = embedder.encode(test_df["clean_text"].tolist(), convert_to_numpy=True)
    assert X_train_emb.shape[1] == 384 and X_test_emb.shape[1] == 384, "Expected 384-dim embeddings!"
    print(f"Embedding shapes: train={X_train_emb.shape}, test={X_test_emb.shape}")

    y_train_idx = np.array([cat_to_idx[c] for c in train_df["category"]])
    y_test_idx = np.array([cat_to_idx[c] for c in test_df["category"]])

    torch.manual_seed(42)
    X_tr_t = torch.tensor(X_train_emb, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train_idx, dtype=torch.long)
    X_te_t = torch.tensor(X_test_emb, dtype=torch.float32)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=True)
    mlp = TicketMLP(in_dim=384, hidden_dim=128, num_classes=len(categories), dropout=0.3)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 100
    print("\nEpoch | Train Loss")
    print("-" * 20)
    for epoch in range(1, epochs + 1):
        mlp.train()
        running_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()          # 1. Clear gradients
            logits = mlp(bx)               # 2. Forward pass
            loss = criterion(logits, by)   # 3. Loss
            loss.backward()                # 4. Backward pass
            optimizer.step()               # 5. Parameter update
            running_loss += loss.item() * len(bx)
        avg_loss = running_loss / len(train_df)
        if epoch == 1 or epoch % 10 == 0:
            print(f"{epoch:5d} | {avg_loss:.4f}")

    # Evaluate in eval mode with no gradients
    mlp.eval()
    with torch.no_grad():
        test_logits = mlp(X_te_t)
        pred_mlp_idx = torch.argmax(test_logits, dim=1).numpy()
    pred_mlp = [categories[i] for i in pred_mlp_idx]
    macro_f1_mlp = f1_score(test_df["category"], pred_mlp, average="macro")

    print(f"\nMacro-F1 (Embeddings + PyTorch MLP): {macro_f1_mlp:.4f}")
    print(classification_report(test_df["category"], pred_mlp, digits=4))
    cm_mlp = confusion_matrix(test_df["category"], pred_mlp, labels=categories)
    print("Confusion Matrix (Embeddings + PyTorch MLP):")
    print(pd.DataFrame(cm_mlp, index=categories, columns=categories).to_string())

    torch.save(
        {"state_dict": mlp.state_dict(), "categories": categories, "in_dim": 384, "hidden_dim": 128},
        MLP_MODEL_PATH,
    )
    print(f"Saved {MLP_MODEL_PATH}")

    # Task 6: Error Analysis (at least 5 distinct misclassified tickets)
    print("\n=== Task 6: Error Analysis ===")
    errors = []
    for i in range(len(test_df)):
        true_c = test_df["category"].iloc[i]
        p_t = pred_tfidf[i]
        p_m = pred_mlp[i]
        txt = test_df["ticket_text"].iloc[i]
        if p_t != true_c:
            errors.append(("TF-IDF + LR", txt, true_c, p_t))
        elif p_m != true_c:
            errors.append(("Embeddings + MLP", txt, true_c, p_m))

    print(f"Total TF-IDF errors: {sum(pred_tfidf != test_df['category'].values)} | MLP errors: {sum(np.array(pred_mlp) != test_df['category'].values)}")
    for idx, (clf_name, txt, true_c, pred_c) in enumerate(errors[:8], 1):
        print(f"{idx}. [{clf_name}] True={true_c} | Pred={pred_c}")
        print(f"   Text: {txt}")

    # Quick sanity check on classify_ticket
    sample_q = "my order has not arrived and it is late"
    c_pred, c_conf = classify_ticket(sample_q)
    print(f"\nSanity check -> classify_ticket('{sample_q}') = ('{c_pred}', {c_conf:.4f})")


if __name__ == "__main__":
    main()