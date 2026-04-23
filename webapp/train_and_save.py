"""
webapp/train_and_save.py
-------------------------
Huấn luyện & lưu 5 mô hình cho demo web:
    1. Logistic Regression  (TF-IDF)
    2. Naive Bayes          (TF-IDF)
    3. SVM (LinearSVC)      (TF-IDF)
    4. Random Forest        (TF-IDF)
    5. BERT (PhoBERT)       — embedding CLS + LogisticRegression head

Đầu vào   : uit_vsfc_train.csv / uit_vsfc_dev.csv / uit_vsfc_test.csv
Đầu ra    : webapp/models/<model>.joblib + webapp/models/metrics.json

Chạy:
    cd "Machine Learning and Applications"
    python -m webapp.train_and_save          # train 4 ML cổ điển
    python -m webapp.train_and_save --bert   # thêm mô hình PhoBERT (cần torch + transformers)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Cho phép chạy bằng `python webapp/train_and_save.py` lẫn `python -m webapp.train_and_save`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from webapp.preprocess import clean_text  # type: ignore
else:
    from .preprocess import clean_text

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS_DIR = HERE / "models"
MODELS_DIR.mkdir(exist_ok=True)

LABEL_NAMES = ["Negative", "Neutral", "Positive"]


# ---------- tải dữ liệu ----------
def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {
        "train": ROOT / "uit_vsfc_train.csv",
        "dev": ROOT / "uit_vsfc_dev.csv",
        "test": ROOT / "uit_vsfc_test.csv",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy CSV: " + ", ".join(missing)
            + "\nHãy chạy `python dataset.py` trước."
        )
    train = pd.read_csv(paths["train"])
    dev = pd.read_csv(paths["dev"])
    test = pd.read_csv(paths["test"])
    for df in (train, dev, test):
        df["text"] = df["text"].astype(str).map(clean_text)
        df["label"] = df["label"].astype(int)
    return train, dev, test


# ---------- 4 mô hình cổ điển ----------
def build_classical_models() -> dict[str, Pipeline]:
    tfidf_kw = dict(ngram_range=(1, 2), min_df=1, max_df=1.0, sublinear_tf=True)
    return {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_kw)),
            ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")),
        ]),
        "naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_kw)),
            ("clf", MultinomialNB(alpha=0.3)),
        ]),
        "svm": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_kw)),
            ("clf", LinearSVC(C=1.0, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_kw)),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=None, n_jobs=-1, random_state=42,
                class_weight="balanced",
            )),
        ]),
    }


def train_classical(train_df, dev_df, test_df, metrics: dict) -> None:
    X_train, y_train = train_df["text"].tolist(), train_df["label"].to_numpy()
    X_test,  y_test  = test_df["text"].tolist(),  test_df["label"].to_numpy()
    X_dev,   y_dev   = dev_df["text"].tolist(),   dev_df["label"].to_numpy()

    for name, pipe in build_classical_models().items():
        print(f"\n▶ Huấn luyện {name} …")
        t0 = time.time()
        pipe.fit(X_train, y_train)
        secs = time.time() - t0

        acc_dev = accuracy_score(y_dev, pipe.predict(X_dev))
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1m = f1_score(y_test, y_pred, average="macro")

        out = MODELS_DIR / f"{name}.joblib"
        joblib.dump(pipe, out)
        metrics[name] = {
            "accuracy": round(float(acc), 4),
            "accuracy_dev": round(float(acc_dev), 4),
            "f1_macro": round(float(f1m), 4),
            "train_seconds": round(secs, 2),
            "model_path": str(out.relative_to(ROOT)),
        }
        print(f"  · dev_acc={acc_dev:.4f} | test_acc={acc:.4f} | f1={f1m:.4f} | {secs:.1f}s")
        print(f"  · lưu: {out}")


# ---------- BERT (PhoBERT) ----------
def train_bert(train_df, dev_df, test_df, metrics: dict, model_name: str) -> None:
    """Trích CLS-embedding của PhoBERT rồi huấn luyện LogisticRegression — nhanh và hiệu quả."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        print(f"[!] Bỏ qua BERT vì thiếu thư viện: {exc}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n▶ BERT ({model_name}) trên {device} …")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    backbone = AutoModel.from_pretrained(model_name).to(device).eval()

    @torch.no_grad()
    def embed(texts: list[str], batch_size: int = 16) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
            ).to(device)
            out = backbone(**enc).last_hidden_state[:, 0, :]  # CLS
            vecs.append(out.cpu().numpy())
        return np.vstack(vecs)

    t0 = time.time()
    Xtr = embed(train_df["text"].tolist())
    Xdv = embed(dev_df["text"].tolist())
    Xts = embed(test_df["text"].tolist())

    clf = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced")
    clf.fit(Xtr, train_df["label"].to_numpy())
    secs = time.time() - t0

    acc_dev = accuracy_score(dev_df["label"], clf.predict(Xdv))
    y_pred = clf.predict(Xts)
    acc = accuracy_score(test_df["label"], y_pred)
    f1m = f1_score(test_df["label"], y_pred, average="macro")

    bundle_path = MODELS_DIR / "bert.joblib"
    joblib.dump(
        {"head": clf, "backbone_name": model_name, "max_length": 128},
        bundle_path,
    )
    metrics["bert"] = {
        "accuracy": round(float(acc), 4),
        "accuracy_dev": round(float(acc_dev), 4),
        "f1_macro": round(float(f1m), 4),
        "train_seconds": round(secs, 2),
        "model_path": str(bundle_path.relative_to(ROOT)),
        "backbone_name": model_name,
    }
    print(f"  · dev_acc={acc_dev:.4f} | test_acc={acc:.4f} | f1={f1m:.4f} | {secs:.1f}s")
    print(f"  · lưu: {bundle_path}")


# ---------- main ----------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", action="store_true", help="thêm mô hình PhoBERT (chậm hơn)")
    ap.add_argument(
        "--bert-model",
        default="vinai/phobert-base",
        help="tên mô hình nền (mặc định vinai/phobert-base)",
    )
    args = ap.parse_args()

    train_df, dev_df, test_df = load_splits()
    print(f"Train={len(train_df)} | Dev={len(dev_df)} | Test={len(test_df)}")

    metrics: dict = {"label_names": LABEL_NAMES}
    train_classical(train_df, dev_df, test_df, metrics)
    if args.bert:
        train_bert(train_df, dev_df, test_df, metrics, args.bert_model)

    # lưu bảng chỉ số để Flask hiển thị
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n✅ Đã lưu {len(metrics) - 1} mô hình vào {MODELS_DIR}")
    print(f"   metrics: {MODELS_DIR / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
