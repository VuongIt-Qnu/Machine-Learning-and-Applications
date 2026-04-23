"""
webapp/app.py
-------------
Flask backend phục vụ giao diện phân tích cảm xúc bình luận.

Chạy:
    cd "Machine Learning and Applications"
    python -m webapp.app
sau đó mở http://127.0.0.1:5000/
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from webapp.preprocess import clean_text  # type: ignore
else:
    from .preprocess import clean_text

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"

LABEL_NAMES = ["Negative", "Neutral", "Positive"]
# màu badge cảm xúc
LABEL_COLORS = {"Negative": "#e53935", "Neutral": "#607d8b", "Positive": "#2e7d32"}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "svm": "SVM (LinearSVC)",
    "random_forest": "Random Forest",
    "bert": "BERT (PhoBERT)",
}

# Mô hình PhoBERT tiếng Việt đã được fine-tune sẵn cho sentiment 3 lớp — dùng khi
# chưa có `bert.joblib` trong thư mục models/ để BERT hoạt động ngay lập tức.
PRETRAINED_SENTIMENT_MODEL = "wonrax/phobert-base-vietnamese-sentiment"
# Mapping id → tên lớp của mô hình trên (kiểm tra bằng config.id2label):
#   0 = NEG, 1 = POS, 2 = NEU → cần ánh xạ sang LABEL_NAMES.
PRETRAINED_ID2NAME = {0: "Negative", 1: "Positive", 2: "Neutral"}

app = Flask(
    __name__,
    template_folder=str(HERE / "templates"),
    static_folder=str(HERE / "static"),
)


# ---------- tải metric + các mô hình sklearn ----------
def _load_metrics() -> dict:
    fp = MODELS_DIR / "metrics.json"
    if not fp.exists():
        return {"label_names": LABEL_NAMES}
    return json.loads(fp.read_text(encoding="utf-8"))


def _load_sklearn_models() -> dict:
    out = {}
    for key in ("logistic_regression", "naive_bayes", "svm", "random_forest"):
        fp = MODELS_DIR / f"{key}.joblib"
        if fp.exists():
            out[key] = joblib.load(fp)
    return out


# ---------- BERT wrapper ----------
class BertWrapper:
    """
    Hỗ trợ 2 chế độ:
      • Trained: đọc `bert.joblib` gồm {head: LogisticRegression, backbone_name, max_length}.
      • Pretrained: dùng mô hình PhoBERT-sentiment công khai (AutoModelForSequenceClassification).
    """

    def __init__(self, trained_bundle: Path | None):
        self.mode: str = "untrained"
        self.backbone_name: str = PRETRAINED_SENTIMENT_MODEL
        self.max_length: int = 128
        self.head = None  # sklearn head khi mode == "trained"

        if trained_bundle and trained_bundle.exists():
            data = joblib.load(trained_bundle)
            self.head = data["head"]
            self.backbone_name = data.get("backbone_name", self.backbone_name)
            self.max_length = int(data.get("max_length", 128))
            self.mode = "trained"
        else:
            self.mode = "pretrained"

        # lazy-init cho thư viện nặng
        self._tok = None
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._id2name = PRETRAINED_ID2NAME.copy()
        self._lock = threading.Lock()
        self._load_error: str | None = None

    # --- lazy loader ---
    def _ensure_loaded(self):
        if self._model is not None or self._load_error:
            return
        with self._lock:
            if self._model is not None or self._load_error:
                return
            try:
                import torch  # type: ignore
                from transformers import (
                    AutoModel,
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
            except Exception as exc:
                self._load_error = (
                    "BERT cần thư viện PyTorch + Transformers. "
                    "Hãy mở terminal và chạy:  "
                    "pip install torch transformers  "
                    "(khoảng 2–3 phút, ~500MB) rồi khởi động lại server. "
                    f"Chi tiết: {exc}"
                )
                return

            try:
                self._torch = torch
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                self._tok = AutoTokenizer.from_pretrained(self.backbone_name)

                if self.mode == "trained":
                    self._model = AutoModel.from_pretrained(self.backbone_name).to(self._device).eval()
                else:
                    m = AutoModelForSequenceClassification.from_pretrained(self.backbone_name)
                    self._model = m.to(self._device).eval()
                    # cập nhật id2name từ config nếu có
                    cfg_id2label = getattr(m.config, "id2label", None)
                    if cfg_id2label:
                        mapping = {}
                        for idx, raw in cfg_id2label.items():
                            raw_u = str(raw).upper()
                            if "NEG" in raw_u:
                                mapping[int(idx)] = "Negative"
                            elif "POS" in raw_u:
                                mapping[int(idx)] = "Positive"
                            elif "NEU" in raw_u:
                                mapping[int(idx)] = "Neutral"
                        if len(mapping) == 3:
                            self._id2name = mapping
            except Exception as exc:
                self._load_error = f"Không tải được mô hình BERT: {exc}"

    # --- inference ---
    def predict_proba(self, texts: list[str]) -> np.ndarray | None:
        self._ensure_loaded()
        if self._load_error:
            return None
        torch = self._torch

        with torch.no_grad():
            enc = self._tok(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self._device)

            if self.mode == "trained":
                h = self._model(**enc).last_hidden_state[:, 0, :]
                return self.head.predict_proba(h.cpu().numpy())

            # pretrained sentiment classifier
            logits = self._model(**enc).logits.cpu().numpy()
            exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probs = exp / exp.sum(axis=-1, keepdims=True)
            # ánh xạ sang thứ tự [Negative, Neutral, Positive]
            out = np.zeros_like(probs)
            for col_idx, name in self._id2name.items():
                tgt = LABEL_NAMES.index(name)
                out[:, tgt] = probs[:, col_idx]
            return out


def _init_bert() -> BertWrapper:
    return BertWrapper(MODELS_DIR / "bert.joblib")


METRICS = _load_metrics()
ML_MODELS = _load_sklearn_models()
BERT_MODEL: BertWrapper = _init_bert()


def _available_models() -> list[dict[str, Any]]:
    items = []
    for key in ("logistic_regression", "naive_bayes", "svm", "random_forest", "bert"):
        if key == "bert":
            ok = True  # luôn có sẵn (trained hoặc pretrained công khai)
            note = "đã fine-tune" if BERT_MODEL.mode == "trained" else "pretrained"
        else:
            ok = key in ML_MODELS
            note = "đã train" if ok else "chưa train"
        items.append({
            "key": key,
            "label": MODEL_LABELS[key],
            "available": ok,
            "note": note,
            "accuracy": METRICS.get(key, {}).get("accuracy"),
            "f1_macro": METRICS.get(key, {}).get("f1_macro"),
        })
    return items


# ---------- suy luận ----------
def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def _predict_one(model_key: str, text: str) -> dict[str, Any]:
    if not text.strip():
        return {"error": "Bình luận rỗng."}
    cleaned = clean_text(text)

    if model_key == "bert":
        proba = BERT_MODEL.predict_proba([cleaned])
        if proba is None:
            return {
                "error": "BERT chưa sẵn sàng. "
                         + (BERT_MODEL._load_error or "Kiểm tra cài đặt torch/transformers.")
            }
        proba = proba[0]

    elif model_key in ML_MODELS:
        model = ML_MODELS[model_key]
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([cleaned])[0]
        else:
            scores = model.decision_function([cleaned])
            if scores.ndim == 1:
                scores = np.vstack([-scores, scores]).T
            proba = _softmax(scores)[0]
    else:
        return {"error": f"Mô hình '{model_key}' chưa được huấn luyện."}

    pred_idx = int(np.argmax(proba))
    pred_name = LABEL_NAMES[pred_idx]
    return {
        "model_key": model_key,
        "model_label": MODEL_LABELS.get(model_key, model_key),
        "label": pred_name,
        "label_index": pred_idx,
        "color": LABEL_COLORS[pred_name],
        "confidence": round(float(proba[pred_idx]) * 100, 2),
        "probabilities": {LABEL_NAMES[i]: round(float(p) * 100, 2) for i, p in enumerate(proba)},
        "accuracy": METRICS.get(model_key, {}).get("accuracy"),
        "f1_macro": METRICS.get(model_key, {}).get("f1_macro"),
        "cleaned_text": cleaned,
        "original_text": text,
    }


# ---------- routes ----------
@app.route("/")
def index():
    return render_template("index.html",
                           models=_available_models(),
                           label_names=LABEL_NAMES,
                           bert_mode=BERT_MODEL.mode)


@app.route("/api/models")
def api_models():
    return jsonify({
        "models": _available_models(),
        "label_names": LABEL_NAMES,
        "bert_mode": BERT_MODEL.mode,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))
    key = str(payload.get("model", "logistic_regression"))
    result = _predict_one(key, text)
    status = 400 if "error" in result else 200
    return jsonify(result), status


@app.route("/api/health")
def api_health():
    return jsonify({
        "ok": True,
        "sklearn_models": list(ML_MODELS.keys()),
        "bert_mode": BERT_MODEL.mode,
    })


@app.route("/api/bert-status")
def api_bert_status():
    """Cho UI biết BERT có sẵn sàng không và câu lệnh cài nếu thiếu."""
    try:
        import torch  # noqa
        import transformers  # noqa
        return jsonify({"ready": True, "reason": None})
    except Exception as exc:
        return jsonify({
            "ready": False,
            "reason": str(exc),
            "install_cmd": "python install_bert.py",
            "pip_cmd": "pip install torch transformers",
        })


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    print(f"[✓] sklearn đã nạp : {list(ML_MODELS.keys()) or '(chưa train)'}")
    print(f"[✓] BERT          : {BERT_MODEL.mode} ({BERT_MODEL.backbone_name})")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
