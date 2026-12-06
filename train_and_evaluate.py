"""
Train, tune, calibrate, evaluate, and export scam detection models for AI Scam Shield.
Compares:
  1. TF-IDF + Multinomial Naive Bayes
  2. TF-IDF + Calibrated Logistic Regression (exported to ONNX + JSON explainability weights)
  3. Word+Char TF-IDF + Calibrated Logistic Regression
  4. Multilingual MiniLM Transformer (ONNX encoder) + Calibrated Classification Head

All metrics are computed strictly on the held-out test split.
Uses csv + numpy + scikit-learn + skl2onnx + onnxruntime + tokenizers (no torch DLL required).
"""
import csv
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
SPLITS_DIR = ROOT / "data" / "splits"
ARTIFACTS_DIR = ROOT / "artifacts"

TRANSFORMER_REPO = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"


def read_split(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            row["label"] = int(row["label"])
            rows.append(row)
        return rows


def fit_platt_calibrator(raw_scores_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fit 1D Platt scaling P(y=1|s) = sigmoid(slope * s + intercept) on validation logits."""
    cal = LogisticRegression(C=1.0, max_iter=500)
    cal.fit(raw_scores_val.reshape(-1, 1), y_val)
    return float(cal.coef_[0][0]), float(cal.intercept_[0])


def apply_platt(raw_scores: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    z = np.clip(slope * raw_scores + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None
    return {
        "samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "falsePositiveRate": round(fpr, 4),
        "brierScore": round(float(brier_score_loss(y_true, y_prob)), 4),
        "rocAuc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusionMatrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def evaluate_slices(test_rows: list[dict], y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    slices = {"bySource": {}, "byLanguage": {}}
    sources = sorted({r["source"] for r in test_rows})
    languages = sorted({r["language"] for r in test_rows})

    for src in sources:
        idx = [i for i, r in enumerate(test_rows) if r["source"] == src]
        y_true_s = np.array([test_rows[i]["label"] for i in idx])
        slices["bySource"][src] = compute_metrics(y_true_s, y_pred[idx], y_prob[idx])

    for lang in languages:
        idx = [i for i, r in enumerate(test_rows) if r["language"] == lang]
        y_true_l = np.array([test_rows[i]["label"] for i in idx])
        slices["byLanguage"][lang] = compute_metrics(y_true_l, y_pred[idx], y_prob[idx])

    return slices


def encode_onnx_transformer(
    texts: list[str],
    tokenizer: Tokenizer,
    session: ort.InferenceSession,
    batch_size: int = 64,
) -> np.ndarray:
    input_names = {inp.name for inp in session.get_inputs()}
    embeddings = []
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encodings = tokenizer.encode_batch(batch)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        ort_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in input_names:
            ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = session.run(None, ort_inputs)
        last_hidden = outputs[0]  # (B, L, H)
        mask = attention_mask[:, :, None].astype(np.float32)
        summed = np.sum(last_hidden * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), 1e-9, None)
        pooled = summed / counts
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
        embeddings.append(pooled / norms)

    return np.vstack(embeddings)


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = read_split(SPLITS_DIR / "train.csv")
    val_rows = read_split(SPLITS_DIR / "val.csv")
    test_rows = read_split(SPLITS_DIR / "test.csv")

    X_train = [r["text"] for r in train_rows]
    y_train = np.array([r["label"] for r in train_rows], dtype=int)
    X_val = [r["text"] for r in val_rows]
    y_val = np.array([r["label"] for r in val_rows], dtype=int)
    X_test = [r["text"] for r in test_rows]
    y_test = np.array([r["label"] for r in test_rows], dtype=int)

    results = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "trainCount": len(train_rows),
            "valCount": len(val_rows),
            "testCount": len(test_rows),
            "testSourceCounts": dict(Counter(r["source"] for r in test_rows)),
            "testLanguageCounts": dict(Counter(r["language"] for r in test_rows)),
            "testLabelCounts": {
                "legitimate": int((y_test == 0).sum()),
                "scam": int((y_test == 1).sum()),
            },
        },
        "models": [],
    }

    # 1. TF-IDF + Multinomial Naive Bayes
    print("[ml] Tuning TF-IDF + Multinomial Naive Bayes...")
    best_nb_alpha, best_nb_f1 = 0.5, -1.0
    for alpha in [0.1, 0.25, 0.5, 1.0]:
        nb_pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, lowercase=True)),
                ("clf", MultinomialNB(alpha=alpha)),
            ]
        )
        nb_pipe.fit(X_train, y_train)
        val_f1 = f1_score(y_val, nb_pipe.predict(X_val))
        if val_f1 > best_nb_f1:
            best_nb_f1 = val_f1
            best_nb_alpha = alpha

    nb_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, lowercase=True)),
            ("clf", MultinomialNB(alpha=best_nb_alpha)),
        ]
    )
    t0 = time.perf_counter()
    nb_pipe.fit(X_train, y_train)
    nb_train_sec = time.perf_counter() - t0
    nb_prob = nb_pipe.predict_proba(X_test)[:, 1]
    nb_pred = (nb_prob >= 0.5).astype(int)
    results["models"].append(
        {
            "id": "tfidf_naive_bayes",
            "name": "TF-IDF + Multinomial Naive Bayes",
            "tunedHyperparams": {"alpha": best_nb_alpha, "ngramRange": [1, 2]},
            "trainSeconds": round(nb_train_sec, 3),
            "testMetrics": compute_metrics(y_test, nb_pred, nb_prob),
            "slices": evaluate_slices(test_rows, nb_pred, nb_prob),
        }
    )

    # 2. TF-IDF + Calibrated Logistic Regression (ONNX + Explainability JSON)
    print("[ml] Tuning TF-IDF + Calibrated Logistic Regression (ONNX)...")
    re2_token_pattern = r"[^ \t\n\r.,!?;:\"'()\[\]{}<>\\/@#$%^&*+=~`|]+"
    best_lr_c, best_lr_f1 = 1.0, -1.0
    for c_val in [0.5, 1.0, 2.0, 4.0]:
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, lowercase=True, token_pattern=re2_token_pattern)),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        )
        pipe.fit(X_train, y_train)
        val_f1 = f1_score(y_val, pipe.predict(X_val))
        if val_f1 > best_lr_f1:
            best_lr_f1 = val_f1
            best_lr_c = c_val

    onnx_word_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, lowercase=True, token_pattern=re2_token_pattern)),
            ("clf", LogisticRegression(C=best_lr_c, max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    t0 = time.perf_counter()
    onnx_word_pipe.fit(X_train, y_train)
    lr_train_sec = time.perf_counter() - t0

    platt_slope, platt_intercept = fit_platt_calibrator(onnx_word_pipe.decision_function(X_val), y_val)

    onnx_model = convert_sklearn(
        onnx_word_pipe,
        initial_types=[("input_text", StringTensorType([None, 1]))],
        options={id(onnx_word_pipe.named_steps["clf"]): {"zipmap": False}},
    )
    onnx_path = ARTIFACTS_DIR / "tfidf_logreg.onnx"
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = np.array([[t] for t in X_test], dtype=object)
    _, ort_probs = sess.run(None, {"input_text": ort_inputs})
    sk_probs = onnx_word_pipe.predict_proba(X_test)[:, 1]
    max_diff = float(np.max(np.abs(ort_probs[:, 1] - sk_probs)))
    print(f"[ml] ONNX parity max probability delta: {max_diff:.2e}")

    tfidf_step = onnx_word_pipe.named_steps["tfidf"]
    clf_step = onnx_word_pipe.named_steps["clf"]
    vocab = tfidf_step.vocabulary_
    idf = tfidf_step.idf_
    coefs = clf_step.coef_[0]
    intercept = float(clf_step.intercept_[0])

    sorted_terms = sorted(
        [(term, float(coefs[idx])) for term, idx in vocab.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    explain_payload = {
        "model": "tfidf_logreg",
        "tokenPattern": re2_token_pattern,
        "intercept": intercept,
        "plattCalibration": {"slope": platt_slope, "intercept": platt_intercept},
        "vocabulary": {
            term: {"idx": int(vocab[term]), "idf": float(idf[vocab[term]]), "coef": float(coefs[vocab[term]])}
            for term in vocab
        },
        "topScamTerms": [{"term": t, "weight": round(w, 4)} for t, w in sorted_terms[:25]],
        "topSafeTerms": [{"term": t, "weight": round(w, 4)} for t, w in sorted_terms[-25:][::-1]],
    }
    with open(ARTIFACTS_DIR / "tfidf_logreg_explain.json", "w", encoding="utf-8") as f:
        json.dump(explain_payload, f)

    lr_prob = apply_platt(onnx_word_pipe.decision_function(X_test), platt_slope, platt_intercept)
    lr_pred = (lr_prob >= 0.5).astype(int)
    results["models"].append(
        {
            "id": "tfidf_logreg_calibrated",
            "name": "TF-IDF + Calibrated Logistic Regression (ONNX)",
            "tunedHyperparams": {"C": best_lr_c, "calibration": "platt_sigmoid_val"},
            "trainSeconds": round(lr_train_sec, 3),
            "onnxParityMaxDiff": round(max_diff, 8),
            "testMetrics": compute_metrics(y_test, lr_pred, lr_prob),
            "slices": evaluate_slices(test_rows, lr_pred, lr_prob),
        }
    )

    # 3. Word + Char TF-IDF + Calibrated Logistic Regression
    print("[ml] Tuning Word+Char TF-IDF + Calibrated Logistic Regression...")
    union = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True, lowercase=True, token_pattern=r"(?u)\b\w+\b")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=12000, sublinear_tf=True, lowercase=True)),
        ]
    )
    X_train_wc = union.fit_transform(X_train)
    X_val_wc = union.transform(X_val)
    X_test_wc = union.transform(X_test)

    best_wc_c, best_wc_f1 = 1.0, -1.0
    for c_val in [0.5, 1.0, 2.0, 4.0]:
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_train_wc, y_train)
        val_f1 = f1_score(y_val, clf.predict(X_val_wc))
        if val_f1 > best_wc_f1:
            best_wc_f1 = val_f1
            best_wc_c = c_val

    t0 = time.perf_counter()
    wc_clf = LogisticRegression(C=best_wc_c, max_iter=1000, class_weight="balanced", random_state=42)
    wc_clf.fit(X_train_wc, y_train)
    wc_slope, wc_intercept = fit_platt_calibrator(wc_clf.decision_function(X_val_wc), y_val)
    wc_sec = time.perf_counter() - t0
    wc_prob = apply_platt(wc_clf.decision_function(X_test_wc), wc_slope, wc_intercept)
    wc_pred = (wc_prob >= 0.5).astype(int)
    results["models"].append(
        {
            "id": "tfidf_word_char_logreg",
            "name": "Word+Char TF-IDF + Calibrated Logistic Regression",
            "tunedHyperparams": {"C": best_wc_c, "charNgrams": [3, 5]},
            "trainSeconds": round(wc_sec, 3),
            "testMetrics": compute_metrics(y_test, wc_pred, wc_prob),
            "slices": evaluate_slices(test_rows, wc_pred, wc_prob),
        }
    )

    # 4. Multilingual MiniLM Transformer (ONNX) + Calibrated Head
    print(f"[ml] Downloading ONNX Transformer encoder ({TRANSFORMER_REPO})...")
    tok_path = hf_hub_download(repo_id=TRANSFORMER_REPO, filename="tokenizer.json")
    model_path = hf_hub_download(repo_id=TRANSFORMER_REPO, filename="onnx/model_quantized.onnx")

    tokenizer = Tokenizer.from_file(tok_path)
    tr_sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    print("[ml] Extracting Transformer contextual embeddings for train/val/test...")
    t0 = time.perf_counter()
    emb_train = encode_onnx_transformer(X_train, tokenizer, tr_sess)
    emb_val = encode_onnx_transformer(X_val, tokenizer, tr_sess)
    emb_test = encode_onnx_transformer(X_test, tokenizer, tr_sess)

    best_tr_c, best_tr_f1 = 1.0, -1.0
    for c_val in [0.5, 1.0, 2.0, 5.0]:
        clf = LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(emb_train, y_train)
        val_f1 = f1_score(y_val, clf.predict(emb_val))
        if val_f1 > best_tr_f1:
            best_tr_f1 = val_f1
            best_tr_c = c_val

    tr_head = LogisticRegression(C=best_tr_c, max_iter=1000, class_weight="balanced", random_state=42)
    tr_head.fit(emb_train, y_train)
    tr_slope, tr_intercept = fit_platt_calibrator(tr_head.decision_function(emb_val), y_val)
    tr_sec = time.perf_counter() - t0

    tr_prob = apply_platt(tr_head.decision_function(emb_test), tr_slope, tr_intercept)
    tr_pred = (tr_prob >= 0.5).astype(int)

    # Export lightweight Transformer classification head weights so Node.js can optionally combine or inspect
    tr_head_payload = {
        "encoderRepo": TRANSFORMER_REPO,
        "embeddingDim": int(emb_train.shape[1]),
        "coef": [float(v) for v in tr_head.coef_[0]],
        "intercept": float(tr_head.intercept_[0]),
        "plattCalibration": {"slope": tr_slope, "intercept": tr_intercept},
    }
    with open(ARTIFACTS_DIR / "transformer_head.json", "w", encoding="utf-8") as f:
        json.dump(tr_head_payload, f)

    results["models"].append(
        {
            "id": "multilingual_minilm_transformer",
            "name": "Multilingual MiniLM Transformer (ONNX) + Calibrated Head",
            "tunedHyperparams": {
                "encoder": TRANSFORMER_REPO,
                "C": best_tr_c,
                "calibration": "platt_sigmoid_val",
            },
            "trainSeconds": round(tr_sec, 3),
            "testMetrics": compute_metrics(y_test, tr_pred, tr_prob),
            "slices": evaluate_slices(test_rows, tr_pred, tr_prob),
        }
    )

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== HELD-OUT TEST SET SUMMARY ===")
    for m in results["models"]:
        tm = m["testMetrics"]
        print(
            f"- {m['name']}: Acc={tm['accuracy']} | Prec={tm['precision']} | Rec={tm['recall']} | F1={tm['f1Score']} | FPR={tm['falsePositiveRate']} | CM={tm['confusionMatrix']}"
        )
    print(f"\n[ml] Saved metrics to {metrics_path} and ONNX model to {onnx_path}")


if __name__ == "__main__":
    main()
