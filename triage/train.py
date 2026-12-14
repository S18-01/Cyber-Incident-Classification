"""Train and evaluate incident triage models, then write everything the website needs to results/.

Models, simplest first, so every gain is visible:
  1. majority baseline        always predicts the most common grade
  2. logistic regression      linear, scaled log-counts, balanced classes
  3. decision tree (depth 6)  explainable; exported to JSON and run in the browser demo
  4. gradient boosting        sklearn HistGradientBoosting, the main model

The headline metric is macro-F1, the metric Microsoft uses for GUIDE, because the three grades
are imbalanced and a model must do well on all of them, not just the most common one.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import LABELS, Vocab, incident_features, incident_split, read_guide


def models(seed: int = 7) -> dict:
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "decision_tree_d6": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced", random_state=seed),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, class_weight="balanced", early_stopping=True, random_state=seed),
    }


def export_tree(tree: DecisionTreeClassifier, features: list[str]) -> dict:
    """Plain-JSON copy of a fitted tree so the browser can run exactly the same model."""
    t = tree.tree_
    classes = [str(c) for c in tree.classes_]
    nodes = []
    for i in range(t.node_count):
        leaf = t.children_left[i] == -1
        dist = t.value[i][0]
        dist = (dist / dist.sum()).round(4).tolist() if dist.sum() else dist.tolist()
        nodes.append({"f": None if leaf else features[t.feature[i]], "t": None if leaf else round(float(t.threshold[i]), 4),
                      "l": int(t.children_left[i]), "r": int(t.children_right[i]), "p": dist, "n": int(t.n_node_samples[i])})
    return {"classes": classes, "features": features, "nodes": nodes}


def tree_predict(model: dict, row: dict) -> str:
    i = 0
    while model["nodes"][i]["f"] is not None:
        n = model["nodes"][i]
        i = n["l"] if row.get(n["f"], 0.0) <= n["t"] else n["r"]
    p = model["nodes"][i]["p"]
    return model["classes"][int(np.argmax(p))]


def evaluate(name, est, X_test, y_test, fit_seconds) -> dict:
    t0 = time.perf_counter()
    pred = est.predict(X_test)
    per = classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "model": name,
        "macro_f1": round(f1_score(y_test, pred, labels=LABELS, average="macro", zero_division=0), 4),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "per_class": {k: {m: round(per[k][m], 4) for m in ("precision", "recall", "f1-score", "support")} for k in LABELS},
        "confusion": confusion_matrix(y_test, pred, labels=LABELS).tolist(),
        "fit_seconds": round(fit_seconds, 2),
        "predict_ms_per_1k": round((time.perf_counter() - t0) / max(1, len(X_test)) * 1e6, 3),
    }


def run(train_csv: str, test_csv: str | None = None, out: str = "results", fraction: float = 1.0, nrows: int | None = None, seed: int = 7) -> dict:
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter()
    raw_train = read_guide(train_csv, fraction=fraction, nrows=nrows)
    vocab = Vocab.fit(raw_train)
    X, y = incident_features(raw_train, vocab)
    if test_csv:
        raw_test = read_guide(test_csv, fraction=fraction, nrows=nrows)
        X_test, y_test = incident_features(raw_test, vocab)
        X_test = X_test.reindex(columns=X.columns, fill_value=0)
        X_train, y_train, split = X, y, "official GUIDE train/test files"
    else:
        X_train, X_test, y_train, y_test = incident_split(X, y, seed=seed)
        split = "80/20 split by incident, stratified by grade"
    load_seconds = time.perf_counter() - t0

    results, fitted = [], {}
    for name, est in models(seed).items():
        t1 = time.perf_counter()
        est.fit(X_train, y_train)
        fitted[name] = est
        results.append(evaluate(name, est, X_test, y_test, time.perf_counter() - t1))
        print(f"{name:22} macro-F1 {results[-1]['macro_f1']:.4f}  accuracy {results[-1]['accuracy']:.4f}")

    # which features the main model relies on (permutation importance on a capped sample)
    gb = fitted["gradient_boosting"]
    n = min(20_000, len(X_test))
    Xs, ys = X_test.sample(n, random_state=seed), y_test.loc[X_test.sample(n, random_state=seed).index]
    imp = permutation_importance(gb, Xs, ys, scoring="f1_macro", n_repeats=3, random_state=seed, n_jobs=-1)
    importance = sorted(({"feature": f, "importance": round(float(m), 5)} for f, m in zip(X.columns, imp.importances_mean)), key=lambda d: -d["importance"])[:20]

    tree_json = export_tree(fitted["decision_tree_d6"], list(X.columns))
    # the browser copy must agree with sklearn on every test incident
    sample = X_test.head(2000)
    agree = float(np.mean([tree_predict(tree_json, r) == p for r, p in zip(sample.to_dict("records"), fitted["decision_tree_d6"].predict(sample))]))

    eda = {
        "incidents_train": int(len(X_train)), "incidents_test": int(len(X_test)),
        "evidence_rows_train": int(len(raw_train)),
        "grade_share_train": {k: round(float(v), 4) for k, v in y_train.value_counts(normalize=True).reindex(LABELS, fill_value=0).items()},
        "median_alerts_per_incident": float(X_train["n_alerts"].median()),
        "p95_alerts_per_incident": float(X_train["n_alerts"].quantile(0.95)),
        "top_categories_by_grade": {
            g: X_train.loc[y_train == g, [c for c in X.columns if c.startswith("cat_")]].sum().sort_values(ascending=False).head(5).to_dict()
            for g in LABELS},
    }
    summary = {
        "dataset": "Microsoft GUIDE (Defender XDR security incidents)", "split": split, "fraction_of_incidents": fraction,
        "features": len(X.columns), "load_and_features_seconds": round(load_seconds, 1),
        "models": results, "feature_importance": importance, "tree_browser_agreement": agree, "eda": eda,
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    with open(os.path.join(out, "model_tree.json"), "w") as f:
        json.dump(tree_json, f)
    _plots(summary, out)
    return summary


def _plots(summary: dict, out: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    best = max(summary["models"], key=lambda m: m["macro_f1"])
    cm = np.array(best["confusion"], dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), ["TP", "BP", "FP"]); ax.set_yticks(range(3), ["TP", "BP", "FP"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(f"{best['model']}: macro-F1 {best['macro_f1']:.3f}")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .5 else "black")
    fig.tight_layout(); fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    names = [m["model"] for m in summary["models"]]
    ax.barh(names, [m["macro_f1"] for m in summary["models"]], color=["#94a3b8", "#7cb6ff", "#fbbf24", "#5ee69a"])
    ax.set_xlim(0, 1); ax.set_xlabel("macro-F1 on test incidents"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(out, "model_comparison.png"), dpi=140); plt.close(fig)
