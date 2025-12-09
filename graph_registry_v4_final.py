"""
Phoenix v4 – Grafik Kayıt Sistemi (Matplotlib, Streamlit ile stabil)

GRAPH_REGISTRY: {name: fn(engine) -> matplotlib.figure.Figure}

Grafikler:

1) Ensemble Accuracy Trend
2) Core–Teacher Drift (Feature Δ-Norm – timeline)
3) Security Score Distribution
4) Vote Balance Trend
5) Micropattern Cluster Evolution (batch)
6) Weight Evolution (meta-core weights)
7) Feature Delta Histogram
8) Final Confidence Trend
9) Per-Expert Accuracy Trend (batch)
10) Batch Metrics Correlation Heatmap
11) Ensemble Confusion Heatmap
12) Delta vs Security Heatmap (2D hist)
13) Class Timeline Scatter (case)
14) Memory Corrections Over Time (case)
15) Hard vs Memory Corrections (Batch)
16) Cluster Timeline Scatter (case)
17) Cluster-wise Accuracy Bar
18) Per-Class Accuracy Bar
19) Drift vs Error Scatter (case)
20) Security vs Error Scatter (case)
"""

from __future__ import annotations

from typing import Dict, Callable, List

import matplotlib.pyplot as plt
import numpy as np


def _build_fig():
    fig, ax = plt.subplots(figsize=(8, 4))
    return fig, ax


def _entries(engine) -> list:
    # Birincil kaynak: engine.case_bank_entries
    entries = getattr(engine, "case_bank_entries", None)
    if entries:
        return entries
    # Bazı durumlarda engine.case_bank tutuluyor olabilir
    entries = getattr(engine, "case_bank", None)
    if entries:
        return entries
    return []


# ---------------------------------------------------------------------
# Helper utilities for robust field access (CSV / legacy uyumu)
# ---------------------------------------------------------------------
def _get_float(rec: dict, keys, default=None):
    for k in keys:
        if k in rec:
            try:
                return float(rec[k])
            except (TypeError, ValueError):
                continue
    return default


def _get_label(rec: dict):
    # Sıra: explicit y_true -> gercek_label -> gercek_yon -> true_label
    for k in ["y_true", "gercek_label", "gercek_yon", "true_label", "label"]:
        v = rec.get(k)
        if v is not None and v != "":
            return v
    return None


def _get_pred(rec: dict):
    # Ensemble veya final tahminler için geniş fallback
    for k in ["ensemble_pred", "final_pred", "model_pred", "adapted_pred", "core_pred", "teacher_pred"]:
        v = rec.get(k)
        if v is not None and v != "":
            return v
    return None


def _get_cluster_id(rec: dict):
    for k in ["cluster_id", "pattern_cluster", "micro_cluster_id", "micro_cluster"]:
        v = rec.get(k)
        if v is not None and v != "":
            try:
                return int(v)
            except Exception:
                continue
    return None


# ---------------------------------------------------------------------
# 1) Ensemble Accuracy Trend (batch)
# ---------------------------------------------------------------------
def graph_ensemble_accuracy(engine):
    fig, ax = _build_fig()
    metrics = getattr(engine.meta_core, "batch_metrics_history", [])
    if not metrics:
        ax.text(0.3, 0.5, "Veri yok", fontsize=14)
        ax.set_axis_off()
        return fig

    xs: List[int] = [m.get("batch_id", i) for i, m in enumerate(metrics)]
    acc: List[float] = [float(m.get("ensemble_acc", 0.0)) for m in metrics]

    ax.plot(xs, acc, marker="o")
    ax.set_title("Ensemble Accuracy Trend (Batch)")
    ax.set_xlabel("Batch ID")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 2) Core–Teacher Drift (timeline, case)
# ---------------------------------------------------------------------
def graph_core_teacher_drift(engine):
    fig, ax = _build_fig()
    deltas: List[float] = []

    for rec in _entries(engine)[-200:]:
        v = _get_float(rec, ["feature_delta_norm", "feature_delta", "delta_norm"])
        if isinstance(v, (float, int)):
            deltas.append(float(v))

    if not deltas:
        ax.text(0.3, 0.5, "Drift verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.plot(range(len(deltas)), deltas)
    ax.set_title("Core–Teacher Drift (Feature Δ-Norm – Case Timeline)")
    ax.set_xlabel("Case Index (son 200)")
    ax.set_ylabel("Δ-Norm")
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 3) Security Score Distribution (case)
# ---------------------------------------------------------------------
def graph_security_distribution(engine):
    fig, ax = _build_fig()
    scores: List[float] = []
    for rec in _entries(engine)[-300:]:
        s = _get_float(rec, ["security_score", "security", "final_conf", "confidence_score"])
        if isinstance(s, (float, int)):
            scores.append(float(s))

    if not scores:
        ax.text(0.3, 0.5, "Security score verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.hist(scores, bins=20, alpha=0.7)
    ax.set_title("Security Score Distribution (Case)")
    ax.set_xlabel("Security Score")
    ax.set_ylabel("Count")
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 4) Vote Balance Trend (case)
# ---------------------------------------------------------------------
def graph_vote_balance(engine):
    fig, ax = _build_fig()
    vb: List[float] = []
    for rec in _entries(engine)[-200:]:
        v = _get_float(rec, ["vote_balance"])
        if isinstance(v, (float, int)):
            vb.append(float(v))

    if not vb:
        ax.text(0.3, 0.5, "Vote balance verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.plot(range(len(vb)), vb)
    ax.set_title("Vote Balance Trend (Case)")
    ax.set_xlabel("Case Index (son 200)")
    ax.set_ylabel("Vote Balance")
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 5) Micropattern Cluster Evolution (batch)
# ---------------------------------------------------------------------
def graph_micro_clusters(engine):
    fig, ax = _build_fig()

    mp_core = getattr(engine, "micropattern_core", {}) or {}
    hist = mp_core.get("cluster_history", [])

    if not hist:
        runtime_hist = getattr(engine.micropattern, "cluster_history", [])
        hist = runtime_hist or []

    if not hist:
        ax.text(0.3, 0.5, "Cluster history boş", fontsize=14)
        ax.set_axis_off()
        return fig

    xs: List[int] = [h.get("batch_id", i) for i, h in enumerate(hist)]
    ks: List[int] = [int(h.get("k", h.get("cluster_count", 0))) for h in hist]

    ax.plot(xs, ks, marker="o")
    ax.set_title("Micropattern: Cluster Evolution (Batch)")
    ax.set_xlabel("Batch ID")
    ax.set_ylabel("Cluster Count (k)")
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 6) Weight Evolution (batch)
# ---------------------------------------------------------------------
def graph_weight_evolution(engine):
    fig, ax = _build_fig()
    hist = getattr(engine.meta_core, "batch_history", [])

    if not hist:
        ax.text(0.3, 0.5, "Weight geçmişi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    xs: List[int] = []
    core_w: List[float] = []
    teach_w: List[float] = []
    mem_w: List[float] = []
    micro_w: List[float] = []

    for i, h in enumerate(hist):
        xs.append(h.get("batch_id", i))
        w = h.get("weights", {})

        core_w.append(float(w.get("core_weight", engine.meta_core.core_weight)))
        teach_w.append(float(w.get("teacher_weight", engine.meta_core.teacher_weight)))
        mem_w.append(float(w.get("memory_weight", engine.meta_core.memory_weight)))
        micro_w.append(float(w.get("micro_pattern_weight", engine.meta_core.micro_pattern_weight)))

    ax.plot(xs, core_w, label="core")
    ax.plot(xs, teach_w, label="teacher")
    ax.plot(xs, mem_w, label="memory")
    ax.plot(xs, micro_w, label="micro")

    ax.set_title("Weight Evolution (Batch)")
    ax.set_xlabel("Batch ID")
    ax.set_ylabel("Ağırlık")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 7) Feature Delta Histogram (case)
# ---------------------------------------------------------------------
def graph_feature_delta_hist(engine):
    fig, ax = _build_fig()
    deltas: List[float] = []
    for rec in _entries(engine)[-250:]:
        d = _get_float(rec, ["feature_delta_norm", "feature_delta", "delta_norm"])
        if isinstance(d, (float, int)):
            deltas.append(float(d))

    if not deltas:
        ax.text(0.3, 0.5, "Feature delta verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.hist(deltas, bins=20)
    ax.set_title("Feature Delta-Norm Histogram (Case)")
    ax.set_xlabel("Δ-Norm")
    ax.set_ylabel("Count")
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 8) Final Confidence Trend (case)
# ---------------------------------------------------------------------
def graph_confidence(engine):
    fig, ax = _build_fig()
    confs: List[float] = []
    for rec in _entries(engine)[-300:]:
        c = _get_float(rec, ["final_conf", "confidence_score", "model_prob", "final_prob"])
        if isinstance(c, (float, int)):
            confs.append(float(c))

    if not confs:
        ax.text(0.3, 0.5, "Confidence verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.plot(range(len(confs)), confs)
    ax.set_title("Final Confidence Trend (Case)")
    ax.set_xlabel("Case Index (son 300)")
    ax.set_ylabel("Confidence")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 9) Per-Expert Accuracy Trend (batch)
# ---------------------------------------------------------------------
def graph_expert_accuracy(engine):
    fig, ax = _build_fig()
    metrics = getattr(engine.meta_core, "batch_metrics_history", [])
    if not metrics:
        ax.text(0.3, 0.5, "Batch metric verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    xs: List[int] = [m.get("batch_id", i) for i, m in enumerate(metrics)]
    core_acc = [float(m.get("core_acc", np.nan)) for m in metrics]
    teacher_acc = [float(m.get("teacher_acc", np.nan)) for m in metrics]
    ensemble_acc = [float(m.get("ensemble_acc", np.nan)) for m in metrics]
    memory_acc = [float(m.get("memory_acc", np.nan)) for m in metrics]

    def _nan_to_zero(arr):
        return [0.0 if np.isnan(v) else v for v in arr]

    core_acc = _nan_to_zero(core_acc)
    teacher_acc = _nan_to_zero(teacher_acc)
    ensemble_acc = _nan_to_zero(ensemble_acc)
    memory_acc = _nan_to_zero(memory_acc)

    ax.plot(xs, core_acc, label="core")
    ax.plot(xs, teacher_acc, label="teacher")
    ax.plot(xs, ensemble_acc, label="ensemble")
    ax.plot(xs, memory_acc, label="memory")

    ax.set_title("Per-Expert Accuracy Trend (Batch)")
    ax.set_xlabel("Batch ID")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 10) Batch Metrics Correlation Heatmap
# ---------------------------------------------------------------------
def graph_batch_corr_heatmap(engine):
    fig, ax = _build_fig()
    metrics = getattr(engine.meta_core, "batch_metrics_history", [])
    if not metrics:
        ax.text(0.25, 0.5, "Batch metric verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    keys = [
        "core_acc",
        "teacher_acc",
        "ensemble_acc",
        "memory_acc",
        "hard_case_ratio",
        "pure_hit_ratio",
        "vote_balance_mean",
    ]

    data = []
    valid_keys = []

    for k in keys:
        col = []
        for m in metrics:
            v = m.get(k)
            if isinstance(v, (float, int)):
                col.append(float(v))
        if len(col) >= 3:
            data.append(col)
            valid_keys.append(k)

    if len(data) < 2:
        ax.text(0.15, 0.5, "Korelasyon için yeterli feature yok", fontsize=14)
        ax.set_axis_off()
        return fig

    max_len = max(len(col) for col in data)
    padded = []
    for col in data:
        if len(col) < max_len:
            col = col + [col[-1]] * (max_len - len(col))
        padded.append(col)

    mat = np.array(padded)
    corr = np.corrcoef(mat)

    im = ax.imshow(corr, vmin=-1, vmax=1)
    ax.set_title("Batch Metrics Correlation Heatmap")
    ax.set_xticks(range(len(valid_keys)))
    ax.set_yticks(range(len(valid_keys)))
    ax.set_xticklabels(valid_keys, rotation=45, ha="right")
    ax.set_yticklabels(valid_keys)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


# ---------------------------------------------------------------------
# 11) Ensemble Confusion Heatmap (case)
# ---------------------------------------------------------------------
def graph_ensemble_confusion_heatmap(engine):
    fig, ax = _build_fig()
    y_true = []
    y_pred = []

    for rec in _entries(engine)[-500:]:
        t = _get_label(rec)
        p = _get_pred(rec)
        if t is None or p is None:
            continue
        y_true.append(t)
        y_pred.append(p)

    if not y_true or not y_pred:
        ax.text(0.2, 0.5, "Label / prediction verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    labels = sorted(list(set(y_true) | set(y_pred)))
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    n = len(labels)

    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        i = label_to_idx[t]
        j = label_to_idx[p]
        cm[i, j] += 1

    im = ax.imshow(cm)
    ax.set_title("Ensemble Confusion Heatmap (Case)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=8, color="white")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


# ---------------------------------------------------------------------
# 12) Delta vs Security Heatmap (case)
# ---------------------------------------------------------------------
def graph_delta_vs_security_heatmap(engine):
    fig, ax = _build_fig()
    xs = []
    ys = []

    for rec in _entries(engine)[-500:]:
        d = _get_float(rec, ["feature_delta_norm", "feature_delta", "delta_norm"])
        s = _get_float(rec, ["security_score", "security", "final_conf", "confidence_score"])
        if isinstance(d, (float, int)) and isinstance(s, (float, int)):
            xs.append(float(d))
            ys.append(float(s))

    if not xs or not ys:
        ax.text(0.2, 0.5, "Delta & security verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    h = ax.hist2d(xs, ys, bins=20)
    fig.colorbar(h[3], ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Delta vs Security Heatmap (Case)")
    ax.set_xlabel("Feature Δ-Norm")
    ax.set_ylabel("Security Score")
    return fig


# ---------------------------------------------------------------------
# 13) Class Timeline Scatter (case)
# ---------------------------------------------------------------------
def graph_class_timeline(engine):
    fig, ax = _build_fig()
    y_true = []
    y_pred = []

    entries = _entries(engine)[-500:]
    if not entries:
        ax.text(0.3, 0.5, "Case bank boş", fontsize=14)
        ax.set_axis_off()
        return fig

    for rec in entries:
        t = _get_label(rec)
        p = _get_pred(rec)
        if t is None or p is None:
            continue
        y_true.append(t)
        y_pred.append(p)

    if not y_true:
        ax.text(0.3, 0.5, "Label verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    labels = sorted(list(set(y_true) | set(y_pred)))
    label_to_idx = {lab: i for i, lab in enumerate(labels)}

    xs_correct = []
    ys_correct = []
    xs_wrong = []
    ys_wrong = []

    for idx, (t, p) in enumerate(zip(y_true, y_pred)):
        y_val = label_to_idx[p]
        if t == p:
            xs_correct.append(idx)
            ys_correct.append(y_val)
        else:
            xs_wrong.append(idx)
            ys_wrong.append(y_val)

    if xs_correct:
        ax.scatter(xs_correct, ys_correct, s=10, label="Doğru")
    if xs_wrong:
        ax.scatter(xs_wrong, ys_wrong, marker="x", s=20, label="Yanlış")

    ax.set_title("Class Timeline Scatter (Ensemble)")
    ax.set_xlabel("Case Index (son 500)")
    ax.set_ylabel("Predicted Class")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    return fig


# ---------------------------------------------------------------------
# 14) Memory Corrections Over Time (case)
# ---------------------------------------------------------------------
def graph_memory_corrections_over_time(engine):
    fig, ax = _build_fig()
    entries = _entries(engine)[-1000:]
    if not entries:
        ax.text(0.3, 0.5, "Case bank boş", fontsize=14)
        ax.set_axis_off()
        return fig

    cum = []
    total = 0
    idxs = []

    for i, rec in enumerate(entries):
        flag = rec.get("corrected_by_memory", False) or rec.get("memory_correction", False)
        if isinstance(flag, (int, float)) and flag != 0:
            total += 1
        elif isinstance(flag, bool) and flag:
            total += 1
        cum.append(total)
        idxs.append(i)

    if not idxs:
        ax.text(0.2, 0.5, "Memory correction kaydı yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.plot(idxs, cum, marker="o")
    ax.set_title("Memory Corrections Over Time (Case)")
    ax.set_xlabel("Case Index (son 1000)")
    ax.set_ylabel("Kümülatif Correction Sayısı")
    ax.grid(True)
    return fig


# ---------------------------------------------------------------------
# 15) Hard vs Memory Corrections (Batch)
# ---------------------------------------------------------------------
def graph_hard_vs_memory_batch(engine):
    fig, ax = _build_fig()
    metrics = getattr(engine.meta_core, "batch_metrics_history", [])
    if not metrics:
        ax.text(0.3, 0.5, "Batch metric yok", fontsize=14)
        ax.set_axis_off()
        return fig

    xs = []
    hard_ratio = []
    mem_corr = []

    for i, m in enumerate(metrics):
        xs.append(m.get("batch_id", i))
        hard_ratio.append(float(m.get("hard_case_ratio", 0.0)))
        mem_corr.append(float(m.get("num_memory_corrections", 0.0)))

    ax.plot(xs, hard_ratio, label="Hard Case Ratio")
    ax.plot(xs, mem_corr, label="Memory Corrections", linestyle="--")

    ax.set_title("Hard vs Memory Corrections (Batch)")
    ax.set_xlabel("Batch ID")
    ax.set_ylabel("Value")
    ax.grid(True)
    ax.legend()
    return fig


# ---------------------------------------------------------------------
# 16) Cluster Timeline Scatter (case)
# ---------------------------------------------------------------------
def graph_cluster_timeline(engine):
    """
    Pattern / micro cluster ID'lerinin case bazlı zaman çizelgesi.
    case_bank_entries:
        - cluster_id veya pattern_cluster veya micro_cluster_id
    """
    fig, ax = _build_fig()
    entries = _entries(engine)[-500:]
    if not entries:
        ax.text(0.3, 0.5, "Case bank boş", fontsize=14)
        ax.set_axis_off()
        return fig

    xs = []
    ys = []

    for i, rec in enumerate(entries):
        cid = _get_cluster_id(rec)
        if cid is None:
            continue
        xs.append(i)
        ys.append(int(cid))

    if not xs:
        ax.text(0.3, 0.5, "Cluster ID verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.scatter(xs, ys, s=10)
    ax.set_title("Cluster Timeline Scatter (Case)")
    ax.set_xlabel("Case Index (son 500)")
    ax.set_ylabel("Cluster ID")
    ax.grid(True, linestyle="--", alpha=0.3)
    return fig


# ---------------------------------------------------------------------
# 17) Cluster-wise Accuracy Bar (case)
# ---------------------------------------------------------------------
def graph_cluster_accuracy(engine):
    """
    Her cluster için ensemble accuracy.
    case_bank_entries:
        - y_true
        - ensemble_pred / final_pred / core_pred
        - cluster_id / pattern_cluster / micro_cluster_id
    """
    fig, ax = _build_fig()
    entries = _entries(engine)[-1000:]
    if not entries:
        ax.text(0.3, 0.5, "Case bank boş", fontsize=14)
        ax.set_axis_off()
        return fig

    stats = {}  # cid -> [correct, total]

    for rec in entries:
        cid = _get_cluster_id(rec)
        if cid is None:
            continue

        t = _get_label(rec)
        p = _get_pred(rec)
        if t is None or p is None:
            continue

        cid = int(cid)
        correct = 1 if t == p else 0
        if cid not in stats:
            stats[cid] = [0, 0]
        stats[cid][0] += correct
        stats[cid][1] += 1

    if not stats:
        ax.text(0.3, 0.5, "Cluster + label verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    cids = sorted(stats.keys())
    accs = [stats[c][0] / max(1, stats[c][1]) for c in cids]

    ax.bar(range(len(cids)), accs)
    ax.set_title("Cluster-wise Accuracy (Ensemble)")
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(range(len(cids)))
    ax.set_xticklabels([str(c) for c in cids], rotation=45, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    return fig


# ---------------------------------------------------------------------
# 18) Per-Class Accuracy Bar (case)
# ---------------------------------------------------------------------
def graph_per_class_accuracy(engine):
    """
    Her sınıf için ensemble accuracy.
    """
    fig, ax = _build_fig()
    y_true = []
    y_pred = []

    for rec in _entries(engine)[-1000:]:
        t = _get_label(rec)
        p = _get_pred(rec)
        if t is None or p is None:
            continue
        y_true.append(t)
        y_pred.append(p)

    if not y_true:
        ax.text(0.3, 0.5, "Label verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    labels = sorted(list(set(y_true)))
    accs = []

    for lab in labels:
        idxs = [i for i, t in enumerate(y_true) if t == lab]
        if not idxs:
            accs.append(0.0)
            continue
        correct = sum(1 for i in idxs if y_pred[i] == y_true[i])
        accs.append(correct / len(idxs))

    ax.bar(range(len(labels)), accs)
    ax.set_title("Per-Class Accuracy (Ensemble)")
    ax.set_xlabel("Class")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    return fig


# ---------------------------------------------------------------------
# 19) Drift vs Error Scatter (case)
# ---------------------------------------------------------------------
def graph_drift_vs_error(engine):
    """
    feature_delta_norm ile doğru/yanlış durumunun ilişkisi.
    Y ekseninde 0 = yanlış, 1 = doğru (biraz jitter ekliyoruz).
    """
    fig, ax = _build_fig()
    xs = []
    ys = []

    for rec in _entries(engine)[-500:]:
        d = _get_float(rec, ["feature_delta_norm", "feature_delta", "delta_norm"])
        t = _get_label(rec)
        p = _get_pred(rec)
        if not isinstance(d, (float, int)) or t is None or p is None:
            continue
        correct = 1 if t == p else 0
        xs.append(float(d))
        ys.append(correct + (np.random.rand() - 0.5) * 0.1)

    if not xs:
        ax.text(0.3, 0.5, "Drift + hata verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.scatter(xs, ys, s=10)
    ax.set_title("Drift vs Error (Case)")
    ax.set_xlabel("Feature Δ-Norm")
    ax.set_ylabel("Correct (1) / Wrong (0)")
    ax.set_yticks([0, 1])
    ax.grid(True, linestyle="--", alpha=0.3)
    return fig


# ---------------------------------------------------------------------
# 20) Security vs Error Scatter (case)
# ---------------------------------------------------------------------
def graph_security_vs_error(engine):
    """
    security_score ile doğru/yanlış durumunun ilişkisi.
    """
    fig, ax = _build_fig()
    xs = []
    ys = []

    for rec in _entries(engine)[-500:]:
        s = _get_float(rec, ["security_score", "security", "final_conf", "confidence_score"])
        t = _get_label(rec)
        p = _get_pred(rec)
        if not isinstance(s, (float, int)) or t is None or p is None:
            continue
        correct = 1 if t == p else 0
        xs.append(float(s))
        ys.append(correct + (np.random.rand() - 0.5) * 0.1)

    if not xs:
        ax.text(0.3, 0.5, "Security + hata verisi yok", fontsize=14)
        ax.set_axis_off()
        return fig

    ax.scatter(xs, ys, s=10)
    ax.set_title("Security vs Error (Case)")
    ax.set_xlabel("Security Score")
    ax.set_ylabel("Correct (1) / Wrong (0)")
    ax.set_yticks([0, 1])
    ax.grid(True, linestyle="--", alpha=0.3)
    return fig


GRAPH_REGISTRY: Dict[str, Callable] = {
    "Ensemble Accuracy Trend": graph_ensemble_accuracy,
    "Core–Teacher Drift": graph_core_teacher_drift,
    "Security Score Distribution": graph_security_distribution,
    "Vote Balance Trend": graph_vote_balance,
    "Micropattern Cluster Evolution": graph_micro_clusters,
    "Weight Evolution": graph_weight_evolution,
    "Feature Delta Histogram": graph_feature_delta_hist,
    "Final Confidence Trend": graph_confidence,
    "Per-Expert Accuracy Trend": graph_expert_accuracy,
    "Batch Metrics Correlation Heatmap": graph_batch_corr_heatmap,
    "Ensemble Confusion Heatmap": graph_ensemble_confusion_heatmap,
    "Delta vs Security Heatmap": graph_delta_vs_security_heatmap,
    "Class Timeline Scatter": graph_class_timeline,
    "Memory Corrections Over Time": graph_memory_corrections_over_time,
    "Hard vs Memory Corrections (Batch)": graph_hard_vs_memory_batch,
    "Cluster Timeline Scatter": graph_cluster_timeline,
    "Cluster-wise Accuracy Bar": graph_cluster_accuracy,
    "Per-Class Accuracy Bar": graph_per_class_accuracy,
    "Drift vs Error Scatter": graph_drift_vs_error,
    "Security vs Error Scatter": graph_security_vs_error,
}


