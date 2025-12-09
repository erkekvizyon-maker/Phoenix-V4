"""
Phoenix Trading System v4 – Adaptive Engine (Final, tek dosya)

Deterministik 5 çekirdekli mimari:
CoreModel, TeacherModel, CoreMemory, MicropatternCore, MetaCore.
Streamlit paneli ve migration araçları ile uyumlu tek kaynak.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

# ================================================================
# Yardımcı Fonksiyonlar
# ================================================================


def safe_div(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return float(a) / float(b)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def normalize_vector(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def _label_to_int(label: str) -> int:
    return 1 if label == "aynı" else 0


def _int_to_label(value: int) -> str:
    return "aynı" if int(value) == 1 else "ters"


def _safe_sigmoid_margin(prob: float) -> float:
    prob = max(1e-6, min(1 - 1e-6, float(prob)))
    return abs(prob - 0.5) * 2.0


def compute_security_score_v2(
    core_conf: float,
    teacher_conf: float,
    memory_conf: float,
    micro_pattern_score: float,
    drift_risk: float = 0.0,
    rarity_score: float = 0.5,
    hard_case_score: float = 0.5,
) -> float:
    base_conf = 0.4 * core_conf + 0.4 * teacher_conf + 0.2 * memory_conf
    micro_boost = 0.1 * micro_pattern_score
    risk = 0.4 * drift_risk + 0.3 * rarity_score + 0.3 * hard_case_score
    security_score = base_conf + micro_boost - 0.5 * risk
    return float(max(0.0, min(1.0, security_score)))


FEATURE_VECTOR_NAMES: List[str] = [
    "norm_slope_sol",
    "norm_slope_sag",
    "intensity_sol",
    "intensity_sag",
    "norm_strength_sol",
    "norm_strength_sag",
    "strength_diff",
    "poc_distance",
    "strong_arm_binary",
]


# ================================================================
# Core Memory
# ================================================================


class CoreMemory:
    def __init__(self) -> None:
        self.successes: List[Dict] = []
        self.corrections: List[Dict] = []
        self.failures: List[Dict] = []

    def register_success(self, info: Dict) -> None:
        self.successes.append(info)

    def register_correction(self, info: Dict) -> None:
        self.corrections.append(info)

    def register_failure(self, info: Dict) -> None:
        self.failures.append(info)

    def summary(self) -> Dict[str, int]:
        return {
            "success": len(self.successes),
            "correction": len(self.corrections),
            "fail": len(self.failures),
        }


# ================================================================
# Teacher Model (deterministik)
# ================================================================


class TeacherModel:
    def __init__(self, feature_count: int):
        self.feature_count = feature_count
        self.weights = np.zeros(feature_count, dtype=float)

    def predict_vector(self, x: np.ndarray) -> Tuple[str, float]:
        raw = float(np.dot(self.weights, x))
        prob = 1 / (1 + math.exp(-raw))
        label = "aynı" if prob >= 0.5 else "ters"
        return label, prob

    def update_from_feedback(self, x: np.ndarray, true_label: str, lr: float = 0.05) -> None:
        sign = 1 if true_label == "aynı" else -1
        self.weights += lr * sign * x

    def drift(self, core_weights: np.ndarray) -> np.ndarray:
        return self.weights - core_weights


# ================================================================
# Core Model (deterministik)
# ================================================================


class CoreModel:
    def __init__(self, feature_count: int):
        self.feature_count = feature_count
        self.weights = np.zeros(feature_count, dtype=float)

    def predict(self, x: np.ndarray) -> Tuple[str, float]:
        raw = float(np.dot(self.weights, x))
        prob = 1 / (1 + math.exp(-raw))
        label = "aynı" if prob >= 0.5 else "ters"
        return label, prob

    def update(self, x: np.ndarray, true_label: str, lr: float = 0.08) -> None:
        sign = 1 if true_label == "aynı" else -1
        self.weights += lr * sign * x


# ================================================================
# Micropattern Core
# ================================================================


class MicropatternCore:
    def __init__(self, feature_count: int):
        self.feature_count = feature_count
        self.mode = "sandbox"
        self.clusters: Dict[int, Dict] = {}
        self.last_cluster_id = 0
        self.cluster_history: List[Dict[str, Any]] = []

    def assign_cluster(self, x: np.ndarray) -> int:
        best_id = None
        best_sim = -1
        for cid, data in self.clusters.items():
            center = data["center"]
            sim = cosine_similarity(x, center)
            if sim > best_sim:
                best_sim = sim
                best_id = cid
        if best_sim < 0.92:
            cid = self.last_cluster_id + 1
            self.last_cluster_id = cid
            self.clusters[cid] = {"center": normalize_vector(x), "count": 1}
            return cid
        self.clusters[best_id]["center"] = normalize_vector(
            (self.clusters[best_id]["center"] * self.clusters[best_id]["count"] + x)
        )
        self.clusters[best_id]["count"] += 1
        return best_id

    def get_cluster_score(self, cluster_id: int) -> float:
        if cluster_id not in self.clusters:
            return 0.0
        return min(1.0, self.clusters[cluster_id]["count"] / 20)


# ================================================================
# Meta-Core
# ================================================================


class MetaCore:
    def __init__(self):
        self.mode = "sandbox"
        self.batch_metrics_history: List[Dict[str, Any]] = []
        self.batch_history: List[Dict[str, Any]] = []
        self.core_weight = 0.50
        self.teacher_weight = 0.30
        self.memory_weight = 0.20
        self.micro_pattern_weight = 0.0
        self.promotion_thresholds = {
            "min_batches_for_shadow": 2,
            "min_batches_for_active": 4,
            "min_acc_for_promotion": 0.80,
            "min_acc_for_full_active": 0.90,
        }
        self.last_weight_adjustment = {
            "core_weight": self.core_weight,
            "teacher_weight": self.teacher_weight,
            "memory_weight": self.memory_weight,
            "micro_pattern_weight": self.micro_pattern_weight,
        }

    def evaluate_for_promotion(self) -> None:
        if not self.batch_metrics_history:
            return
        last = self.batch_metrics_history[-1]
        acc = last.get("ensemble_acc", 0.0)
        th = self.promotion_thresholds
        if self.mode == "sandbox":
            if len(self.batch_metrics_history) >= th["min_batches_for_shadow"] and acc >= th["min_acc_for_promotion"]:
                self.mode = "shadow"
        elif self.mode == "shadow":
            if len(self.batch_metrics_history) >= th["min_batches_for_active"] and acc >= th["min_acc_for_full_active"]:
                self.mode = "active"
        if self.mode == "active" and acc < 0.70:
            self.mode = "shadow"
        if self.mode == "shadow" and acc < 0.60:
            self.mode = "sandbox"

    def compute_meta_weights(self) -> None:
        if self.mode == "sandbox":
            self.core_weight, self.teacher_weight, self.memory_weight, self.micro_pattern_weight = 0.70, 0.25, 0.05, 0.0
        elif self.mode == "shadow":
            self.core_weight, self.teacher_weight, self.memory_weight, self.micro_pattern_weight = 0.50, 0.30, 0.15, 0.05
        elif self.mode == "active":
            self.core_weight, self.teacher_weight, self.memory_weight, self.micro_pattern_weight = 0.35, 0.35, 0.20, 0.10
        self.last_weight_adjustment = {
            "core_weight": self.core_weight,
            "teacher_weight": self.teacher_weight,
            "memory_weight": self.memory_weight,
            "micro_pattern_weight": self.micro_pattern_weight,
        }


# ================================================================
# Adaptive Engine (tek kaynak)
# ================================================================


class AdaptiveEngine:
    def __init__(self, feature_count: int = 9, case_bank_limit: int = 500):
        self.feature_count = feature_count
        self.core = CoreModel(feature_count)
        self.teacher = TeacherModel(feature_count)
        self.memory = CoreMemory()
        self.micropattern = MicropatternCore(feature_count)
        self.meta_core = MetaCore()

        self.last_feature_delta = np.zeros(feature_count, dtype=float)
        self.last_feature_delta_norm = 0.0

        self.case_bank_entries: List[Dict[str, Any]] = []
        self.case_bank_limit = case_bank_limit

        # Persisted micropattern runtime state (UI uyumu için dict)
        self.micropattern_core: Dict[str, Any] = {
            "mode": self.micropattern.mode,
            "cluster_count": 0,
            "cluster_history": [],
            "last_batch_seen": 0,
            "auto_tuning": {
                "min_samples_per_cluster": 10,
                "max_clusters": 256,
                "last_auto_tune_batch": 0,
            },
        }

        # Batch state
        self._current_batch_id = 0
        self._batch_cases: List[Dict[str, Any]] = []
        self._batch_predictions: List[str] = []
        self._batch_true_labels: List[str] = []
        self._batch_meta_logs: List[Dict[str, Any]] = []

        # Training flags/buffers
        self._core_trained = False
        self._teacher_trained = False
        self._train_X: List[List[float]] = []
        self._train_y: List[int] = []
        self._feature_buffer: List[np.ndarray] = []
        self._cta_history: List[int] = []
        self._last_meta_decision: str = "no_change"
        self._last_meta_quality_score: Optional[float] = None

        # UI uyumu için alias ağırlıklar
        self.core_weight = self.meta_core.core_weight
        self.teacher_weight = self.meta_core.teacher_weight
        self.memory_weight = self.meta_core.memory_weight
        self.micro_pattern_weight = self.meta_core.micro_pattern_weight

    def _sync_meta_weights(self) -> None:
        self.core_weight = self.meta_core.core_weight
        self.teacher_weight = self.meta_core.teacher_weight
        self.memory_weight = self.meta_core.memory_weight
        self.micro_pattern_weight = self.meta_core.micro_pattern_weight

    # ------------------ Vektörleştirme ------------------
    def vectorize(self, record: Dict[str, Any], normalize: bool = True) -> np.ndarray:
        v = np.array([float(record.get(n, 0.0)) for n in FEATURE_VECTOR_NAMES], dtype=float)
        return normalize_vector(v) if normalize else v

    # ------------------ Anomali ------------------
    def validate_case(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        r = dict(rec)
        reasons: List[str] = []
        try:
            sL = abs(float(r.get("norm_slope_sol", 0)))
            sR = abs(float(r.get("norm_slope_sag", 0)))
            if sL > 10 or sR > 10:
                reasons.append("extreme_slope")
        except Exception:
            pass
        try:
            pivot = r.get("pivot_type")
            poc = r.get("poc_distance_label")
            strong = r.get("strong_arm") or ("sol" if r.get("strong_arm_binary", 0) == 0 else "sag")
            if pivot == "tepe" and strong == "sol" and poc == "uzak":
                reasons.append("poc_far_tepe_sol")
            if pivot == "dip" and strong == "sag" and poc == "uzak":
                reasons.append("poc_far_dip_sag")
        except Exception:
            pass
        r["anomaly_flag"] = 1 if reasons else 0
        r["anomaly_reason"] = "|".join(reasons)
        return r

    # ------------------ Feature delta ------------------
    def compute_feature_delta(self) -> np.ndarray:
        delta = self.teacher.weights - self.core.weights
        self.last_feature_delta = delta
        self.last_feature_delta_norm = float(np.linalg.norm(delta))
        return delta

    # ------------------ Ensemble ------------------
    def ensemble_decision(
        self,
        core_prob: float,
        teacher_prob: float,
        memory_prob: float,
        micro_score: float,
    ) -> Tuple[str, float]:
        self.meta_core.compute_meta_weights()
        self._sync_meta_weights()
        w = (
            self.meta_core.core_weight,
            self.meta_core.teacher_weight,
            self.meta_core.memory_weight,
            self.meta_core.micro_pattern_weight,
        )
        probs = (core_prob, teacher_prob, memory_prob, micro_score)
        weighted = sum(wi * pi for wi, pi in zip(w, probs))
        label = "aynı" if weighted >= 0.5 else "ters"
        return label, weighted

    def memory_predict(self) -> float:
        if not self.memory.successes:
            return 0.5
        succ = self.memory.successes[-20:]
        ok = [1 if s.get("pred") == s.get("true") else 0 for s in succ]
        bias = sum(ok) / max(1, len(ok))
        return 0.5 + (bias - 0.5) * 0.25

    # ------------------ Case category ------------------
    def assign_case_category(self, processed: Dict[str, Any]) -> str:
        if processed.get("anomaly_flag") == 1:
            return "hard_case"
        if processed.get("raw_core_pred") == processed.get("teacher_pred"):
            return "pure_hit"
        return "normal"

    # ------------------ Prediction ------------------
    def predict_adapted(self, record: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        rec = self.validate_case(record)
        x = self.vectorize(rec, normalize=True)
        core_label, core_prob = self.core.predict(x)
        teacher_label, teacher_prob = self.teacher.predict_vector(x)
        memory_prob = self.memory_predict()
        cluster_id = self.micropattern.assign_cluster(x)
        micro_score = self.micropattern.get_cluster_score(cluster_id)
        final_label, final_prob = self.ensemble_decision(core_prob, teacher_prob, memory_prob, micro_score)
        delta = self.compute_feature_delta()
        feature_delta_norm = self.last_feature_delta_norm

        core_conf = _safe_sigmoid_margin(core_prob)
        teacher_conf = _safe_sigmoid_margin(teacher_prob)
        memory_conf = _safe_sigmoid_margin(memory_prob)
        micro_conf = float(micro_score)
        drift_risk = min(1.0, feature_delta_norm)
        rarity_score = float(rec.get("rarity_score", 0.5))
        hard_case_score = 1.0 if rec.get("anomaly_flag") else float(rec.get("hard_case_score", 0.5))
        security_score = compute_security_score_v2(
            core_conf, teacher_conf, memory_conf, micro_conf, drift_risk, rarity_score, hard_case_score
        )
        vote_balance = (2 * final_prob) - 1.0

        processed = dict(rec)
        processed.update(
            {
                "raw_core_pred": core_label,
                "teacher_pred": teacher_label,
                "model_pred": final_label,
                "model_prob": final_prob,
                "final_prob": final_prob,
                "final_conf": _safe_sigmoid_margin(final_prob),
                "core_conf": core_conf,
                "teacher_conf": teacher_conf,
                "memory_conf": memory_conf,
                "security_score": security_score,
                "disagreement_score": abs(core_prob - final_prob),
                "feature_delta_norm": feature_delta_norm,
                "feature_delta_signature": None,
                "micro_cluster_id": cluster_id,
                "micro_pattern_score": micro_score,
                "micro_pattern_case": None,
                "micro_pattern_label": None,
                "micro_cluster_size": None,
                "vote_balance": vote_balance,
                "confidence_score": _safe_sigmoid_margin(final_prob),
                "core_mode": self.meta_core.mode,
                "micro_mode": self.micropattern.mode,
                "is_micropattern_active": 1 if self.micropattern.mode == "active" else 0,
                "is_meta_active": 1 if self.meta_core.mode in ("shadow", "active") else 0,
                "meta_decision": self._last_meta_decision,
                "meta_quality_score": self._last_meta_quality_score,
            }
        )
        category = self.assign_case_category(processed)
        processed["case_category"] = category

        meta_log = {
            "adapted_pred": final_label,
            "adapted_prob": final_prob,
            "adapted_conf": _safe_sigmoid_margin(final_prob),
            "security_score": security_score,
            "disagreement_score": abs(core_prob - final_prob),
            "feature_delta": delta.tolist(),
            "feature_delta_norm": feature_delta_norm,
            "core_mode": self.meta_core.mode,
            "micro_mode": self.micropattern.mode,
            "micro_cluster_id": cluster_id,
            "micro_pattern_score": micro_score,
            "vote_balance": vote_balance,
        }
        return processed, meta_log

    # ------------------ Learning ------------------
    def learn_from_feedback(self, processed: Dict[str, Any], true_label: str, meta: Dict[str, Any]) -> None:
        x = self.vectorize(processed, normalize=True)
        correct = processed.get("model_pred") == true_label
        self.core.update(x, true_label, lr=0.08 if not correct else 0.03)
        self.teacher.update_from_feedback(x, true_label, lr=0.05 if not correct else 0.02)
        info = {
            "x": x.tolist(),
            "pred": processed.get("model_pred"),
            "true": true_label,
            "adapted_prob": meta.get("adapted_prob"),
            "cluster_id": meta.get("micro_cluster_id"),
        }
        if correct:
            self.memory.register_success(info)
        else:
            self.memory.register_failure(info)
            self.memory.register_correction({"x": x.tolist(), "old_pred": processed.get("model_pred"), "new_true": true_label})
        self._cta_history.append(1 if correct else 0)
        self._cta_history = self._cta_history[-1000:]
        self.compute_feature_delta()
        self.meta_core.evaluate_for_promotion()
        self.meta_core.compute_meta_weights()
        self._sync_meta_weights()
        self._core_trained = True
        self._teacher_trained = True
        self._train_X.append(x.tolist())
        self._train_y.append(_label_to_int(true_label))

    def current_cta(self) -> float:
        total = len(self.memory.successes) + len(self.memory.failures)
        if total == 0:
            return 0.0
        return len(self.memory.successes) / total

    # ------------------ Case bank ------------------
    def trim_case_bank(self, entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not entries:
            return []
        buckets: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for e in entries:
            sig = e.get("feature_delta_signature") or e.get("class_key") or "generic"
            cat = e.get("case_category") or "hard_case"
            buckets.setdefault(sig, {"pure_hit": [], "hard_case": [], "normal": []})
            buckets[sig][cat if cat in buckets[sig] else "normal"].append(e)
        trimmed: List[Dict[str, Any]] = []
        for _, grp in buckets.items():
            grp["pure_hit"].sort(key=lambda x: x.get("confidence_score", 0), reverse=True)
            grp["hard_case"].sort(key=lambda x: x.get("hard_case_score", 0), reverse=True)
            grp["normal"].sort(key=lambda x: x.get("confidence_score", 0), reverse=True)
            trimmed.extend(grp["pure_hit"][:3])
            trimmed.extend(grp["hard_case"][:5])
            trimmed.extend(grp["normal"][:2])
        if len(trimmed) <= self.case_bank_limit:
            return trimmed
        trimmed.sort(key=lambda x: x.get("confidence_score", 0), reverse=True)
        return trimmed[: self.case_bank_limit]

    def add_to_case_bank(self, case: Dict[str, Any]) -> None:
        self.case_bank_entries.append(case)
        self.case_bank_entries = self.trim_case_bank(self.case_bank_entries)

    def import_case_bank(self, entries: List[Dict[str, Any]]) -> None:
        """Case bank içe aktarılır; eksik metrikler tahminle doldurulur."""
        if not entries:
            self.case_bank_entries = []
            return

        processed_entries: List[Dict[str, Any]] = []
        for rec in entries:
            rec = dict(rec)
            # y_true fallback
            if "y_true" not in rec:
                for k in ["gercek_label", "gercek_yon", "true_label", "label"]:
                    if k in rec and rec[k] not in (None, ""):
                        rec["y_true"] = rec[k]
                        break
            try:
                processed, meta = self.predict_adapted(rec)
                processed.setdefault("ensemble_pred", processed.get("model_pred"))
                processed.setdefault("final_pred", processed.get("model_pred"))
                processed.setdefault("core_pred", processed.get("raw_core_pred"))
                processed.setdefault("teacher_pred", processed.get("teacher_pred"))
                processed_entries.append(processed)
            except Exception:
                processed_entries.append(rec)

        self.case_bank_entries = processed_entries
        return

    # ------------------ Batch Manager ------------------
    def init_batch(self, batch_id: int) -> None:
        self._current_batch_id = batch_id
        self._batch_cases = []
        self._batch_predictions = []
        self._batch_true_labels = []
        self._batch_meta_logs = []

    def add_case_to_batch(self, record: Dict[str, Any], true_label: Optional[str] = None) -> Tuple[Dict, Dict]:
        processed, meta = self.predict_adapted(record)
        idx = len(self._batch_cases)
        processed["batch_id"] = self._current_batch_id
        processed["case_index_in_batch"] = idx
        self._batch_cases.append(processed)
        self._batch_predictions.append(processed["model_pred"])
        self._batch_meta_logs.append(meta)
        if true_label is not None:
            self._batch_true_labels.append(true_label)
            self.learn_from_feedback(processed, true_label, meta)
            self.add_to_case_bank(processed)
        return processed, meta

    def finalize_batch(self) -> Optional[Dict[str, Any]]:
        if not self._batch_cases:
            return None
        preds = self._batch_predictions
        trues = self._batch_true_labels
        if trues:
            correct = [1 if p == t else 0 for p, t in zip(preds, trues)]
            ensemble_acc = sum(correct) / len(correct)
        else:
            ensemble_acc = 0.0
        core_acc = np.mean([1 if c.get("raw_core_pred") == t else 0 for c, t in zip(self._batch_cases, trues)]) if trues else 0.0
        teacher_acc = (
            np.mean([1 if c.get("teacher_pred") == t else 0 for c, t in zip(self._batch_cases, trues)]) if trues else 0.0
        )
        memory_acc = float(self.current_cta())
        vote_balance_mean = float(np.mean([c.get("vote_balance", 0) for c in self._batch_cases])) if self._batch_cases else 0.0
        hard_case_ratio = float(np.mean([1 if c.get("anomaly_flag") == 1 else 0 for c in self._batch_cases])) if self._batch_cases else 0.0
        pure_hit_ratio = float(np.mean([1 if c.get("raw_core_pred") == c.get("teacher_pred") else 0 for c in self._batch_cases])) if self._batch_cases else 0.0
        report = {
            "batch_id": self._current_batch_id,
            "ensemble_acc": ensemble_acc,
            "core_acc": core_acc,
            "teacher_acc": teacher_acc,
            "memory_acc": memory_acc,
            "vote_balance_mean": vote_balance_mean,
            "hard_case_ratio": hard_case_ratio,
            "pure_hit_ratio": pure_hit_ratio,
            "batch_size": len(self._batch_cases),
        }
        self.register_batch_result(**report)
        self.update_micropattern_state(self._current_batch_id)
        return report

    # ------------------ Meta-core batch result ------------------
    def register_batch_result(
        self,
        batch_id: int,
        core_acc: float,
        teacher_acc: float,
        ensemble_acc: float,
        memory_acc: float,
        batch_size: int,
        hard_case_ratio: float = 0.0,
        pure_hit_ratio: float = 0.0,
        vote_balance_mean: float = 0.0,
    ) -> None:
        entry = {
            "batch_id": int(batch_id),
            "core_acc": float(core_acc),
            "teacher_acc": float(teacher_acc),
            "ensemble_acc": float(ensemble_acc),
            "memory_acc": float(memory_acc),
            "batch_size": int(batch_size),
            "hard_case_ratio": float(hard_case_ratio),
            "pure_hit_ratio": float(pure_hit_ratio),
            "vote_balance_mean": float(vote_balance_mean),
            "mode": self.meta_core.mode,
        }
        self.meta_core.batch_metrics_history.append(entry)
        self.meta_core.batch_history.append({"batch_id": batch_id, "mode": self.meta_core.mode})
        self.meta_core.evaluate_for_promotion()
        self.meta_core.compute_meta_weights()
        self._sync_meta_weights()
        self._last_meta_decision = "no_change"
        self._last_meta_quality_score = float(ensemble_acc)

    # ------------------ Micropattern state ------------------
    def update_micropattern_state(self, batch_id: int) -> None:
        n = len(self.case_bank_entries)
        min_s = 10
        max_k = 256
        if n < min_s:
            k = 0
            mode = "sandbox"
        else:
            k = max(1, min(max_k, n // min_s))
            mode = self.micropattern.mode
            if mode == "sandbox" and k >= 2:
                mode = "shadow"
            if mode == "shadow" and k >= 5 and self.meta_core.mode == "active":
                mode = "active"
            if self.meta_core.mode == "sandbox":
                mode = "sandbox"
        self.micropattern.mode = mode
        self.micropattern_core = {
            "mode": mode,
            "cluster_count": k,
            "cluster_history": self.micropattern.cluster_history + [{"batch_id": batch_id, "k": k}],
            "last_batch_seen": batch_id,
            "auto_tuning": {"min_samples_per_cluster": min_s, "max_clusters": max_k, "last_auto_tune_batch": batch_id},
        }

    # ------------------ Export/Import state ------------------
    def export_teacher_state(self) -> Dict[str, Any]:
        return {
            "core_trained": self._core_trained,
            "teacher_trained": self._teacher_trained,
            "meta_core": {
                "mode": self.meta_core.mode,
                "promotion_thresholds": self.meta_core.promotion_thresholds,
                "batch_metrics_history": self.meta_core.batch_metrics_history,
                "batch_history": self.meta_core.batch_history,
                "last_weight_adjustment": self.meta_core.last_weight_adjustment,
            },
            "micropattern_core": getattr(self, "micropattern_core", {"mode": "sandbox", "cluster_count": 0, "cluster_history": []}),
            "weights": {
                "core": self.core.weights.tolist(),
                "teacher": self.teacher.weights.tolist(),
            },
        }

    def import_teacher_state(self, state: Dict[str, Any]) -> None:
        if not state:
            return
        self._core_trained = bool(state.get("core_trained", False))
        self._teacher_trained = bool(state.get("teacher_trained", False))
        meta = state.get("meta_core", {})
        self.meta_core.mode = meta.get("mode", "sandbox")
        self.meta_core.promotion_thresholds = meta.get("promotion_thresholds", self.meta_core.promotion_thresholds)
        self.meta_core.batch_metrics_history = meta.get("batch_metrics_history", [])
        self.meta_core.batch_history = meta.get("batch_history", [])
        lwa = meta.get("last_weight_adjustment", self.meta_core.last_weight_adjustment)
        self.meta_core.last_weight_adjustment = lwa
        self.meta_core.compute_meta_weights()
        self._sync_meta_weights()
        micro = state.get("micropattern_core", {})
        self.micropattern_core = micro or {"mode": "sandbox", "cluster_count": 0, "cluster_history": []}
        self.micropattern.mode = self.micropattern_core.get("mode", "sandbox")
        weights = state.get("weights", {})
        if "core" in weights:
            self.core.weights = np.array(weights["core"], dtype=float)
        if "teacher" in weights:
            self.teacher.weights = np.array(weights["teacher"], dtype=float)

    # ------------------ Batch artefact export ------------------
    def export_batch_artifacts(self, batch_report: Dict[str, Any], snapshot_cases: List[Dict[str, Any]], output_dir: Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        import pandas as pd

        df = pd.DataFrame(snapshot_cases)
        df.to_csv(output_dir / "batch_snapshot.csv", index=False)
        pd.DataFrame(self.case_bank_entries).to_csv(output_dir / "case_bank.csv", index=False)
        with (output_dir / "teacher_state.json").open("w", encoding="utf-8") as f:
            json.dump(self.export_teacher_state(), f, indent=2, ensure_ascii=False)
        drift = {
            "mean_feature_delta_norm": float(df.get("feature_delta_norm", pd.Series([0])).mean()),
            "std_feature_delta_norm": float(df.get("feature_delta_norm", pd.Series([0])).std()),
        }
        with (output_dir / "drift_report.json").open("w", encoding="utf-8") as f:
            json.dump(drift, f, indent=2, ensure_ascii=False)
        with (output_dir / "meta_report.json").open("w", encoding="utf-8") as f:
            json.dump(batch_report, f, indent=2, ensure_ascii=False)
        cl_summary = {
            "mode": self.micropattern.mode,
            "cluster_count": self.micropattern_core.get("cluster_count", 0),
            "cluster_history": self.micropattern_core.get("cluster_history", []),
        }
        with (output_dir / "cluster_summary.json").open("w", encoding="utf-8") as f:
            json.dump(cl_summary, f, indent=2, ensure_ascii=False)
        try:
            joblib.dump(self.core, output_dir / "core_model.pkl")
            joblib.dump(self.teacher, output_dir / "teacher_model.pkl")
            joblib.dump(self.micropattern, output_dir / "micropattern_core.pkl")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Helper: batch folder load (case_bank.csv + teacher_state.json)
# ---------------------------------------------------------------------------


def load_batch_folder(engine: AdaptiveEngine, batch_folder: Path) -> None:
    import pandas as pd

    batch_folder = Path(batch_folder)
    cb = batch_folder / "case_bank.csv"
    ts = batch_folder / "teacher_state.json"
    if cb.exists():
        df = pd.read_csv(cb)
        engine.import_case_bank(df.to_dict(orient="records"))
    if ts.exists():
        with ts.open("r", encoding="utf-8") as f:
            state = json.load(f)
        engine.import_teacher_state(state)


__all__ = ["AdaptiveEngine", "load_batch_folder"]

