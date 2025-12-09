"""Phoenix Trading System - Adaptif Form + Çekirdek İskeleti.

Bu dosya Streamlit üzerinde form girdilerini toplar, otomatik türetilen
özellikleri hesaplar ve adaptif çekirdek (core/teacher/memory) yapısının
temel iskeletini çalıştırır. Şu anda öğrenme mantığı basitleştirilmiştir;
ilerleyen adımlarda gerçek zamanlı düzeltme ve hafıza katmanları
zenginleştirilecektir.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import shutil
import tempfile
import zipfile

import io
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt
from sklearn.decomposition import PCA

from adaptive_engine import AdaptiveEngine, load_batch_folder

# Grafik kayıt defteri için sağlam import (modül bulunamazsa dosyadan yükle)
GRAPH_REGISTRY = {}
_graph_registry_error = None
try:
    from graph_registry_v4_final import GRAPH_REGISTRY as _GR
    GRAPH_REGISTRY = _GR or {}
except Exception as e:  # geniş yakala: ModuleNotFound + diğer import hataları
    _graph_registry_error = str(e)
    import importlib.util
    import sys
    from pathlib import Path as _Path

    _registry_path = _Path(__file__).resolve().parent / "graph_registry_v4_final.py"
    if _registry_path.exists():
        spec = importlib.util.spec_from_file_location("graph_registry_v4_final", _registry_path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)  # type: ignore
            GRAPH_REGISTRY = getattr(module, "GRAPH_REGISTRY", {})
        except Exception as inner_e:
            _graph_registry_error = f"{_graph_registry_error} | fallback: {inner_e}"
            GRAPH_REGISTRY = {}
        finally:
            if "graph_registry_v4_final" not in sys.modules:
                sys.modules["graph_registry_v4_final"] = module
    else:
        _graph_registry_error = _graph_registry_error or "graph_registry_v4_final.py not found"
        GRAPH_REGISTRY = {}

REGISTRY_GRAPH_OPTIONS = list(GRAPH_REGISTRY.keys()) if GRAPH_REGISTRY else None
REGISTRY_BUILD_ALL = None
REGISTRY_GRAPH_OPTIONS = list(GRAPH_REGISTRY.keys()) if GRAPH_REGISTRY else None
REGISTRY_BUILD_ALL = None

# -----------------------------------------------------------------------------
# Sabitler
# -----------------------------------------------------------------------------

PIVOT_OPTIONS = ["tepe", "dip"]
TIP_OPTIONS = [1, 2]
POC_DISTANCE_OPTIONS = ["yakın", "uzak"]
BATCH_LIMIT = 100
CASE_BANK_LIMIT = 150
GRAPH_CENTER_OPTIONS = REGISTRY_GRAPH_OPTIONS or [
    "Ensemble Accuracy Trend",
    "Core–Teacher Drift",
    "Security Score Distribution",
    "Vote Balance Trend",
    "Micropattern Cluster Evolution",
    "Weight Evolution",
    "Feature Delta Histogram",
    "Final Confidence Trend",
]

GRAPH_SHORT_DESCRIPTIONS = {
    "Ensemble Accuracy Trend": "Batch bazında ensemble doğruluk trendi.",
    "Core–Teacher Drift": "Core ve Teacher arasındaki feature delta norm eğrisi.",
    "Security Score Distribution": "Security score histogramı.",
    "Vote Balance Trend": "Model oy dengesi trendi.",
    "Micropattern Cluster Evolution": "Micropattern cluster sayısının zamanla değişimi.",
    "Weight Evolution": "Core/Teacher/Memory/Micro ağırlıklarının evrimi.",
    "Feature Delta Histogram": "Feature delta norm dağılımı.",
    "Final Confidence Trend": "Final confidence zaman serisi.",
}

DATA_COLUMNS = [
    "pivot_type",
    "pivot_tip",
    "tip_manual",
    "sol_y",
    "sol_x",
    "norm_slope_sol",
    "sol_poc",
    "sol_total",
    "intensity_sol",
    "norm_strength_sol",
    "sag_y",
    "sag_x",
    "norm_slope_sag",
    "sag_poc",
    "sag_total",
    "intensity_sag",
    "norm_strength_sag",
    "strength_diff",
    "strong_arm",
    "strong_arm_binary",
    "poc_distance_label",
    "poc_distance",
]

META_COLUMNS = [
    "raw_core_pred",
    "teacher_pred",
    "model_pred",
    "model_prob",
    "final_prob",
    "core_conf",
    "teacher_conf",
    "memory_conf",
    "final_conf",
    "security_score",
    "disagreement_score",
    "vote_balance",
    "confidence_score",
    "feature_delta_norm",
    "feature_delta_signature",
    "case_category",
    "gercek_label",
    "dogruluk",
    "timestamp",
    "micro_cluster_id",
    "micro_pattern_score",
    "micro_pattern_case",
    "meta_decision",
    "meta_quality_score",
    "core_mode",
    "micro_mode",
    "is_micropattern_active",
    "is_meta_active",
    "meta_weight_raw",
    "meta_weight_teacher",
    "meta_weight_memory",
    "meta_weight_micro",
    "batch_id",
    "case_index_in_batch",
]

COLUMN_ORDER = DATA_COLUMNS + META_COLUMNS

DEFAULT_COLUMN_VALUES = {
    "pivot_type": "",
    "pivot_tip": 1,
    "tip_manual": 1,
    "sol_y": 0.0,
    "sol_x": 1.0,
    "norm_slope_sol": 0.0,
    "sol_poc": 0.0,
    "sol_total": 1.0,
    "intensity_sol": 0.0,
    "norm_strength_sol": 0.0,
    "sag_y": 0.0,
    "sag_x": 1.0,
    "norm_slope_sag": 0.0,
    "sag_poc": 0.0,
    "sag_total": 1.0,
    "intensity_sag": 0.0,
    "norm_strength_sag": 0.0,
    "strength_diff": 0.0,
    "strong_arm": "sol",
    "strong_arm_binary": 0.0,
    "poc_distance_label": "yakın",
    "poc_distance": 1,
    "raw_core_pred": None,
    "teacher_pred": None,
    "model_pred": None,
    "model_prob": 0.5,
    "final_prob": 0.5,
    "core_conf": None,
    "teacher_conf": None,
    "memory_conf": None,
    "final_conf": None,
    "security_score": None,
    "disagreement_score": None,
    "vote_balance": None,
    "confidence_score": None,
    "feature_delta_norm": 0.0,
    "feature_delta_signature": None,
    "case_category": None,
    "gercek_label": None,
    "dogruluk": None,
    "timestamp": "",
    "micro_cluster_id": -1,
    "micro_pattern_score": None,
    "micro_pattern_case": None,
    "meta_decision": None,
    "meta_quality_score": None,
    "core_mode": "sandbox",
    "micro_mode": "sandbox",
    "is_micropattern_active": 0,
    "is_meta_active": 0,
    "meta_weight_raw": 0.5,
    "meta_weight_teacher": 0.3,
    "meta_weight_memory": 0.2,
    "meta_weight_micro": 0.0,
    "batch_id": None,
    "case_index_in_batch": None,
}

LEGACY_REQUIRED_COLUMNS = {
    "tip_manual",
    "norm_slope_sol",
    "norm_slope_sag",
    "intensity_sol",
    "intensity_sag",
    "norm_strength_sol",
    "norm_strength_sag",
    "strong_arm_binary",
    "poc_distance_label",
    "feature_delta_norm",
    "feature_delta_signature",
    "case_category",
    "final_prob",
    "core_conf",
    "final_conf",
    "confidence_score",
    "core_mode",
    "micro_mode",
}
FORM_FIELD_NAMES = [
    "pivot_type",
    "tip_manual",
    "sol_y",
    "sol_x",
    "sol_poc",
    "sol_total",
    "sag_y",
    "sag_x",
    "sag_poc",
    "sag_total",
    "poc_distance_label",
]

FORM_FIELD_KEYS = {name: f"field_{name}" for name in FORM_FIELD_NAMES}

NUMERIC_FIELDS = {
    "sol_y": 4,
    "sol_x": 4,
    "sol_poc": 2,
    "sol_total": 2,
    "sag_y": 4,
    "sag_x": 4,
    "sag_poc": 2,
    "sag_total": 2,
}

NUMERIC_COLUMNS = [
    "sol_y",
    "sol_x",
    "sol_poc",
    "sol_total",
    "sag_y",
    "sag_x",
    "sag_poc",
    "sag_total",
    "norm_slope_sol",
    "norm_slope_sag",
    "intensity_sol",
    "intensity_sag",
    "norm_strength_sol",
    "norm_strength_sag",
    "strength_diff",
    "poc_distance",
    "strong_arm_binary",
    "model_prob",
    "final_prob",
    "core_conf",
    "teacher_conf",
    "memory_conf",
    "final_conf",
    "security_score",
    "disagreement_score",
    "vote_balance",
    "confidence_score",
    "meta_weight_raw",
    "meta_weight_teacher",
    "meta_weight_memory",
    "meta_weight_micro",
]

FEATURE_VECTOR_NAMES = [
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

# -----------------------------------------------------------------------------
# Yardımcılar
# -----------------------------------------------------------------------------


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def normalized_slope(y: float, x: float) -> float:
    slope = y / (x + 1e-8)
    return slope / (1.0 + abs(slope))


def determine_strong_arm(sol_strength: float, sag_strength: float) -> Tuple[str, float]:
    diff = sol_strength - sag_strength
    if diff >= 0:
        return "sol", diff
    return "sag", diff


def arm_to_direction(pivot: str, arm: str) -> str:
    """Pivot tipine göre güçlü kolun yönünü üretir."""
    if pivot == "tepe":
        return "UP" if arm == "sol" else "DOWN"
    return "DOWN" if arm == "sol" else "UP"


def tip_rule(sol_y: float, sag_y: float) -> int:
    sol_diff = abs(sol_y)
    sag_diff = abs(sag_y)
    if sol_diff > sag_diff:
        return 1
    if sag_diff > sol_diff:
        return 2
    return 1


def poc_distance_flag(strong_arm: str, sol_x: float, sag_x: float) -> Tuple[int, str]:
    """Güçlü kolun pivot'a göre göreli mesafesini (çubuk sayısı proxy) bayrak olarak döndürür."""
    if strong_arm == "sol":
        flag = 1 if sol_x <= sag_x else 0
    else:
        flag = 1 if sag_x <= sol_x else 0
    return flag, "yakın" if flag == 1 else "uzak"


def format_preview_value(value) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_numeric_value(name: str, value: float) -> str:
    decimals = NUMERIC_FIELDS.get(name, 4)
    fmt = "{:." + str(decimals) + "f}"
    return fmt.format(value)


def parse_numeric_value(name: str, raw_value: str) -> float:
    default = st.session_state.form_defaults.get(name, 0.0)
    if raw_value is None:
        return default
    text = str(raw_value).strip().replace(",", ".")
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def default_form_values() -> Dict:
    return {
        "pivot_type": "tepe",
        "tip_manual": 1,
        "sol_y": 1.0,
        "sol_x": 1.0,
        "sol_poc": 1000.0,
        "sol_total": 1000.0,
        "sag_y": 1.0,
        "sag_x": 1.0,
        "sag_poc": 1000.0,
        "sag_total": 1000.0,
        "poc_distance_label": "yakın",
    }


def apply_form_values(values: Dict) -> None:
    st.session_state.form_defaults = values.copy()
    st.session_state.form_values = {
        name: format_numeric_value(name, float(value)) if name in NUMERIC_FIELDS else value
        for name, value in values.items()
    }


def reset_form_state() -> None:
    apply_form_values(default_form_values())
    st.session_state.edit_index = None


# -----------------------------------------------------------------------------
# Streamlit Yardımcıları
# -----------------------------------------------------------------------------


@dataclass
class FormInput:
    pivot_type: str
    tip_manual: int
    sol_y: float
    sol_x: float
    sol_poc: float
    sol_total: float
    sag_y: float
    sag_x: float
    sag_poc: float
    sag_total: float
    poc_distance_label: str

    def to_dict(self) -> Dict:
        return asdict(self)


def compute_metrics(data: Dict) -> Dict:
    sol_y = float(data.get("sol_y", 0.0))
    sol_x = float(data.get("sol_x", 1.0))
    sag_y = float(data.get("sag_y", 0.0))
    sag_x = float(data.get("sag_x", 1.0))
    sol_poc = float(data.get("sol_poc", 1.0))
    sol_total = float(data.get("sol_total", 1.0))
    sag_poc = float(data.get("sag_poc", 1.0))
    sag_total = float(data.get("sag_total", 1.0))
    pivot_type = data.get("pivot_type") or data.get("pivot", "tepe")

    # 1) Normalized slope
    norm_slope_sol = normalized_slope(sol_y, sol_x)
    norm_slope_sag = normalized_slope(sag_y, sag_x)

    # 2) Intensity
    intensity_sol = sol_poc / (sol_total + 1e-8)
    intensity_sag = sag_poc / (sag_total + 1e-8)

    # 3) Normalized strength
    norm_strength_sol = norm_slope_sol * intensity_sol
    norm_strength_sag = norm_slope_sag * intensity_sag

    # 4) Güçlü kol
    strong_arm, strength_diff = determine_strong_arm(norm_strength_sol, norm_strength_sag)
    strong_direction = arm_to_direction(pivot_type, strong_arm)

    # 5) Tip (auto rule)
    auto_tip = tip_rule(sol_y, sag_y)

    # 6) POC mesafesi – manuel label öncelikli
    poc_label = data.get("poc_distance_label")
    if poc_label in ("yakın", "uzak"):
        poc_flag = 1 if poc_label == "yakın" else 0
    else:
        poc_flag, poc_label = poc_distance_flag(strong_arm, sol_x, sag_x)

    computed = {
        "norm_slope_sol": norm_slope_sol,
        "norm_slope_sag": norm_slope_sag,
        "intensity_sol": intensity_sol,
        "intensity_sag": intensity_sag,
        "norm_strength_sol": norm_strength_sol,
        "norm_strength_sag": norm_strength_sag,
        "strength_diff": strength_diff,
        "strong_arm": strong_arm,
        "strong_direction": strong_direction,
        "strong_arm_binary": 1.0 if strong_arm == "sol" else -1.0,
        "poc_distance": poc_flag,
        "poc_distance_label": poc_label,
        "pivot_tip": auto_tip,
        "sol_y_diff": abs(sol_y),
        "sag_y_diff": abs(sag_y),
    }
    return computed


def refresh_metrics(record: Dict) -> Dict:
    if "pivot_type" not in record and "pivot" in record:
        record["pivot_type"] = record.get("pivot")
    if "tip_manual" not in record and "tip" in record:
        record["tip_manual"] = int(record.get("tip"))
    metrics = compute_metrics(record)
    record.update(metrics)
    if "poc_distance_label" not in record and "poc_distance" in record:
        record["poc_distance_label"] = "yakın" if int(record.get("poc_distance", 0)) == 1 else "uzak"
    if "poc_distance" not in record and "poc_distance_label" in record:
        record["poc_distance"] = 1 if record["poc_distance_label"] == "yakın" else 0
    for col in COLUMN_ORDER:
        if col not in record:
            record[col] = DEFAULT_COLUMN_VALUES.get(col)
    return record


def class_key(record: Dict) -> str:
    pivot = record.get("pivot_type", record.get("pivot", "NA"))
    tip = record.get("pivot_tip", record.get("tip", "NA"))
    dist_label = record.get("poc_distance_label")
    if dist_label not in ("yakın", "uzak"):
        dist_val = record.get("poc_distance")
        try:
            dist_label = "yakın" if int(dist_val) == 1 else "uzak"
        except Exception:
            dist_label = "NA"
    return f"{pivot}|{tip}|{dist_label}"


def update_rarity_scores(records: List[Dict]) -> None:
    total = len(records)
    if total == 0:
        return
    counts: Dict[str, int] = {}
    for rec in records:
        key = class_key(rec)
        counts[key] = counts.get(key, 0) + 1
    for rec in records:
        freq = counts[class_key(rec)] / total
        rec["rarity_score"] = round(1.0 - min(1.0, freq), 6)


def direction_alignment_score(record: Dict) -> float:
    pred = record.get("model_pred")
    if pred == "aynı":
        return 1.0
    if pred == "ters":
        return 0.0
    return 0.5


def structural_consistency_score(record: Dict) -> float:
    strength_diff = float(record.get("strength_diff", 0.0))
    return 1.0 / (1.0 + abs(strength_diff))


def apply_case_scores(record: Dict, meta: Dict) -> None:
    rarity = float(record.get("rarity_score", 0.5))
    core_conf = float(record.get("core_conf") or meta.get("core_conf", 0.5))
    final_prob = float(record.get("final_prob") or meta.get("adapted_prob", 0.5))
    feature_delta_norm = float(record.get("feature_delta_norm") or meta.get("feature_delta_norm", 0.0))
    vote_balance = float(record.get("vote_balance") or meta.get("vote_balance", 0.0))
    hard_case_score = (
        0.35 * core_conf
        + 0.25 * (1.0 - final_prob)
        + 0.25 * feature_delta_norm
        + 0.10 * vote_balance
        + 0.05 * rarity
    )
    pure_hit_score = (
        0.40 * core_conf
        + 0.25 * final_prob
        + 0.20 * direction_alignment_score(record)
        + 0.10 * structural_consistency_score(record)
        - 0.05 * rarity
    )
    record["hard_case_score"] = round(hard_case_score, 6)
    record["pure_hit_score"] = round(pure_hit_score, 6)
    record["case_category"] = "pure_hit" if record["pure_hit_score"] >= record["hard_case_score"] else "hard_case"


def full_retrain_engine() -> None:
    """
    Var olan kayıtları normalize eder, modeli sıfırlar, her kayıt için yeniden
    tahmin alır ve varsa gerçek yön bilgisiyle modeli güncelleyip doğruluk alanını set eder.
    """
    engine = AdaptiveEngine()
    st.session_state.engine = engine

    new_records: List[Dict] = []
    trace: Dict[int, Dict] = {}

    for idx, rec in enumerate(st.session_state.records):
        rec = refresh_metrics(dict(rec))
        processed, meta = engine.predict_adapted(rec)
        label = processed.get("gercek_label")
        final_prob = float(processed.get("final_prob", 0.5) or 0.5)
        vote_balance = (2 * final_prob) - 1.0
        processed["vote_balance"] = vote_balance
        processed["confidence_score"] = processed.get("final_conf") or abs(vote_balance)
        processed["meta_weight_raw"] = engine.core_weight
        processed["meta_weight_teacher"] = engine.teacher_weight
        processed["meta_weight_memory"] = engine.memory_weight
        processed["meta_weight_micro"] = engine.micro_pattern_weight
        meta["vote_balance"] = vote_balance

        if label in ("aynı", "ters"):
            engine.learn_from_feedback(processed, label, meta)
            processed["dogruluk"] = "TRUE" if processed.get("model_pred") == label else "FALSE"
        else:
            processed["dogruluk"] = None

        processed = refresh_metrics(processed)
        new_records.append(processed)
        trace[idx] = meta

    st.session_state.records = new_records
    st.session_state.prediction_trace = trace
    # Grafikler için case_bank'i de doldur
    st.session_state.engine.case_bank_entries = new_records
    st.session_state.case_bank = new_records
    refresh_case_scores()


def refresh_case_scores() -> None:
    update_rarity_scores(st.session_state.records)
    for idx, rec in enumerate(st.session_state.records):
        meta = st.session_state.prediction_trace.get(idx, {})
        apply_case_scores(rec, meta or {})


def record_vector(record: Dict) -> np.ndarray:
    engine: AdaptiveEngine = st.session_state.engine
    return engine.vectorize(record, normalize=True)


def candidate_priority(entry: Dict) -> float:
    if entry["case_category"] == "pure_hit":
        return entry.get("pure_hit_score", 0.0)
    return entry.get("hard_case_score", 0.0)


def build_case_candidates(records: List[Dict]) -> List[Dict]:
    candidates: List[Dict] = []
    for rec in records:
        vector = record_vector(rec)
        category = rec.get("case_category") or (
            "pure_hit" if rec.get("pure_hit_score", 0.0) >= rec.get("hard_case_score", 0.0) else "hard_case"
        )
        candidate = {key: rec.get(key) for key in COLUMN_ORDER if key in rec}
        candidate.update(
            {
                "case_category": category,
                "vector": vector.tolist(),
                "class_key": class_key(rec),
            }
        )
        candidates.append(candidate)
    candidates.sort(key=lambda item: candidate_priority(item), reverse=True)
    return candidates


def cosine_sim_from_lists(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    va = np.array(a, dtype=float)
    vb = np.array(b, dtype=float)
    denom = (np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-9
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def is_redundant_candidate(candidate: Dict, existing: List[Dict]) -> bool:
    for entry in existing:
        if entry.get("class_key") != candidate.get("class_key"):
            continue
        sim = cosine_sim_from_lists(candidate.get("vector"), entry.get("vector"))
        if sim > 0.90:
            return True
    return False


def enforce_case_limits(entries: List[Dict]) -> List[Dict]:
    engine: Optional[AdaptiveEngine] = st.session_state.get("engine") if "engine" in st.session_state else None
    if engine:
        try:
            return engine.trim_case_bank(entries)
        except Exception:
            pass
    buckets: Dict[str, Dict[str, List[Dict]]] = {}
    for entry in entries:
        key = entry.get("class_key")
        buckets.setdefault(key, {"pure_hit": [], "hard_case": []})
        buckets[key][entry["case_category"]].append(entry)

    trimmed: List[Dict] = []
    for key, group in buckets.items():
        group["pure_hit"].sort(key=lambda item: item.get("pure_hit_score", 0.0), reverse=True)
        group["hard_case"].sort(key=lambda item: item.get("hard_case_score", 0.0), reverse=True)
        trimmed.extend(group["pure_hit"][:3])
        trimmed.extend(group["hard_case"][:5])

    if len(trimmed) <= CASE_BANK_LIMIT:
        return trimmed

    trimmed.sort(key=lambda item: candidate_priority(item), reverse=True)
    return trimmed[:CASE_BANK_LIMIT]


def update_case_bank(candidates: List[Dict]) -> None:
    current = st.session_state.case_bank.copy()
    for candidate in candidates:
        class_entries = [item for item in current if item.get("class_key") == candidate.get("class_key")]
        category_entries = [item for item in class_entries if item.get("case_category") == candidate.get("case_category")]
        limit = 3 if candidate["case_category"] == "pure_hit" else 5
        if len(category_entries) >= limit and len(class_entries) >= 5:
            continue
        if is_redundant_candidate(candidate, class_entries):
            continue
        current.append(candidate)
    st.session_state.case_bank = enforce_case_limits(current)
    try:
        st.session_state.engine.import_case_bank(st.session_state.case_bank)
    except Exception:
        pass


def trigger_batch_finalization(auto: bool = False) -> None:
    engine: AdaptiveEngine = st.session_state.engine
    records = st.session_state.records
    if not records:
        st.warning("Finalizasyon için kayıt bulunmuyor.")
        return

    df = pd.DataFrame(records)
    if "gercek_label" not in df.columns:
        st.warning("Batch finalize için tüm kayıtların gerçek yönü işaretlenmeli.")
        return
    if not df["gercek_label"].isin(["aynı", "ters"]).any():
        st.warning("Batch finalize edebilmek için en az bir gerçek yön girişi gerekli.")
        return

    def _accuracy(column: str) -> float:
        if column not in df.columns:
            return 0.0
        mask = df["gercek_label"].isin(["aynı", "ters"])
        if not mask.any():
            return 0.0
        return float((df.loc[mask, column] == df.loc[mask, "gercek_label"]).mean())

    core_acc = _accuracy("raw_core_pred")
    teacher_acc = _accuracy("teacher_pred")
    ensemble_acc = _accuracy("model_pred")
    memory_acc = float(engine.current_cta())
    batch_size = len(df)
    batch_id = int(st.session_state.get("current_batch_id", 1))
    vote_balance_mean = float(df["vote_balance"].mean()) if "vote_balance" in df.columns else 0.0
    hard_case_ratio = float((df.get("case_category") == "hard_case").mean()) if "case_category" in df.columns else 0.0
    pure_hit_ratio = float((df.get("case_category") == "pure_hit").mean()) if "case_category" in df.columns else 0.0

    engine.register_batch_result(
        batch_id=batch_id,
        core_acc=core_acc,
        teacher_acc=teacher_acc,
        ensemble_acc=ensemble_acc,
        memory_acc=memory_acc,
        batch_size=batch_size,
        hard_case_ratio=hard_case_ratio,
        pure_hit_ratio=pure_hit_ratio,
        vote_balance_mean=vote_balance_mean,
    )
    engine.update_micropattern_state(batch_id=batch_id)

    refresh_case_scores()
    batch_snapshot = [dict(rec) for rec in records]
    for idx, rec in enumerate(batch_snapshot):
        rec["batch_id"] = batch_id
        rec["case_index_in_batch"] = idx
    candidates = build_case_candidates(batch_snapshot)
    update_case_bank(candidates)
    teacher_state = engine.export_teacher_state()
    st.session_state.teacher_state_cache = teacher_state
    batch_report = {
        "batch_id": batch_id,
        "core_acc": core_acc,
        "teacher_acc": teacher_acc,
        "ensemble_acc": ensemble_acc,
        "memory_acc": memory_acc,
        "hard_case_ratio": hard_case_ratio,
        "pure_hit_ratio": pure_hit_ratio,
        "vote_balance_mean": vote_balance_mean,
    }
    try:
        engine.export_batch_artifacts(
            batch_report=batch_report,
            snapshot_cases=batch_snapshot,
            output_dir=Path(f"batch_{batch_id}"),
        )
    except Exception:
        pass
    # Zip tüm artefact'leri
    zip_bytes = None
    try:
        folder_path = Path(f"batch_{batch_id}")
        tmp_io = io.BytesIO()
        with zipfile.ZipFile(tmp_io, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in folder_path.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(folder_path))
        tmp_io.seek(0)
        zip_bytes = tmp_io.read()
    except Exception:
        zip_bytes = None
    st.session_state.batch_outputs = {
        "timestamp": datetime.utcnow().isoformat(),
        "batch": pd.DataFrame(batch_snapshot),
        "case_bank": pd.DataFrame(st.session_state.case_bank),
        "teacher_state": teacher_state,
        "batch_report": batch_report,
        "batch_zip_bytes": zip_bytes,
        "batch_zip_name": f"batch_{batch_id}.zip",
    }
    st.session_state.batch_finalized = True
    st.session_state.records = []
    st.session_state.prediction_trace = {}
    st.session_state.selected_index = 0
    st.session_state.edit_index = None
    st.session_state.current_batch_id = batch_id + 1
    if not auto:
        st.success(
            f"Batch #{batch_id} finalize edildi. Meta: {engine.meta_core.mode} • Micro: {engine.micropattern_core.get('mode')}"
        )


def start_new_batch() -> None:
    st.session_state.batch_finalized = False
    st.session_state.batch_outputs = None
    st.session_state.records = []
    st.session_state.prediction_trace = {}
    st.session_state.selected_index = 0
    st.session_state.edit_index = None


def ensure_state() -> None:
    if "records" not in st.session_state:
        st.session_state.records = []
    if "engine" not in st.session_state:
        st.session_state.engine = AdaptiveEngine()
    if "prediction_trace" not in st.session_state:
        st.session_state.prediction_trace = {}
    if "edit_index" not in st.session_state:
        st.session_state.edit_index = None
    if "selected_index" not in st.session_state:
        st.session_state.selected_index = 0
    if "last_upload_signature" not in st.session_state:
        st.session_state.last_upload_signature = None
    if "form_defaults" not in st.session_state:
        apply_form_values(default_form_values())
    if "form_values" not in st.session_state:
        st.session_state.form_values = {
            name: format_numeric_value(name, value) if name in NUMERIC_FIELDS else value
            for name, value in st.session_state.form_defaults.items()
        }
    if "case_bank" not in st.session_state:
        st.session_state.case_bank = []
    else:
        for entry in st.session_state.case_bank:
            if "class_key" not in entry:
                entry["class_key"] = class_key(entry)
    if "batch_outputs" not in st.session_state:
        st.session_state.batch_outputs = None
    if "batch_finalized" not in st.session_state:
        st.session_state.batch_finalized = False
    if "teacher_state_cache" not in st.session_state:
        st.session_state.teacher_state_cache = None
    if "pending_migration" not in st.session_state:
        st.session_state.pending_migration = True
    if "current_batch_id" not in st.session_state:
        st.session_state.current_batch_id = 1
    if st.session_state.pending_migration and st.session_state.records:
        st.session_state.records = [refresh_metrics(rec) for rec in st.session_state.records]
        full_retrain_engine()
        st.session_state.pending_migration = False


def render_input_form() -> Optional[Dict]:
    st.subheader("🧾 Veri Girişi (1-20. Adımlar)")
    if st.session_state.edit_index is not None:
        st.info(
            f"{st.session_state.edit_index}. satır düzenleniyor. Yeni kayıt açmak için 'Yeni kayıt oluştur' butonunu kullan."
        )

    if st.button("Yeni kayıt oluştur", type="secondary", key="reset_button_global"):
        reset_form_state()
        st.rerun()

    st.markdown("**1. Pivot tipi**")
    pivot = st.selectbox(
        "Pivot seç",
        options=PIVOT_OPTIONS,
        index=PIVOT_OPTIONS.index(st.session_state.form_values["pivot_type"]),
        label_visibility="collapsed",
    )
    st.session_state.form_values["pivot_type"] = pivot

    st.markdown("**2. Tip (1/2)**")
    tip = st.selectbox(
        "Tip seç",
        options=TIP_OPTIONS,
        index=TIP_OPTIONS.index(int(st.session_state.form_values["tip_manual"])),
        label_visibility="collapsed",
    )
    st.session_state.form_values["tip_manual"] = tip

    st.markdown("**3. Sol Y (fiyat değişimi)**")
    sol_y_input = st.text_input(
        "Sol Y",
        value=st.session_state.form_values["sol_y"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sol_y"] = sol_y_input
    sol_y = parse_numeric_value("sol_y", sol_y_input)

    st.markdown("**4. Sol X (çubuk sayısı)**")
    sol_x_input = st.text_input(
        "Sol X",
        value=st.session_state.form_values["sol_x"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sol_x"] = sol_x_input
    sol_x = parse_numeric_value("sol_x", sol_x_input)
    sol_norm_slope = normalized_slope(sol_y, sol_x)
    st.caption(f"• Sol norm slope: `{sol_norm_slope:.4f}`")

    st.markdown("**5. Sol POC hacim**")
    sol_poc_input = st.text_input(
        "Sol POC",
        value=st.session_state.form_values["sol_poc"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sol_poc"] = sol_poc_input
    sol_poc = parse_numeric_value("sol_poc", sol_poc_input)

    st.markdown("**6. Sol Toplam hacim**")
    sol_total_input = st.text_input(
        "Sol Toplam",
        value=st.session_state.form_values["sol_total"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sol_total"] = sol_total_input
    sol_total = parse_numeric_value("sol_total", sol_total_input)
    sol_intensity = safe_div(sol_poc, sol_total)
    st.caption(f"• Sol intensity: `{sol_intensity:.4f}`")

    st.markdown("**7. Sağ Y (fiyat değişimi)**")
    sag_y_input = st.text_input(
        "Sağ Y",
        value=st.session_state.form_values["sag_y"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sag_y"] = sag_y_input
    sag_y = parse_numeric_value("sag_y", sag_y_input)

    st.markdown("**8. Sağ X (çubuk sayısı)**")
    sag_x_input = st.text_input(
        "Sağ X",
        value=st.session_state.form_values["sag_x"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sag_x"] = sag_x_input
    sag_x = parse_numeric_value("sag_x", sag_x_input)
    sag_norm_slope = normalized_slope(sag_y, sag_x)
    st.caption(f"• Sağ norm slope: `{sag_norm_slope:.4f}`")

    st.markdown("**9. Sağ POC hacim**")
    sag_poc_input = st.text_input(
        "Sağ POC",
        value=st.session_state.form_values["sag_poc"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sag_poc"] = sag_poc_input
    sag_poc = parse_numeric_value("sag_poc", sag_poc_input)

    st.markdown("**10. Sağ Toplam hacim**")
    sag_total_input = st.text_input(
        "Sağ Toplam",
        value=st.session_state.form_values["sag_total"],
        label_visibility="collapsed",
    )
    st.session_state.form_values["sag_total"] = sag_total_input
    sag_total = parse_numeric_value("sag_total", sag_total_input)
    sag_intensity = safe_div(sag_poc, sag_total)
    st.caption(f"• Sağ intensity: `{sag_intensity:.4f}`")

    st.markdown("**11. POC mesafesi (güçlü kola göre)**")
    current_poc_label = st.session_state.form_values.get("poc_distance_label", "yakın")
    poc_label = st.selectbox(
        "POC mesafesi",
        options=["yakın", "uzak"],
        index=["yakın", "uzak"].index(current_poc_label) if current_poc_label in ("yakın", "uzak") else 0,
        label_visibility="collapsed",
        key="poc_distance_label_select",
    )
    st.session_state.form_values["poc_distance_label"] = poc_label

    preview_payload = {
        "pivot_type": pivot,
        "tip_manual": int(tip),
        "sol_y": float(sol_y),
        "sol_x": float(sol_x),
        "sol_poc": float(sol_poc),
        "sol_total": float(sol_total),
        "sag_y": float(sag_y),
        "sag_x": float(sag_x),
        "sag_poc": float(sag_poc),
        "sag_total": float(sag_total),
        "poc_distance_label": poc_label,
    }
    derived_preview = compute_metrics(preview_payload)

    st.markdown("**12. Normalize Otomatik Hesaplamalar**")
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(f"- Sol norm slope: `{derived_preview['norm_slope_sol']:.4f}`")
    with col_right:
        st.markdown(f"- Sağ norm slope: `{derived_preview['norm_slope_sag']:.4f}`")
    st.markdown(
        f"- Sol intensity: `{derived_preview['intensity_sol']:.4f}` · Sol norm strength `{derived_preview['norm_strength_sol']:.4f}`"
    )
    st.markdown(
        f"- Sağ intensity: `{derived_preview['intensity_sag']:.4f}` · Sağ norm strength `{derived_preview['norm_strength_sag']:.4f}`"
    )
    st.markdown(
        "_Bu değerler modele giden NORMALİZE PTS ÖZET FEATURE’LARIDIR. Ham fiyat değil, Phoenix geometrisinin özüdür._"
    )

    st.markdown("### Güçlü Kol & Tip Bilgisi")
    direction_html = (
        "<div style='font-size:20px;font-weight:600;'>"
        "Güçlü kol: <span style='background-color:#14532d;color:#fff;padding:2px 8px;border-radius:6px;'>"
        f"{derived_preview['strong_arm']}</span>"
        " · Güç farkı <span style='background-color:#14532d;color:#fff;padding:2px 8px;border-radius:6px;'>"
        f"{derived_preview['strength_diff']:.4f}</span>"
        " · Yön <span style='background-color:#14532d;color:#fff;padding:2px 8px;border-radius:6px;'>"
        f"{derived_preview['strong_direction']}</span>"
        "</div>"
    )
    st.markdown(direction_html, unsafe_allow_html=True)
    st.caption(f"Tip kuralı: Tip-{derived_preview['pivot_tip']} (manuel seçim: Tip-{tip})")
    st.caption(
        f"POC mesafe önerisi (hesaplanan): {derived_preview['poc_distance_label']} "
        f"(bayrak {derived_preview['poc_distance']})"
    )
    if derived_preview["pivot_tip"] != int(tip):
        st.warning("Tip seçimi otomatik kural ile uyuşmuyor. Devam etmeden önce kontrol et.")

    submit_label = (
        "Kaydı Güncelle" if st.session_state.edit_index is not None else "Hesapla ve Kaydet"
    )
    submitted = st.button(
        submit_label, type="primary", use_container_width=True, key="submit_record_button"
    )

    if not submitted:
        return None

    preview_input = FormInput(
        pivot_type=pivot,
        tip_manual=int(tip),
        sol_y=float(sol_y),
        sol_x=float(sol_x),
        sol_poc=float(sol_poc),
        sol_total=float(sol_total),
        sag_y=float(sag_y),
        sag_x=float(sag_x),
        sag_poc=float(sag_poc),
        sag_total=float(sag_total),
        poc_distance_label=poc_label,
    )
    record = preview_input.to_dict()
    record["poc_distance_label"] = poc_label
    record.update(derived_preview)
    if st.session_state.edit_index is None:
        record["timestamp"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        record["gercek_label"] = None
    else:
        existing = st.session_state.records[st.session_state.edit_index]
        record["timestamp"] = existing["timestamp"]
        record["gercek_label"] = existing.get("gercek_label")
    record["dogruluk"] = None
    record["model_pred"] = None
    record["model_prob"] = None
    return record


def store_record(record: Dict) -> None:
    engine: AdaptiveEngine = st.session_state.engine
    was_edit = st.session_state.edit_index is not None
    if not was_edit and len(st.session_state.records) >= BATCH_LIMIT:
        st.warning(
            f"Batch limiti {BATCH_LIMIT} kayıt. Yeni kayıt eklemeden önce batch'i finalize edip yeni batch başlatmalısın."
        )
        return
    record = refresh_metrics(record)
    processed_record, meta = engine.predict_adapted(record)
    processed_record["dogruluk"] = processed_record.get("dogruluk")
    final_prob = float(processed_record.get("final_prob", 0.5) or 0.5)
    vote_balance = (2 * final_prob) - 1.0
    processed_record["vote_balance"] = vote_balance
    processed_record["confidence_score"] = processed_record.get("final_conf") or abs(vote_balance)
    processed_record["meta_weight_raw"] = engine.core_weight
    processed_record["meta_weight_teacher"] = engine.teacher_weight
    processed_record["meta_weight_memory"] = engine.memory_weight
    processed_record["meta_weight_micro"] = engine.micro_pattern_weight
    processed_record["core_mode"] = processed_record.get("core_mode") or engine.meta_core.mode
    processed_record["micro_mode"] = processed_record.get("micro_mode") or engine.micropattern_core.get("mode", "sandbox")
    meta["vote_balance"] = vote_balance
    processed_record = refresh_metrics(processed_record)

    if not was_edit:
        idx = len(st.session_state.records)
        st.session_state.records.append(processed_record)
    else:
        idx = st.session_state.edit_index
        st.session_state.records[idx] = processed_record
        st.session_state.edit_index = None

    processed_record["batch_id"] = st.session_state.get("current_batch_id", 1)
    processed_record["case_index_in_batch"] = idx
    st.session_state.records[idx] = processed_record
    st.session_state.prediction_trace[idx] = meta
    if was_edit:
        full_retrain_engine()
    else:
        refresh_case_scores()
    st.session_state.selected_index = idx
    reset_form_state()


def reprocess_all_records(reset_engine: bool = False, replay_feedback: bool = False) -> None:
    if reset_engine:
        st.session_state.engine = AdaptiveEngine()
    full_retrain_engine()


def load_record_into_form(idx: int) -> None:
    record = st.session_state.records[idx]
    values = {}
    defaults = default_form_values()
    for field in FORM_FIELD_NAMES:
        raw_value = record.get(field, defaults.get(field))
        if field in NUMERIC_FIELDS:
            try:
                num_val = float(raw_value)
            except (TypeError, ValueError):
                num_val = float(defaults.get(field, 0.0))
            values[field] = format_numeric_value(field, num_val)
        else:
            values[field] = raw_value
    apply_form_values(values)
    st.session_state.edit_index = idx
    st.session_state.selected_index = idx
    st.rerun()


def delete_record(idx: int) -> None:
    if 0 <= idx < len(st.session_state.records):
        st.session_state.records.pop(idx)
        full_retrain_engine()
        st.session_state.selected_index = min(idx, len(st.session_state.records) - 1) if st.session_state.records else 0
        reset_form_state()
        st.rerun()


def import_records_from_csv(file_buffer, show_message: bool = True) -> None:
    try:
        df = pd.read_csv(file_buffer)
    except Exception as exc:
        st.error(f"CSV okunamadı: {exc}")
        return

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    legacy_missing = [col for col in LEGACY_REQUIRED_COLUMNS if col not in df.columns]

    if legacy_missing:
        normalized_records: List[Dict] = []
        for _, row in df.iterrows():
            record = row.to_dict()
            if "pivot_type" not in record and "pivot" in record:
                record["pivot_type"] = record.get("pivot")
            if "tip_manual" not in record and "tip" in record:
                record["tip_manual"] = record.get("tip")
            if "poc_distance_label" not in record and "poc_distance" in record:
                record["poc_distance_label"] = "yakın" if int(record.get("poc_distance", 0)) == 1 else "uzak"
            if "timestamp" not in record:
                record["timestamp"] = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            normalized_records.append(refresh_metrics(record))

        st.session_state.records = normalized_records
        st.session_state.prediction_trace = {}
        st.session_state.engine = AdaptiveEngine()
        full_retrain_engine()
        st.session_state.selected_index = len(normalized_records) - 1 if normalized_records else 0
        reset_form_state()
        if show_message:
            st.success(
                "Eski format CSV içe aktarıldı. Tüm feature’lar normalize edildi ve model baştan eğitildi."
            )
        st.rerun()
        return

    for col in COLUMN_ORDER:
        if col not in df.columns:
            df[col] = DEFAULT_COLUMN_VALUES.get(col)
    df = df[COLUMN_ORDER]
    records = df.to_dict(orient="records")
    records = [refresh_metrics(record) for record in records]
    st.session_state.records = records
    st.session_state.prediction_trace = {}
    st.session_state.engine = AdaptiveEngine()
    full_retrain_engine()
    st.session_state.selected_index = len(records) - 1 if records else 0
    reset_form_state()
    if show_message:
        st.success(
            "Yeni format CSV yüklendi. Öğrenmeye kaldığın yerden devam etmek için case_bank/teacher_state dosyalarını da yükleyebilirsin."
        )


def process_uploaded_csv(uploaded_file) -> None:
    content = uploaded_file.getvalue()
    signature = f"{uploaded_file.name}-{hashlib.md5(content).hexdigest()}"
    if st.session_state.last_upload_signature == signature:
        return
    st.session_state.last_upload_signature = signature
    import_records_from_csv(io.BytesIO(content))


def render_records_table() -> None:
    st.subheader("📊 Kayıt Tablosu")
    df = pd.DataFrame(st.session_state.records) if st.session_state.records else pd.DataFrame()
    display_columns = COLUMN_ORDER
    if df.empty:
        st.info("Henüz veri kaydedilmedi.")
    else:
        display_columns = [col for col in COLUMN_ORDER if col in df.columns]
        st.dataframe(df[display_columns], height=360, width="stretch")
        st.caption(f"Yeni normalizasyon alanları ve tahmin metrikleri tabloya dahil edildi • Batch limiti {BATCH_LIMIT} kayıt.")
        max_idx = len(df) - 1
        current_idx = st.session_state.selected_index
        if current_idx > max_idx:
            current_idx = max_idx if max_idx >= 0 else 0
            st.session_state.selected_index = current_idx
        idx = st.number_input(
            "Satır (index) seç",
            min_value=0,
            max_value=max_idx,
            value=current_idx,
            step=1,
            key="selected_index_input",
        )
        st.session_state.selected_index = int(idx)
        options = ["aynı", "ters"]
        current = df.at[idx, "gercek_label"] if "gercek_label" in df.columns else None
        default_index = options.index(current) if current in options else 0
        gercek_label = st.selectbox(
            "Gerçek yön (güçlü kola göre)",
            options=options,
            index=default_index,
            key=f"true_label_select_{idx}",
        )

        if st.button("Gerçek yönü kaydet"):
            update_record_with_truth(int(idx), gercek_label)
            st.success("Kayıt güncellendi.")

        action_cols = st.columns(2)
        with action_cols[0]:
            if st.button("Formu doldur (seçili satır)", use_container_width=True):
                load_record_into_form(int(idx))
        with action_cols[1]:
            if st.button("Seçili satırı sil", use_container_width=True, type="primary"):
                delete_record(int(idx))

        with st.expander("Satır bazlı işlem butonları", expanded=False):
            for row_idx in range(len(df)):
                cols = st.columns([3, 1, 1])
                cols[0].markdown(f"**#{row_idx}** · Pivot: {df.at[row_idx, 'pivot_type']} · Tip: {df.at[row_idx, 'pivot_tip']}")
                if cols[1].button("EDIT ROW", key=f"edit_row_{row_idx}"):
                    load_record_into_form(row_idx)
                if cols[2].button("DELETE ROW", key=f"delete_row_{row_idx}", type="primary"):
                    delete_record(row_idx)
                    st.stop()

    st.download_button(
        "CSV olarak indir",
        data=(df[display_columns] if not df.empty else df).to_csv(index=False).encode("utf-8"),
        file_name="phoenix_records.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "CSV'den kayıt yükle", type="csv", accept_multiple_files=False, key="csv_uploader"
    )

    if uploaded_file is not None:
        with st.spinner("CSV yükleniyor ve model yeniden başlatılıyor..."):
            process_uploaded_csv(uploaded_file)

    btn_col1, btn_col2 = st.columns(2)
    record_count = len(st.session_state.records)
    finalize_disabled = record_count < BATCH_LIMIT or st.session_state.batch_finalized
    with btn_col1:
        finalize_label = f"Batch Finalize ({record_count}/{BATCH_LIMIT})"
        if st.button(finalize_label, disabled=finalize_disabled):
            trigger_batch_finalization(auto=False)
        if record_count < BATCH_LIMIT:
            st.caption(f"Finalize için {BATCH_LIMIT - record_count} kayıt daha gerekli.")
        elif st.session_state.batch_finalized:
            st.caption("Batch finalize edildi. Yeni batch başlatabilirsin.")
    with btn_col2:
        if st.button("Yeni Batch Başlat", disabled=not st.session_state.batch_finalized):
            start_new_batch()
            st.experimental_rerun()

    if st.session_state.batch_finalized and st.session_state.batch_outputs:
        render_batch_controls()


def render_batch_controls() -> None:
    outputs = st.session_state.batch_outputs
    if not outputs:
        return
    st.subheader("📦 Batch Finalizasyonu")
    zip_bytes = outputs.get("batch_zip_bytes")
    zip_name = outputs.get("batch_zip_name", "batch_artifacts.zip")
    if zip_bytes:
        st.download_button(
            "Download batch folder (.zip)",
            data=zip_bytes,
            file_name=zip_name,
            mime="application/zip",
        )
    if st.button("Start new batch", type="primary"):
        start_new_batch()
        st.experimental_rerun()

    uploaded_batch_zip = st.file_uploader("Batch klasörü (.zip) içe aktar", type="zip")
    if uploaded_batch_zip:
        import_batch_zip(uploaded_batch_zip)


def import_case_bank_from_csv(uploaded_file) -> None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"case_bank CSV okunamadı: {exc}")
        return
    raw_entries = df.to_dict(orient="records")
    engine: AdaptiveEngine = st.session_state.engine

    entries = []
    for entry in raw_entries:
        # class_key ekle
        entry["class_key"] = class_key(entry)
        # Varlık: y_true / label fallback
        if "y_true" not in entry:
            for k in ["gercek_label", "gercek_yon", "true_label", "label"]:
                if k in entry:
                    entry["y_true"] = entry[k]
                    break
        # Tahmin/özellikleri zenginleştir (sadece inference, öğrenme yok)
        try:
            processed, meta = engine.predict_adapted(entry)
            entry.update(processed)
            # ensemble tahmini alanı
            entry.setdefault("ensemble_pred", processed.get("model_pred"))
            entry.setdefault("final_pred", processed.get("model_pred"))
            entry.setdefault("core_pred", processed.get("raw_core_pred"))
            entry.setdefault("teacher_pred", processed.get("teacher_pred"))
        except Exception:
            # Herhangi bir hata olursa orijinal kaydı bırak
            pass
        entries.append(entry)

    st.session_state.case_bank = entries
    engine.import_case_bank(entries)
    st.success("Case bank başarıyla içe aktarıldı.")


def import_teacher_state_from_json(uploaded_file) -> None:
    try:
        data = uploaded_file.getvalue().decode("utf-8")
        state = json.loads(data)
    except Exception as exc:
        st.error(f"teacher_state JSON okunamadı: {exc}")
        return
    engine: AdaptiveEngine = st.session_state.engine
    engine.import_teacher_state(state)
    st.session_state.teacher_state_cache = state
    st.success("Teacher state başarıyla içe aktarıldı.")


def import_batch_zip(uploaded_file) -> None:
    try:
        tmp_dir = tempfile.mkdtemp(prefix="batch_import_")
        with zipfile.ZipFile(uploaded_file) as zf:
            zf.extractall(tmp_dir)
        engine: AdaptiveEngine = st.session_state.engine
        load_batch_folder(engine, Path(tmp_dir))
        # Batch numarasını içe aktarılan içerikten otomatik devam ettir
        next_batch_id = int(st.session_state.get("current_batch_id", 1))
        ids = []
        try:
            hist = getattr(engine.meta_core, "batch_history", []) or []
            ids = [
                int(entry.get("batch_id", 0))
                for entry in hist
                if isinstance(entry, dict) and entry.get("batch_id") is not None
            ]
        except Exception:
            ids = []
        if ids:
            next_batch_id = max(next_batch_id, max(ids) + 1)
        elif hasattr(uploaded_file, "name"):
            name = (uploaded_file.name or "").replace("-", "_")
            for token in reversed(name.split("_")):
                if token.isdigit():
                    next_batch_id = max(next_batch_id, int(token) + 1)
                    break
        st.session_state.current_batch_id = next_batch_id
        engine._current_batch_id = next_batch_id
        # case_bank ve teacher_state'ı cache'e al
        case_path = Path(tmp_dir) / "case_bank.csv"
        teacher_path = Path(tmp_dir) / "teacher_state.json"
        if case_path.exists():
            df = pd.read_csv(case_path)
            st.session_state.case_bank = df.to_dict(orient="records")
        if teacher_path.exists():
            with teacher_path.open("r", encoding="utf-8") as handle:
                st.session_state.teacher_state_cache = json.load(handle)
        st.success("Batch klasörü başarıyla içe aktarıldı.")
    except Exception as exc:
        st.error(f"Batch zip içe aktarımı başarısız: {exc}")


def update_record_with_truth(idx: int, label: str) -> None:
    engine: AdaptiveEngine = st.session_state.engine
    record = st.session_state.records[idx]
    record = refresh_metrics(record)
    record["gercek_label"] = label
    meta = st.session_state.prediction_trace.get(idx)
    if meta is None:
        processed, meta = engine.predict_adapted(record)
        record.update(
            {
                "model_pred": processed["model_pred"],
                "model_prob": processed["model_prob"],
                "raw_core_pred": processed.get("raw_core_pred"),
            }
        )
    meta["true_label"] = label
    engine.learn_from_feedback(record, label, meta)
    record["dogruluk"] = "TRUE" if record["model_pred"] == label else "FALSE"
    st.session_state.records[idx] = record
    st.session_state.prediction_trace[idx] = meta
    st.session_state.selected_index = idx
    refresh_case_scores()
    st.rerun()


def render_memory_preview() -> None:
    engine: AdaptiveEngine = st.session_state.engine
    st.subheader("🧠 Hafıza Özeti")
    col1, col2, col3 = st.columns(3)
    col1.metric("Success", len(engine.memory.successes))
    col2.metric("Corrections", len(engine.memory.corrections))
    col3.metric("Failures", len(engine.memory.failures))
    with st.expander("Son başarılar"):
        st.write(engine.memory.successes[-5:])
    with st.expander("Son düzeltmeler"):
        st.write(engine.memory.corrections[-5:])
    with st.expander("Son hatalar"):
        st.write(engine.memory.failures[-5:])


def render_adaptive_insights() -> None:
    engine: AdaptiveEngine = st.session_state.engine
    trace = st.session_state.prediction_trace
    records = st.session_state.records

    st.subheader("🔄 Adaptif Takip")

    headline_cols = st.columns(4)
    headline_cols[0].metric("CTA", f"{engine.current_cta() * 100:.1f}%")
    headline_cols[1].metric("Teacher weight", f"{engine.teacher_weight:.2f}")
    headline_cols[2].metric("Case bank", len(st.session_state.case_bank))
    headline_cols[3].metric("Batch", "Finalized" if st.session_state.batch_finalized else "Aktif")

    meta_mode = engine.meta_core.mode
    micro_mode = engine.micropattern_core.get("mode", "sandbox")
    last_meta_q = engine._last_meta_quality_score
    sub_cols = st.columns(3)
    sub_cols[0].metric("Meta-core mode", meta_mode)
    sub_cols[1].metric("Micropattern mode", micro_mode)
    sub_cols[2].metric(
        "Meta kalite (son 5 batch)",
        f"{(last_meta_q * 100):.1f}%" if last_meta_q is not None else "—",
    )

    core_success = len(engine.memory.successes)
    adaptation_success = len(engine.memory.corrections)
    adaptation_fail = len(engine.memory.failures)

    col1, col2, col3 = st.columns(3)
    col1.metric("Çekirdek + Adapted doğru", core_success)
    col2.metric("Adaptif düzeltme başarılı", adaptation_success)
    col3.metric("Adaptif düzeltme hatalı", adaptation_fail)

    if not trace:
        st.info("Henüz adaptif kayıt bulunmuyor.")
        return

    last_indices = sorted(trace.keys())[-5:]
    rows: List[Dict] = []
    for idx in last_indices:
        meta_row = trace.get(idx, {})
        record = records[idx] if idx < len(records) else {}
        rows.append(
            {
                "Index": idx,
                "Core": meta_row.get("raw_core_pred", "—"),
                "Teacher": meta_row.get("teacher_pred", "—"),
                "Adaptif": meta_row.get("adapted_pred", "—"),
                "Güven": round(meta_row.get("adapted_prob", 0.0), 3),
                "Gerçek": record.get("gercek_label", "—"),
                "Sonuç": record.get("dogruluk", "—"),
            }
        )

    st.table(pd.DataFrame(rows))

    if records:
        with st.expander("Tahmin izleri ve feature delta", expanded=False):
            idx_detail = st.number_input(
                "Detay görmek için satır index’i seç", 0, len(records) - 1, st.session_state.selected_index
            )
            meta_detail = trace.get(idx_detail)
            if not meta_detail:
                processed, meta_detail = engine.predict_adapted(records[idx_detail])
                st.session_state.prediction_trace[idx_detail] = meta_detail
            feature_delta = engine.compute_feature_delta()
            col_a, col_b = st.columns(2)
            with col_a:
                st.write("Tahmin izleri", meta_detail or {})
            if feature_delta is not None:
                with col_b:
                    delta_df = pd.DataFrame(
                        {
                            "Özellik": FEATURE_VECTOR_NAMES[: len(feature_delta)],
                            "Teacher-Core Δ": feature_delta[: len(feature_delta)],
                        }
                    )
                    st.write("Feature delta (teacher - core)", delta_df)


def render_diagnostic_plots() -> None:
    st.subheader("📊 Diagnostik Grafikler")
    engine: AdaptiveEngine = st.session_state.engine
    records = st.session_state.records
    trace = st.session_state.prediction_trace

    labeled = [(idx, rec) for idx, rec in enumerate(records) if rec.get("gercek_label") in ("aynı", "ters")]
    if len(labeled) < 3:
        st.info("Diagnostik grafikler için en az 3 etiketli kayda ihtiyaç var.")
        return

    def accuracy_value(pred: Optional[str], true: str) -> float:
        if pred in ("aynı", "ters"):
            return 1.0 if pred == true else 0.0
        return np.nan

    with st.expander("1️⃣ Adaptive Accuracy (Çekirdek + Teacher + Memory toplam performans)", expanded=True):
        acc_rows = []
        for idx, rec in labeled:
            true = rec.get("gercek_label")
            meta = trace.get(idx, {})
            raw_pred = meta.get("raw_core_pred", rec.get("raw_core_pred"))
            adapted_pred = rec.get("model_pred")
            teacher_pred = meta.get("teacher_pred")
            acc_rows.append(
                {
                    "index": idx,
                    "core": accuracy_value(raw_pred, true),
                    "adaptif": accuracy_value(adapted_pred, true),
                    "teacher": accuracy_value(teacher_pred, true),
                }
            )

        df_acc = pd.DataFrame(acc_rows)
        df_acc_cum = df_acc.expanding().mean()
        df_acc_cum["index"] = df_acc["index"]
        df_acc_melt = df_acc_cum.melt(id_vars="index", value_vars=["core", "adaptif", "teacher"], var_name="model", value_name="accuracy")
        chart = (
            alt.Chart(df_acc_melt)
            .mark_line()
            .encode(
                x="index:Q",
                y=alt.Y("accuracy:Q", title="Kümülatif doğruluk"),
                color="model:N",
                tooltip=["index", "model", "accuracy"],
            )
        )
        st.altair_chart(chart.properties(height=260), use_container_width=True)
        st.markdown(
            "- **Core**: Sadece çekirdek modelin doğruluğu\n"
            "- **Teacher**: Öğretmen modelin doğruluğu\n"
            "- **Adaptif**: Üçlü sistemin (core + teacher + memory) final kararı\n\n"
            "Adaptif çizginin diğerlerini yukarıdan takip etmesi, meta-PTS aklının işe yaradığını gösterir."
        )

    with st.expander("2️⃣ Teacher-Core Drift (özellik ağırlıklarındaki fark)", expanded=False):
        delta_rows = []
        for idx, _ in labeled:
            meta = trace.get(idx, {})
            feature_delta_norm = meta.get("feature_delta_norm")
            if feature_delta_norm is None:
                continue
            delta_rows.append({"index": idx, "delta_norm": float(feature_delta_norm)})
        if delta_rows:
            df_delta = pd.DataFrame(delta_rows)
            chart = (
                alt.Chart(df_delta)
                .mark_line()
                .encode(
                    x="index:Q",
                    y=alt.Y("delta_norm:Q", title="Δ norm (teacher - core)"),
                    tooltip=["index", "delta_norm"],
                )
            )
            st.altair_chart(chart.properties(height=220), use_container_width=True)
            st.markdown(
                "Bu grafik teacher ile core modelin feature ağırlıkları arasındaki farkın büyüklüğünü gösterir.\n\n"
                "- **Yüksek delta**: Teacher ile core farklı şeyler söylüyor → adaptasyon agresif.\n"
                "- **Düşen delta**: Çekirdek teacher’a yaklaşıyor → sistem stabil hale geliyor."
            )
        else:
            st.info("Teacher-Core delta metriklerini hesaplamak için kayıt bulunamadı.")

    with st.expander("3️⃣ Feature Delta Heatmap (hangi feature kayıyor?)", expanded=False):
        heat_entries = []
        heat_indices = []
        for idx, _ in labeled[-20:]:
            meta = trace.get(idx, {})
            feature_delta = meta.get("feature_delta")
            if feature_delta:
                arr = np.array(feature_delta, dtype=float)
                heat_entries.append(arr[: len(FEATURE_VECTOR_NAMES)])
                heat_indices.append(idx)

        if len(heat_entries) >= 3:
            df_heat = pd.DataFrame(heat_entries, index=heat_indices, columns=FEATURE_VECTOR_NAMES[: len(heat_entries[0])])
            df_heat_reset = df_heat.reset_index().melt(id_vars="index", var_name="feature", value_name="delta")
            heat_chart = (
                alt.Chart(df_heat_reset)
                .mark_rect()
                .encode(
                    x="index:O",
                    y="feature:O",
                    color="delta:Q",
                    tooltip=["index", "feature", "delta"],
                )
            )
            st.altair_chart(heat_chart.properties(height=260), use_container_width=True)
            st.markdown(
                "Isı haritası, teacher-core farkının **hangi feature’larda yoğunlaştığını** gösterir.\n\n"
                "Örneğin:\n"
                "- `strength_diff` koyu alan → sistem güç farkını yeniden kalibre ediyor demektir.\n"
                "- `poc_distance` koyu alan → yakın/uzak bilgisinin önemini yeniden tartıyor demektir."
            )
        else:
            st.info("Heatmap için yeterli feature_delta kaydı bulunamadı.")

    with st.expander("4️⃣ Pattern Cluster Map (senaryo kümelenmesi)", expanded=False):
        if len(records) < 5:
            st.info("Pattern cluster grafiği için en az 5 kayıt gerekli.")
        else:
            vectors = []
            labels = []
            adapted_ok = []
            for rec in records:
                try:
                    vec = engine.vectorize(rec)
                except Exception:
                    refreshed = refresh_metrics(rec.copy())
                    vec = engine.vectorize(refreshed)
                vectors.append(vec)
                label = rec.get("gercek_label")
                labels.append(label if label else "bilinmiyor")
                if label in ("aynı", "ters"):
                    adapted_ok.append(str(rec.get("model_pred") == label))
                else:
                    adapted_ok.append("bilinmiyor")

            X = np.vstack(vectors)
            try:
                X_2d = PCA(n_components=2, random_state=42).fit_transform(X)
                df_cluster = pd.DataFrame(
                    {
                        "pc1": X_2d[:, 0],
                        "pc2": X_2d[:, 1],
                        "true_label": labels,
                        "adapted_ok": adapted_ok,
                    }
                )
                cluster_chart = (
                    alt.Chart(df_cluster)
                    .mark_circle(size=70)
                    .encode(
                        x="pc1",
                        y="pc2",
                        color="true_label:N",
                        shape="adapted_ok:N",
                        tooltip=["true_label", "adapted_ok"],
                    )
                )
                st.altair_chart(cluster_chart.properties(height=260), use_container_width=True)
                st.markdown(
                    "Bu grafik, feature uzayındaki senaryoları 2D’ye indirip kümelenmeyi gösterir.\n\n"
                    "- Aynı bölgede toplanan noktalar benzer PTS geometrilerine sahip.\n"
                    "- Renk = gerçek yön (aynı/ters), şekil = adaptif model doğru mu.\n"
                    "Problemli kümeleri buradan seçip case_bank’e bilinçli şekilde ekleyebilirsin."
                )
            except Exception:
                st.warning("PCA grafiği oluşturulurken bir hata oluştu.")

    with st.expander("5️⃣ Meta & Micropattern Zaman Çizgisi", expanded=False):
        metrics = engine.meta_core.batch_metrics_history
        if metrics:
            df_m = pd.DataFrame(metrics)
            mode_map = {"sandbox": 0, "shadow": 1, "active": 2}
            df_m["meta_mode_code"] = [mode_map.get(engine.meta_core.mode, 0)] * len(df_m)
            fig_cols = st.columns(2)
            with fig_cols[0]:
                chart_acc = (
                    alt.Chart(df_m)
                    .mark_line()
                    .encode(
                        x=alt.X("batch_id:Q", title="Batch"),
                        y=alt.Y("ensemble_acc:Q", title="Ensemble Acc"),
                        color=alt.value("#2563EB"),
                        tooltip=list(df_m.columns),
                    )
                )
                st.altair_chart(chart_acc.properties(height=220), use_container_width=True)
            with fig_cols[1]:
                df_mode = pd.DataFrame(
                    {
                        "batch_id": df_m["batch_id"],
                        "meta_mode_code": [
                            mode_map.get(getattr(m, "mode", m.get("mode", "sandbox")), 0)
                            if hasattr(m, "mode") or isinstance(m, dict)
                            else mode_map.get(engine.meta_core.mode, 0)
                            for m in engine.meta_core.batch_history
                        ],
                        "vote_balance_mean": df_m.get("vote_balance_mean", pd.Series(dtype=float)),
                    }
                )
                chart_mode = (
                    alt.Chart(df_mode)
                    .mark_line(step="post", color="#F59E0B")
                    .encode(
                        x="batch_id:Q",
                        y=alt.Y("meta_mode_code:Q", title="Meta Mode (0=sandbox,1=shadow,2=active)"),
                        tooltip=["batch_id", "meta_mode_code"],
                    )
                )
                st.altair_chart(chart_mode.properties(height=220), use_container_width=True)
            st.markdown(
                "- **Ensemble Acc** trendi meta çekirdeğin güvenilirliğini gösterir.\n"
                "- **Meta Mode** çizgisi sandbox→shadow→active terfilerini takip eder; düşüş rollback’i gösterir.\n"
                "- **Vote balance** değeri çizimde tooltips içinde yer alır ve çekirdekler arası kavga/uyumu özetler."
            )
        else:
            st.info("Meta-core batch metrikleri henüz oluşmadı.")


def render_persistence_controls() -> None:
    st.markdown("---")
    st.subheader("🔁 Batch Transfer / İçe Aktar")
    st.caption("Finalize ettiğin batch klasörünü (.zip) tek seferde içe aktar.")
    uploaded_batch_zip = st.file_uploader("Batch klasörü (.zip) içe aktar", type="zip", key="batch_zip_importer")
    if uploaded_batch_zip is not None:
        import_batch_zip(uploaded_batch_zip)


def render_graph_center() -> None:
    st.subheader("🛰️ Grafik Merkezi")

    if not GRAPH_REGISTRY:
        msg = "Grafik kayıt defteri yüklenemedi."
        if _graph_registry_error:
            msg += f" (hata: {_graph_registry_error})"
        st.info(msg)
        return

    # Grafikler engine.case_bank_entries üzerinden okuyor; boşsa session’daki case_bank’i yansıt.
    engine: AdaptiveEngine = st.session_state.engine
    if not getattr(engine, "case_bank_entries", None) and st.session_state.get("case_bank"):
        engine.case_bank_entries = st.session_state.case_bank

    if "selected_graph_option" not in st.session_state:
        st.session_state.selected_graph_option = GRAPH_CENTER_OPTIONS[0]

    st.markdown("Aşağıdaki kartlardan birini seçerek ilgili grafiği detaylı görebilirsin:")
    cols = st.columns(3)
    for i, option in enumerate(GRAPH_CENTER_OPTIONS):
        col = cols[i % 3]
        with col:
            st.markdown(f"**{option}**")
            st.caption(GRAPH_SHORT_DESCRIPTIONS.get(option, ""))
            if st.button("Göster", key=f"graph_btn_{i}"):
                st.session_state.selected_graph_option = option

    st.markdown("---")
    option = st.session_state.selected_graph_option
    st.markdown(f"### 📈 Seçili Grafik: `{option}`")

    fn = GRAPH_REGISTRY.get(option)
    if fn is None:
        st.info("Grafik tanımlı değil.")
        return
    try:
        fig = fn(st.session_state.engine)
        st.pyplot(fig)
    except Exception as e:
        st.error(f"{option} çizilemedi: {e}")

    st.caption("Not: Grafik açıklamaları için kart metinlerine bakabilirsin.")



def main() -> None:
    st.set_page_config(page_title="Phoenix Trading System", layout="wide")
    ensure_state()
    st.title(f"Phoenix v4 – Veri Girişi (Batch {st.session_state.current_batch_id})")

    form_col, summary_col = st.columns([1.1, 1.9])

    with form_col:
        record = render_input_form()
        if record:
            editing = st.session_state.edit_index is not None
            store_record(record)
            latest_idx = st.session_state.selected_index
            latest_record = st.session_state.records[latest_idx]
            st.success("Kayıt güncellendi." if editing else "Kayıt eklendi.")
            pred_label = latest_record.get("model_pred", "bilinmiyor")
            pred_prob = latest_record.get("model_prob", 0.0)
            st.info(f"Model tahmini: {pred_label} (olasılık: {pred_prob:.2f})")

    with summary_col:
        show_latest_record()
        render_graph_center()

    st.markdown("---")
    render_records_table()
    render_memory_preview()
    render_adaptive_insights()
    render_persistence_controls()


def show_latest_record() -> None:
    st.subheader("🔎 Son Kayıt Özeti")
    if not st.session_state.records:
        st.info("Henüz veri girilmedi. Soldaki formu doldurarak başlayabilirsin.")
        return

    latest = st.session_state.records[-1]
    df = pd.DataFrame([latest])
    display_columns = [col for col in COLUMN_ORDER if col in df.columns]
    st.dataframe(df[display_columns], height=240, width="stretch")
    st.caption("Form girdileri + otomatik hesaplanan alanlar CSV ile aynı sırada saklanır.")

    metric_cols = st.columns(4)
    metric_summary = [
        ("Pivot", latest["pivot_type"]),
        ("Tip", latest["pivot_tip"]),
        ("Güçlü Kol", latest["strong_arm"]),
        ("Model Tahmini", latest.get("model_pred", "bilinmiyor")),
        ("Model Olasılığı", f"{latest.get('model_prob', 0.0):.2f}"),
        ("Confidence", f"{latest.get('confidence_score', 0.0):.2f}"),
        ("Gerçek Yön", latest.get("gercek_label", "—")),
        ("Doğruluk", latest.get("dogruluk", "—")),
        ("POC Mesafesi", latest.get("poc_distance_label", "—")),
    ]
    for idx, (label, value) in enumerate(metric_summary):
        with metric_cols[idx % len(metric_cols)]:
            st.metric(label, value)


if __name__ == "__main__":
    main()

