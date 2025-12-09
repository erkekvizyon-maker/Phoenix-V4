"""
Phoenix v4 Migration Tool – FINAL
Eski case_bank.csv ve teacher_state.json dosyalarını v4 şemasına migrate eder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

V4_COLUMNS: Dict[str, Any] = {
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
    "micro_cluster_id": -1,
    "micro_pattern_score": None,
    "micro_pattern_case": None,
    "meta_decision": None,
    "meta_quality_score": None,
    "core_mode": "sandbox",
    "micro_mode": "sandbox",
    "is_micropattern_active": 0,
    "is_meta_active": 0,
    "meta_weight_raw": 0.50,
    "meta_weight_teacher": 0.30,
    "meta_weight_memory": 0.20,
    "meta_weight_micro": 0.0,
    "batch_id": None,
    "case_index_in_batch": None,
}


def migrate_case_bank_to_v4(src_csv: Path, dst_csv: Optional[Path] = None, verbose: bool = True) -> Path:
    src_csv = Path(src_csv)
    if dst_csv is None:
        dst_csv = src_csv
    if verbose:
        print(f"[v4 migration] Loading case bank: {src_csv}")
    if not src_csv.exists():
        raise FileNotFoundError(f"case_bank.csv bulunamadı → {src_csv}")
    df = pd.read_csv(src_csv)
    added = []
    for col, default in V4_COLUMNS.items():
        if col not in df.columns:
            df[col] = default
            added.append(col)
    if verbose:
        if added:
            print(f"[v4 migration] Eklenen kolonlar: {added}")
        else:
            print("[v4 migration] Tüm kolonlar mevcut.")
    df.to_csv(dst_csv, index=False)
    if verbose:
        print(f"[v4 migration] ✔ case_bank.csv migrate edildi → {dst_csv}")
    return dst_csv


def _ensure_meta_core_block(state: Dict[str, Any]) -> None:
    if "meta_core" not in state:
        state["meta_core"] = {}
    mc = state["meta_core"]
    mc.setdefault("mode", "sandbox")
    mc.setdefault("last_batch_seen", 0)
    mc.setdefault("total_batches_evaluated", 0)
    mc.setdefault("batch_history", [])
    mc.setdefault("batch_metrics_history", [])
    mc.setdefault(
        "last_weight_adjustment",
        {
            "core_weight": 0.50,
            "teacher_weight": 0.30,
            "memory_weight": 0.20,
            "micro_pattern_weight": 0.0,
            "meta_weight": 0.0,
        },
    )
    mc.setdefault(
        "promotion_thresholds",
        {
            "min_batches_for_shadow": 2,
            "min_batches_for_active": 4,
            "min_acc_for_promotion": 0.80,
            "min_acc_for_full_active": 0.90,
        },
    )


def _ensure_micropattern_block(state: Dict[str, Any]) -> None:
    if "micropattern_core" not in state:
        state["micropattern_core"] = {}
    mp = state["micropattern_core"]
    mp.setdefault("mode", "sandbox")
    mp.setdefault("cluster_count", 0)
    mp.setdefault("cluster_history", [])
    mp.setdefault("last_batch_seen", 0)
    mp.setdefault(
        "auto_tuning",
        {
            "min_samples_per_cluster": 10,
            "max_clusters": 256,
            "last_auto_tune_batch": 0,
        },
    )


def migrate_teacher_state_to_v4(src_json: Path, dst_json: Optional[Path] = None, verbose: bool = True) -> Path:
    src_json = Path(src_json)
    if dst_json is None:
        dst_json = src_json
    if verbose:
        print(f"[v4 migration] Loading teacher_state.json: {src_json}")
    if not src_json.exists():
        raise FileNotFoundError(f"teacher_state.json bulunamadı → {src_json}")
    with src_json.open("r", encoding="utf-8") as f:
        state = json.load(f)
    _ensure_meta_core_block(state)
    _ensure_micropattern_block(state)
    with dst_json.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    if verbose:
        print(f"[v4 migration] ✔ teacher_state.json migrate edildi → {dst_json}")
    return dst_json


def migrate_batch_folder_to_v4(
    batch_folder: Path,
    case_bank_name: str = "case_bank.csv",
    teacher_state_name: str = "teacher_state.json",
    verbose: bool = True,
) -> None:
    batch_folder = Path(batch_folder)
    if not batch_folder.exists():
        raise FileNotFoundError(f"Batch klasörü bulunamadı → {batch_folder}")
    if verbose:
        print(f"\n========== Phoenix v4 Batch Migration ==========")
        print(f"Klasör: {batch_folder}\n")
    migrate_case_bank_to_v4(batch_folder / case_bank_name, verbose=verbose)
    migrate_teacher_state_to_v4(batch_folder / teacher_state_name, verbose=verbose)
    if verbose:
        print(f"✔ Batch migration tamamlandı → {batch_folder}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Phoenix v2/v3 → v4 Migration Tool FINAL")
    parser.add_argument("path", type=str, help="Batch klasörü veya case_bank.csv yolu")
    parser.add_argument("--teacher", type=str, default="teacher_state.json")
    parser.add_argument("--mode", type=str, choices=["auto", "csv", "batch"], default="auto")
    args = parser.parse_args()
    path = Path(args.path)
    if args.mode == "csv" or (args.mode == "auto" and path.is_file()):
        migrate_case_bank_to_v4(path)
    else:
        migrate_batch_folder_to_v4(
            batch_folder=path,
            case_bank_name="case_bank.csv",
            teacher_state_name=args.teacher,
        )



