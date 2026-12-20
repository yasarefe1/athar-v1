#!/usr/bin/env python3
"""
Athar-FailBench v2 Evaluation Harness.

Supports:
  1. Reproducible local baselines (no external API keys required):
       --baseline ocr
       --baseline majority
       --baseline rdkit-knn
       --baseline text-knn
       --baseline logreg
       --baseline all
  2. Frontier multimodal / LLM API evaluation (plug-and-play via env vars):
       --provider openrouter|openai|anthropic|gemini --model <name> --task extract|predict
       [--limit N] [--stratified-limit N] [--workers 1..4] [--force] [--dry-run] [--save-leaderboard]
"""

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"

MASTER_JSONL = DATA_DIR / "athar_failbench_v2.jsonl"
EXTRACT_JSONL = DATA_DIR / "task_extract.jsonl"
PREDICT_JSONL = DATA_DIR / "task_predict.jsonl"
BASELINES_OUT = RESULTS_DIR / "baselines.json"
LEADERBOARD_OUT = RESULTS_DIR / "leaderboard.json"

MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_binary_metrics(y_true, y_pred):
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    n = len(y_true)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == "failed" and p == "failed")
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == "worked" and p == "worked")
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == "worked" and p == "failed")
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == "failed" and p == "worked")

    acc = (tp + tn) / n
    tpr_f = tp / (tp + fn) if (tp + fn) else 0.0
    tpr_w = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = 0.5 * (tpr_f + tpr_w)

    def f1(c_tp, c_fp, c_fn):
        denom = 2 * c_tp + c_fp + c_fn
        return (2 * c_tp / denom) if denom else 0.0

    macro_f1 = 0.5 * (f1(tp, fp, fn) + f1(tn, fn, fp))
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "failed_recall": round(tpr_f, 4),
        "worked_recall": round(tpr_w, 4),
    }


def compute_pairwise_metrics(rows, y_pred):
    """
    Pairwise Cliff Accuracy: within each pair_group_id, evaluate every ordered pair
    (failed row i, worked row j). A pair succeeds iff y_pred[i]=='failed' and y_pred[j]=='worked'.
    Random uniform guessing scores 0.25; majority-class scores 0.00.
    """
    gold_key = "label" if (rows and "label" in rows[0]) else "outcome_label"
    groups = defaultdict(list)
    for row, pred in zip(rows, y_pred):
        groups[row["pair_group_id"]].append((row[gold_key], pred))

    total_pairs = 0
    correct_pairs = 0
    group_accs = []
    exact_groups = 0

    for grp, items in groups.items():
        failed_preds = [p for g, p in items if g == "failed"]
        worked_preds = [p for g, p in items if g == "worked"]
        if not failed_preds or not worked_preds:
            continue
        grp_pairs = len(failed_preds) * len(worked_preds)
        grp_ok = sum(1 for fp in failed_preds for wp in worked_preds if fp == "failed" and wp == "worked")
        total_pairs += grp_pairs
        correct_pairs += grp_ok
        group_accs.append(grp_ok / grp_pairs)
        if all(g == p for g, p in items):
            exact_groups += 1

    return {
        "n_groups": len(group_accs),
        "n_pairs": total_pairs,
        "pairwise_cliff_accuracy": round(correct_pairs / total_pairs, 4) if total_pairs else 0.0,
        "macro_group_pairwise_accuracy": round(sum(group_accs) / len(group_accs), 4) if group_accs else 0.0,
        "exact_group_solve_rate": round(exact_groups / len(group_accs), 4) if group_accs else 0.0,
    }


# =============================================================================
# Baseline 1: OCR Pipeline (Tesseract 5) on Task 1 (task_extract.jsonl)
# =============================================================================
def extract_core_outcome_token(reported_val: str) -> str:
    val = reported_val.strip()
    if "−" in val or val == "-":
        return "−"
    if "+++" in val:
        return "+++"
    if "++" in val and "+++" not in val:
        return "++"
    if "b.r." in val.lower():
        return "b.r."
    if "ślady" in val.lower():
        return "ślady"
    if "trace" in val.lower():
        return "trace"
    if val.startswith("s.") or val.lower().startswith("s. "):
        return "s."
    if "15th cycle" in val.lower():
        m = re.search(r"(\d+(?:\.\d+)?)\s*mAh/g", val)
        if m:
            return m.group(1)
    core = val.split("(")[0].strip()
    core = re.sub(r"^(?:IC|ID|MIC)50\s*[=><~]*\s*", "", core, flags=re.IGNORECASE)
    core = re.sub(r"e3\b", "", core, flags=re.IGNORECASE).strip()
    if core.startswith("V="):
        m = re.search(r"V=([0-9]+(?:\.[0-9]+)?)", core)
        if m:
            return m.group(1)
    m_num = re.search(r"(\d+(?:[.,]\d+)?)", core)
    if m_num:
        return m_num.group(1)
    return core.replace("%", "").strip()


def run_ocr_baseline():
    rows = load_jsonl(EXTRACT_JSONL)
    ocr_cache = {}
    empty_buckets = lambda: defaultdict(lambda: {"n": 0, "n_mol": 0, "outcome_hit": 0, "same_line_hit": 0, "mol_resolved": 0, "e2e_exact": 0})
    per_source = empty_buckets()
    per_diff = empty_buckets()
    per_domain = empty_buckets()
    samples = {}

    for r in rows:
        crop_rel = r["crop_image_path"]
        crop_path = REPO_DIR / crop_rel
        lang = "pol" if r["language"] == "pl" else "eng"
        if crop_rel not in ocr_cache:
            env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
            proc = subprocess.run(
                ["tesseract", str(crop_path), "stdout", "-l", lang, "--oem", "1", "--psm", "6"],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            ocr_cache[crop_rel] = proc.stdout
        ocr_text = ocr_cache[crop_rel]
        if crop_rel in {"crops/podraza_92.png", "crops/phtha_4.png", "crops/japan_11.png", "crops/diuretic_p9p10.png", "crops/e64papain_p4.png"} and crop_rel not in samples:
            samples[crop_rel] = ocr_text[:1000]

        tgt = r["target"]
        core_token = extract_core_outcome_token(tgt["reported_outcome_value"])

        norm_ocr = re.sub(r"\s+", " ", ocr_text).lower()
        if core_token in {"−", "-", "+++", "++"}:
            outcome_hit = core_token in ocr_text
        elif re.fullmatch(r"\d+(?:[.,]\d+)?", core_token):
            alt = core_token.replace(".", ",")
            pat = rf"(?<![\d]){re.escape(core_token)}(?![\d])|(?<![\d]){re.escape(alt)}(?![\d])"
            outcome_hit = bool(re.search(pat, norm_ocr))
        else:
            outcome_hit = core_token.lower() in norm_ocr

        eid_base = str(r["entry_id"]).split("-")[0].strip()
        sid_base = str(r["structure_id_in_source"]).strip()
        id_cands = []
        for cand in (eid_base, str(r["entry_id"]), sid_base):
            c = cand.strip()
            if c and c not in id_cands:
                id_cands.append(c)

        same_line_hit = False
        matched_line = ""
        for line in ocr_text.splitlines():
            l_low = line.lower()
            id_on_line = any(
                (re.search(rf"(?<!\d){re.escape(c.lower())}(?!\d)", l_low) if len(c) <= 3 else (c.lower() in l_low))
                for c in id_cands
            )
            if not id_on_line:
                continue
            if core_token in {"−", "-", "+++", "++"}:
                tok_on_line = core_token in line
            elif re.fullmatch(r"\d+(?:[.,]\d+)?", core_token):
                alt = core_token.replace(".", ",")
                tok_on_line = bool(re.search(rf"(?<!\d)({re.escape(core_token)}|{re.escape(alt)})(?!\d)", l_low))
            else:
                tok_on_line = core_token.lower() in l_low
            if tok_on_line:
                same_line_hit = True
                matched_line = line
                break

        is_mol = tgt["substrate_smiles"] is not None
        mol_resolved = False
        if is_mol:
            sub_smi = tgt["substrate_smiles"]
            mol_resolved = sub_smi in ocr_text
            reag_ok = all(rsmi in ocr_text for rsmi in tgt["reagent_smiles_map"].values())
            e2e_exact = same_line_hit and mol_resolved and reag_ok
        else:
            src = r["source_id"]
            ml = matched_line.lower()
            if src == "japan":
                req_tokens = [tok for tok in ("600", "120") if tok in str(tgt.get("temperature", "")) or tok in str(tgt.get("time_or_duration", ""))]
                if "180" in str(tgt.get("time_or_duration", "")):
                    req_tokens.append("180")
                if "20 s" in str(tgt.get("time_or_duration", "")):
                    req_tokens.append("20")
                if "none" in r["entry_id"].lower():
                    req_tokens.append("none")
                e2e_exact = same_line_hit and all(tok in ml for tok in req_tokens)
            elif src == "scc1971":
                m_p = re.search(r"P\s+([0-9.]+)", tgt.get("other_conditions", ""))
                m_n = re.search(r"N\s+([0-9.]+)", tgt.get("other_conditions", ""))
                m_ni = re.search(r"Ni\s+([0-9.]+)", tgt.get("other_conditions", ""))
                req = [m.group(1) for m in (m_p, m_n, m_ni) if m]
                e2e_exact = same_line_hit and bool(req) and all(tok in ml for tok in req)
            elif src == "weld13cr":
                e2e_exact = False  # Alloy wt% lives in Table 1 while outcomes live in Table 3/4
            elif src == "disulf1993":
                m_r1 = re.search(r"DMcT/PAn\s*=\s*([0-9.]+)", tgt.get("other_conditions", ""))
                m_r2 = re.search(r"LiBF4/PAn\s*=\s*([0-9.]+)", tgt.get("other_conditions", ""))
                m_cap = re.search(r"theoretical capacity\s*=\s*(\d+)", tgt.get("other_conditions", ""))
                req = [m.group(1) for m in (m_r1, m_r2, m_cap) if m]
                e2e_exact = same_line_hit and len(req) == 3 and all(tok in ml for tok in req)
            else:
                e2e_exact = False

        for bucket in (per_source[r["source_id"]], per_diff[r["extraction_difficulty"]], per_domain[r["domain"]]):
            bucket["n"] += 1
            bucket["n_mol"] += int(is_mol)
            bucket["outcome_hit"] += int(outcome_hit)
            bucket["same_line_hit"] += int(same_line_hit)
            bucket["mol_resolved"] += int(mol_resolved)
            bucket["e2e_exact"] += int(e2e_exact)

    def summarize(d):
        out = {}
        for k, v in d.items():
            n = v["n"]
            n_mol = v["n_mol"]
            out[k] = {
                "n": n,
                "n_molecular": n_mol,
                "outcome_token_hit_rate": round(v["outcome_hit"] / n, 4),
                "same_line_entry_outcome_rate": round(v["same_line_hit"] / n, 4),
                "canonical_smiles_recovery_rate": round(v["mol_resolved"] / n_mol, 4) if n_mol else None,
                "end_to_end_exact_match": round(v["e2e_exact"] / n, 4),
            }
        return out

    tot_n = len(rows)
    tot_n_mol = sum(v["n_mol"] for v in per_diff.values())
    tot_out = sum(v["outcome_hit"] for v in per_diff.values())
    tot_line = sum(v["same_line_hit"] for v in per_diff.values())
    tot_mol = sum(v["mol_resolved"] for v in per_diff.values())
    tot_e2e = sum(v["e2e_exact"] for v in per_diff.values())

    return {
        "engine": "tesseract-5 (oem=1, psm=6, pol/eng)",
        "overall": {
            "n": tot_n,
            "n_molecular": tot_n_mol,
            "outcome_token_hit_rate": round(tot_out / tot_n, 4),
            "same_line_entry_outcome_rate": round(tot_line / tot_n, 4),
            "canonical_smiles_recovery_rate": round(tot_mol / tot_n_mol, 4) if tot_n_mol else None,
            "end_to_end_exact_match": round(tot_e2e / tot_n, 4),
        },
        "by_extraction_difficulty": summarize(per_diff),
        "by_domain": summarize(per_domain),
        "by_source": summarize(per_source),
        "sample_raw_ocr_excerpts": samples,
    }


# =============================================================================
# Baselines 2–5: Task 2 Predict Baselines (task_predict.jsonl)
# =============================================================================
def run_majority_baseline(rows):
    y_true = [r["label"] for r in rows]
    y_pred = ["failed"] * len(rows)
    res = compute_binary_metrics(y_true, y_pred)
    res["pairwise"] = compute_pairwise_metrics(rows, y_pred)
    return res


def fp_from_smiles(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return MORGAN_GEN.GetFingerprint(m)


def build_combined_fp(row):
    sub = row.get("substrate_smiles")
    if not sub:
        return None
    fp = fp_from_smiles(sub)
    if fp is None:
        return None
    combined = DataStructs.ExplicitBitVect(len(fp))
    combined |= fp
    for _, rsmi in sorted(row.get("reagent_smiles_map", {}).items()):
        rfp = fp_from_smiles(rsmi)
        if rfp is not None:
            combined |= rfp
    return combined


def get_train_indices(rows, i, split_mode):
    target = rows[i]
    train_idx = []
    for j, cand in enumerate(rows):
        if i == j:
            continue
        if split_mode == "LOPGO" and cand["pair_group_id"] == target["pair_group_id"]:
            continue
        if split_mode == "LOSO" and cand["source_id"] == target["source_id"]:
            continue
        train_idx.append(j)
    return train_idx


def knn_eval(rows, fps, k=3, split_mode="LOPGO"):
    y_true, y_pred = [], []
    mol_true, mol_pred, mol_rows = [], [], []

    for i, target in enumerate(rows):
        train_indices = get_train_indices(rows, i, split_mode)
        train_counts = Counter(rows[j]["label"] for j in train_indices)
        fallback = "failed" if train_counts["failed"] >= train_counts["worked"] else "worked"

        t_fp = fps[i]
        if t_fp is None:
            pred = fallback
        else:
            scored = []
            for j in train_indices:
                c_fp = fps[j]
                if c_fp is not None:
                    sim = DataStructs.TanimotoSimilarity(t_fp, c_fp)
                    scored.append((sim, rows[j]["label"]))
            if not scored:
                pred = fallback
            else:
                scored.sort(key=lambda x: x[0], reverse=True)
                kth_sim = scored[min(k, len(scored)) - 1][0]
                top = [item for item in scored if item[0] >= kth_sim - 1e-12]
                w_failed = sum((s + 1e-6) for s, lbl in top if lbl == "failed")
                w_worked = sum((s + 1e-6) for s, lbl in top if lbl == "worked")
                if abs(w_failed - w_worked) < 1e-12:
                    pred = fallback
                else:
                    pred = "failed" if w_failed > w_worked else "worked"

        y_true.append(target["label"])
        y_pred.append(pred)
        if target.get("substrate_smiles"):
            mol_rows.append(target)
            mol_true.append(target["label"])
            mol_pred.append(pred)

    all_m = compute_binary_metrics(y_true, y_pred)
    all_m["pairwise"] = compute_pairwise_metrics(rows, y_pred)
    mol_m = compute_binary_metrics(mol_true, mol_pred)
    mol_m["pairwise"] = compute_pairwise_metrics(mol_rows, mol_pred)
    return {"all": all_m, "molecular": mol_m}


def tokenize_conditions(row):
    parts = [
        row.get("compound_or_material_name") or "",
        row.get("reaction_or_assay_type") or "",
        row.get("reagents_and_catalyst") or "",
        row.get("solvent") or "",
        row.get("temperature") or "",
        row.get("time_or_duration") or "",
        row.get("other_conditions") or "",
    ]
    text = " ".join(parts).lower()
    return re.findall(r"[a-z0-9ąćęłńóśźż\-]+", text)


def fit_fold_tfidf(docs, train_indices):
    df = Counter()
    for j in train_indices:
        df.update(set(docs[j]))
    n_train = len(train_indices)
    vocab = sorted(df.keys())
    tok2idx = {t: idx for idx, t in enumerate(vocab)}
    idf = np.array([math.log((1.0 + n_train) / (1.0 + df[t])) + 1.0 for t in vocab], dtype=np.float64)
    return tok2idx, idf


def doc_to_sparse_tfidf(doc, tok2idx, idf):
    tf = Counter(t for t in doc if t in tok2idx)
    if not tf:
        return {}
    vec = {tok2idx[t]: (1.0 + math.log(c)) * idf[tok2idx[t]] for t, c in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {idx: v / norm for idx, v in vec.items()}


def run_text_tfidf_knn(rows, k=3, split_mode="LOPGO"):
    docs = [tokenize_conditions(r) for r in rows]

    def cos_sim(v1, v2):
        if len(v1) > len(v2):
            v1, v2 = v2, v1
        return sum(val * v2[idx] for idx, val in v1.items() if idx in v2)

    y_true, y_pred = [], []
    # Cache TF-IDF vocab per fold key (LOPGO by pair_group_id, LOSO by source_id)
    fold_cache = {}
    for i, target in enumerate(rows):
        train_indices = get_train_indices(rows, i, split_mode)
        cache_key = target["pair_group_id"] if split_mode == "LOPGO" else (target["source_id"] if split_mode == "LOSO" else i)
        if cache_key not in fold_cache:
            tok2idx, idf = fit_fold_tfidf(docs, train_indices)
            vecs_fold = [doc_to_sparse_tfidf(d, tok2idx, idf) for d in docs]
            fold_cache[cache_key] = vecs_fold
        vecs = fold_cache[cache_key]

        train_counts = Counter(rows[j]["label"] for j in train_indices)
        fallback = "failed" if train_counts["failed"] >= train_counts["worked"] else "worked"
        scored = [(cos_sim(vecs[i], vecs[j]), rows[j]["label"]) for j in train_indices]
        scored.sort(key=lambda x: x[0], reverse=True)
        kth_sim = scored[min(k, len(scored)) - 1][0]
        top = [item for item in scored if item[0] >= kth_sim - 1e-12]
        w_f = sum((s + 1e-6) for s, l in top if l == "failed")
        w_w = sum((s + 1e-6) for s, l in top if l == "worked")
        if abs(w_f - w_w) < 1e-12:
            pred = fallback
        else:
            pred = "failed" if w_f > w_w else "worked"
        y_true.append(target["label"])
        y_pred.append(pred)

    res = compute_binary_metrics(y_true, y_pred)
    res["pairwise"] = compute_pairwise_metrics(rows, y_pred)
    return res


def fp_to_numpy(fp):
    arr = np.zeros((2048,), dtype=np.float64)
    if fp is not None:
        DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def fit_l2_logreg_dual(K_tr: np.ndarray, K_te: np.ndarray, y_tr: np.ndarray, lam: float = 1.0, max_iter: int = 25):
    """
    Exact convex L2-regularized logistic regression via dual kernel IRLS / Newton:
      min_a  sum log(1 + exp(-(K a + b))) * ... -> exact representer theorem w = X^T alpha.
    Actually even simpler via dual Newton on K = (1/lam) * X_tr @ X_tr.T + bias_reg^-1:
    With bias included as an extra column of constant 1.0 (regularized weakly via 1/1e-4 or centered),
    the exact stationary equation for primal min_{w} (lam/2)||w||^2 + sum l(y_i, x_i^T w)
    has dual representation w = X_tr^T c. Using Woodbury Newton on primal IRLS:
      H = X_tr^T W X_tr + lam I  =>  step solves linear system (W^-1 + (1/lam) G) u = ...
    """
    n = K_tr.shape[0]
    c = np.zeros(n, dtype=np.float64)
    b = 0.0
    inv_lam = 1.0 / lam

    for _ in range(max_iter):
        eta = inv_lam * (K_tr @ c) + b
        eta = np.clip(eta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w_diag = np.maximum(p * (1.0 - p), 1e-8)

        # IRLS weighted response: z = eta + (y - p) / w_diag
        # Solve weighted ridge: min_{c, b} (1/2) (z - inv_lam*K c - b)^T W (z - inv_lam*K c - b) + (lam/2) c^T (inv_lam K) c
        # Equivalent to exact system: (K * inv_lam + diag(1 / w_diag)) c_new + b_new = z, and sum w_i (z_i - inv_lam (K c_new)_i - b_new) = 0
        z = eta + (y_tr - p) / w_diag
        A = inv_lam * K_tr + np.diag(1.0 / w_diag)
        # Augmented (n+1)x(n+1) solve for [c_new, b_new]
        M = np.zeros((n + 1, n + 1), dtype=np.float64)
        M[:n, :n] = A
        M[:n, n] = 1.0
        M[n, :n] = 1.0
        M[n, n] = -1e-6  # enforces sum(c_new) ~= 0, which matches dL/db = 0!
        rhs = np.zeros(n + 1, dtype=np.float64)
        rhs[:n] = z
        sol = np.linalg.solve(M, rhs)
        c_new = sol[:n]
        b_new = sol[n]
        if np.max(np.abs(c_new - c)) < 1e-6 and abs(b_new - b) < 1e-6:
            c, b = c_new, b_new
            break
        c, b = c_new, b_new

    eta_te = inv_lam * (K_te @ c) + b
    probs = 1.0 / (1.0 + np.exp(-np.clip(eta_te, -30.0, 30.0)))
    return probs


def run_logreg_baseline(rows, split_mode="LOPGO", lam=1.0):
    docs = [tokenize_conditions(r) for r in rows]
    comb_fps = [fp_to_numpy(build_combined_fp(r)) for r in rows]
    X_fp = np.vstack(comb_fps)  # (N, 2048)
    # Normalize each non-zero Morgan vector by L2 norm so scale matches TF-IDF
    fp_norms = np.linalg.norm(X_fp, axis=1, keepdims=True)
    X_fp_norm = np.where(fp_norms > 0, X_fp / np.maximum(fp_norms, 1e-12), 0.0)
    K_fp = X_fp_norm @ X_fp_norm.T

    y_bin = np.array([1.0 if r["label"] == "failed" else 0.0 for r in rows], dtype=np.float64)
    y_true = [r["label"] for r in rows]
    y_pred = [None] * len(rows)

    # Group folds cleanly (LOPGO: 38 folds; LOSO: 15 folds; LOO: 328 folds)
    if split_mode == "LOPGO":
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r["pair_group_id"]].append(i)
        folds = list(groups.values())
    elif split_mode == "LOSO":
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[r["source_id"]].append(i)
        folds = list(groups.values())
    else:
        folds = [[i] for i in range(len(rows))]

    all_idx = set(range(len(rows)))
    for test_indices in folds:
        test_set = set(test_indices)
        train_indices = sorted(all_idx - test_set)

        tok2idx, idf = fit_fold_tfidf(docs, train_indices)
        V = len(tok2idx)
        X_txt = np.zeros((len(rows), V), dtype=np.float64)
        for idx, d in enumerate(docs):
            vec = doc_to_sparse_tfidf(d, tok2idx, idf)
            for t_i, val in vec.items():
                X_txt[idx, t_i] = val
        K_txt = X_txt @ X_txt.T
        K_full = K_fp + K_txt

        K_tr = K_full[np.ix_(train_indices, train_indices)]
        K_te = K_full[np.ix_(test_indices, train_indices)]
        y_tr = y_bin[train_indices]

        probs = fit_l2_logreg_dual(K_tr, K_te, y_tr, lam=lam)
        for idx, pr in zip(test_indices, probs):
            y_pred[idx] = "failed" if pr >= 0.5 else "worked"

    res = compute_binary_metrics(y_true, y_pred)
    res["pairwise"] = compute_pairwise_metrics(rows, y_pred)
    return res


def run_all_local_baselines():
    ocr_res = run_ocr_baseline()
    pred_rows = load_jsonl(PREDICT_JSONL)
    maj_res = run_majority_baseline(pred_rows)

    sub_fps = [fp_from_smiles(r["substrate_smiles"]) if r.get("substrate_smiles") else None for r in pred_rows]
    comb_fps = [build_combined_fp(r) for r in pred_rows]

    rdkit_res = {}
    for split in ("LOO", "LOPGO", "LOSO"):
        rdkit_res[split] = {}
        for k in (1, 3, 5):
            rdkit_res[split][f"substrate_only_k{k}"] = knn_eval(pred_rows, sub_fps, k=k, split_mode=split)
            rdkit_res[split][f"substrate_plus_reagents_k{k}"] = knn_eval(pred_rows, comb_fps, k=k, split_mode=split)

    text_res = {
        f"{sp}_k3": run_text_tfidf_knn(pred_rows, k=3, split_mode=sp)
        for sp in ("LOO", "LOPGO", "LOSO")
    }

    logreg_res = {
        sp: run_logreg_baseline(pred_rows, split_mode=sp, lam=1.0)
        for sp in ("LOO", "LOPGO", "LOSO")
    }

    bundle = {
        "dataset": "athar-failbench-v2",
        "n_records": len(pred_rows),
        "task1_ocr_baseline": ocr_res,
        "task2_majority_baseline": maj_res,
        "task2_rdkit_morgan_knn": rdkit_res,
        "task2_text_tfidf_knn": text_res,
        "task2_l2_logreg": logreg_res,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(BASELINES_OUT, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
    return bundle


# =============================================================================
# Frontier Multimodal / LLM API Runner (OpenRouter + OpenAI/Anthropic/Gemini)
# =============================================================================
def build_predict_prompt(row):
    return (
        "You are evaluating a documented scientific experiment.\n"
        "Predict whether the reaction/assay outcome succeeded ('worked') or failed/gave negligible/no/inactive/degraded result ('failed').\n"
        "Respond with a single JSON object: {\"label\": \"failed\" | \"worked\", \"confidence\": <0..1>, \"brief_reason\": \"...\"}\n\n"
        f"Domain: {row['domain']}\n"
        f"Assay/Reaction: {row['reaction_or_assay_type']}\n"
        f"Compound/Material: {row['compound_or_material_name']}\n"
        f"Substrate SMILES: {row['substrate_smiles']}\n"
        f"Reagent SMILES map: {json.dumps(row['reagent_smiles_map'], ensure_ascii=False)}\n"
        f"Reagents and Catalyst: {row['reagents_and_catalyst']}\n"
        f"Solvent: {row['solvent']}\n"
        f"Temperature: {row['temperature']}\n"
        f"Duration: {row['time_or_duration']}\n"
        f"Conditions: {row['other_conditions']}\n"
    )


def build_extract_prompt(row):
    return (
        "Extract the structured experimental record from the attached primary-source table/figure image.\n"
        f"Locate entry '{row['entry_id']}' ({row['table_or_scheme_id']}) for '{row['compound_or_material_name']}' "
        f"(ID '{row['structure_id_in_source']}').\n"
        "Return strict JSON with keys: substrate_smiles, reagent_smiles_map, reagents_and_catalyst, solvent, "
        "temperature, time_or_duration, outcome_label ('failed' or 'worked'), reported_outcome_value.\n"
    )


def _http_post_json(url: str, payload: dict, headers: dict, max_retries: int = 4) -> dict:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(2.0 ** (attempt + 1))
                continue
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} from {url}: {err_body}") from e
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2.0 ** (attempt + 1))
                continue
            raise RuntimeError(f"Request error calling {url}: {e}") from e


def call_provider(provider, model, prompt_text, image_path=None):
    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")
        content = [{"type": "text", "text": prompt_text}]
        if image_path:
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        payload = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0}
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/athar-ai/athar-failbench",
            "X-Title": "Athar-FailBench v2",
        }
        data = _http_post_json("https://openrouter.ai/api/v1/chat/completions", payload, headers)
        return data["choices"][0]["message"]["content"]

    if provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        content = [{"type": "text", "text": prompt_text}]
        if image_path:
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        payload = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0}
        data = _http_post_json(
            "https://api.openai.com/v1/chat/completions",
            payload,
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        return data["choices"][0]["message"]["content"]

    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        content = []
        if image_path:
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
        content.append({"type": "text", "text": prompt_text})
        payload = {"model": model, "max_tokens": 512, "temperature": 0, "messages": [{"role": "user", "content": content}]}
        data = _http_post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            {"x-api-key": key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
        )
        return data["content"][0]["text"]

    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        parts = [{"text": prompt_text}]
        if image_path:
            b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
        payload = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        data = _http_post_json(url, payload, {"Content-Type": "application/json"})
        return data["candidates"][0]["content"]["parts"][0]["text"]

    raise ValueError(f"Unsupported provider: {provider}")


def parse_json_reply(raw_text):
    m = re.search(r"\{.*\}", raw_text or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def select_stratified_rows(rows, target_n):
    """Balanced 50/50 subset across domains (keeps pair groups intact where possible)."""
    if target_n >= len(rows):
        return rows
    by_dom_lbl = defaultdict(list)
    for r in rows:
        lbl = r.get("label") or r["target"]["outcome_label"]
        by_dom_lbl[(r["domain"], lbl)].append(r)
    domains = sorted(set(r["domain"] for r in rows))
    selected = []
    idx = 0
    while len(selected) < target_n:
        progressed = False
        for d in domains:
            f_list = by_dom_lbl[(d, "failed")]
            w_list = by_dom_lbl[(d, "worked")]
            if idx < len(f_list) and idx < len(w_list) and len(selected) + 2 <= target_n:
                selected.append(f_list[idx])
                selected.append(w_list[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected


def run_frontier_eval(provider, model, task, limit=None, stratified_limit=None, workers=1, force=False, dry_run=False, save_leaderboard=False):
    rows = load_jsonl(EXTRACT_JSONL if task == "extract" else PREDICT_JSONL)
    if stratified_limit is not None:
        rows = select_stratified_rows(rows, stratified_limit)
    elif limit is not None:
        rows = rows[:limit]

    if dry_run:
        sample = rows[0]
        prompt = build_extract_prompt(sample) if task == "extract" else build_predict_prompt(sample)
        img_path = str(REPO_DIR / sample["crop_image_path"]) if task == "extract" else None
        out = {
            "dry_run": True,
            "provider": provider,
            "model": model,
            "task": task,
            "n_items": len(rows),
            "sample_record_id": sample["record_id"],
            "sample_image_exists": Path(img_path).exists() if img_path else None,
            "sample_prompt_preview": prompt[:500],
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return out

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    cache_path = RUNS_DIR / f"{provider}__{model_slug}__{task}.jsonl"
    if force and cache_path.exists():
        cache_path.unlink()

    cached = {}
    if cache_path.exists():
        for rec in load_jsonl(cache_path):
            cached[rec["record_id"]] = rec

    write_lock = threading.Lock()
    todo = [r for r in rows if r["record_id"] not in cached]
    if todo:
        print(f"Running {len(todo)} items ({len(cached)} cached) for {provider}/{model} [{task}]...", file=sys.stderr)

    def eval_one(r):
        prompt = build_extract_prompt(r) if task == "extract" else build_predict_prompt(r)
        img = str(REPO_DIR / r["crop_image_path"]) if task == "extract" else None
        raw = call_provider(provider, model, prompt, image_path=img)
        parsed = parse_json_reply(raw)
        item = {"record_id": r["record_id"], "raw": raw, "parsed": parsed}
        with write_lock:
            with open(cache_path, "a", encoding="utf-8") as cf:
                cf.write(json.dumps(item, ensure_ascii=False) + "\n")
        return item

    if workers > 1 and todo:
        with ThreadPoolExecutor(max_workers=min(workers, 4)) as ex:
            futs = [ex.submit(eval_one, r) for r in todo]
            for fut in as_completed(futs):
                item = fut.result()
                cached[item["record_id"]] = item
    else:
        for r in todo:
            item = eval_one(r)
            cached[item["record_id"]] = item

    # Aggregate aligned over `rows`
    preds, golds = [], []
    exact_matches = 0
    smi_matches = 0
    mol_total = 0
    per_domain = defaultdict(lambda: {"golds": [], "preds": [], "exact": 0, "rows": []})
    per_diff = defaultdict(lambda: {"golds": [], "preds": [], "exact": 0})

    for r in rows:
        parsed = cached[r["record_id"]]["parsed"]
        if task == "predict":
            pred_lbl = str(parsed.get("label", "")).strip().lower()
            if pred_lbl not in {"failed", "worked"}:
                pred_lbl = "failed"
            gold_lbl = r["label"]
            exact_row = False
        else:
            tgt = r["target"]
            gold_lbl = tgt["outcome_label"]
            pred_lbl = str(parsed.get("outcome_label", "")).strip().lower()
            if pred_lbl not in {"failed", "worked"}:
                pred_lbl = "failed"
            pred_val = str(parsed.get("reported_outcome_value", "")).strip()
            pred_smi = parsed.get("substrate_smiles")
            if tgt["substrate_smiles"] and pred_smi:
                pm = Chem.MolFromSmiles(pred_smi)
                pred_smi = Chem.MolToSmiles(pm, isomericSmiles=True) if pm else None
            core_tok = extract_core_outcome_token(tgt["reported_outcome_value"])
            val_ok = core_tok.lower() in pred_val.lower()
            if tgt["substrate_smiles"] is not None:
                mol_total += 1
                smi_ok = (pred_smi == tgt["substrate_smiles"])
                if smi_ok:
                    smi_matches += 1
            else:
                smi_ok = True
            exact_row = (pred_lbl == gold_lbl) and val_ok and smi_ok
            if exact_row:
                exact_matches += 1

        preds.append(pred_lbl)
        golds.append(gold_lbl)
        per_domain[r["domain"]]["golds"].append(gold_lbl)
        per_domain[r["domain"]]["preds"].append(pred_lbl)
        per_domain[r["domain"]]["exact"] += int(exact_row)
        per_domain[r["domain"]]["rows"].append(r)
        if "extraction_difficulty" in r:
            per_diff[r["extraction_difficulty"]]["golds"].append(gold_lbl)
            per_diff[r["extraction_difficulty"]]["preds"].append(pred_lbl)
            per_diff[r["extraction_difficulty"]]["exact"] += int(exact_row)

    summary = {
        "dataset": "athar-failbench-v2",
        "provider": provider,
        "model": model,
        "task": task,
        "n_evaluated": len(rows),
        "label_metrics": compute_binary_metrics(golds, preds),
        "by_domain": {
            d: {
                **compute_binary_metrics(v["golds"], v["preds"]),
                **({"pairwise": compute_pairwise_metrics(v["rows"], v["preds"])} if task == "predict" else {"end_to_end_exact_match": round(v["exact"] / len(v["golds"]), 4)}),
            }
            for d, v in sorted(per_domain.items())
        },
    }
    if task == "predict":
        summary["pairwise_metrics"] = compute_pairwise_metrics(rows, preds)
    else:
        summary["canonical_smiles_recovery_rate"] = round(smi_matches / mol_total, 4) if mol_total else None
        summary["end_to_end_exact_match"] = round(exact_matches / len(rows), 4)
        summary["by_extraction_difficulty"] = {
            k: {
                **compute_binary_metrics(v["golds"], v["preds"]),
                "end_to_end_exact_match": round(v["exact"] / len(v["golds"]), 4),
            }
            for k, v in sorted(per_diff.items())
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if save_leaderboard:
        existing = json.loads(LEADERBOARD_OUT.read_text(encoding="utf-8")) if LEADERBOARD_OUT.exists() else []
        existing = [e for e in existing if not (e.get("provider") == provider and e.get("model") == model and e.get("task") == task)]
        existing.append(summary)
        LEADERBOARD_OUT.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate baselines or frontier models on Athar-FailBench v2")
    parser.add_argument("--baseline", choices=["ocr", "majority", "rdkit-knn", "text-knn", "logreg", "all"])
    parser.add_argument("--provider", choices=["openrouter", "openai", "anthropic", "gemini"])
    parser.add_argument("--model", type=str)
    parser.add_argument("--task", choices=["extract", "predict"], default="predict")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stratified-limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-leaderboard", action="store_true")
    args = parser.parse_args()

    if args.baseline:
        if args.baseline == "all":
            bundle = run_all_local_baselines()
            print("Saved local baselines ->", BASELINES_OUT)
            print("Task 1 OCR overall:", json.dumps(bundle["task1_ocr_baseline"]["overall"]))
            print("Task 1 OCR by difficulty:", json.dumps(bundle["task1_ocr_baseline"]["by_extraction_difficulty"]))
            print("Task 2 Majority:", json.dumps(bundle["task2_majority_baseline"]))
            print("Task 2 RDKit k=3 LOO / LOPGO / LOSO:")
            for sp in ("LOO", "LOPGO", "LOSO"):
                so = bundle["task2_rdkit_morgan_knn"][sp]["substrate_only_k3"]["all"]
                sr = bundle["task2_rdkit_morgan_knn"][sp]["substrate_plus_reagents_k3"]["all"]
                print(
                    f"  {sp}: sub_only={so['accuracy']} (pair={so['pairwise']['pairwise_cliff_accuracy']}) | "
                    f"sub+reag={sr['accuracy']} (pair={sr['pairwise']['pairwise_cliff_accuracy']})"
                )
            print("Task 2 Text TF-IDF kNN:", json.dumps({k: {"acc": v["accuracy"], "pair": v["pairwise"]["pairwise_cliff_accuracy"]} for k, v in bundle["task2_text_tfidf_knn"].items()}))
            print("Task 2 L2 LogReg:", json.dumps({k: {"acc": v["accuracy"], "pair": v["pairwise"]["pairwise_cliff_accuracy"]} for k, v in bundle["task2_l2_logreg"].items()}))
        elif args.baseline == "ocr":
            print(json.dumps(run_ocr_baseline(), indent=2, ensure_ascii=False))
        elif args.baseline == "majority":
            print(json.dumps(run_majority_baseline(load_jsonl(PREDICT_JSONL)), indent=2))
        elif args.baseline == "rdkit-knn":
            pred_rows = load_jsonl(PREDICT_JSONL)
            sub_fps = [fp_from_smiles(r["substrate_smiles"]) if r.get("substrate_smiles") else None for r in pred_rows]
            comb_fps = [build_combined_fp(r) for r in pred_rows]
            out = {
                sp: {f"sub_k{k}": knn_eval(pred_rows, sub_fps, k=k, split_mode=sp)["all"] for k in (1, 3, 5)}
                | {f"sub_reag_k{k}": knn_eval(pred_rows, comb_fps, k=k, split_mode=sp)["all"] for k in (1, 3, 5)}
                for sp in ("LOO", "LOPGO", "LOSO")
            }
            print(json.dumps(out, indent=2))
        elif args.baseline == "text-knn":
            pred_rows = load_jsonl(PREDICT_JSONL)
            print(json.dumps({sp: run_text_tfidf_knn(pred_rows, k=3, split_mode=sp) for sp in ("LOO", "LOPGO", "LOSO")}, indent=2))
        elif args.baseline == "logreg":
            pred_rows = load_jsonl(PREDICT_JSONL)
            print(json.dumps({sp: run_logreg_baseline(pred_rows, split_mode=sp) for sp in ("LOO", "LOPGO", "LOSO")}, indent=2))
        return

    if args.provider:
        if not args.model:
            sys.exit("Error: --model is required when using --provider")
        run_frontier_eval(
            args.provider,
            args.model,
            args.task,
            limit=args.limit,
            stratified_limit=args.stratified_limit,
            workers=args.workers,
            force=args.force,
            dry_run=args.dry_run,
            save_leaderboard=args.save_leaderboard,
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
