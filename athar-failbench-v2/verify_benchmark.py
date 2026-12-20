#!/usr/bin/env python3
"""
Verification suite for Athar-FailBench v2.
Enforces CSV/JSONL parity, 50/50 split & pair-group balance, >=60% archival scan share,
100% RDKit SMILES/InChIKey integrity (with explicit non-molecular metallurgy/battery guard),
unresolved-reagent checks, zero duplicate feature rows in task_predict.jsonl,
strict zero-leakage checks, crop PNG integrity, and clean-room origin constraints.
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

REPO_DIR = Path(__file__).resolve().parent
DATA_DIR = REPO_DIR / "data"
CROPS_DIR = REPO_DIR / "crops"

MASTER_JSONL = DATA_DIR / "athar_failbench_v2.jsonl"
MASTER_CSV = DATA_DIR / "athar_failbench_v2.csv"
EXTRACT_JSONL = DATA_DIR / "task_extract.jsonl"
PREDICT_JSONL = DATA_DIR / "task_predict.jsonl"

EXPECTED_TOTAL = 328
EXPECTED_SOURCES = {
    "weglarz": {"failed": 40, "worked": 40},
    "podraza": {"failed": 13, "worked": 13},
    "phtha": {"failed": 10, "worked": 10},
    "brzes": {"failed": 9, "worked": 9},
    "pikus": {"failed": 7, "worked": 7},
    "japan": {"failed": 2, "worked": 2},
    "pleuro": {"failed": 14, "worked": 14},
    "diuretic": {"failed": 14, "worked": 14},
    "thiadiaz": {"failed": 3, "worked": 3},
    "acepep": {"failed": 13, "worked": 13},
    "e64papain": {"failed": 10, "worked": 10},
    "scc1971": {"failed": 14, "worked": 14},
    "weld13cr": {"failed": 6, "worked": 6},
    "polycr": {"failed": 6, "worked": 6},
    "disulf1993": {"failed": 3, "worked": 3},
}
NON_MOLECULAR_SOURCES = {"japan", "scc1971", "weld13cr", "disulf1993"}
EXPECTED_NON_MOL = 50   # 4 + 28 + 12 + 6
EXPECTED_MOL = 278      # 328 - 50
EXPECTED_CROPS = 41     # 23 (v1) + 18 (v2)

FORBIDDEN_PREDICT_KEYS = {
    "outcome_label",
    "outcome_category",
    "reported_outcome_value",
    "verbatim_source_quote",
    "raw_ocr_excerpt",
    "crop_image_path",
    "table_or_scheme_id",
    "entry_id",
    "source_title",
    "author",
    "year",
    "page_number",
    "verification_status",
}

LEAK_REGEX_CONDITIONS = re.compile(
    r"(?:\byield\b|\bwyd\.|\bbrak\s+reakcji\b|\b(?:b\.r\.|ślady|smoły)\b|"
    r"\bfailed\b|\bworked\b|\binactive\b|\bcracking\b|\bcracked\b|\bfractured\b|"
    r"\bno\s+crack\b|\bno\s+polymer\b|\bpotent\b|\bactive\s+against\b|"
    r"\binhibition\s*\(%\)\s*for\b|\b(?:ic50|id50|mic50|mic80)\b|\bmic\s*[:=]|"
    r"\bconversion\s+\d|:\s*\d+\s*%)",
    re.IGNORECASE,
)

LEAK_REGEX_ASSAY = re.compile(
    r"(?:\byield\b|\bwyd\.|\bbrak\s+reakcji\b|\b(?:b\.r\.|ślady|smoły)\b|"
    r"\bfailed\b|\bworked\b|\binactive\b|\bcracked\b|\bfractured\b|"
    r"\bno\s+crack\b|\bno\s+polymer\b|\bpotent\b|\bactive\s+against\b|"
    r"\b(?:ic50|id50|mic50|mic80)\b|\bmic\s*[:=]|:\s*\d+\s*%)",
    re.IGNORECASE,
)

FORBIDDEN_ORIGIN_REGEX = re.compile(
    r"(kharkevich|suvorov|kobert|henkel|enveda|merrifield)",
    re.IGNORECASE,
)


def load_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    errors = []

    # 1. File existence
    for p in [MASTER_JSONL, MASTER_CSV, EXTRACT_JSONL, PREDICT_JSONL]:
        if not p.exists():
            errors.append(f"Missing required data file: {p}")
    if errors:
        for e in errors:
            print("FAIL:", e)
        sys.exit(1)

    master = load_jsonl(MASTER_JSONL)
    extract_rows = load_jsonl(EXTRACT_JSONL)
    predict_rows = load_jsonl(PREDICT_JSONL)

    with open(MASTER_CSV, "r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    # 2. Row counts and CSV <-> JSONL exact parity
    if len(master) < 280:
        errors.append(f"Dataset size {len(master)} below minimum v2 bar (280)")
    if len(master) != EXPECTED_TOTAL:
        errors.append(f"Expected {EXPECTED_TOTAL} master rows, got {len(master)}")
    if len(csv_rows) != len(master):
        errors.append(f"CSV row count ({len(csv_rows)}) != JSONL ({len(master)})")
    if len(extract_rows) != len(master):
        errors.append(f"task_extract count ({len(extract_rows)}) != JSONL ({len(master)})")
    if len(predict_rows) != len(master):
        errors.append(f"task_predict count ({len(predict_rows)}) != JSONL ({len(master)})")

    if len(csv_rows) == len(master):
        for i, (jrow, crow) in enumerate(zip(master, csv_rows)):
            for k, v in jrow.items():
                jstr = "" if v is None else str(v)
                cstr = crow.get(k, "")
                if jstr != cstr:
                    errors.append(
                        f"CSV/JSONL mismatch at row {i} ({jrow['record_id']}) field '{k}': '{jstr}' != '{cstr}'"
                    )
                    break

    # Unique IDs
    rids = [r["record_id"] for r in master]
    if len(set(rids)) != len(rids):
        errors.append("Duplicate record_id found in master JSONL")

    # 3. Balance, archival scan fraction, pair groups, and source counts
    lbl_counts = Counter(r["outcome_label"] for r in master)
    if lbl_counts != {"failed": EXPECTED_TOTAL // 2, "worked": EXPECTED_TOTAL // 2}:
        errors.append(f"Expected {EXPECTED_TOTAL // 2}/{EXPECTED_TOTAL // 2} split, got {dict(lbl_counts)}")

    archival_cnt = sum(1 for r in master if r["extraction_difficulty"] == "archival_scan")
    archival_frac = archival_cnt / len(master) if master else 0.0
    if archival_frac < 0.60:
        errors.append(f"Archival scan share {archival_frac:.3f} < 0.60 ({archival_cnt}/{len(master)})")

    found_sources = set(r["source_id"] for r in master)
    if found_sources != set(EXPECTED_SOURCES.keys()):
        errors.append(f"Source set mismatch: got {sorted(found_sources)} != expected {sorted(EXPECTED_SOURCES.keys())}")

    for src, exp in EXPECTED_SOURCES.items():
        got = Counter(r["outcome_label"] for r in master if r["source_id"] == src)
        if dict(got) != exp:
            errors.append(f"Source '{src}' count mismatch: expected {exp}, got {dict(got)}")

    pair_groups = defaultdict(Counter)
    for r in master:
        pair_groups[r["pair_group_id"]][r["outcome_label"]] += 1
    for grp, cnts in pair_groups.items():
        if cnts["failed"] < 1 or cnts["worked"] < 1:
            errors.append(f"Pair group '{grp}' lacks both labels: {dict(cnts)}")

    # 4. RDKit verification for all molecular rows and 100% of reagent_smiles_json
    mol_count = 0
    non_mol_count = 0
    for r in master:
        rid = r["record_id"]
        if r["source_id"] in NON_MOLECULAR_SOURCES:
            non_mol_count += 1
            for k in ["substrate_smiles", "substrate_inchikey", "substrate_formula", "substrate_mw"]:
                if r[k] is not None:
                    errors.append(f"{rid}: expected null for {k}, got {r[k]}")
            if json.loads(r["reagent_smiles_json"]) != {}:
                errors.append(f"{rid}: expected empty reagent_smiles_json")
        else:
            mol_count += 1
            smi = r["substrate_smiles"]
            if not smi:
                errors.append(f"{rid}: missing substrate_smiles")
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                errors.append(f"{rid}: invalid substrate_smiles '{smi}'")
                continue
            c_smi = Chem.MolToSmiles(m, isomericSmiles=True)
            ik = Chem.MolToInchiKey(m)
            mf = rdMolDescriptors.CalcMolFormula(m)
            mw = round(Descriptors.MolWt(m), 3)
            if smi != c_smi:
                errors.append(f"{rid}: non-canonical substrate_smiles '{smi}' != '{c_smi}'")
            if r["substrate_inchikey"] != ik:
                errors.append(f"{rid}: InChIKey mismatch {r['substrate_inchikey']} != {ik}")
            if r["substrate_formula"] != mf:
                errors.append(f"{rid}: formula mismatch {r['substrate_formula']} != {mf}")
            if abs(float(r["substrate_mw"]) - mw) > 0.002:
                errors.append(f"{rid}: MW mismatch {r['substrate_mw']} != {mw}")

        rmap = json.loads(r["reagent_smiles_json"])
        for rname, rsmi in rmap.items():
            rm = Chem.MolFromSmiles(rsmi)
            if rm is None:
                errors.append(f"{rid}: invalid reagent SMILES '{rname}': '{rsmi}'")
            else:
                cr = Chem.MolToSmiles(rm, isomericSmiles=True)
                if rsmi != cr:
                    errors.append(f"{rid}: non-canonical reagent SMILES '{rname}': '{rsmi}' != '{cr}'")

    if mol_count != EXPECTED_MOL or non_mol_count != EXPECTED_NON_MOL:
        errors.append(
            f"Expected {EXPECTED_MOL} molecular + {EXPECTED_NON_MOL} non-molecular rows, got {mol_count} + {non_mol_count}"
        )

    # 5. Unresolved organic ligand/reagent reference check
    for r in master:
        rid = r["record_id"]
        rcat = r["reagents_and_catalyst"]
        rmap = json.loads(r["reagent_smiles_json"])
        rkeys = set(rmap.keys())
        rkeys_lower = {k.lower() for k in rkeys}

        checks = []
        for m in re.finditer(r"\bligand\s+(\d+)\b", rcat):
            checks.append(f"ligand {m.group(1)}")
        if "Profenol 226" in rcat:
            checks.append("(S,S)-Profenol 226")
        if "akrylan metylu 18" in rcat:
            checks.append("akrylan metylu 18")
        for tok in [
            "dppe", "BINAP", "PPh3", "PivOH", "DBU", "236",
            "(EtO)3SiH", "(EtO)2MeSiH", "PhSiH3", "Ph3SiH", "PhMe2SiH",
            "ADP", "arachidonic acid", "Adrenaline",
        ]:
            if tok in rcat:
                checks.append(tok)
        if r["source_id"] == "polycr":
            for tok in [
                "C6H5CH2Cl", "CHCl3", "CHBr3", "CHI3", "CH3Cl", "Chloranil",
                "CH3SnCl3", "(CH3)3SiCl", "Hydroquinone", "2,6-Di-t-butyl-p-cresol",
                "p-Benzoquinone", "picric acid",
            ]:
                if tok in rcat:
                    checks.append(tok)
        for m in re.finditer(r"\b(diamine|diester)\s+([\d.]+)\b", rcat, re.IGNORECASE):
            checks.append(f"{m.group(1).lower()} {m.group(2)}")
        if "1-methylcyclohexanecarboxylic acid" in rcat:
            checks.append("1-methylcyclohexanecarboxylic acid")
        if r["source_id"] == "podraza":
            for m in re.finditer(r"\((\d+)\)", rcat):
                checks.append(f"nucleophile {m.group(1)}")

        for req in checks:
            if req.lower() not in rkeys_lower:
                errors.append(
                    f"{rid}: unresolved reagent reference '{req}' in reagents_and_catalyst (have {sorted(rkeys)})"
                )

    # 6. task_predict.jsonl: Zero duplicates, zero forbidden keys, zero leakage
    seen_features = {}
    for row in predict_rows:
        rid = row["record_id"]
        bad_keys = FORBIDDEN_PREDICT_KEYS.intersection(row.keys())
        if bad_keys:
            errors.append(f"task_predict {rid} contains forbidden keys: {sorted(bad_keys)}")

        for col in ["reagents_and_catalyst", "solvent", "temperature", "time_or_duration", "other_conditions"]:
            val = row.get(col)
            if val:
                m = LEAK_REGEX_CONDITIONS.search(str(val))
                if m:
                    errors.append(f"task_predict {rid} leakage in '{col}': matched '{m.group(0)}' in '{val}'")

        assay_val = row.get("reaction_or_assay_type")
        if assay_val:
            m = LEAK_REGEX_ASSAY.search(str(assay_val))
            if m:
                errors.append(
                    f"task_predict {rid} leakage in 'reaction_or_assay_type': matched '{m.group(0)}' in '{assay_val}'"
                )

        feat_tuple = (
            row.get("compound_or_material_name"),
            row.get("substrate_smiles"),
            json.dumps(row.get("reagent_smiles_map", {}), sort_keys=True),
            row.get("reaction_or_assay_type"),
            row.get("reagents_and_catalyst"),
            row.get("solvent"),
            row.get("temperature"),
            row.get("time_or_duration"),
            row.get("other_conditions"),
        )
        if feat_tuple in seen_features:
            errors.append(f"Duplicate feature tuple in task_predict: '{rid}' matches '{seen_features[feat_tuple]}'")
        seen_features[feat_tuple] = rid

    # 7. Crop integrity and zero orphaned crops
    ref_crops = {Path(r["crop_image_path"]).name for r in master}
    if len(ref_crops) != EXPECTED_CROPS:
        errors.append(f"Expected {EXPECTED_CROPS} unique crops referenced, got {len(ref_crops)}")
    actual_crops = {p.name for p in CROPS_DIR.iterdir() if p.is_file()}
    if ref_crops != actual_crops:
        errors.append(f"Crop mismatch! Missing={sorted(ref_crops - actual_crops)}, Orphan={sorted(actual_crops - ref_crops)}")
    for cname in sorted(ref_crops):
        p = CROPS_DIR / cname
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Crop missing or empty: {p}")
            continue
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as exc:
            errors.append(f"Crop failed PIL verification ({p}): {exc}")

    # 8. Zero forbidden origin strings anywhere inside REPO_DIR
    for path in REPO_DIR.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pyc"} or "__pycache__" in path.parts:
            continue
        if path.name == "verify_benchmark.py":
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        m = FORBIDDEN_ORIGIN_REGEX.search(txt)
        if m:
            errors.append(f"Forbidden origin string '{m.group(0)}' found in {path}")

    if errors:
        print(f"VERIFICATION FAILED ({len(errors)} errors):")
        for e in errors[:40]:
            print("  -", e)
        sys.exit(1)

    domains = Counter(r["domain"] for r in master)
    print("ALL CHECKS PASSED")
    print(f"  Records: {len(master)} ({lbl_counts['failed']} failed / {lbl_counts['worked']} worked)")
    print(f"  Sources: {len(found_sources)} | Domains: {len(domains)} -> {dict(domains)}")
    print(f"  Pair groups: {len(pair_groups)} (all contain >=1 failed and >=1 worked)")
    print(f"  Molecular rows (RDKit verified): {mol_count} (+ {non_mol_count} non-molecular metallurgy/battery)")
    print(f"  Unique verified crops: {len(ref_crops)}")
    print(f"  Archival scan rows: {archival_cnt} / {len(master)} ({archival_frac * 100:.1f}%)")


if __name__ == "__main__":
    main()
