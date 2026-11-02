#!/usr/bin/env python3
"""Preprocess datasets: generate splits, derive BI-RADS 4 subcategories, audit DMID labels.

Cross-platform: works on Windows, Linux, and macOS.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow direct execution

from src.data.birads4_deriver import BIRADS4SubcategoryDeriver
from src.data.label_auditor import DMIDLabelAuditor
from src.data.splitter import ProperValidationProtocol
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def generate_splits(dataset_name: str, labels_csv: str):
    """Generate patient-level stratified splits."""
    labels_path = Path(labels_csv)
    if not labels_path.exists():
        # Try to find labels CSV in raw data directory
        raw_dir = Path(f"data/raw/{dataset_name}")
        candidates = list(raw_dir.rglob("*.csv")) + list(raw_dir.rglob("*.json"))
        if candidates:
            labels_path = candidates[0]
        else:
            logger.error(f"No labels file found for {dataset_name}. Please provide --labels-csv.")
            return False

    logger.info(f"Loading labels from {labels_path}")
    
    if labels_path.suffix == ".csv":
        df = pd.read_csv(labels_path)
    else:
        with open(labels_path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)

    if "patient_id" not in df.columns or "birads" not in df.columns:
        logger.error("Labels CSV must contain 'patient_id' and 'birads' columns.")
        return False

    patient_ids = df["patient_id"].astype(str).tolist()
    labels = df["birads"].astype(str).tolist()

    splitter = ProperValidationProtocol(seed=42)
    result = splitter.split(patient_ids, labels, dataset_name=dataset_name)
    
    output_dir = Path("data/splits")
    output_dir.mkdir(parents=True, exist_ok=True)
    splitter.save(result, output_dir)
    
    logger.info(f"Splits saved to {output_dir / f'{dataset_name}_splits.json'}")
    return True


def derive_birads4(dataset_name: str):
    """Derive BI-RADS 4 subcategories for all BI-RADS 4 cases."""
    labels_path = Path(f"data/processed/{dataset_name}/labels.csv")
    if not labels_path.exists():
        logger.error(f"Labels not found at {labels_path}. Run splits first.")
        return False

    df = pd.read_csv(labels_path)
    birads4_cases = df[df["birads"] == "4"].copy()
    
    if birads4_cases.empty:
        logger.warning(f"No BI-RADS 4 cases found in {dataset_name}.")
        return True

    logger.info(f"Deriving subcategories for {len(birads4_cases)} BI-RADS 4 cases...")
    
    deriver = BIRADS4SubcategoryDeriver()
    cases = []
    for _, row in birads4_cases.iterrows():
        descriptors = row.get("finding_descriptors", "")
        if isinstance(descriptors, str):
            descriptors = [d.strip() for d in descriptors.split(";")]
        cases.append((str(row["patient_id"]), descriptors))

    results = deriver.process_all_cases(
        cases,
        output_dir=Path("data/audits"),
    )
    
    # Update labels with derived subcategories
    subcategory_map = {pid: res.subcategory for pid, res in results.items()}
    df.loc[df["birads"] == "4", "birads"] = df.loc[df["birads"] == "4", "patient_id"].map(subcategory_map).fillna("4B_UNCERTAIN")
    df.loc[df["birads"] == "4", "is_proxy_label"] = True
    
    output_path = Path(f"data/processed/{dataset_name}/labels_derived.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Derived labels saved to {output_path}")
    return True


def audit_dmid():
    """Audit DMID labels from free-text reports."""
    dmid_dir = Path("data/raw/dmid")
    if not dmid_dir.exists():
        logger.error(f"DMID data not found at {dmid_dir}. Run download first.")
        return False

    # Find reports CSV/JSON
    candidates = list(dmid_dir.rglob("*.csv")) + list(dmid_dir.rglob("*.json"))
    if not candidates:
        logger.error("No DMID reports file found.")
        return False

    reports_path = candidates[0]
    logger.info(f"Auditing DMID labels from {reports_path}")
    
    if reports_path.suffix == ".csv":
        df = pd.read_csv(reports_path)
    else:
        with open(reports_path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)

    if "case_id" not in df.columns or "report_text" not in df.columns:
        logger.error("Reports file must contain 'case_id' and 'report_text' columns.")
        return False

    cases = list(zip(df["case_id"].astype(str).tolist(), df["report_text"].astype(str).tolist()))
    
    auditor = DMIDLabelAuditor()
    results = auditor.audit_all(cases, output_path=Path("data/audits/dmid_label_audit.csv"))
    
    logger.info(f"DMID audit complete: {len(results)} cases processed.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Preprocess BI-Mam datasets")
    parser.add_argument("--dataset", required=True, choices=["vindr_mammo", "dmid", "all"], help="Dataset to preprocess")
    parser.add_argument("--labels-csv", help="Path to labels CSV (patient_id, birads, ...)")
    parser.add_argument("--skip-splits", action="store_true", help="Skip split generation")
    parser.add_argument("--skip-birads4", action="store_true", help="Skip BI-RADS 4 subcategory derivation")
    parser.add_argument("--skip-audit", action="store_true", help="Skip DMID label audit")
    args = parser.parse_args()

    success = True
    datasets = ["vindr_mammo", "dmid"] if args.dataset == "all" else [args.dataset]

    for dataset in datasets:
        logger.info(f"=== Processing {dataset} ===")
        
        Path(f"data/processed/{dataset}").mkdir(parents=True, exist_ok=True)
        
        if not args.skip_splits:
            labels_csv = args.labels_csv or f"data/raw/{dataset}/labels.csv"
            if not generate_splits(dataset, labels_csv):
                success = False
        
        if dataset == "vindr_mammo" and not args.skip_birads4:
            if not derive_birads4(dataset):
                success = False
        
        if dataset == "dmid" and not args.skip_audit:
            if not audit_dmid():
                success = False

    if success:
        logger.info("Preprocessing complete.")
    else:
        logger.error("Preprocessing completed with errors. Check logs above.")
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
