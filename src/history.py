"""Local report history for the web workspace.

Reports are written as plain JSON under data/reports/ (PHI stays on disk).
"""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

REPORTS_DIR = Path("data/reports")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,96}$")


def _path_for(report_id: str) -> Optional[Path]:
    if not _ID_RE.match(report_id):
        return None
    path = REPORTS_DIR / f"{report_id}.json"
    return path if path.is_file() else None


def save_report(output: Dict[str, Any]) -> str:
    """Persist a report and return its id."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = output.get("study_metadata") or {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    patient = re.sub(r"[^A-Za-z0-9_-]", "_", str(meta.get("patient_id") or "unknown"))[:40]
    report_id = f"{stamp}_{patient}_{uuid.uuid4().hex[:6]}"
    path = REPORTS_DIR / f"{report_id}.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_id


def list_reports() -> List[Dict[str, Any]]:
    """Return summarized reports, newest first."""
    if not REPORTS_DIR.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for path in REPORTS_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning(f"Skipping unreadable report {path}")
            continue
        meta = data.get("study_metadata") or {}
        items.append(
            {
                "id": path.stem,
                "patient_id": meta.get("patient_id"),
                "study_date": meta.get("study_date"),
                "birads": (data.get("assessment") or {}).get("birads"),
                "routing_decision": (data.get("uncertainty") or {}).get("routing_decision"),
                "model_name": (data.get("provenance") or {}).get("model_name"),
                "created_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            }
        )
    items.sort(key=lambda item: item["created_at"], reverse=True)
    return items


def load_report(report_id: str) -> Optional[Dict[str, Any]]:
    path = _path_for(report_id)
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning(f"Failed to read report {report_id}")
        return None


def delete_report(report_id: str) -> bool:
    path = _path_for(report_id)
    if path is None:
        return False
    path.unlink()
    return True
