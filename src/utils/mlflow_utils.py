"""MLflow tracking utilities for BI-Mam."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
from mlflow.tracking import MlflowClient


def start_run(run_name: str, experiment_name: str = "bimam", nested: bool = False) -> None:
    """Start an MLflow run with the given name."""
    if mlflow.active_run() is not None:  # a killed request can leave a run open
        mlflow.end_run()
    mlflow.set_experiment(experiment_name)
    mlflow.start_run(run_name=run_name, nested=nested)


def end_run() -> None:
    """End the active MLflow run."""
    mlflow.end_run()


def log_config(config: Dict[str, Any], artifact_name: str = "config.json") -> None:
    """Log a configuration dictionary as an MLflow artifact and parameters."""
    # Log top-level scalars as params
    for key, value in config.items():
        if isinstance(value, (int, float, str, bool)):
            mlflow.log_param(key, value)
        elif isinstance(value, (list, dict)):
            mlflow.log_param(key, json.dumps(value))

    # Save full config as artifact
    with mlflow.start_run(nested=True):
        pass  # ensure active run
    temp_path = Path("/tmp") / artifact_name
    temp_path.write_text(json.dumps(config, indent=2))
    mlflow.log_artifact(str(temp_path), artifact_path="configs")


def log_model_info(model_name: str, model_config: Dict[str, Any]) -> None:
    """Log model metadata to MLflow."""
    for key, value in model_config.items():
        if isinstance(value, (int, float, str, bool)):
            mlflow.log_param(f"model_{model_name}_{key}", value)


def get_config_hash(config: Dict[str, Any]) -> str:
    """Return a reproducible hash of a configuration dict."""
    config_str = json.dumps(config, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(config_str.encode("utf-8")).hexdigest()[:16]


def log_split_statistics(split_stats: Dict[str, Any]) -> None:
    """Log dataset split statistics to MLflow."""
    for split_name, stats in split_stats.items():
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"split_{split_name}_{key}", value)


def log_checkpoint_artifact(checkpoint_path: Path, artifact_path: str = "checkpoints") -> None:
    """Log a model checkpoint as an MLflow artifact."""
    if checkpoint_path.exists():
        mlflow.log_artifact(str(checkpoint_path), artifact_path=artifact_path)


def get_client(tracking_uri: Optional[str] = None) -> MlflowClient:
    """Return an MLflow client."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient()
