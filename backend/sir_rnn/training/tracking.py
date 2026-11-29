"""Dual experiment tracking: always-on local persistence with optional local ClearML sync."""

from __future__ import annotations

import copy
import dataclasses
import enum
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sir_rnn.config import AppConfig, get_config, get_device_info

logger = logging.getLogger(__name__)

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ACCESS_KEY_RE = re.compile(r"""["']?access_key["']?\s*[:=]\s*["']([^"'\s#\}]+)["']|["']?access_key["']?\s*[:=]\s*([^"'\s#\}]+)""")
_SECRET_KEY_RE = re.compile(r"""["']?secret_key["']?\s*[:=]\s*["']([^"'\s#\}]+)["']|["']?secret_key["']?\s*[:=]\s*([^"'\s#\}]+)""")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_run_id(run_id: str) -> str:
    cleaned = run_id.strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_RUN_ID_RE.match(cleaned):
        raise ValueError(f"Invalid run_id {run_id!r}: must contain only alphanumeric, '.', '_', or '-' characters.")
    return cleaned


def _to_jsonable(value: Any) -> Any:
    """Recursively convert Paths, NumPy scalars/arrays, Torch tensors, Enums, and dataclasses to JSON types."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, enum.Enum):
        return _to_jsonable(value.value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(dataclasses.asdict(value))
    if isinstance(value, np.generic):
        return _to_jsonable(value.item())
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, torch.Tensor):
        return _to_jsonable(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    return str(value)


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON inside target_path's parent directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    serialized = json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2)
    tmp_path.write_text(serialized + "\n", encoding="utf-8")
    os.replace(tmp_path, target_path)


def _resolve_git_commit(repo_root: Path) -> str | None:
    """Resolve short Git commit SHA safely without raising on missing git or detached states."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if completed.returncode == 0:
            sha = completed.stdout.strip()
            return sha or None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _strip_conf_comments(raw_text: str) -> str:
    lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#") or stripped.startswith("//"):
            continue
        # Remove inline # comments outside quotes conservatively
        if "#" in line:
            line = re.sub(r"""\s+#.*$""", "", line)
        lines.append(line)
    return "\n".join(lines)


def _resolve_clearml_credentials() -> tuple[bool, str | None, str | None]:
    """Return (configured, access_key, secret_key) from env vars or ~/clearml.conf."""
    env_key = (os.getenv("CLEARML_API_ACCESS_KEY") or "").strip()
    env_secret = (os.getenv("CLEARML_API_SECRET_KEY") or "").strip()
    if env_key and env_secret:
        return True, env_key, env_secret

    conf_env = (os.getenv("CLEARML_CONFIG_FILE") or "").strip()
    conf_path = Path(conf_env).expanduser() if conf_env else (Path.home() / "clearml.conf")
    if conf_path.is_file():
        try:
            content = _strip_conf_comments(conf_path.read_text(encoding="utf-8", errors="ignore"))
            key_match = _ACCESS_KEY_RE.search(content)
            secret_match = _SECRET_KEY_RE.search(content)
            if key_match and secret_match:
                access_key = (key_match.group(1) or key_match.group(2) or "").strip()
                secret_key = (secret_match.group(1) or secret_match.group(2) or "").strip()
                if access_key and secret_key:
                    return True, access_key, secret_key
        except OSError:
            pass

    return False, None, None


def check_clearml_status(
    config: AppConfig | None = None,
    timeout_sec: float = 1.5,
) -> dict[str, Any]:
    """Check local ClearML API reachability (/debug.ping) and credential readiness."""
    cfg = config or get_config(ensure_dirs=False)
    api_url = cfg.CLEARML_API_URL.rstrip("/")
    ping_url = f"{api_url}/debug.ping"

    configured, _, _ = _resolve_clearml_credentials()
    reachable = False
    ping_error: str | None = None

    req = urllib.request.Request(ping_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status_code = getattr(resp, "status", None) or resp.getcode()
            reachable = 200 <= int(status_code) < 300
            if not reachable:
                ping_error = f"HTTP {status_code}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        reachable = False
        ping_error = str(exc)

    ready = bool(reachable and configured)
    if ready:
        message = "ClearML server is reachable and credentials are configured."
    elif reachable and not configured:
        message = (
            "ClearML server is reachable, but credentials are not configured "
            "(set CLEARML_API_ACCESS_KEY & CLEARML_API_SECRET_KEY or ~/clearml.conf)."
        )
    elif not reachable and configured:
        detail = f" ({ping_error})" if ping_error else ""
        message = f"ClearML server is unreachable at {ping_url}{detail}; using local tracking fallback."
    else:
        detail = f" ({ping_error})" if ping_error else ""
        message = (
            f"ClearML server is unreachable at {ping_url}{detail} and credentials are not configured; "
            "using local tracking fallback."
        )

    return {
        "reachable": reachable,
        "configured": configured,
        "ready": ready,
        "web_url": cfg.CLEARML_WEB_URL,
        "api_url": cfg.CLEARML_API_URL,
        "files_url": cfg.CLEARML_FILES_URL,
        "message": message,
    }


def _scalar_title_and_series(metric_key: str) -> tuple[str, str]:
    """Group common training metric keys cleanly for ClearML scalar plots."""
    if "/" in metric_key:
        title, series = metric_key.split("/", 1)
        return title or "metrics", series or metric_key
    lowered = metric_key.lower()
    if lowered.endswith("_loss") or lowered == "loss":
        return "loss", metric_key
    if lowered.endswith(("_acc", "_accuracy")) or lowered in {"acc", "accuracy"}:
        return "accuracy", metric_key
    if lowered.endswith("_f1") or "macro_f1" in lowered or lowered == "f1":
        return "f1", metric_key
    if lowered in {"lr", "learning_rate"}:
        return "learning_rate", metric_key
    return "metrics", metric_key


class ExperimentTracker:
    """Dual experiment tracker that always persists locally and mirrors to ClearML when ready."""

    def __init__(
        self,
        run_id: str,
        run_name: str,
        config: AppConfig | None = None,
        project_name: str = "SIR_RNN",
        use_clearml: bool = True,
    ) -> None:
        self.run_id = _validate_run_id(run_id)
        self.run_name = run_name.strip() or self.run_id
        self.project_name = project_name.strip() or "SIR_RNN"
        self.config = (config or get_config(ensure_dirs=True)).ensure_dirs()
        self.use_clearml = bool(use_clearml)

        self.run_dir: Path = self.config.RUNS_DIR / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path: Path = self.run_dir / "run_meta.json"
        self.history_path: Path = self.run_dir / "history.json"
        self.evaluation_path: Path = self.run_dir / "evaluation.json"

        self._lock = threading.Lock()
        self._task: Any = None
        self._history: list[dict[str, Any]] = []

        now = _utc_now_iso()
        self._meta: dict[str, Any] = {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "project_name": self.project_name,
            "status": "running",
            "started_at": now,
            "updated_at": now,
            "completed_at": None,
            "git_commit": _resolve_git_commit(self.config.REPO_ROOT),
            "device_info": get_device_info(),
            "params": {},
            "clearml": {
                "enabled": self.use_clearml,
                "connected": False,
                "task_id": None,
                "web_url": None,
                "note": "ClearML disabled; persisting locally only." if not self.use_clearml else "Pending ClearML check.",
            },
            "error": None,
            "progress": {
                "current_epoch": 0,
                "total_epochs": 0,
                "message": "Initialized",
            },
            "artifacts": {},
            "confusion_matrices": [],
            "summary": None,
        }

        if self.use_clearml:
            self._init_clearml_if_ready()

        with self._lock:
            self._persist_meta_unlocked()
            _atomic_write_json(self.history_path, self._history)

    def _init_clearml_if_ready(self) -> None:
        status = check_clearml_status(config=self.config)
        if not status["ready"]:
            self._meta["clearml"] = {
                "enabled": True,
                "connected": False,
                "task_id": None,
                "web_url": None,
                "note": status["message"],
            }
            return

        try:
            from clearml import Task

            _, access_key, secret_key = _resolve_clearml_credentials()
            if hasattr(Task, "set_credentials") and access_key and secret_key:
                Task.set_credentials(
                    api_host=self.config.CLEARML_API_URL,
                    web_host=self.config.CLEARML_WEB_URL,
                    files_host=self.config.CLEARML_FILES_URL,
                    key=access_key,
                    secret=secret_key,
                )

            task = Task.init(
                project_name=self.project_name,
                task_name=self.run_name,
                reuse_last_task_id=False,
                auto_connect_frameworks=False,
                auto_connect_arg_parser=False,
                auto_resource_monitoring=False,
                auto_connect_streams=False,
            )
            self._task = task
            task_id = getattr(task, "id", None)
            web_url: str | None = None
            if hasattr(task, "get_output_log_web_page"):
                page = task.get_output_log_web_page()
                if isinstance(page, str) and page.strip():
                    web_url = page.strip()
            if not web_url and task_id:
                web_url = f"{self.config.CLEARML_WEB_URL.rstrip('/')}/projects/*/experiments/{task_id}/output/log"

            self._meta["clearml"] = {
                "enabled": True,
                "connected": True,
                "task_id": str(task_id) if task_id is not None else None,
                "web_url": web_url,
                "note": "Connected to local ClearML server.",
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("ClearML initialization failed for run %s; falling back to local only: %s", self.run_id, exc)
            self._task = None
            self._meta["clearml"] = {
                "enabled": True,
                "connected": False,
                "task_id": None,
                "web_url": None,
                "note": f"ClearML warning (init): {exc}",
            }

    def _record_clearml_warning_unlocked(self, stage: str, exc: Exception) -> None:
        msg = f"ClearML warning ({stage}): {exc}"
        logger.warning("Run %s %s", self.run_id, msg)
        self._meta["clearml"]["connected"] = False
        self._meta["clearml"]["note"] = msg
        # Detach failing ClearML task so subsequent epochs do not repeatedly block or fail
        self._task = None

    def _persist_meta_unlocked(self) -> None:
        self._meta["updated_at"] = _utc_now_iso()
        _atomic_write_json(self.meta_path, self._meta)

    @property
    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._meta)

    def log_params(self, params: dict[str, Any]) -> None:
        """Persist experiment configuration/hyperparameters locally and connect to ClearML."""
        clean_params = _to_jsonable(params)
        if not isinstance(clean_params, dict):
            raise TypeError("params must be a dictionary.")

        with self._lock:
            self._meta["params"].update(clean_params)
            if self._task is not None:
                try:
                    self._task.connect(copy.deepcopy(clean_params))
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("log_params", exc)
            self._persist_meta_unlocked()

    def update_progress(self, current_epoch: int, total_epochs: int, message: str = "") -> None:
        """Update run progress metadata for live UI polling."""
        with self._lock:
            self._meta["progress"] = {
                "current_epoch": int(current_epoch),
                "total_epochs": int(total_epochs),
                "message": str(message),
            }
            self._persist_meta_unlocked()

    def log_epoch(
        self,
        epoch: int,
        metrics: dict[str, Any],
        total_epochs: int | None = None,
    ) -> dict[str, Any]:
        """Append epoch metrics to history.json, update progress, and report ClearML scalars."""
        clean_metrics = _to_jsonable(metrics)
        if not isinstance(clean_metrics, dict):
            raise TypeError("metrics must be a dictionary.")

        entry: dict[str, Any] = {
            "epoch": int(epoch),
            "timestamp": _utc_now_iso(),
            **clean_metrics,
        }

        with self._lock:
            self._history.append(entry)
            _atomic_write_json(self.history_path, self._history)

            resolved_total = (
                int(total_epochs)
                if total_epochs is not None
                else int(self._meta["progress"].get("total_epochs", 0))
            )
            self._meta["progress"] = {
                "current_epoch": int(epoch),
                "total_epochs": resolved_total,
                "message": f"Completed epoch {int(epoch)}"
                + (f"/{resolved_total}" if resolved_total > 0 else ""),
            }

            if self._task is not None:
                try:
                    clearml_logger = self._task.get_logger()
                    for key, raw_val in metrics.items():
                        if isinstance(raw_val, bool):
                            continue
                        if isinstance(raw_val, (int, float, np.integer, np.floating)):
                            fval = float(raw_val)
                            if math.isfinite(fval):
                                title, series = _scalar_title_and_series(str(key))
                                clearml_logger.report_scalar(
                                    title=title,
                                    series=series,
                                    value=fval,
                                    iteration=int(epoch),
                                )
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("log_epoch", exc)

            self._persist_meta_unlocked()
            return copy.deepcopy(entry)

    def log_confusion_matrix(
        self,
        title: str,
        series: str,
        matrix: list[list[int]],
        labels: list[str],
        iteration: int = 0,
    ) -> None:
        """Persist confusion matrix locally and report to ClearML plots."""
        np_matrix = np.asarray(matrix, dtype=int)
        clean_labels = [str(lbl) for lbl in labels]
        record = {
            "title": str(title),
            "series": str(series),
            "matrix": _to_jsonable(np_matrix),
            "labels": clean_labels,
            "iteration": int(iteration),
        }

        with self._lock:
            self._meta["confusion_matrices"].append(record)
            if self._task is not None:
                try:
                    clearml_logger = self._task.get_logger()
                    clearml_logger.report_confusion_matrix(
                        title=str(title),
                        series=str(series),
                        matrix=np_matrix,
                        iteration=int(iteration),
                        xlabels=clean_labels,
                        ylabels=clean_labels,
                        xaxis="Predicted",
                        yaxis="True",
                    )
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("log_confusion_matrix", exc)
            self._persist_meta_unlocked()

    def log_evaluation(self, evaluation: dict[str, Any]) -> Path:
        """Save evaluation.json locally and upload evaluation artifact to ClearML."""
        clean_eval = _to_jsonable(evaluation)
        if not isinstance(clean_eval, dict):
            raise TypeError("evaluation must be a dictionary.")

        with self._lock:
            _atomic_write_json(self.evaluation_path, clean_eval)
            self._meta["artifacts"]["evaluation"] = str(self.evaluation_path)
            if self._task is not None:
                try:
                    self._task.upload_artifact(
                        name="evaluation",
                        artifact_object=str(self.evaluation_path),
                    )
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("log_evaluation", exc)
            self._persist_meta_unlocked()
            return self.evaluation_path

    def log_artifact(self, name: str, file_path: Path) -> Path:
        """Record artifact in run_meta.json (copying into run_dir if external) and upload to ClearML."""
        src = Path(file_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Artifact file does not exist: {src}")

        run_dir_resolved = self.run_dir.resolve()
        if src.is_relative_to(run_dir_resolved):
            dest = src
        else:
            artifacts_dir = self.run_dir / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            dest = artifacts_dir / src.name
            if src.is_dir():
                shutil.copytree(src, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dest)

        with self._lock:
            self._meta["artifacts"][str(name)] = str(dest)
            if self._task is not None:
                try:
                    self._task.upload_artifact(name=str(name), artifact_object=str(dest))
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("log_artifact", exc)
            self._persist_meta_unlocked()
            return dest

    def complete(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        """Mark run completed, persist optional summary, and close ClearML task cleanly."""
        with self._lock:
            now = _utc_now_iso()
            self._meta["status"] = "completed"
            self._meta["completed_at"] = now
            self._meta["error"] = None
            if summary is not None:
                self._meta["summary"] = _to_jsonable(summary)
            if not self._meta["progress"].get("message"):
                self._meta["progress"]["message"] = "Completed"
            elif self._meta["progress"]["message"] == "Initialized":
                self._meta["progress"]["message"] = "Completed"

            if self._task is not None:
                task = self._task
                self._task = None
                try:
                    if summary is not None:
                        task.upload_artifact(name="summary", artifact_object=self._meta["summary"])
                    task.close()
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("complete", exc)

            self._persist_meta_unlocked()
            return copy.deepcopy(self._meta)

    def fail(self, error_message: str) -> dict[str, Any]:
        """Mark run failed locally and notify/close ClearML task without raising."""
        with self._lock:
            now = _utc_now_iso()
            self._meta["status"] = "failed"
            self._meta["completed_at"] = now
            self._meta["error"] = str(error_message)
            self._meta["progress"]["message"] = f"Failed: {error_message}"

            if self._task is not None:
                task = self._task
                self._task = None
                try:
                    if hasattr(task, "mark_failed"):
                        task.mark_failed(
                            ignore_errors=True,
                            status_reason="Training failed",
                            status_message=str(error_message),
                        )
                    task.close()
                except Exception as exc:  # noqa: BLE001
                    self._record_clearml_warning_unlocked("fail", exc)

            self._persist_meta_unlocked()
            return copy.deepcopy(self._meta)


def _read_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_local_runs(config: AppConfig | None = None) -> list[dict[str, Any]]:
    """List locally persisted training runs sorted newest-first."""
    cfg = config or get_config(ensure_dirs=False)
    runs_dir = cfg.RUNS_DIR
    if not runs_dir.is_dir():
        return []

    runs: list[dict[str, Any]] = []
    for entry in runs_dir.iterdir():
        if not entry.is_dir():
            continue
        meta_file = entry / "run_meta.json"
        if not meta_file.is_file():
            continue
        try:
            meta = _read_json_if_exists(meta_file)
            if isinstance(meta, dict):
                meta.setdefault("run_id", entry.name)
                meta["run_dir"] = str(entry)
                meta["has_evaluation"] = (entry / "evaluation.json").is_file()
                runs.append(meta)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable run metadata at %s: %s", meta_file, exc)

    runs.sort(
        key=lambda item: (str(item.get("started_at") or ""), str(item.get("run_id") or "")),
        reverse=True,
    )
    return runs


def get_local_run_detail(run_id: str, config: AppConfig | None = None) -> dict[str, Any] | None:
    """Return full local run metadata, epoch history, and evaluation results for run_id."""
    try:
        clean_id = _validate_run_id(run_id)
    except ValueError:
        return None

    cfg = config or get_config(ensure_dirs=False)
    run_dir = cfg.RUNS_DIR / clean_id
    meta_file = run_dir / "run_meta.json"
    if not meta_file.is_file():
        return None

    try:
        meta = _read_json_if_exists(meta_file)
        if not isinstance(meta, dict):
            return None
        history = _read_json_if_exists(run_dir / "history.json")
        evaluation = _read_json_if_exists(run_dir / "evaluation.json")
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed reading run detail for %s: %s", clean_id, exc)
        return None

    return {
        **meta,
        "run_dir": str(run_dir),
        "history": history if isinstance(history, list) else [],
        "evaluation": evaluation if isinstance(evaluation, dict) else None,
    }
