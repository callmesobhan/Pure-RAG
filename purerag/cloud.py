"""
Hybrid Cloud Compute (Google Colab T4 GPU) & Google Drive Auto-Sync Manager.

- Automatically detects Google Drive for Desktop (`My Drive/pure rag`) on macOS/Windows/Linux.
- Uploads/mirrors every PDF added to Pure RAG into `My Drive/pure rag/pdfs/` so Colab has direct access.
- Auto-discovers the live Colab T4 GPU worker endpoint from `My Drive/pure rag/.colab_endpoint.json`
  (or a manually configured URL/token).
- Automatically routes inference to the Colab T4 GPU whenever online & reachable, and falls back
  instantaneously to local MacBook/device compute whenever offline or Colab is idle.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import requests

from purerag.rag.parser import SUPPORTED_EXTENSIONS


HANDSHAKE_FILENAME = ".colab_endpoint.json"
NOTEBOOK_FILENAME = "Pure_RAG_Colab_T4_Worker.ipynb"


def detect_google_drive_my_drive() -> Optional[Path]:
    """
    Auto-detects the local Google Drive for Desktop `My Drive` mount across macOS, Windows, and Linux.
    """
    env_override = os.environ.get("PURERAG_GDRIVE_ROOT")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.exists():
            return p

    sys_name = platform.system()
    if sys_name == "Darwin":
        cloud_storage = Path.home() / "Library" / "CloudStorage"
        if cloud_storage.exists():
            for entry in sorted(cloud_storage.iterdir()):
                if entry.is_dir() and entry.name.startswith("GoogleDrive-"):
                    my_drive = entry / "My Drive"
                    if my_drive.exists():
                        return my_drive
        legacy = Path.home() / "Google Drive" / "My Drive"
        if legacy.exists():
            return legacy
    elif sys_name == "Windows":
        for candidate in (
            Path("G:/My Drive"),
            Path("H:/My Drive"),
            Path.home() / "Google Drive" / "My Drive",
        ):
            if candidate.exists():
                return candidate
    else:
        for candidate in (
            Path.home() / "GoogleDrive" / "My Drive",
            Path.home() / "google-drive",
        ):
            if candidate.exists():
                return candidate

    return None


@dataclass
class ColabEndpointInfo:
    url: str
    token: str = ""
    model: str = "qwen2.5:7b"
    gpu: str = "Tesla T4"
    source: str = "handshake"  # "handshake" | "manual"
    updated_at: float = 0.0


class GoogleDriveSyncManager:
    """
    Mirrors local `pdfs/` files into `<My Drive>/<folder_name>/pdfs/`
    and keeps the Colab T4 worker notebook ready inside `<My Drive>/<folder_name>/`.
    """

    def __init__(
        self,
        folder_name: str = "pure rag",
        gdrive_root_override: str = "",
        enabled: bool = True,
    ) -> None:
        self.folder_name = folder_name or "pure rag"
        self.gdrive_root_override = gdrive_root_override.strip()
        self.enabled = enabled
        self._lock = threading.RLock()

    @property
    def my_drive_root(self) -> Optional[Path]:
        if self.gdrive_root_override:
            p = Path(self.gdrive_root_override).expanduser()
            return p if p.exists() else None
        return detect_google_drive_my_drive()

    @property
    def drive_app_dir(self) -> Optional[Path]:
        root = self.my_drive_root
        if root is None:
            return None
        return root / self.folder_name

    @property
    def drive_pdfs_dir(self) -> Optional[Path]:
        app_dir = self.drive_app_dir
        if app_dir is None:
            return None
        return app_dir / "pdfs"

    @property
    def handshake_path(self) -> Optional[Path]:
        app_dir = self.drive_app_dir
        if app_dir is None:
            return None
        return app_dir / HANDSHAKE_FILENAME

    def ensure_drive_folders(self) -> Optional[Path]:
        if not self.enabled:
            return None
        app_dir = self.drive_app_dir
        if app_dir is None:
            return None
        try:
            app_dir.mkdir(parents=True, exist_ok=True)
            (app_dir / "pdfs").mkdir(parents=True, exist_ok=True)
            return app_dir
        except Exception:
            return None

    def sync_notebook(self, repo_root: Optional[Path] = None) -> Optional[str]:
        app_dir = self.ensure_drive_folders()
        if app_dir is None:
            return None
        root = repo_root or Path(__file__).resolve().parent.parent
        src_nb = root / "colab" / NOTEBOOK_FILENAME
        if not src_nb.exists():
            return None
        dst_nb = app_dir / NOTEBOOK_FILENAME
        try:
            if not dst_nb.exists() or dst_nb.stat().st_size != src_nb.stat().st_size:
                shutil.copy2(src_nb, dst_nb)
            return str(dst_nb)
        except Exception:
            return None

    def sync_pdfs_to_drive(self, local_pdfs_dir: str | Path) -> Dict:
        with self._lock:
            if not self.enabled:
                return {"synced": False, "reason": "Google Drive sync disabled"}
            app_dir = self.ensure_drive_folders()
            if app_dir is None:
                return {
                    "synced": False,
                    "reason": "Google Drive for Desktop not mounted locally",
                }
            dst_dir = app_dir / "pdfs"
            src_dir = Path(local_pdfs_dir)
            if not src_dir.exists():
                return {"synced": True, "uploaded": [], "skipped": [], "errors": {}, "drive_dir": str(dst_dir)}

            uploaded: List[str] = []
            skipped: List[str] = []
            errors: Dict[str, str] = {}

            for p in sorted(src_dir.iterdir()):
                if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                target = dst_dir / p.name
                try:
                    src_stat = p.stat()
                    if target.exists():
                        dst_stat = target.stat()
                        # Skip if identical size and destination is at least as new
                        if dst_stat.st_size == src_stat.st_size and dst_stat.st_mtime >= src_stat.st_mtime - 2.0:
                            skipped.append(p.name)
                            continue
                    shutil.copy2(p, target)
                    uploaded.append(p.name)
                except Exception as exc:
                    errors[p.name] = str(exc)

            nb_path = self.sync_notebook()
            return {
                "synced": True,
                "drive_dir": str(dst_dir),
                "notebook_path": nb_path,
                "uploaded": uploaded,
                "skipped": skipped,
                "errors": errors,
                "total_in_drive": len(uploaded) + len(skipped),
            }

    def remove_from_drive(self, filename: str) -> bool:
        with self._lock:
            dst_dir = self.drive_pdfs_dir
            if not self.enabled or dst_dir is None:
                return False
            target = dst_dir / Path(filename).name
            if target.exists():
                try:
                    target.unlink()
                    return True
                except Exception:
                    return False
            return False

    def read_colab_handshake(self) -> Optional[ColabEndpointInfo]:
        hp = self.handshake_path
        if hp is None or not hp.exists():
            return None
        try:
            raw = json.loads(hp.read_text(encoding="utf-8"))
            url = str(raw.get("url", "")).strip().rstrip("/")
            if not url.startswith("http"):
                return None
            return ColabEndpointInfo(
                url=url,
                token=str(raw.get("token", "")).strip(),
                model=str(raw.get("model", "qwen2.5:7b")).strip(),
                gpu=str(raw.get("gpu", "Tesla T4")).strip(),
                source="handshake",
                updated_at=float(raw.get("updated_at", 0.0)),
            )
        except Exception:
            return None

    def status_dict(self) -> Dict:
        app_dir = self.drive_app_dir
        pdfs_dir = self.drive_pdfs_dir
        connected = app_dir is not None and app_dir.exists()
        synced_files: List[str] = []
        if pdfs_dir and pdfs_dir.exists():
            try:
                synced_files = sorted(
                    p.name
                    for p in pdfs_dir.iterdir()
                    if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTENSIONS
                )
            except Exception:
                pass
        return {
            "enabled": self.enabled,
            "connected": connected,
            "folder_name": self.folder_name,
            "drive_app_dir": str(app_dir) if app_dir else None,
            "drive_pdfs_dir": str(pdfs_dir) if pdfs_dir else None,
            "synced_files": synced_files,
            "synced_count": len(synced_files),
            "notebook_present": bool(app_dir and (app_dir / NOTEBOOK_FILENAME).exists()),
        }


class ColabComputeRouter:
    """
    Automatically chooses between Google Colab T4 GPU (when online & healthy)
    and Local MacBook/Device compute (when offline or Colab is idle/stopped).
    """

    def __init__(
        self,
        drive_sync: GoogleDriveSyncManager,
        compute_mode: str = "auto",  # "auto" | "colab_only" | "local_only"
        manual_url: str = "",
        manual_token: str = "",
        manual_model: str = "",
        health_ttl_sec: float = 12.0,
    ) -> None:
        self.drive_sync = drive_sync
        self.compute_mode = compute_mode or "auto"
        self.manual_url = manual_url.strip().rstrip("/")
        self.manual_token = manual_token.strip()
        self.manual_model = manual_model.strip()
        self.health_ttl_sec = health_ttl_sec

        self._lock = threading.RLock()
        self._last_check_ts: float = 0.0
        self._last_online: bool = False
        self._last_latency_ms: Optional[float] = None
        self._last_endpoint: Optional[ColabEndpointInfo] = None
        self._last_error: str = ""

    def resolve_endpoint(self) -> Optional[ColabEndpointInfo]:
        # Prefer fresh Google Drive handshake if present, otherwise fall back to manual URL
        hs = self.drive_sync.read_colab_handshake()
        if hs and hs.url:
            if self.manual_model:
                hs.model = self.manual_model
            return hs
        if self.manual_url:
            return ColabEndpointInfo(
                url=self.manual_url,
                token=self.manual_token,
                model=self.manual_model or "qwen2.5:7b",
                gpu="Tesla T4",
                source="manual",
            )
        return None

    def invalidate_cache(self) -> None:
        with self._lock:
            self._last_check_ts = 0.0
            self._last_online = False

    def check_colab_online(self, force: bool = False) -> Optional[ColabEndpointInfo]:
        """
        Returns the active ColabEndpointInfo if online & healthy (and compute_mode allows Colab),
        otherwise returns None so Pure RAG instantly falls back to local MacBook compute.
        """
        if self.compute_mode == "local_only":
            return None

        with self._lock:
            now = time.time()
            endpoint = self.resolve_endpoint()
            if endpoint is None:
                self._last_online = False
                self._last_endpoint = None
                self._last_error = "No Colab T4 worker active yet (run Pure_RAG_Colab_T4_Worker.ipynb in Colab)"
                return None

            if (
                not force
                and (now - self._last_check_ts) < self.health_ttl_sec
                and self._last_endpoint is not None
                and self._last_endpoint.url == endpoint.url
            ):
                return self._last_endpoint if self._last_online else None

            self._last_check_ts = now
            self._last_endpoint = endpoint

            headers = {}
            if endpoint.token:
                headers["Authorization"] = f"Bearer {endpoint.token}"

            t0 = time.perf_counter()
            try:
                resp = requests.get(
                    f"{endpoint.url}/health",
                    headers=headers,
                    timeout=1.8,
                )
                if resp.status_code == 200:
                    payload = resp.json() if resp.content else {}
                    if payload.get("gpu"):
                        endpoint.gpu = str(payload["gpu"])
                    if payload.get("model") and not self.manual_model:
                        endpoint.model = str(payload["model"])
                    self._last_online = True
                    self._last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self._last_error = ""
                    return endpoint
                self._last_online = False
                self._last_error = f"Colab worker returned HTTP {resp.status_code}"
                return None
            except Exception as exc:
                self._last_online = False
                self._last_latency_ms = None
                self._last_error = f"Offline or Colab T4 worker unreachable ({type(exc).__name__})"
                return None

    def status_dict(self, force_probe: bool = False) -> Dict:
        active_ep = self.check_colab_online(force=force_probe)
        is_colab = active_ep is not None
        return {
            "compute_mode": self.compute_mode,
            "active_compute": "colab_t4" if is_colab else "local_mac",
            "active_compute_label": (
                f"Colab {active_ep.gpu} ({active_ep.model})"
                if is_colab and active_ep
                else "MacBook Local Compute"
            ),
            "colab_online": is_colab,
            "colab_url": active_ep.url if active_ep else (self._last_endpoint.url if self._last_endpoint else ""),
            "colab_gpu": active_ep.gpu if active_ep else "Tesla T4",
            "colab_model": active_ep.model if active_ep else (self._last_endpoint.model if self._last_endpoint else "qwen2.5:7b"),
            "colab_source": active_ep.source if active_ep else None,
            "colab_latency_ms": self._last_latency_ms if is_colab else None,
            "colab_error": "" if is_colab else self._last_error,
            "google_drive": self.drive_sync.status_dict(),
        }
