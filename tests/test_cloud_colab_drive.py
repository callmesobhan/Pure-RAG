"""Tests for Google Drive PDF Auto-Sync and Hybrid Colab T4 / Local Fallback Compute Router."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from purerag.cloud import ColabComputeRouter, GoogleDriveSyncManager, HANDSHAKE_FILENAME
from purerag.config import PureRAGConfig
from purerag.rag.engine import PureRAGEngine


def test_google_drive_pdf_sync_and_removal(tmp_path: Path):
    fake_my_drive = tmp_path / "My Drive"
    fake_my_drive.mkdir()
    local_pdfs = tmp_path / "pdfs"
    local_pdfs.mkdir()
    (local_pdfs / "paper1.md").write_text("# Test Paper\nContent for Colab.", encoding="utf-8")

    mgr = GoogleDriveSyncManager(
        folder_name="pure rag",
        gdrive_root_override=str(fake_my_drive),
        enabled=True,
    )
    res1 = mgr.sync_pdfs_to_drive(local_pdfs)
    assert res1["synced"] is True
    assert "paper1.md" in res1["uploaded"]
    assert (fake_my_drive / "pure rag" / "pdfs" / "paper1.md").exists()

    # Second sync skips unchanged file
    res2 = mgr.sync_pdfs_to_drive(local_pdfs)
    assert "paper1.md" in res2["skipped"]
    assert res2["uploaded"] == []

    # Deletion mirrors to Drive
    assert mgr.remove_from_drive("paper1.md") is True
    assert not (fake_my_drive / "pure rag" / "pdfs" / "paper1.md").exists()


def test_colab_router_online_vs_offline_fallback(tmp_path: Path):
    fake_my_drive = tmp_path / "My Drive"
    app_dir = fake_my_drive / "pure rag"
    app_dir.mkdir(parents=True)
    (app_dir / HANDSHAKE_FILENAME).write_text(
        json.dumps(
            {
                "url": "https://fake-colab-t4.trycloudflare.com",
                "token": "secret123",
                "gpu": "Tesla T4",
                "model": "qwen2.5:7b",
            }
        ),
        encoding="utf-8",
    )

    mgr = GoogleDriveSyncManager(
        folder_name="pure rag",
        gdrive_root_override=str(fake_my_drive),
        enabled=True,
    )
    router = ColabComputeRouter(drive_sync=mgr, compute_mode="auto")

    # 1. Online & healthy -> routes to Colab T4 GPU
    mock_ok = MagicMock()
    mock_ok.status_code = 200
    mock_ok.content = b'{"status":"ok","gpu":"Tesla T4","model":"qwen2.5:7b"}'
    mock_ok.json.return_value = {"status": "ok", "gpu": "Tesla T4", "model": "qwen2.5:7b"}

    with patch("purerag.cloud.requests.get", return_value=mock_ok):
        st_online = router.status_dict(force_probe=True)
        assert st_online["colab_online"] is True
        assert st_online["active_compute"] == "colab_t4"

    # 2. Offline / network exception -> automatically falls back to MacBook Local compute
    with patch("purerag.cloud.requests.get", side_effect=ConnectionError("offline")):
        st_offline = router.status_dict(force_probe=True)
        assert st_offline["colab_online"] is False
        assert st_offline["active_compute"] == "local_mac"

    # 3. End-to-end PureRAGEngine query uses Colab when online, falls back seamlessly when offline
    local_pdfs = tmp_path / "pdfs"
    local_data = tmp_path / "data"
    local_pdfs.mkdir()
    local_data.mkdir()
    (local_pdfs / "notes.md").write_text(
        "# Radiation Physics\nPair production requires photon energy above 1.022 MeV.",
        encoding="utf-8",
    )

    cfg = PureRAGConfig(
        pdfs_dir=str(local_pdfs),
        data_dir=str(local_data),
        llm_provider="extractive_fallback",
        embedding_backend="hashed_ngram",
        gdrive_root_override=str(fake_my_drive),
        gdrive_folder_name="pure rag",
        gdrive_sync_enabled=True,
        compute_mode="auto",
    )
    engine = PureRAGEngine(cfg)
    engine.scan_and_ingest()
    assert (fake_my_drive / "pure rag" / "pdfs" / "notes.md").exists()

    mock_chat_resp = MagicMock()
    mock_chat_resp.status_code = 200
    mock_chat_resp.json.return_value = {
        "message": {"content": "Pair production requires a photon energy above 1.022 MeV [1]."}
    }
    with patch("purerag.cloud.requests.get", return_value=mock_ok), patch(
        "purerag.rag.generator.requests.post", return_value=mock_chat_resp
    ):
        res_gpu = engine.query("What is the pair production threshold?")
        assert res_gpu["pipeline_metrics"]["generator"] == "colab_t4:qwen2.5:7b"

    # Now go offline -> falls back cleanly to local compute without error
    with patch("purerag.cloud.requests.get", side_effect=ConnectionError("offline")):
        engine.colab_router.invalidate_cache()
        res_local = engine.query("What is the pair production threshold?")
        assert res_local["pipeline_metrics"]["generator"] == "extractive_synthesizer"
        assert "1.022 MeV" in res_local["answer"]
