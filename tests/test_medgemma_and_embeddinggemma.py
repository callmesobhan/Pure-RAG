"""Offline unit tests for EmbeddingGemma (prefixes, batching, MRL) & MedGemma 2 clinical assist."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfWriter

from purerag.config import PureRAGConfig
from purerag.hardware import discover_local_models
from purerag.rag.audit import CounterEvidenceItem
from purerag.rag.engine import PureRAGEngine
from purerag.rag.medgemma_assist import (
    OllamaMedGemmaClient,
    expand_medical_query_with_medgemma,
    verify_counter_evidence_with_medgemma,
)
from purerag.rag.retriever import LocalEmbedder, _format_text_for_embedder


def test_embeddinggemma_asymmetric_prefixes_and_mrl_truncation() -> None:
    q_fmt = _format_text_for_embedder("embeddinggemma", "kidney dose limit", is_query=True)
    assert q_fmt == "task: search result | query: kidney dose limit"

    doc_chunk = "[Document: eanm.pdf | Page 4 | Section: Kidneys]\nMean kidney absorbed dose limit is 23 Gy."
    d_fmt = _format_text_for_embedder("embeddinggemma", doc_chunk, is_query=False)
    assert d_fmt == "title: eanm.pdf - Kidneys | text: Mean kidney absorbed dose limit is 23 Gy."

    captured: list[str] = []

    def fake_ollama_embed(texts: list[str], model: str) -> np.ndarray:
        assert model == "embeddinggemma"
        captured.extend(texts)
        rng = np.random.default_rng(7)
        return rng.normal(size=(len(texts), 768)).astype(np.float32)

    embedder = LocalEmbedder(
        backend="ollama",
        model_name="embeddinggemma",
        mrl_dim=256,
        ollama_embed_fn=fake_ollama_embed,
    )
    assert embedder.active_backend == "ollama:embeddinggemma"
    vecs = embedder.embed_texts([doc_chunk], is_query=False)
    qvec = embedder.embed_texts(["kidney dose limit"], is_query=True)
    assert vecs.shape == (1, 256)
    assert qvec.shape == (1, 256)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(qvec, axis=1), 1.0, atol=1e-5)
    assert captured[0].startswith("title: eanm.pdf - Kidneys | text:")
    assert captured[1].startswith("task: search result | query:")


def test_hardware_discovery_prioritizes_embeddinggemma_and_scores_medgemma2() -> None:
    disc = discover_local_models(
        ollama_models=["nomic-embed-text:latest", "embeddinggemma:latest", "medgemma2:latest"],
        ram_total_gb=16.0,
    )
    assert disc.best_local_embedder == "embeddinggemma:latest"
    assert disc.best_local_embedder_backend == "ollama"
    assert disc.best_local_llm == "medgemma2:latest"


def test_medgemma_query_expansion_and_nli_counter_evidence_filtering() -> None:
    def fake_expand(_msgs: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "expanded_terms": [
                            "peptide receptor radionuclide therapy",
                            "lutetium-177 DOTATATE",
                            "renal toxicity",
                        ]
                    }
                )
            }
        }

    exp = expand_medical_query_with_medgemma(
        "PRRT nephrotoxicity threshold?",
        client=OllamaMedGemmaClient(chat_fn=fake_expand),
    )
    assert "peptide receptor radionuclide therapy" in exp.search_query
    assert "PRRT nephrotoxicity threshold?" in exp.search_query

    candidates = [
        CounterEvidenceItem(
            rank=1,
            kind="numeric_discrepancy",
            chunk_id="c1",
            filename="cord.md",
            page_number=2,
            section_path="Spinal Cord",
            counter_score=0.72,
            topic_overlap=0.5,
            matched_cues=["45gy vs primary 23gy"],
            reason="Reports differing quantitative value (45gy vs primary 23gy).",
            snippet="Spinal cord maximum point dose must remain below 45 Gy in conventional fractionation.",
        ),
        CounterEvidenceItem(
            rank=2,
            kind="negation_or_contraindication",
            chunk_id="c2",
            filename="renal.md",
            page_number=5,
            section_path="Contraindications",
            counter_score=0.80,
            topic_overlap=0.7,
            matched_cues=["contraindicated"],
            reason="Explicit restriction.",
            snippet="Lu-177 PRRT is contraindicated without amino acid infusion and if eGFR < 30 mL/min.",
        ),
    ]

    def fake_nli(msgs: list[dict[str, Any]]) -> dict[str, Any]:
        user = msgs[-1]["content"]
        if "Spinal cord" in user:
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "verdict": "FALSE_POSITIVE",
                            "rationale": "Different organ (spinal cord vs kidneys).",
                        }
                    )
                }
            }
        return {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "CAVEAT_OR_LIMITATION",
                        "rationale": "Adds renal contraindication and amino acid requirement.",
                    }
                )
            }
        }

    verified = verify_counter_evidence_with_medgemma(
        question="What is the Lu-177 kidney dose limit?",
        primary_text="Kidney mean absorbed dose limit for Lu-177 DOTATATE is 23 Gy.",
        candidates=candidates,
        client=OllamaMedGemmaClient(chat_fn=fake_nli),
    )
    assert len(verified) == 1
    assert verified[0].item.filename == "renal.md"
    assert verified[0].verdict == "CAVEAT_OR_LIMITATION"


def test_medgemma_multimodal_blind_spot_healing_recovers_scanned_pdf(tmp_path: Path) -> None:
    pdfs_dir = tmp_path / "pdfs"
    data_dir = tmp_path / "data"
    pdfs_dir.mkdir()
    data_dir.mkdir()

    # Create a real image-only/blank 1-page PDF (0 extractable text)
    pdf_path = pdfs_dir / "scanned_constraints.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(pdf_path, "wb") as fh:
        writer.write(fh)

    cfg = PureRAGConfig(
        pdfs_dir=str(pdfs_dir),
        data_dir=str(data_dir),
        llm_provider="extractive_fallback",
        embedding_backend="hashed_ngram",
        setup_approved=False,
    )
    engine = PureRAGEngine(cfg)
    engine.scan_and_ingest()
    assert len(engine.chunks) == 0

    cert_before = engine.blind_spot_certificate()
    assert cert_before.overall_coverage_pct == 0.0
    assert cert_before.blind_spot_pages == 1

    seen_images: list[int] = []

    def fake_vision(msgs: list[dict[str, Any]]) -> dict[str, Any]:
        imgs = msgs[-1].get("images") or []
        seen_images.append(len(imgs))
        return {
            "message": {
                "content": (
                    "# OAR Dose Constraints\n\n"
                    "| Organ | Constraint |\n"
                    "| --- | --- |\n"
                    "| Spinal Cord | Dmax <= 45 Gy |\n"
                    "| Kidneys (Lu-177 PRRT) | Mean dose <= 23 Gy |\n"
                )
            }
        }

    report = engine.heal_blind_spots_with_medgemma(
        page_images={("scanned_constraints.pdf", 1): b"\x89PNG\r\n\x1a\nfake"},
        medgemma_client=OllamaMedGemmaClient(chat_fn=fake_vision),
    )
    assert seen_images == [1]
    assert report["pages_healed"] == 1
    assert report["coverage_before_pct"] == 0.0
    assert report["coverage_after_pct"] == 100.0
    assert len(engine.chunks) >= 1

    res = engine.query("What is the Spinal Cord Dmax constraint?", top_k=2)
    assert res["citations"][0]["filename"] == "scanned_constraints.pdf"
    assert "45 Gy" in res["citations"][0]["full_text"]
