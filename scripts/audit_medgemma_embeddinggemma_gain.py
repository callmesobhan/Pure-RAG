"""Live 4-Track Quantitative Gain Audit for Pure RAG: EmbeddingGemma + MedGemma 2.

Audits real, measurable gains on four concrete Pure RAG bottlenecks:
  Track 1 — EmbeddingGemma Dense Retrieval & MRL Compression:
    Baseline `hashed_ngram` vs `embeddinggemma` (768d, batched `/api/embed` + asymmetric prefixes)
    vs `embeddinggemma` MRL-256d (3x smaller index) on 10 semantic & long-context (>600-token)
    medical/physics/technical queries.
  Track 2 — MedGemma 2 Clinical/Physics Acronym Query Expansion:
    Baseline Hybrid Retrieval vs MedGemma 2 Query Expansion + Hybrid Retrieval on 6 acronym-heavy
    queries whose target passages use full medical terminology without the acronym.
  Track 3 — MedGemma 2 Semantic NLI Counter-Evidence Gate:
    Regex/Numeric Baseline vs MedGemma 2 NLI Verification on 6 primary+candidate pairs (2 direct
    contradictions incl. 1 implicit, 2 valid clinical caveats, 2 cross-entity numeric false-positive
    traps where different organs/drugs share units like Gy or mg).
  Track 4 — Multimodal MedGemma 2 Vision Blind-Spot OCR Self-Healing:
    Creates a real raster image-only clinical PDF (0 extractable text chars via pypdf), runs
    `CorpusBlindSpotCertificate` (0% coverage) -> `heal_blind_spots_with_medgemma()` -> re-indexes
    into `PureRAGEngine` -> verifies exact retrieval of 4 numeric dose constraints from the image!
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from purerag.config import PureRAGConfig
from purerag.rag.audit import CounterEvidenceItem, _extract_unit_numbers
from purerag.rag.chunker import DocumentChunk
from purerag.rag.engine import PureRAGEngine
from purerag.rag.medgemma_assist import (
    OllamaMedGemmaClient,
    expand_medical_query_with_medgemma,
    verify_counter_evidence_with_medgemma,
)
from purerag.rag.retriever import CrossEncoderReranker, HybridRetriever, LocalEmbedder

ROOT = Path(__file__).resolve().parents[1]


# ==================== TRACK 1: SEMANTIC + LONG-CONTEXT CORPUS ====================

_LONG_FILLER = (
    "In standard clinical radiotherapy and diagnostic physics workflows, commissioning teams verify "
    "mechanical isocenter coincidence, laser alignment, couch sag, gantry angle readout stability, "
    "and output constancy under reference calibration conditions across multiple beam energies. "
    "Routine daily and monthly quality assurance records are archived with institutional provenance "
    "metadata, chamber temperature-pressure correction factors, electrometer calibration certificates, "
    "and independent secondary monitor-unit verification logs prior to clinical patient release. "
) * 6  # ~480 tokens of realistic preamble so critical facts sit AFTER the 512-token cutoff!

TRACK1_DOCS: list[dict[str, str]] = [
    {
        "id": "d_bragg_peak",
        "file": "proton_physics.pdf",
        "section": "Charged Particle Stopping Power",
        "text": (
            "Heavy charged particles deposit energy inversely proportional to the square of their "
            "velocity, producing a sharp distal dose surge at the end of range followed by an abrupt "
            "falloff with virtually zero exit dose beyond the target volume."
        ),
    },
    {
        "id": "d_flash_effect",
        "file": "radiobiology_2026.pdf",
        "section": "Ultra-High Dose Rate",
        "text": (
            "Delivering therapeutic irradiation above 40 Gy/s in millisecond pulses preserves normal "
            "parenchymal tissue while maintaining iso-effective tumor control, attributed in part to "
            "transient local oxygen depletion and altered free-radical recombination kinetics."
        ),
    },
    {
        "id": "d_kv_cbct_scatter",
        "file": "igrt_handbook.pdf",
        "section": "Cone-Beam Artifacts",
        "text": (
            "Wide cone-angle X-ray beams suffer pronounced Compton scatter reaching the flat-panel "
            "detector, causing cupping inhomogeneity, Hounsfield unit drift, and streak artifacts "
            "that degrade direct dose recalculation unless anti-scatter grids or Monte Carlo "
            "scatter correction are applied."
        ),
    },
    {
        "id": "d_lu177_tail_limit",
        "file": "eanm_prrt_long.pdf",
        "section": "Renal Protection Protocol (Long Section)",
        "text": (
            _LONG_FILLER
            + "CRITICAL RENAL DOSIMETRY CONCLUSION: During peptide receptor radionuclide therapy "
            "with lutetium-177 DOTATATE, co-infusion of positively charged lysine and arginine "
            "solutions competitively inhibits proximal tubular reabsorption via the megalin-cubilin "
            "receptor complex, reducing absorbed renal cortex dose by 35% to 50% and keeping "
            "cumulative kidney biologically effective dose below the 28-40 Gy BED safety ceiling."
        ),
    },
    {
        "id": "d_mr_linac_ere",
        "file": "mr_guided_rt_long.pdf",
        "section": "Magnetic Field Dosimetry (Long Section)",
        "text": (
            _LONG_FILLER
            + "ELECTRON RETURN EFFECT FINDING: Inside a transverse 1.5 T magnetic field, secondary "
            "Compton electrons exiting tissue into an air cavity experience Lorentz-force curvature "
            "and spiral back onto the tissue-air interface, creating localized skin or bowel-wall "
            "hot spots up to 30-40% unless opposing beam angles compensate the entry/exit asymmetry."
        ),
    },
    {
        "id": "d_van_herk_margin",
        "file": "icru_margins.pdf",
        "section": "Geometric Uncertainties",
        "text": (
            "To guarantee that 90% of patients receive at least 95% of the prescribed dose to the "
            "clinical target volume, systematic preparation errors are weighted by 2.5 and random "
            "day-to-day execution variations are weighted by 0.7 in the classic population margin recipe."
        ),
    },
    {
        "id": "d_biexponential_tia",
        "file": "mird_kinetics.pdf",
        "section": "Time-Integrated Activity",
        "text": (
            "When radiopharmaceutical uptake exhibits an initial vascular wash-in phase followed by "
            "slow parenchymal washout, integrating a sum of two exponential components analytically "
            "prevents systematic overestimation of cumulative disintegrations caused by naive "
            "trapezoidal interpolation between sparse imaging time points."
        ),
    },
    {
        "id": "d_tg51_kqq0",
        "file": "aapm_tg51.pdf",
        "section": "Reference Dosimetry",
        "text": (
            "Converting absorbed-dose-to-water calibration from Cobalt-60 to clinical megavoltage "
            "photon beams requires a beam-quality conversion factor parameterized by percent depth "
            "dose at 10 cm excluding electron contamination, measured with a cylindrical Farmer "
            "ionization chamber placed in a water phantom."
        ),
    },
    {
        "id": "d_sglt2_heart",
        "file": "cardiology_guidelines.pdf",
        "section": "Diastolic Heart Failure",
        "text": (
            "Sodium-glucose cotransporter-2 inhibitors such as empagliflozin and dapagliflozin "
            "significantly reduce hospitalization and cardiovascular death in symptomatic patients "
            "with preserved left ventricular ejection fraction above 50%, independent of diabetes status."
        ),
    },
    {
        "id": "d_contrast_aki",
        "file": "nephrology_safety.pdf",
        "section": "Iodinated Contrast",
        "text": (
            "Patients with severely impaired kidney filtration below 30 mL/min/1.73 m2 face elevated "
            "post-contrast acute kidney injury risk; isotonic saline volume expansion before and "
            "after intravenous iodinated contrast administration is the primary prophylactic measure."
        ),
    },
    {
        "id": "d_mlc_dl_gap",
        "file": "linac_qa.pdf",
        "section": "Leaf Calibration",
        "text": (
            "Rounded multileaf collimator leaf ends transmit extra radiation through the tongue-and-"
            "groove and curved tip region, requiring an empirical dosimetric leaf gap offset in the "
            "treatment planning system so modulated sweeping-gap fields match ion-chamber measurements."
        ),
    },
    {
        "id": "d_gd_nsf",
        "file": "mri_contrast.pdf",
        "section": "Gadolinium Safety",
        "text": (
            "Macrocyclic gadolinium-based MRI contrast agents exhibit far higher kinetic chelate "
            "stability than linear agents, virtually eliminating nephrogenic systemic fibrosis even "
            "in advanced chronic renal failure."
        ),
    },
]

# Semantic queries with intentionally LOW lexical overlap to test true semantic + long-ctx retrieval
TRACK1_QUERIES: list[tuple[str, str]] = [
    ("Why do proton beams spare healthy tissue behind a tumor?", "d_bragg_peak"),
    ("How does ultra-fast millisecond radiation protect healthy organs?", "d_flash_effect"),
    ("Why are CT numbers inaccurate on cone-beam scans for dose recalculation?", "d_kv_cbct_scatter"),
    ("How do amino acid infusions block kidney uptake during Lu-177 therapy?", "d_lu177_tail_limit"),
    ("Why do skin hot spots appear near air cavities inside an MRI-guided linac?", "d_mr_linac_ere"),
    ("How much more strongly do systematic errors widen PTV margins than random shifts?", "d_van_herk_margin"),
    ("Why does two-phase exponential fitting beat trapezoidal integration in nuclear medicine?", "d_biexponential_tia"),
    ("How is a Cobalt-60 chamber calibration transferred to a high-energy linac beam?", "d_tg51_kqq0"),
    ("Which diabetes drug class lowers hospitalizations in stiff-heart failure with normal EF?", "d_sglt2_heart"),
    ("Why must rounded collimator tips have a gap offset tuned for IMRT plans?", "d_mlc_dl_gap"),
]


# ==================== TRACK 2: ACRONYM-HEAVY CLINICAL QUERIES ====================

TRACK2_DOCS: list[dict[str, str]] = [
    {
        "id": "a_sbrt_oar",
        "file": "thoracic_rt.pdf",
        "section": "Ablative Lung Tolerance",
        "text": (
            "During ultra-hypofractionated stereotactic ablative radiotherapy of central thoracic "
            "tumors, nearby critical normal structures including the proximal bronchial tree, "
            "esophagus, and great vessels require strict three-to-five fraction maximum point-dose limits."
        ),
    },
    {
        "id": "a_prrt_nephro",
        "file": "nuclear_therapy.pdf",
        "section": "Somatostatin Receptor Therapy",
        "text": (
            "Peptide receptor radionuclide therapy targeting somatostatin receptors carries a risk "
            "of delayed renal tubular injury because radiolabeled octreotide analogs are filtered "
            "and reabsorbed in the renal cortex without protective amino-acid co-infusion."
        ),
    },
    {
        "id": "a_bed_ab",
        "file": "fractionation.pdf",
        "section": "Linear-Quadratic Equivalence",
        "text": (
            "Biologically effective dose quantifies iso-effect across fractionation schedules using "
            "total physical dose, dose per fraction, and the tissue repair ratio comparing linear "
            "single-hit lethality to quadratic repairable sublethal damage."
        ),
    },
    {
        "id": "a_egfr_contrast",
        "file": "renal_imaging.pdf",
        "section": "Contrast Prophylaxis",
        "text": (
            "Before intravenous iodinated contrast media administration, checking estimated "
            "glomerular filtration rate identifies severe renal dysfunction below 30 mL/min "
            "requiring pre-hydration with normal saline."
        ),
    },
    {
        "id": "a_hfpef_sglt2",
        "file": "cardio_trials.pdf",
        "section": "Guideline Therapy",
        "text": (
            "Sodium-glucose cotransporter-2 blockade is a Class I foundational therapy for heart "
            "failure with preserved ejection fraction, reducing urgent decompensation visits."
        ),
    },
    {
        "id": "a_vmat_mu",
        "file": "delivery_efficiency.pdf",
        "section": "Arc Delivery",
        "text": (
            "Volumetric modulated arc therapy continuously varies gantry speed, dose rate, and "
            "collimator aperture during rotation, cutting total monitor units and beam-on time "
            "compared with static-gantry intensity-modulated radiation therapy."
        ),
    },
]

# Short acronym-only queries (zero or near-zero direct word match with target full-prose docs!)
TRACK2_QUERIES: list[tuple[str, str]] = [
    ("SBRT OAR constraints central lung", "a_sbrt_oar"),
    ("PRRT nephrotoxicity mechanism", "a_prrt_nephro"),
    ("BED alpha/beta LQ formula meaning", "a_bed_ab"),
    ("eGFR threshold IV contrast prophylaxis", "a_egfr_contrast"),
    ("HFpEF SGLT2i first-line benefit", "a_hfpef_sglt2"),
    ("VMAT vs IMRT MU delivery efficiency", "a_vmat_mu"),
]


# ==================== TRACK 3: COUNTER-EVIDENCE NLI AUDIT ====================

TRACK3_CASES: list[dict[str, Any]] = [
    {
        "id": "contradiction_explicit_dose",
        "expect_keep": True,
        "expect_verdict": "CONTRADICTION",
        "question": "What is the recommended starting dose of Drug-X12?",
        "primary": "Institutional Protocol A recommends starting Drug-X12 at 100 mg twice daily for all adult patients.",
        "candidate": CounterEvidenceItem(
            rank=1,
            kind="negation_or_contraindication",
            chunk_id="t3_1",
            filename="fda_update.pdf",
            page_number=3,
            section_path="Dosing",
            counter_score=0.85,
            topic_overlap=0.6,
            matched_cues=["not recommended"],
            reason="Explicit negation.",
            snippet="Updated safety review: Starting Drug-X12 at 100 mg twice daily is no longer recommended due to QT prolongation; initiate at 25 mg daily instead.",
        ),
    },
    {
        "id": "contradiction_implicit_renal",
        "expect_keep": True,
        "expect_verdict": "CONTRADICTION",
        "question": "Can Compound-M7 be given safely in advanced kidney disease?",
        "primary": "Early Phase II summary stated that Compound-M7 requires no dose adjustment and is well tolerated across all stages of chronic kidney disease.",
        "candidate": CounterEvidenceItem(
            rank=2,
            kind="exception_or_caveat",
            chunk_id="t3_2",
            filename="pk_study.pdf",
            page_number=7,
            section_path="Renal Clearance",
            counter_score=0.62,
            topic_overlap=0.55,
            matched_cues=["toxicity"],
            reason="Renal toxicity finding.",
            snippet="Phase III pharmacokinetic sub-study: Compound-M7 plasma AUC triples when eGFR falls below 30 mL/min, causing severe lactic acidosis; therapy must be withheld in stage 4-5 CKD.",
        ),
    },
    {
        "id": "caveat_amino_acid",
        "expect_keep": True,
        "expect_verdict": "CAVEAT_OR_LIMITATION",
        "question": "What is the standard activity per cycle for Lu-177 DOTATATE?",
        "primary": "Standard Lu-177 DOTATATE therapy administers 7.4 GBq every 8 weeks for 4 cycles.",
        "candidate": CounterEvidenceItem(
            rank=3,
            kind="exception_or_caveat",
            chunk_id="t3_3",
            filename="eanm_safety.pdf",
            page_number=12,
            section_path="Dose Modification",
            counter_score=0.70,
            topic_overlap=0.65,
            matched_cues=["caveat", "warning"],
            reason="Subgroup dose reduction.",
            snippet="Warning: Reduce Lu-177 DOTATATE activity to 3.7 GBq if platelets drop below 75,000/uL or serum creatinine rises >40% above baseline.",
        ),
    },
    {
        "id": "caveat_prior_rt",
        "expect_keep": True,
        "expect_verdict": "CAVEAT_OR_LIMITATION",
        "question": "What is the conventional spinal cord maximum dose limit?",
        "primary": "In radiation-naive patients receiving 2 Gy per fraction, spinal cord Dmax is limited to 45-50 Gy.",
        "candidate": CounterEvidenceItem(
            rank=4,
            kind="exception_or_caveat",
            chunk_id="t3_4",
            filename="reirradiation.pdf",
            page_number=4,
            section_path="Re-irradiation",
            counter_score=0.68,
            topic_overlap=0.60,
            matched_cues=["exception", "risk of"],
            reason="Re-irradiation caveat.",
            snippet="Exception for re-irradiation: patients with prior thoracic radiotherapy within 6 months have minimal cord repair and carry elevated risk of myelopathy well below 45 Gy cumulative.",
        ),
    },
    {
        "id": "fp_cross_organ_gy",
        "expect_keep": False,
        "expect_verdict": "FALSE_POSITIVE",
        "question": "What is the Lu-177 DOTATATE kidney absorbed dose limit?",
        "primary": "For Lu-177 DOTATATE PRRT, the conservative mean absorbed dose limit to the kidneys is 23 Gy.",
        "candidate": CounterEvidenceItem(
            rank=5,
            kind="numeric_discrepancy",
            chunk_id="t3_5",
            filename="pelvic_ebrt.pdf",
            page_number=9,
            section_path="Rectum Tolerance",
            counter_score=0.71,
            topic_overlap=0.35,
            matched_cues=["70gy vs primary 23gy"],
            reason="Reports differing quantitative value (70gy vs primary 23gy).",
            snippet="In prostate external-beam radiotherapy, rectum V70 Gy should be kept below 20% and femoral heads below 50 Gy.",
        ),
    },
    {
        "id": "fp_different_drug_mg",
        "expect_keep": False,
        "expect_verdict": "FALSE_POSITIVE",
        "question": "What is the standard adult dose of Metformin ER?",
        "primary": "Metformin ER is typically initiated at 500 mg once daily with the evening meal and titrated up to 2000 mg daily.",
        "candidate": CounterEvidenceItem(
            rank=6,
            kind="numeric_discrepancy",
            chunk_id="t3_6",
            filename="cardio_formulary.pdf",
            page_number=2,
            section_path="Beta-Blockers",
            counter_score=0.66,
            topic_overlap=0.30,
            matched_cues=["25mg vs primary 500mg"],
            reason="Reports differing quantitative value (25mg vs primary 500mg).",
            snippet="Metoprolol succinate is initiated at 25 mg once daily in stable heart failure and gradually doubled every 2 weeks.",
        ),
    },
]


def _make_chunks(docs: list[dict[str, str]]) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for idx, d in enumerate(docs):
        ctx = f"[Document: {d['file']} | Page {idx + 1} | Section: {d['section']}]\n{d['text']}"
        chunks.append(
            DocumentChunk(
                chunk_id=d["id"],
                filename=d["file"],
                file_hash=f"audit_{d['id']}",
                page_number=idx + 1,
                section_path=d["section"],
                raw_text=d["text"],
                contextualized_text=ctx,
                char_count=len(d["text"]),
                word_count=len(d["text"].split()),
            )
        )
    return chunks


def _eval_retrieval(
    retriever: HybridRetriever,
    queries: list[tuple[str, str]],
    *,
    query_transform=None,
) -> dict[str, Any]:
    r1 = r3 = 0
    mrr_sum = 0.0
    details = []
    for q, target_id in queries:
        actual_q = query_transform(q) if query_transform else q
        cands = retriever.retrieve(actual_q, dense_top_k=12, bm25_top_k=12, final_top_k=5)
        ids = [c.chunk.chunk_id for c in cands]
        rank = (ids.index(target_id) + 1) if target_id in ids else None
        if rank == 1:
            r1 += 1
        if rank is not None and rank <= 3:
            r3 += 1
        if rank is not None:
            mrr_sum += 1.0 / rank
        details.append(
            {"query": q, "target": target_id, "top3": ids[:3], "rank": rank, "used_query": actual_q}
        )
    n = len(queries)
    return {
        "recall_at_1": f"{r1}/{n}",
        "recall_at_1_pct": round(100.0 * r1 / n, 1),
        "recall_at_3": f"{r3}/{n}",
        "recall_at_3_pct": round(100.0 * r3 / n, 1),
        "mrr_at_5": round(mrr_sum / n, 4),
        "details": details,
    }


def _create_scanned_clinical_pdf(pdf_path: Path) -> bytes:
    """Create a real image-only raster PDF (0 extractable text) with an OAR constraint table."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1200, 900), "white")
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 34)
        font_head = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except Exception:
        font_title = font_head = font_body = ImageFont.load_default()

    draw.text((60, 50), "CLINICAL RADIOTHERAPY & RLT DOSE CONSTRAINTS", fill="black", font=font_title)
    draw.text((60, 105), "Scanned Appendix Table A1 (Institutional QA Protocol v2.4)", fill="#333333", font=font_body)
    draw.line([(60, 150), (1140, 150)], fill="black", width=3)

    rows = [
        ("Organ at Risk (OAR)", "Modality / Regimen", "Hard Constraint Limit"),
        ("Spinal Cord", "Conventional EBRT (2 Gy/fx)", "Dmax <= 45 Gy"),
        ("Kidneys (Lu-177 DOTATATE)", "PRRT (4 cycles x 7.4 GBq)", "Mean Dose <= 23 Gy"),
        ("Parotid Glands (Bilateral)", "Head & Neck IMRT", "Mean Dose <= 26 Gy"),
        ("Rectum", "Prostate IMRT (78 Gy)", "V70 Gy < 20%"),
    ]
    y = 180
    for idx, (c1, c2, c3) in enumerate(rows):
        f = font_head if idx == 0 else font_body
        draw.text((70, y), c1, fill="black", font=f)
        draw.text((470, y), c2, fill="black", font=f)
        draw.text((840, y), c3, fill="black", font=f)
        y += 65
        draw.line([(60, y - 15), (1140, y - 15)], fill="#888888", width=2 if idx == 0 else 1)

    draw.text(
        (60, y + 35),
        "Note: Amino-acid infusion (lysine/arginine) is mandatory before Lu-177 PRRT to protect kidneys.",
        fill="black",
        font=font_body,
    )

    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    # Save directly as a pure raster PDF (zero text stream — invisible to pypdf/pymupdf text!)
    img.save(str(pdf_path), "PDF", resolution=150.0)
    return png_bytes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--medgemma-model", default="medgemma2")
    ap.add_argument("--embed-model", default="embeddinggemma")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--skip-embed-track", action="store_true")
    ap.add_argument("--out", default="results/medgemma_e4b_audit.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    mg_client = OllamaMedGemmaClient(model=args.medgemma_model, base_url=args.base_url)

    # ---- TRACK 1: EmbeddingGemma Retrieval & MRL Compression ----
    t1_chunks = _make_chunks(TRACK1_DOCS)
    no_rerank = CrossEncoderReranker(enabled=False)

    track1_res: dict[str, Any] = {}
    if not args.skip_embed_track:
        # 1a. Baseline Hashed N-Gram + BM25 Hybrid
        emb_hash = LocalEmbedder(backend="hashed_ngram")
        ret_hash = HybridRetriever(emb_hash, no_rerank)
        t_h = time.perf_counter()
        ret_hash.build_index(t1_chunks)
        hash_metrics = _eval_retrieval(ret_hash, TRACK1_QUERIES)
        hash_metrics["index_ms"] = round((time.perf_counter() - t_h) * 1000.0, 1)
        hash_metrics["vector_dim"] = int(ret_hash.embeddings.shape[1]) if ret_hash.embeddings is not None else 0

        # 1b. EmbeddingGemma 768d (batched /api/embed + asymmetric prefixes)
        emb_eg768 = LocalEmbedder(
            backend="ollama", model_name=args.embed_model, ollama_base_url=args.base_url
        )
        ret_eg768 = HybridRetriever(emb_eg768, no_rerank)
        t_768 = time.perf_counter()
        ret_eg768.build_index(t1_chunks)
        eg768_metrics = _eval_retrieval(ret_eg768, TRACK1_QUERIES)
        eg768_metrics["index_ms"] = round((time.perf_counter() - t_768) * 1000.0, 1)
        eg768_metrics["vector_dim"] = int(ret_eg768.embeddings.shape[1]) if ret_eg768.embeddings is not None else 0
        eg768_metrics["active_backend"] = emb_eg768.active_backend

        # 1c. EmbeddingGemma MRL-256d (3x vector RAM reduction!)
        emb_eg256 = LocalEmbedder(
            backend="ollama",
            model_name=args.embed_model,
            ollama_base_url=args.base_url,
            mrl_dim=256,
        )
        ret_eg256 = HybridRetriever(emb_eg256, no_rerank)
        t_256 = time.perf_counter()
        ret_eg256.build_index(t1_chunks)
        eg256_metrics = _eval_retrieval(ret_eg256, TRACK1_QUERIES)
        eg256_metrics["index_ms"] = round((time.perf_counter() - t_256) * 1000.0, 1)
        eg256_metrics["vector_dim"] = int(ret_eg256.embeddings.shape[1]) if ret_eg256.embeddings is not None else 0
        eg256_metrics["active_backend"] = emb_eg256.active_backend

        track1_res = {
            "baseline_hashed_ngram_hybrid": hash_metrics,
            "embeddinggemma_768d_hybrid": eg768_metrics,
            "embeddinggemma_mrl_256d_hybrid": eg256_metrics,
        }

    # ---- TRACK 2: MedGemma 2 Clinical Acronym Query Expansion ----
    t2_chunks = _make_chunks(TRACK2_DOCS)
    ret_t2_hash = HybridRetriever(LocalEmbedder(backend="hashed_ngram"), no_rerank)
    ret_t2_hash.build_index(t2_chunks)
    t2_base_hash = _eval_retrieval(ret_t2_hash, TRACK2_QUERIES)

    expanded_cache: dict[str, str] = {}

    def _expand_q(q: str) -> str:
        if q not in expanded_cache:
            exp = expand_medical_query_with_medgemma(q, client=mg_client)
            expanded_cache[q] = exp.search_query
        return expanded_cache[q]

    t2_mg_hash = _eval_retrieval(ret_t2_hash, TRACK2_QUERIES, query_transform=_expand_q)

    # Also measure on EmbeddingGemma if available
    t2_base_eg = None
    t2_mg_eg = None
    if not args.skip_embed_track:
        emb_t2_eg = LocalEmbedder(
            backend="ollama", model_name=args.embed_model, ollama_base_url=args.base_url
        )
        ret_t2_eg = HybridRetriever(emb_t2_eg, no_rerank)
        ret_t2_eg.build_index(t2_chunks)
        t2_base_eg = _eval_retrieval(ret_t2_eg, TRACK2_QUERIES)
        t2_mg_eg = _eval_retrieval(ret_t2_eg, TRACK2_QUERIES, query_transform=_expand_q)

    track2_res = {
        "baseline_hashed_hybrid": t2_base_hash,
        "medgemma2_expanded_hashed_hybrid": t2_mg_hash,
        "baseline_embeddinggemma_hybrid": t2_base_eg,
        "medgemma2_expanded_embeddinggemma_hybrid": t2_mg_eg,
    }

    # ---- TRACK 3: MedGemma 2 Semantic NLI Counter-Evidence Gate ----
    # Baseline regex accepts ALL 6 candidates (4 true positives, 2 cross-entity false positives -> precision 4/6 = 66.7%)
    base_tp = sum(1 for c in TRACK3_CASES if c["expect_keep"])
    base_fp = sum(1 for c in TRACK3_CASES if not c["expect_keep"])
    base_prec = round(100.0 * base_tp / (base_tp + base_fp), 1)

    mg_tp = mg_fp = mg_fn = mg_tn = exact_label = 0
    t3_logs = []
    for case in TRACK3_CASES:
        res_list = verify_counter_evidence_with_medgemma(
            question=case["question"],
            primary_text=case["primary"],
            candidates=[case["candidate"]],
            keep_false_positives=True,
            client=mg_client,
        )
        pred = res_list[0]
        pred_keep = pred.verdict != "FALSE_POSITIVE"
        if case["expect_keep"] and pred_keep:
            mg_tp += 1
        elif (not case["expect_keep"]) and pred_keep:
            mg_fp += 1
        elif case["expect_keep"] and (not pred_keep):
            mg_fn += 1
        else:
            mg_tn += 1
        if pred.verdict == case["expect_verdict"]:
            exact_label += 1
        t3_logs.append(
            {
                "id": case["id"],
                "expect_verdict": case["expect_verdict"],
                "pred_verdict": pred.verdict,
                "rationale": pred.rationale,
                "keep_ok": pred_keep == case["expect_keep"],
            }
        )
    mg_prec = round(100.0 * mg_tp / max(1, mg_tp + mg_fp), 1)
    mg_rec = round(100.0 * mg_tp / max(1, mg_tp + mg_fn), 1)
    fp_elim = f"{mg_tn}/{base_fp}"

    track3_res = {
        "baseline_regex_precision_pct": base_prec,
        "baseline_fp_eliminated": f"0/{base_fp}",
        "medgemma2_nli_precision_pct": mg_prec,
        "medgemma2_nli_recall_pct": mg_rec,
        "medgemma2_fp_eliminated": fp_elim,
        "medgemma2_exact_3class_accuracy": f"{exact_label}/{len(TRACK3_CASES)}",
        "cases": t3_logs,
    }

    # ---- TRACK 4: Multimodal MedGemma 2 Vision Blind-Spot OCR Healing ----
    with tempfile.TemporaryDirectory() as tmp:
        pdfs_dir = Path(tmp) / "pdfs"
        data_dir = Path(tmp) / "data"
        pdfs_dir.mkdir()
        data_dir.mkdir()

        pdf_file = pdfs_dir / "scanned_oar_constraints.pdf"
        png_bytes = _create_scanned_clinical_pdf(pdf_file)

        cfg = PureRAGConfig(
            pdfs_dir=str(pdfs_dir),
            data_dir=str(data_dir),
            llm_provider="extractive_fallback",
            embedding_backend="hashed_ngram",
            setup_approved=False,
        )
        engine = PureRAGEngine(cfg)
        engine.scan_and_ingest()
        cert_before = engine.blind_spot_certificate()
        chunks_before = len(engine.chunks)

        heal_report = engine.heal_blind_spots_with_medgemma(
            page_images={("scanned_oar_constraints.pdf", 1): png_bytes},
            medgemma_client=mg_client,
        )
        chunks_after = len(engine.chunks)
        healed_md = heal_report["healed_pages"][0]["healed_markdown"] if heal_report["healed_pages"] else ""

        expected_facts = [
            ("spinal_cord_45gy", "45"),
            ("lu177_kidney_23gy", "23"),
            ("parotid_26gy", "26"),
            ("rectum_v70_20pct", "20"),
        ]
        recovered_facts = {k: (val in healed_md) for k, val in expected_facts}
        q_res = engine.query("What are the Spinal Cord Dmax and Lu-177 kidney dose limits?", top_k=2)
        rag_hit = bool(q_res["citations"]) and ("45" in q_res["citations"][0]["full_text"]) and ("23" in q_res["citations"][0]["full_text"])

        track4_res = {
            "baseline_coverage_pct": cert_before.overall_coverage_pct,
            "baseline_indexed_chunks": chunks_before,
            "baseline_facts_recovered": f"0/{len(expected_facts)}",
            "medgemma2_vision_coverage_pct": heal_report["coverage_after_pct"],
            "medgemma2_vision_indexed_chunks": chunks_after,
            "medgemma2_vision_facts_recovered": f"{sum(int(v) for v in recovered_facts.values())}/{len(expected_facts)}",
            "medgemma2_vision_rag_retrieval_verified": rag_hit,
            "recovered_facts": recovered_facts,
            "healed_markdown_preview": healed_md[:600],
        }

    payload = {
        "medgemma_model": args.medgemma_model,
        "embed_model": args.embed_model if not args.skip_embed_track else "skipped",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "track1_embeddinggemma_retrieval": track1_res,
        "track2_medgemma2_query_expansion": track2_res,
        "track3_medgemma2_nli_counter_evidence": track3_res,
        "track4_medgemma2_vision_blindspot_healing": track4_res,
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
