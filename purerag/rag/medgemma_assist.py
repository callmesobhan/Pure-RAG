"""Optional MedGemma 2 Clinical Assist, Semantic Counter-Evidence NLI, & Multimodal Blind-Spot Healer.

Zero extra pip dependencies (stdlib HTTP client to Ollama `/api/chat`, supporting both text
and multimodal vision `images: [base64_png]`, plus injectable `chat_fn` for offline tests).

Three high-leverage upgrades for medical, clinical, and medical-physics corpora in Pure RAG:
  1. `expand_medical_query_with_medgemma`: expands clinical/biomedical acronyms (e.g. SBRT, OAR,
     PRRT, BED, HFpEF, eGFR) into domain synonyms before Hybrid Dense+BM25 RRF retrieval.
  2. `verify_counter_evidence_with_medgemma`: replaces brittle keyword/unit-number regex matching
     in `find_counter_evidence` with a semantic NLI verifier that eliminates cross-entity numeric
     false positives (e.g., comparing Kidney Gy vs Spinal Cord Gy) while catching implicit clinical
     contraindications and dose-limit conflicts.
  3. `heal_blind_spot_pages_with_medgemma`: takes pages flagged by `CorpusBlindSpotCertificate`
     (`empty_or_scanned`, `garbled_encoding`, `low_density`), renders ONLY those pages to PNG, and
     uses multimodal MedGemma 2 Vision to transcribe clinical tables, dose constraints, equations,
     and scanned text into searchable Markdown chunks.

RESEARCH SOFTWARE — NOT A MEDICAL DEVICE.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from purerag.rag.audit import (
    CorpusBlindSpotCertificate,
    CounterEvidenceItem,
    generate_blind_spot_certificate,
)
from purerag.rag.parser import ParsedDocument, ParsedPage, _extract_headings_from_text
from purerag.rag.retriever import RetrievedCandidate

ChatFn = Callable[[list[dict[str, Any]]], dict[str, Any]]

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")
_THOUGHT_BLOCK = re.compile(r"<(?:thought|think)>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = _THOUGHT_BLOCK.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class OllamaMedGemmaClient:
    """Zero-dependency Ollama client for MedGemma 2 (text + multimodal vision)."""

    def __init__(
        self,
        model: str = "medgemma2",
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 180.0,
        think: bool = False,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.think = think
        self._chat_fn = chat_fn

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        json_mode: bool = False,
        num_predict: int = 1024,
    ) -> str:
        if self._chat_fn is not None:
            resp = self._chat_fn(messages)
            return str((resp.get("message") or {}).get("content") or "")

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "options": {"temperature": 0.0, "num_predict": num_predict},
            "messages": messages,
        }
        if json_mode:
            payload["format"] = "json"

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"MedGemma 2 Ollama request failed ({self.base_url}, model={self.model!r}): {exc}"
            ) from exc
        return str((data.get("message") or {}).get("content") or "")


# ==================== 1. MEDICAL QUERY & ACRONYM EXPANSION ====================


@dataclass(frozen=True)
class MedicalQueryExpansion:
    original_query: str
    expanded_terms: list[str]
    search_query: str


_QUERY_EXPAND_SYSTEM = (
    "You are a clinical and medical-physics search specialist expanding an acronym-heavy user "
    "question into concise domain synonyms and full medical terms to maximize RAG retrieval.\n"
    "RULES:\n"
    "1. Expand every clinical/physics acronym into its full standard phrasing (e.g. SBRT -> "
    "stereotactic body radiation therapy / stereotactic ablative radiotherapy; OAR -> organs at "
    "risk; PRRT -> peptide receptor radionuclide therapy; BED -> biologically effective dose; "
    "HFpEF -> heart failure with preserved ejection fraction; eGFR -> estimated glomerular "
    "filtration rate).\n"
    "2. Return 3 to 6 short high-signal phrases in `expanded_terms`; do NOT write full sentences "
    "or invent unrelated diseases.\n"
    'Return ONLY valid JSON: {"expanded_terms": [str, ...]}'
)


def expand_medical_query_with_medgemma(
    question: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> MedicalQueryExpansion:
    """Expand clinical/physics acronyms into synonyms to boost Hybrid RRF recall."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    raw = mg.chat(
        [
            {"role": "system", "content": _QUERY_EXPAND_SYSTEM},
            {"role": "user", "content": f"Expand clinical acronyms and synonyms for:\n{question}"},
        ],
        json_mode=True,
        num_predict=256,
    )
    data = _parse_json_object(raw)
    raw_terms = data.get("expanded_terms") or []
    cleaned: list[str] = []
    seen: set[str] = set()
    for term in raw_terms:
        t = str(term).strip()
        low = t.lower()
        if t and low not in seen and low not in question.lower():
            seen.add(low)
            cleaned.append(t)
        if len(cleaned) >= 6:
            break
    search_query = f"{question} {' '.join(cleaned)}".strip() if cleaned else question
    return MedicalQueryExpansion(
        original_query=question,
        expanded_terms=cleaned,
        search_query=search_query,
    )


# ==================== 2. SEMANTIC NLI COUNTER-EVIDENCE VERIFIER ====================


@dataclass(frozen=True)
class VerifiedCounterEvidence:
    item: CounterEvidenceItem
    verdict: str  # "CONTRADICTION" | "CAVEAT_OR_LIMITATION" | "FALSE_POSITIVE"
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        d = self.item.to_dict()
        d["nli_verdict"] = self.verdict
        d["nli_rationale"] = self.rationale
        return d


_COUNTER_NLI_SYSTEM = (
    "You are a clinical evidence auditor performing Natural Language Inference (NLI) on a "
    "candidate counter-evidence passage retrieved against a primary RAG evidence excerpt.\n"
    "Classify the candidate strictly into ONE of three labels:\n"
    '- "CONTRADICTION": directly conflicts with the primary passage about the SAME drug, organ, '
    "treatment, or patient group (e.g., opposing efficacy/safety recommendation, contradictory "
    "dose limit for the SAME organ/protocol, or implicit clinical contradiction like 'safe in "
    "renal disease' vs 'avoid if eGFR < 30 mL/min').\n"
    '- "CAVEAT_OR_LIMITATION": does not contradict the main claim, but adds an important clinical '
    "restriction, subgroup exception, contraindication, dose-reduction rule, or toxicity warning "
    "for the SAME entity/topic.\n"
    '- "FALSE_POSITIVE": NOT a true contradiction or caveat for the primary claim — for example, '
    "it reports a different numeric dose/threshold for a DIFFERENT organ, drug, or unrelated "
    "protocol, or simply agrees with / restates the primary evidence.\n"
    'Return ONLY valid JSON: {"verdict": "CONTRADICTION"|"CAVEAT_OR_LIMITATION"|"FALSE_POSITIVE", '
    '"rationale": str}'
)


def verify_counter_evidence_with_medgemma(
    question: str,
    primary_text: str,
    candidates: Sequence[CounterEvidenceItem],
    *,
    keep_false_positives: bool = False,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> list[VerifiedCounterEvidence]:
    """Audit counter-evidence candidates via MedGemma 2 NLI to filter cross-entity false positives."""
    if not candidates:
        return []
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    verified: list[VerifiedCounterEvidence] = []
    valid_labels = {"CONTRADICTION", "CAVEAT_OR_LIMITATION", "FALSE_POSITIVE"}

    for item in candidates:
        user_prompt = (
            f"USER QUESTION:\n{question}\n\n"
            f"PRIMARY EVIDENCE:\n{primary_text[:1200]}\n\n"
            f"CANDIDATE COUNTER-EVIDENCE ({item.filename}, p. {item.page_number}):\n"
            f"{item.snippet[:1000]}\n\n"
            "Classify this candidate strictly as CONTRADICTION, CAVEAT_OR_LIMITATION, or FALSE_POSITIVE."
        )
        raw = mg.chat(
            [
                {"role": "system", "content": _COUNTER_NLI_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            json_mode=True,
            num_predict=256,
        )
        data = _parse_json_object(raw)
        verdict = str(data.get("verdict") or "FALSE_POSITIVE").strip().upper()
        if verdict not in valid_labels:
            verdict = "FALSE_POSITIVE"
        rationale = str(data.get("rationale") or item.reason).strip()
        if verdict == "FALSE_POSITIVE" and not keep_false_positives:
            continue
        verified.append(VerifiedCounterEvidence(item=item, verdict=verdict, rationale=rationale))

    # Rank CONTRADICTION before CAVEAT_OR_LIMITATION
    order = {"CONTRADICTION": 0, "CAVEAT_OR_LIMITATION": 1, "FALSE_POSITIVE": 2}
    verified.sort(key=lambda v: (order.get(v.verdict, 2), -v.item.counter_score))
    return verified


# ==================== 3. MULTIMODAL BLIND-SPOT OCR HEALER ====================


@dataclass
class HealedPage:
    filename: str
    page_number: int
    original_issue: str
    original_char_count: int
    healed_markdown: str
    healed_char_count: int


@dataclass
class BlindSpotHealingReport:
    pdfs_dir: str
    pages_attempted: int
    pages_healed: int
    coverage_before_pct: float
    coverage_after_pct: float
    healed_pages: list[HealedPage] = field(default_factory=list)
    skipped_pages: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_VISION_OCR_SYSTEM = (
    "You are a precision clinical/scientific document transcription engine for RAG indexing.\n"
    "Transcribe ALL visible text, headings, tables (as clean Markdown tables), numerical dose "
    "limits, units (Gy, cGy, MBq, GBq, mg, mL/min, %), and equations faithfully from the page image.\n"
    "RULES:\n"
    "1. Preserve every exact number, unit, drug/nuclide name, and organ/constraint label verbatim.\n"
    "2. Do NOT add commentary, disclaimers, or hallucinated rows not visible in the image.\n"
    "3. Output clean Markdown text only."
)


def _render_pdf_page_png(pdf_path: Path, page_number: int, dpi: int = 180) -> bytes | None:
    """Render a 1-indexed PDF page to PNG bytes using PyMuPDF (`fitz`) if available."""
    try:
        import fitz  # type: ignore

        with fitz.open(str(pdf_path)) as doc:
            idx = page_number - 1
            if 0 <= idx < len(doc):
                pix = doc[idx].get_pixmap(dpi=dpi)
                return bytes(pix.tobytes("png"))
    except Exception:
        return None
    return None


def heal_blind_spot_pages_with_medgemma(
    pdfs_dir: Path | str,
    *,
    certificate: CorpusBlindSpotCertificate | None = None,
    page_images: dict[tuple[str, int], bytes] | None = None,
    max_pages: int = 10,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> tuple[BlindSpotHealingReport, list[ParsedDocument]]:
    """Transcribe flagged blind-spot PDF pages via multimodal MedGemma 2 into searchable Markdown."""
    folder = Path(pdfs_dir)
    cert = certificate or generate_blind_spot_certificate(folder)
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)

    healed_pages: list[HealedPage] = []
    skipped: list[str] = []
    pages_by_file: dict[str, list[ParsedPage]] = {}
    attempted = 0

    for doc_sum in cert.documents:
        if not doc_sum.issues:
            continue
        file_path = folder / doc_sum.filename
        for iss in doc_sum.issues:
            if attempted >= max_pages:
                skipped.append(f"{doc_sum.filename}:p{iss.page_number} (max_pages reached)")
                continue
            png_bytes = (page_images or {}).get((doc_sum.filename, iss.page_number))
            if png_bytes is None and doc_sum.filename.lower().endswith(".pdf") and file_path.exists():
                png_bytes = _render_pdf_page_png(file_path, iss.page_number)
            if not png_bytes:
                skipped.append(f"{doc_sum.filename}:p{iss.page_number} (no image renderer/bytes)")
                continue

            attempted += 1
            b64_img = base64.b64encode(png_bytes).decode("ascii")
            md = mg.chat(
                [
                    {"role": "system", "content": _VISION_OCR_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Transcribe page {iss.page_number} of `{doc_sum.filename}` "
                            "into clean searchable Markdown, preserving all tables and numbers."
                        ),
                        "images": [b64_img],
                    },
                ],
                json_mode=False,
                num_predict=1536,
            ).strip()

            if len(md) >= 40:
                healed_pages.append(
                    HealedPage(
                        filename=doc_sum.filename,
                        page_number=iss.page_number,
                        original_issue=iss.issue,
                        original_char_count=iss.char_count,
                        healed_markdown=md,
                        healed_char_count=len(md),
                    )
                )
                pages_by_file.setdefault(doc_sum.filename, []).append(
                    ParsedPage(
                        page_number=iss.page_number,
                        text=md,
                        detected_headings=_extract_headings_from_text(md),
                    )
                )
            else:
                skipped.append(f"{doc_sum.filename}:p{iss.page_number} (empty transcription)")

    healed_docs: list[ParsedDocument] = []
    for fname, p_list in pages_by_file.items():
        fpath = folder / fname
        file_size = fpath.stat().st_size if fpath.exists() else 0
        doc_meta = next((d for d in cert.documents if d.filename == fname), None)
        healed_docs.append(
            ParsedDocument(
                filename=fname,
                filepath=str(fpath.resolve()),
                file_hash=doc_meta.file_hash if doc_meta else "medgemma-healed",
                file_size_bytes=file_size,
                total_pages=doc_meta.total_pages if doc_meta else len(p_list),
                parser_used=f"medgemma2-vision-ocr ({mg.model})",
                pages=sorted(p_list, key=lambda p: p.page_number),
            )
        )

    new_healthy = min(cert.total_pages, cert.healthy_pages + len(healed_pages))
    cov_after = round(100.0 * new_healthy / cert.total_pages, 1) if cert.total_pages > 0 else 100.0

    report = BlindSpotHealingReport(
        pdfs_dir=str(folder.resolve()),
        pages_attempted=attempted,
        pages_healed=len(healed_pages),
        coverage_before_pct=cert.overall_coverage_pct,
        coverage_after_pct=cov_after,
        healed_pages=healed_pages,
        skipped_pages=skipped,
    )
    return report, healed_docs
