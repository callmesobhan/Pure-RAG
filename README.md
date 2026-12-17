# Pure RAG 🧠📄

<div align="center">

<img src="purerag/static/icons/PureRAG_1024.png" alt="Pure RAG Logo" width="116" />

**The Universal, State-of-the-Art Local RAG Pipeline & AI Chatbot**  
*Drop your PDFs in `pdfs/` • Run one command • Chat with your documents locally via Text & Voice*

[![CI](https://github.com/callmesobhan/Pure-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/callmesobhan/Pure-RAG/actions/workflows/ci.yml)
[![License: Non-Commercial (Research & Personal)](https://img.shields.io/badge/License-Non--Commercial%20(Research%20%26%20Personal)-f59e0b.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Windows%20%7C%20Linux-emerald)](https://github.com/callmesobhan/Pure-RAG)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue)](pyproject.toml)
[![Agent Friendly](https://img.shields.io/badge/Installable%20By-Humans%20%26%20AI%20Agents-purple)](AGENTS.md)

</div>

---

## ✨ Why Pure RAG?

**Pure RAG** is built for **anyone in any field**—medicine, law, academic research, software engineering, finance, or education—who wants a **private, local, state-of-the-art Retrieval-Augmented Generation (RAG) app** without writing glue code or configuring vector databases.

1. **📂 Drop-Folder Simplicity**: Put your PDFs (`.pdf`), Markdown (`.md`), or text (`.txt`) files in the designated `pdfs/` folder (or drag-and-drop them right into the web app).
2. **🔬 Researched SOTA Retrieval Pipeline**: Goes far beyond "naive RAG" by combining **Layout-Aware PDF Parsing**, **Contextual Breadcrumb Chunking**, **Parallel Hybrid Search (Dense Embeddings + BM25 Okapi)**, **Reciprocal Rank Fusion (RRF)**, and **Second-Stage Cross-Encoder Reranking**.
3. **🎛️ Full Promptability**: Control every answer with one click right above the prompt box—get **Shorter**, **Balanced**, or **Longer** answers in **Standard**, **Precise**, **Bulleted**, **Executive Brief**, **Step-by-Step**, **Simple (ELI5)**, or **Strict Citations Only** format, plus custom **Domain Personas**.
4. **🎙️ Voice-to-Speech & Read-Aloud**: Dictate questions with your microphone (Speech-to-Text) and listen to grounded answers aloud (Text-to-Speech).
5. **🖥️ Permissioned Hardware Analyzer**: Automatically inspects your OS, CPU, RAM, Disk, and GPU (Apple Silicon Metal, NVIDIA CUDA, AMD ROCm, or CPU) to recommend the best model tier—and **always asks permission** before downloading models.
6. **🤖 Built for Both Humans & AI Agents**: One-command interactive installers for humans (`./install.sh`, `.\install.ps1`) and deterministic non-interactive CLI/JSON modes (`--yes`, `--json`) for AI agents (see [`AGENTS.md`](AGENTS.md)).

---

## 🚀 Quick Start (macOS, Linux & Windows)

### 🍎 macOS & 🐧 Linux
```bash
git clone https://github.com/callmesobhan/Pure-RAG.git
cd Pure-RAG
bash ./run.sh
```
*(On first run, `run.sh` analyzes your hardware, asks permission to set up your environment, indexes the `pdfs/` folder, and opens `http://127.0.0.1:8000` in your browser!)*

### 🪟 Windows (Command Prompt or PowerShell)
```bat
git clone https://github.com/callmesobhan/Pure-RAG.git
cd Pure-RAG
.\run.bat
```
*(Or in PowerShell: `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Serve`)*

### 🤖 For AI Agents (Zero-Prompt Automated Install)
```bash
git clone https://github.com/callmesobhan/Pure-RAG.git
cd Pure-RAG
bash ./install.sh --yes
./.venv/bin/purerag query "Summarize the documents in bullet points" --length shorter --style bulleted --format json
```
Read [`AGENTS.md`](AGENTS.md) for the complete AI-agent specification.

---

## 🏗️ SOTA 6-Stage RAG Architecture

Naive RAG systems split PDFs into arbitrary character windows and run pure vector search, which breaks tables, loses section context, and fails on exact keywords (acronyms, part numbers, legal clauses, dosages).

**Pure RAG** implements a 6-stage high-precision retrieval pipeline:

```mermaid
flowchart TD
    A["📂 pdfs/ Folder (PDF, MD, TXT)"] --> B["Stage 1: Layout-Aware PDF Extraction (PyMuPDF4LLM / pypdf)"]
    B --> C["Stage 2: Structure-Aware Hierarchical Chunking"]
    C --> D["Stage 3: Contextual Breadcrumb Enrichment ([Doc | Page | Section])"]
    D --> E["Stage 4: Dual Indexing (Dense Vectors + Sparse BM25 Okapi)"]
    Q["💬 User Prompt + Voice + Promptability Controls"] --> F["Stage 5: Parallel Hybrid Retrieval + Reciprocal Rank Fusion (RRF)"]
    E --> F
    F --> G["Stage 6: Cross-Encoder Reranking (FlashRank / Proximity Cross-Scorer)"]
    G --> H["Grounded Prompt Builder (Length + Style + Domain Persona)"]
    H --> I["Local LLM (Ollama / OpenAI-Compatible / Instant Extractive Synthesizer)"]
    I --> J["Streaming Markdown Response + Inline [file.pdf, p. X] Citations + TTS Voice"]
```

### Mathematical Formulation of Hybrid RRF + Reranking
1. **Contextual Enrichment**: Every chunk $c_i$ is enriched with its document ancestry before indexing:
   $$\tilde{c}_i = \text{concat}\big(\text{"[Document: } D \text{ | Page } p \text{ | Section: } H_1 > H_2\text{]\n"}, c_i\big)$$
2. **Reciprocal Rank Fusion (RRF)**: Given dense cosine ranking $r_{\text{dense}}(d)$ and BM25 Okapi ranking $r_{\text{bm25}}(d)$:
   $$\text{RRF}(d) = \frac{w_{\text{dense}}}{k + r_{\text{dense}}(d)} + \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)}, \quad k = 60$$
3. **Second-Stage Cross-Encoder Reranking**: The top candidate pool is re-scored by a Cross-Encoder $f_{\text{cross}}(q, \tilde{c}_i)$ to select the final top-$K$ passages with maximum token-level relevance.

---

## 🖥️ Hardware Capability Tiers & Local Model Auto-Discovery

Pure RAG **automatically scans your device for already-installed models** across:
- **Ollama** (`~/.ollama/models/manifests`, `ollama list`, and `/api/tags`)
- **HuggingFace Hub Cache** (`~/.cache/huggingface/hub/models--*`)
- **FastEmbed & FlashRank Caches** (`~/.cache/fastembed`, `~/.cache/flashrank`)
- **LM Studio GGUF Models** (`~/.lmstudio/models`)

If you already have local LLMs (e.g., `gemma4:12b`, `qwen3:8b`, `mistral:latest`), local embeddings (e.g., `intfloat/e5-large-v2`, `BAAI/bge-m3`), or local rerankers (e.g., `BAAI/bge-reranker-v2-m3`, `BAAI/bge-reranker-base`), **Pure RAG reuses them immediately with zero new downloads**.

When recommending models for new setups, Pure RAG uses the latest 2025–2026 frontier open-weight models tailored to your RAM tier:

| Tier | Target Hardware | Primary SOTA LLM (Alternatives) | Dense Embedder (Alternatives) | Cross-Encoder Reranker |
| :--- | :--- | :--- | :--- | :--- |
| **`ultra_light`** | `< 8 GB RAM` / CPU-only | **`qwen3:1.7b`** (`gemma3:1b`, `qwen3:0.6b`, `llama3.2:1b`) | **`Snowflake/snowflake-arctic-embed-s`** (`bge-small-en-v1.5`) | Optional / Fast Proximity |
| **`balanced`** | `8–15 GB RAM` Laptops | **`qwen3:4b`** (`gemma3:4b`, `deepseek-r1:8b`, `llama3.2:3b`) | **`Snowflake/snowflake-arctic-embed-m`** (`bge-base-en-v1.5`) | **`BAAI/bge-reranker-base`** |
| **`performance`** | `16–31 GB RAM` / Apple Silicon / GPU | **`gemma4:12b`** (`qwen3:8b`, `qwen3:14b`, `gemma3:12b`, `phi4:14b`, `deepseek-r1:14b`) | **`BAAI/bge-m3`** (`intfloat/e5-large-v2`, `arctic-embed-l`) | **`BAAI/bge-reranker-v2-m3`** |
| **`workstation`** | `32+ GB RAM` / High-VRAM GPU | **`qwen3:30b-a3b` (MoE)** (`qwen3:32b`, `gemma3:27b`, `deepseek-r1:32b`, `llama3.3:70b`) | **`BAAI/bge-m3`** (`Qwen/Qwen3-Embedding-4B`, `e5-large-v2`) | **`BAAI/bge-reranker-v2-m3`** |

> **Works Offline Immediately**: Even if you haven't installed [Ollama](https://ollama.com) or approved any model downloads yet, Pure RAG includes a built-in **Zero-Download Hashed N-Gram + BM25 Hybrid Retriever** and **Promptability-Aware Extractive Synthesizer**, so you can test and query your PDFs the second you clone the repo!

---

## 🎛️ Promptability & Voice Interface

Right above the chat input box, you can adjust how Pure RAG responds on every turn:

- **Length Controls**:
  - `Shorter`: Crisp, direct answers under 120 words.
  - `Balanced`: Well-structured 150–300 word responses.
  - `Longer`: Comprehensive, deep-dive synthesis across all retrieved passages.
- **Style / Format Controls**:
  - `Standard`: Natural AI assistant prose with inline `[filename.pdf, p. X]` badges.
  - `Precise`: Prioritizes technical terminology, exact numbers, equations, and definitions.
  - `• Bulleted`: Organizes findings into clean, scannable bullet points.
  - `Executive`: Starts with a bold **Bottom Line (BLUF)** followed by key evidence.
  - `1-2-3 Steps`: Sequential numbered step-by-step breakdown.
  - `Simple (ELI5)`: Explains complex research in plain everyday language.
  - `Strict Quotes`: Returns direct quotes and strict citations only.
- **Voice Input & Output**:
  - Click **🎙️ Voice** to speak your prompt into the chat box.
  - Click **🔊 Speak** on any message (or toggle **Auto-Read Voice**) to have answers read aloud.

---

## 🛠️ CLI Reference

```bash
# Start the local web app & server (opens http://127.0.0.1:8000)
purerag serve

# Analyze hardware & configure models interactively (or pass --yes for auto)
purerag setup

# Print detailed hardware & capability diagnostic report
purerag doctor

# Scan ./pdfs/ folder and incrementally index new/modified files
purerag ingest

# Query your documents directly from the terminal (add --counter-evidence to hunt for caveats & contradictions)
purerag query "What is the 6-stage retrieval pipeline?" --length shorter --style bulleted --counter-evidence

# Generate a deterministic Corpus Ingestion Blind-Spot Certificate (detects scanned/blank pages, garbled CID fonts, and ignored files)
purerag audit
purerag audit --json --out blindspot_certificate.json

# Browse, search, or export all saved Q&A turns and their full metadata
purerag history
purerag history --search "pair production"
purerag history --export md > qa_history.md
purerag history --export json > qa_history.json

# Build & install the native desktop application / launcher with the Pure RAG icon
# (macOS: signed Pure RAG.app in /Applications & Desktop | Linux: .desktop entry | Windows: Desktop shortcut)
purerag install-app
```

---

## 🧪 Running the Test Suite & Verified Benchmarks

```bash
pytest -v
```

### ✅ Verified Live on macOS (Apple Silicon M3, 16 GB Unified Memory)
Pure RAG has been end-to-end verified on **macOS (Apple M3, arm64, 16 GB RAM, Apple Metal Unified GPU)** over a 1,139-page medical physics textbook (*Khan's The Physics of Radiation Therapy, 6th Edition* — 2,005 contextual chunks):
- **Zero-Download Local Model Auto-Discovery**: Automatically detected and loaded on-device `gemma4:12b` (Ollama), `intfloat/e5-large-v2` (1024-d dense embeddings from local HuggingFace cache), and `BAAI/bge-reranker-v2-m3` (Cross-Encoder reranker from local HuggingFace cache) with **0 MB of external downloads**.
- **Thinking-Model Compatibility (`gemma4`, `qwen3`, `deepseek-r1`)**: Automatically configures Ollama streaming (`think: false` + adaptive token budgets) so reasoning/thinking models stream visible grounded answers immediately without exhausting token limits on hidden chain-of-thought.
- **Clean Bracketed Number Citations (`[1]`, `[2]`)**: Verified inline interactive `[1]`, `[2]` reference badges with hover tooltips and an expandable `📚 References` drawer mapping directly to exact textbook pages and sections.

### ✅ Verified Live 4-Track Gain Audit: `EmbeddingGemma` + `MedGemma 2` (Optional Medical & Ollama-Native Upgrade)

`Pure-RAG` now supports:
- **`EmbeddingGemma` via batched Ollama `/api/embed`** ([`purerag/rag/retriever.py`](purerag/rag/retriever.py)) with official asymmetric query/document prefixes (`task: search result | query:` vs `title: <doc - section> | text:`), 2,048–8,192 token context, and optional **Matryoshka (MRL) truncation** (`embedding_mrl_dim=256` cuts vector RAM 3×).
- **Opt-in `MedGemma 2` Clinical Assist** ([`purerag/rag/medgemma_assist.py`](purerag/rag/medgemma_assist.py), activated via `domain_profile="medical"` or `engine.query(..., medical_assist=True)` while keeping general defaults untouched for non-medical fields):
  1. **Clinical/Physics Acronym Query Expansion** (`expand_medical_query_with_medgemma`) before Hybrid Dense+BM25 RRF retrieval.
  2. **Semantic NLI Counter-Evidence Gate** (`verify_counter_evidence_with_medgemma`) to eliminate cross-entity numeric false positives (e.g., comparing Kidney Gy vs. Rectum Gy) and catch implicit clinical contradictions.
  3. **Multimodal Vision Blind-Spot OCR Healer** (`engine.heal_blind_spots_with_medgemma()`) that renders *only* pages flagged by `CorpusBlindSpotCertificate` and transcribes scanned clinical tables/equations into searchable Markdown.

#### Measured Gains (`scripts/audit_medgemma_embeddinggemma_gain.py`, Live GPU Audit)

| Track | Metric | Baseline | `EmbeddingGemma` / `MedGemma 2 E4B` | `MedGemma 2 26B MoE` |
| :--- | :--- | :---: | :---: | :---: |
| **1. Retrieval & Long Chunks** (10 semantic + >550-tok queries) | `Recall@1` / `MRR@5` | 4/10 (40%) / `0.640` (`hashed_ngram`) | **9/10 (90%) / `0.900`** (768d **and** MRL-256d, 3× less RAM) | — |
| **2. Clinical Acronym Expansion** (6 acronym-only queries) | `Recall@1` / `MRR@5` (`hashed` Hybrid) | 3/6 (50%) / `0.681` | **6/6 (100%) / `1.000`** *(+50 pp)* | 5/6 (83.3%) / `0.917` (6/6 Recall@3) |
| **3. Counter-Evidence NLI Gate** (6 cases incl. 2 cross-organ traps) | Precision / FP Eliminated / 3-Class Acc | 66.7% / 0/2 / — | **100.0% / 2/2 / 6/6** | **100.0% / 2/2 / 6/6** |
| **4. Vision Blind-Spot Healing** (real image-only clinical PDF) | Coverage / Dose Constraints Recovered | 0.0% / 0/4 | **100.0% / 4/4** *(RAG verified)* | 100.0% / 3/4 *(1-digit `45→46` slip)* |
| **Footprint & Runtime** | GPU VRAM / Total Audit Time | — | **4.3 GB combined** (E4B + EmbGemma) / **56.4 s** | 13.0 GB (26B alone) / 97.4 s |

> **Key empirical takeaway:** Pairing **`embeddinggemma` (686 MB) + `medgemma2` E4B (3.6 GB)** fits simultaneously on GPU in **4.3 GB total memory**—making it both faster and higher-scoring than 26B MoE on this RAG pipeline, while still reinforcing that vision-transcribed clinical thresholds should be human-verified.

Reproducible audit artifacts: [`results/medgemma_e4b_embeddinggemma_audit.json`](results/medgemma_e4b_embeddinggemma_audit.json) and [`results/medgemma_26b_audit.json`](results/medgemma_26b_audit.json).

**Computational config used for live GPU audits (no credentials stored):**
- GPU: NVIDIA Tesla T4 (15 GB VRAM) running Ollama
- Ollama server env: `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q4_0`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=2` (for E4B + EmbeddingGemma simultaneously; `1` for 26B MoE)
- Inference options: `temperature=0.0`, `think=false`, default `num_ctx=4096` (LLM) / `2048` (EmbeddingGemma)
- Command: `python scripts/audit_medgemma_embeddinggemma_gain.py --medgemma-model medgemma2 --embed-model embeddinggemma --out results/medgemma_e4b_embeddinggemma_audit.json`

### ✅ Evaluated by [`rag-eval-auditor`](https://github.com/callmesobhan/rag-eval-auditor) (Standalone 6-Layer Benchmark)

`Pure-RAG` was independently audited end-to-end with the zero-coupling 6-layer evaluation suite **[`rag-eval-auditor`](https://github.com/callmesobhan/rag-eval-auditor)** (`PureRAGAdapter`, SHA-256 frozen starter benchmark `0465b512...`, 10 cases across standard, numeric-trap, acronym, long-context, counter-evidence, raster-PDF, style, negative-rejection, and counterfactual tracks) on a **Google Colab Tesla T4 (15 GB)** using a two-phase VRAM swap:
- **Generator**: `unsloth/gemma-4-12b-it` (4-bit NF4)
- **Cross-Family Judge (Anti-Self-Preference)**: `unsloth/Qwen3-14B-bnb-4bit` (`100 / 100` calls parsed, `judge_parse_success_rate = 1.000`, `0` self-preference warnings)

| Layer | Metric | `pure-rag-baseline-hashed` | `pure-rag-hybrid-rerank` (`bge-small-en-v1.5` + `bge-reranker-base`) |
| :--- | :--- | :---: | :---: |
| **Layer A (IR & RAGAS)** | `Recall@5` / `MRR@5` / `nDCG@5` | `0.889` / `0.889` / `0.878` | `0.889` / `0.889` / **`0.895`** |
| **Layer A (Generation)** | `Faithfulness` / `Relevancy` / `Correctness` | **`1.000`** / `0.880` / **`0.900`** | **`1.000`** / `0.880` / `0.860` |
| **Layer C (Numeric)** | `numeric_fidelity_rate` / `hard_numeric_contradictions` | **`0.988`** / `0.100` | **`0.986`** / `0.100` |
| **Layer D (ALCE Citations)** | `citation_validity` / `citation_precision` / `citation_recall` / `citation_f1` | **`1.000`** / **`0.914`** / **`1.000`** / **`0.947`** | **`1.000`** / `0.897` / `0.926` / `0.909` |
| **Layer D (Laundering)** | `citation_laundering_count` | **`0.000`** | **`0.000`** |
| **Layer E (Coverage Gate)** | `ingestion_coverage_pct` / `effective_recall` | `75.0%` / `0.660` | `75.0%` / **`0.675`** *(corpus ceiling)* |
| **Layer F (RAGChecker & RGB)** | `self_knowledge_rate` / `noise_sensitivity` / `negative_rejection` | **`0.000`** / `0.043` / **`1.000`** | **`0.000`** / **`0.025`** / **`1.000`** |
| **Layer F (Adversarial & Style)** | `counter_evidence_f1` / `false_positive_elimination` / `style_compliance` | **`1.000`** / **`1.000`** / `0.900` | **`1.000`** / **`1.000`** / **`0.950`** |

- **Real-World Layer E Corpus Audit (Master Thesis Corpus)**: Audited **51 files / 5,029 pages** (50 medical physics & radiation oncology PDFs including *Khan's 6th Ed.*, *Gunderson's 5th Ed.*, *Hall & Giaccia 6th Ed.*, *Devlin Brachytherapy*, and 46 clinical papers) → **`99.13%` ingestion coverage** (`4,985 / 5,029` healthy pages, **`0`** garbled CID pages, `46 / 51` files at `100%`).

---

## 📄 License

Released under the **[Non-Commercial Personal & Academic Research License (NC-PARL 1.0)](LICENSE)** — free for personal use and non-commercial academic/scientific research with citation (`Sobhan Shahbazi (2026). Pure-RAG. https://github.com/callmesobhan/Pure-RAG`). Commercial use requires a separate written license. Created by [Sobhan Shahbazi (@callmesobhan)](https://github.com/callmesobhan).
