# CivicIntel AI Engine — Enterprise Civic Intelligence Core
> **Flagship AI Platform for Constituency Development Planning (PARAKRAM 1.0 — PK01PS002)**

CivicIntel is a multi-model AI decision-intelligence platform designed to bridge the development gap between developing and developed cities across India.

---

## 🚀 Current Architecture & Completed Phases

- **Phase 0 (AI Service Foundation)**: FastAPI application skeleton, Pydantic settings configuration, structured logging, pytest test suite, system & AI model health endpoints.
- **Phase 1 (Civic Data Models)**: Strict Pydantic v2 domain schemas (`City`, `CityProfile`, `BenchmarkCandidate`, `CitizenSubmission`, `CivicIssue`, `Evidence`, `PolicyProposal`, `Forecast`, `Portfolio`).
- **Phase 2 (Semantic Embedding Engine)**: High-performance 1024-dimensional normalized vector representations using `Qwen/Qwen3-Embedding-0.6B`, featuring exact L2 unit normalization, batching, cosine similarity, and real-world evaluation benchmarks.

---

## 🛠️ Quickstart (Windows PowerShell)

```powershell
# Virtual Environment Setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Start FastAPI Dev Server
uvicorn app.main:app --reload
```

### Health Endpoints
- **System Status**: `http://127.0.0.1:8000/health`
- **AI Embedding Model Health**: `http://127.0.0.1:8000/ai/health`

### Automated Tests
```powershell
.venv\Scripts\python.exe -m pytest
```

---

## 📋 Flagship Execution Roadmap (PARAKRAM 1.0)

1. **Phase 3 & 4**: City Profile & Hybrid City Matching Engine (Structured + Semantic Reranking)
2. **Phase 5 & 6**: Multilingual Civic NLP & HDBSCAN/BERTopic Issue Discovery with Anti-Gaming Rules
3. **Phase 7 & 8**: Domain Knowledge Base & Evidence-Grounded RAG Pipeline
4. **Phase 9 & 10**: Civic Policy Reasoning Engine & Dataset Curation
5. **Phase 11 & 12**: ML Impact Forecasting & Uncertainty Estimation
6. **Phase 13 & 14**: Priority Intelligence & OR-Tools Knapsack Portfolio Optimization
7. **Phase 15**: Full AI Core Integration & Production API Endpoints

