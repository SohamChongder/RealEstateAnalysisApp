# House Rent Prediction + RAG Investment Narratives

A FastAPI service that combines a scikit-learn rental price model with a Groq-backed Retrieval-Augmented Generation (RAG) stack to produce investor-ready narratives grounded in ingested PDFs/CSVs/web pages.

## What this service does
- Predicts monthly rent from apartment features using a RandomForest regressor trained on `House_Rent_Dataset.csv`.
- Retrieves evidence from an indexed corpus (PDF/CSV/web) via FAISS and SentenceTransformers embeddings.
- Calls a Groq LLM (Llama 3.1 8B) to generate explanations, drivers, risks, and assumptions strictly from retrieved context.

## Architecture
- **API**: FastAPI entrypoint in `main.py`; Pydantic model validates inputs; Uvicorn serves.
- **ML Layer**: `ML_layer/ML_pred.py` cleans/features/encodes tabular data, removes outliers, scales features, and predicts via `RandomForestRegressor`.
- **RAG Layer**: `RAG_layer/mainRetreiverPipeline.py` loads/builds a FAISS index, embeds with `all-mpnet-base-v2`, and queries Groq LLM with guardrails to avoid hallucination.
- **Vector Store**: `RAG_layer/vectordb.py` manages FAISS index + metadata persistence (`faiss.index`, `metadata.pkl`).
- **Ingestion**: `RAG_layer/data_ingestion.py` loads PDFs, CSVs, and websites (from `RAG_layer/data/links.txt`), normalizes metadata. `RAG_layer/mainIngestionPipeline.py` demonstrates end-to-end index build.

## Key tools and why
- **FastAPI + Uvicorn**: Lightweight async API with clear request typing and easy containerization.
- **scikit-learn RandomForest**: Robust to mixed feature scales and nonlinearities with minimal tuning; fast inference for single-row requests.
- **SentenceTransformers (all-mpnet-base-v2)**: Strong semantic embeddings at reasonable latency; shared for both index and queries for consistency.
- **FAISS IndexFlatL2**: Simple, fast dense retrieval with persistence; avoids external DB dependency.
- **Groq LLM (llama-3.1-8b-instant)**: Deterministic, low-latency completions suitable for API use; temperature kept low to reduce drift.
- **LangChain loaders**: PDF/CSV/Web loaders to unify ingestion without bespoke parsers.

## Project layout (top-level)
- `main.py` — FastAPI app orchestrating ML + RAG.
- `ML_layer/` — ML training/inference code and dataset.
- `RAG_layer/` — Ingestion, embeddings, vector store, and retriever/LLM pipeline.
- `requirements.txt` — Pinned runtime dependencies.
- `Dockerfile` — Container build.

## Setup (local)
1) Python 3.13 recommended (matches Docker base).
2) Install deps:
   ```bash
   pip install -r requirements.txt
   ```
3) Set environment for Groq:
   ```bash
   export GROQ_API_KEY=<your_key>
   ```
4) (Optional) Build or refresh the FAISS index:
   ```bash
   python RAG_layer/mainIngestionPipeline.py
   ```

## Running the service (local)
```bash
python main.py
```

## Running with Docker
```bash
docker build -t house-rent-rag .
docker run -p 8000:8000 -e GROQ_API_KEY=<your_key> house-rent-rag
```

## API usage
- **Endpoint**: POST `/`
- **Request body** (example):
```json
{
  "bhk": 2,
  "size": 950,
  "floor": "5 out of 12",
  "furnishing_status": "Semi-Furnished",
  "bathroom": 2,
  "city": "Mumbai",
  "dataset_path": "./ML_layer/House_Rent_Dataset.csv",
  "data_dir": "./RAG_layer/data"
}
```
- **Response**: Predicted rent plus RAG-generated narrative sections (`investment_explanation`, `investment_drivers`, `investment_risks`, `key_assumptions`, `limitations_and_uncertainty`).

## Data expectations
- `ML_layer/House_Rent_Dataset.csv` — training data with columns used in `ML_pred.py`.
- `user_context.csv` — default single-row inference example (can be overridden by request payload).
- RAG corpus under `RAG_layer/data/` with PDFs, CSVs, and `links.txt` for web sources.

## Notes and caveats
- Ensure `GROQ_API_KEY` is set; otherwise LLM calls will fail.
- If FAISS artifacts (`faiss.index`, `metadata.pkl`) are missing, they will be built on first request (may add cold-start latency).
- The RF model is trained on each process start; for production, consider persisting the fitted model to avoid retrain on every boot.
- Thread counts for BLAS are capped in `main.py` to reduce CPU contention in containers.

## Extending
- Swap embedding model or FAISS metric in `RAG_layer/vectordb.py` as needed.
- Add more loaders or preprocessors in `RAG_layer/data_ingestion.py` for new data types.
- Introduce validation tests around feature engineering and retrieval outputs before deploying changes.
