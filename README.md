# TS Foundation Chatbot

TS Foundation Chatbot is a retrieval-augmented chatbot for time-series foundation model literature. It builds a paper corpus from curated Zotero exports or directly from arXiv queries, indexes it with SentenceTransformers and FAISS, and serves grounded answers through a Gradio interface backed by the Hugging Face provider.

## Highlights

- End-to-end RAG pipeline for a focused research domain: time-series forecasting papers.
- Two ingestion modes: a curated Zotero JSON workflow and automatic arXiv collection from a search query.
- Shared retrieval and answer core for both CLI workflows and the Gradio app.
- Hydra-based configuration for reproducible experiments and parameter overrides.
- Lightweight Gradio deployment path for Hugging Face Spaces.
- Retrieval stack with embeddings, FAISS search, optional cross-encoder reranking, and source deduplication plus chunk filtering.

## Demo

Live demo: [Hugging Face Space](https://huggingface.co/spaces/AdamEmz/tsfm-rag)

![Interface du projet](docs/images/hf_screen.png)

The repository is already structured for a simple Hugging Face Spaces deployment:
- `app.py` is the root Gradio entrypoint.
- `requirements.txt` contains the lightweight app dependencies.
- the Hugging Face frontmatter at the top of this README is preserved for Spaces.

Example questions:
- `What are Tiny Time Mixers?`
- `What is a time series foundation model?`
- `What kind of data is used to train time series foundation models?`

## Architecture

```mermaid
flowchart LR
    A[Zotero JSON or arXiv query] --> B[Sync + PDF download]
    B --> C[PDF to text]
    C --> D[Chunking]
    D --> E[SentenceTransformers embeddings]
    E --> F[FAISS index]
    F --> G[Retriever + reranker]
    G --> H[Prompt builder]
    H --> I[Hugging Face generation]
    I --> J[Gradio app / CLI]
```

## Tech Stack

- Python 3.10
- Gradio
- Hydra
- SentenceTransformers
- FAISS
- Hugging Face Inference
- SQLite

## Quick Start

### Run The Minimal Gradio App

Install the lightweight app dependencies:

```bash
pip install -r requirements.txt
```

Set the provider environment variables:

```bash
export TSFM_LLM_PROVIDER=hf
export TSFM_HF_MODEL=meta-llama/Llama-3.2-1B-Instruct
export HF_TOKEN=hf_xxx
```

Optional:

```bash
export TSFM_FAISS_META=data/index/faiss.meta.json
```

Launch the UI:

```bash
python app.py
```

Notes:
- the Gradio app is provider-only
- the retrieval artifacts must already exist
- `TSFM_FAISS_META` is optional if you keep the default path

### Rebuild The Full Pipeline Locally

Use the Conda environment when you want to rebuild the corpus and index:

```bash
conda env create -f chat_FM_env.yml
conda activate chat_FM_env
```

Default catalog refresh from the curated Zotero export configured in `configs/config.yaml`:

```bash
python -m tsfm_bot.scripts.sync
```

Explicit Zotero import command:

```bash
python -m tsfm_bot.scripts.sync   sync.source=zotero   sync.zotero_json=data/tsfm_rag_corpus.json   sync.download_pdfs=true
```

Automatic arXiv collection from a query:

```bash
python -m tsfm_bot.scripts.sync   sync.source=arxiv   sync.query='all:"time series forecasting" AND (all:foundation OR all:pretrained OR all:"zero-shot")'   sync.max_items=200   sync.download_pdfs=true
```

Then continue with indexing:

```bash
python -m tsfm_bot.ingest.pdf_to_text
python -m tsfm_bot.ingest.chunk
python -m tsfm_bot.index.embed
python -m tsfm_bot.index.faiss_index
```

Ask a question from the CLI:

```bash
python -m tsfm_bot.rag.answer question="What is a time series foundation model?"
```

## Repository Layout

- `tsfm_bot/web/app.py`: Gradio interface
- `tsfm_bot/rag/answer.py`: end-to-end RAG answer pipeline
- `tsfm_bot/rag/retrieve.py`: retrieval core and CLI
- `tsfm_bot/index/`: embedding and FAISS indexing steps
- `tsfm_bot/ingest/`: PDF extraction and chunking
- `tsfm_bot/scripts/sync.py`: metadata sync and PDF download
- `configs/`: Hydra configuration tree

## Documentation

- Detailed pipeline reference: [docs/pipeline.md](docs/pipeline.md)
- Gradio and Hugging Face Spaces deployment notes: [docs/deployment.md](docs/deployment.md)

## Current Limitations

- The Gradio app uses the Hugging Face provider only.
- The web app expects prebuilt retrieval artifacts rather than building the index on demand.
- Retrieval quality depends on the freshness of the chunking and indexing artifacts.
- Network latency or provider availability can affect answer generation time.
