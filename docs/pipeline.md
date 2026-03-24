# Pipeline Reference

This document keeps the detailed technical reference for the end-to-end RAG pipeline.

## Full Local Environment

Use the Conda environment if you want the full pipeline locally:



```bash
conda env create -f chat_FM_env.ymlconda activate chat_FM_env
```

If the environment already exists:



```bash
conda env update -n chat_FM_env -f chat_FM_env.yml --pruneconda activate chat_FM_env
```

This environment is intended for:

-   metadata sync
-   PDF ingestion
-   chunking
-   embedding and FAISS indexing
-   CLI retrieval and answering
-   optional local GGUF inference

## Hydra Configuration

The root config is `configs/config.yaml`.

Main config groups:

-   `llm`
-   `retrieval`
-   `paths`
-   `runtime`
-   `chunking`
-   `embedder`
-   `index`
-   `eval`

`configs/ask.yaml` inherits from `config` and adds a required `question: ???` for retrieval and answer commands.

Hydra is configured to keep paths stable:

-   `hydra.job.chdir=false`
-   `hydra.run.dir=logs`

Relevant defaults for corpus refresh:

-   `sync.source: zotero`
-   `sync.zotero_json: data/tsfm_rag_corpus.json`
-   `sync.download_pdfs: true`
-   `ingest.source: arxiv`

This means the default project workflow starts from a curated Zotero JSON export of arXiv-selected papers, stores them in SQLite, and then downloads the corresponding arXiv PDFs.

## Pipeline Overview

The pipeline is:

1.  sync metadata and optionally download PDFs
2.  extract text from PDFs, with abstract fallback when extraction fails
3.  chunk documents into structured text segments
4.  build embeddings
5.  build a FAISS index
6.  retrieve relevant chunks for a question
7.  optionally rerank results with a cross-encoder
8.  build a grounded prompt and generate an answer

## Commands

### 1\. Sync Metadata And Download PDFs

Script:

-   `tsfm_bot/scripts/sync.py`

What it supports:

-   importing a curated catalog from a Zotero JSON export
-   collecting papers automatically from arXiv with a search query
-   downloading missing PDFs after either workflow

Default command:



```bash
python -m tsfm_bot.scripts.sync
```

What the default command does:

-   uses `sync.source=zotero`
-   reads `data/tsfm_rag_corpus.json`
-   upserts those papers into SQLite
-   downloads missing PDFs for the corresponding arXiv entries because `sync.download_pdfs=true`

Explicit Zotero workflow:



```bash
python -m tsfm_bot.scripts.sync   sync.source=zotero   sync.zotero_json=data/tsfm_rag_corpus.json   sync.download_pdfs=true
```

Automatic arXiv workflow from a query:



```bash
python -m tsfm_bot.scripts.sync   sync.source=arxiv   sync.query='all:"time series forecasting" AND (all:foundation OR all:pretrained OR all:"zero-shot")'   sync.max_items=200   sync.download_pdfs=true
```

Notes:

-   `sync.query` is required when `sync.source=arxiv`
-   `sync.zotero_json` is required when `sync.source=zotero`
-   the default sync source is `zotero`
-   the ingestion source label remains `arxiv` because the Zotero collector builds `Paper(source="arxiv", ...)` entries from the Zotero export when it extracts arXiv IDs

What it does:

-   loads paper metadata from the configured source
-   writes or updates the local SQLite database
-   optionally downloads PDFs in batches

Relevant config:

-   `sync.source`
-   `sync.query`
-   `sync.max_items`
-   `sync.zotero_json`
-   `sync.download_pdfs`
-   `sync.download_limit`
-   `sync.download_pause_s`

### 2\. Convert PDFs To Text

Script:

-   `tsfm_bot/ingest/pdf_to_text.py`

Command:



```bash
python -m tsfm_bot.ingest.pdf_to_text
```

What it does:

-   reads papers from the SQLite database
-   locates their PDFs on disk
-   extracts text with `pypdf` first, then `PyMuPDF` as a fallback
-   falls back to the abstract if the PDF is missing or unusable
-   writes one normalized JSON record per paper to `papers_text.jsonl`

Relevant config:

-   `ingest.source`
-   `ingest.min_pdf_chars`
-   `ingest.limit`

### 3\. Create Chunks

Script:

-   `tsfm_bot/ingest/chunk.py`

Command:



```bash
python -m tsfm_bot.ingest.chunk
```

What it does:

-   reads the normalized paper JSONL
-   splits documents into structured blocks and chunks
-   keeps overlap between chunks
-   drops the document tail after a detected references heading
-   tags blocks that look like tables
-   writes `chunks.jsonl` and a chunk manifest

Relevant config:

-   `chunking.chunk_size`
-   `chunking.overlap`
-   `chunking.min_chunk_chars`
-   `chunking.strict`

Important note:

-   chunking stops when the references section is detected

### 4\. Generate Embeddings

Script:

-   `tsfm_bot/index/embed.py`

Command:





```bash
python -m tsfm_bot.index.embed
```

What it does:

-   reads chunk text from `chunks.jsonl`
-   encodes chunks with a SentenceTransformer model
-   writes the embedding matrix and the row-to-chunk mapping
-   writes metadata describing the embedding build

Relevant config:

-   `embedder.model_name`
-   `embedder.batch_size`
-   `embedder.normalize_embeddings`
-   `embedder.text_field`
-   `embedder.limit`

### 5\. Build The FAISS Index

Script:

-   `tsfm_bot/index/faiss_index.py`

Command:



```bash
python -m tsfm_bot.index.faiss_index
```

What it does:

-   loads the previously generated embeddings
-   builds a FAISS index
-   writes the index and its metadata sidecar

Relevant config:

-   `index.metric`

Current default:

-   `metric: ip`

Why `ip` is used:

-   the embeddings are normalized
-   with normalized vectors, inner product behaves like cosine similarity
-   if you disable normalization, `l2` becomes the more natural choice

### 6\. Retrieval

Scripts:

-   `tsfm_bot/rag/retrieve.py`
-   `tsfm_bot/rag/rerank.py`

Command:



```bash
python -m tsfm_bot.rag.retrieve question="What is a zero-shot forecasting model?"
```

Example overrides:



```bash
python -m tsfm_bot.rag.retrieve   question="What is a zero-shot forecasting model?"   retrieval.top_k=5   retrieval.rerank=true   retrieval.rerank_candidate_k=50
```

What it does:

-   encodes the query with the embedding model used for indexing
-   searches the FAISS index for the nearest chunks
-   reconstructs readable retrieval results from the mapping and chunk files
-   optionally reranks the top candidates with a cross-encoder

Relevant config:

-   `retrieval.top_k`
-   `retrieval.rerank`
-   `retrieval.rerank_model_name`
-   `retrieval.rerank_candidate_k`
-   `retrieval.unique_sources`
-   `retrieval.drop_table_only_chunks`
-   `retrieval.normalize_query`

Default reranker:

-   `cross-encoder/ms-marco-MiniLM-L-6-v2`

### 7\. Retrieval Evaluation (optional)

Script:

-   `tsfm_bot/jobs/eval.py`

Command:



```bash
python -m tsfm_bot.jobs.eval
```

What it does:

-   loads test questions from the configured evaluation JSON file
-   runs retrieval for each question
-   writes the full retrieval outputs to a JSON result file

Relevant config:

-   `eval.input_path`
-   `eval.output_path`
-   `eval.top_k`
-   `eval.rerank`
-   `eval.rerank_candidate_k`

### 8\. Answer Generation

Script:

-   `tsfm_bot/rag/answer.py`

Command:



```bash
python -m tsfm_bot.rag.answer question="What is a time series foundation model?"
```

Example overrides:



```bash
python -m tsfm_bot.rag.answer   question="What is Tiny Time Mixers?"   retrieval.top_k=8   retrieval.rerank=true   llm.temperature=0.2 
```

What it does:

-   runs retrieval
-   filters retrieved chunks
-   deduplicates by source when requested
-   drops table-only chunks when requested
-   builds the final prompt from the retained chunks
-   generates the answer with the configured LLM backend
-   optionally writes the full result payload to JSON

Relevant config:

-   `retrieval.*`
-   `llm.*`
-   `runtime.json_out`
-   `runtime.print_sources`

Important implementation detail:

-   `answer.py` intentionally over-retrieves candidates before filtering so deduplication and table filtering still leave enough chunks for the final prompt

### 9\. Prompt Construction

Script:

-   `tsfm_bot/rag/prompt.py`

What it does:

-   formats the question and retrieved chunks into the final generation prompt
-   instructs the model to answer from the provided evidence only
-   discourages hallucinated references and unsupported claims

## Useful Hydra Override Examples

### Increase The Retrieval Depth



```bash
python -m tsfm_bot.rag.answer   question="Compare Chronos and TimesFM"   retrieval.top_k=10   retrieval.rerank_candidate_k=80
```

### Disable Reranking



```bash
python -m tsfm_bot.rag.answer   question="What is Lag-Llama?"   retrieval.rerank=false
```

### Use A Local GGUF Model From The CLI

Before using a local GGUF model, uncomment `- llama-cpp-python >=0.2.37` in `chat_FM_env.yml`. This adds the `llama-cpp-python` library used to run a local LLM from a `.gguf` file.

Then update the Conda environment:

```bash
conda env update -n chat_FM_env -f chat_FM_env.yml --prune
conda activate chat_FM_env
```

Once the environment has been updated, you can run:

```bash
python -m tsfm_bot.rag.answer   question="What is a time series foundation model?"   llm.provider=local   llm.model_path=/absolute/path/to/model.gguf
```

### Use The Hugging Face Provider Explicitly



```bash
python -m tsfm_bot.rag.answer   question="What is TimesFM?"   llm.provider=hf   llm.hf_model=meta-llama/Llama-3.2-1B-Instruct
```

Make sure `HF_TOKEN` is also set in your environment before running this command:


```bash
export HF_TOKEN=hf_xxx
```

## Artifacts Produced By The Pipeline

-   `data/papers.sqlite`
-   `data/raw/`
-   `data/processed/papers_text.jsonl`
-   `data/processed/chunks.jsonl`
-   `data/processed/chunks.manifest.json`
-   `data/index/embeddings.npy`
-   `data/index/embeddings.meta.json`
-   `data/index/chunk_mapping.jsonl`
-   `data/index/faiss.index`
-   `data/index/faiss.meta.json`
-   `data/eval/retrieve_test.json`
-   `data/eval/retrieve_eval.json`
-   `data/out/answer.json`

## Recommended Local Workflow

For a fresh end-to-end rebuild from the default curated Zotero catalog:


```bash
python -m tsfm_bot.scripts.syncpython -m tsfm_bot.ingest.pdf_to_textpython -m tsfm_bot.ingest.chunkpython -m tsfm_bot.index.embedpython -m tsfm_bot.index.faiss_indexpython -m tsfm_bot.rag.answer question="What is a time series foundation model?"
```

To build the corpus directly from arXiv instead, start with:


```bash
python -m tsfm_bot.scripts.sync   sync.source=arxiv   sync.query='all:"time series forecasting" AND (all:foundation OR all:pretrained OR all:"zero-shot")'   sync.max_items=200   sync.download_pdfs=true
```

Then continue with the same downstream steps.

If you change chunking, embeddings, or retrieval-index-related code, rebuild the downstream artifacts in order:


```bash
python -m tsfm_bot.ingest.chunkpython -m tsfm_bot.index.embedpython -m tsfm_bot.index.faiss_index
```