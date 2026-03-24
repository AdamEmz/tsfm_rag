# Gradio And Deployment Notes

This document focuses on the lightweight app setup and Hugging Face Spaces deployment path.

## Minimal Environment For The Gradio App

For a provider-only Gradio app or Hugging Face Space, the dependencies in `requirements.txt` are enough:

```bash
pip install -r requirements.txt
```

The Gradio app depends on:
- `gradio`
- `numpy`
- `sentence-transformers`
- `faiss-cpu`
- `huggingface_hub`
- `tqdm`
- `hydra-core`

## Required Environment Variables

Set these when you want to generate answers through the Hugging Face provider:

```bash
export TSFM_LLM_PROVIDER=hf
export TSFM_HF_MODEL=meta-llama/Llama-3.2-1B-Instruct
export HF_TOKEN=hf_xxx
```

Optional:

```bash
export TSFM_FAISS_META=data/index/faiss.meta.json
```

## Run The App Locally

```bash
python app.py
```

The root `app.py` and `web.py` both expose the Gradio demo from `tsfm_bot/web/app.py`.

Current app characteristics:
- provider-only generation through Hugging Face
- no local GGUF download or local GGUF UI fields
- simple interface with question, retrieval controls, and max token limit

## Hugging Face Spaces Notes

The root `README.md` frontmatter is used by Hugging Face Spaces:
- `sdk: gradio`
- `app_file: app.py`
- `python_version: "3.10"`

If you deploy a separate Space repository, you usually only need:
- `README.md`
- `app.py`
- `requirements.txt`
- the relevant `tsfm_bot/` modules
- the retrieval artifacts required by the app

For the current app, the most important retrieval artifacts are:
- `data/index/faiss.index`
- `data/index/chunk_mapping.jsonl`
- `data/index/faiss.meta.json`
- `data/processed/chunks.jsonl`

## Local GGUF Support

The CLI answer pipeline can also use a local GGUF model:

```bash
export TSFM_LLM_PROVIDER=local
export TSFM_LLM_MODEL_PATH=/absolute/path/to/model.gguf
```

Note:
- the Gradio app is intentionally provider-only
- local GGUF loading is still available from the core answer pipeline
