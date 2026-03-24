import os
from typing import Any

import gradio as gr

from tsfm_bot.rag.answer import answer_question


def _format_sources(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "No source retained."
    lines = []
    for src in sources:
        idx = src.get("index")
        title = src.get("title") or "Unknown title"
        url = src.get("url") or ""
        source_id = src.get("source_id") or ""
        lines.append(f"- [{idx}] {title} ({source_id})\n  {url}")
    return "\n".join(lines)


def ask(
    question: str,
    top_k: int,
    rerank: bool,
    unique_sources: bool,
    llm_max_tokens: int,
):
    question = (question or "").strip()
    if not question:
        return "Empty question.", ""

    try:
        result = answer_question(
            question=question,
            top_k=int(top_k),
            faiss_meta=os.getenv("TSFM_FAISS_META", "data/index/faiss.meta.json"),
            rerank=bool(rerank),
            rerank_candidate_k=max(int(top_k) * 10, 50),
            unique_sources=bool(unique_sources),
            drop_table_only_chunks=True,
            llm_provider="hf",
            llm_hf_model=(os.getenv("TSFM_HF_MODEL") or "").strip() or None,
            llm_max_tokens=int(llm_max_tokens),
            llm_temperature=0.1,
            quiet_libs=False,
        )
    except Exception as exc:
        err = f"Inference error: {exc}"
        return err, ""

    answer = result.get("answer", "")
    sources_md = _format_sources(result.get("sources", []))
    return answer, sources_md


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="TSFM RAG Chatbot") as demo:
        gr.Markdown(
            "## TS Foundation Models RAG\n"
            "Ask a question about the indexed papers (arXiv/Zotero).\n\n"
            "This Gradio interface uses only the Hugging Face provider."
        )

        with gr.Row():
            question = gr.Textbox(
                label="Question",
                placeholder="What are Tiny Time Mixers?",
                lines=3,
            )

        with gr.Row():
            top_k = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Top-K")
            rerank = gr.Checkbox(value=True, label="Rerank")
            unique_sources = gr.Checkbox(value=True, label="Unique sources")

        with gr.Row():
            llm_max_tokens = gr.Slider(minimum=64, maximum=1024, value=384, step=32, label="Max tokens")

        submit = gr.Button("Ask", variant="primary")

        answer_box = gr.Textbox(label="Answer", lines=12)
        sources_box = gr.Markdown(label="Sources")

        submit.click(
            fn=ask,
            inputs=[
                question,
                top_k,
                rerank,
                unique_sources,
                llm_max_tokens,
            ],
            outputs=[answer_box, sources_box],
        )

    return demo


demo = build_demo()


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
