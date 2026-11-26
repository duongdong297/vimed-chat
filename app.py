"""Giao diện tra cứu sức khỏe ViMed Chat, trích xuất từ tài liệu."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import gradio as gr
import numpy as np

from vicare_safe.confidence import ConfidenceModel
from vicare_safe.data import load_kb
from vicare_safe.pipeline import ViCareSafe, build_restorer
from vicare_safe.retrieval import HybridRetriever, Reranker, load_embedder

ROOT = Path(__file__).resolve().parent

try:
    import torch
    torch.set_num_threads(max(1, os.cpu_count() or 1))
except ImportError:  # pragma: no cover
    pass


def build_app() -> ViCareSafe:
    t0 = time.time()
    kb = load_kb()
    emb = np.load(ROOT / "artifacts/e5_small_chunks.f16.npy").astype(np.float32)
    ids = json.loads((ROOT / "artifacts/chunk_ids.json").read_text())["ids"]
    if ids != [c["id"] for c in kb.chunks]:
        raise RuntimeError("Embedding tính sẵn không khớp kho tài liệu – chạy lại scripts/build_embeddings.py")
    conf, meta = ConfidenceModel.load(ROOT / "artifacts/confidence.json")
    retr = HybridRetriever(kb.chunks, emb, load_embedder(),
                           Reranker(max_length=int(meta.get("rerank_max_len", 320))))
    app = ViCareSafe(retr, build_restorer(kb), conf, tau=float(meta["tau"]), n_cand=int(meta.get("n_cand", 10)))
    print(f"ViMed Chat sẵn sàng sau {time.time() - t0:.0f}s", flush=True)
    return app


APP = build_app()


def _user_turns(history) -> list[str]:
    turns = []
    for item in history or []:
        if isinstance(item, dict):
            if item.get("role") == "user":
                c = item.get("content")
                if isinstance(c, list):
                    c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
                if isinstance(c, str) and c.strip():
                    turns.append(c)
        elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
            turns.append(item[0])
    return turns


def chat(message, history):
    t0 = time.time()
    a = APP.ask(str(message), _user_turns(history))
    text = a.markdown.replace("ViCare hiểu", "Hệ thống hiểu").replace("ViCare không đưa ra câu trả lời", "Hệ thống không đưa ra câu trả lời")
    return text + f"\n\n<sub>Hoàn tất trong {time.time() - t0:.1f} giây · trích xuất từ tài liệu</sub>"


def results_markdown() -> str:
    path = ROOT / "research/results/ui-research-summary-v1.md"
    if not path.exists():
        return "Chưa có kết quả nghiên cứu trong thư mục này."
    return path.read_text(encoding="utf-8")


CSS = """
:root { color-scheme: light; --page:#f5f4ee; --text:#203634; --line:#d1ded5; --heading:#173c38; --muted:#536b65; --subtle:#526b65; --border:#b9cec1; --surface:#fffefa; --soft-border:#c9dbcf; --soft:#e5eee7; --hover:#1d4943; --secondary:#3f5c54; --notice-text:#5d5141; --notice-bg:#f2ece0; --focus:#21847b; --selection:#b9ddd0; --action-bg:#173c38; --action-text:#fffefa; --action-hover:#1d4943; }
:root.dark { color-scheme: dark; --page:#17231f; --text:#e5eee7; --line:#425a4e; --heading:#e5eee7; --muted:#bdd2c3; --subtle:#bdd2c3; --border:#557365; --surface:#22332b; --soft-border:#557365; --soft:#304b3d; --hover:#d0e7d7; --secondary:#c8dbce; --notice-text:#f4e5c9; --notice-bg:#493e2f; --focus:#8ed1bc; --selection:#557e68; --action-bg:#cde5d6; --action-text:#173c38; --action-hover:#e5eee7; }
html, body, .app, .gradio-container { background: var(--page) !important; color: var(--text) !important; }
.gradio-container { max-width: 1440px !important; margin: auto !important; padding: 0 16px 40px !important; font-family: ui-sans-serif, system-ui, sans-serif !important; }
.gradio-container .main { padding: 16px 8px !important; }
.gradio-container .main :is(.wrap, .contain), #main-tabs { min-width: 0 !important; max-width: 100%; }
#topbar { position: relative; border-bottom: 1px solid var(--line); padding: 22px 0 19px; margin-bottom: 22px; }
#topbar h1 { font-size: 21px; letter-spacing: -0.025em; margin: 0; color: var(--heading); font-weight: 750; }
#topbar p { margin: 3px 0 0; color: var(--muted); font-size: 13px; }
#main-tabs [role="tab"] { color: var(--secondary) !important; border: 0 !important; border-radius: 8px !important; padding: 10px 16px !important; }
#main-tabs [role="tab"]::after { display: none !important; }
#main-tabs [role="tab"]:hover { background: var(--notice-bg) !important; }
#main-tabs [role="tab"][aria-selected="true"] { background: var(--soft) !important; color: var(--heading) !important; font-weight: 650 !important; }
#topbar .block:has(#theme-toggle) { position: absolute !important; right: 0; top: 22px; width: auto !important; min-width: 0 !important; }
#theme-toggle { border: 1px solid var(--border); border-radius: 8px; background: var(--surface); color: var(--heading); padding: 8px 12px; cursor: pointer; font: inherit; }
#theme-toggle:hover { background: var(--soft); }
#topbar { padding-right: 100px !important; }
#shell { gap: 32px; align-items: start; }
#primary h2 { color: var(--heading); font-size: 30px; line-height: 1.18; letter-spacing: -0.03em; margin: 0 0 8px; }
#primary > .markdown p { color: var(--subtle); font-size: 15px; line-height: 1.6; }
#chat-area { margin-top: 12px; }
#chat-history { border: 1px solid var(--border) !important; border-radius: 14px !important; background: var(--surface) !important; min-height: 340px; }
#chat-history .bubble-wrap { background: var(--surface) !important; }
#chat-history .placeholder { max-width: 450px; }
#chat-history .placeholder h3 { color: var(--heading); font-size: 21px; margin-bottom: 8px; }
#chat-history .placeholder p { color: var(--muted); line-height: 1.6; }
#chat-history .example { background: var(--surface) !important; border: 1px solid var(--soft-border) !important; color: var(--text) !important; }
#chat-history .example:hover { background: var(--soft) !important; }
#chat-history .user.message { background: var(--soft) !important; color: var(--heading) !important; }
#chat-history .bot.message { background: var(--page) !important; color: var(--text) !important; }
#chat-history .icon-button { background: var(--surface) !important; color: var(--secondary) !important; }
#chat-history .icon-button:hover { background: var(--soft) !important; }
#chat-area :is(.gr-group, .styler, .form):has(#chat-input) { background: transparent !important; border: 0 !important; }
#chat-input { margin-top: 10px !important; padding: 10px !important; border: 1px solid var(--border) !important; border-radius: 14px !important; background: var(--surface) !important; }
#chat-input textarea { border-radius: 12px !important; background: var(--page) !important; color: var(--text) !important; }
#chat-input textarea::placeholder { color: var(--muted) !important; opacity: 1; }
#chat-input [data-testid="submit-button"] { background: var(--action-bg) !important; color: var(--action-text) !important; border: 1px solid var(--action-bg) !important; font-weight: 650; min-height: 42px; padding: 0 16px; }
#chat-input [data-testid="submit-button"]:hover:not(:disabled) { background: var(--action-hover) !important; }
#chat-input [data-testid="submit-button"]:disabled { background: var(--soft-border) !important; border-color: var(--soft-border) !important; color: var(--subtle) !important; cursor: not-allowed; }
#side-panel { background: var(--soft); border-radius: 14px; padding: 22px 24px !important; }
#side-panel h3 { font-size: 16px; color: var(--hover); margin: 0 0 10px; }
#side-panel p, #side-panel li { color: var(--secondary); font-size: 14px; line-height: 1.6; }
#side-panel hr { border: 0; border-top: 1px solid var(--soft-border); margin: 22px 0; }
#notice { color: var(--notice-text); background: var(--notice-bg); border-radius: 12px; padding: 14px 18px; font-size: 13px; line-height: 1.6; margin: 20px 0 0; }
#research { width: 100%; min-width: 0 !important; max-width: 900px; margin: 12px auto; overflow: hidden; }
#research .block, #research .prose { min-width: 0 !important; max-width: 100%; }
#research table { display: block; width: 100%; max-width: 100%; overflow-x: auto; font-variant-numeric: tabular-nums; }
#research :is(th, td) { min-width: 90px; white-space: normal; overflow-wrap: normal; }
#research :is(th, td):first-child { min-width: 150px; }
#research :is(table, th, td) { border-color: var(--border) !important; }
button:focus-visible, textarea:focus-visible, a:focus-visible { outline: 3px solid var(--focus) !important; outline-offset: 3px; }
::selection { background: var(--selection); color: var(--heading); }
@media (max-width: 760px) {
  .gradio-container { padding: 0 16px 28px !important; width: 100% !important; min-width: 0 !important; box-sizing: border-box; }
  .gradio-container .main, .gradio-container .main :is(.wrap, .contain), #main-tabs { width: 100% !important; min-width: 0 !important; max-width: 100% !important; box-sizing: border-box; }
  #research { width: calc(100vw - 48px) !important; max-width: calc(100vw - 48px) !important; }
  .gradio-container .main { padding: 16px 0 !important; }
  #shell { flex-direction: column !important; gap: 20px; }
  #primary, #side-panel { min-width: 0 !important; width: 100% !important; flex-basis: auto !important; }
  #primary { overflow: hidden; }
  #topbar { padding: 16px 0; margin-bottom: 18px; }
  #primary h2 { font-size: 25px; }
  #side-panel { margin-top: 0; }
  #chat-history { height: 280px !important; min-height: 240px !important; }
}
"""

EXAMPLES = [
    "Trẻ bị sốt cần được theo dõi như thế nào?",
    "Viêm gan B có thể lây qua đường nào?",
    "gia vang hom nay bao nhieu?",
]

with gr.Blocks(title="ViMed Chat – Tra cứu sức khỏe", analytics_enabled=False) as demo:
    with gr.Column(elem_id="topbar"):
        gr.Markdown("# ViMed Chat\nTra cứu thông tin sức khỏe từ tài liệu tiếng Việt")
        gr.HTML('<button id="theme-toggle" type="button" aria-pressed="false">Sáng</button>')
    with gr.Tabs(elem_id="main-tabs"):
        with gr.Tab("Tra cứu"):
            with gr.Row(elem_id="shell"):
                with gr.Column(scale=3, min_width=320, elem_id="primary"):
                    gr.Markdown("## Bạn muốn tìm hiểu điều gì?\nĐặt một câu hỏi bằng tiếng Việt. Bạn có thể viết có dấu hoặc không dấu.")
                    gr.Markdown("Không nhập thông tin cá nhân. Nếu có dấu hiệu cấp cứu, gọi **115** hoặc liên hệ cấp cứu địa phương.", elem_id="notice")
                    with gr.Column(elem_id="chat-area"):
                        gr.ChatInterface(
                            fn=chat,
                            chatbot=gr.Chatbot(
                                elem_id="chat-history", height=400, show_label=False,
                                placeholder="<p>Nhập câu hỏi bên dưới để bắt đầu.</p>",
                            ),
                            textbox=gr.Textbox(elem_id="chat-input", placeholder="Ví dụ: Viêm gan B lây qua đường nào?", show_label=False, submit_btn="Tìm thông tin", stop_btn="Dừng"),
                            examples=EXAMPLES, examples_label="Thử một câu hỏi", cache_examples=False,
                            analytics_enabled=False,
                        )
                    gr.Markdown("Thông tin chỉ mang tính tham khảo, không thay thế tư vấn y tế.")
                with gr.Column(scale=1, min_width=240, elem_id="side-panel"):
                    gr.Markdown("""### Trước khi bắt đầu

Hệ thống tìm các đoạn phù hợp trong kho tài liệu và hiển thị nguồn để bạn tự đối chiếu.

---

### Khi đọc kết quả

- Kiểm tra đoạn trích và nguồn gốc.
- Mức tin cậy cho biết khả năng tìm đúng tài liệu, không phải độ đúng y khoa.
- Hệ thống có thể không tìm thấy thông tin phù hợp.

---

### Cần trợ giúp khẩn cấp?

Nếu có dấu hiệu nguy hiểm, liên hệ cấp cứu địa phương hoặc gọi **115** tại Việt Nam.
""")
        with gr.Tab("Nghiên cứu"):
            with gr.Column(elem_id="research"):
                gr.Markdown(results_markdown())

if __name__ == "__main__":
    theme = gr.themes.Base(primary_hue="teal", neutral_hue="slate")
    demo.queue(default_concurrency_limit=1).launch(
        theme=theme, css=CSS, head="""<script>
        (() => {
          const key = 'dau-nguon-theme';
          let saved = null;
          try { saved = localStorage.getItem(key); } catch (_) {}
          let dark = saved ? saved === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
          function apply() {
            document.documentElement.classList.toggle('dark', dark);
            if (document.body) document.body.classList.toggle('dark', dark);
            const button = document.getElementById('theme-toggle');
            if (button) { button.textContent = dark ? 'Tối' : 'Sáng'; button.setAttribute('aria-pressed', String(dark)); button.setAttribute('aria-label', 'Chế độ tối'); }
          }
          apply();
          document.addEventListener('DOMContentLoaded', apply);
          const observer = new MutationObserver(() => { if (document.getElementById('theme-toggle')) { apply(); observer.disconnect(); } });
          observer.observe(document.documentElement, {childList: true, subtree: true});
          document.addEventListener('click', event => {
            if (event.target.closest('#theme-toggle')) { dark = !dark; try { localStorage.setItem(key, dark ? 'dark' : 'light'); } catch (_) {} apply(); }
          });
        })();
        </script>""",
        server_name="127.0.0.1", share=False,
    )
