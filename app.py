import inspect
import os
import socket

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "backend.settings")

import spaces  # noqa: E402
import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from a2wsgi import WSGIMiddleware  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from backend.wsgi import application as django_wsgi_app  # noqa: E402
from core.rag_pipeline import ask_pipeline  # noqa: E402

DJANGO_PATH_PREFIXES = ("/ask", "/batch", "/chapter", "/chapters", "/health", "/admin")

django_asgi = WSGIMiddleware(django_wsgi_app)


@spaces.GPU
def ask_tutor(query: str) -> str:
    """Gradio demo handler backed by the Walpole RAG pipeline."""
    query = (query or "").strip()
    if not query:
        return "Please enter a probability or statistics question."
    result = ask_pipeline(query)
    return result.get("answer", "No response generated.")


with gr.Blocks(title="Walpole Statistics Tutor API") as demo:
    gr.Markdown("# Walpole Statistics Tutor API")
    gr.Markdown(
        "Backend API endpoints (`/ask/`, `/batch/`, `/chapters/`, `/health/`) are served alongside this Space."
    )
    question_box = gr.Textbox(label="Ask a question", placeholder="e.g. What is variance?")
    answer_box = gr.Markdown(label="Answer")
    submit_btn = gr.Button("Ask")
    submit_btn.click(fn=ask_tutor, inputs=question_box, outputs=answer_box)

fastapi_app = FastAPI(title="Walpole Agent Backend")
mount_kwargs = {"path": "/"}
if "ssr_mode" in inspect.signature(gr.mount_gradio_app).parameters:
    mount_kwargs["ssr_mode"] = False
gradio_app = gr.mount_gradio_app(fastapi_app, demo, **mount_kwargs)


async def app(scope, receive, send):
    """Dispatch REST API routes to Django while serving Gradio at root."""
    if scope["type"] == "http" and scope.get("path", "").startswith(DJANGO_PATH_PREFIXES):
        await django_asgi(scope, receive, send)
    else:
        await gradio_app(scope, receive, send)


if __name__ == "__main__":
    port = int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        in_use = sock.connect_ex(("127.0.0.1", port)) == 0
    print(
        f"[STARTUP] PORT={os.environ.get('PORT')} GRADIO_SERVER_PORT={os.environ.get('GRADIO_SERVER_PORT')} "
        f"chosen_port={port} port_in_use_before_uvicorn={in_use}",
        flush=True,
    )
    uvicorn.run(app, host="0.0.0.0", port=port)
