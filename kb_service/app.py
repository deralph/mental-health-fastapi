"""Knowledge base retrieval service for the mental health chatbot."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:
    from .knowledge_base import KNOWLEDGE_BASE
except Exception:  # pragma: no cover - allow running as a script
    try:
        from knowledge_base import KNOWLEDGE_BASE  # type: ignore
    except Exception as exc:  # pragma: no cover - defensive guard for startup issues
        raise RuntimeError("Failed to import knowledge base data") from exc

app = FastAPI(
    title="Knowledge Base Service",
    description="Serves the precomputed knowledge base chunks for the chatbot service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, int]:
    """Simple readiness endpoint."""
    return {"status": "ok", "kb_items": len(KNOWLEDGE_BASE)}


@app.get("/knowledge-base")
def get_knowledge_base() -> dict[str, object]:
    """Return the full knowledge base and basic metadata."""
    return {
        "count": len(KNOWLEDGE_BASE),
        "knowledge_base": KNOWLEDGE_BASE,
    }


if __name__ == "__main__":  # pragma: no cover - manual execution helper
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
