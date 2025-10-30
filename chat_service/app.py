"""Chat service for the mental health assistant."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
dotenv_path = BASE_DIR / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path)
else:
    load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY env var before starting the server (check .env or env vars)")

KB_SERVICE_URL = os.getenv("KB_SERVICE_URL", "http://localhost:8001")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(
    title="Mental Health Chat Service",
    description="RAG chat API that fetches its knowledge base from the kb_service.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EMBEDDING_DIM: int = 0
EMB_MATRIX: Optional[np.ndarray] = None
KB_ITEMS: List[Dict[str, Any]] = []


class ChatRequest(BaseModel):
    query: str = Field(..., description="User question")
    top_k: int = Field(3, ge=1, le=10, description="How many chunks to retrieve")
    threshold: float = Field(0.0, ge=-1.0, le=1.0, description="Cosine min score")
    embed_model: str = Field("text-embedding-3-small", description="OpenAI embedding model")
    chat_model: str = Field("gpt-4o-mini", description="OpenAI chat model")
    temperature: float = Field(0.7, ge=0.0, le=1.0)
    max_tokens: int = Field(800, ge=64, le=2000)
    safety_note: bool = Field(True, description="Append crisis/safety footer")


class SourceItem(BaseModel):
    chunk_id: str
    source: str
    page: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    retrieved_context: List[str]
    timing_ms: float


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _get_query_embedding(text: str, model: str) -> np.ndarray:
    resp = client.embeddings.create(model=model, input=text)
    vec = np.array(resp.data[0].embedding, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def _semantic_search(query: str, top_k: int, threshold: float, embed_model: str) -> List[Dict[str, Any]]:
    if EMB_MATRIX is None or not KB_ITEMS:
        raise RuntimeError("Embeddings matrix not initialized on startup")

    q_emb = _get_query_embedding(query, model=embed_model)
    scores = EMB_MATRIX @ q_emb

    idxs = np.argsort(-scores)[: top_k * 3]
    results: List[Dict[str, Any]] = []
    for i in idxs:
        score = float(scores[i])
        if score < threshold:
            continue
        item = KB_ITEMS[i]
        results.append(
            {
                "chunk_id": item.get("chunk_id", str(i)),
                "text": item.get("text", ""),
                "source": item.get("source", "unknown"),
                "page": int(item.get("page", 0)),
                "score": round(score, 4),
            }
        )
        if len(results) >= top_k:
            break
    return results


def _build_messages(query: str, contexts: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    context_text = "\n\n".join(
        [f"[{r['source']} p{r['page']}] {r['text']}" for r in contexts]
    )
    system = (
        "You are a compassionate mental health assistant. Use the provided context "
        "to answer the user. If no context is available, offer general, supportive "
        "guidance grounded in evidence-based self-help, and recommend professional help "
        "when appropriate. Do not diagnose. Be warm, validating, and practical."
    )
    user_msg = f"Context:\n{context_text}\n\nUser question:\n{query}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]


def _safety_footer() -> str:
    return (
        "\n\n—\nIf you’re in crisis or thinking about self-harm:\n"
        "• US: Call/text **988** (Suicide & Crisis Lifeline)\n"
        "• US Text: **HOME** to **741741** (Crisis Text Line)\n"
        "• Global centers: International Association for Suicide Prevention\n"
        "  (search: IASP Crisis Centres). If in immediate danger, call local emergency services."
    )


def _load_knowledge_base() -> List[Dict[str, Any]]:
    url = f"{KB_SERVICE_URL.rstrip('/')}/knowledge-base"
    try:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
    except requests.RequestException as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(f"Failed to fetch knowledge base from {url}: {exc}") from exc

    payload = response.json()
    if isinstance(payload, dict) and "knowledge_base" in payload:
        kb_data = payload["knowledge_base"]
    else:
        kb_data = payload

    if not isinstance(kb_data, list):
        raise RuntimeError("Knowledge base response has unexpected format")

    return kb_data


@app.on_event("startup")
def _startup() -> None:
    global KB_ITEMS, EMB_MATRIX, EMBEDDING_DIM

    logging.info("startup: fetching knowledge base from kb_service")
    kb_items = _load_knowledge_base()

    if not kb_items:
        raise RuntimeError("Received empty knowledge base from kb_service")

    dims: Dict[int, int] = {}
    for item in kb_items:
        d = len(item.get("embedding", []))
        dims[d] = dims.get(d, 0) + 1

    dims_filtered = {k: v for k, v in dims.items() if k > 0}
    if not dims_filtered:
        raise RuntimeError("No non-empty embeddings found in knowledge base")

    EMBEDDING_DIM = max(dims_filtered, key=dims_filtered.get)
    filtered = [item for item in kb_items if len(item.get("embedding", [])) == EMBEDDING_DIM]

    if not filtered:
        raise RuntimeError("No embeddings with a consistent dimension found in knowledge base")

    KB_ITEMS = filtered
    emb_matrix = np.array([item["embedding"] for item in KB_ITEMS], dtype=np.float32)
    EMB_MATRIX = _normalize_rows(emb_matrix)

    logging.info("[startup] Loaded %d KB items with dim=%d", len(KB_ITEMS), EMBEDDING_DIM)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "kb_items": len(KB_ITEMS), "embedding_dim": EMBEDDING_DIM}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    t0 = time.time()

    try:
        results = _semantic_search(
            query=payload.query,
            top_k=payload.top_k,
            threshold=payload.threshold,
            embed_model=payload.embed_model,
        )
    except Exception as exc:  # pragma: no cover - runtime error handling
        logging.exception("Embedding/search error")
        raise HTTPException(status_code=500, detail=f"Embedding/search error: {exc}")

    messages = _build_messages(payload.query, results)

    try:
        completion = client.chat.completions.create(
            model=payload.chat_model,
            messages=messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        choice = completion.choices[0]
        try:
            answer = choice.message.content
        except Exception:
            try:
                answer = choice["message"]["content"]  # type: ignore[index]
            except Exception:
                answer = getattr(choice, "text", "") or ""
    except Exception as exc:  # pragma: no cover - runtime error handling
        logging.exception("OpenAI chat error")
        raise HTTPException(status_code=500, detail=f"OpenAI chat error: {exc}")

    if payload.safety_note:
        answer = f"{answer}{_safety_footer()}"

    timing_ms = round((time.time() - t0) * 1000.0, 2)

    return ChatResponse(
        answer=answer,
        sources=[
            SourceItem(
                chunk_id=r["chunk_id"],
                source=r["source"],
                page=r["page"],
                score=r["score"],
            )
            for r in results
        ],
        retrieved_context=[r["text"] for r in results],
        timing_ms=timing_ms,
    )


@app.get("/{full_path:path}")
def any_route(full_path: str) -> Dict[str, Any]:
    return {"status": "ok", "any_route": True, "path": full_path}


if __name__ == "__main__":  # pragma: no cover - manual execution helper
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
