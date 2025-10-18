
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Literal
from rag_core.engine import answer, count
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram

app = FastAPI(title="SDC — Query Service", version="0.6.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
Instrumentator().instrument(app).expose(app, include_in_schema=False, should_gzip=True)

ASK_COUNTER = Counter("sdc_ask_total", "Number of questions asked", ["namespace","provider"])
ASK_LATENCY = Histogram("sdc_ask_latency_seconds", "Latency of /ask", buckets=(0.05,0.1,0.2,0.5,1,2,5))

class AskRequest(BaseModel):
    question: str = Field(...)
    namespace: str = Field(default="default")
    top_k: int = Field(default=4, ge=1, le=20)
    provider: Literal["openai", "local"] = Field(default="openai")

class AskResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)

class Stats(BaseModel):
    namespace: str
    chunks: int

@app.get("/health")
def health(): return {"status": "ok", "service": "query"}

@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    import time
    t0 = time.time()
    try:
        ans, src = answer(payload.namespace, payload.question, payload.top_k, payload.provider)
        return AskResponse(answer=ans, sources=src)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
    finally:
        ASK_COUNTER.labels(namespace=payload.namespace, provider=payload.provider).inc()
        ASK_LATENCY.observe(time.time() - t0)

@app.get("/stats", response_model=Stats)
def stats(namespace: str = "default", provider: Literal["openai","local"] = "openai"):
    try: return Stats(namespace=namespace, chunks=count(namespace, provider))
    except Exception as e: raise HTTPException(status_code=500, detail=f"Internal error: {e}")
