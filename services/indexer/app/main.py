
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Literal
from rag_core.engine import ingest_file, count
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram

app = FastAPI(title="SDC — Indexer Service", version="0.6.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
Instrumentator().instrument(app).expose(app, include_in_schema=False, should_gzip=True)

INGEST_COUNTER = Counter("sdc_ingest_total", "Number of file ingestions", ["namespace", "provider"])
INGEST_HIST = Histogram("sdc_ingest_bytes", "Size of ingested files in bytes", buckets=(1e3,1e4,1e5,1e6,1e7))

class Stats(BaseModel):
    namespace: str
    chunks: int

@app.get("/health")
def health(): return {"status": "ok", "service": "indexer"}

@app.post("/upload")
async def upload(file: UploadFile = File(...), namespace: str = Form("default"), provider: Literal["openai","local"] = Form("openai")):
    try:
        data = await file.read()
        INGEST_HIST.observe(len(data))
        added = ingest_file(namespace=namespace, file_bytes=data, filename=file.filename, provider=provider)
        INGEST_COUNTER.labels(namespace=namespace, provider=provider).inc()
        return {"namespace": namespace, "chunks_added": added}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

@app.get("/stats", response_model=Stats)
def stats(namespace: str = "default", provider: Literal["openai","local"] = "openai"):
    try: return Stats(namespace=namespace, chunks=count(namespace, provider))
    except Exception as e: raise HTTPException(status_code=500, detail=f"Internal error: {e}")
