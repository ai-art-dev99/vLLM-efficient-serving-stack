import os
import json
import asyncio
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, Request, Response, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, PlainTextResponse
import httpx
import logging
from pydantic import BaseModel, Field

# OpenTelemetry (optional)
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("router")

# --- OTel setup (if endpoint present) ---
otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
if otlp_endpoint:
    resource = Resource.create({"service.name": "vllm-router"})
    provider = TracerProvider(resource=resource)
    processor = BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True))
    provider.add_span_processor(processor)
    trace.set_tracer_provider(provider)

app = FastAPI(title="vLLM Router", version="1.0.0")
FastAPIInstrumentor().instrument_app(app)
HTTPXClientInstrumentor().instrument()

def _split(urls: str) -> List[str]:
    return [u.strip() for u in urls.split(",") if u.strip()] if urls else []

BACKENDS = {
    "awq": _split(os.getenv("VLLM_AWQ_URLS", "http://vllm-awq:8000")),
    "gptq": _split(os.getenv("VLLM_GPTQ_URLS", "http://vllm-gptq:8000")),
    "gguf": _split(os.getenv("VLLM_GGUF_URLS", "http://vllm-gguf:8000")),
}
DEFAULT_BACKEND = os.getenv("DEFAULT_BACKEND", "awq")

# simple round-robin indices
_rr_idx: Dict[str, int] = {k: 0 for k in BACKENDS}

def _pick_backend(quant_hint: Optional[str]) -> str:
    key = (quant_hint or DEFAULT_BACKEND).lower()
    urls = BACKENDS.get(key) or BACKENDS[DEFAULT_BACKEND]
    i = _rr_idx[key] = (_rr_idx[key] + 1) % max(1, len(urls))
    return urls[i]

# --- Models ---
class ChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    stream: Optional[bool] = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = Field(default=None, alias="max_completion_tokens")
    extra_body: Optional[Dict[str, Any]] = None

class AdminLoadAdapter(BaseModel):
    backend: str
    source: str = Field(description="hf|disk")
    adapter: str = Field(description="HF repo id or disk path")
    name: str = Field(description="name to register adapter as")

# --- Utilities ---
async def _fanout_load_adapter(backend_key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    urls = BACKENDS.get(backend_key, [])
    if not urls:
        raise HTTPException(400, f"Unknown backend {backend_key}")
    results = {}
    async with httpx.AsyncClient(timeout=120) as client:
        for base in urls:
            try:
                r = await client.post(f"{base}/v1/load_lora_adapter", json=payload)
                results[base] = r.json() if r.headers.get("content-type","").startswith("application/json") else {"status": r.status_code, "text": r.text}
            except Exception as e:
                results[base] = {"error": str(e)}
    return results

def _inject_lora(extra_body: Dict[str, Any], adapter_name: str) -> Dict[str, Any]:
    # vLLM allows vendor params via extra_body; lora payload keys vary by version.
    # We include both shapes so one will be accepted and the other ignored.
    eb = dict(extra_body or {})
    eb.setdefault("lora", {})["adapter_name"] = adapter_name
    eb["lora_request"] = {"adapter_name": adapter_name}
    return eb

# --- Routes ---
@app.get("/healthz")
async def healthz():
    return {"ok": True, "backends": {k: len(v) for k,v in BACKENDS.items()}}

@app.get("/v1/models")
async def list_models(quant: Optional[str] = None):
    base = _pick_backend(quant)
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.get(f"{base}/v1/models")
        return JSONResponse(r.json(), status_code=r.status_code)

@app.post("/v1/chat/completions")
async def chat(request: Request, x_adapter_id: Optional[str] = Header(default=None), x_quantization: Optional[str] = Header(default=None)):
    body = await request.json()
    quant = x_quantization or body.get("quantization")
    base = _pick_backend(quant)
    # LoRA injection
    if x_adapter_id:
        body["extra_body"] = _inject_lora(body.get("extra_body"), x_adapter_id)

    # Stream or non-stream passthrough
    async with httpx.AsyncClient(timeout=None) as client:
        if body.get("stream"):
            r = await client.post(f"{base}/v1/chat/completions", json=body, timeout=None)
            # stream chunks straight through
            return StreamingResponse(r.aiter_bytes(), media_type=r.headers.get("content-type","application/json"))
        else:
            r = await client.post(f"{base}/v1/chat/completions", json=body, timeout=None)
            ct = r.headers.get("content-type", "application/json")
            if "application/json" in ct:
                return JSONResponse(r.json(), status_code=r.status_code)
            return Response(content=r.content, media_type=ct, status_code=r.status_code)

@app.post("/admin/adapters/load")
async def admin_load_adapter(req: AdminLoadAdapter):
    # Build payload for vLLM runtime load API
    if req.source == "hf":
        payload = {"adapter_name": req.name, "source": {"type": "huggingface", "repo_id": req.adapter}}
    elif req.source == "disk":
        payload = {"adapter_name": req.name, "source": {"type": "local", "path": req.adapter}}
    else:
        raise HTTPException(400, "source must be 'hf' or 'disk'")
    out = await _fanout_load_adapter(req.backend, payload)
    return {"ok": True, "results": out}

@app.get("/", include_in_schema=False)
async def root():
    return PlainTextResponse("vLLM Router: /v1/* OpenAI-compatible proxy with multi-LoRA routing")
