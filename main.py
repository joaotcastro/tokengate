#!/usr/bin/env python3
"""
TokenGate — Proxy OpenAI-compatible com compressão de contexto via Ollama.

Recebe requests no formato OpenAI, comprime o prompt usando uma LLM local,
e encaminha para a API paga (Kimi/OpenAI). Guarda métricas de poupança.

Porta: 8000
Endpoints:
  POST /v1/chat/completions  — Chat com streaming
  GET  /health               — Health check + stats
  GET  /metrics              — Métricas acumuladas
"""

import asyncio
import json
import logging
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, List, Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# Load .env
load_dotenv(Path(__file__).parent / ".env")

# ─── Config ───────────────────────────────────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_LOCAL_MODEL = os.getenv("COMPRESSOR_MODEL", "llama3.2")
DEFAULT_COMPRESSOR_MODEL = os.getenv("COMPRESSOR_MODEL", "llama3.2")

TARGET_API_KEY = os.getenv("KIMI_API_KEY") or os.getenv("OPENAI_API_KEY", "")
TARGET_BASE_URL = os.getenv("KIMI_BASE_URL", "https://api.kimi.com/coding/v1")
if os.getenv("OPENAI_API_KEY") and not os.getenv("KIMI_API_KEY"):
    TARGET_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

DATA_DIR = Path("~/.openclaw/token-gate").expanduser()
DATA_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("tokengate")

# ─── SQLite init ─────────────────────────────────────────────────────────────

def _init_db() -> sqlite3.Connection:
    db = sqlite3.connect(str(DATA_DIR / "tokengate.db"), check_same_thread=False)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id          TEXT PRIMARY KEY,
            context     TEXT NOT NULL DEFAULT '',
            turns       INTEGER DEFAULT 0,
            created_at  REAL DEFAULT (unixepoch())
        );
        CREATE TABLE IF NOT EXISTS requests (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT,
            model           TEXT,
            original_tokens INTEGER,
            compressed_tokens INTEGER,
            target_tokens_in  INTEGER,
            target_tokens_out INTEGER,
            saved_tokens    INTEGER,
            duration_ms     INTEGER,
            created_at      REAL DEFAULT (unixepoch())
        );
        CREATE INDEX IF NOT EXISTS idx_req_conv ON requests(conversation_id);
    """)
    db.commit()
    return db

DB = _init_db()

# ─── Models ─────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    stream: bool = True
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None

# ─── Compression (Ollama) ─────────────────────────────────────────────────────

COMPRESS_PROMPT = """Rewrite the following text to be maximally concise. Remove all filler words, greetings, and unnecessary verbosity. Preserve ALL technical details, names, file paths, commands, numbers, and intent. Output ONLY the rewritten text with no explanation, no code, no introduction.

Text:
{message}

Concise version:"""

STATE_SUMMARY_PROMPT = """Summarize the following conversation into one short paragraph. Preserve key decisions, technical facts, open questions, and file references. Be extremely concise. Same language as the conversation.

Conversation:
{conversation}

Summary:"""

# Fallback stopwords for rule-based compression (pt + en)
STOPWORDS = {
    'a', 'o', 'as', 'os', 'um', 'uma', 'uns', 'umas', 'de', 'do', 'da', 'dos', 'das',
    'em', 'no', 'na', 'nos', 'nas', 'por', 'para', 'com', 'sem', 'sob', 'sobre',
    'que', 'quem', 'qual', 'quais', 'onde', 'quando', 'como', 'porque', 'porquê',
    'este', 'esta', 'estes', 'estas', 'esse', 'essa', 'esses', 'essas', 'aquele',
    'isso', 'isto', 'meu', 'minha', 'meus', 'minhas', 'teu', 'tua', 'teus', 'tuas',
    'seu', 'sua', 'seus', 'suas', 'nosso', 'nossa', 'nossos', 'nossas', 'muito',
    'muita', 'muitos', 'muitas', 'pouco', 'pouca', 'poucos', 'poucas', 'tal', 'tais',
    'mesmo', 'mesma', 'mesmos', 'mesmas', 'próprio', 'própria', 'próprios', 'próprias',
    'tão', 'tanto', 'tanta', 'tantos', 'tantas', 'assim', 'também', 'já', 'ainda',
    'sempre', 'nunca', 'agora', 'antes', 'depois', 'durante', 'então', 'porém',
    'contudo', 'todavia', 'entretanto', 'portanto', 'assim', 'logo', 'pois', 'porque',
    'porquanto', 'visto', 'desde', 'quando', 'enquanto', 'mal', 'logo', 'que',
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
    'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'must', 'shall', 'can', 'need', 'dare', 'ought', 'used',
    'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
    'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'its', 'our', 'their',
    'what', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how',
    'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very',
}


# ─── Fallback rule-based compression ─────────────────────────────────────────

def _rule_compress(text: str) -> str:
    """Fast rule-based compression when Ollama is unavailable or slow."""
    import re

    # Remove common filler phrases (pt + en)
    fillers = [
        r'\bolá\b[.,!]?\s*', r'\bhi\b[.,!]?\s*', r'\bhello\b[.,!]?\s*',
        r'\boa tarde\b[.,!]?\s*', r'\bbom dia\b[.,!]?\s*', r'\bbei?\b[.,!]?\s*',
        r'\bpor favor\b[.,!]?\s*', r'\bplease\b[.,!]?\s*',
        r'\bse faz favor\b[.,!]?\s*', r'\bagradeço\b[.,!]?\s*',
        r'\bthanks?\b[.,!]?\s*', r'\bthank you\b[.,!]?\s*',
        r'\bqueria saber\s+', r'\bgostaria de saber\s+',
        r'\bI would like to know\s+', r'\bI want to know\s+',
        r'\bpodes ajudar-me\?\s*', r'\bcan you help me\?\s*',
        r'\bpodes-me dizer\s+', r'\bcan you tell me\s+',
        r'\bserá que podes\s+', r'\bcould you please\s+',
        r'\bestou a tentar\s+', r'\bI am trying to\s+',
        r'\btentei\s+mas\s+não\s+consegui\s*', r'\btentei\s+já\s+',
        r'\bjá tentei\s+', r'\balready tried\s+',
        r'\bnão sei\s+como\s+', r'\bdon\'t know how\s+',
        r'\bdá-me\s+', r'\bdiz-me\s+', r'\btell me\s+',
        r'\bé possível\s+', r'\bis it possible\s+',
        r'\bhá alguma forma de\s+', r'\bis there a way to\s+',
    ]

    compressed = text
    for pattern in fillers:
        compressed = re.sub(pattern, '', compressed, flags=re.IGNORECASE)

    # Remove extra whitespace
    compressed = re.sub(r'\s+', ' ', compressed).strip()

    # Remove stopwords that are standalone (preserve if part of code/tech terms)
    words = compressed.split()
    filtered = []
    for w in words:
        w_lower = w.lower().strip('.,;:!?()[]{}"\'')
        # Keep words with digits, slashes, dots (likely technical)
        if any(c.isdigit() or c in './-_=<>[]{}()' for w_raw in [w] for c in w_raw):
            filtered.append(w)
        elif w_lower not in STOPWORDS and len(w_lower) > 1:
            filtered.append(w)
        else:
            # Keep short words between technical terms (prepositions have meaning)
            if w_lower in {'de', 'em', 'para', 'com', 'sem', 'por', 'a', 'o', 'do', 'da'}:
                if filtered and any(c.isalpha() for c in filtered[-1]):
                    # Only keep if it connects two content words
                    pass  # skip for now, too aggressive
            # Keep single-letter variables (a, b, i, x, etc. in code context)
            if len(w) == 1 and w.isalpha() and w.islower():
                filtered.append(w)

    result = ' '.join(filtered)
    # If we removed too much, return original
    if len(result) < len(text) * 0.3:
        return text
    return result


async def call_ollama(prompt: str, model: str = DEFAULT_COMPRESSOR_MODEL, system: str = "") -> str:
    """Call Ollama for compression. Returns the generated text."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.1}},
            )
            r.raise_for_status()
            data = r.json()
            content = data.get("message", {}).get("content", "")
            # Clean up: remove prompt echo or markdown fences
            content = content.strip()
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json") or content.startswith("text"):
                    content = content[4:]
                content = content.strip()
            return content
    except Exception as e:
        logger.warning("Ollama call failed (%s), will use rule fallback", e)
        return ""


def count_tokens_approx(text: str) -> int:
    """Very fast approximate token count (1 token ≈ 4 chars)."""
    return max(1, len(text) // 4)


async def compress_messages(conv_id: str, messages: List[dict]) -> tuple[List[dict], dict]:
    """
    Compress a conversation before sending to target API.
    Strategy:
      1. If >10 messages: summarize old turns into state, keep last 4 intact
      2. Compress the newest user message if it's verbose (>80 tokens)
      3. Fallback to rule-based if Ollama fails or unavailable
    Returns: (compressed_messages, stats)
    """
    stats = {"original_tokens": 0, "compressed_tokens": 0, "saved": 0, "method": "none"}

    if not messages:
        return messages, stats

    original_tokens = sum(count_tokens_approx(m.get("content", "")) for m in messages)
    stats["original_tokens"] = original_tokens

    # Case: many messages — use state summary
    if len(messages) > 6:
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        if len(non_system) > 4:
            old_turns = non_system[:-4]
            recent_turns = non_system[-4:]

            # Try Ollama first
            conv_text = "\n".join(
                f"{'User' if m['role']=='user' else 'Assistant'}: {m['content'][:500]}"
                for m in old_turns
            )
            prompt = STATE_SUMMARY_PROMPT.format(conversation=conv_text)
            summary = await call_ollama(prompt, DEFAULT_COMPRESSOR_MODEL)

            if summary and len(summary) > 20:
                state_msg = {
                    "role": "system",
                    "content": f"[Context] {summary.strip()}",
                    "_summarized": True
                }
                compressed = system_msgs + [state_msg] + recent_turns
                stats["method"] = "state_summary"
            else:
                # Fallback: rule compress old turns into bullet points
                summary_parts = []
                for m in old_turns:
                    role = "U" if m['role'] == 'user' else "A"
                    content = _rule_compress(m['content'])
                    if content:
                        summary_parts.append(f"{role}: {content[:200]}")
                summary_text = " | ".join(summary_parts[-6:])  # Keep last 6 compressed
                state_msg = {
                    "role": "system",
                    "content": f"[Context] {summary_text}",
                    "_summarized": True
                }
                compressed = system_msgs + [state_msg] + recent_turns
                stats["method"] = "rule_summary"
        else:
            compressed = messages

        compressed_tokens = sum(count_tokens_approx(m.get("content", "")) for m in compressed)
        stats["compressed_tokens"] = compressed_tokens
        stats["saved"] = max(0, original_tokens - compressed_tokens)
        return compressed, stats

    # Case: <=6 messages — compress last user message if verbose
    compressed = [dict(m) for m in messages]  # shallow copy
    last_user_idx = None
    for i in range(len(compressed) - 1, -1, -1):
        if compressed[i].get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx is not None:
        content = compressed[last_user_idx]["content"]
        if count_tokens_approx(content) > 80:
            # Try Ollama first
            prompt = COMPRESS_PROMPT.format(message=content)
            compressed_text = await call_ollama(prompt, DEFAULT_COMPRESSOR_MODEL)

            # Validate Ollama result
            if compressed_text and len(compressed_text) < len(content) * 0.85 and len(compressed_text) > 10:
                compressed[last_user_idx]["content"] = compressed_text.strip()
                compressed[last_user_idx]["_compressed"] = True
                stats["method"] = "llm"
            else:
                # Fallback: rule-based
                rule_text = _rule_compress(content)
                if len(rule_text) < len(content) * 0.9:
                    compressed[last_user_idx]["content"] = rule_text
                    compressed[last_user_idx]["_compressed"] = True
                    stats["method"] = "rule"

    compressed_tokens = sum(count_tokens_approx(m.get("content", "")) for m in compressed)
    stats["compressed_tokens"] = compressed_tokens
    stats["saved"] = max(0, original_tokens - compressed_tokens)
    return compressed, stats


# ─── Target API proxy ─────────────────────────────────────────────────────────

async def stream_target_response(request_data: dict, api_key: str, base_url: str) -> AsyncGenerator[str, None]:
    """Stream response from target API (OpenAI-compatible)."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers=headers,
            json=request_data,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    yield line + "\n\n"
                elif line.strip() == "[DONE]":
                    yield "data: [DONE]\n\n"


async def non_stream_target_response(request_data: dict, api_key: str, base_url: str) -> dict:
    """Non-streaming response from target API."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{base_url}/chat/completions", headers=headers, json=request_data)
        r.raise_for_status()
        return r.json()


# ─── Anthropic-compatible proxy for Kimi ────────────────────────────────────

def _openai_to_anthropic_messages(messages: list) -> tuple:
    """Convert OpenAI messages format to Anthropic format."""
    system_msg = ""
    anthropic_messages = []
    
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "system":
            system_msg = content
        elif role in ("user", "assistant"):
            anthropic_messages.append({"role": role, "content": content})
    
    return system_msg, anthropic_messages


def _anthropic_to_openai_response(anthropic_resp: dict, model: str) -> dict:
    """Convert Anthropic response to OpenAI format."""
    content = ""
    for block in anthropic_resp.get("content", []):
        if block.get("type") == "text":
            content += block.get("text", "")
    
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content
            },
            "finish_reason": anthropic_resp.get("stop_reason", "stop")
        }],
        "usage": {
            "prompt_tokens": anthropic_resp.get("usage", {}).get("input_tokens", 0),
            "completion_tokens": anthropic_resp.get("usage", {}).get("output_tokens", 0),
            "total_tokens": (
                anthropic_resp.get("usage", {}).get("input_tokens", 0) +
                anthropic_resp.get("usage", {}).get("output_tokens", 0)
            )
        }
    }


async def _anthropic_stream_to_openai(anthropic_stream, model: str):
    """Convert Anthropic SSE stream to OpenAI SSE format."""
    async for line in anthropic_stream.aiter_lines():
        if not line.startswith("data: "):
            continue
        data_str = line[6:]
        if data_str.strip() == "[DONE]":
            yield "data: [DONE]\n\n"
            continue
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        
        event_type = data.get("type")
        if event_type == "content_block_delta":
            delta = data.get("delta", {})
            if delta.get("type") == "text_delta":
                openai_chunk = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": delta.get("text", "")},
                        "finish_reason": None
                    }]
                }
                yield f"data: {json.dumps(openai_chunk)}\n\n"
        elif event_type == "message_stop":
            openai_chunk = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:10]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }]
            }
            yield f"data: {json.dumps(openai_chunk)}\n\n"
            yield "data: [DONE]\n\n"


async def _call_anthropic_api(request_data: dict, api_key: str, base_url: str, stream: bool = False):
    """Call Anthropic-compatible API (for Kimi)."""
    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01"
    }
    
    # Convert OpenAI format to Anthropic
    messages = request_data.get("messages", [])
    system_msg, anthropic_messages = _openai_to_anthropic_messages(messages)
    
    anthropic_body = {
        "model": request_data.get("model", "moonshot-v1-8k"),
        "messages": anthropic_messages,
        "max_tokens": request_data.get("max_tokens", 4096),
        "stream": stream,
    }
    if system_msg:
        anthropic_body["system"] = system_msg
    if "temperature" in request_data:
        anthropic_body["temperature"] = request_data["temperature"]
    
    async with httpx.AsyncClient(timeout=120.0) as client:
        if stream:
            response = await client.stream(
                "POST",
                f"{base_url}/v1/messages",
                headers=headers,
                json=anthropic_body,
            )
            response.raise_for_status()
            return response
        else:
            r = await client.post(f"{base_url}/v1/messages", headers=headers, json=anthropic_body)
            r.raise_for_status()
            return r.json()


# ─── FastAPI app ────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("TokenGate starting — data dir: %s", DATA_DIR)
    yield
    logger.info("TokenGate shutting down")

app = FastAPI(title="TokenGate", version="0.1.0", lifespan=lifespan)


@app.get("/test-compress")
async def test_compress(text: str):
    """Test compression without calling target API."""
    from main import compress_messages, count_tokens_approx
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": text}
    ]
    compressed, stats = await compress_messages("demo", msgs)
    return {
        "original": text,
        "compressed": compressed[1]["content"],
        "original_tokens": stats["original_tokens"],
        "compressed_tokens": stats["compressed_tokens"],
        "saved": stats["saved"],
        "method": stats["method"],
    }

@app.get("/health")
async def health():
    # Quick Ollama check
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        pass

    # Stats
    row = DB.execute("SELECT SUM(saved_tokens), COUNT(*) FROM requests").fetchone()
    total_saved, total_reqs = row[0] or 0, row[1] or 0

    return {
        "status": "ok",
        "ollama": "up" if ollama_ok else "down",
        "total_requests": total_reqs,
        "total_tokens_saved": total_saved,
        "data_dir": str(DATA_DIR),
    }


@app.get("/metrics")
async def metrics():
    row = DB.execute("""
        SELECT 
            COUNT(*) as requests,
            SUM(original_tokens) as orig,
            SUM(compressed_tokens) as comp,
            SUM(saved_tokens) as saved,
            SUM(target_tokens_in) as t_in,
            SUM(target_tokens_out) as t_out,
            AVG(duration_ms) as avg_ms
        FROM requests
    """).fetchone()

    daily = DB.execute("""
        SELECT date(created_at, 'unixepoch', 'localtime') as day,
               SUM(saved_tokens) as saved,
               COUNT(*) as reqs
        FROM requests
        GROUP BY day
        ORDER BY day DESC
        LIMIT 7
    """).fetchall()

    return {
        "total": {
            "requests": row[0] or 0,
            "original_tokens": row[1] or 0,
            "compressed_tokens": row[2] or 0,
            "tokens_saved": row[3] or 0,
            "target_input_tokens": row[4] or 0,
            "target_output_tokens": row[5] or 0,
            "avg_latency_ms": round(row[6] or 0, 1),
        },
        "daily": [{"day": d[0], "saved": d[1], "requests": d[2]} for d in daily],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    raw_messages = body.get("messages", [])
    stream = body.get("stream", True)
    model = body.get("model", "moonshot-v1-8k")

    # ── Get API key from request header or fallback to env ──────────────────
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        api_key = auth_header[7:].strip()
    else:
        api_key = TARGET_API_KEY
    base_url = TARGET_BASE_URL

    # Convert to dicts
    messages = [{"role": m.get("role"), "content": m.get("content")} for m in raw_messages]

    # Identify conversation (use first message as seed or header)
    conv_id = body.get("conversation_id") or str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(messages[0]["content"] if messages else "default")))[:12]

    # ── Compress ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    compressed_messages, stats = await compress_messages(conv_id, messages)
    compress_ms = int((time.perf_counter() - t0) * 1000)

    # ── Forward to target ──────────────────────────────────────────────────
    # If no API key, return a mock response showing compression results
    if not api_key:
        mock_resp = {
            "id": f"tokengate-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"[TokenGate DRY RUN] Compressed {stats['original_tokens']} → {stats['compressed_tokens']} tokens ({stats['saved']} saved, method: {stats['method']}). No API key configured — set KIMI_API_KEY in .env"
                },
                "finish_reason": "stop"
            }],
            "tokengate_meta": meta
        }
        return JSONResponse(mock_resp)
    request_data = {
        "model": model,
        "messages": compressed_messages,
        "stream": stream,
    }
    if "temperature" in body:
        request_data["temperature"] = body["temperature"]
    if "max_tokens" in body:
        request_data["max_tokens"] = body["max_tokens"]

    # Build meta header for SSE
    meta = {
        "type": "meta",
        "tokengate": True,
        "original_tokens": stats["original_tokens"],
        "compressed_tokens": stats["compressed_tokens"],
        "saved_tokens": stats["saved"],
        "compression_method": stats["method"],
        "compress_latency_ms": compress_ms,
    }

    if stream:
        async def event_stream():
            yield f"data: {json.dumps(meta)}\n\n"
            full_response = ""
            try:
                # Detect if target is Kimi (anthropic-messages) or OpenAI-compatible
                if "kimi.com" in base_url:
                    # Use Anthropic protocol for Kimi
                    anthropic_resp = await _call_anthropic_api(request_data, api_key, base_url, stream=True)
                    async for chunk in _anthropic_stream_to_openai(anthropic_resp, model):
                        # Extract content for metrics
                        if chunk.startswith("data: ") and "[DONE]" not in chunk:
                            try:
                                data = json.loads(chunk[6:])
                                delta = data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                full_response += delta
                            except Exception:
                                pass
                        yield chunk
                else:
                    async for chunk in stream_target_response(request_data, api_key, base_url):
                        if chunk.startswith("data: ") and "[DONE]" not in chunk:
                            try:
                                data = json.loads(chunk[6:])
                                delta = data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                full_response += delta
                            except Exception:
                                pass
                        yield chunk
            finally:
                output_tokens = count_tokens_approx(full_response)
                _save_metrics(conv_id, model, stats, output_tokens, compress_ms)

        return StreamingResponse(event_stream(), media_type="text/event-stream")
    else:
        t0 = time.perf_counter()
        if "kimi.com" in base_url:
            anthropic_resp = await _call_anthropic_api(request_data, api_key, base_url, stream=False)
            resp = _anthropic_to_openai_response(anthropic_resp, model)
        else:
            resp = await non_stream_target_response(request_data, api_key, base_url)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        output_text = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        output_tokens = count_tokens_approx(output_text)
        _save_metrics(conv_id, model, stats, output_tokens, latency_ms + compress_ms)

        resp["tokengate_meta"] = meta
        return JSONResponse(resp)


def _save_metrics(conv_id: str, model: str, stats: dict, output_tokens: int, duration_ms: int):
    try:
        DB.execute("""
            INSERT INTO requests (conversation_id, model, original_tokens, compressed_tokens,
                                saved_tokens, target_tokens_in, target_tokens_out, duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (conv_id, model, stats["original_tokens"], stats["compressed_tokens"],
              stats["saved"], stats["compressed_tokens"], output_tokens, duration_ms))
        DB.commit()
        logger.info("Saved metrics: saved=%d tokens, method=%s", stats["saved"], stats["method"])
    except Exception as e:
        logger.error("Failed to save metrics: %s", e)


def _env_api_key() -> str:
    return TARGET_API_KEY


# ─── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005, log_level="info")
