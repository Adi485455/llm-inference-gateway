"""
Public demo page (`GET /`) and rate-limited demo proxy (`POST /demo/chat`).

Security guarantees
───────────────────
• Uses ONLY the server-side DEMO_API_KEY tenant (Groq tiers only, small budget).
• Never exposes GROQ_API_KEY, ADMIN_API_KEY, or METRICS_API_KEY to the browser.
• Caps `max_tokens` to `settings.demo_max_tokens` (default 256).
• Enforces a per-IP request limit (`settings.demo_rpm_limit` req/min).
"""

import hashlib
import logging
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.api.routes.chat import chat_completion
from app.core.config import settings
from app.core.redis_client import redis_client
from app.core.security import verify_api_key
from app.schemas.chat import ChatRequest

router = APIRouter(tags=["Demo"])
logger = logging.getLogger(__name__)

# In-memory fallback per-IP counter when Redis is unavailable
_local_ip_windows: dict[str, tuple[int, float]] = {}

_LUA_IP_LIMIT = """
local key    = KEYS[1]
local limit  = tonumber(ARGV[1])
local window = tonumber(ARGV[2])

local current = tonumber(redis.call('INCR', key))
if current == 1 then
    redis.call('EXPIRE', key, window)
end
if current > limit then
    local ttl = redis.call('TTL', key)
    if ttl < 0 then ttl = window end
    return {0, ttl}
end
return {1, window}
"""


class DemoChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    tier: Literal["auto", "fast", "balanced"] = "auto"
    max_tokens: int = Field(default=256, ge=1, le=256)
    bypass_cache: bool = False


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def _enforce_ip_rate_limit(ip: str) -> None:
    limit = settings.demo_rpm_limit
    window = 60
    ip_hash = hashlib.sha256(ip.encode()).hexdigest()[:16]
    key = f"llm_gateway:demo_ip:{ip_hash}"

    try:
        raw = await redis_client.eval(_LUA_IP_LIMIT, 1, key, limit, window)  # type: ignore[misc]
        allowed, ttl = bool(int(raw[0])), int(raw[1])
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Demo per-IP rate limit exceeded ({limit} requests/min). Retry later.",
                headers={"Retry-After": str(max(1, ttl))},
            )
        return
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Demo IP limiter Redis error, using local fallback: %s", exc)

    now = time.monotonic()
    count, reset_at = _local_ip_windows.get(ip_hash, (0, now + window))
    if now >= reset_at:
        count, reset_at = 0, now + window
    count += 1
    _local_ip_windows[ip_hash] = (count, reset_at)
    if count > limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Demo per-IP rate limit exceeded ({limit} requests/min). Retry later.",
            headers={"Retry-After": str(max(1, int(reset_at - now)))},
        )


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LLM Inference Gateway — Live Demo</title>
  <style>
    :root { color-scheme: dark; --bg: #0b0f17; --card: #131a26; --border: #243044; --text: #e6edf3; --muted: #8b9bb4; --accent: #3b82f6; --warn-bg: #3b2a12; --warn-border: #d97706; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    .wrap { max-width: 780px; margin: 40px auto; padding: 0 20px; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }
    h1 { font-size: 1.45rem; margin: 0; }
    a.gh { color: #93c5fd; text-decoration: none; font-size: 0.92rem; border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; }
    a.gh:hover { border-color: var(--accent); }
    .notice { background: var(--warn-bg); border: 1px solid var(--warn-border); color: #fde68a; padding: 10px 14px; border-radius: 8px; font-size: 0.9rem; margin-bottom: 18px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    textarea { width: 100%; min-height: 96px; background: #0d131d; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 0.95rem; resize: vertical; }
    .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 12px; }
    select, button { background: #0d131d; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 0.9rem; }
    button { background: var(--accent); border-color: var(--accent); font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    label.chk { display: flex; align-items: center; gap: 6px; font-size: 0.85rem; color: var(--muted); }
    .meta { display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px; }
    .pill { background: #0d131d; border: 1px solid var(--border); border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; color: var(--muted); }
    .pill strong { color: var(--text); }
    pre { margin-top: 14px; background: #0d131d; border: 1px solid var(--border); border-radius: 8px; padding: 14px; min-height: 120px; white-space: pre-wrap; word-break: break-word; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9rem; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>LLM Inference Gateway — Live Demo</h1>
      <a class="gh" href="https://github.com/Adi485455/llm-inference-gateway" target="_blank" rel="noopener noreferrer">View on GitHub ↗</a>
    </header>

    <div class="notice">
      <strong>Public Demo Notice:</strong> Do not enter private, sensitive, or confidential data. Cached responses are shared within the public demo tenant and requests are rate-limited per IP.
    </div>

    <div class="card">
      <textarea id="prompt" placeholder="Ask something (e.g. Explain Redis Lua atomicity in 3 sentences)..."></textarea>
      <div class="controls">
        <select id="tier">
          <option value="auto">Tier: Auto (cost-aware)</option>
          <option value="fast">Tier: Fast (Llama3-8B)</option>
          <option value="balanced">Tier: Balanced (Llama3-70B)</option>
        </select>
        <label class="chk"><input type="checkbox" id="bypass" /> Bypass cache</label>
        <button id="send">Send Prompt</button>
      </div>

      <div class="meta">
        <div class="pill">Tier: <strong id="m-tier">—</strong></div>
        <div class="pill">Latency: <strong id="m-lat">—</strong></div>
        <div class="pill">Cache: <strong id="m-cache">—</strong></div>
      </div>

      <pre id="output">Response will stream here...</pre>
    </div>
  </div>

  <script>
    const btn = document.getElementById("send");
    const out = document.getElementById("output");
    const mTier = document.getElementById("m-tier");
    const mLat = document.getElementById("m-lat");
    const mCache = document.getElementById("m-cache");

    btn.addEventListener("click", async () => {
      const message = document.getElementById("prompt").value.trim();
      if (!message) return;
      btn.disabled = true;
      out.textContent = "";
      mTier.textContent = "…";
      mLat.textContent = "…";
      mCache.textContent = "…";

      const t0 = performance.now();
      try {
        const resp = await fetch("/demo/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message,
            tier: document.getElementById("tier").value,
            max_tokens: 256,
            bypass_cache: document.getElementById("bypass").checked,
          }),
        });

        mTier.textContent = resp.headers.get("X-Tier-Used") || "—";
        mCache.textContent = resp.headers.get("X-Cache-Status") || "—";

        if (!resp.ok) {
          const errText = await resp.text();
          out.textContent = `Error ${resp.status}: ${errText}`;
          mLat.textContent = `${Math.round(performance.now() - t0)} ms`;
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\\n");
          buffer = lines.pop() || "";

          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (payload === "[DONE]") continue;
            try {
              const parsed = JSON.parse(payload);
              const delta = parsed?.choices?.[0]?.delta?.content;
              if (delta) out.textContent += delta;
              if (parsed?.error) out.textContent += `\\n[Error: ${parsed.error}]`;
            } catch {}
          }
        }
        mLat.textContent = `${Math.round(performance.now() - t0)} ms`;
      } catch (err) {
        out.textContent = `Request failed: ${err}`;
        mLat.textContent = `${Math.round(performance.now() - t0)} ms`;
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def demo_page() -> HTMLResponse:
    return HTMLResponse(content=_DEMO_HTML)


@router.post("/demo/chat", include_in_schema=False)
async def demo_chat(
    body: DemoChatRequest,
    raw_request: Request,
    response: Response,
):
    if not settings.demo_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Public demo is not configured (DEMO_API_KEY unset).",
        )

    await _enforce_ip_rate_limit(_client_ip(raw_request))

    tenant = await verify_api_key(settings.demo_api_key)
    capped_tokens = min(body.max_tokens, settings.demo_max_tokens)
    chat_req = ChatRequest(
        message=body.message,
        model=body.tier,
        max_tokens=capped_tokens,
        bypass_cache=body.bypass_cache,
        stream=True,
    )
    return await chat_completion(
        request=chat_req,
        raw_request=raw_request,
        response=response,
        tenant=tenant,
    )
