import base64
import hashlib
import json
import time
import uuid
import os
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO


app = FastAPI(title="AI App Browser Mock Backend (Persistent)")

# -----------------------------
# Persistent state on disk
# -----------------------------
DATA_DIR = Path(os.environ.get("AIAPP_BACKEND_DATA_DIR", "."))
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATE_PATH = DATA_DIR / "mock_state.json"


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _load_state(path: Path) -> dict:
    if not path.exists():
        return {"tokens": {}, "users": {}, "frame_counter": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        # If file is corrupted, fail loudly (better than silently losing auth)
        raise RuntimeError(f"Failed to parse state file: {path}")


STATE = _load_state(STATE_PATH)

# token -> public_key_b64
TOKENS: Dict[str, str] = STATE.get("tokens", {})

# public_key_b64 -> user record
USERS: Dict[str, Dict[str, Any]] = STATE.get("users", {})

# public_key_b64 -> frame int
FRAME_COUNTER: Dict[str, int] = {k: int(v) for k, v in STATE.get("frame_counter", {}).items()}


def save_state() -> None:
    _atomic_write_json(STATE_PATH, {
        "tokens": TOKENS,
        "users": USERS,
        "frame_counter": FRAME_COUNTER,
    })


# -----------------------------
# Non-persistent replay cache
# -----------------------------
REPLAY_CACHE: Dict[str, int] = {}  # request_id -> unix_ts_seen


# ---- Helpers ----
def b64e(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def b64d(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def purge_replay_cache(now: int, ttl_seconds: int = 600) -> None:
    dead = [rid for rid, ts in REPLAY_CACHE.items() if now - ts > ttl_seconds]
    for rid in dead:
        REPLAY_CACHE.pop(rid, None)


def make_jpeg(frame: int, note: str) -> bytes:
    w, h = 1024, 768
    img = Image.new("RGB", (w, h), (245, 245, 245))
    d = ImageDraw.Draw(img)

    try:
        font_big = ImageFont.truetype("DejaVuSans.ttf", 48)
        font_small = ImageFont.truetype("DejaVuSans.ttf", 22)
    except Exception:
        font_big = ImageFont.load_default()
        font_small = ImageFont.load_default()

    d.rectangle([40, 40, w - 40, h - 40], outline=(30, 30, 30), width=4)
    d.text((80, 90), f"Mock Frame {frame}", fill=(10, 10, 10), font=font_big)
    d.text((80, 170), "Persistent backend: tokens survive restarts.", fill=(10, 10, 10), font=font_small)
    d.text((80, 210), f"Server note: {note}", fill=(10, 10, 10), font=font_small)

    d.ellipse([140, 290, 340, 490], outline=(0, 120, 220), width=8)
    d.rectangle([420, 300, 860, 520], outline=(220, 60, 60), width=8)

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def canonical_string(method: str, path: str, ts: str, rid: str, body_bytes: bytes) -> bytes:
    body_hash = sha256_hex(body_bytes)
    return f"{method.upper()}\n{path}\n{ts}\n{rid}\n{body_hash}".encode("utf-8")


def verify_signature(headers: Dict[str, str], method: str, path: str, body_bytes: bytes) -> str:
    pub_b64 = headers.get("x-client-publickey")
    ts = headers.get("x-request-timestamp")
    rid = headers.get("x-request-id")
    sig_b64 = headers.get("x-request-signature")

    if not pub_b64 or not ts or not rid or not sig_b64:
        raise HTTPException(status_code=400, detail="Missing required signature headers")

    try:
        ts_i = int(ts)
    except ValueError:
        raise HTTPException(status_code=400, detail="Bad X-Request-Timestamp")

    now = int(time.time())
    if abs(now - ts_i) > 300:
        raise HTTPException(status_code=401, detail="Request timestamp outside allowed skew")

    purge_replay_cache(now)
    if rid in REPLAY_CACHE:
        raise HTTPException(status_code=409, detail="Replay detected (request id already used)")
    REPLAY_CACHE[rid] = now

    try:
        pub_raw = b64d(pub_b64)
        sig_raw = b64d(sig_b64)
        pk = Ed25519PublicKey.from_public_bytes(pub_raw)
        msg = canonical_string(method, path, ts, rid, body_bytes)
        pk.verify(sig_raw, msg)
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid signature")

    return pub_b64


def require_token_for_pub(headers: Dict[str, str], pub_b64: str) -> str:
    auth = headers.get("authorization")
    if not auth or not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = auth.split(" ", 1)[1].strip()
    bound_pub = TOKENS.get(token)
    if not bound_pub:
        raise HTTPException(status_code=401, detail="Unknown/expired token")
    if bound_pub != pub_b64:
        raise HTTPException(status_code=401, detail="Token not bound to this public key")
    return token


# ---- Routes ----
@app.get("/health")
def health():
    return {
        "ok": True,
        "state_file": str(STATE_PATH),
        "tokens": len(TOKENS),
        "users": len(USERS),
    }


@app.post("/api/register")
async def register(request: Request):
    body_bytes = await request.body()
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, body_bytes)

    try:
        data = json.loads(body_bytes.decode("utf-8") or "{}")
    except Exception:
        raise HTTPException(status_code=400, detail="Bad JSON")

    client_pub = data.get("public_key")
    if not client_pub:
        raise HTTPException(status_code=400, detail="Missing public_key in body")

    if client_pub != pub_b64:
        raise HTTPException(status_code=400, detail="public_key mismatch (header vs body)")

    if pub_b64 not in USERS:
        USERS[pub_b64] = {
            "user_id": f"user_{uuid.uuid4().hex[:10]}",
            "created_at": int(time.time()),
            "device_name": data.get("device_name"),
            "client_version": data.get("client_version"),
        }
        FRAME_COUNTER[pub_b64] = 0

    token = f"tok_{uuid.uuid4().hex}"
    TOKENS[token] = pub_b64

    save_state()

    return JSONResponse({
        "token": token,
        "user_id": USERS[pub_b64]["user_id"],
    })


@app.get("/api/home")
async def home(request: Request):
    body_bytes = await request.body()  # usually empty
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, body_bytes)
    require_token_for_pub(dict(request.headers), pub_b64)

    frame = int(FRAME_COUNTER.get(pub_b64, 0))
    jpeg = make_jpeg(frame=frame, note="GET /api/home")

    payload = json.dumps({
        "frame": frame,
        "server_time": int(time.time()),
        "hint": "Type on image + click to ping; then Ctrl+Enter to submit"
    })

    return JSONResponse({
        "image": b64e(jpeg),
        "payload": payload
    })


@app.post("/api/submit")
async def submit(request: Request):
    body_bytes = await request.body()
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, body_bytes)
    require_token_for_pub(dict(request.headers), pub_b64)

    try:
        data = json.loads(body_bytes.decode("utf-8") or "{}")
    except Exception:
        raise HTTPException(status_code=400, detail="Bad JSON")

    text = data.get("text", "")
    client_payload = data.get("payload", "")

    if "image_original" not in data or "image_annotated" not in data:
        raise HTTPException(status_code=400, detail="Missing images in submit payload")

    FRAME_COUNTER[pub_b64] = int(FRAME_COUNTER.get(pub_b64, 0)) + 1
    save_state()

    frame = FRAME_COUNTER[pub_b64]
    note = f"POST /api/submit | text_len={len(text)} | payload_len={len(client_payload)}"
    jpeg = make_jpeg(frame=frame, note=note)

    payload = json.dumps({
        "frame": frame,
        "echo_text_preview": text[:80],
        "echo_payload_preview": client_payload[:80],
        "server_time": int(time.time())
    })

    return JSONResponse({
        "image": b64e(jpeg),
        "payload": payload
    })
