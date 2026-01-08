import base64
import hashlib
import json
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from google import genai
from google.genai import types

from PIL import Image
from io import BytesIO


# =========================
# Files / directories
# =========================
BASE_DIR = Path(__file__).resolve().parent
API_KEY_FILE = BASE_DIR / "vertex_api_key.txt"

USER_SUMMARY_DIR = BASE_DIR / "user_summaries"
USER_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LEDGER_FILE = BASE_DIR / "ledger.txt"
STATE_FILE = BASE_DIR / "state.json"

# (Optional) persisted offset so state updater can resume smoothly after restart
LEDGER_OFFSET_FILE = BASE_DIR / ".ledger_offset"


# =========================
# In-memory "DB" (MVP)
# =========================
TOKENS: Dict[str, str] = {}  # token -> public_key_b64
USERS: Dict[str, Dict[str, Any]] = {}  # public_key_b64 -> user record
REPLAY_CACHE: Dict[str, int] = {}  # request_id -> unix_ts_seen

# per-user session memory (not sent to client; payload unused)
SESSIONS: Dict[str, Dict[str, Any]] = {}  # user_id -> session dict

# locks
LEDGER_LOCK = threading.Lock()
STATE_LOCK = threading.Lock()


# =========================
# GenAI client setup (Vertex express mode w/ API key)
# =========================
if not API_KEY_FILE.exists():
    raise RuntimeError(
        f"Missing {API_KEY_FILE.name}. Create it next to laundry_backend.py with your Vertex AI API key."
    )

API_KEY = API_KEY_FILE.read_text("utf-8").strip()
if not API_KEY:
    raise RuntimeError(f"{API_KEY_FILE.name} is empty.")

# Vertex AI in express mode
GENAI = genai.Client(vertexai=True, api_key=API_KEY)  # :contentReference[oaicite:2]{index=2}


# Models
TEXT_MODEL = "gemini-3-flash-preview"
IMAGE_MODEL = "gemini-2.5-flash-image"  # nano-banana :contentReference[oaicite:3]{index=3}


# =========================
# Utilities
# =========================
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


def canonical_string(method: str, path: str, ts: str, rid: str, body_bytes: bytes) -> bytes:
    body_hash = sha256_hex(body_bytes)
    return f"{method.upper()}\n{path}\n{ts}\n{rid}\n{body_hash}".encode("utf-8")


def verify_signature(headers: Dict[str, str], method: str, path: str, body_bytes: bytes) -> str:
    """
    Returns client public_key_b64 if signature is valid.
    Enforces:
      - timestamp within +/- 300s
      - request_id not replayed
      - Ed25519 signature validates over canonical string
    """
    pub_b64 = headers.get("x-client-publickey")
    ts = headers.get("x-request-timestamp")
    rid = headers.get("x-request-id")
    sig_b64 = headers.get("x-request-signature")

    if not pub_b64 or not ts or not rid or not sig_b64:
        print(f"[AUTH] Missing signature headers for {method} {path}")
        raise HTTPException(status_code=400, detail="Missing required signature headers")

    try:
        ts_i = int(ts)
    except ValueError:
        raise HTTPException(status_code=400, detail="Bad X-Request-Timestamp")

    now = int(time.time())
    if abs(now - ts_i) > 300:
        print(f"[AUTH] Timestamp skew too large: {abs(now - ts_i)}s for {method} {path}")
        raise HTTPException(status_code=401, detail="Request timestamp outside allowed skew")

    purge_replay_cache(now)
    if rid in REPLAY_CACHE:
        print(f"[AUTH] Replay detected: request_id={rid} for {method} {path}")
        raise HTTPException(status_code=409, detail="Replay detected (request id already used)")
    REPLAY_CACHE[rid] = now

    try:
        pub_raw = b64d(pub_b64)
        sig_raw = b64d(sig_b64)
        pk = Ed25519PublicKey.from_public_bytes(pub_raw)
        msg = canonical_string(method, path, ts, rid, body_bytes)
        pk.verify(sig_raw, msg)
        print(f"[AUTH] Signature verified for {method} {path}, pub_key: {pub_b64[:16]}...")
    except Exception as e:
        print(f"[AUTH] Signature verification failed for {method} {path}: {e}")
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


def load_user_summary(user_id: str) -> str:
    p = USER_SUMMARY_DIR / f"{user_id}.txt"
    if not p.exists():
        return ""
    return p.read_text("utf-8", errors="ignore").strip()


def save_user_summary(user_id: str, summary: str) -> None:
    p = USER_SUMMARY_DIR / f"{user_id}.txt"
    p.write_text(summary.strip() + "\n", "utf-8")


def ensure_state_exists() -> None:
    """
    Minimal code: create a simple schedule (3h slots) if state.json is missing.
    Business rules are enforced by Supervisor prompt (not hardcoded checks).
    """
    with STATE_LOCK:
        if STATE_FILE.exists():
            return

        # Build next 14 days of 3-hour slots, one room.
        # (Kept simple; the LLM state-updater can evolve this format later.)
        now = datetime.now()
        start_day = datetime(now.year, now.month, now.day)
        days = [start_day + timedelta(days=i) for i in range(14)]

        slot_minutes = 180
        slots = []
        for day in days:
            # 07:00 to 22:00 => 5 slots (07-10,10-13,13-16,16-19,19-22)
            for h in (7, 10, 13, 16, 19):
                s = day.replace(hour=h, minute=0, second=0, microsecond=0)
                e = s + timedelta(minutes=slot_minutes)
                slot_id = f"slot_{s.strftime('%Y%m%d_%H%M')}"
                slots.append(
                    {
                        "slot_id": slot_id,
                        "room_id": "laundry_room_1",
                        "start_local": s.isoformat(),
                        "end_local": e.isoformat(),
                        "booked_by_user_id": None,
                    }
                )

        # Check if there are any existing ledger entries to determine initial applied_ledger_lines
        existing_entries = read_all_ledger_entries()
        max_existing_ordinal = 0
        for entry in existing_entries:
            ordinal = entry.get("ordinal", 0)
            if ordinal > max_existing_ordinal:
                max_existing_ordinal = ordinal
        
        state = {
            "version": 1,
            "business_rules_hint": {
                "slot_minutes": slot_minutes,
                "rooms": [{"room_id": "laundry_room_1", "name": "Laundry Room"}],
            },
            "slots": slots,
            "last_updated_unix": int(time.time()),
            "applied_ledger_lines": max_existing_ordinal,
        }
        STATE_FILE.write_text(json.dumps(state, indent=2), "utf-8")


def read_state() -> Dict[str, Any]:
    ensure_state_exists()
    with STATE_LOCK:
        return json.loads(STATE_FILE.read_text("utf-8"))


def read_all_ledger_entries() -> List[Dict[str, Any]]:
    """Read all ledger entries with their ordinals."""
    with LEDGER_LOCK:
        if not LEDGER_FILE.exists():
            return []
        lines = LEDGER_FILE.read_text("utf-8").splitlines()
        entries = []
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                entry = json.loads(ln)
                entries.append(entry)
            except Exception:
                # ignore malformed lines
                pass
        return entries


def get_unapplied_ledger_entries() -> List[Dict[str, Any]]:
    """Get all ledger entries that haven't been applied to the state yet."""
    state = read_state()
    applied_count = state.get("applied_ledger_lines", 0)
    all_entries = read_all_ledger_entries()
    # Filter entries with ordinal > applied_count
    # Entries without ordinals (legacy entries) are assumed to be already applied (ordinal=0)
    unapplied = [e for e in all_entries if e.get("ordinal", 0) > applied_count]
    # Sort by ordinal to ensure correct order
    unapplied.sort(key=lambda e: e.get("ordinal", 0))
    return unapplied


def write_state(new_state: Dict[str, Any]) -> None:
    with STATE_LOCK:
        new_state["last_updated_unix"] = int(time.time())
        STATE_FILE.write_text(json.dumps(new_state, indent=2), "utf-8")


def get_next_ledger_ordinal() -> int:
    """Get the next ordinal number for a ledger entry. Must be called with LEDGER_LOCK held."""
    if not LEDGER_FILE.exists():
        return 1
    lines = LEDGER_FILE.read_text("utf-8").splitlines()
    max_ordinal = 0
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            entry = json.loads(ln)
            ordinal = entry.get("ordinal", 0)
            if ordinal > max_ordinal:
                max_ordinal = ordinal
        except Exception:
            pass
    return max_ordinal + 1


def append_ledger_lines(lines: List[Dict[str, Any]]) -> None:
    if not lines:
        return
    print(f"[LEDGER] Appending {len(lines)} entries to ledger")
    with LEDGER_LOCK:
        LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not LEDGER_FILE.exists():
            LEDGER_FILE.write_text("", "utf-8")
        # Get starting ordinal
        start_ordinal = get_next_ledger_ordinal()
        with LEDGER_FILE.open("a", encoding="utf-8") as f:
            for idx, obj in enumerate(lines):
                # Assign ordinal if not already present
                if "ordinal" not in obj:
                    obj["ordinal"] = start_ordinal + idx
                action = obj.get("action", "unknown")
                event_id = obj.get("event_id", "unknown")
                ordinal = obj.get("ordinal")
                print(f"[LEDGER] Writing entry: ordinal={ordinal}, event_id={event_id}, action={action}")
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"[LEDGER] Ledger append complete")


def parse_json_robust(text: str) -> Any:
    """
    Robust-ish JSON parse (kept short on purpose).
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty model response")

    # Sometimes models wrap JSON in markdown fences
    if "```" in text:
        parts = text.split("```")
        # pick the largest chunk that looks like JSON
        candidates = [p for p in parts if "{" in p or "[" in p]
        if candidates:
            text = max(candidates, key=len).strip()

    # If there’s leading/trailing junk, carve first JSON object/array
    first_obj = text.find("{")
    first_arr = text.find("[")
    start = first_obj if (first_obj != -1 and (first_arr == -1 or first_obj < first_arr)) else first_arr
    if start > 0:
        text = text[start:]

    # Try to trim after last brace/bracket
    last_brace = text.rfind("}")
    last_bracket = text.rfind("]")
    end = max(last_brace, last_bracket)
    if end != -1:
        text = text[: end + 1]

    return json.loads(text)


def gen_json(model: str, system: str, contents: List[Any], temperature: float = 0.2, max_tokens: int = 12000) -> Any:
    # Identify component from system prompt
    if system is CLERK_SYSTEM or (isinstance(system, str) and system.strip().startswith('You are "Clerk", the front desk agent')):
        component = "clerk"
    elif system is CLERK_FINALIZE_SYSTEM or (isinstance(system, str) and system.strip().startswith('You are "Clerk" again')):
        component = "clerk_finalizer"
    elif system is SUPERVISOR_SYSTEM or (isinstance(system, str) and system.strip().startswith('You are "Supervisor", a strict validator')):
        component = "supervisor"
    elif system is STATE_UPDATER_SYSTEM or (isinstance(system, str) and system.strip().startswith('You are an isolated "State Updater" agent')):
        component = "state_updater"
    elif system is SUMMARY_UPDATER_SYSTEM or (isinstance(system, str) and system.strip().startswith('You are a user habit summarizer')):
        component = "summary_updater"
    else:
        component = "unknown"
    print(f"[GEN_JSON {component}] Starting {component} request (model: {model}, {len(contents)} content parts)")
    start_time = time.time()
    resp = GENAI.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        ),
    )
    elapsed_time = time.time() - start_time
    print(f"[GEN_JSON {component}] Response text length: {len(resp.text)} chars, took {elapsed_time:.2f}s")
    return parse_json_robust(resp.text)


def extract_first_image_bytes(resp: Any) -> bytes:
    """
    Extract inline image bytes from a Gemini response.
    Handles both bytes and base64 strings.
    """
    parts = resp.candidates[0].content.parts
    for p in parts:
        if getattr(p, "inline_data", None) is not None:
            data = p.inline_data.data
            if isinstance(data, bytes):
                return data
            if isinstance(data, str):
                # In some SDK paths, data can be base64-encoded
                try:
                    return base64.b64decode(data)
                except Exception:
                    pass
    raise ValueError("No inline image data in response")


def to_jpeg_bytes(img_bytes: bytes) -> bytes:
    """
    Nano-banana often returns PNG; your client expects JPEG.
    Convert to JPEG (minimal glue, still 'nano-banana' for generation).
    """
    im = Image.open(BytesIO(img_bytes)).convert("RGB")
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def generate_gui_image_from_data(result_data: Dict[str, Any], ui_data_hint: Optional[Dict[str, Any]] = None) -> bytes:
    """
    Uses Gemini 2.5 Flash Image (nano-banana) to generate a UI image.
    Combines supervisor's result_data with clerk's ui_data_hint instructions.
    """
    print(f"[GUI_IMAGE] Generating image from result_data with keys: {list(result_data.keys())}")
    if ui_data_hint:
        print(f"[GUI_IMAGE] Applying ui_data_hint with keys: {list(ui_data_hint.keys())}")
    
    system = (
        "You are a GUI generator. Display the following data in a generated image. "
        "The image should only show pure data. The data should not be contained in some device, "
        "the entire image should just be pure informational."
    )

    # Build the combined data structure
    combined_data = {
        "data": result_data,
    }
    if ui_data_hint:
        combined_data["display_instructions"] = ui_data_hint.get("display_instructions", {})
        combined_data["personalization"] = ui_data_hint.get("personalization", {})
        if ui_data_hint.get("messages"):
            combined_data["messages"] = ui_data_hint["messages"]

    # Keep it legible & deterministic-ish
    prompt = (
        "Render the 'data' object as a clean, high-contrast, readable information layout.\n"
        "Apply the display_instructions and personalization hints if provided.\n"
        "Rules:\n"
        "- WHITE background.\n"
        "- Use simple headings, tables, lists.\n"
        "- No decorative art, no device frames, no mockups.\n"
        "- Include IDs exactly as shown.\n"
        "- Fit within one screen.\n"
        "- If personalization hints are provided (e.g., highlight morning slots), apply visual emphasis accordingly.\n"
        "- If messages are provided, display them prominently.\n\n"
        "JSON:\n"
        + json.dumps(combined_data, ensure_ascii=False, indent=2)
    )

    start_time = time.time()
    resp = GENAI.models.generate_content(
        model=IMAGE_MODEL,
        contents=[prompt],
        config=types.GenerateContentConfig(
            system_instruction=system,
            # Ask for image output explicitly
            response_modalities=["Image"],
            image_config=types.ImageConfig(aspect_ratio="4:3"),
            temperature=0.0,
            max_output_tokens=2000,
        ),
    )
    elapsed_time = time.time() - start_time
    print(f"[GUI_IMAGE] GenAI image generation took {elapsed_time:.2f}s")
    raw = extract_first_image_bytes(resp)
    print(f"[GUI_IMAGE] Extracted raw image, size: {len(raw)} bytes")
    jpeg = to_jpeg_bytes(raw)
    print(f"[GUI_IMAGE] Converted to JPEG, size: {len(jpeg)} bytes")
    return jpeg


# =========================
# Prompts (rules in prompts, not code)
# =========================
CLERK_SYSTEM = """
You are "Clerk", the front desk agent for a laundry room booking site.
The UI is JPEG-only; the user can click and type on the image, and can also type in a free text field.

You MUST NOT read or write any server state directly (slots, bookings, other users, etc.).
The only persistent file you can rely on is the user's habit summary, which you are given as text.
To access bookings/slots or make changes, you must propose an "intent" and pass it to the Supervisor.

You will be called in two situations:
- request_type = "home": start a NEW session. You should greet the user briefly and propose an intent to fetch the "home view".
- request_type = "submit": user sent input. You should interpret the user intent from the annotated image + free text.

Output MUST be JSON with these keys:
{
  "proposed_intent": null OR {
      "intent_type": "view_home" | "view_slots" | "book_slot" | "cancel_booking" | "help" | "end_session" | "unknown",
      "args": { ... }    // small, explicit
  },
  "needs_user_confirmation": boolean,   // if you'd be changing something and are not sure
  "clarifying_question": string|null,   // if you need more info from user
  "ui_data_hint": { ... },              // what you want shown in the UI image (data-only)
  "session_end": boolean,               // true if user is done
  "interaction_note_for_summary": string // 1-2 sentences, for updating habit summary later
}

Guidance:
- Prefer asking the Supervisor for structured data for the UI, then show that as a table with slot_id and status.
- Encourage the user to type commands like: BOOK <slot_id> or CANCEL <slot_id>.
- If the user pings a slot visually, still ask them to confirm by slot_id (since click position is ambiguous).
- Keep UI data pure and minimal.
""".strip()


SUPERVISOR_SYSTEM = """
You are "Supervisor", a strict validator+executor for a laundry room booking site.

You receive:
- user_id
- user privilege level (for now: "user")
- current state JSON (slots, bookings)
- unapplied_ledger_entries: all ledger entries that have been written but not yet incorporated into the state (these represent pending changes)
- proposed_intent from Clerk

Your job:
1) Consider both the current state AND the unapplied_ledger_entries when making decisions (the unapplied entries represent changes that will be applied soon).
2) Validate the proposed intent against business rules and privilege rules, taking into account both the current state and pending changes from unapplied_ledger_entries.
3) ALWAYS provide result_data, even on rejection. The result_data will be used directly to generate the GUI.
   - If invalid: reject with reason, and provide result_data containing the rejection message and relevant context.
   - If valid: approve (or adjust) and return:
     - ledger_entries: JSON lines to append to ledger.txt (this is the official executed record)
     - result_data: a data-only structure containing the information to display (home view, slot table, confirmations, etc.). This will be displayed as a JPEG image, so it should be a simple data-only structure. The Clerk will add personalization instructions, but you provide the core data.

Privilege rules (privilege="user"):
- User can view the public slot schedule.
- User can ONLY book slots for themselves.
- User can ONLY cancel bookings that belong to themselves.
- User cannot view any private data about other users beyond "booked/unbooked" (do not reveal other user_id).

Business rules:
- Slot duration is fixed by the state (assume slots are already 3 hours in state unless stated otherwise).
- Users can only book existing slots.
- A slot can have at most one booking.
- Reject requests to book multiple contiguous slots as a single longer appointment (e.g., 5 hours) unless the state explicitly supports it as a single slot.
- If a request is ambiguous, prefer "adjust" asking for confirmation rather than guessing.

Output MUST be JSON:
{
  "decision": "approve" | "reject" | "adjust",
  "reason": string,
  "approved_intent": null OR { "intent_type": ..., "args": ... },
  "requires_user_confirmation": boolean,
  "ledger_entries": [ { ... } ],     // empty if reject
  "result_data": { ... }             // data-only, safe for user display
}

Ledger entry schema (keep consistent):
{
  "ts_unix": number,
  "event_id": string,
  "user_id": string,
  "privilege": string,
  "action": "view_home"|"view_slots"|"book_slot"|"cancel_booking"|"help"|"end_session",
  "details": { ... }    // include slot_id, room_id, start/end if relevant, and a short note
  // Note: "ordinal" field will be automatically assigned by the backend when entries are written
}
""".strip()


CLERK_FINALIZE_SYSTEM = """
You are "Clerk" again. You will be given:
- user_id, privilege, user_habit_summary
- your earlier proposed intent
- Supervisor decision (approve/reject/adjust) and its result_data and/or reason.
- unapplied_ledger_entries: ledger entries that have been written but not yet incorporated into the state (these represent pending changes that may affect the current view)

IMPORTANT: The GUI will be constructed from the supervisor's result_data. Your job is NOT to regenerate or rework that data.

Your job:
- Analyze the supervisor's result_data in context of the user's habit summary and the current request.
- Provide personalization instructions via ui_data_hint that align the display with user preferences.
- If rejected: provide instructions for showing the rejection reason clearly.
- If adjusted or requires confirmation: provide instructions for highlighting what needs confirmation.
- If approved: provide instructions for personalizing the result_data display (e.g., highlighting preferred time slots, emphasizing relevant information based on user habits).

Output MUST be JSON with these keys:
- proposed_intent: usually null here (you are replying, not proposing).
- needs_user_confirmation: boolean
- clarifying_question: string|null
- ui_data_hint: { 
    "display_instructions": { ... },  // Instructions for how to display/emphasize elements from result_data
    "personalization": { ... },        // User-specific preferences to apply (e.g., highlight morning slots if user prefers mornings)
    "messages": [ ... ]                // Optional messages to show alongside the data (e.g., "Based on your preferences, morning slots are highlighted")
  }
- session_end: boolean
- interaction_note_for_summary: string

The ui_data_hint should NOT duplicate result_data. Instead, it should provide instructions for how to present result_data in a personalized way.
""".strip()


STATE_UPDATER_SYSTEM = """
You are an isolated "State Updater" agent.

You receive:
- current_state JSON
- a list of new ledger_entries (already validated and 'executed')

Update the state by applying ledger entries in order:
- For action "book_slot": set slot.booked_by_user_id = user_id if empty.
- For action "cancel_booking": set slot.booked_by_user_id = null if currently equals that user_id.
- For view/help/end_session: do not change bookings.

Do not invent slots. Do not remove slots. Do not reveal other users.
Return the full updated state JSON.
Output MUST be valid JSON only.
""".strip()


SUMMARY_UPDATER_SYSTEM = """
You are a user habit summarizer for a laundry booking app.

You receive:
- existing_summary (may be empty)
- session_notes: short notes of what happened this session (commands, preferences, typical times)

Update the summary to be ~200 words or less, focused on habits and preferences:
- Preferred days/times
- Typical behavior (books ahead/last-minute)
- Common mistakes/confusions
- Anything that improves future UX

Do not include sensitive data. Do not include other users.
Output MUST be plain text only (no JSON, no markdown).
""".strip()


# =========================
# Supervisor and state update
# =========================
def supervisor_step(user_id: str, privilege: str, proposed_intent: Dict[str, Any]) -> Dict[str, Any]:
    print(f"[SUPERVISOR] Processing intent for user_id={user_id}, intent_type={proposed_intent.get('intent_type')}")
    state = read_state()
    unapplied_entries = get_unapplied_ledger_entries()
    print(f"[SUPERVISOR] Found {len(unapplied_entries)} unapplied ledger entries")
    contents = [
        types.Part.from_text(
            text=json.dumps(
                {
                    "user_id": user_id,
                    "privilege": privilege,
                    "proposed_intent": proposed_intent,
                    "current_state": state,
                    "unapplied_ledger_entries": unapplied_entries,
                },
                ensure_ascii=False,
            )
        )
    ]
    result = gen_json(TEXT_MODEL, SUPERVISOR_SYSTEM, contents, temperature=0.1, max_tokens=18000)
    print(f"[SUPERVISOR] Decision: {result.get('decision')}, ledger_entries count: {len(result.get('ledger_entries', []))}")
    return result


def state_updater_apply(new_ledger_entries: List[Dict[str, Any]]) -> None:
    if not new_ledger_entries:
        return
    print(f"[STATE_UPDATER] Applying {len(new_ledger_entries)} ledger entries")
    state = read_state()
    contents = [
        types.Part.from_text(
            text=json.dumps(
                {"current_state": state, "new_ledger_entries": new_ledger_entries},
                ensure_ascii=False,
            )
        )
    ]
    updated = gen_json(TEXT_MODEL, STATE_UPDATER_SYSTEM, contents, temperature=0.0, max_tokens=24000)
    # Minimal sanity:
    if not isinstance(updated, dict) or "slots" not in updated:
        raise RuntimeError("State updater returned invalid state JSON")
    # Track applied ledger lines: set to the maximum ordinal of the entries we just applied
    max_ordinal = state.get("applied_ledger_lines", 0)
    for entry in new_ledger_entries:
        ordinal = entry.get("ordinal", 0)
        if ordinal > max_ordinal:
            max_ordinal = ordinal
    updated["applied_ledger_lines"] = max_ordinal
    write_state(updated)
    print(f"[STATE_UPDATER] State updated, slots count: {len(updated.get('slots', []))}, applied_ledger_lines: {max_ordinal}")


# =========================
# Background ledger watcher
# =========================
def load_ledger_offset() -> int:
    try:
        return int(LEDGER_OFFSET_FILE.read_text("utf-8").strip())
    except Exception:
        return 0


def save_ledger_offset(n: int) -> None:
    LEDGER_OFFSET_FILE.write_text(str(n), "utf-8")


def ledger_watcher_loop(stop_event: threading.Event) -> None:
    LEDGER_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not LEDGER_FILE.exists():
        LEDGER_FILE.write_text("", "utf-8")

    offset = load_ledger_offset()

    while not stop_event.is_set():
        try:
            with LEDGER_LOCK:
                lines = LEDGER_FILE.read_text("utf-8").splitlines()

            if offset < len(lines):
                new_lines = lines[offset:]
                entries = []
                for ln in new_lines:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        entries.append(json.loads(ln))
                    except Exception:
                        # ignore malformed lines in MVP
                        print(f"[LEDGER_WATCHER] Skipping malformed ledger line at offset {offset}")
                        pass

                if entries:
                    print(f"[LEDGER_WATCHER] Processing {len(entries)} new ledger entries (offset {offset} -> {len(lines)})")
                    state_updater_apply(entries)

                offset = len(lines)
                save_ledger_offset(offset)

        except Exception as e:
            # In MVP: swallow errors to keep server alive.
            print(f"[LEDGER_WATCHER] Error in watcher loop: {e}")
            pass

        time.sleep(2)


# =========================
# Clerk steps
# =========================
def get_or_create_session(user_id: str) -> Dict[str, Any]:
    if user_id not in SESSIONS:
        SESSIONS[user_id] = {"started_unix": int(time.time()), "turns": []}
    return SESSIONS[user_id]


def reset_session(user_id: str) -> Dict[str, Any]:
    SESSIONS[user_id] = {"started_unix": int(time.time()), "turns": []}
    return SESSIONS[user_id]


def clerk_intake(
    request_type: str,
    user_id: str,
    privilege: str,
    user_summary: str,
    annotated_jpeg: Optional[bytes],
    free_text: str,
    session: Dict[str, Any],
) -> Dict[str, Any]:
    parts: List[Any] = []
    parts.append(
        types.Part.from_text(
            text=json.dumps(
                {
                    "request_type": request_type,
                    "user_id": user_id,
                    "privilege": privilege,
                    "user_habit_summary": user_summary,
                    "free_text": free_text,
                    "session_turns_tail": session.get("turns", [])[-6:],
                    "note": "If request_type=home, propose view_home intent.",
                },
                ensure_ascii=False,
            )
        )
    )
    if annotated_jpeg:
        parts.append(types.Part.from_bytes(data=annotated_jpeg, mime_type="image/jpeg"))
    return gen_json(TEXT_MODEL, CLERK_SYSTEM, parts, temperature=0.2, max_tokens=14000)


def clerk_finalize(
    user_id: str,
    privilege: str,
    user_summary: str,
    clerk_first: Dict[str, Any],
    supervisor_result: Dict[str, Any],
    session: Dict[str, Any],
) -> Dict[str, Any]:
    unapplied_entries = get_unapplied_ledger_entries()
    payload = {
        "user_id": user_id,
        "privilege": privilege,
        "user_habit_summary": user_summary,
        "clerk_first": clerk_first,
        "supervisor_result": supervisor_result,
        "unapplied_ledger_entries": unapplied_entries,
        "session_turns_tail": session.get("turns", [])[-6:],
    }
    return gen_json(
        TEXT_MODEL,
        CLERK_FINALIZE_SYSTEM,
        [types.Part.from_text(text=json.dumps(payload, ensure_ascii=False))],
        temperature=0.2,
        max_tokens=14000,
    )

def update_user_summary_if_session_ended(user_id: str, existing: str, session: Dict[str, Any]) -> None:
    # Pull short notes from turns
    notes = []
    for t in session.get("turns", []):
        if isinstance(t, dict) and t.get("note"):
            notes.append(t["note"])
    session_notes = "\n".join(notes[-30:]).strip()
    if not session_notes:
        print(f"[SUMMARY] No session notes to update for user_id={user_id}")
        return
    print(f"[SUMMARY] Updating user summary for user_id={user_id}, notes count: {len(notes)}")

    start_time = time.time()
    resp = GENAI.models.generate_content(
        model=TEXT_MODEL,
        contents=[
            types.Part.from_text(
                text=(
                    "existing_summary:\n"
                    + (existing or "")
                    + "\n\nsession_notes:\n"
                    + session_notes
                )
            )
        ],
        config=types.GenerateContentConfig(
            system_instruction=SUMMARY_UPDATER_SYSTEM,
            temperature=0.2,
            max_output_tokens=500,
        ),
    )
    elapsed_time = time.time() - start_time
    print(f"[SUMMARY] GenAI summary generation took {elapsed_time:.2f}s")
    new_summary = (resp.text or "").strip()
    if new_summary:
        print(f"[SUMMARY] Saving updated summary for user_id={user_id}, length: {len(new_summary)} chars")
        save_user_summary(user_id, new_summary)
    else:
        print(f"[SUMMARY] No summary generated for user_id={user_id}")


# =========================
# FastAPI app
# =========================
app = FastAPI(title="Laundry LLM Backend (Clerk/Supervisor/Ledger)")

_stop_event = threading.Event()
_watcher_thread: Optional[threading.Thread] = None


@app.on_event("startup")
def _startup():
    print(f"[STARTUP] Initializing backend...")
    ensure_state_exists()
    print(f"[STARTUP] State file ensured")
    global _watcher_thread
    _watcher_thread = threading.Thread(target=ledger_watcher_loop, args=(_stop_event,), daemon=True)
    #_watcher_thread.start()
    print(f"[STARTUP] Ledger watcher thread started")


@app.on_event("shutdown")
def _shutdown():
    print(f"[SHUTDOWN] Shutting down backend...")
    _stop_event.set()


@app.get("/health")
def health():
    return {"ok": True}


# ---- /register (unchanged except privilege="user") ----
@app.post("/api/register")
async def register(request: Request):
    print(f"[REGISTER] Registration request received")
    body_bytes = await request.body()
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, body_bytes)
    print(f"[REGISTER] Signature verified for pub_key: {pub_b64[:16]}...")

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
            "privilege": "user",  # NEW
        }

    token = f"tok_{uuid.uuid4().hex}"
    TOKENS[token] = pub_b64
    user_id = USERS[pub_b64]["user_id"]
    print(f"[REGISTER] User registered: user_id={user_id}, token={token[:16]}...")

    return JSONResponse({"token": token, "user_id": user_id})


def _auth_user(request: Request) -> Dict[str, str]:
    body_bytes = b""  # body is handled by endpoint when needed
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, body_bytes)
    require_token_for_pub(dict(request.headers), pub_b64)
    user = USERS.get(pub_b64)
    if not user:
        raise HTTPException(status_code=401, detail="Unknown user (register first)")
    return {"pub_b64": pub_b64, "user_id": user["user_id"], "privilege": user["privilege"]}


# ---- /home (new) ----
@app.get("/api/home")
async def home(request: Request):
    print(f"[HOME] Home request received")
    # GET with signature based on empty body (same as earlier mock render)
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, b"")
    require_token_for_pub(dict(request.headers), pub_b64)
    user = USERS.get(pub_b64)
    if not user:
        raise HTTPException(status_code=401, detail="Unknown user (register first)")

    user_id = user["user_id"]
    privilege = user["privilege"]
    print(f"[HOME] Authenticated user: user_id={user_id}, privilege={privilege}")

    # Start a NEW session
    session = reset_session(user_id)
    summary = load_user_summary(user_id)
    print(f"[HOME] Session reset, summary length: {len(summary)} chars")

    # Step 1: Clerk intake (should propose view_home intent)
    print(f"[HOME] Calling clerk_intake...")
    clerk_first = clerk_intake(
        request_type="home",
        user_id=user_id,
        privilege=privilege,
        user_summary=summary,
        annotated_jpeg=None,
        free_text="",
        session=session,
    )

    proposed = clerk_first.get("proposed_intent")
    print(f"[HOME] Clerk proposed intent: {proposed}")
    supervisor_result = {"decision": "reject", "reason": "No intent proposed", "ledger_entries": [], "result_data": {}}

    if isinstance(proposed, dict) and proposed.get("intent_type"):
        # Step 2: Supervisor validates and executes (may log view intent)
        print(f"[HOME] Calling supervisor_step for intent_type={proposed.get('intent_type')}")
        supervisor_result = supervisor_step(user_id, privilege, proposed)
        print(f"[HOME] Supervisor decision: {supervisor_result.get('decision')}, reason: {supervisor_result.get('reason')}")

        # Commit ledger if approve/adjust with entries
        entries = supervisor_result.get("ledger_entries") or []
        if supervisor_result.get("decision") in ("approve", "adjust") and isinstance(entries, list) and entries:
            print(f"[HOME] Appending {len(entries)} ledger entries")
            append_ledger_lines(entries)

    # Step 3: Clerk finalize a user-facing response
    print(f"[HOME] Calling clerk_finalize...")
    clerk_final = clerk_finalize(user_id, privilege, summary, clerk_first, supervisor_result, session)

    # Save session note
    session["turns"].append(
        {"ts": int(time.time()), "note": clerk_final.get("interaction_note_for_summary", "").strip()}
    )

    # Combine supervisor's result_data with clerk's ui_data_hint instructions
    result_data = supervisor_result.get("result_data") or {}
    ui_data_hint = clerk_final.get("ui_data_hint")
    print(f"[HOME] Generating GUI image from result_data + ui_data_hint...")
    jpeg = generate_gui_image_from_data(result_data, ui_data_hint)
    print(f"[HOME] Generated image size: {len(jpeg)} bytes")

    # End session summary update if requested
    if clerk_final.get("session_end") is True:
        print(f"[HOME] Session ended, updating user summary")
        update_user_summary_if_session_ended(user_id, summary, session)

    print(f"[HOME] Returning response")
    return JSONResponse({"image": b64e(jpeg), "payload": ""})


# Back-compat alias for your current client: /api/render behaves like /api/home
@app.get("/api/render")
async def render_alias(request: Request):
    return await home(request)


# ---- /submit ----
@app.post("/api/submit")
async def submit(request: Request):
    print(f"[SUBMIT] Submit request received")
    body_bytes = await request.body()
    pub_b64 = verify_signature(dict(request.headers), request.method, request.url.path, body_bytes)
    require_token_for_pub(dict(request.headers), pub_b64)

    user = USERS.get(pub_b64)
    if not user:
        raise HTTPException(status_code=401, detail="Unknown user (register first)")
    user_id = user["user_id"]
    privilege = user["privilege"]
    print(f"[SUBMIT] Authenticated user: user_id={user_id}, privilege={privilege}")

    try:
        data = json.loads(body_bytes.decode("utf-8") or "{}")
    except Exception:
        raise HTTPException(status_code=400, detail="Bad JSON")

    # Client sends both images; we use annotated for intent reading.
    img_annot_b64 = data.get("image_annotated")
    free_text = data.get("text", "") or ""

    if not img_annot_b64:
        raise HTTPException(status_code=400, detail="Missing image_annotated")

    try:
        annotated_jpeg = b64d(img_annot_b64)
        print(f"[SUBMIT] Decoded annotated image, size: {len(annotated_jpeg)} bytes")
    except Exception:
        raise HTTPException(status_code=400, detail="image_annotated is not valid base64")

    session = get_or_create_session(user_id)
    summary = load_user_summary(user_id)
    print(f"[SUBMIT] Session retrieved, summary length: {len(summary)} chars, free_text length: {len(free_text)}")

    # Step 1: Clerk intake (interpret user)
    print(f"[SUBMIT] Calling clerk_intake...")
    clerk_first = clerk_intake(
        request_type="submit",
        user_id=user_id,
        privilege=privilege,
        user_summary=summary,
        annotated_jpeg=annotated_jpeg,
        free_text=free_text,
        session=session,
    )

    proposed = clerk_first.get("proposed_intent")
    print(f"[SUBMIT] Clerk proposed intent: {proposed}")
    supervisor_result = {"decision": "reject", "reason": "No intent proposed", "ledger_entries": [], "result_data": {}}

    if isinstance(proposed, dict) and proposed.get("intent_type"):
        # Step 2: Supervisor validates/executes
        print(f"[SUBMIT] Calling supervisor_step for intent_type={proposed.get('intent_type')}")
        supervisor_result = supervisor_step(user_id, privilege, proposed)
        print(f"[SUBMIT] Supervisor decision: {supervisor_result.get('decision')}, reason: {supervisor_result.get('reason')}")

        # If approved, append ledger (execution)
        entries = supervisor_result.get("ledger_entries") or []
        if supervisor_result.get("decision") in ("approve", "adjust") and isinstance(entries, list) and entries:
            print(f"[SUBMIT] Appending {len(entries)} ledger entries")
            append_ledger_lines(entries)

    # Step 3: Clerk final response
    print(f"[SUBMIT] Calling clerk_finalize...")
    clerk_final = clerk_finalize(user_id, privilege, summary, clerk_first, supervisor_result, session)

    # Save session note
    session["turns"].append(
        {"ts": int(time.time()), "note": clerk_final.get("interaction_note_for_summary", "").strip()}
    )

    # Combine supervisor's result_data with clerk's ui_data_hint instructions
    result_data = supervisor_result.get("result_data") or {}
    ui_data_hint = clerk_final.get("ui_data_hint")
    print(f"[SUBMIT] Generating GUI image from result_data + ui_data_hint...")
    jpeg = generate_gui_image_from_data(result_data, ui_data_hint)
    print(f"[SUBMIT] Generated image size: {len(jpeg)} bytes")

    # Update habit summary if session ends
    if clerk_final.get("session_end") is True:
        print(f"[SUBMIT] Session ended, updating user summary")
        update_user_summary_if_session_ended(user_id, summary, session)

    print(f"[SUBMIT] Returning response")
    return JSONResponse({"image": b64e(jpeg), "payload": ""})
