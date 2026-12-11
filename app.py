"""NoteWise - turn a lecture/podcast (audio or transcript) into a clickable argument map."""
import json
import logging
import os
import random
import re
import tempfile
import threading
from contextlib import suppress
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger("notewise")

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_TEXT = 200_000      # characters of pasted transcript
CHUNK_CHARS = 30_000    # transcript characters per LLM call
MAX_CHUNKS = 5          # beyond this the transcript is truncated (and the user is told)
MAX_NODES = 200
LLM_RETRIES = 3

app = FastAPI(title="NoteWise")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# --------------------------------------------------------------------------- schema
class Node(BaseModel):
    id: int
    type: Literal["claim", "counterclaim", "evidence"]
    text: str = Field(min_length=1)
    t: Optional[float] = None  # seconds into the audio; None for pasted text


class Edge(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    from_: int = Field(alias="from")
    to: int
    rel: Literal["supports", "opposes"]


class ArgMap(BaseModel):
    nodes: list[Node]
    edges: list[Edge] = []


def validate_map(raw: dict) -> dict:
    """Validate against the schema, renumber ids 0..n-1, drop dangling/duplicate/self edges."""
    parsed = ArgMap.model_validate(raw)  # raises ValidationError (a ValueError) if malformed
    remap, nodes = {}, []
    for n in parsed.nodes[:MAX_NODES]:
        if n.id in remap:
            continue
        remap[n.id] = len(nodes)
        nodes.append({"id": len(nodes), "type": n.type, "text": n.text.strip(),
                      "t": None if n.t is None else round(n.t)})
    edges, seen = [], set()
    for e in parsed.edges:
        a, b = remap.get(e.from_), remap.get(e.to)
        if a is None or b is None or a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        edges.append({"from": a, "to": b, "rel": e.rel})
    return {"nodes": nodes, "edges": edges}


# --------------------------------------------------------------------------- transcription
_whisper = None
_whisper_lock = threading.Lock()


def get_whisper():
    global _whisper
    with _whisper_lock:  # two simultaneous first requests must not load the model twice
        if _whisper is None:
            from faster_whisper import WhisperModel
            _whisper = WhisperModel(os.getenv("WHISPER_MODEL", "base"), compute_type="int8")
        return _whisper


def transcribe(path):
    """Audio -> [{start, text}] using faster-whisper (runs locally)."""
    segs, _ = get_whisper().transcribe(path, vad_filter=True)
    return [{"start": round(s.start), "text": s.text.strip()} for s in segs if s.text.strip()]


def text_to_segments(text):
    """Pasted text has no real timing, so start is None (the UI hides timestamps)."""
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [{"start": None, "text": s} for s in sents if s]


# --------------------------------------------------------------------------- offline heuristic
EVIDENCE = re.compile(
    r"\b(because|for example|for instance|study|studies|data|research|percent|according to|shows? that)\b|%", re.I)
COUNTER = re.compile(r"\b(however|but|critics?|on the other hand|although|some argue|yet)\b", re.I)


def heuristic(segs):
    """No-API fallback: cue-word classifier so the app works offline."""
    nodes, edges, last_claim = [], [], None
    for s in segs:
        t = s["text"]
        if len(t.split()) < 5:
            continue
        kind = "counterclaim" if COUNTER.search(t) else "evidence" if EVIDENCE.search(t) else "claim"
        if last_claim is None:
            kind = "claim"  # nothing to attach to yet, so it can only be a claim
        nid = len(nodes)  # dense ids, independent of which sentences were skipped
        nodes.append({"id": nid, "type": kind, "text": t, "t": s["start"]})
        if kind == "claim":
            last_claim = nid
        else:
            edges.append({"from": nid, "to": last_claim, "rel": "opposes" if kind == "counterclaim" else "supports"})
    return {"nodes": nodes, "edges": edges, "mode": "heuristic"}


# --------------------------------------------------------------------------- Claude
PROMPT = (
    "Build an argument map of this transcript. Return ONLY JSON: "
    '{"nodes":[{"id":int,"type":"claim|counterclaim|evidence","text":"short paraphrase","t":seconds or null}],'
    '"edges":[{"from":id,"to":id,"rel":"supports|opposes"}]}. '
    "Keep at most 25 nodes; every evidence/counterclaim must link to a claim.\n\n"
)


def extract_json(raw: str) -> dict:
    """Pull the outermost JSON object out of a reply that may have prose or code fences around it."""
    return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])


def chunk_segments(segs, limit=None):
    limit = limit or CHUNK_CHARS
    chunks, cur, size = [], [], 0
    for s in segs:
        n = len(s["text"]) + 12
        if cur and size + n > limit:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += n
    if cur:
        chunks.append(cur)
    return chunks


def _llm_chunk(client, segs):
    transcript = "\n".join(f"[{s['start']}s] {s['text']}" if s["start"] is not None else s["text"] for s in segs)
    messages = [{"role": "user", "content": PROMPT + transcript}]
    err = None
    for _ in range(LLM_RETRIES):
        r = client.messages.create(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                                   max_tokens=4000, messages=messages)
        raw = r.content[0].text
        try:
            return validate_map(extract_json(raw))
        except ValueError as e:  # bad JSON, no braces, or schema violation
            err = e
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That was invalid ({str(e)[:300]}). "
                                                     "Return ONLY the corrected JSON object."}]
    raise err


def llm_map(segs):
    import anthropic
    client = anthropic.Anthropic()
    chunks = chunk_segments(segs)
    nodes, edges = [], []
    for chunk in chunks[:MAX_CHUNKS]:
        m = _llm_chunk(client, chunk)
        off = len(nodes)  # keep ids unique across chunks
        nodes += [{**n, "id": n["id"] + off} for n in m["nodes"]]
        edges += [{**e, "from": e["from"] + off, "to": e["to"] + off} for e in m["edges"]]
    out = {"nodes": nodes, "edges": edges, "mode": "llm"}
    if len(chunks) > MAX_CHUNKS:
        out["note"] = f"Transcript was long; only the first {MAX_CHUNKS} parts were analyzed."
    return out


def build_map(segs):
    if not os.getenv("ANTHROPIC_API_KEY"):
        return heuristic(segs)
    try:
        return llm_map(segs)
    except Exception:  # fall back rather than fail; details go to the log, not the client
        log.exception("LLM analysis failed")
        out = heuristic(segs)
        out["note"] = "Claude analysis failed, so the offline heuristic was used."
        return out


# --------------------------------------------------------------------------- quiz + export
def top_level(nodes, edges):
    """Claims, plus any node that isn't attached to a claim."""
    linked = {e["from"] for e in edges}
    return [n for n in nodes if n["type"] == "claim" or n["id"] not in linked]


def make_quiz(nodes, edges, n_options=4):
    """'Which statement supports / opposes this claim?' questions, deterministic per map."""
    by_id = {n["id"]: n for n in nodes}
    questions = []
    for claim in nodes:
        if claim["type"] != "claim":
            continue
        related = {e["from"] for e in edges if e["to"] == claim["id"]}
        pool = [n for n in nodes if n["id"] != claim["id"] and n["id"] not in related]
        for rel, prompt in (("supports", "Which statement supports this claim?"),
                            ("opposes", "Which statement argues against this claim?")):
            right = [by_id[e["from"]] for e in edges
                     if e["to"] == claim["id"] and e["rel"] == rel and e["from"] in by_id]
            if not right or not pool:
                continue
            rng = random.Random(claim["id"] * 2 + (rel == "opposes"))
            options = [right[0]["text"]] + [n["text"] for n in rng.sample(pool, min(n_options - 1, len(pool)))]
            rng.shuffle(options)
            questions.append({"claim": claim["text"], "prompt": prompt, "options": options,
                              "answer": options.index(right[0]["text"]), "t": claim["t"]})
    return questions


def _ts(t):
    return "" if t is None else f"`{t // 60}:{t % 60:02d}` "


def to_markdown(data, title="NoteWise argument map"):
    nodes, edges = data["nodes"], data["edges"]
    by_id = {n["id"]: n for n in nodes}
    lines = [f"# {title}", ""]
    for c in top_level(nodes, edges):
        lines += [f"## {_ts(c['t'])}{c['text']}", ""]
        for e in edges:
            if e["to"] == c["id"] and e["from"] in by_id:
                k = by_id[e["from"]]
                label = "Evidence" if e["rel"] == "supports" else "Counter"
                lines.append(f"- **{label}** {_ts(k['t'])}{k['text']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- routes
async def save_upload(up: UploadFile) -> str:
    """Stream the upload to disk with a size cap; returns the temp path."""
    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(up.filename)[1][:10]) as f:
            path, size = f.name, 0
            while chunk := await up.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, f"File too large (limit {MAX_UPLOAD >> 20} MB).")
                f.write(chunk)
        return path
    except Exception:
        if path:
            with suppress(OSError):
                os.unlink(path)
        raise


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(audio: Optional[UploadFile] = File(None), text: str = Form("")):
    if audio is not None and audio.filename:
        path = await save_upload(audio)
        try:
            segs = await run_in_threadpool(transcribe, path)  # CPU-bound: keep the event loop free
        except Exception:
            log.exception("Transcription failed")
            raise HTTPException(422, "Could not read that audio file.")
        finally:
            with suppress(OSError):
                os.unlink(path)
    else:
        if len(text) > MAX_TEXT:
            raise HTTPException(413, f"Transcript too long (limit {MAX_TEXT:,} characters).")
        segs = text_to_segments(text)
    if not segs:
        return {"nodes": [], "edges": [], "quiz": [], "mode": "empty"}
    result = await run_in_threadpool(build_map, segs)
    result["quiz"] = make_quiz(result["nodes"], result["edges"])
    return result


@app.post("/api/export", response_class=PlainTextResponse)
def export(body: ArgMap):
    data = validate_map(body.model_dump(by_alias=True))
    return PlainTextResponse(to_markdown(data), media_type="text/markdown")
