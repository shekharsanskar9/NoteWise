"""Student Need - turn a lecture/podcast (audio or transcript) into a clickable argument map."""
import json, os, re, tempfile
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Student Need")
app.mount("/static", StaticFiles(directory="static"), name="static")

_whisper = None


def transcribe(path):
    """Audio -> [{start, text}] using faster-whisper (runs locally)."""
    global _whisper
    from faster_whisper import WhisperModel
    if _whisper is None:
        _whisper = WhisperModel(os.getenv("WHISPER_MODEL", "base"), compute_type="int8")
    segs, _ = _whisper.transcribe(path)
    return [{"start": round(s.start), "text": s.text.strip()} for s in segs]


def text_to_segments(text):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [{"start": i * 10, "text": s} for i, s in enumerate(sents) if s]


EVIDENCE = re.compile(r"\b(because|for example|for instance|study|studies|data|research|percent|%|according to|shows? that)\b", re.I)
COUNTER = re.compile(r"\b(however|but|critics?|on the other hand|although|some argue|yet)\b", re.I)


def heuristic(segs):
    """No-API fallback: cue-word classifier so the demo works offline."""
    nodes, edges, last_claim = [], [], None
    for i, s in enumerate(segs):
        t = s["text"]
        if len(t.split()) < 5:
            continue
        kind = "counterclaim" if COUNTER.search(t) else "evidence" if EVIDENCE.search(t) else "claim"
        nodes.append({"id": i, "type": kind, "text": t, "t": s["start"]})
        if kind == "claim":
            last_claim = i
        elif last_claim is not None:
            edges.append({"from": i, "to": last_claim, "rel": "opposes" if kind == "counterclaim" else "supports"})
    return {"nodes": nodes, "edges": edges, "mode": "heuristic"}


def llm_map(segs):
    import anthropic
    client = anthropic.Anthropic()
    transcript = "\n".join(f"[{s['start']}s] {s['text']}" for s in segs)[:60000]
    prompt = (
        "Build an argument map of this transcript. Return ONLY JSON: "
        '{"nodes":[{"id":int,"type":"claim|counterclaim|evidence","text":"short paraphrase","t":seconds}],'
        '"edges":[{"from":id,"to":id,"rel":"supports|opposes"}]}. '
        "Keep at most 25 nodes; every evidence/counterclaim must link to a claim.\n\n" + transcript
    )
    r = client.messages.create(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                               max_tokens=4000, messages=[{"role": "user", "content": prompt}])
    raw = r.content[0].text
    data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    data["mode"] = "llm"
    return data


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(None), text: str = Form("")):
    if audio is not None and audio.filename:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio.filename)[1]) as f:
            f.write(await audio.read())
        segs = transcribe(f.name)
        os.unlink(f.name)
    else:
        segs = text_to_segments(text)
    if not segs:
        return {"nodes": [], "edges": [], "mode": "empty"}
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return llm_map(segs)
        except Exception as e:  # fall back rather than fail the demo
            out = heuristic(segs); out["note"] = f"LLM failed: {e}"; return out
    return heuristic(segs)
