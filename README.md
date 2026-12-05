# NoteWise

**Turn a lecture or podcast into a clickable argument map.**

Rewatching an hour of audio to find why a speaker believes something is slow.
NoteWise maps the claims, evidence and counterarguments, each with a
timestamp you can click to hear that moment.

## Features
- Extracts claims, evidence and counterarguments with timestamps
- Click a timestamp to seek the audio
- Transcribes locally with faster-whisper
- Works without an API key, using a cue-word heuristic

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...     # optional
uvicorn app:app --reload
```
Open http://localhost:8000

## How it works
1. faster-whisper transcribes the audio on your machine.
2. Claude, or the cue-word heuristic if no key is set, finds the arguments.
3. The browser shows the map, linked to the audio.

## Privacy
Audio is transcribed locally. With an API key set, transcript text may be sent
to Anthropic for analysis.
