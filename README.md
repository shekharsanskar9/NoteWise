# NoteWise

Turn a lecture or podcast into a **clickable argument map**: claims, supporting evidence and counterarguments, each with a timestamp that jumps the audio to that moment. Then quiz yourself on it or export it as Markdown.

## How it works
`audio -> faster-whisper (local) -> Claude (or offline heuristic) -> validated JSON map -> web UI`

## Features
- Claims / evidence / counterclaims with timestamps; click to seek audio
- **Quiz me** generated from the map ("which statement supports this claim?")
- **Download .md** of the full map for notes
- LLM output validated with Pydantic and retried on bad JSON
- Works with no API key (cue-word heuristic)
- Audio is transcribed locally; with an API key only transcript text is sent to Anthropic

## Run
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=...    # optional
    uvicorn app:app --reload        # http://localhost:8000

Docker: `docker build -t notewise . && docker run -p 8000:8000 notewise`

Tests: `pip install -r requirements-dev.txt && pytest`

## Limitations
- The offline heuristic only looks at cue words ("however", "because", "study shows"), so it misses implicit arguments. Use an API key for real results.
- Very long audio is truncated to ~60k transcript characters before analysis.

## Roadmap
Interactive node-and-edge graph, YouTube URL input, saved sessions (SQLite), chunked processing for long lectures, accuracy evaluation on hand-labelled transcripts.

MIT licensed.
