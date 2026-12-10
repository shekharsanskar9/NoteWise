# NoteWise

**Turn a lecture or podcast into a clickable argument map.**

NoteWise listens to your audio and pulls out the structure of what was said: the **claims**, the **evidence** behind them, and the **counterarguments**. Every node carries a timestamp, so one click jumps the audio to that exact moment. Then quiz yourself on the map or export it as Markdown notes.

<!-- Add a screenshot or short GIF here, e.g. ![NoteWise demo](docs/demo.gif) -->

## Features

- **Argument map**: claims, evidence and counterclaims, each linked to a timestamp. Click any node to seek the audio.
- **Quiz me**: auto-generated questions from the map (for example, "which statement supports this claim?").
- **Markdown export**: download the full map as a `.md` file for your notes.
- **Reliable LLM output**: responses are validated with Pydantic and retried on malformed JSON.
- **Works offline**: with no API key, a cue-word heuristic builds a basic map.
- **Privacy-minded**: audio is transcribed locally. If you set an API key, only the transcript text is sent to Anthropic.

## How it works

```
audio → faster-whisper (local) → Claude (or offline heuristic) → validated JSON map → web UI
```

1. **Transcribe**: faster-whisper runs locally and produces a timestamped transcript.
2. **Analyze**: Claude extracts claims, evidence and counterclaims. Without an API key, a heuristic does a simpler pass.
3. **Validate**: the output is checked against a Pydantic schema, and the request is retried if the JSON is invalid.
4. **Explore**: the FastAPI web UI renders the map, audio player, quiz and export.

## Quick start

```bash
pip install -r requirements.txt

# Optional: enables full Claude-powered analysis
export ANTHROPIC_API_KEY=your_key_here

uvicorn app:app --reload
```

Open <http://localhost:8000> and upload an audio file.

### Docker

```bash
docker build -t notewise .
docker run -p 8000:8000 notewise
```

To use Claude analysis in Docker, pass your key: `docker run -p 8000:8000 -e ANTHROPIC_API_KEY=your_key_here notewise`

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | No | Enables Claude-powered analysis. Without it, the offline heuristic is used. |

## Analysis modes

| | Offline heuristic | Claude |
|---|---|---|
| API key needed | No | Yes |
| Data leaves your machine | Nothing | Transcript text only |
| Finds explicit arguments (cue words like "however", "because", "study shows") | Yes | Yes |
| Finds implicit arguments | No | Yes |

Use the heuristic to try the app quickly. Use an API key for results you plan to study from.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

## Limitations

- The offline heuristic only looks at cue words, so it misses implicit arguments.
- Very long audio is truncated to about 60k transcript characters before analysis.

## Roadmap

- [ ] Interactive node-and-edge graph
- [ ] YouTube URL input
- [ ] Saved sessions (SQLite)
- [ ] Chunked processing for long lectures
- [ ] Accuracy evaluation on hand-labelled transcripts

## License

MIT
