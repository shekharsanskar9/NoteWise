# Student Need
Turn a lecture/podcast into a clickable argument map (claims, evidence, counterarguments with timestamps).

    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=...   # optional; without it a cue-word heuristic runs
    uvicorn app:app --reload       # open http://localhost:8000

Audio is transcribed locally with faster-whisper; clicking a timestamp seeks the audio.
