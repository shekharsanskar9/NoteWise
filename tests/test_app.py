import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.pop("ANTHROPIC_API_KEY", None)
from fastapi.testclient import TestClient
import app as notewise

TEXT = ("Remote work boosts productivity in most teams. A Stanford study shows that output rose 13 percent. "
        "However, critics say collaboration suffers badly. Companies should therefore adopt hybrid schedules.")


def test_heuristic_links_evidence_and_counter():
    out = notewise.heuristic(notewise.text_to_segments(TEXT))
    rels = {e["rel"] for e in out["edges"]}
    assert rels == {"supports", "opposes"}


def test_api_analyze_text():
    r = TestClient(notewise.app).post("/api/analyze", data={"text": TEXT})
    assert r.status_code == 200 and r.json()["nodes"]


def test_quiz_built_from_map():
    out = notewise.heuristic(notewise.text_to_segments(TEXT))
    qs = notewise.make_quiz(out["nodes"], out["edges"])
    assert qs and qs[0]["options"][qs[0]["answer"]].startswith("A Stanford")


def test_empty_input():
    r = TestClient(notewise.app).post("/api/analyze", data={"text": ""})
    assert r.json()["mode"] == "empty"
