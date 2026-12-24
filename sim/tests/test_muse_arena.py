import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_evaluator import GLOBAL_WEIGHT_KEYS, STATE_WEIGHT_KEYS
from export_weights import build_default_weights
from muse_arena import HeuristicAgent, OpenAiHttpAgent, RandomAgent, run_suite


def test_vanilla_vs_all_traces_and_report(tmp_path: Path):
    trace_path = tmp_path / "muse_traces.jsonl"
    report_path = tmp_path / "muse_summary.md"
    w = build_default_weights()
    w["search_depth"] = 1  # Fast deterministic 1-ply for unit test speed

    summary = run_suite(
        suite="vanilla_vs_all",
        games_per_pair=1,
        agent_p0=HeuristicAgent(w, seed=1),
        agent_p1=HeuristicAgent(w, seed=2),
        trace_path=trace_path,
        report_path=report_path,
        base_seed=7,
    )
    assert summary["total_matches"] == 7

    lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 7
    expected_keys = set(GLOBAL_WEIGHT_KEYS) | set(STATE_WEIGHT_KEYS)
    assert len(expected_keys) == 20

    for ln in lines:
        rec = json.loads(ln)
        assert rec["total_steps"] >= 7
        assert len(rec["decisions"]) > 0
        for dec in rec["decisions"]:
            lf = dec["legal_features"]
            if len(lf) >= 2:
                assert 0 <= dec["chosen_idx"] < len(lf)
                for feat in lf:
                    assert set(feat.keys()) == expected_keys

    report = report_path.read_text(encoding="utf-8")
    assert "Winrate" in report or "winrate" in report.lower()
    assert "Avg Steps" in report or "total_steps" in report
    assert "Skill" in report
    assert "T01" in report and "T02" in report


def test_openai_http_agent_retries_invalid_and_falls_back_to_zero():
    calls: list[str] = []

    def fake_transport(prompt: str) -> str:
        calls.append(prompt)
        return "invalid"

    agent = OpenAiHttpAgent(endpoint="http://localhost:1/v1/chat/completions", transport=fake_transport)
    idx = agent.select_action("board", ["A0", "A1", "A2"], {})
    assert idx == 0
    assert len(calls) == 3  # initial attempt + 2 retries


def test_class_round_robin_runs_exact_21_pairs(tmp_path: Path):
    trace_path = tmp_path / "rr_traces.jsonl"
    report_path = tmp_path / "rr_summary.md"
    summary = run_suite(
        suite="class_round_robin",
        games_per_pair=1,
        agent_p0=RandomAgent(seed=10),
        agent_p1=RandomAgent(seed=20),
        trace_path=trace_path,
        report_path=report_path,
        base_seed=100,
    )
    assert summary["total_matches"] == 21
    lines = [ln for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 21
    pairs = {tuple(sorted([json.loads(ln)["p0_classes"][0], json.loads(ln)["p1_classes"][0]])) for ln in lines}
    assert len(pairs) == 21
