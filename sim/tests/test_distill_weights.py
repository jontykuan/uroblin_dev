import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_evaluator import GLOBAL_WEIGHT_KEYS, STATE_WEIGHT_KEYS
from distill_weights import benchmark_weights, distill_from_traces, promote_weights
from export_weights import build_default_weights, validate_ai_weights

ALL_20_KEYS = GLOBAL_WEIGHT_KEYS + STATE_WEIGHT_KEYS


def _feat(**overrides: float) -> dict[str, float]:
    f = {k: 0.0 for k in ALL_20_KEYS}
    f.update(overrides)
    return f


def test_distill_recovers_winner_preferences_and_preserves_class_weights(tmp_path: Path):
    trace_path = tmp_path / "synthetic_traces.jsonl"
    # Match with early-turn setup (t=0, rosette_control + resource_bank) and late turn (t=1, avoid threatened_prob)
    rec = {
        "match_id": "syn_001",
        "winner": "PLAYER",
        "decisions": [
            {
                "turn": 1,
                "faction": "PLAYER",
                "chosen_idx": 0,
                "legal_features": [
                    _feat(rosette_control=1.0, resource_bank=1.0, threatened_prob=0.0),
                    _feat(advance_progress=4.0, enter_board=1.0, capture_unclassed=2.0, threatened_prob=0.5),
                ],
            },
            {
                "turn": 2,
                "faction": "PLAYER",
                "chosen_idx": 1,
                "legal_features": [
                    _feat(advance_progress=4.0, capture_unclassed=2.0, threatened_prob=0.5),
                    _feat(rosette_control=1.0, threatened_prob=0.0),
                ],
            },
        ],
    }
    trace_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    prior = build_default_weights()
    distilled = distill_from_traces(trace_path, prior, gamma=0.92, l2_lambda=0.2, lr=0.1, epochs=80)
    validate_ai_weights(distilled)
    assert distilled["state_weights"]["rosette_control"] > prior["state_weights"]["rosette_control"]
    assert distilled["state_weights"]["resource_bank"] > prior["state_weights"]["resource_bank"]
    assert distilled["state_weights"]["threatened_prob"] < prior["state_weights"]["threatened_prob"]
    assert distilled["class_weights"] == prior["class_weights"]

    # Mutant check: gamma=0.0 ignores early turn t=0 (resource_bank only appears at t=0)
    distilled_g0 = distill_from_traces(trace_path, prior, gamma=0.0, l2_lambda=0.2, lr=0.1, epochs=80)
    assert abs(distilled_g0["state_weights"]["resource_bank"] - prior["state_weights"]["resource_bank"]) < 1e-6


def test_distill_empty_traces_falls_back_to_prior(tmp_path: Path):
    trace_path = tmp_path / "empty.jsonl"
    trace_path.write_text("", encoding="utf-8")
    prior = build_default_weights()
    out = distill_from_traces(trace_path, prior)
    assert out == prior


def test_benchmark_weights_deterministic_10_games():
    w = build_default_weights()
    w["search_depth"] = 1  # Fast 1-ply for unit test speed
    res_a = benchmark_weights(w, w, games=10, seed=42)
    res_b = benchmark_weights(w, w, games=10, seed=42)
    assert res_a["candidate_wins"] + res_a["baseline_wins"] == 10
    assert res_a == res_b


def test_promotion_gate_blocks_sync_below_50_percent_without_force(tmp_path: Path):
    out_path = tmp_path / "distilled_weights.json"
    game_path = tmp_path / "game_default_weights.json"
    sentinel = '{"sentinel": true}\n'
    game_path.write_text(sentinel, encoding="utf-8")

    candidate = build_default_weights()
    promoted = promote_weights(candidate, out_path, game_path, winrate=0.45, sync_game=True, force=False)
    assert promoted is False
    assert out_path.exists()
    assert game_path.read_text(encoding="utf-8") == sentinel

    promoted_forced = promote_weights(candidate, out_path, game_path, winrate=0.45, sync_game=True, force=True)
    assert promoted_forced is True
    assert json.loads(game_path.read_text(encoding="utf-8")) == candidate
