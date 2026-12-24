import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_evaluator import STATE_WEIGHT_KEYS
from export_weights import (
    GLOBAL_WEIGHT_KEYS,
    export_all,
    validate_ai_weights,
)
from mcp_server import (
    apply_action,
    get_legal_actions,
    get_snapshot,
    new_match,
    resolve_no_action,
    roll_dice,
)
from ur_simulation import PieceClass


def _run_10_turns(seed: int) -> dict:
    created = new_match(p0_classes=["MASON"], p1_classes=["WARRIOR"], seed=seed)
    match_id = created["match_id"]
    for _ in range(10):
        roll_res = roll_dice(match_id)
        assert "error" not in roll_res
        legal = get_legal_actions(match_id)
        assert "error" not in legal
        if legal["actions"]:
            res = apply_action(match_id, 0)
        else:
            res = resolve_no_action(match_id)
        assert "error" not in res
        if res["snapshot"]["is_game_over"]:
            break
    snap = get_snapshot(match_id)
    assert "error" not in snap
    return snap["snapshot"]


def test_mcp_match_determinism_10_turns():
    snap_a = _run_10_turns(seed=42)
    snap_b = _run_10_turns(seed=42)
    assert snap_a == snap_b
    assert snap_a["schema_version"] == "1.0"


def test_mcp_error_contracts():
    assert apply_action("missing", 0) == {"error": "INVALID_MATCH_ID"}
    assert roll_dice("missing") == {"error": "INVALID_MATCH_ID"}
    assert get_legal_actions("missing") == {"error": "INVALID_MATCH_ID"}
    assert resolve_no_action("missing") == {"error": "INVALID_MATCH_ID"}
    assert get_snapshot("missing") == {"error": "INVALID_MATCH_ID"}

    created = new_match(p0_classes=["MASON"], p1_classes=["WARRIOR"], seed=7)
    match_id = created["match_id"]
    roll_dice(match_id)
    assert apply_action(match_id, 999) == {"error": "INVALID_ACTION_INDEX"}
    assert apply_action(match_id, -1) == {"error": "INVALID_ACTION_INDEX"}


def test_export_weights_v11_and_ai_eval_fixtures(tmp_path: Path):
    weights_path = tmp_path / "default_weights.json"
    fixtures_path = tmp_path / "parity_fixtures.json"
    ai_eval_path = tmp_path / "ai_eval_fixtures.json"
    export_all(weights_out=weights_path, fixtures_out=fixtures_path, ai_eval_out=ai_eval_path, sync_game=False)

    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    validate_ai_weights(weights)
    assert weights["schema_version"] == "1.1"
    assert weights["search_depth"] in (1, 2)
    assert 0.0 <= weights["noise"] <= 1.0
    assert set(weights["global_weights"].keys()) == set(GLOBAL_WEIGHT_KEYS)
    assert set(weights["state_weights"].keys()) == set(STATE_WEIGHT_KEYS)
    assert set(weights["class_weights"].keys()) == {c.value for c in PieceClass}

    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    assert len(fixtures) >= 14

    ai_fixtures = json.loads(ai_eval_path.read_text(encoding="utf-8"))
    assert len(ai_fixtures) >= 6
    d1 = [f for f in ai_fixtures if f["weights"]["search_depth"] == 1]
    d2 = [f for f in ai_fixtures if f["weights"]["search_depth"] == 2]
    assert len(d1) >= 3 and len(d2) >= 3
