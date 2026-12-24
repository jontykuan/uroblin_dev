import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_evaluator import (
    DICE_PROBS,
    STATE_WEIGHT_KEYS,
    choose_action,
    extract_action_state_features,
    score_action,
    state_features,
)
from export_weights import GLOBAL_WEIGHT_KEYS, build_default_weights, validate_ai_weights
from ur_simulation import ActionData, Faction, PieceClass, PieceData, UrEngine


def _place(engine: UrEngine, faction: Faction, idx: int, pos: int) -> PieceData:
    piece = engine.pieces[faction][idx]
    piece.position = pos
    if 0 <= pos <= 13:
        engine.board[engine.paths[faction][pos]].occupant = piece
    return piece


def test_expectiminimax_avoids_exposed_tile_6_for_rosette_0():
    weights = build_default_weights()
    weights["search_depth"] = 2
    weights["noise"] = 0.0
    weights["state_weights"]["threatened_prob"] = -8.0

    engine = UrEngine()
    engine.reset()
    # Piece 0 moves onto tile 6 (2 steps ahead of enemy on tile 4); piece 1 lands on ROSETTE 0.
    _place(engine, Faction.ENEMY, 0, 4)   # tile 4
    _place(engine, Faction.PLAYER, 0, 2)  # path[2]=tile 1 -> +4 = path[6]=tile 6 (2 steps ahead of enemy on tile 4!)
    # piece 1 is at -1 -> +4 = path[3]=tile 0 (ROSETTE)!
    legal = [
        ActionData("MOVE", piece_idx=0, steps=4),
        ActionData("MOVE", piece_idx=1, steps=4),
    ]
    snap_before = engine.to_snapshot()
    picked = choose_action(engine, legal, weights, random.Random(7))
    assert picked == ActionData("MOVE", piece_idx=1, steps=4)
    assert engine.to_snapshot() == snap_before

    # Verify exact DICE_PROBS[2] == 6/16 in threatened_prob on post-state of piece 0 move
    e_exposed = UrEngine.from_snapshot(snap_before)
    e_exposed.apply_action(legal[0])
    s_feats = state_features(e_exposed, Faction.PLAYER, weights["class_weights"])
    assert abs(s_feats["threatened_prob"] - DICE_PROBS[2]) < 1e-9


def test_expectiminimax_maximizes_on_rosette_and_fake_rosette_extra_turn():
    weights = build_default_weights()
    weights["search_depth"] = 2
    weights["noise"] = 0.0
    # Zero out action weights except none, isolate state_weights["race_progress_diff"] = 10.0
    for k in weights["global_weights"]:
        weights["global_weights"][k] = 0.0
    for k in weights["state_weights"]:
        weights["state_weights"][k] = 0.0
    for cls in weights["class_weights"]:
        weights["class_weights"][cls] = {"priority": 0.0, "rosette_bonus": 0.0}
    weights["state_weights"]["race_progress_diff"] = 10.0

    # Moving piece 0 from pos 6 -> pos 7 (tile 7 ROSETTE) keeps current_faction == PLAYER.
    # On ply 2, maximizing PLAYER's next roll yields strictly higher score than if ply 2 minimized!
    engine = UrEngine()
    engine.reset()
    _place(engine, Faction.PLAYER, 0, 6)
    _place(engine, Faction.PLAYER, 1, 8)  # non-rosette move 8 -> 9 switches turn to ENEMY

    act_rosette = ActionData("MOVE", piece_idx=0, steps=1)
    act_normal = ActionData("MOVE", piece_idx=1, steps=1)
    score_ros = score_action(engine, act_rosette, weights)
    score_norm = score_action(engine, act_normal, weights)
    assert score_ros > score_norm

    # Also test FAKE_ROSETTE extra turn maximizes at ply 2
    engine2 = UrEngine()
    engine2.reset(p0_classes=[PieceClass.PRIEST])
    engine2.fake_rosettes[5] = ["PLAYER"]
    _place(engine2, Faction.PLAYER, 0, 4)  # 4 -> 5 (tile 5 FAKE_ROSETTE)
    _place(engine2, Faction.PLAYER, 1, 8)  # 8 -> 9 (normal)
    assert score_action(engine2, ActionData("MOVE", piece_idx=0, steps=1), weights) > score_action(
        engine2, ActionData("MOVE", piece_idx=1, steps=1), weights
    )


def test_extract_action_state_features_has_exact_20_keys():
    weights = build_default_weights()
    engine = UrEngine()
    engine.reset()
    act = ActionData("MOVE", piece_idx=0, steps=2)
    feats = extract_action_state_features(engine, act, weights["class_weights"])
    assert set(feats.keys()) == set(GLOBAL_WEIGHT_KEYS) | set(STATE_WEIGHT_KEYS)
    assert len(feats) == 20


def test_validate_ai_weights_v11_rejects_invalid_schemas():
    base = build_default_weights()
    validate_ai_weights(base)

    for mutator in [
        lambda d: d.__setitem__("schema_version", "1.0"),
        lambda d: d["state_weights"].pop("threatened_prob"),
        lambda d: d["class_weights"]["MASON"].pop("rosette_bonus"),
        lambda d: d.__setitem__("search_depth", 3),
    ]:
        bad = {
            **base,
            "global_weights": dict(base["global_weights"]),
            "state_weights": dict(base["state_weights"]),
            "class_weights": {k: dict(v) for k, v in base["class_weights"].items()},
        }
        mutator(bad)
        try:
            validate_ai_weights(bad)
            raise AssertionError("Expected ValueError for invalid v1.1 weights")
        except ValueError:
            pass
