from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

from ai_evaluator import GLOBAL_WEIGHT_KEYS, STATE_WEIGHT_KEYS, choose_action
from ur_simulation import ActionData, Faction, PieceClass, PieceData, UrEngine, WallToken


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def build_default_weights() -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "difficulty": "NORMAL",
        "search_depth": 2,
        "noise": 0.0,
        "global_weights": {
            "capture_special": 10.0,
            "capture_unclassed": 6.0,
            "land_rosette": 5.0,
            "land_fake_rosette": 4.0,
            "finish_piece": 12.0,
            "advance_progress": 1.0,
            "enter_board": 1.5,
            "place_wall": 0.5,
            "warrior_snipe": 9.0,
            "scribe_store": 2.0,
            "use_seed_cost": -0.5,
            "brewer_hit_enemy": 3.0,
            "brewer_hit_ally": 2.0,
            "scholar_reroll": 3.5,
        },
        "state_weights": {
            "threatened_prob": -8.0,
            "rosette_control": 3.5,
            "race_progress_diff": 4.0,
            "resource_bank": 1.5,
            "wall_intercept": 2.0,
            "attack_pressure": 2.5,
        },
        "class_weights": {
            cls.value: {"priority": 1.0, "rosette_bonus": 1.5 if cls != PieceClass.UNCLASSED else 0.5}
            for cls in PieceClass
        },
    }


def _validate_numeric_dict(mapping: Any, expected_keys: tuple[str, ...], label: str) -> None:
    if not isinstance(mapping, dict) or set(mapping.keys()) != set(expected_keys):
        raise ValueError(f"Invalid {label} keys")
    if any(not _is_number(v) for v in mapping.values()):
        raise ValueError(f"Non-numeric value in {label}")


def validate_ai_weights(data: dict[str, Any]) -> None:
    if data.get("schema_version") != "1.1":
        raise ValueError("Invalid schema_version")
    depth = data.get("search_depth")
    if isinstance(depth, bool) or depth not in (1, 2):
        raise ValueError("Invalid search_depth")
    noise = data.get("noise")
    if not isinstance(noise, (int, float)) or isinstance(noise, bool) or not (0.0 <= float(noise) <= 1.0):
        raise ValueError("Invalid noise range")
    _validate_numeric_dict(data.get("global_weights"), GLOBAL_WEIGHT_KEYS, "global_weights")
    _validate_numeric_dict(data.get("state_weights"), STATE_WEIGHT_KEYS, "state_weights")
    c_weights = data.get("class_weights")
    expected_classes = {c.value for c in PieceClass}
    if not isinstance(c_weights, dict) or set(c_weights.keys()) != expected_classes:
        raise ValueError("Invalid class_weights keys")
    for cls_name, entry in c_weights.items():
        valid_entry = (
            isinstance(entry, dict)
            and _is_number(entry.get("priority"))
            and _is_number(entry.get("rosette_bonus"))
        )
        if not valid_entry:
            raise ValueError(f"Invalid class_weights entry for {cls_name}")


def _place(engine: UrEngine, faction: Faction, idx: int, pos: int) -> PieceData:
    piece = engine.pieces[faction][idx]
    piece.position = pos
    if 0 <= pos <= 13:
        engine.board[engine.paths[faction][pos]].occupant = piece
    return piece


def _record_fixture(
    name: str,
    engine: UrEngine,
    roll: int,
    zeros: int,
    action: ActionData | None,
    rng_die: int | None = None,
) -> dict[str, Any]:
    engine.last_roll = roll
    engine.zeros_count = zeros
    initial = engine.to_snapshot()
    if action is None:
        events = engine.resolve_no_action()
        act_dict = None
    else:
        events = engine.apply_action(action, rng_die=rng_die)
        act_dict = action.to_dict()
    return {
        "name": name,
        "initial_snapshot": initial,
        "roll": roll,
        "zeros_count": zeros,
        "rng_die": rng_die,
        "action": act_dict,
        "expected_snapshot": engine.to_snapshot(),
        "expected_event_types": [e["type"] for e in events],
    }


def _fixture_core_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    e1 = UrEngine()
    e1.reset()
    cases.append(_record_fixture("unclassed_rosette_extra_turn", e1, 4, 0, ActionData("MOVE", piece_idx=0, steps=4)))

    e2 = UrEngine()
    e2.reset(p0_classes=[PieceClass.UNCLASSED], p1_classes=[PieceClass.WARRIOR])
    _place(e2, Faction.ENEMY, 5, 6)
    _place(e2, Faction.PLAYER, 0, 4)
    cases.append(_record_fixture("unclassed_capture_special", e2, 2, 2, ActionData("MOVE", piece_idx=0, steps=2)))

    e3 = UrEngine()
    e3.reset()
    for p in e3.pieces[Faction.PLAYER]:
        p.position = 14
    e3.pieces[Faction.PLAYER][0].position = 12
    e3.board[12].occupant = e3.pieces[Faction.PLAYER][0]
    e3.scores[Faction.PLAYER] = 6
    cases.append(_record_fixture("exact_finish_win", e3, 2, 2, ActionData("MOVE", piece_idx=0, steps=2)))

    e4 = UrEngine()
    e4.reset()
    cases.append(_record_fixture("resolve_no_action_pass", e4, 0, 4, None))

    e5 = UrEngine()
    e5.reset(is_king_boss=True)
    for i in range(6):
        _place(e5, Faction.ENEMY, i, i + 2)
    _place(e5, Faction.ENEMY, 6, 12)
    e5.current_faction = Faction.ENEMY
    cases.append(_record_fixture("king_boss_finish_opens_cap", e5, 2, 2, ActionData("MOVE", piece_idx=6, steps=2)))
    return cases


def _fixture_tier1_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    e6 = UrEngine()
    e6.reset(p0_classes=[PieceClass.MASON])
    _place(e6, Faction.PLAYER, 5, 5)
    cases.append(
        _record_fixture(
            "mason_place_wall_rosette",
            e6,
            2,
            2,
            ActionData("MASON_WALL", piece_idx=5, steps=2, target_tile_id=7),
        )
    )

    e7 = UrEngine()
    e7.reset(p0_classes=[PieceClass.MASON])
    e7.walls[7] = [WallToken("PLAYER", 5, lifetime=2)]
    e7.pieces[Faction.PLAYER][5].mason_walls_placed = 1
    _place(e7, Faction.ENEMY, 0, 5)
    e7.current_faction = Faction.ENEMY
    cases.append(_record_fixture("wall_collision_rosette", e7, 4, 0, ActionData("MOVE", piece_idx=0, steps=2)))

    e8 = UrEngine()
    e8.reset(p0_classes=[PieceClass.WARRIOR], p1_classes=[PieceClass.PRIEST])
    w = _place(e8, Faction.PLAYER, 5, 7)
    w.brewer_modifier = -1
    _place(e8, Faction.ENEMY, 5, 9)
    cases.append(
        _record_fixture(
            "warrior_snipe_priest", e8, 2, 2, ActionData("WARRIOR_SNIPE", piece_idx=5, steps=2, target_tile_id=9)
        )
    )

    e9 = UrEngine()
    e9.reset(p0_classes=[PieceClass.PRIEST], p1_classes=[PieceClass.PRIEST])
    e9.fake_rosettes[5] = ["PLAYER", "ENEMY"]
    _place(e9, Faction.PLAYER, 0, 4)
    cases.append(
        _record_fixture("priest_fake_rosette_coexist_consume", e9, 1, 3, ActionData("MOVE", piece_idx=0, steps=1))
    )

    e10 = UrEngine()
    e10.reset(p0_classes=[PieceClass.BREWER])
    _place(e10, Faction.PLAYER, 5, 4)
    _place(e10, Faction.PLAYER, 0, 5)
    _place(e10, Faction.ENEMY, 0, 6)
    cases.append(_record_fixture("brewer_jump_debuff_both", e10, 4, 0, ActionData("MOVE", piece_idx=5, steps=4)))
    return cases


def _fixture_tier2_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    e11 = UrEngine()
    e11.reset(p0_classes=[PieceClass.SCRIBE])
    _place(e11, Faction.PLAYER, 5, 3)
    cases.append(
        _record_fixture("scribe_reroll_die_1", e11, 0, 4, ActionData("SCRIBE_REROLL", piece_idx=-1), rng_die=1)
    )

    e12 = UrEngine()
    e12.reset(p0_classes=[PieceClass.FARMER])
    e12.faction_seeds[Faction.PLAYER] = 2
    _place(e12, Faction.PLAYER, 5, 4)
    cases.append(
        _record_fixture("farmer_spend_seed_1", e12, 1, 3, ActionData("MOVE", piece_idx=5, steps=2, use_farmer_seeds=1))
    )

    e13 = UrEngine()
    e13.reset(p0_classes=[PieceClass.MASON])
    _place(e13, Faction.PLAYER, 5, 5)
    e13.walls[4] = [WallToken("PLAYER", 5, lifetime=1)]
    e13.walls[6] = [WallToken("PLAYER", 5, lifetime=2)]
    e13.pieces[Faction.PLAYER][5].mason_walls_placed = 2
    cases.append(
        _record_fixture("mason_wall_fifo_replace", e13, 2, 2, ActionData("MASON_WALL", piece_idx=5, steps=2, target_tile_id=7))
    )

    e14 = UrEngine()
    e14.reset(p0_classes=[PieceClass.DIVINER])
    _place(e14, Faction.PLAYER, 5, 4)
    cases.append(
        _record_fixture("diviner_roll_4_choose_2", e14, 4, 0, ActionData("MOVE", piece_idx=5, steps=2))
    )

    e15 = UrEngine()
    e15.reset(p0_classes=[PieceClass.DIVINER])
    _place(e15, Faction.PLAYER, 5, 4)
    cases.append(
        _record_fixture("diviner_roll_3_normal", e15, 3, 1, ActionData("MOVE", piece_idx=5, steps=3))
    )

    e16 = UrEngine()
    e16.reset(p0_classes=[PieceClass.DIVINER])
    _place(e16, Faction.PLAYER, 5, 4)
    cases.append(_record_fixture("diviner_roll_0_no_action", e16, 0, 4, None))
    return cases


def build_parity_fixtures() -> list[dict[str, Any]]:
    return _fixture_core_cases() + _fixture_tier1_cases() + _fixture_tier2_cases()


def _record_ai_eval_case(
    name: str, engine: UrEngine, roll: int, zeros: int, weights: dict[str, Any]
) -> dict[str, Any]:
    engine.last_roll = roll
    engine.zeros_count = zeros
    legal = engine.get_legal_actions(roll, zeros)
    chosen = choose_action(engine, legal, weights, random.Random(11))
    assert chosen is not None
    return {
        "name": name,
        "initial_snapshot": engine.to_snapshot(),
        "roll": roll,
        "zeros_count": zeros,
        "weights": json.loads(json.dumps(weights)),
        "expected_action_dict": chosen.to_dict(),
    }


def build_ai_eval_fixtures() -> list[dict[str, Any]]:
    w_d1 = build_default_weights()
    w_d1["search_depth"] = 1
    w_d2 = build_default_weights()
    w_d2["search_depth"] = 2
    cases: list[dict[str, Any]] = []

    # 1. Depth 1: capture special over plain advance
    e1 = UrEngine()
    e1.reset(p0_classes=[PieceClass.UNCLASSED], p1_classes=[PieceClass.WARRIOR])
    _place(e1, Faction.PLAYER, 0, 4)
    _place(e1, Faction.ENEMY, 5, 6)
    cases.append(_record_ai_eval_case("d1_capture_special", e1, 2, 2, w_d1))

    # 2. Depth 1: warrior snipe vs plain move
    e2 = UrEngine()
    e2.reset(p0_classes=[PieceClass.WARRIOR], p1_classes=[PieceClass.PRIEST])
    _place(e2, Faction.PLAYER, 5, 7)
    _place(e2, Faction.ENEMY, 5, 9)
    cases.append(_record_ai_eval_case("d1_warrior_snipe", e2, 2, 2, w_d1))

    # 3. Depth 1: scribe reroll on roll 0
    e3 = UrEngine()
    e3.reset(p0_classes=[PieceClass.SCRIBE, PieceClass.DIVINER], p1_classes=[PieceClass.UNCLASSED])
    _place(e3, Faction.PLAYER, 0, 3)
    _place(e3, Faction.PLAYER, 1, 1)
    cases.append(_record_ai_eval_case("d1_scribe_reroll_on_zero", e3, 0, 4, w_d1))

    # 4. Depth 2: avoid exposed tile 6 in favor of rosette 0
    e4 = UrEngine()
    e4.reset()
    _place(e4, Faction.ENEMY, 0, 4)
    _place(e4, Faction.PLAYER, 0, 2)
    cases.append(_record_ai_eval_case("d2_avoid_exposed_tile6_pick_rosette0", e4, 4, 0, w_d2))

    # 5. Depth 2: extra turn maximize on rosette 7
    e5 = UrEngine()
    e5.reset()
    _place(e5, Faction.PLAYER, 0, 6)
    _place(e5, Faction.PLAYER, 1, 8)
    cases.append(_record_ai_eval_case("d2_rosette_extra_turn_maximize", e5, 1, 3, w_d2))

    # 6. Depth 2: winning terminal finish (+1000.0)
    e6 = UrEngine()
    e6.reset()
    for p in e6.pieces[Faction.PLAYER]:
        p.position = 14
    e6.pieces[Faction.PLAYER][0].position = 12
    e6.board[12].occupant = e6.pieces[Faction.PLAYER][0]
    e6.pieces[Faction.PLAYER][1].position = 4
    e6.board[4].occupant = e6.pieces[Faction.PLAYER][1]
    e6.scores[Faction.PLAYER] = 6
    cases.append(_record_ai_eval_case("d2_terminal_win_finish", e6, 2, 2, w_d2))

    return cases


def export_all(
    weights_out: Path | None = None,
    fixtures_out: Path | None = None,
    ai_eval_out: Path | None = None,
    sync_game: bool = False,
) -> None:
    root = Path(__file__).resolve().parents[1]
    w_path = weights_out or (root / "sim" / "exports" / "default_weights.json")
    f_path = fixtures_out or (root / "sim" / "exports" / "parity_fixtures.json")
    a_path = ai_eval_out or (root / "sim" / "exports" / "ai_eval_fixtures.json")

    weights = build_default_weights()
    validate_ai_weights(weights)
    fixtures = build_parity_fixtures()
    ai_fixtures = build_ai_eval_fixtures()

    for p, payload in ((w_path, weights), (f_path, fixtures), (a_path, ai_fixtures)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if sync_game:
        copies = [
            (w_path, root / "game" / "data" / "ai_weights" / "default_weights.json"),
            (f_path, root / "game" / "tests" / "fixtures" / "parity_fixtures.json"),
            (a_path, root / "game" / "tests" / "fixtures" / "ai_eval_fixtures.json"),
        ]
        for src, dst in copies:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


if __name__ == "__main__":
    export_all(sync_game=False)
    print("Exported v1.1 default_weights.json, parity_fixtures.json, and ai_eval_fixtures.json")
