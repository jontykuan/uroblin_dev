import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ur_simulation import ActionData, Faction, PieceClass, PieceData, UrEngine


def _place_piece(engine: UrEngine, faction: Faction, piece_idx: int, pos: int) -> PieceData:
    piece = engine.pieces[faction][piece_idx]
    piece.position = pos
    if 0 <= pos <= 13:
        tile_id = engine.paths[faction][pos]
        engine.board[tile_id].occupant = piece
    return piece


def test_rosette_landing_grants_extra_turn_and_events():
    engine = UrEngine()
    engine.reset()
    roll, zeros = engine.roll_dice(rng_override=[1, 1, 1, 1])
    assert (roll, zeros) == (4, 0)

    actions = engine.get_legal_actions(4, 0)
    target = ActionData(action_type="MOVE", piece_idx=0, steps=4)
    assert target in actions

    events = engine.apply_action(target)
    event_types = [e["type"] for e in events]
    assert event_types == ["MOVE", "EXTRA_TURN"]
    assert engine.pieces[Faction.PLAYER][0].position == 3
    assert engine.board[0].occupant is engine.pieces[Faction.PLAYER][0]
    assert engine.current_faction == Faction.PLAYER
    assert engine.is_extra_turn is True


def test_rosette_invulnerability_blocks_capture_on_tile_7():
    engine = UrEngine()
    engine.reset()
    _place_piece(engine, Faction.ENEMY, 0, 7)  # path[7] == tile 7 (ROSETTE)
    _place_piece(engine, Faction.PLAYER, 0, 4)  # path[4] == tile 4

    actions = engine.get_legal_actions(3, 1)
    p0_actions = [a for a in actions if a.piece_idx == 0]
    assert p0_actions == []


def test_non_rosette_capture_resets_enemy_and_logs_counts():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.UNCLASSED], p1_classes=[PieceClass.WARRIOR])
    _place_piece(engine, Faction.ENEMY, 5, 6)  # tile 6 (non-rosette), WARRIOR
    _place_piece(engine, Faction.PLAYER, 0, 4)  # tile 4

    events = engine.apply_action(ActionData(action_type="MOVE", piece_idx=0, steps=2))
    assert [e["type"] for e in events] == ["MOVE", "CAPTURE", "TURN_SWITCH"]
    assert engine.pieces[Faction.ENEMY][5].position == -1
    assert engine.captured_this_match == ["WARRIOR"]
    assert engine.enemy_captured_total == 1
    assert engine.current_faction == Faction.ENEMY


def test_exact_finish_allowed_and_overshoot_auto_passes():
    engine = UrEngine()
    engine.reset()
    for p in engine.pieces[Faction.PLAYER]:
        p.position = 14
    engine.pieces[Faction.PLAYER][0].position = 12
    engine.board[12].occupant = engine.pieces[Faction.PLAYER][0]
    engine.scores[Faction.PLAYER] = 6

    # Overshoot (12 + 3 = 15 > 14) -> no legal actions -> auto-pass
    assert engine.get_legal_actions(3, 1) == []
    turn_before = engine.turn_number
    events = engine.resolve_no_action()
    assert [e["type"] for e in events] == ["TURN_SWITCH"]
    assert engine.current_faction == Faction.ENEMY
    assert engine.is_extra_turn is False
    assert engine.turn_number == turn_before + 1

    # Exact finish (12 + 2 = 14) -> legal and wins at 7
    engine.current_faction = Faction.PLAYER
    actions = engine.get_legal_actions(2, 2)
    assert ActionData(action_type="MOVE", piece_idx=0, steps=2) in actions
    win_events = engine.apply_action(ActionData(action_type="MOVE", piece_idx=0, steps=2))
    assert "FINISH" in [e["type"] for e in win_events]
    assert engine.scores[Faction.PLAYER] == 7
    assert engine.is_game_over is True


def test_king_boss_7_distinct_royal_classes_and_win_at_7():
    engine = UrEngine()
    engine.reset(is_king_boss=True)
    assert engine.is_king_boss is True
    assert engine.max_on_board == 7
    assert len(engine.pieces[Faction.ENEMY]) == 7
    enemy_classes = {p.piece_class for p in engine.pieces[Faction.ENEMY]}
    assert len(enemy_classes) == 7
    assert PieceClass.UNCLASSED not in enemy_classes

    # King wins at 7 finished pieces
    engine.scores[Faction.ENEMY] = 6
    _place_piece(engine, Faction.ENEMY, 5, 12)
    engine.current_faction = Faction.ENEMY
    engine.apply_action(ActionData(action_type="MOVE", piece_idx=5, steps=2))
    assert engine.scores[Faction.ENEMY] == 7
    assert engine.is_game_over is True


def test_match_snapshot_json_round_trip():
    engine = UrEngine()
    engine.reset(
        p0_classes=[PieceClass.MASON, PieceClass.WARRIOR],
        p1_classes=[PieceClass.PRIEST],
        boss_id="PRIEST",
        in_match_roster=["g1", "g2"],
    )
    _place_piece(engine, Faction.PLAYER, 0, 3)
    _place_piece(engine, Faction.ENEMY, 5, 5)
    engine.last_roll = 3
    engine.zeros_count = 1
    engine.turn_number = 4
    engine.faction_seeds[Faction.PLAYER] = 2
    engine.faction_scrolls[Faction.ENEMY] = 3
    engine.captured_this_match = ["PRIEST"]
    engine.enemy_captured_total = 1

    snap = engine.to_snapshot()
    assert snap["schema_version"] == "1.0"
    assert snap["current_faction"] == "PLAYER"
    assert snap["in_match_roster"] == ["g1", "g2"]

    wire = json.loads(json.dumps(snap))
    restored = UrEngine.from_snapshot(wire)
    assert restored.to_snapshot() == snap
