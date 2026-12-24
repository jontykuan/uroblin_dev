import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ur_simulation import ActionData, Faction, PieceClass, PieceData, UrEngine


def _place_piece(engine: UrEngine, faction: Faction, piece_idx: int, pos: int) -> PieceData:
    piece = engine.pieces[faction][piece_idx]
    piece.position = pos
    if 0 <= pos <= 13:
        engine.board[engine.paths[faction][pos]].occupant = piece
    return piece


def test_scribe_reroll_on_rosette_once_per_turn():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.SCRIBE], p1_classes=[PieceClass.UNCLASSED])
    _place_piece(engine, Faction.PLAYER, 5, 3)  # SCRIBE on tile 0 (ROSETTE)
    engine.last_roll = 0
    engine.zeros_count = 4
    engine.scholar_reroll_used = False

    actions = engine.get_legal_actions(0, 4)
    reroll_act = ActionData(action_type="SCRIBE_REROLL", piece_idx=-1)
    assert reroll_act in actions

    events = engine.apply_action(reroll_act, rng_die=1)
    assert [e["type"] for e in events] == ["REROLL"]
    assert engine.last_roll == 1
    assert engine.zeros_count == 3
    assert engine.scholar_reroll_used is True
    assert engine.current_faction == Faction.PLAYER

    next_actions = engine.get_legal_actions(1, 3)
    assert reroll_act not in next_actions


def test_farmer_seeds_normal_turn_only_cap_2_and_max_1_spend():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.FARMER, PieceClass.FARMER], p1_classes=[PieceClass.UNCLASSED])
    _place_piece(engine, Faction.PLAYER, 0, 3)  # tile 0 (ROSETTE)
    _place_piece(engine, Faction.PLAYER, 1, 7)  # tile 7 (ROSETTE)

    # Immediate extra turn adds 0 seeds
    engine.is_extra_turn = True
    engine.roll_dice(rng_override=[1, 0, 0, 0])
    assert engine.faction_seeds[Faction.PLAYER] == 0

    # Normal turn switch -> adds +2 seeds (pool cap 2)
    engine.current_faction = Faction.ENEMY
    engine.resolve_no_action()
    engine.roll_dice(rng_override=[0, 0, 0, 0])
    assert engine.faction_seeds[Faction.PLAYER] == 2

    # On roll == 0, spending seeds is forbidden
    assert engine.get_legal_actions(0, 4) == []

    # Another normal turn stays capped at 2
    engine.current_faction = Faction.ENEMY
    engine.resolve_no_action()
    engine.roll_dice(rng_override=[1, 0, 0, 0])
    assert engine.faction_seeds[Faction.PLAYER] == 2

    # On roll == 1, only FARMER pieces can spend max 1 seed; UNCLASSED cannot spend seeds
    _place_piece(engine, Faction.PLAYER, 2, 8)  # UNCLASSED
    actions = engine.get_legal_actions(1, 3)
    assert sorted({a.use_farmer_seeds for a in actions if a.piece_idx == 2}) == [0]
    assert sorted({a.use_farmer_seeds for a in actions if a.piece_idx == 0}) == [0, 1]


def test_diviner_roll_4_and_roll_3_ranges_and_roll_0_no_retreat():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.DIVINER], p1_classes=[PieceClass.UNCLASSED])
    _place_piece(engine, Faction.PLAYER, 5, 4)

    actions_4 = engine.get_legal_actions(4, 0)
    assert sorted({a.steps for a in actions_4 if a.piece_idx == 5}) == [1, 2, 3]

    actions_3 = engine.get_legal_actions(3, 1)
    assert sorted({a.steps for a in actions_3 if a.piece_idx == 5}) == [3]

    assert engine.get_legal_actions(0, 4) == []
