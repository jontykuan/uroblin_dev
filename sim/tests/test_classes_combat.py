import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ur_simulation import ActionData, Faction, PieceClass, PieceData, UrEngine, WallToken


def _place_piece(engine: UrEngine, faction: Faction, piece_idx: int, pos: int) -> PieceData:
    piece = engine.pieces[faction][piece_idx]
    piece.position = pos
    if 0 <= pos <= 13:
        engine.board[engine.paths[faction][pos]].occupant = piece
    return piece


def test_mason_wall_placement_collision_rosette_and_staging_forbidden():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.MASON, PieceClass.MASON], p1_classes=[PieceClass.UNCLASSED])

    # Staging MASON (position == -1) cannot place wall
    staging_actions = engine.get_legal_actions(2, 2)
    assert all(a.action_type != "MASON_WALL" for a in staging_actions)

    # On-board MASON at pos 5 (tile 5) with roll=2 can forfeit move to place permanent wall on tile 7 (empty ROSETTE)
    _place_piece(engine, Faction.PLAYER, 0, 5)
    actions = engine.get_legal_actions(2, 2)
    wall_act = ActionData(action_type="MASON_WALL", piece_idx=0, steps=2, target_tile_id=7)
    assert wall_act in actions

    events = engine.apply_action(wall_act)
    assert "WALL_PLACE" in [e["type"] for e in events]
    assert 7 in engine.walls and len(engine.walls[7]) == 1
    assert engine.pieces[Faction.PLAYER][0].position == 5
    assert engine.pieces[Faction.PLAYER][0].mason_walls_placed == 1
    assert engine.pieces[Faction.PLAYER][1].mason_walls_placed == 0

    # ENEMY traversing tile 7 stops, breaks wall, and ROSETTE extra turn is SUPPRESSED
    _place_piece(engine, Faction.ENEMY, 0, 4)
    engine.current_faction = Faction.ENEMY
    enemy_actions = engine.get_legal_actions(4, 0)
    stop_act = ActionData(action_type="MOVE", piece_idx=0, steps=3)
    assert stop_act in enemy_actions
    assert ActionData(action_type="MOVE", piece_idx=0, steps=4) not in enemy_actions

    hit_events = engine.apply_action(stop_act)
    hit_types = [e["type"] for e in hit_events]
    assert "WALL_BREAK" in hit_types
    assert "EXTRA_TURN" not in hit_types
    assert "TURN_SWITCH" in hit_types
    assert 7 not in engine.walls
    assert engine.pieces[Faction.PLAYER][0].mason_walls_placed == 0
    assert engine.current_faction == Faction.PLAYER
    assert engine.is_extra_turn is False


def test_mason_wall_permanent_and_fifo_replaces_oldest():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.MASON, PieceClass.MASON], p1_classes=[PieceClass.UNCLASSED])
    _place_piece(engine, Faction.PLAYER, 0, 5)

    # Place 1st wall on tile 6 (roll=1) and 2nd wall on tile 7 (roll=2)
    engine.apply_action(ActionData(action_type="MASON_WALL", piece_idx=0, steps=1, target_tile_id=6))
    engine.current_faction = Faction.PLAYER
    engine.apply_action(ActionData(action_type="MASON_WALL", piece_idx=0, steps=2, target_tile_id=7))
    assert engine.pieces[Faction.PLAYER][0].mason_walls_placed == 2

    # Normal turn starts do NOT expire permanent walls
    engine.current_faction = Faction.PLAYER
    engine.is_extra_turn = False
    for _ in range(4):
        engine.roll_dice(rng_override=[1, 0, 0, 0])
    assert 6 in engine.walls and 7 in engine.walls

    # Placing a 3rd wall on tile 8 (roll=3) FIFO-removes oldest wall (tile 6), keeping tile 7 & tile 8
    ev = engine.apply_action(ActionData(action_type="MASON_WALL", piece_idx=0, steps=3, target_tile_id=8))
    assert "WALL_BREAK" in [e["type"] for e in ev]
    assert "WALL_PLACE" in [e["type"] for e in ev]
    assert 6 not in engine.walls
    assert 7 in engine.walls and 8 in engine.walls
    assert engine.pieces[Faction.PLAYER][0].mason_walls_placed == 2


def test_warrior_snipe_rules_rosette_immunity_no_seeds_and_preserves_brewer_modifier():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.WARRIOR], p1_classes=[PieceClass.PRIEST])

    warrior = _place_piece(engine, Faction.PLAYER, 5, 7)  # tile 7 (1,3) ROSETTE
    warrior.brewer_modifier = -1
    _place_piece(engine, Faction.ENEMY, 5, 9)  # tile 9 (1,5), Manhattan=2, PRIEST
    _place_piece(engine, Faction.ENEMY, 0, 3)  # tile 14 (2,0) ROSETTE, Manhattan=4
    engine.faction_seeds[Faction.PLAYER] = 2

    # Wall on tile 8 (1,4) between WARRIOR at 7 (1,3) and ENEMY at 9 (1,5) blocks snipe
    engine.walls[8] = [WallToken("ENEMY", 0, lifetime=2)]
    blocked_snipes = [a for a in engine.get_legal_actions(2, 2) if a.action_type == "WARRIOR_SNIPE"]
    assert blocked_snipes == []
    del engine.walls[8]

    actions = engine.get_legal_actions(2, 2)
    snipes = [a for a in actions if a.action_type == "WARRIOR_SNIPE"]
    assert snipes == [
        ActionData(action_type="WARRIOR_SNIPE", piece_idx=5, steps=2, target_tile_id=9, use_farmer_seeds=0)
    ]

    events = engine.apply_action(snipes[0])
    event_types = [e["type"] for e in events]
    assert "SNIPE" in event_types
    assert "CAPTURE" in event_types
    assert "FAKE_ROSETTE_SPAWN" in event_types
    assert engine.fake_rosettes[9] == ["ENEMY"]
    assert engine.captured_this_match == ["PRIEST"]
    assert engine.enemy_captured_total == 1
    assert warrior.brewer_modifier == -1


def test_priest_fake_rosette_owner_consumes_enemy_ignores_and_coexistence():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.PRIEST, PieceClass.PRIEST], p1_classes=[PieceClass.PRIEST])

    # ENEMY captures PLAYER PRIEST on tile 5
    _place_piece(engine, Faction.PLAYER, 0, 5)
    _place_piece(engine, Faction.ENEMY, 0, 4)
    engine.current_faction = Faction.ENEMY
    engine.apply_action(ActionData(action_type="MOVE", piece_idx=0, steps=1))
    assert engine.fake_rosettes[5] == ["PLAYER"]

    # ENEMY stepping onto tile 5 (with another piece) ignores PLAYER fake rosette
    engine.board[5].occupant = None
    engine.pieces[Faction.ENEMY][0].position = 10
    _place_piece(engine, Faction.ENEMY, 1, 4)
    engine.current_faction = Faction.ENEMY
    ev_enemy = engine.apply_action(ActionData(action_type="MOVE", piece_idx=1, steps=1))
    assert "EXTRA_TURN" not in [e["type"] for e in ev_enemy]
    assert engine.fake_rosettes[5] == ["PLAYER"]
    assert engine.current_faction == Faction.PLAYER

    # Duplicate PLAYER PRIEST death on tile 5 keeps length 1
    engine.board[5].occupant = None
    _place_piece(engine, Faction.PLAYER, 1, 5)
    _place_piece(engine, Faction.ENEMY, 2, 4)
    engine.current_faction = Faction.ENEMY
    engine.apply_action(ActionData(action_type="MOVE", piece_idx=2, steps=1))
    assert engine.fake_rosettes[5] == ["PLAYER"]

    # PLAYER captures ENEMY PRIEST on tile 5 -> coexistence ["PLAYER", "ENEMY"]
    engine.board[5].occupant = None
    _place_piece(engine, Faction.ENEMY, 5, 5)  # ENEMY PRIEST
    _place_piece(engine, Faction.PLAYER, 2, 4)
    engine.current_faction = Faction.PLAYER
    ev_player = engine.apply_action(ActionData(action_type="MOVE", piece_idx=2, steps=1))
    # PLAYER also stepped onto its own fake_rosette on tile 5, consuming "PLAYER" and leaving "ENEMY"
    assert "FAKE_ROSETTE_SPAWN" in [e["type"] for e in ev_player]
    assert "FAKE_ROSETTE_CONSUME" in [e["type"] for e in ev_player]
    assert "EXTRA_TURN" in [e["type"] for e in ev_player]
    assert engine.fake_rosettes[5] == ["ENEMY"]

    # Verify coexistence when PLAYER doesn't consume (ENEMY PRIEST captured while PLAYER fake_rosette exists)
    engine.fake_rosettes[5] = ["PLAYER"]
    engine.board[5].occupant = None
    _place_piece(engine, Faction.ENEMY, 6, 5)  # ENEMY PRIEST
    engine._capture_occupant(5, [])
    assert engine.fake_rosettes[5] == ["PLAYER", "ENEMY"]


def test_brewer_debuffs_jumped_pieces_and_persists_until_move_or_capture():
    engine = UrEngine()
    engine.reset(p0_classes=[PieceClass.BREWER], p1_classes=[PieceClass.UNCLASSED])

    _place_piece(engine, Faction.PLAYER, 5, 4)  # BREWER at path 4
    ally = _place_piece(engine, Faction.PLAYER, 0, 5)  # path 5
    foe = _place_piece(engine, Faction.ENEMY, 0, 6)  # path 6

    events = engine.apply_action(ActionData(action_type="MOVE", piece_idx=5, steps=4))
    debuffs = [e for e in events if e["type"] == "BREW_DEBUFF"]
    assert len(debuffs) == 2
    assert ally.brewer_modifier == 1
    assert foe.brewer_modifier == -1

    # On roll=0, ally with +1 still cannot move
    engine.current_faction = Faction.PLAYER
    assert [a for a in engine.get_legal_actions(0, 4) if a.piece_idx == 0] == []

    # On roll=1, ally moves 1 + 1 = 2 steps and clears modifier to 0
    ally_move = ActionData(action_type="MOVE", piece_idx=0, steps=2)
    assert ally_move in engine.get_legal_actions(1, 3)
    engine.apply_action(ally_move)
    assert ally.brewer_modifier == 0

    # On ENEMY turn with roll=1, foe effective steps = 0 (illegal), retains -1 after turn switch
    engine.current_faction = Faction.ENEMY
    assert [a for a in engine.get_legal_actions(1, 3) if a.piece_idx == 0] == []
    engine.resolve_no_action()
    assert foe.brewer_modifier == -1

    # When foe moves with roll=4 (effective steps 3 onto free tile 9), brewer_modifier clears to 0
    engine.current_faction = Faction.ENEMY
    foe_move = ActionData(action_type="MOVE", piece_idx=0, steps=3)
    assert foe_move in engine.get_legal_actions(4, 0)
    engine.apply_action(foe_move)
    assert foe.brewer_modifier == 0
