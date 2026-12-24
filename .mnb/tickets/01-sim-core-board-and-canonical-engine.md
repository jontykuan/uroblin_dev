# 01: Sim Core Board & Canonical Engine

**What to build:** Refactor `sim/ur_simulation.py` to enforce canonical `STANDARDS.md` identifiers, 20-cell U-path with `(row, col)` coordinates, `ROSETTE` extra turn & universal invulnerability, capture, `TurnEvent` return stream, zero-action auto-pass, full `MatchSnapshot` JSON serialization, and Final Boss (King) 8-in-staging / 7-on-board cap. Fix broken `get_legal_actions`.
**Blocked by:** None (frontier)
**Target files:** `sim/ur_simulation.py`, `sim/tests/test_core_engine.py`
**Type / Schema boundary:**
- `Faction(str, Enum)`: `PLAYER = "PLAYER"`, `ENEMY = "ENEMY"`
- `PieceClass(str, Enum)`: `UNCLASSED`, `MASON`, `WARRIOR`, `PRIEST`, `SCHOLAR`, `FARMER`, `BREWER`, `SCRIBE`, `DIVINER`
- `PieceData`: `{piece_idx: int, roster_id: str, faction: Faction, piece_class: PieceClass, position: int, mason_walls_placed: int, brewer_modifier: int}`
- `ActionData`: `{action_type: str, piece_idx: int, steps: int, target_tile_id: int, use_farmer_seeds: int, use_scribe_scroll: bool, place_mason_wall: bool}`
- `UrEngine.roll_dice(rng_override: list[int] | None = None) -> tuple[int, int]` (runs Phase 0 normal-turn start ticks if `not is_extra_turn`, then rolls 4 binary dice)
- `UrEngine.apply_action(action: ActionData, rng_die: int | None = None) -> list[dict]` (returns ordered `TurnEvent` dicts)
- `UrEngine.resolve_no_action() -> list[dict]`
- `MatchSnapshot` JSON wire format (string enum values, string tile keys `"0".."19"`, int counters): `{schema_version: "1.0", boss_id: str, turn_number: int, current_faction: str, is_extra_turn: bool, last_roll: int, zeros_count: int, scholar_reroll_used: bool, is_king_boss: bool, max_on_board: int, pieces: dict[str, list[dict]], in_match_roster: list[str], walls: dict[str, list[dict]], fake_rosettes: dict[str, list[str]], faction_seeds: dict[str, int], faction_scrolls: dict[str, int | None], scores: dict[str, int], captured_this_match: list[str], enemy_captured_total: int, is_game_over: bool}`
**Size budget:** Cohesive slice (<= 220 LOC / 2 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `PLAYER` piece 0 at `position = -1` and `roll = 4`, When `get_legal_actions(4, 0)` runs, Then result contains `ActionData(action_type="MOVE", piece_idx=0, steps=4)` landing on `tile_id = 0` (`ROSETTE`) and `apply_action` returns events containing `"MOVE"` and `"EXTRA_TURN"`, keeping `current_faction == Faction.PLAYER` and `is_extra_turn == True`.
- [ ] Given `ENEMY` piece on `tile_id = 7` (`ROSETTE`) and `PLAYER` piece at path index `4` (`tile_id = 4`) with `roll = 3`, When `get_legal_actions(3, 1)` runs, Then moving onto `tile_id = 7` is absent from legal actions.
- [ ] Given `PLAYER` piece at path index `12` (`tile_id = 12`) and `roll = 3` (overshoot `15 > 14`), When `get_legal_actions(3, 1)` runs for only that piece, Then result equals `[]` and `resolve_no_action()` flips `current_faction` to `Faction.ENEMY`, sets `is_extra_turn = False`, and increments `turn_number` by `1`.
- [ ] Given `ENEMY` King boss (`is_king_boss = True`, `max_on_board = 7`) with 8 distinct class pieces where 7 are on-board (`0..13`) and piece 7 is at `-1`, When `get_legal_actions(2, 2)` runs, Then piece 7 has 0 legal entry actions; after 1 on-board piece finishes (`14`), piece 7 can enter and King wins at `scores["ENEMY"] == 7`.
- [ ] Given any mid-match `UrEngine` state, When `json.loads(json.dumps(engine.to_snapshot()))` -> `UrEngine.from_snapshot(...)` runs, Then `deep_equals(restored.to_snapshot(), engine.to_snapshot())` is `True`.

## Deterministic Verification
- Unit test path: `sim/tests/test_core_engine.py`
- Mutation target: `sim/ur_simulation.py`
- Mutants to kill:
  - Flipping finish overshoot check `target_pos > 14` to `target_pos >= 14` must fail exact-finish test.
  - Removing `ROSETTE` invulnerability check on `tile_id = 7` must fail capture-immunity test.
  - Changing King concurrent on-board cap from `7` to `8` must fail Boss cap test.
