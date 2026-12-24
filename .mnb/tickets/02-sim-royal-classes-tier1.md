# 02: Sim Royal Classes Tier 1 (MASON, WARRIOR, PRIEST, BREWER)

**What to build:** Implement exact `STANDARDS.md` combat, terrain, and deathrattle state machines in `sim/ur_simulation.py` for `MASON`, `WARRIOR`, `PRIEST`, and `BREWER` with strict faction symmetry and `TurnEvent` emission.
**Blocked by:** `01-sim-core-board-and-canonical-engine`
**Target files:** `sim/ur_simulation.py`, `sim/tests/test_classes_combat.py`
**Type / Schema boundary:**
- `WallToken`: `{owner_faction: str, owner_piece_idx: int, lifetime: int}` (max 2 per `MASON` piece; forbidden from `position == -1` or onto tile with existing `WALL`; ticks `-1` at owner's normal turn start, NOT extra turns)
- `FakeRosette`: stored per tile as `list[str]` of owner faction names (max 1 per faction per tile; opposing factions coexist)
- `ActionData.action_type` adds `"WARRIOR_SNIPE"` (does NOT clear `brewer_modifier`; counts as capture for `PRIEST`, `captured_this_match`, `enemy_captured_total`)
**Size budget:** Cohesive slice (<= 220 LOC / 2 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `PLAYER` `MASON` (piece 0, `mason_walls_placed = 0`) on `tile_id = 7` (`ROSETTE`), When `apply_action` moves with `place_mason_wall = True`, Then `tile_id = 7` holds `WallToken("PLAYER", 0, lifetime=2)` and `piece[0].mason_walls_placed == 1`; when `ENEMY` (or another `PLAYER` piece) traverses `tile_id = 7`, it stops on `tile_id = 7`, wall is destroyed, ONLY `piece[0].mason_walls_placed` decrements to `0`, and `ROSETTE` extra turn triggers. Given `MASON` at `position = -1`, `place_mason_wall = True` is absent from legal actions.
- [ ] Given `PLAYER` has 2 `MASON` pieces (piece 0 placed 1 wall, piece 1 placed 1 wall), When 1 extra turn occurs for `PLAYER`, Then wall `lifetime` stays `2`; after 2 normal `PLAYER` turn starts, piece 0's wall expires and ONLY `piece[0].mason_walls_placed == 0` while `piece[1].mason_walls_placed == 1`.
- [ ] Given `PLAYER` `WARRIOR` (`brewer_modifier = -1`) on `tile_id = 7` `(1,3)`, `ENEMY` `PRIEST` on `tile_id = 9` `(1,5)` (Manhattan = 2), and `ENEMY` piece B on `tile_id = 0` `(0,0)` (`ROSETTE`, Manhattan = 4), When `get_legal_actions(2, 2)` runs with `faction_seeds["PLAYER"] = 2`, Then `"WARRIOR_SNIPE"` targets `tile_id = 9` with `use_farmer_seeds = 0` ONLY (zero snipe actions for `tile_id = 0` or distance `2 + seeds`). Executing that snipe spawns `FAKE_ROSETTE` for `ENEMY` at `tile_id = 9`, appends `"PRIEST"` to `captured_this_match`, increments `enemy_captured_total` by `1`, and keeps `WARRIOR.brewer_modifier == -1`.
- [ ] Given `PLAYER` `PRIEST` captured on `tile_id = 5`, Then `fake_rosettes["5"] == ["PLAYER"]`. When `ENEMY` steps onto `tile_id = 5`, `fake_rosettes["5"]` remains `["PLAYER"]` and `ENEMY` gets no extra turn; when `PLAYER` steps onto `tile_id = 5`, `fake_rosettes["5"]` becomes `[]` and `PLAYER` gets extra turn. Duplicate `PLAYER` `PRIEST` death keeps length `1`; `ENEMY` `PRIEST` death yields `["PLAYER", "ENEMY"]`.
- [ ] Given `PLAYER` `BREWER` moves from path index `4` to `8` jumping over `PLAYER` piece A at `5` and `ENEMY` piece B at `6`, Then both A and B get `brewer_modifier = -1`. On next turn with `roll = 1`, piece A has effective steps `0` (illegal) and retains `brewer_modifier = -1` after turn switch; `brewer_modifier` clears to `0` only after A completes a move or is captured.

## Deterministic Verification
- Unit test path: `sim/tests/test_classes_combat.py`
- Mutation target: `sim/ur_simulation.py`
- Mutants to kill:
  - Allowing `WARRIOR` snipe on `ROSETTE` or with `use_farmer_seeds > 0` or clearing `WARRIOR.brewer_modifier` must turn tests red.
  - Decrementing wall lifetime on extra turns or decrementing all `MASON` pieces instead of `owner_piece_idx` must turn tests red.
  - Clearing `brewer_modifier` on turn switch without moving must turn persistence test red.
  - Blocking opponent from stepping on `FAKE_ROSETTE` must turn `PRIEST` test red.
