# 11: Whitebox 2D Board Rendering & Hierarchical MatchHud

**What to build:** Add whitebox 2D rendering (`_draw()`) to `BoardView.gd` and `PieceNode.gd` (20-cell U-board, `ROSETTE`/`WALL`/`FAKE_ROSETTE` markers, selectable highlights, click hit-testing) and build `MatchHud.gd` driving the full playable turn loop: dice roll, faction skill buttons (`SCHOLAR_REROLL`/`SCRIBE_STORE`/`DIVINER_RETREAT`), hierarchical piece→sub-action selection, zero-action auto-pass, and Enemy AI turn stepping.
**Blocked by:** `09-godot-main-app-bootstrap-and-save-gate` (parallel with `10`)
**Target files:** `game/src/presentation/BoardView.gd`, `game/src/presentation/PieceNode.gd`, `game/src/presentation/MatchHud.gd`, `game/tests/test_match_hud_flow.gd`
**Type / Schema boundary:**
- `BoardView.tile_at_local_pos(local_pos: Vector2) -> int` (returns `tile_id in 0..19` or `-1` outside board)
- `BoardView.piece_idx_at_local_pos(local_pos: Vector2, faction: String = "PLAYER") -> int` (returns `piece_idx` or `-1`)
- `BoardView.set_highlighted_pieces(indices: Array[int]) -> void`
- `MatchHud.bind(p_board_view: BoardView) -> void`
- `MatchHud.roll_for_current_turn(rng_override: Array = []) -> Dictionary` returning `{roll: int, zeros_count: int, auto_passed: bool, selectable_pieces: Array[int], faction_actions: Array[ActionData]}` (if `PLAYER` has 0 legal actions, calls `engine.resolve_no_action()` + `play_turn_events` + `commit_turn_snapshot` and sets `auto_passed = true`)
- `MatchHud.select_piece(piece_idx: int) -> Array[ActionData]` (returns `[]` if `piece_idx` not selectable; otherwise caches & returns `board_view.get_actions_for_piece(piece_idx)`)
- `MatchHud.confirm_action(action: ActionData) -> void` (delegates exclusively to `board_view.submit_action(action)`)
- `MatchHud.step_ai_turn(rng_override: Array = []) -> int` (rolls if needed and executes `board_view.execute_ai_turn()` until `current_faction == "PLAYER"` or `is_game_over` or safety cap `16` actions; returns executed step count)
**Size budget:** Cohesive slice (<= 240 LOC / 4 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `BoardView` with `cell_size = 64.0`, When `tile_at_local_pos(Vector2(3.5 * 64.0, 1.5 * 64.0))` runs, Then return value equals `7` (`TILE_COORDS[7] == Vector2i(1, 3)`), and `tile_at_local_pos(Vector2(4.5 * 64.0, 0.5 * 64.0))` (gap cell) equals `-1`.
- [ ] Given `PLAYER` turn with piece 0 at `-1` and `rng_override = [1, 1, 1, 1]` (`roll = 4`), When `MatchHud.roll_for_current_turn([1, 1, 1, 1])` runs, Then `auto_passed == false`, `selectable_pieces` contains `0`, `MatchHud.select_piece(0)` returns `>= 1` `ActionData` with `piece_idx == 0`, and `confirm_action(actions[0])` advances piece 0 to `position = 3` (`ROSETTE`) and commits snapshot once.
- [ ] Given `PLAYER` turn with `roll = 0` (`rng_override = [0, 0, 0, 0]`) and zero legal actions (no `SCHOLAR` on `ROSETTE`, no on-board `DIVINER`), When `MatchHud.roll_for_current_turn([0, 0, 0, 0])` runs, Then `auto_passed == true`, `engine.current_faction == "ENEMY"`, and `CampaignManager.active_snapshot` is updated.
- [ ] Given `ENEMY` turn begins, When `MatchHud.step_ai_turn([1, 0, 0, 0])` runs, Then return step count `>= 1` and `engine.current_faction == "PLAYER"` (or `engine.is_game_over == true`).

## Deterministic Verification
- Unit test path: `game/tests/test_match_hud_flow.gd` (auto-discovered by `game/tests/run_tests.gd`)
- Mutation target: `game/src/presentation/MatchHud.gd`, `game/src/presentation/BoardView.gd`
- Mutants to kill:
  - Skipping `resolve_no_action()` or snapshot commit on `auto_passed == true` must fail zero-action auto-pass test.
  - Returning actions for a non-selectable `piece_idx` in `select_piece()` must fail filter assertion.
  - Returning wrong `tile_id` for `(row=1, col=3)` must fail hit-test assertion.
