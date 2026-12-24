# 08: Godot MVP 2D BoardView & Hierarchical Action UI

**What to build:** Implement minimal headless-testable Layer 3 Presentation (`BoardView.gd`, `PieceNode.gd`, `AnimationController.gd`) rendering the 20-cell U-board, hierarchical click-to-`ActionData` input (supporting piece actions plus faction actions `SCHOLAR_REROLL` / `SCRIBE_STORE` / `DIVINER_RETREAT` strictly filtered by `UrEngine.get_legal_actions()`), `AiController` opponent turns, per-turn `CampaignManager.commit_turn_snapshot` wiring, and `AnimationController.play_turn_events` / `show_victory_cg` hooks.
**Blocked by:** `06-godot-heuristic-ai-controller`, `07-godot-campaign-manager-and-anti-sl`
**Target files:** `game/src/presentation/BoardView.gd`, `game/src/presentation/PieceNode.gd`, `game/src/presentation/AnimationController.gd`, `game/tests/test_board_view_contract.gd`
**Type / Schema boundary:**
- `BoardView` signals: `action_submitted(action: ActionData)`, `match_settled(result: Dictionary)`
- `BoardView.get_selectable_pieces() -> Array[int]` (unique `piece_idx >= 0` from `UrEngine.get_legal_actions`)
- `BoardView.get_faction_actions() -> Array[ActionData]` (actions with `piece_idx == -1`: `SCHOLAR_REROLL`, `SCRIBE_STORE`, `DIVINER_RETREAT`)
- `BoardView.get_actions_for_piece(piece_idx: int) -> Array[ActionData]`
- `BoardView.submit_action(action: ActionData) -> void` (calls `UrEngine.apply_action`, feeds returned `TurnEvent` array to `AnimationController.play_turn_events`, commits snapshot via `CampaignManager.commit_turn_snapshot`)
- `AnimationController.play_turn_events(events: Array[Dictionary]) -> void` / `AnimationController.show_victory_cg(cg_tier: String) -> void` (records `last_cg_tier: String` & `played_events: Array[Dictionary]` for deterministic headless assertion)
**Size budget:** Cohesive slice (<= 240 LOC / 4 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `UrEngine` has legal actions for `piece_idx in [0, 5]` plus `SCRIBE_STORE` (`piece_idx = -1`), When `BoardView.get_selectable_pieces()` and `get_faction_actions()` run, Then they `deep_equals [0, 5]` and `[SCRIBE_STORE]`.
- [ ] Given player submits `piece_idx = 5` `MASON` action via `BoardView.submit_action(act)`, Then `UrEngine.apply_action` runs once, `AnimationController.played_events` equals the returned `TurnEvent` list, and `CampaignManager.commit_turn_snapshot` is invoked once.
- [ ] Given `ENEMY` turn begins, When `BoardView.execute_ai_turn()` runs, Then `AiController.choose_action` is invoked once, `UrEngine.apply_action` runs once, `AnimationController.play_turn_events` runs once, and `CampaignManager.commit_turn_snapshot` runs once.
- [ ] Given `PLAYER` wins with `enemy_finished = 1` (`7 - 1 = 6`), When match settles, Then `match_settled` emits `cg_tier == "6..7"` and `AnimationController.last_cg_tier == "6..7"`.

## Deterministic Verification
- Unit test path: `game/tests/test_board_view_contract.gd` (invoked by `game/tests/run_tests.gd`)
- Mutation target: `game/src/presentation/BoardView.gd`
- Mutants to kill:
  - Skipping `CampaignManager.commit_turn_snapshot` after a player or AI turn must fail turn-commit count assertion.
  - Returning an illegal `piece_idx` in `get_selectable_pieces()` or dropping `piece_idx == -1` faction actions must fail filter assertions.
