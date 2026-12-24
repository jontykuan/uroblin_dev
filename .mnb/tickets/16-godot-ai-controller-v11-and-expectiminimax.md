# 16: Godot AiController v1.1 & 2-Ply Expectiminimax Parity

**What to build:** Upgrade pure `RefCounted` `game/src/logic/AiController.gd` to `AiWeights` v1.1 implementing the exact frozen Ticket 13 formulas (`14 global_weights` + `6 state_weights` + `class_weights[cls].{priority, rosette_bonus}` + 1/2-ply Expectiminimax over `DICE_PROBS` via `MatchSnapshot` cloning), sync v1.1 `default_weights.json` and `ai_eval_fixtures.json` into `game/` (via `export_all(sync_game=True)`), and verify 100% Python↔Godot AI parity in headless Godot tests.
**Blocked by:** `13-sim-post-state-features-and-weights-v11`, `06-godot-heuristic-ai-controller` (parallel with `14`, `15`)
**Target files:** `game/src/logic/AiController.gd`, `game/data/ai_weights/default_weights.json`, `game/tests/fixtures/ai_eval_fixtures.json`, `game/tests/test_ai_controller.gd`
**Type / Schema boundary:**
- Pure `RefCounted` (zero `Node`/`Control`/`SceneTree`/`meta/`/`presentation/` imports)
- `AiController.STATE_KEYS`: `["threatened_prob", "rosette_control", "race_progress_diff", "resource_bank", "wall_intercept", "attack_pressure"]`
- `AiController.DICE_PROBS`: `[0.0625, 0.25, 0.375, 0.25, 0.0625]`
- `AiController.search_depth: int` (`1` or `2`; `load_weights` returns `ERR_INVALID_DATA` if `schema_version != "1.1"`, `search_depth` not in `{1, 2}`, or any of 14 `GLOBAL_KEYS` / 6 `STATE_KEYS` / 9 `CLASS_KEYS` or numeric `priority`/`rosette_bonus` missing)
- `AiController.choose_action(engine: UrEngine, legal_actions: Array[ActionData], rng: RandomNumberGenerator) -> ActionData` (follows exact Ticket 13 Expectiminimax, `SCHOLAR_REROLL` 0.5/0.5 average, `±1000.0` terminal value, and strict `>` tie-breaking)
**Size budget:** Cohesive slice (<= 260 LOC / 4 files incl. 2 synced JSONs)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given every fixture in `res://tests/fixtures/ai_eval_fixtures.json` (`>= 6` cases covering `search_depth = 1` and `search_depth = 2`), When `godot --headless --path game -s res://tests/run_tests.gd` executes `test_ai_controller.gd`, Then `AiController.choose_action(...)` matches `expected_action_dict` for 100% of fixtures.
- [ ] Given a weights JSON with `schema_version = "1.0"`, missing `"threatened_prob"`, missing `class_weights["MASON"]["rosette_bonus"]`, or `search_depth = 3`, When `load_weights` runs, Then return value equals `ERR_INVALID_DATA`.
- [ ] Given `search_depth = 2` on a mid-game board, When `choose_action` runs, Then the caller's `engine` state is NOT mutated (`MatchSnapshot.to_dict(engine)` before == after).

## Deterministic Verification
- Unit test path: `game/tests/test_ai_controller.gd` (auto-discovered by `game/tests/run_tests.gd`)
- Mutation target: `game/src/logic/AiController.gd`
- Mutants to kill:
  - Mutating caller's `engine` in-place during 2-ply lookahead must fail immutability assertion.
  - Using `search_depth = 1` when `weights["search_depth"] == 2` must fail 2-ply parity fixtures.
  - Accepting missing `state_weights` key or missing `rosette_bonus` must fail `ERR_INVALID_DATA` test.
