# 13: Sim Post-State Evaluator, Expectiminimax & AiWeights v1.1

**What to build:** Implement `sim/ai_evaluator.py` with exact frozen formulas for the 14 `global_weights` action features, 6 post-state `state_weights` features, and 1-ply / 2-ply Expectiminimax over exact 4-binary-dice probabilities (`[1/16, 4/16, 6/16, 4/16, 1/16]`). Upgrade `sim/export_weights.py` and `sim/tests/test_mcp_and_weights.py` to `AiWeights` v1.1 (`sync_game=False` default during Ticket 13 so Godot v1.0 tests remain green until Ticket 16), and emit `sim/exports/ai_eval_fixtures.json`.
**Blocked by:** `04-sim-mcp-and-ai-weights-contract` (current frontier)
**Target files:** `sim/ai_evaluator.py`, `sim/export_weights.py`, `sim/exports/default_weights.json`, `sim/exports/ai_eval_fixtures.json`, `sim/tests/test_ai_evaluator.py`, `sim/tests/test_mcp_and_weights.py`
**Type / Schema boundary:**
- `DICE_PROBS = (1/16, 4/16, 6/16, 4/16, 1/16)`, `TERMINAL_WIN_SCORE = 1000.0`
- `STATE_WEIGHT_KEYS = ("threatened_prob", "rosette_control", "race_progress_diff", "resource_bank", "wall_intercept", "attack_pressure")`
- `AiWeights` v1.1: `{schema_version: "1.1", difficulty: str, search_depth: int (1|2), noise: float (0.0..1.0), global_weights: dict[str, float] (14), state_weights: dict[str, float] (6), class_weights: dict[str, {priority: float, rosette_bonus: float}] (9)}`
- **Frozen `state_features(s', root_faction, class_weights)` formulas** (`opp = opponent_of(root_faction)`):
  - Helper `capture_prob(s', atk, dfd)`: sum over each on-board `dfd` piece `d` NOT on `ROSETTE` and each `atk` piece `a` (`-1 <= a.position < 14`): if `tile_d` lies on `atk`'s path at `1 <= dist <= 4` ahead of `a.position`, add `DICE_PROBS[dist]`; if `a` is `WARRIOR` on `ROSETTE` and `1 <= manhattan(tile_a, tile_d) <= 4`, add `DICE_PROBS[md]`.
  - `threatened_prob = capture_prob(s', opp, root_faction)`
  - `attack_pressure = capture_prob(s', root_faction, opp)`
  - `rosette_control = sum(class_weights[p.cls].rosette_bonus for p in on_rosette(root)) - sum(class_weights[p.cls].rosette_bonus for p in on_rosette(opp))`
  - `race_progress_diff = (sum(p.position + 1 for p in pieces[root]) - sum(p.position + 1 for p in pieces[opp])) / 14.0`
  - `resource_bank = (seeds[root] + 0.5 * (scroll[root] or 0)) - (seeds[opp] + 0.5 * (scroll[opp] or 0))`
  - `wall_intercept = count(root walls 1..4 path steps ahead of any on-board opp piece) - count(opp walls 1..4 path steps ahead of any on-board root piece)`
- **Frozen `action_features(engine, action)`**: mirrors existing `AiController.gd` 14 `GLOBAL_WEIGHT_KEYS` exactly (`FINISH_POS` omits `priority`; `DIVINER_RETREAT` yields all-zero action features).
- **Frozen `V(s', root)` & 1/2-ply Expectiminimax**:
  - `V(s', root) = +1000.0` if `s'.is_game_over` and `scores[root] >= 7`, `-1000.0` if opponent won, else `dot(state_weights, state_features(s', root))`.
  - `SCHOLAR_REROLL` at ply 1: `act_score + 0.5 * V(apply(rng_die=0)) + 0.5 * V(apply(rng_die=1))` (no recursive ply-2 expansion).
  - `search_depth == 1`: `act_score + V(clone_apply(a), root)`.
  - `search_depth == 2`: for non-reroll `a`, clone `s' = clone_apply(a)`; if `s'.is_game_over`, return `act_score + V(s', root)`; else `act_score + sum_{r=0..4} DICE_PROBS[r] * branch(s', r)` where `branch(s', r)` sets `last_roll=r, zeros_count=4-r`, calls `resolve_no_action()` if `get_legal_actions` is empty, otherwise takes `max` (if `s'.current_faction == root`, covering `ROSETTE` and `FAKE_ROSETTE` extra turns) or `min` over `V(clone_apply(b), root)` for each `b` (`SCHOLAR_REROLL` at ply 2 evaluated as `V(s', root)`).
  - Tie-breaking: strict `>` in `get_legal_actions()` iteration order.
- `extract_action_state_features(engine: UrEngine, action: ActionData, class_weights: dict) -> dict[str, float]` returns exact **20 keys** (`14 GLOBAL_WEIGHT_KEYS + 6 STATE_WEIGHT_KEYS`).
- `export_all(weights_out=None, fixtures_out=None, ai_eval_out=None, sync_game=False)` (backwards-compatible kwargs).
**Size budget:** Cohesive slice (<= 280 LOC net new logic / 6 files incl. 2 generated JSONs)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `AiWeights` v1.1 with `search_depth = 2`, `noise = 0.0`, `threatened_prob = -8.0`, and a board where moving piece 0 onto tile `6` leaves it 2 steps ahead of an enemy on tile `4` (`P(2)=6/16`) while moving piece 1 lands on `ROSETTE` `0`, When `choose_action` runs, Then piece 1 is chosen over the exposed tile-`6` move.
- [ ] Given `search_depth = 2` and a move landing on `ROSETTE` `7` or `FAKE_ROSETTE` (leaving `cloned.current_faction == root_faction`), When Expectiminimax expands ply 2, Then it maximizes over `root_faction`'s next roll rather than minimizing.
- [ ] Given `validate_ai_weights` receives `schema_version = "1.0"`, missing `"threatened_prob"`, missing `class_weights["MASON"]["rosette_bonus"]`, or `search_depth = 3`, Then it raises `ValueError`.
- [ ] Given `export_all(sync_game=False)` runs, Then `sim/exports/default_weights.json` passes v1.1 validation, `sim/exports/ai_eval_fixtures.json` contains `>= 6` cases (`>= 3` at `search_depth = 1`, `>= 3` at `search_depth = 2`), `sim/tests/test_mcp_and_weights.py` passes, and `game/data/ai_weights/default_weights.json` is untouched.

## Deterministic Verification
- Unit test path: `sim/tests/test_ai_evaluator.py`, `sim/tests/test_mcp_and_weights.py`
- Mutation target: `sim/ai_evaluator.py`, `sim/export_weights.py`
- Mutants to kill:
  - Using uniform dice probabilities `0.2` instead of `DICE_PROBS` must fail Expectiminimax threat test.
  - Minimizing instead of maximizing when `cloned.current_faction == root_faction` must fail extra-turn Expectiminimax test.
  - Accepting `search_depth = 3` or missing `rosette_bonus` must fail `validate_ai_weights` test.
