# 06: Godot Static Heuristic AiController

**What to build:** Implement pure `RefCounted` `game/src/logic/AiController.gd` that loads static `AiWeights` JSON from `res://data/ai_weights/default_weights.json` (synced from `sim/exports/default_weights.json`), validates all 14 `global_weights` + 9 `class_weights` keys, and scores all `UrEngine.get_legal_actions()` (including `SCHOLAR_REROLL`, `SCRIBE_STORE`, `WARRIOR_SNIPE`, `DIVINER_RETREAT`) with deterministic seeded `noise`.
**Blocked by:** `05b-godot-logic-classes-and-parity`
**Target files:** `game/src/logic/AiController.gd`, `game/data/ai_weights/default_weights.json`, `game/tests/test_ai_controller.gd`
**Type / Schema boundary:**
- `AiController.load_weights(res_path: String) -> Error` (returns `ERR_INVALID_DATA` if `schema_version != "1.0"`, `noise` outside `[0.0, 1.0]`, or any of 14 `global_weights` / 9 `class_weights` keys missing)
- `AiController.choose_action(engine: UrEngine, legal_actions: Array[ActionData], rng: RandomNumberGenerator) -> ActionData` (returns `null` iff `legal_actions.is_empty()`)
**Size budget:** Cohesive slice (<= 180 LOC / 3 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `res://data/ai_weights/default_weights.json` with `noise = 0.0`, `capture_special = 10.0`, `advance_progress = 1.0`, and a `UrEngine` state where `PLAYER` piece 0 at path index `4` (`tile_id = 4`) can capture `ENEMY` `WARRIOR` at `tile_id = 6` (`ActionData(MOVE, piece_idx=0, steps=2)`) while `PLAYER` piece 1 at `-1` can advance to `tile_id = 2` (`ActionData(MOVE, piece_idx=1, steps=2)`), When `choose_action` runs twice with seeds `11` and `99`, Then both calls return `piece_idx == 0`.
- [ ] Given `legal_actions = []`, When `choose_action` runs, Then return value equals `null`.
- [ ] Given a malformed weights JSON missing `"MASON"` in `class_weights` or missing `"capture_special"` in `global_weights`, When `load_weights` runs, Then return value equals `ERR_INVALID_DATA` and no crash occurs.

## Deterministic Verification
- Unit test path: `game/tests/test_ai_controller.gd` (invoked by `game/tests/run_tests.gd`)
- Mutation target: `game/src/logic/AiController.gd`
- Mutants to kill:
  - Ignoring `noise = 0.0` and selecting randomly must fail deterministic selection test.
  - Accepting JSON missing `"capture_special"` or `"MASON"` must fail `ERR_INVALID_DATA` test.
