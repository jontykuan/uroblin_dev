# 05b: Godot 8 Royal Classes & Full Python Parity Suite

**What to build:** Complete all 8 Royal class state machines (`MASON`, `WARRIOR`, `PRIEST`, `SCHOLAR`, `FARMER`, `BREWER`, `SCRIBE`, `DIVINER`) inside `game/src/logic/UrEngine.gd` (strictly `RefCounted`), sync `sim/exports/parity_fixtures.json` to `game/tests/fixtures/parity_fixtures.json`, and verify 100% 1:1 behavioral and `TurnEvent` parity against Python via `game/tests/test_ur_engine_parity.gd`.
**Blocked by:** `05-godot-logic-engine-and-parity`
**Target files:** `game/src/logic/UrEngine.gd`, `game/tests/fixtures/parity_fixtures.json`, `game/tests/test_ur_engine_parity.gd`
**Type / Schema boundary:**
- Consumes `res://tests/fixtures/parity_fixtures.json` (synced from `sim/exports/parity_fixtures.json`; Godot never reads outside `res://`)
- All 5 `ActionData.action_type` values supported: `"MOVE"`, `"WARRIOR_SNIPE"`, `"SCRIBE_STORE"`, `"SCHOLAR_REROLL"`, `"DIVINER_RETREAT"`
**Size budget:** Cohesive slice (<= 240 LOC / 3 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given all `>= 14` fixtures in `res://tests/fixtures/parity_fixtures.json`, When `godot --headless --path game -s res://tests/run_tests.gd` executes `test_ur_engine_parity.gd`, Then 100% of fixtures match both `expected_snapshot` (`deep_equals`) and `expected_event_types` (`deep_equals`).
- [ ] Given `SCHOLAR` on `ROSETTE` with `roll = 0, zeros_count = 4` and on-board `DIVINER`, When `get_legal_actions(0, 4)` runs, Then both `"SCHOLAR_REROLL"` and `"DIVINER_RETREAT"` are returned; applying `"SCHOLAR_REROLL"` with `rng_die = 1` sets `last_roll == 1` and `scholar_reroll_used == true`.

## Deterministic Verification
- Unit test path: `game/tests/test_ur_engine_parity.gd` (invoked by `game/tests/run_tests.gd`)
- Mutation target: `game/src/logic/UrEngine.gd`
- Mutants to kill:
  - Flipping `ROSETTE` invulnerability, `BREWER` `-1` persistence, or `DIVINER` ascending retreat order in `UrEngine.gd` must turn parity fixture suite red.
  - Allowing `WARRIOR_SNIPE` to consume `FARMER` seeds must fail parity fixture suite.
