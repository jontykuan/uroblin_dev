# 05: Godot Project Skeleton, Core Logic & Snapshot Contract

**What to build:** Initialize Godot 4 project (`game/project.godot`), headless test runner (`game/tests/run_tests.gd`), and Layer 1 pure `RefCounted` data/core engine (`PieceData.gd`, `ActionData.gd`, `MatchSnapshot.gd`, core `UrEngine.gd` supporting vanilla moves, `ROSETTE` rules, capture, `resolve_no_action`, `TurnEvent` output, King 7-on-board cap, and JSON snapshot round-trip with int normalization).
**Blocked by:** `04-sim-mcp-and-ai-weights-contract`
**Target files:** `game/project.godot`, `game/src/logic/PieceData.gd`, `game/src/logic/ActionData.gd`, `game/src/logic/MatchSnapshot.gd`, `game/src/logic/UrEngine.gd`, `game/tests/run_tests.gd`
**Type / Schema boundary:**
- All `game/src/logic/*.gd` inherit `RefCounted` (forbidden: `Node`, `Node2D`, `Control`, `SceneTree`, `meta/`, `presentation/`)
- `UrEngine.roll_dice(rng_override: Array = []) -> Dictionary` (`{roll: int, zeros_count: int}`)
- `UrEngine.get_legal_actions(roll: int, zeros_count: int) -> Array[ActionData]`
- `UrEngine.apply_action(action: ActionData, rng_die: int = -1) -> Array[Dictionary]` (ordered `TurnEvent` list)
- `UrEngine.resolve_no_action() -> Array[Dictionary]`
- `MatchSnapshot.to_dict(engine: UrEngine) -> Dictionary` / `MatchSnapshot.from_dict(data: Dictionary) -> UrEngine` (normalizes Godot JSON floats to `int`)
**Size budget:** Cohesive slice (<= 240 LOC core logic / 6 files incl. project config & runner)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `godot --headless --path game -s res://tests/run_tests.gd`, When static purity check scans `game/src/logic/*.gd`, Then count of `Node`, `Control`, `Node2D`, `SceneTree`, `meta/`, and `presentation/` references equals `0`.
- [ ] Given `UrEngine` core state with `PLAYER` piece 0 at `-1`, `roll = 4`, When `apply_action(MOVE piece 0, 4)` runs, Then returned `TurnEvent` types equal `["MOVE", "EXTRA_TURN"]`, `current_faction == "PLAYER"`, `is_extra_turn == true`, and `MatchSnapshot.from_dict(JSON.parse_string(JSON.stringify(MatchSnapshot.to_dict(engine))))` round-trips with `deep_equals == true`.
- [ ] Given `UrEngine` with 0 legal actions, When `resolve_no_action()` runs, Then `current_faction` flips, `is_extra_turn == false`, and `turn_number` increments by `1`.

## Deterministic Verification
- Unit test path: `game/tests/run_tests.gd`
- Mutation target: `game/src/logic/UrEngine.gd`, `game/src/logic/MatchSnapshot.gd`
- Mutants to kill:
  - Adding `extends Node` to any `game/src/logic/*.gd` must fail layer-purity test.
  - Omitting float-to-int normalization in `MatchSnapshot.from_dict` must fail JSON round-trip equality test.
