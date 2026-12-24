# 04: Sim MCP Server, AiWeights Exporter & Parity Fixtures

**What to build:** Expose `sim/mcp_server.py` for offline MUSE class-vs-class self-play (supporting all `ActionData` types including `SCHOLAR_REROLL`), create `sim/export_weights.py` emitting schema-validated `AiWeights` JSON and deterministic cross-runtime parity fixtures (and syncing copies into `game/`), and align `sim/train_rf.py` to canonical `UrEngine`.
**Blocked by:** `03-sim-royal-classes-tier2`
**Target files:** `sim/mcp_server.py`, `sim/export_weights.py`, `sim/train_rf.py`, `sim/exports/default_weights.json`, `sim/exports/parity_fixtures.json`, `sim/tests/test_mcp_and_weights.py`
**Type / Schema boundary:**
- MCP Tools: `new_match(p0_classes, p1_classes, seed, is_king_boss=False)`, `roll_dice(match_id)`, `get_legal_actions(match_id)`, `apply_action(match_id, action_idx)`, `resolve_no_action(match_id)`, `get_snapshot(match_id)`
- `AiWeights` JSON schema: `{schema_version: "1.0", difficulty: str, noise: float, global_weights: dict[str, float], class_weights: dict[str, dict[str, float]]}` with exact 14 `global_weights` keys (`capture_special`, `capture_unclassed`, `land_rosette`, `land_fake_rosette`, `finish_piece`, `advance_progress`, `enter_board`, `place_wall`, `warrior_snipe`, `scribe_store`, `use_seed_cost`, `brewer_hit_enemy`, `brewer_hit_ally`, `scholar_reroll`) and all 9 canonical `PieceClass` keys in `class_weights`
- `parity_fixtures.json`: list of `{name: str, initial_snapshot: dict, roll: int, zeros_count: int, rng_die: int | None, action: dict | None, expected_snapshot: dict, expected_event_types: list[str]}` (`action=None` tests `resolve_no_action`)
**Size budget:** Cohesive slice (<= 240 LOC / 6 files incl. 2 generated JSON artifacts)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `new_match(p0_classes=["MASON"], p1_classes=["WARRIOR"], seed=42)`, When 10 turns execute (calling `apply_action(match_id, 0)` when `legal_actions` is non-empty, else `resolve_no_action(match_id)`), Then every call succeeds with valid `MatchSnapshot`, and a second run with `seed=42` produces `deep_equals` final snapshots.
- [ ] Given invalid `match_id = "missing"` or out-of-range `action_idx = 999`, When `apply_action` runs, Then return value `deep_equals {"error": "INVALID_MATCH_ID"}` / `{"error": "INVALID_ACTION_INDEX"}`.
- [ ] Given `export_weights.py` runs, Then `sim/exports/default_weights.json` validates against all 14 `global_weights` keys + 9 `class_weights` keys + `schema_version == "1.0"` + `0.0 <= noise <= 1.0`, and `sim/exports/parity_fixtures.json` contains `>= 14` deterministic cases covering all 9 classes, `SCHOLAR_REROLL`, `DIVINER_RETREAT`, `WALL` collision, `FAKE_ROSETTE` coexistence, `SCRIBE`+`FARMER`+`BREWER` stacking, `resolve_no_action`, and King 7-cap.

## Deterministic Verification
- Unit test path: `sim/tests/test_mcp_and_weights.py`
- Mutation target: `sim/mcp_server.py`, `sim/export_weights.py`
- Mutants to kill:
  - Accepting `action_idx >= len(legal_actions)` without returning `"INVALID_ACTION_INDEX"` must turn tests red.
  - Omitting any of the 14 `global_weights` keys or 9 `class_weights` keys from `AiWeights` export must fail schema validation test.
