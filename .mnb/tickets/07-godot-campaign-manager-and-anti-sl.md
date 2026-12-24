# 07: Godot CampaignManager, Meta Rules & Anti-SL Persistence

**What to build:** Implement `game/src/meta/CampaignManager.gd` managing permanent goblin roster (`roster_id` + `PieceClass`), 7-slot deployment (auto-filling `UNCLASSED`), uncapped `captured_this_match` victory settlement, defeat permadeath, per-boss Corruption formula, 3-tier Victory CG bucket mapping, per-turn `MatchSnapshot` anti-SL lock, and atomic `save.json` + `save.bak` rotation.
**Blocked by:** `05b-godot-logic-classes-and-parity`
**Target files:** `game/src/meta/CampaignManager.gd`, `game/tests/test_campaign_manager.gd`
**Type / Schema boundary:**
- `CampaignManager.build_match_roster(selected_ids: Array[String]) -> Dictionary` returning `{ok: bool, error: String, pieces: Array[PieceData]}` (`error` in `{"", "TOO_MANY_SELECTED", "DUPLICATE_ID", "UNKNOWN_ID"}`; on `ok == true`, `pieces.size() == 7`, remainder auto-filled with `UNCLASSED` and `roster_id = ""`)
- `CampaignManager.start_match(boss_id: String, selected_ids: Array[String], initial_snapshot: Dictionary) -> Error` (binds `in_match_roster` and writes initial `MatchSnapshot`)
- `CampaignManager.commit_turn_snapshot(snapshot: Dictionary) -> Error`
- `CampaignManager.settle_match(boss_id: String, winner: String, enemy_finished: int, enemy_captured_total: int, captured_classes: Array[String]) -> Dictionary` returning `{boss_id: String, corruption_delta: int, boss_corruption_total: int, cg_tier: String, added_goblins: int, lost_goblins: int}` (`cg_tier == "NONE"` on defeat; `"1..2"`, `"3..5"`, or `"6..7"` on victory)
- `CampaignManager.load_save() -> Dictionary` returning `{status: "OK"|"RECOVERED_FROM_BAK"|"CORRUPT_BOTH", resume_snapshot: Dictionary|null}`
**Size budget:** Cohesive slice (<= 230 LOC / 2 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given permanent roster has 2 `MASON` goblins (`"g1"`, `"g2"`), When `build_match_roster(["g1", "g2"])` runs, Then `ok == true` and `pieces.size() == 7` (2 `MASON` with `roster_id` `"g1"`, `"g2"` + 5 `UNCLASSED`). Given `["g1", "g1"]` or `["missing"]` or 8 IDs, `ok == false` with `"DUPLICATE_ID"` / `"UNKNOWN_ID"` / `"TOO_MANY_SELECTED"`.
- [ ] Given `start_match("MASON", ["g1", "g2"], snap)` and `PLAYER` wins with `enemy_finished = 2`, `enemy_captured_total = 4`, `captured_classes = ["WARRIOR", "WARRIOR", "PRIEST"]`, When `settle_match` runs, Then `corruption_delta == 9`, `boss_corruption_total == 9` (persisted under `"MASON"`), `cg_tier == "3..5"`, `added_goblins == 3`, `lost_goblins == 0`, and active `MatchSnapshot` is cleared (`resume_snapshot == null`).
- [ ] Given `start_match("WARRIOR", ["g1", "g2"], snap)` and `ENEMY` wins with `captured_classes = ["WARRIOR"]`, When `settle_match` runs, Then `lost_goblins == 2`, `added_goblins == 0`, `corruption_delta == 0`, `cg_tier == "NONE"`, `"g1"` and `"g2"` are permanently removed from roster, and active `MatchSnapshot` is cleared.
- [ ] Given `commit_turn_snapshot(snap)` was called without `settle_match`, When `load_save()` runs after reload, Then `status == "OK"` and `resume_snapshot` `deep_equals` `snap`.
- [ ] Given `save.json` contains `"{"` while `save.bak` is valid, When `load_save()` runs, Then `status == "RECOVERED_FROM_BAK"`. Given BOTH `save.json` and `save.bak` contain `"{"`, When `load_save()` runs, Then `status == "CORRUPT_BOTH"` and both files remain unmodified on disk.

## Deterministic Verification
- Unit test path: `game/tests/test_campaign_manager.gd` (invoked by `game/tests/run_tests.gd`)
- Mutation target: `game/src/meta/CampaignManager.gd`
- Mutants to kill:
  - Changing Corruption formula to `(7 - enemy_finished)` without `+ enemy_captured_total` must fail settlement test.
  - Silently overwriting corrupt `save.json` on `CORRUPT_BOTH` must fail non-destructive error test.
  - Retaining captured goblins or leaving `resume_snapshot` non-null on defeat must fail permadeath test.
