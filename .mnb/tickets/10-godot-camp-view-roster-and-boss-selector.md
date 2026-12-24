# 10: CampView Roster Lineup & Boss Selector

**What to build:** Implement whitebox `CampView.gd` allowing the player to inspect permanent `CampaignManager.roster`, toggle up to 7 goblins (with live `UNCLASSED` auto-fill preview via `CampaignManager.build_match_roster`), select any of the 8 Royal class bosses or Final Boss `"KING"` (displaying per-boss `boss_corruption`), and launch a match via `UrEngine.reset()` + `CampaignManager.start_match()`.
**Blocked by:** `09-godot-main-app-bootstrap-and-save-gate`
**Target files:** `game/src/presentation/CampView.gd`, `game/tests/test_camp_view.gd`
**Type / Schema boundary:**
- `CampView.BOSS_IDS: Array[String]` = `["MASON", "WARRIOR", "PRIEST", "SCHOLAR", "FARMER", "BREWER", "SCRIBE", "DIVINER", "KING"]`
- `CampView` signal: `match_started(engine: UrEngine, boss_id: String)`
- `CampView.bind_campaign(p_campaign: CampaignManager) -> void`
- `CampView.toggle_roster_id(roster_id: String) -> Dictionary` returning `{selected_ids: Array[String], preview_classes: Array[String], error: String}` (rejects 8th selection with `error == "TOO_MANY_SELECTED"` without mutating `selected_ids`)
- `CampView.select_boss(boss_id: String) -> bool` (returns `false` if `boss_id` not in `BOSS_IDS`)
- `CampView.get_boss_corruption(boss_id: String) -> int`
- `CampView.launch_match() -> Dictionary` returning `{ok: bool, error: String, engine: UrEngine|null}` (builds roster, calls `engine.reset(...)` with `is_king_boss = (boss_id == "KING")`, calls `campaign.start_match(boss_id, selected_ids, MatchSnapshot.to_dict(engine))`, emits `match_started`)
**Size budget:** Cohesive slice (<= 210 LOC / 2 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `CampaignManager` has 2 goblins (`"g1": MASON`, `"g2": WARRIOR`) and `boss_corruption["MASON"] = 9`, When `CampView.bind_campaign(cm)` and `toggle_roster_id("g1")` run, Then `preview_classes` `deep_equals ["MASON", "UNCLASSED", "UNCLASSED", "UNCLASSED", "UNCLASSED", "UNCLASSED", "UNCLASSED"]` and `get_boss_corruption("MASON") == 9`.
- [ ] Given 7 distinct `roster_id`s are already selected, When `toggle_roster_id("g8")` runs, Then `error == "TOO_MANY_SELECTED"` and `selected_ids.size() == 7`.
- [ ] Given `select_boss("KING")` and `selected_ids = ["g1"]`, When `launch_match()` runs, Then `ok == true`, `engine.is_king_boss == true`, `engine.pieces["ENEMY"].size() == 8`, `engine.pieces["PLAYER"][0].piece_class == "MASON"`, `cm.active_snapshot != null`, and `match_started` signal fires once.
- [ ] Given `select_boss("INVALID_BOSS")`, When called, Then return value equals `false`.

## Deterministic Verification
- Unit test path: `game/tests/test_camp_view.gd` (auto-discovered by `game/tests/run_tests.gd`)
- Mutation target: `game/src/presentation/CampView.gd`
- Mutants to kill:
  - Skipping `CampaignManager.start_match(...)` inside `launch_match()` must fail `cm.active_snapshot != null` assertion.
  - Setting `is_king_boss = false` when `boss_id == "KING"` must fail 8-piece enemy roster assertion.
