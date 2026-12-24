# 12: SettlementView Overlay & Whitebox TurnEvent Feedback

**What to build:** Implement `SettlementView.gd` wired to `BoardView.match_settled` (displaying Victory captures, `+ΔC` corruption, and 3-tier `cg_tier` placeholder `"1..2"`/`"3..5"`/`"6..7"`, or Defeat permadeath loss summary, with a Return-to-Camp signal routed through `MainApp.gd`) and enrich `AnimationController.gd` with deterministic whitebox `TurnEvent` log formatting.
**Blocked by:** `10-godot-camp-view-roster-and-boss-selector`, `11-godot-whitebox-board-and-match-hud`
**Target files:** `game/src/presentation/SettlementView.gd`, `game/src/presentation/AnimationController.gd`, `game/src/presentation/MainApp.gd`, `game/tests/test_settlement_flow.gd`
**Type / Schema boundary:**
- `SettlementView` signal: `return_to_camp_requested()`
- `SettlementView.present_result(result: Dictionary) -> Dictionary` returning formatted summary `{outcome: "VICTORY"|"DEFEAT", boss_id: String, corruption_delta: int, boss_corruption_total: int, cg_tier: String, added_goblins: int, lost_goblins: int}` (`outcome == "VICTORY"` iff `result["cg_tier"] != "NONE"`)
- `AnimationController.event_log: Array[String]` (human-readable lines appended by `play_turn_events`, capped at last `50` lines)
- `MainApp` wiring: `CampView.match_started` → `"MATCH"` (`BoardView.setup` + `MatchHud.bind`), `BoardView.match_settled` → `"SETTLEMENT"` (`SettlementView.present_result`), `SettlementView.return_to_camp_requested` → `"CAMP"` (re-binds `CampView` to refreshed `CampaignManager`)
**Size budget:** Cohesive slice (<= 210 LOC / 4 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `BoardView.match_settled` emits `{boss_id: "MASON", corruption_delta: 9, boss_corruption_total: 9, cg_tier: "3..5", added_goblins: 2, lost_goblins: 0}`, When `MainApp` handles it, Then `MainApp.current_screen == "SETTLEMENT"`, `SettlementView.last_summary["outcome"] == "VICTORY"`, and `SettlementView.last_summary["cg_tier"] == "3..5"`.
- [ ] Given `BoardView.match_settled` emits `{boss_id: "WARRIOR", corruption_delta: 0, boss_corruption_total: 0, cg_tier: "NONE", added_goblins: 0, lost_goblins: 3}`, When `SettlementView.present_result` runs, Then `outcome == "DEFEAT"` and `lost_goblins == 3`.
- [ ] Given `MainApp.current_screen == "SETTLEMENT"`, When `SettlementView.return_to_camp_requested` fires, Then `MainApp.current_screen == "CAMP"` and `CampView.get_boss_corruption("MASON") == 9`.
- [ ] Given `AnimationController.play_turn_events([{"type": "MOVE"}, {"type": "CAPTURE"}])` runs, Then `event_log.size() == 2` and `play_count == 1`.

## Deterministic Verification
- Unit test path: `game/tests/test_settlement_flow.gd` (auto-discovered by `game/tests/run_tests.gd`)
- Mutation target: `game/src/presentation/SettlementView.gd`, `game/src/presentation/MainApp.gd`
- Mutants to kill:
  - Mapping `cg_tier == "NONE"` to `"VICTORY"` must fail defeat outcome test.
  - Failing to transition `MainApp.current_screen` from `"SETTLEMENT"` back to `"CAMP"` on `return_to_camp_requested` must fail camp-return test.
