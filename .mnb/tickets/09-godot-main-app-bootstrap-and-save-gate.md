# 09: MainApp Bootstrap, Save Gate & Screen Router

**What to build:** Configure `game/project.godot` entry scene (`res://scenes/Main.tscn`), add `CampaignManager.reset_campaign()` for explicit post-corruption resets, and build `MainApp.gd` as the top-level screen router enforcing anti-SL resume and non-destructive `CORRUPT_BOTH` handling on boot.
**Blocked by:** `08-godot-mvp-board-view-and-ui` (current frontier)
**Target files:** `game/project.godot`, `game/scenes/Main.tscn`, `game/src/meta/CampaignManager.gd`, `game/src/presentation/MainApp.gd`, `game/tests/test_main_app_boot.gd`
**Type / Schema boundary:**
- `CampaignManager.reset_campaign() -> Error` (clears `roster`, `boss_corruption`, `in_match_roster`, `active_snapshot`, `_next_goblin_seq = 1`, overwrites `save.json` cleanly; never called automatically on `CORRUPT_BOTH`)
- `MainApp` enum / screen state string: `current_screen in {"BOOT", "CORRUPT_DIALOG", "CAMP", "MATCH", "SETTLEMENT"}`
- `MainApp.boot(p_save_dir: String = "user://") -> String` (loads `AiWeights` from `res://data/ai_weights/default_weights.json`, calls `campaign_manager.load_save()`, transitions to `"CORRUPT_DIALOG"`, `"MATCH"` via `MatchSnapshot.from_dict(resume_snapshot)`, or `"CAMP"`, and returns `current_screen`)
- `MainApp.confirm_corrupt_reset() -> String` (only valid in `"CORRUPT_DIALOG"`; calls `campaign_manager.reset_campaign()` and transitions to `"CAMP"`)
**Size budget:** Cohesive slice (<= 200 LOC / 5 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `game/project.godot`, When reading `[application]` config, Then `run/main_scene` equals `"res://scenes/Main.tscn"`.
- [ ] Given clean `save_dir` (no `save.json` or `save.bak`), When `MainApp.boot(save_dir)` runs, Then return value equals `"CAMP"` and `current_screen == "CAMP"`.
- [ ] Given `save.json` contains an active `MatchSnapshot` (`resume_snapshot != null`, `boss_id = "MASON"`), When `MainApp.boot(save_dir)` runs, Then return value equals `"MATCH"`, `board_view.engine.boss_id == "MASON"`, and camp screen is bypassed.
- [ ] Given BOTH `save.json` and `save.bak` contain invalid JSON `"{"`, When `MainApp.boot(save_dir)` runs, Then return value equals `"CORRUPT_DIALOG"` and `save.json` still contains `"{"` (untouched). When `MainApp.confirm_corrupt_reset()` is subsequently called, Then return value equals `"CAMP"` and `campaign_manager.load_save()["status"] == "OK"`.

## Deterministic Verification
- Unit test path: `game/tests/test_main_app_boot.gd` (auto-discovered by `game/tests/run_tests.gd`)
- Mutation target: `game/src/presentation/MainApp.gd`, `game/src/meta/CampaignManager.gd`
- Mutants to kill:
  - Calling `reset_campaign()` automatically inside `boot()` on `"CORRUPT_BOTH"` must fail non-destructive disk assertion.
  - Routing to `"CAMP"` instead of `"MATCH"` when `resume_snapshot != null` must fail anti-SL boot assertion.
