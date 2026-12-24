# 03: Sim Royal Classes Tier 2 (SCHOLAR, FARMER, SCRIBE, DIVINER) & CLI Wiring

**What to build:** Implement exact `STANDARDS.md` dice, economy, and tempo state machines in `sim/ur_simulation.py` for `SCHOLAR`, `FARMER`, `SCRIBE`, and `DIVINER` (all modeled uniformly inside `get_legal_actions` / `apply_action`), and update `sim/cli_play.py` to use canonical `UrEngine` APIs.
**Blocked by:** `02-sim-royal-classes-tier1`
**Target files:** `sim/ur_simulation.py`, `sim/cli_play.py`, `sim/tests/test_classes_tempo.py`
**Type / Schema boundary:**
- `ActionData.action_type` adds `"SCHOLAR_REROLL"` (`piece_idx = -1`), `"SCRIBE_STORE"` (`piece_idx = -1`, `steps = roll`), `"DIVINER_RETREAT"` (`piece_idx = -1`)
- `UrEngine.apply_action(action: ActionData, rng_die: int | None = None) -> list[dict]` (`rng_die in {0, 1}` injects deterministic reroll result for `"SCHOLAR_REROLL"`)
- `UrEngine.faction_seeds: dict[Faction, int]` (capped at `3`)
- `UrEngine.faction_scrolls: dict[Faction, int | None]`
**Size budget:** Cohesive slice (<= 220 LOC / 3 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `PLAYER` `SCHOLAR` on `ROSETTE` (`tile_id = 0`), `roll = 0`, `zeros_count = 4`, `scholar_reroll_used = False`, and `PLAYER` `DIVINER` on-board at `position = 1`, When `get_legal_actions(0, 4)` runs, Then BOTH `ActionData(action_type="SCHOLAR_REROLL", piece_idx=-1)` and `ActionData(action_type="DIVINER_RETREAT", piece_idx=-1)` are emitted. Applying `SCHOLAR_REROLL` with `rng_die = 1` sets `last_roll = 1`, `zeros_count = 3`, `scholar_reroll_used = True`, keeps `current_faction == PLAYER`, and subsequent `get_legal_actions(1, 3)` omits `SCHOLAR_REROLL` and `DIVINER_RETREAT`.
- [ ] Given 2 `PLAYER` `FARMER`s land on `ROSETTE`s `0` and `7`, on the immediate extra turn `roll_dice()` adds `0` seeds. After a normal turn switch (including opponent `resolve_no_action()`), `PLAYER`'s next `roll_dice()` adds `+2` seeds (1 per surviving `FARMER`, pool capped at `3`). On `roll = 0`, spending seeds for `MOVE` is forbidden (`[]`); on `roll = 1`, spending `1..faction_seeds` is legal.
- [ ] Given `PLAYER` `SCRIBE` at `position = -1` (staging), `SCRIBE_STORE` is absent from `get_legal_actions(3, 1)`. Given `PLAYER` `SCRIBE` on-board (`position = 2`) and `roll = 0`, `SCRIBE_STORE` is absent. Given `roll = 3`, `SCRIBE_STORE` is emitted once (`piece_idx = -1`), sets `faction_scrolls[PLAYER] = 3`, and switches turn. Later with `roll = 1`, `faction_seeds[PLAYER] = 1`, `SCRIBE.brewer_modifier = -1`, `get_legal_actions` offers `use_scribe_scroll=True, use_farmer_seeds=1` for `steps = 3 + 1 - 1 = 3` (while `scroll=1, seeds=0, brewer=-1` yields `0` and is filtered out).
- [ ] Given `PLAYER` `DIVINER`s at `position = 0` and `position = 1`, When `roll = 4`, `DIVINER` moves offer strictly `steps in {1, 2, 3}` (never `4`). When `roll = 0` and `DIVINER_RETREAT` executes, `position = 0` retreats to `-1` first, then `position = 1` retreats to `0` (both succeed in ascending `position` order, clearing `brewer_modifier`). Given `DIVINER` at `position = 4` (`tile_id = 4`) retreating onto `position = 3` (`tile_id = 0`, `ROSETTE`), `current_faction` switches to `ENEMY` (no extra turn).

## Deterministic Verification
- Unit test path: `sim/tests/test_classes_tempo.py`
- Mutation target: `sim/ur_simulation.py`
- Mutants to kill:
  - Granting `FARMER` seeds on immediate extra turn or allowing seed spend on `roll == 0` must fail `FARMER` tests.
  - Allowing `SCRIBE_STORE` from `-1` or on `roll == 0` must fail `SCRIBE` tests.
  - Allowing `DIVINER` step `4` on `roll == 4`, or granting extra turn on `DIVINER_RETREAT` onto `ROSETTE`, must fail `DIVINER` tests.
  - Emitting `SCHOLAR_REROLL` when `scholar_reroll_used == True` must fail `SCHOLAR` test.
