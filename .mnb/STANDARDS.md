# Uroblin if Royal — Standards & Invariants

**Status**: Authoritative (Stage 2 `/mnb-prd` baseline, v1.0)

---

## 1. Ubiquitous Language (Canonical Identifiers)

Shared 1:1 between `sim/` (Python) and `game/` (Godot GDScript). Synonyms are forbidden.

| Domain Concept | Canonical Identifier | Forbidden Synonyms |
| :--- | :--- | :--- |
| Player Faction (P0) | `PLAYER` | `GOBLIN`, `P0_SIDE`, `USER` |
| Enemy Faction (P1) | `ENEMY` | `ROYAL`, `AI_SIDE`, `BOSS_SIDE` |
| Piece Classes (8: `UNCLASSED` + 7 Royal) | `UNCLASSED`, `MASON`, `WARRIOR`, `PRIEST`, `SCRIBE`, `FARMER`, `BREWER`, `DIVINER` | `NONE`, `PEASANT`, `GOBLIN`, `SOLDIER`, `MAGE`, `SCHOLAR` |
| True Rosette Cell | `ROSETTE` | `SAFE_TILE`, `BONUS_CELL` |
| Priest Death Tile | `FAKE_ROSETTE` | `GHOST_ROSETTE`, `CURSED_TILE` |
| Mason Obstacle | `WALL` | `STONE`, `BLOCK`, `BARRIER` |
| Core Logic Engine | `UrEngine` | `GameLogic`, `BoardManager` |
| Piece State Model | `PieceData` | `Unit`, `Token`, `ChessPiece` |
| Turn Action Payload | `ActionData` | `MoveCommand`, `TurnInput` |
| Anti-SL State Blob | `MatchSnapshot` | `MidMatchSave`, `BoardBackup` |
| Campaign Persistence | `CampaignManager` | `SaveManager`, `MetaController` |
| Offline-to-Runtime AI Contract | `AiWeights` | `BotConfig`, `HeuristicTable` |

---

## 2. Board & Core Rule Invariants

- **Topology**: 20-cell U-shaped serpentine board indexed `0..19` with 2D grid coordinates `(row, col)` supporting Manhattan distance $|r_1 - r_2| + |c_1 - c_2|$:
  - Row 0: `0:(0,0)`, `1:(0,1)`, `2:(0,2)`, `3:(0,3)`, `12:(0,6)`, `13:(0,7)`
  - Row 1 (shared warzone): `4:(1,0)`, `5:(1,1)`, `6:(1,2)`, `7:(1,3)`, `8:(1,4)`, `9:(1,5)`, `10:(1,6)`, `11:(1,7)`
  - Row 2: `14:(2,0)`, `15:(2,1)`, `16:(2,2)`, `17:(2,3)`, `18:(2,6)`, `19:(2,7)`
- **Paths**:
  - `PLAYER` (P0): `[3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]`
  - `ENEMY` (P1): `[17, 16, 15, 14, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19]`
  - Path index `-1` = staging area (off-board). Path index `14` = finished (exact overshoot disallowed).
- **Rosettes (`ROSETTE`)**: Board cells `{0, 7, 12, 14, 18}`.
  - Landing via forward move grants an extra turn.
  - **Foundational Invariant `[TUNE]`**: Any piece standing on a `ROSETTE` is invulnerable to all enemy capture/damage, including `WARRIOR` snipe.
- **Dice**: 4 binary dice (`0` or `1`); total roll `0..4`, recording `zeros_count`.
- **Win Condition**: First faction to move **7 pieces** to path index `14` wins.
- **Turn Execution Pipeline**:
  1. **Normal Turn Start** (skipped on immediate `ROSETTE`/`FAKE_ROSETTE` extra turn; auto-pass counts as normal turn switch): grant `+1` seed per `current_faction` `FARMER` surviving on `ROSETTE` (capped at `2`); reset `scholar_reroll_used = false`.
  2. **Roll**: `roll_dice()` produces `(roll, zeros_count)`.
  3. **Action Selection**: `get_legal_actions(roll, zeros_count)` emits all legal `ActionData` (`SCRIBE_REROLL`, `MASON_WALL`, `WARRIOR_SNIPE`, `MOVE`). If empty, `resolve_no_action()` auto-passes to opponent.
  4. **Apply**: `apply_action(action)` mutates state and returns ordered `TurnEvent` records for animation/logging.

---

## 3. Class & Skill State Machine Invariants

- **Strict Faction Symmetry**: `PLAYER` class goblins and `ENEMY` class pieces obey identical positive and negative skill rules. Zero faction-specific exceptions.
- **`UNCLASSED` Baseline**: Pure vanilla piece with no active/passive skill and no negative class downsides.

| Class | Resource Scope | Exact Invariant |
| :--- | :--- | :--- |
| `UNCLASSED` | None | Vanilla movement only. |
| `MASON` | Per-piece (max 2 active `WALL`s, FIFO oldest replacement, bound to `owner_piece_idx`) | While on-board (`0 <= position < 14`) with `roll >= 1`, may forfeit movement (`ActionData(action_type="MASON_WALL", piece_idx=..., steps=roll, target_tile_id=tid)`) to place a **permanent** `WALL` on its legal empty, wall-free forward move destination (`path[pos + roll]`, allowed on empty `ROSETTE`; does not clear `brewer_modifier`). Placing a 3rd wall by the same `MASON` automatically removes its oldest active `WALL` (FIFO). Any piece (friend or foe) traversing `WALL` stops on that cell, destroys `WALL`, and **suppresses `ROSETTE`/`FAKE_ROSETTE` extra turn** for that landing (symmetric for both factions). Blocks `WARRIOR` snipe. |
| `WARRIOR` | None | While standing on `ROSETTE` with `roll >= 1`, may forfeit movement to snipe an opponent whose Manhattan distance equals raw `roll` (cannot consume `FARMER` seeds). **Cannot** target pieces on `ROSETTE` `[TUNE]` and **cannot** shoot through `WALL` (blocked if any `WALL` lies inside the axis-aligned bounding box between origin and target, excluding endpoints). Snipe counts as capture (`PRIEST` spawns `FAKE_ROSETTE`, logs `captured_this_match` & `enemy_captured_total`) and does **not** clear `WARRIOR`'s `brewer_modifier`. |
| `PRIEST` | Per-cell (max 1 `FAKE_ROSETTE` per faction per cell) | On capture, leaves permanent `FAKE_ROSETTE` at death cell. **No** damage immunity `[TUNE]`. Owner faction stepping on it triggers extra turn and consumes it; opposing faction may step on it normally (ignores without consuming or triggering). Duplicate same-faction death on same cell does not stack; opposing factions may coexist on same cell. |
| `SCRIBE` | None | Standing on `ROSETTE` with `zeros_count > 0` and `not scholar_reroll_used`: emits `ActionData(action_type="SCRIBE_REROLL", piece_idx=-1)` once per turn (`roll += new_die`, `zeros_count -= 1`, `scholar_reroll_used = true`). *(Legacy snapshot field name `scholar_reroll_used` retained strictly for `parity_fixtures.json` compatibility; do not rename without coordinated migration.)* |
| `FARMER` | Faction pool (max 2 seeds) | Each `FARMER` surviving on `ROSETTE` across a normal turn boundary (not immediate extra turn) yields `+1` seed at turn start (pool capped at `2`). Only `FARMER` pieces with `roll >= 1` (forbidden on `roll == 0`) may spend at most `1` seed per move (`+1` step). |
| `BREWER` | Target piece (`brewer_modifier ∈ {-1, 0, +1}`) | All pieces jumped over along forward movement path receive `brewer_modifier = -1` (if enemy) or `brewer_modifier = +1` (if ally), overwriting prior value. Mandatory on next move (`roll == 0` remains unmovable even with `+1`); persists until that piece **executes a movement** or is **captured** (does not clear if unmoved, including when effective steps drop to `<= 0`). |
| `DIVINER` | None | On `roll == 4`, `DIVINER` movement chooses `1..3` steps; on `roll == 3`, moves `3` steps normally; on `roll == 0`, cannot move (`0`, no forced retreat). |

> `[TUNE]` markers denote post-M1 simulation review checkpoints (specifically `ROSETTE` immunity vs `WARRIOR` snipe and `FAKE_ROSETTE` scope).

---

## 4. Boss & Campaign Invariants

- **Stage Freedom**: All 7 Royal class bosses are unlocked for free selection and repeat runs.
- **Final Boss (King)**:
  - Starts with all **7 distinct Royal class pieces** in staging area (`-1`).
  - Win condition: **7 finished pieces** (identical constant to standard matches).

---

## 5. Meta-Game, Formulas & Presentation Rules

- **Roster & Selection**: Player selects up to 7 class goblins from permanent roster; empty slots auto-fill with `UNCLASSED`.
- **Capture (`captured_this_match`)**: Capturing an enemy special-class piece appends its class to `captured_this_match` (no per-match cap).
- **Victory Settlement**: Every entry in `captured_this_match` is added to permanent roster.
- **Defeat Penalty (Permadeath)**: All class goblins deployed in that match are permanently removed from roster; `captured_this_match` is discarded.
- **Corruption Increment Formula** (per boss, permanently accumulated on victory):

$$\Delta C = (7 - N_{\text{enemy\_finished}}) + K_{\text{enemy\_captured}}$$

  where $N_{\text{enemy\_finished}} \in [0, 6]$ and $K_{\text{enemy\_captured}}$ is total enemy pieces captured during the match.
- **Victory CG Tier Buckets (MVP)**: Map $(7 - N_{\text{enemy\_finished}})$ into 3 layer-group tiers: `1..2`, `3..5`, `6..7`.

---

## 6. Persistence & Failure Mode Invariants

- **Anti-SL Match Locking**:
  - Primary invariant: Commit `MatchSnapshot` (serialized board state + `in_match_roster`) on every turn submission. On abnormal exit/restart, force-resume the active match.
  - Permitted fallback (only if snapshot serialization blocks M2/M3 delivery): Explicit surrender = defeat (permadeath applied); crash/exit reverts to pre-match camp state.
- **Save File Integrity**:
  - Dual-file atomic rotation: `save.json` + `save.bak`.
  - If `save.json` is corrupt or schema-mismatched, fall back to `save.bak`.
  - If both files are corrupt/unreadable, surface an explicit blocking error requiring user confirmation to reset. **Never** silently wipe campaign data.

---

## 7. Code Quality Gates

- **Cyclomatic complexity ceiling**: `<= 10` per function.
- **Mutation testing**: zero surviving mutants on core `UrEngine` rule invariants when running mutation checks.
- **Error handling**: explicit error results / blocking UI messages on IO or save failures; never silently swallow corrupt state.
