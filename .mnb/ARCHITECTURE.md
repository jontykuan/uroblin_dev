# Uroblin if Royal — Architecture & Module Seams

**Status**: Authoritative (Stage 2 `/mnb-prd` baseline, v1.0)

---

## 1. Repository Layout (Monorepo Seam)

```text
d:\cykuan\happ\Uroblin\
├── .mnb/
│   ├── STANDARDS.md          # Domain invariants, formulas, ubiquitous language
│   ├── ARCHITECTURE.md       # Module seams, import directionality, contracts
│   └── tickets/              # Vertical slice task specs
├── docs/
│   └── ART_HANDOFF.md        # Art asset naming, pixel spec, multi-track handoff
├── art_src/                  # Raw concepts & unprocessed exports (gitignored, outside Godot res://)
│   ├── concepts/             # Banana concept art (board/, pieces/, ui/)
│   └── raw_exports/          # Unprocessed AetherForgeAI / ComfyUI outputs
├── sim/                      # Offline Python simulation & AI exploration (M1)
│   ├── ur_simulation.py      # Prototype rules engine (imported from external device)
│   ├── mcp_server.py         # MCP interface for MUSE self-play exploration
│   └── exports/              # Generated AiWeights JSON artifacts
└── game/                     # Pure Godot 4 runtime (M2–M4; zero Python/LLM deps)
    ├── data/
    │   └── ai_weights/       # Static AiWeights JSON imported from sim/exports/
    ├── src/
    │   ├── logic/            # Layer 1: Pure rules & data (RefCounted only)
    │   │   ├── UrEngine.gd
    │   │   ├── PieceData.gd
    │   │   ├── ActionData.gd
    │   │   ├── MatchSnapshot.gd
    │   │   └── AiController.gd
    │   ├── meta/             # Layer 2: Campaign state & persistence
    │   │   └── CampaignManager.gd
    │   └── presentation/     # Layer 3: Godot Nodes, UI, Animation
    │       ├── MainApp.gd
    │       ├── CampView.gd
    │       ├── BoardView.gd
    │       ├── MatchHud.gd
    │       ├── SettlementView.gd
    │       ├── PieceNode.gd
    │       └── AnimationController.gd
    └── assets/               # Game-ready assets (board/ & pieces/ Nearest pixel; portraits/cg/cutins linear)
```

---

## 2. Import Directionality (Strict Acyclic Graph)

Arrows mean `A` may import/reference `B`; reverse dependencies are **forbidden**.

### Cross-Runtime Boundary
```text
sim/ (Python + MCP/MUSE) ──[exports static AiWeights JSON]──> game/data/ai_weights/
```
- `game/` **never** invokes Python, MCP, or external LLMs at runtime.
- `sim/` **never** imports or mutates Godot `.gd` or `.tscn` files.

### Godot Internal Layering
```text
Presentation Layer (BoardView, PieceNode, AnimationController)
        │                                       │
        ▼                                       ▼
Meta Layer (CampaignManager) ──────────> Logic Layer (UrEngine, PieceData, ActionData, MatchSnapshot, AiController)
```

| Layer | Allowed Dependencies | Forbidden Dependencies |
| :--- | :--- | :--- |
| **Logic (`game/src/logic/`)** | Godot core built-ins (`RefCounted`, `Resource`, `Array`, `Dictionary`, `JSON`) + sibling `logic/` scripts | `Node`, `Control`, `Node2D`, `SceneTree`, `meta/`, `presentation/` |
| **Meta (`game/src/meta/`)** | `logic/` (`PieceData`, `MatchSnapshot`), `FileAccess`, `JSON` | `presentation/`, UI nodes, animation controllers |
| **Presentation (`game/src/presentation/`)** | `meta/`, `logic/` (`UrEngine`, `ActionData`, `PieceData`), Godot Scene/Node APIs | Direct mutation of `UrEngine` internal state (must submit `ActionData` only) |

> **Visual Row Flip Seam**: `UrEngine.TILE_COORDS` keeps `Row 0 = PLAYER (0..3, 12..13)` and `Row 2 = ENEMY (14..17, 18..19)` for 1:1 parity with `sim/`. `BoardView.gd` owns the presentation-only flip (`display_row = 2 - coord.x`) so the enemy lane renders on top and the player lane on bottom.

---

## 3. Core Data Contracts (Hub Seams)

1. **`ActionData` & `TurnEvent`** (`Presentation` / `AiController` ↔ `UrEngine`):
   - Hierarchical UI clicks (select piece → select skill/seed/scroll/target) assemble a single immutable `ActionData` payload (`action_type` in `{"MOVE", "MASON_WALL", "WARRIOR_SNIPE", "SCRIBE_REROLL"}`) passed to `UrEngine.apply_action(action)`.
   - `UrEngine.get_legal_actions(roll, zeros_count)` is the single source of truth for UI highlight filtering, MCP self-play, and `AiController` evaluation.
   - `UrEngine.apply_action(action)` returns an ordered `Array[Dictionary]` (`TurnEvent` list with `type` in `{"REROLL", "MOVE", "WALL_PLACE", "WALL_BREAK", "CAPTURE", "SNIPE", "BREW_DEBUFF", "FAKE_ROSETTE_SPAWN", "FAKE_ROSETTE_CONSUME", "FINISH", "EXTRA_TURN", "TURN_SWITCH"}`) consumed directly by `AnimationController.play_turn_events(events)`.
2. **`MatchSnapshot`** (`UrEngine` ↔ `CampaignManager`):
   - Canonical JSON-serializable snapshot (string enums for `faction`/`piece_class`, string tile ID keys for `walls`/`fake_rosettes`, integer counts normalized across Python & Godot): `schema_version`, `boss_id`, `turn_number`, `current_faction`, `is_extra_turn`, `last_roll`, `zeros_count`, `scholar_reroll_used`, `is_king_boss`, `max_on_board`, `pieces` (including `roster_id`), `in_match_roster` (deployed `roster_id` list), `walls`, `fake_rosettes`, `faction_seeds`, `faction_scrolls`, `scores`, `captured_this_match`, `enemy_captured_total`, `is_game_over`.
   - Written atomically via `CampaignManager` on every committed turn.
3. **`AiWeights` (v1.1)** (`sim/exports/*.json` → `game/data/ai_weights/*.json` → `game/src/logic/AiController.gd`):
   - Schema-versioned JSON (`schema_version: "1.1"`, `difficulty: String`, `search_depth: int` in `{1, 2}`, `noise: float` in `[0.0, 1.0]`, `global_weights: Dictionary`, `state_weights: Dictionary`, `class_weights: Dictionary` keyed by all 9 canonical `PieceClass` names, each requiring numeric `priority` and `rosette_bonus`).
   - Canonical 14 `global_weights` keys: `capture_special`, `capture_unclassed`, `land_rosette`, `land_fake_rosette`, `finish_piece`, `advance_progress`, `enter_board`, `place_wall`, `warrior_snipe`, `scribe_store`, `use_seed_cost`, `brewer_hit_enemy`, `brewer_hit_ally`, `scholar_reroll`.
   - Canonical 6 `state_weights` keys (post-state $V_\theta(s')$ evaluated from `root_faction` perspective): `threatened_prob`, `rosette_control`, `race_progress_diff`, `resource_bank`, `wall_intercept`, `attack_pressure`.
   - Runtime search: `search_depth == 1` evaluates `action_score(s, a) + V(s', root_faction)` (`EASY`/`NORMAL`); `search_depth == 2` evaluates `action_score(s, a) + E_r[opt_{b} V(s'', root_faction)]` over exact 4-binary-dice probabilities `[1/16, 4/16, 6/16, 4/16, 1/16]` (`HARD`/`KING`; maximizes when `s'.current_faction == root_faction`, minimizes otherwise; terminal `±1000.0`).
   - Offline VM pipeline (`sim/`): `muse_arena.py` (unattended matchup runner → `sim/logs/muse_traces.jsonl` + `sim/reports/muse_summary.md`) → `distill_weights.py` (backward discounted outcome credit $G_t = \gamma^{T-1-t}$ + L2-anchored Conditional Logit over the 20 canonical `global_weights + state_weights` features → `sim/exports/distilled_weights.json`).
   - Artifact sync: `sim/export_weights.py` supports `sync_game: bool = False` (synced into `game/data/ai_weights/` and `game/tests/fixtures/` when `sync_game=True`; Godot never reads outside `res://`).
4. **Godot Headless Verification Seam**:
   - All `game/tests/*.gd` suites execute via `godot --headless --path game -s res://tests/run_tests.gd` (zero external test plugin dependency; exits `0` on pass, non-zero on failure).
   - `BoardView` emits `match_settled(result: Dictionary)` (containing `cg_tier`) wired to `AnimationController.show_victory_cg(cg_tier: String)`.

---

## 4. Delivery Milestones & Seam Progression

| Milestone | Active Seam | Exit Criterion |
| :--- | :--- | :--- |
| **M1** | `sim/` | `ur_simulation.py` aligned to `STANDARDS.md`; MCP server running MUSE class-vs-class self-play; initial `AiWeights` JSON exported; `[TUNE]` checkpoints evaluated. |
| **M2** | `game/src/logic/` + `game/src/presentation/` | `UrEngine.gd` passes parity tests against `sim/`; 2D board + hierarchical click-to-`ActionData` UI playable vs `AiController`. |
| **M3** | `game/src/meta/` + `game/assets/` (MVP) | `CampaignManager.gd` (`save.json`/`save.bak` + `MatchSnapshot`), camp roster, capture/permadeath, corruption formula, 2–3 bosses with 3-tier CG layers. |
| **M4** | Full `game/` | All 8 class bosses + Final Boss (King), full tiered AI weights, animations/CGs, Windows build & balance pass. |
