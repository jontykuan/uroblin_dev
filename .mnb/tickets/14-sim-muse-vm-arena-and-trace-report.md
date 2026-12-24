# 14: Sim Autonomous MUSE VM Arena & Step-by-Step Report

**What to build:** Build `sim/muse_arena.py` (stdlib-only HTTP/CLI, zero heavy deps) for unattended execution by MUSE subagents inside a VM: runs `UNCLASSED` vs 8 Royal classes and 8-class round-robin (plus optional `KING`), logs every decision with exact 20-key legal-action feature vectors (`extract_action_state_features`) to `sim/logs/muse_traces.jsonl`, and outputs `sim/reports/muse_summary.md` containing winrates, average turns/steps, skill trigger stats, and full per-match move transcripts. Add `sim/MUSE_RUNBOOK.md` for one-command VM launch.
**Blocked by:** `13-sim-post-state-features-and-weights-v11`
**Target files:** `sim/muse_arena.py`, `sim/MUSE_RUNBOOK.md`, `sim/tests/test_muse_arena.py`
**Type / Schema boundary:**
- Pluggable agent protocol: `Agent.select_action(board_text: str, legal_labels: list[str], snapshot: dict) -> int` with built-in adapters: `HeuristicAgent`, `RandomAgent`, `OpenAiHttpAgent` (stdlib `urllib.request`, retries invalid index up to 2x then falls back to `0`), `CmdJsonAgent` (pipes JSON to VM subagent CLI)
- `run_suite(suite: str, games_per_pair: int, agent_p0, agent_p1, trace_path: Path, report_path: Path, base_seed: int = 42) -> dict` (`suite in {"vanilla_vs_all", "class_round_robin", "king_challenge", "all"}`)
- `muse_traces.jsonl` record per match: `{match_id, suite, p0_classes, p1_classes, is_king_boss, seed, winner, total_turns, total_steps, skill_counts: dict[str, int], decisions: [{turn, faction, roll, zeros_count, chosen_idx, legal_features: list[dict[str, float]], chosen_label: str, event_types: list[str]}]}` where each `legal_features[i]` has the exact **20 canonical keys** (`14 GLOBAL_WEIGHT_KEYS + 6 STATE_WEIGHT_KEYS`)
**Size budget:** Cohesive slice (<= 260 LOC / 3 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given `run_suite("vanilla_vs_all", games_per_pair=1, HeuristicAgent, HeuristicAgent, trace_path, report_path, base_seed=7)`, Then exactly `8` matches complete (`UNCLASSED` vs each of the 8 Royal classes), `trace_path` contains `8` valid JSONL lines each with `total_steps >= 7` and non-empty `decisions`, and `report_path` contains a winrate table, average steps column, skill trigger counts, and per-match step transcripts (`T01`, `T02`, ...).
- [ ] Given an `OpenAiHttpAgent` mock returning `"invalid"` twice, When `select_action` runs with 3 legal actions, Then it retries and safely falls back to index `0` without crashing the suite.
- [ ] Given `run_suite("class_round_robin", games_per_pair=1, ...)` runs, Then exactly `28` distinct unordered class pairs execute (`C(8,2) == 28`).
- [ ] Given every decision in `muse_traces.jsonl` where `len(legal_features) >= 2`, Then `0 <= chosen_idx < len(legal_features)` and `set(legal_features[i].keys()) == set(GLOBAL_WEIGHT_KEYS) | set(STATE_WEIGHT_KEYS)` (exact 20 keys).

## Deterministic Verification
- Unit test path: `sim/tests/test_muse_arena.py`
- Mutation target: `sim/muse_arena.py`
- Mutants to kill:
  - Omitting step transcripts or `total_steps` from `muse_summary.md` must fail report assertions.
  - Crashing on malformed LLM response instead of retrying/falling back to `0` must fail agent fault-tolerance test.
  - Generating `64` instead of `28` pairs for `class_round_robin` (`games_per_pair=1`) must fail pair count assertion.
