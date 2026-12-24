# 15: Sim Backward Discounted Outcome & Conditional Logit Distillation

**What to build:** Build `sim/distill_weights.py` that reads `sim/logs/muse_traces.jsonl`, applies backward discounted outcome credit assignment ($\omega_t = \gamma^{T-1-t}$ for winning-faction decisions; loser decisions skipped when `loser_weight == 0.0` or weighted by `loser_weight * gamma^(T-1-t)`) with L2-anchored Listwise Conditional Logit over the **20 canonical features** (`14 global_weights + 6 state_weights`; `class_weights` preserved from `prior_weights`), benchmarks candidate vs `default_weights.json` in closed-loop Python self-play, and writes `sim/exports/distilled_weights.json` (with `--sync-game` promotion gated on `winrate >= 0.50` unless `--force`).
**Blocked by:** `14-sim-muse-vm-arena-and-trace-report`
**Target files:** `sim/distill_weights.py`, `sim/tests/test_distill_weights.py`
**Type / Schema boundary:**
- `distill_from_traces(trace_path: Path, prior_weights: dict, gamma: float = 0.92, l2_lambda: float = 0.5, loser_weight: float = 0.0, lr: float = 0.05, epochs: int = 80) -> dict`:
  - Optimizes exact 20 weights (`GLOBAL_WEIGHT_KEYS` + `STATE_WEIGHT_KEYS`) by minimizing $\mathcal{L}(\mathbf{w}) = -\sum_t \omega_t \log \text{softmax}(\mathbf{w}^\top \phi(s_t, \cdot))_{a_t^*} + \lambda \|\mathbf{w} - \mathbf{w}_0\|_2^2$ via deterministic full-batch gradient descent (zero RNG; pure Python + optional `numpy`).
  - Preserves `schema_version: "1.1"`, `difficulty`, `search_depth`, `noise`, and `class_weights` from `prior_weights`.
- `benchmark_weights(candidate: dict, baseline: dict, games: int = 100, seed: int = 42) -> dict` returning `{candidate_wins: int, baseline_wins: int, winrate: float, avg_steps: float}`
- CLI: `python sim/distill_weights.py --traces sim/logs/muse_traces.jsonl --out sim/exports/distilled_weights.json [--benchmark-games 200] [--sync-game] [--force]`
**Size budget:** Cohesive slice (<= 220 LOC / 2 files)

## Acceptance Criteria (Deterministic Contracts)
- [ ] Given a synthetic `muse_traces.jsonl` where winners consistently pick actions with higher `rosette_control` and `resource_bank` (while losers pick exposed `threatened_prob` moves), When `distill_from_traces` runs with `prior_weights = build_default_weights()`, Then output passes `validate_ai_weights`, `state_weights["rosette_control"] > prior["state_weights"]["rosette_control"]`, `state_weights["threatened_prob"] < prior["state_weights"]["threatened_prob"]`, and `class_weights` `deep_equals` `prior_weights["class_weights"]`.
- [ ] Given an empty `muse_traces.jsonl` (0 qualifying `len(legal_features) >= 2` decisions), When `distill_from_traces` runs, Then returned weights `deep_equals` `prior_weights` (graceful prior fallback, zero NaN/ZeroDivisionError).
- [ ] Given `benchmark_weights` runs with `games = 10, seed = 42`, Then `candidate_wins + baseline_wins == 10` and a second run with `seed = 42` returns `deep_equals` results.
- [ ] Given `--sync-game` without `--force` when `winrate < 0.50`, Then `game/data/ai_weights/default_weights.json` is NOT overwritten.

## Deterministic Verification
- Unit test path: `sim/tests/test_distill_weights.py`
- Mutation target: `sim/distill_weights.py`
- Mutants to kill:
  - Flipping gradient sign (maximizing loss instead of minimizing) must fail synthetic preference recovery test.
  - Setting `gamma = 0.0` (ignoring early-turn credit `t < T - 1`) must fail early-setup weight increase assertion.
  - Overwriting `game/data/ai_weights/default_weights.json` when `winrate < 0.50` without `--force` must fail promotion gate test.
