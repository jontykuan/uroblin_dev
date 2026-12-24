from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

from ai_evaluator import GLOBAL_WEIGHT_KEYS, STATE_WEIGHT_KEYS, choose_action
from export_weights import build_default_weights, validate_ai_weights
from ur_simulation import Faction, UrEngine

ALL_20_KEYS: tuple[str, ...] = GLOBAL_WEIGHT_KEYS + STATE_WEIGHT_KEYS


def _extract_prior_vector(prior_weights: dict[str, Any]) -> list[float]:
    gw = prior_weights["global_weights"]
    sw = prior_weights["state_weights"]
    return [float(gw[k]) for k in GLOBAL_WEIGHT_KEYS] + [float(sw[k]) for k in STATE_WEIGHT_KEYS]


def _pack_weights(prior_weights: dict[str, Any], vec: list[float]) -> dict[str, Any]:
    out = copy.deepcopy(prior_weights)
    for i, k in enumerate(GLOBAL_WEIGHT_KEYS):
        out["global_weights"][k] = round(vec[i], 6)
    offset = len(GLOBAL_WEIGHT_KEYS)
    for j, k in enumerate(STATE_WEIGHT_KEYS):
        out["state_weights"][k] = round(vec[offset + j], 6)
    validate_ai_weights(out)
    return out


def _load_weighted_samples(
    trace_path: Path, gamma: float, loser_weight: float
) -> list[tuple[list[list[float]], int, float]]:
    samples: list[tuple[list[list[float]], int, float]] = []
    if not trace_path.exists():
        return samples
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        winner = str(rec.get("winner", ""))
        decisions: list[dict[str, Any]] = rec.get("decisions", [])
        total_t = len(decisions)
        for t, dec in enumerate(decisions):
            lf: list[dict[str, Any]] = dec.get("legal_features", [])
            if len(lf) < 2:
                continue
            chosen_idx = int(dec.get("chosen_idx", 0))
            if chosen_idx < 0 or chosen_idx >= len(lf):
                continue
            is_winner = str(dec.get("faction", "")) == winner
            if not is_winner and loser_weight == 0.0:
                continue
            discount = 1.0 if (gamma == 0.0 and t == total_t - 1) else (gamma ** (total_t - 1 - t))
            omega = discount if is_winner else (loser_weight * discount)
            if omega <= 0.0:
                continue
            mat = [[float(feat.get(k, 0.0)) for k in ALL_20_KEYS] for feat in lf]
            samples.append((mat, chosen_idx, omega))
    return samples


def _softmax_probs(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    denom = sum(exps)
    return [e / denom for e in exps]


def _compute_gradient(
    w: list[float],
    w0: list[float],
    samples: list[tuple[list[list[float]], int, float]],
    l2_lambda: float,
) -> list[float]:
    dim = len(w)
    grad = [2.0 * l2_lambda * (w[d] - w0[d]) for d in range(dim)]
    total_omega = sum(s[2] for s in samples)
    scale = 1.0 / max(1.0, total_omega)
    for mat, chosen_idx, omega in samples:
        logits = [sum(w[d] * row[d] for d in range(dim)) for row in mat]
        probs = _softmax_probs(logits)
        chosen_row = mat[chosen_idx]
        coeff = omega * scale
        for d in range(dim):
            expected_feat = sum(probs[i] * mat[i][d] for i in range(len(mat)))
            grad[d] += coeff * (expected_feat - chosen_row[d])
    return grad


def distill_from_traces(
    trace_path: Path,
    prior_weights: dict[str, Any],
    gamma: float = 0.995,
    l2_lambda: float = 0.02,
    loser_weight: float = 0.0,
    lr: float = 0.25,
    epochs: int = 250,
) -> dict[str, Any]:
    samples = _load_weighted_samples(trace_path, gamma, loser_weight)
    if not samples:
        return copy.deepcopy(prior_weights)
    w0 = _extract_prior_vector(prior_weights)
    w = list(w0)
    for _ in range(epochs):
        grad = _compute_gradient(w, w0, samples, l2_lambda)
        for d in range(len(w)):
            w[d] -= lr * grad[d]
    return _pack_weights(prior_weights, w)


BENCHMARK_MATCHUPS: tuple[tuple[str, str], ...] = (
    ("MASON", "WARRIOR"),
    ("FARMER", "SCRIBE"),
    ("PRIEST", "BREWER"),
    ("SCRIBE", "DIVINER"),
    ("UNCLASSED", "FARMER"),
    ("WARRIOR", "PRIEST"),
    ("SCRIBE", "MASON"),
    ("BREWER", "DIVINER"),
)


def _play_benchmark_game(
    w_p0: dict[str, Any],
    w_p1: dict[str, Any],
    seed: int,
    p0_cls: str = "MASON",
    p1_cls: str = "WARRIOR",
    max_steps: int = 450,
) -> tuple[Faction, int]:
    engine = UrEngine(seed=seed)
    engine.reset(p0_classes=[p0_cls], p1_classes=[p1_cls], seed=seed)
    rng_p0 = random.Random(seed * 3 + 1)
    rng_p1 = random.Random(seed * 3 + 2)
    steps = 0
    while not engine.is_game_over and steps < max_steps:
        engine.roll_dice()
        while not engine.is_game_over and steps < max_steps:
            legal = engine.get_legal_actions(engine.last_roll, engine.zeros_count)
            if not legal:
                engine.resolve_no_action()
                steps += 1
                break
            w = w_p0 if engine.current_faction == Faction.PLAYER else w_p1
            r = rng_p0 if engine.current_faction == Faction.PLAYER else rng_p1
            chosen = choose_action(engine, legal, w, r)
            assert chosen is not None
            engine.apply_action(chosen)
            steps += 1
            if chosen.action_type != "SCRIBE_REROLL":
                break
    p_won = engine.scores[Faction.PLAYER] >= engine.scores[Faction.ENEMY]
    return (Faction.PLAYER if p_won else Faction.ENEMY), steps


def benchmark_weights(
    candidate: dict[str, Any], baseline: dict[str, Any], games: int = 100, seed: int = 42
) -> dict[str, Any]:
    cand_wins = 0
    base_wins = 0
    total_steps = 0
    for g in range(games):
        cand_is_p0 = (g % 2) == 0
        c0, c1 = BENCHMARK_MATCHUPS[(g // 2) % len(BENCHMARK_MATCHUPS)]
        p0_cls, p1_cls = (c0, c1) if cand_is_p0 else (c1, c0)
        w_p0, w_p1 = (candidate, baseline) if cand_is_p0 else (baseline, candidate)
        winner, steps = _play_benchmark_game(w_p0, w_p1, seed + g, p0_cls=p0_cls, p1_cls=p1_cls)
        total_steps += steps
        if (cand_is_p0 and winner == Faction.PLAYER) or (not cand_is_p0 and winner == Faction.ENEMY):
            cand_wins += 1
        else:
            base_wins += 1
    winrate = cand_wins / max(1, games)
    return {
        "candidate_wins": cand_wins,
        "baseline_wins": base_wins,
        "winrate": winrate,
        "avg_steps": total_steps / max(1, games),
    }


def promote_weights(
    candidate: dict[str, Any],
    out_path: Path,
    game_weights_path: Path,
    winrate: float,
    sync_game: bool = False,
    force: bool = False,
) -> bool:
    validate_ai_weights(candidate)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(candidate, indent=2) + "\n"
    out_path.write_text(payload, encoding="utf-8")
    if sync_game and (winrate >= 0.50 or force):
        game_weights_path.parent.mkdir(parents=True, exist_ok=True)
        game_weights_path.write_text(payload, encoding="utf-8")
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill AiWeights v1.1 from MUSE traces")
    parser.add_argument("--traces", type=Path, default=Path("sim/logs/muse_traces.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("sim/exports/distilled_weights.json"))
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--l2", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--loser-weight", type=float, default=0.0)
    parser.add_argument("--benchmark-games", type=int, default=200)
    parser.add_argument("--benchmark-depth", type=int, default=0, help="Override search_depth during benchmark (0=keep)")
    parser.add_argument("--sync-game", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    prior = build_default_weights()
    candidate = distill_from_traces(
        args.traces,
        prior,
        gamma=args.gamma,
        l2_lambda=args.l2,
        loser_weight=args.loser_weight,
        lr=args.lr,
        epochs=args.epochs,
    )
    bench_cand = copy.deepcopy(candidate)
    bench_prior = copy.deepcopy(prior)
    if args.benchmark_depth in (1, 2):
        bench_cand["search_depth"] = args.benchmark_depth
        bench_prior["search_depth"] = args.benchmark_depth
    bench = benchmark_weights(bench_cand, bench_prior, games=args.benchmark_games, seed=42)
    game_path = Path(__file__).resolve().parents[1] / "game" / "data" / "ai_weights" / "default_weights.json"
    promoted = promote_weights(candidate, args.out, game_path, bench["winrate"], args.sync_game, args.force)
    print(json.dumps({"benchmark": bench, "promoted": promoted}, indent=2))


if __name__ == "__main__":
    main()
