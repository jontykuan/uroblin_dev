from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol

from ai_evaluator import choose_action, extract_action_state_features
from export_weights import build_default_weights
from ur_simulation import ALL_ROYAL_CLASSES, ActionData, Faction, PieceClass, UrEngine

SKILL_EVENT_TYPES: frozenset[str] = frozenset({
    "WALL_PLACE",
    "WALL_BREAK",
    "SNIPE",
    "BREW_DEBUFF",
    "FAKE_ROSETTE_SPAWN",
    "FAKE_ROSETTE_CONSUME",
    "REROLL",
    "SCRIBE_STORE",
    "DIVINER_RETREAT",
})


class Agent(Protocol):
    def select_action(self, board_text: str, legal_labels: list[str], snapshot: dict[str, Any]) -> int: ...


class RandomAgent:
    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def select_action(self, board_text: str, legal_labels: list[str], snapshot: dict[str, Any]) -> int:
        return self._rng.randrange(len(legal_labels))


class HeuristicAgent:
    def __init__(self, weights: dict[str, Any] | None = None, seed: int = 0) -> None:
        self.weights = weights or build_default_weights()
        self._rng = random.Random(seed)

    def select_action(self, board_text: str, legal_labels: list[str], snapshot: dict[str, Any]) -> int:
        engine = UrEngine.from_snapshot(snapshot)
        legal = engine.get_legal_actions(engine.last_roll, engine.zeros_count)
        chosen = choose_action(engine, legal, self.weights, self._rng)
        if chosen is None:
            return 0
        try:
            return legal.index(chosen)
        except ValueError:
            return 0


def _parse_action_index(raw: str, count: int) -> int | None:
    match = re.search(r"-?\d+", raw.strip())
    if match is None:
        return None
    idx = int(match.group(0))
    return idx if 0 <= idx < count else None


class OpenAiHttpAgent:
    def __init__(
        self,
        endpoint: str,
        api_key: str = "",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
        transport: Callable[[str], str] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._transport = transport

    def _call_http(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    def select_action(self, board_text: str, legal_labels: list[str], snapshot: dict[str, Any]) -> int:
        options = "\n".join(f"[{i}] {lbl}" for i, lbl in enumerate(legal_labels))
        prompt = f"{board_text}\nLegal actions:\n{options}\nReply with integer index only."
        for attempt in range(3):
            try:
                raw = self._transport(prompt) if self._transport is not None else self._call_http(prompt)
                parsed = _parse_action_index(raw, len(legal_labels))
                if parsed is not None:
                    return parsed
            except Exception:
                pass
            prompt = f"Invalid index (attempt {attempt + 1}). Choose 0..{len(legal_labels) - 1}."
        return 0


class CmdJsonAgent:
    def __init__(self, cmd: list[str], timeout: float = 30.0) -> None:
        self.cmd = cmd
        self.timeout = timeout

    def select_action(self, board_text: str, legal_labels: list[str], snapshot: dict[str, Any]) -> int:
        payload = json.dumps({"board_text": board_text, "legal_labels": legal_labels, "snapshot": snapshot})
        try:
            proc = subprocess.run(self.cmd, input=payload, text=True, capture_output=True, timeout=self.timeout)
            parsed = _parse_action_index(proc.stdout, len(legal_labels))
            return parsed if parsed is not None else 0
        except Exception:
            return 0


def _format_action_label(action: ActionData) -> str:
    if action.action_type != "MOVE":
        return f"{action.action_type}(p={action.piece_idx},s={action.steps},t={action.target_tile_id})"
    flags = f"sd={action.use_farmer_seeds},sc={int(action.use_scribe_scroll)},w={int(action.place_mason_wall)}"
    return f"MOVE(p={action.piece_idx},s={action.steps},{flags})"


def _format_board_text(engine: UrEngine) -> str:
    p_score = engine.scores[Faction.PLAYER]
    e_score = engine.scores[Faction.ENEMY]
    return f"Turn {engine.turn_number} | {engine.current_faction.value} | Score P:{p_score} E:{e_score}"


def _build_pairings(suite: str) -> list[tuple[list[str], list[str], bool]]:
    royal_names = [c.value for c in ALL_ROYAL_CLASSES]
    if suite == "vanilla_vs_all":
        return [([PieceClass.UNCLASSED.value], [cls], False) for cls in royal_names]
    if suite == "class_round_robin":
        return [([a], [b], False) for a, b in itertools.combinations(royal_names, 2)]
    if suite == "king_challenge":
        return [([cls], ["KING"], True) for cls in royal_names]
    if suite == "all":
        return (
            _build_pairings("vanilla_vs_all")
            + _build_pairings("class_round_robin")
            + _build_pairings("king_challenge")
        )
    raise ValueError(f"Unknown suite: {suite}")


def _play_single_match(
    match_id: str,
    suite: str,
    p0_classes: list[str],
    p1_classes: list[str],
    is_king_boss: bool,
    seed: int,
    agent_p0: Agent,
    agent_p1: Agent,
    class_weights: dict[str, Any],
    max_steps: int = 450,
) -> dict[str, Any]:
    engine = UrEngine(seed=seed)
    engine.reset(
        p0_classes=p0_classes,
        p1_classes=[] if is_king_boss else p1_classes,
        boss_id="KING" if is_king_boss else p1_classes[0],
        is_king_boss=is_king_boss,
        seed=seed,
    )
    decisions: list[dict[str, Any]] = []
    skill_counts: dict[str, int] = {}
    total_steps = 0

    while not engine.is_game_over and total_steps < max_steps:
        engine.roll_dice()
        while not engine.is_game_over and total_steps < max_steps:
            legal = engine.get_legal_actions(engine.last_roll, engine.zeros_count)
            if not legal:
                engine.resolve_no_action()
                total_steps += 1
                break
            snap = engine.to_snapshot()
            labels = [_format_action_label(a) for a in legal]
            legal_feats = [extract_action_state_features(engine, a, class_weights) for a in legal]
            active_agent = agent_p0 if engine.current_faction == Faction.PLAYER else agent_p1
            chosen_idx = active_agent.select_action(_format_board_text(engine), labels, snap)
            if chosen_idx < 0 or chosen_idx >= len(legal):
                chosen_idx = 0
            chosen_act = legal[chosen_idx]
            faction_val = engine.current_faction.value
            events = engine.apply_action(chosen_act)
            ev_types = [str(e["type"]) for e in events]
            for et in ev_types:
                if et in SKILL_EVENT_TYPES:
                    skill_counts[et] = skill_counts.get(et, 0) + 1
            decisions.append({
                "turn": engine.turn_number,
                "faction": faction_val,
                "roll": engine.last_roll,
                "zeros_count": engine.zeros_count,
                "chosen_idx": chosen_idx,
                "legal_features": legal_feats,
                "chosen_label": labels[chosen_idx],
                "event_types": ev_types,
            })
            total_steps += 1
            if chosen_act.action_type != "SCRIBE_REROLL":
                break

    if engine.scores[Faction.PLAYER] >= 7:
        winner = Faction.PLAYER.value
    elif engine.scores[Faction.ENEMY] >= 7:
        winner = Faction.ENEMY.value
    else:
        p_ahead = engine.scores[Faction.PLAYER] >= engine.scores[Faction.ENEMY]
        winner = Faction.PLAYER.value if p_ahead else Faction.ENEMY.value

    return {
        "match_id": match_id,
        "suite": suite,
        "p0_classes": p0_classes,
        "p1_classes": p1_classes,
        "is_king_boss": is_king_boss,
        "seed": seed,
        "winner": winner,
        "final_scores": {
            Faction.PLAYER.value: int(engine.scores[Faction.PLAYER]),
            Faction.ENEMY.value: int(engine.scores[Faction.ENEMY]),
        },
        "truncated": not engine.is_game_over,
        "total_turns": engine.turn_number,
        "total_steps": total_steps,
        "skill_counts": skill_counts,
        "decisions": decisions,
    }


def _render_summary_md(records: list[dict[str, Any]]) -> str:
    pair_stats: dict[str, dict[str, Any]] = {}
    agg_skills: dict[str, int] = {}
    for rec in records:
        key = f"{rec['p0_classes'][0]} vs {rec['p1_classes'][0]}"
        st = pair_stats.setdefault(key, {"games": 0, "p0_wins": 0, "steps": 0, "turns": 0})
        st["games"] += 1
        st["p0_wins"] += 1 if rec["winner"] == Faction.PLAYER.value else 0
        st["steps"] += int(rec["total_steps"])
        st["turns"] += int(rec["total_turns"])
        for sk, cnt in rec["skill_counts"].items():
            agg_skills[sk] = agg_skills.get(sk, 0) + int(cnt)

    lines = [
        "# MUSE Arena Summary",
        "",
        "| Matchup | Games | P0 Winrate | Avg Steps | Avg Turns |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for key, st in pair_stats.items():
        wr = 100.0 * st["p0_wins"] / max(1, st["games"])
        avg_s = st["steps"] / max(1, st["games"])
        avg_t = st["turns"] / max(1, st["games"])
        lines.append(f"| {key} | {st['games']} | {wr:.1f}% | {avg_s:.1f} | {avg_t:.1f} |")

    lines.extend(["", "## Skill Trigger Counts", ""])
    for sk, cnt in sorted(agg_skills.items()):
        lines.append(f"- `{sk}`: {cnt}")

    lines.extend(["", "## Match Transcripts", ""])
    for rec in records:
        lines.append(
            f"### {rec['match_id']} ({rec['p0_classes'][0]} vs {rec['p1_classes'][0]}, "
            f"winner={rec['winner']}, total_steps={rec['total_steps']})"
        )
        for i, dec in enumerate(rec["decisions"], start=1):
            lines.append(
                f"- T{i:02d} [{dec['faction']}] roll={dec['roll']} -> {dec['chosen_label']} "
                f"events={dec['event_types']}"
            )
    return "\n".join(lines) + "\n"


def run_suite(
    suite: str,
    games_per_pair: int,
    agent_p0: Agent,
    agent_p1: Agent,
    trace_path: Path,
    report_path: Path,
    base_seed: int = 42,
) -> dict[str, Any]:
    pairings = _build_pairings(suite)
    class_weights = build_default_weights()["class_weights"]
    records: list[dict[str, Any]] = []
    match_num = 0

    for p0_cls, p1_cls, is_king in pairings:
        for _g in range(games_per_pair):
            match_num += 1
            swap = (not is_king) and (_g % 2 == 1)
            c0, c1 = (p1_cls, p0_cls) if swap else (p0_cls, p1_cls)
            a0, a1 = (agent_p1, agent_p0) if swap else (agent_p0, agent_p1)
            rec = _play_single_match(
                match_id=f"{suite}_{match_num:03d}",
                suite=suite,
                p0_classes=c0,
                p1_classes=c1,
                is_king_boss=is_king,
                seed=base_seed + match_num,
                agent_p0=a0,
                agent_p1=a1,
                class_weights=class_weights,
            )
            records.append(rec)

    trace_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    report_path.write_text(_render_summary_md(records), encoding="utf-8")
    return {
        "suite": suite,
        "total_matches": len(records),
        "trace_path": str(trace_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous MUSE VM Arena")
    parser.add_argument(
        "--suite",
        default="vanilla_vs_all",
        choices=["vanilla_vs_all", "class_round_robin", "king_challenge", "all"],
    )
    parser.add_argument("--games-per-pair", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--traces", type=Path, default=Path("sim/logs/muse_traces.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("sim/reports/muse_summary.md"))
    args = parser.parse_args()
    w = build_default_weights()
    res = run_suite(
        args.suite,
        args.games_per_pair,
        HeuristicAgent(w, args.seed),
        HeuristicAgent(w, args.seed + 1),
        args.traces,
        args.report,
        args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
