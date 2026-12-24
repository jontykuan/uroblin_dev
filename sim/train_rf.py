from __future__ import annotations

import random
from typing import Any

from ur_simulation import ActionData, Faction, PieceClass, UrEngine


def _extract_features(snap: dict[str, Any], action: ActionData, roll: int) -> list[int]:
    feats = [
        roll,
        action.piece_idx,
        action.steps,
        int(action.action_type == "WARRIOR_SNIPE"),
        int(action.use_farmer_seeds),
        int(action.use_scribe_scroll),
        int(action.place_mason_wall),
    ]
    for f in (Faction.PLAYER.value, Faction.ENEMY.value):
        positions = [int(p["position"]) for p in snap["pieces"][f][:7]]
        feats.extend(positions)
    feats.extend([int(snap["scores"]["PLAYER"]), int(snap["scores"]["ENEMY"])])
    return feats


def run_self_play_batch(
    p0_class: PieceClass = PieceClass.MASON,
    p1_class: PieceClass = PieceClass.WARRIOR,
    num_games: int = 20,
    seed: int = 42,
) -> dict[str, int]:
    rng = random.Random(seed)
    wins = {Faction.PLAYER.value: 0, Faction.ENEMY.value: 0, "DRAW": 0}
    for g in range(num_games):
        env = UrEngine(seed=seed + g)
        env.reset(p0_classes=[p0_class], p1_classes=[p1_class], seed=seed + g)
        steps = 0
        while not env.is_game_over and steps < 400:
            roll, zeros = env.roll_dice()
            actions = env.get_legal_actions(roll, zeros)
            if not actions:
                env.resolve_no_action()
            else:
                act = rng.choice(actions)
                _extract_features(env.to_snapshot(), act, roll)
                env.apply_action(act)
            steps += 1
        if env.scores[Faction.PLAYER] >= 7:
            wins[Faction.PLAYER.value] += 1
        elif env.scores[Faction.ENEMY] >= 7:
            wins[Faction.ENEMY.value] += 1
        else:
            wins["DRAW"] += 1
    return wins


if __name__ == "__main__":
    results = run_self_play_batch(PieceClass.MASON, PieceClass.WARRIOR, num_games=20)
    print("Self-play summary:", results)
