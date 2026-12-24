from __future__ import annotations

import random
from typing import Any

from ur_simulation import (
    FINISH_POS,
    ROSETTE_TILES,
    TILE_COORDS,
    WIN_SCORE,
    ActionData,
    Faction,
    PieceClass,
    UrEngine,
)

DICE_PROBS: tuple[float, float, float, float, float] = (
    1.0 / 16.0,
    4.0 / 16.0,
    6.0 / 16.0,
    4.0 / 16.0,
    1.0 / 16.0,
)
TERMINAL_WIN_SCORE: float = 1000.0

GLOBAL_WEIGHT_KEYS: tuple[str, ...] = (
    "capture_special",
    "capture_unclassed",
    "land_rosette",
    "land_fake_rosette",
    "finish_piece",
    "advance_progress",
    "enter_board",
    "place_wall",
    "warrior_snipe",
    "scribe_store",
    "use_seed_cost",
    "brewer_hit_enemy",
    "brewer_hit_ally",
    "scholar_reroll",
)

STATE_WEIGHT_KEYS: tuple[str, ...] = (
    "threatened_prob",
    "rosette_control",
    "race_progress_diff",
    "resource_bank",
    "wall_intercept",
    "attack_pressure",
)


def _clone_apply(engine: UrEngine, action: ActionData, rng_die: int | None = None) -> UrEngine:
    cloned = UrEngine.from_snapshot(engine.to_snapshot())
    cloned.apply_action(action, rng_die=rng_die)
    return cloned


def _attacker_threat_on_tile(
    engine: UrEngine, atk: Faction, tile_d: int
) -> float:
    atk_path = engine.paths[atk]
    rd, cd = TILE_COORDS[tile_d]
    total = 0.0
    for a in engine.pieces[atk]:
        if a.position < -1 or a.position >= FINISH_POS:
            continue
        for dist in range(1, 5):
            pos = a.position + dist
            if 0 <= pos < FINISH_POS and atk_path[pos] == tile_d:
                total += DICE_PROBS[dist]
        if a.piece_class == PieceClass.WARRIOR and a.position >= 0:
            tile_a = atk_path[a.position]
            if tile_a in ROSETTE_TILES:
                ra, ca = TILE_COORDS[tile_a]
                md = abs(ra - rd) + abs(ca - cd)
                if 1 <= md <= 4 and not engine._is_snipe_blocked_by_wall(tile_a, tile_d):
                    total += DICE_PROBS[md]
    return total


def capture_prob(engine: UrEngine, atk: Faction, dfd: Faction) -> float:
    dfd_path = engine.paths[dfd]
    total = 0.0
    for d in engine.pieces[dfd]:
        if d.position < 0 or d.position >= FINISH_POS:
            continue
        tile_d = dfd_path[d.position]
        if tile_d in ROSETTE_TILES:
            continue
        total += _attacker_threat_on_tile(engine, atk, tile_d)
    return total


def _rosette_control_for(engine: UrEngine, faction: Faction, class_weights: dict[str, Any]) -> float:
    path = engine.paths[faction]
    total = 0.0
    for p in engine.pieces[faction]:
        if 0 <= p.position < FINISH_POS and path[p.position] in ROSETTE_TILES:
            total += float(class_weights[p.piece_class.value]["rosette_bonus"])
    return total


def _count_wall_intercepts(engine: UrEngine, wall_owner: Faction, runner: Faction) -> int:
    runner_path = engine.paths[runner]
    count = 0
    for p in engine.pieces[runner]:
        if p.position < 0 or p.position >= FINISH_POS:
            continue
        for dist in range(1, 5):
            pos = p.position + dist
            if pos >= FINISH_POS:
                break
            tid = runner_path[pos]
            if any(w.owner_faction == wall_owner.value for w in engine.walls.get(tid, [])):
                count += 1
    return count


def state_features(
    engine: UrEngine, root_faction: Faction, class_weights: dict[str, Any]
) -> dict[str, float]:
    opp = root_faction.opponent()
    root_progress = sum(p.position + 1 for p in engine.pieces[root_faction])
    opp_progress = sum(p.position + 1 for p in engine.pieces[opp])
    root_bank = engine.faction_seeds[root_faction] + 0.5 * (engine.faction_scrolls[root_faction] or 0)
    opp_bank = engine.faction_seeds[opp] + 0.5 * (engine.faction_scrolls[opp] or 0)
    return {
        "threatened_prob": capture_prob(engine, opp, root_faction),
        "rosette_control": _rosette_control_for(engine, root_faction, class_weights)
        - _rosette_control_for(engine, opp, class_weights),
        "race_progress_diff": (root_progress - opp_progress) / 14.0,
        "resource_bank": float(root_bank - opp_bank),
        "wall_intercept": float(
            _count_wall_intercepts(engine, root_faction, opp)
            - _count_wall_intercepts(engine, opp, root_faction)
        ),
        "attack_pressure": capture_prob(engine, root_faction, opp),
    }


def _brewer_jump_counts(
    engine: UrEngine, faction: Faction, old_pos: int, new_pos: int
) -> tuple[float, float]:
    path = engine.paths[faction]
    hit_enemy = 0.0
    hit_ally = 0.0
    for pos in range(old_pos + 1, min(new_pos, FINISH_POS)):
        occ = engine.board[path[pos]].occupant
        if occ is None:
            continue
        if occ.faction != faction:
            hit_enemy += 1.0
        else:
            hit_ally += 1.0
    return hit_enemy, hit_ally


def _move_action_features(engine: UrEngine, action: ActionData, feats: dict[str, float]) -> dict[str, float]:
    faction = engine.current_faction
    piece = engine.pieces[faction][action.piece_idx]
    path = engine.paths[faction]
    new_pos = piece.position + action.steps
    feats["advance_progress"] = float(action.steps)
    feats["use_seed_cost"] = float(action.use_farmer_seeds)
    if piece.position == -1:
        feats["enter_board"] = 1.0
    if action.place_mason_wall:
        feats["place_wall"] = 1.0
    if piece.piece_class == PieceClass.BREWER:
        he, ha = _brewer_jump_counts(engine, faction, piece.position, new_pos)
        feats["brewer_hit_enemy"] = he
        feats["brewer_hit_ally"] = ha
    if new_pos == FINISH_POS:
        feats["finish_piece"] = 1.0
        return feats
    tid = path[new_pos]
    occ = engine.board[tid].occupant
    if occ is not None and occ.faction != faction:
        key = "capture_special" if occ.piece_class != PieceClass.UNCLASSED else "capture_unclassed"
        feats[key] = 1.0
    if tid in ROSETTE_TILES:
        feats["land_rosette"] = 1.0
    if faction.value in engine.fake_rosettes.get(tid, []):
        feats["land_fake_rosette"] = 1.0
    return feats


def action_features(engine: UrEngine, action: ActionData) -> dict[str, float]:
    feats: dict[str, float] = {k: 0.0 for k in GLOBAL_WEIGHT_KEYS}
    if action.action_type == "SCRIBE_REROLL":
        feats["scholar_reroll"] = 1.0
        return feats
    if action.action_type == "WARRIOR_SNIPE":
        feats["warrior_snipe"] = 1.0
        victim = engine.board[action.target_tile_id].occupant
        is_spec = victim is not None and victim.piece_class != PieceClass.UNCLASSED
        feats["capture_special" if is_spec else "capture_unclassed"] = 1.0
        return feats
    if action.action_type == "MASON_WALL":
        feats["place_wall"] = 1.0
        return feats
    return _move_action_features(engine, action, feats)


def extract_action_state_features(
    engine: UrEngine, action: ActionData, class_weights: dict[str, Any]
) -> dict[str, float]:
    root = engine.current_faction
    a_feats = action_features(engine, action)
    if action.action_type == "SCRIBE_REROLL":
        f0 = state_features(_clone_apply(engine, action, rng_die=0), root, class_weights)
        f1 = state_features(_clone_apply(engine, action, rng_die=1), root, class_weights)
        s_feats = {k: 0.5 * (f0[k] + f1[k]) for k in STATE_WEIGHT_KEYS}
    else:
        s_feats = state_features(_clone_apply(engine, action), root, class_weights)
    return {**a_feats, **s_feats}


def evaluate_state(engine: UrEngine, root_faction: Faction, weights: dict[str, Any]) -> float:
    if engine.is_game_over:
        return TERMINAL_WIN_SCORE if engine.scores[root_faction] >= WIN_SCORE else -TERMINAL_WIN_SCORE
    s_feats = state_features(engine, root_faction, weights["class_weights"])
    s_weights = weights["state_weights"]
    return sum(float(s_weights[k]) * s_feats[k] for k in STATE_WEIGHT_KEYS)


def _action_score(engine: UrEngine, action: ActionData, weights: dict[str, Any]) -> float:
    a_feats = action_features(engine, action)
    g_weights = weights["global_weights"]
    total = sum(float(g_weights[k]) * a_feats[k] for k in GLOBAL_WEIGHT_KEYS)
    if action.action_type == "MOVE":
        piece = engine.pieces[engine.current_faction][action.piece_idx]
        if piece.position + action.steps < FINISH_POS:
            total += float(weights["class_weights"][piece.piece_class.value]["priority"])
    return total


def _ply2_branch(s1: UrEngine, roll: int, root_faction: Faction, weights: dict[str, Any]) -> float:
    branch_eng = UrEngine.from_snapshot(s1.to_snapshot())
    branch_eng.last_roll = roll
    branch_eng.zeros_count = 4 - roll
    legal = branch_eng.get_legal_actions(roll, 4 - roll)
    if not legal:
        branch_eng.resolve_no_action()
        return evaluate_state(branch_eng, root_faction, weights)
    is_max = branch_eng.current_faction == root_faction
    best = float("-inf") if is_max else float("inf")
    for act in legal:
        val = (
            evaluate_state(branch_eng, root_faction, weights)
            if act.action_type == "SCRIBE_REROLL"
            else evaluate_state(_clone_apply(branch_eng, act), root_faction, weights)
        )
        if (is_max and val > best) or (not is_max and val < best):
            best = val
    return best


def score_action(engine: UrEngine, action: ActionData, weights: dict[str, Any]) -> float:
    root = engine.current_faction
    act_s = _action_score(engine, action, weights)
    if action.action_type == "SCRIBE_REROLL":
        v0 = evaluate_state(_clone_apply(engine, action, rng_die=0), root, weights)
        v1 = evaluate_state(_clone_apply(engine, action, rng_die=1), root, weights)
        return act_s + 0.5 * v0 + 0.5 * v1
    s1 = _clone_apply(engine, action)
    if int(weights["search_depth"]) == 1 or s1.is_game_over:
        return act_s + evaluate_state(s1, root, weights)
    expected = sum(DICE_PROBS[r] * _ply2_branch(s1, r, root, weights) for r in range(5))
    return act_s + expected


def choose_action(
    engine: UrEngine,
    legal_actions: list[ActionData],
    weights: dict[str, Any],
    rng: random.Random | None = None,
) -> ActionData | None:
    if not legal_actions:
        return None
    noise = float(weights.get("noise", 0.0))
    best = legal_actions[0]
    best_score = float("-inf")
    for act in legal_actions:
        s = score_action(engine, act, weights)
        if noise > 0.0 and rng is not None:
            s += rng.uniform(-noise, noise)
        if s > best_score:
            best_score = s
            best = act
    return best
