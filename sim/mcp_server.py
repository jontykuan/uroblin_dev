from __future__ import annotations

from typing import Any

from ur_simulation import ActionData, UrEngine

_MATCHES: dict[str, UrEngine] = {}
_MATCH_COUNTER = 0


def _get_engine(match_id: str) -> UrEngine | None:
    return _MATCHES.get(match_id)


def new_match(
    p0_classes: list[str] | None = None,
    p1_classes: list[str] | None = None,
    seed: int = 0,
    is_king_boss: bool = False,
) -> dict[str, Any]:
    global _MATCH_COUNTER
    _MATCH_COUNTER += 1
    match_id = f"match_{_MATCH_COUNTER}"
    engine = UrEngine(seed=seed)
    boss_id = "KING" if is_king_boss else (p1_classes[0].upper() if p1_classes else "UNCLASSED")
    snap = engine.reset(
        p0_classes=list(p0_classes or []),
        p1_classes=list(p1_classes or []),
        boss_id=boss_id,
        is_king_boss=is_king_boss,
        seed=seed,
    )
    _MATCHES[match_id] = engine
    return {"match_id": match_id, "snapshot": snap}


def roll_dice(match_id: str) -> dict[str, Any]:
    engine = _get_engine(match_id)
    if engine is None:
        return {"error": "INVALID_MATCH_ID"}
    roll, zeros = engine.roll_dice()
    return {"roll": roll, "zeros_count": zeros, "snapshot": engine.to_snapshot()}


def get_legal_actions(match_id: str) -> dict[str, Any]:
    engine = _get_engine(match_id)
    if engine is None:
        return {"error": "INVALID_MATCH_ID"}
    actions = engine.get_legal_actions(engine.last_roll, engine.zeros_count)
    return {"actions": [a.to_dict() for a in actions]}


def apply_action(match_id: str, action_idx: int) -> dict[str, Any]:
    engine = _get_engine(match_id)
    if engine is None:
        return {"error": "INVALID_MATCH_ID"}
    actions: list[ActionData] = engine.get_legal_actions(engine.last_roll, engine.zeros_count)
    if action_idx < 0 or action_idx >= len(actions):
        return {"error": "INVALID_ACTION_INDEX"}
    events = engine.apply_action(actions[action_idx])
    return {"events": events, "snapshot": engine.to_snapshot()}


def resolve_no_action(match_id: str) -> dict[str, Any]:
    engine = _get_engine(match_id)
    if engine is None:
        return {"error": "INVALID_MATCH_ID"}
    events = engine.resolve_no_action()
    return {"events": events, "snapshot": engine.to_snapshot()}


def get_snapshot(match_id: str) -> dict[str, Any]:
    engine = _get_engine(match_id)
    if engine is None:
        return {"error": "INVALID_MATCH_ID"}
    return {"snapshot": engine.to_snapshot()}
