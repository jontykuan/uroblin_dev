from __future__ import annotations

from ur_simulation import ALL_ROYAL_CLASSES, ActionData, Faction, PieceClass, UrEngine


def _format_tile_cell(env: UrEngine, tile_id: int) -> tuple[str, str]:
    tile = env.board[tile_id]
    r_icon = "*" if tile.is_rosette else " "
    top = f"[{tile_id:2d}{r_icon}] "
    occ = "   "
    if tile.occupant is not None:
        tag = "P" if tile.occupant.faction == Faction.PLAYER else "E"
        occ = f"{tag}#{tile.occupant.piece_idx}"
    tok = ("W" if env.walls.get(tile_id) else "") + ("F" if env.fake_rosettes.get(tile_id) else "")
    bot = f"[{occ}{tok:<2}]"
    return top, bot


def render_board(env: UrEngine) -> None:
    print("\n" + "=" * 64)
    print(f" SCORE -> PLAYER: {env.scores[Faction.PLAYER]}/7 | ENEMY: {env.scores[Faction.ENEMY]}/7")
    print("=" * 64)
    grid: list[list[int | None]] = [
        [0, 1, 2, 3, None, None, 12, 13],
        [4, 5, 6, 7, 8, 9, 10, 11],
        [14, 15, 16, 17, None, None, 18, 19],
    ]
    for row in grid:
        tops: list[str] = []
        bots: list[str] = []
        for tid in row:
            if tid is None:
                tops.append("       ")
                bots.append("       ")
            else:
                t, b = _format_tile_cell(env, tid)
                tops.append(t)
                bots.append(b)
        print("".join(tops))
        print("".join(bots))
    for faction in (Faction.PLAYER, Faction.ENEMY):
        waiting = sum(1 for p in env.pieces[faction] if p.position == -1)
        done = sum(1 for p in env.pieces[faction] if p.position == 14)
        print(
            f" [{faction.value}] staging={waiting} finished={done} "
            f"seeds={env.faction_seeds[faction]} scroll={env.faction_scrolls[faction]}"
        )


def format_action(env: UrEngine, act: ActionData) -> str:
    if act.action_type == "SCHOLAR_REROLL":
        return "SCHOLAR_REROLL (reroll 1 zero die)"
    if act.action_type == "DIVINER_RETREAT":
        return "DIVINER_RETREAT (all on-board diviners retreat 1)"
    if act.action_type == "SCRIBE_STORE":
        return f"SCRIBE_STORE (store roll={act.steps} into scroll)"
    piece = env.pieces[env.current_faction][act.piece_idx]
    if act.action_type == "WARRIOR_SNIPE":
        return f"WARRIOR_SNIPE piece #{act.piece_idx} -> tile {act.target_tile_id} (dist={act.steps})"
    extras = ""
    if act.use_scribe_scroll:
        extras += " [scroll]"
    if act.use_farmer_seeds > 0:
        extras += f" [+{act.use_farmer_seeds} seeds]"
    if act.place_mason_wall:
        extras += " [+WALL]"
    return f"MOVE piece #{act.piece_idx} ({piece.piece_class.value}) steps={act.steps}{extras}"


def _select_class(label: str, default_idx: int) -> PieceClass:
    print(f"\nSelect class for {label}:")
    for idx, cls in enumerate(ALL_ROYAL_CLASSES):
        print(f"  [{idx}] {cls.value}")
    raw = input(f"Enter 0-{len(ALL_ROYAL_CLASSES) - 1} (default {default_idx}): ").strip()
    if raw.isdigit() and 0 <= int(raw) < len(ALL_ROYAL_CLASSES):
        return ALL_ROYAL_CLASSES[int(raw)]
    return ALL_ROYAL_CLASSES[default_idx]


def play_cli_game() -> None:
    env = UrEngine()
    p0_cls = _select_class("PLAYER", 0)
    p1_cls = _select_class("ENEMY", 1)
    env.reset(p0_classes=[p0_cls], p1_classes=[p1_cls], boss_id=p1_cls.value)

    while not env.is_game_over:
        render_board(env)
        print(f"Turn {env.turn_number} | Current: {env.current_faction.value}")
        input("Press Enter to roll dice...")
        roll, zeros = env.roll_dice()
        print(f"Rolled: {roll} (zeros={zeros})")

        while not env.is_game_over:
            actions = env.get_legal_actions(env.last_roll, env.zeros_count)
            if not actions:
                print("No legal actions -> auto-pass.")
                env.resolve_no_action()
                break
            for i, act in enumerate(actions):
                print(f"  [{i}] {format_action(env, act)}")
            raw = input(f"Choose [0-{len(actions) - 1}]: ").strip()
            idx = int(raw) if raw.isdigit() and 0 <= int(raw) < len(actions) else 0
            chosen = actions[idx]
            events = env.apply_action(chosen)
            print("Events:", [e["type"] for e in events])
            if chosen.action_type != "SCHOLAR_REROLL":
                break

    winner = Faction.PLAYER if env.scores[Faction.PLAYER] >= 7 else Faction.ENEMY
    print(f"\nWinner: {winner.value}")
    render_board(env)


if __name__ == "__main__":
    play_cli_game()
