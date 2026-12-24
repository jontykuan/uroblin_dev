from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class Faction(str, Enum):
    PLAYER = "PLAYER"
    ENEMY = "ENEMY"

    def opponent(self) -> Faction:
        return Faction.ENEMY if self == Faction.PLAYER else Faction.PLAYER


class PieceClass(str, Enum):
    UNCLASSED = "UNCLASSED"
    MASON = "MASON"
    WARRIOR = "WARRIOR"
    PRIEST = "PRIEST"
    SCRIBE = "SCRIBE"
    FARMER = "FARMER"
    BREWER = "BREWER"
    DIVINER = "DIVINER"


ALL_ROYAL_CLASSES: tuple[PieceClass, ...] = (
    PieceClass.MASON,
    PieceClass.WARRIOR,
    PieceClass.PRIEST,
    PieceClass.SCRIBE,
    PieceClass.FARMER,
    PieceClass.BREWER,
    PieceClass.DIVINER,
)

ROSETTE_TILES: frozenset[int] = frozenset({0, 7, 12, 14, 18})

PATHS: dict[Faction, tuple[int, ...]] = {
    Faction.PLAYER: (3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
    Faction.ENEMY: (17, 16, 15, 14, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19),
}

TILE_COORDS: dict[int, tuple[int, int]] = {
    0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (0, 3), 12: (0, 6), 13: (0, 7),
    4: (1, 0), 5: (1, 1), 6: (1, 2), 7: (1, 3), 8: (1, 4), 9: (1, 5), 10: (1, 6), 11: (1, 7),
    14: (2, 0), 15: (2, 1), 16: (2, 2), 17: (2, 3), 18: (2, 6), 19: (2, 7),
}

FINISH_POS = 14
WIN_SCORE = 7


def _coerce_class(raw: PieceClass | str) -> PieceClass:
    if isinstance(raw, PieceClass):
        return raw
    return PieceClass(raw.upper())


@dataclass
class WallToken:
    owner_faction: str
    owner_piece_idx: int
    lifetime: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_faction": self.owner_faction,
            "owner_piece_idx": self.owner_piece_idx,
            "lifetime": self.lifetime,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WallToken:
        return cls(
            owner_faction=str(data["owner_faction"]),
            owner_piece_idx=int(data["owner_piece_idx"]),
            lifetime=int(data["lifetime"]),
        )


@dataclass
class PieceData:
    piece_idx: int
    roster_id: str
    faction: Faction
    piece_class: PieceClass
    position: int = -1
    mason_walls_placed: int = 0
    brewer_modifier: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "piece_idx": self.piece_idx,
            "roster_id": self.roster_id,
            "faction": self.faction.value,
            "piece_class": self.piece_class.value,
            "position": self.position,
            "mason_walls_placed": self.mason_walls_placed,
            "brewer_modifier": self.brewer_modifier,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PieceData:
        return cls(
            piece_idx=int(data["piece_idx"]),
            roster_id=str(data.get("roster_id", "")),
            faction=Faction(data["faction"]),
            piece_class=PieceClass(data["piece_class"]),
            position=int(data["position"]),
            mason_walls_placed=int(data.get("mason_walls_placed", 0)),
            brewer_modifier=int(data.get("brewer_modifier", 0)),
        )


@dataclass(frozen=True)
class ActionData:
    action_type: str
    piece_idx: int = -1
    steps: int = 0
    target_tile_id: int = -1
    use_farmer_seeds: int = 0
    use_scribe_scroll: bool = False
    place_mason_wall: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionData:
        return cls(
            action_type=str(data["action_type"]),
            piece_idx=int(data.get("piece_idx", -1)),
            steps=int(data.get("steps", 0)),
            target_tile_id=int(data.get("target_tile_id", -1)),
            use_farmer_seeds=int(data.get("use_farmer_seeds", 0)),
            use_scribe_scroll=bool(data.get("use_scribe_scroll", False)),
            place_mason_wall=bool(data.get("place_mason_wall", False)),
        )


@dataclass
class Tile:
    tile_id: int
    is_rosette: bool = False
    occupant: PieceData | None = None


def _build_faction_pieces(
    faction: Faction,
    classes: list[PieceClass | str] | None,
    roster_ids: list[str] | None,
    is_king_boss: bool,
) -> list[PieceData]:
    if is_king_boss and faction == Faction.ENEMY:
        return [
            PieceData(piece_idx=i, roster_id="", faction=faction, piece_class=cls)
            for i, cls in enumerate(ALL_ROYAL_CLASSES)
        ]

    resolved = [_coerce_class(c) for c in (classes or [])]
    r_ids = list(roster_ids or [])
    if len(resolved) == 1 and not r_ids:
        single = resolved[0]
        if single == PieceClass.UNCLASSED:
            slot_classes = [PieceClass.UNCLASSED] * 7
        else:
            slot_classes = [PieceClass.UNCLASSED] * 5 + [single, single]
        return [
            PieceData(piece_idx=i, roster_id="", faction=faction, piece_class=c)
            for i, c in enumerate(slot_classes)
        ]

    slot_classes = (resolved + [PieceClass.UNCLASSED] * 7)[:7]
    return [
        PieceData(
            piece_idx=i,
            roster_id=r_ids[i] if i < len(r_ids) else "",
            faction=faction,
            piece_class=c,
        )
        for i, c in enumerate(slot_classes)
    ]


class UrEngine:
    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)
        self.paths = PATHS
        self.tile_coords = TILE_COORDS
        self.board: dict[int, Tile] = {}
        self.pieces: dict[Faction, list[PieceData]] = {}
        self.walls: dict[int, list[WallToken]] = {}
        self.fake_rosettes: dict[int, list[str]] = {}
        self.boss_id: str = "UNCLASSED"
        self.turn_number: int = 0
        self.current_faction: Faction = Faction.PLAYER
        self.is_extra_turn: bool = False
        self.last_roll: int = 0
        self.zeros_count: int = 0
        self.scholar_reroll_used: bool = False
        self.is_king_boss: bool = False
        self.max_on_board: int = 7
        self.in_match_roster: list[str] = []
        self.faction_seeds: dict[Faction, int] = {Faction.PLAYER: 0, Faction.ENEMY: 0}
        self.faction_scrolls: dict[Faction, int | None] = {Faction.PLAYER: None, Faction.ENEMY: None}
        self.scores: dict[Faction, int] = {Faction.PLAYER: 0, Faction.ENEMY: 0}
        self.captured_this_match: list[str] = []
        self.enemy_captured_total: int = 0
        self.is_game_over: bool = False
        self.reset()

    def reset(
        self,
        p0_classes: list[PieceClass | str] | None = None,
        p1_classes: list[PieceClass | str] | None = None,
        boss_id: str = "UNCLASSED",
        is_king_boss: bool = False,
        in_match_roster: list[str] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        if seed is not None:
            self._rng = random.Random(seed)
        self.board = {i: Tile(tile_id=i, is_rosette=(i in ROSETTE_TILES)) for i in range(20)}
        self.walls = {}
        self.fake_rosettes = {}
        self.boss_id = boss_id
        self.is_king_boss = is_king_boss
        self.max_on_board = 7
        self.in_match_roster = list(in_match_roster or [])
        self.pieces = {
            Faction.PLAYER: _build_faction_pieces(Faction.PLAYER, p0_classes, self.in_match_roster, False),
            Faction.ENEMY: _build_faction_pieces(Faction.ENEMY, p1_classes, None, is_king_boss),
        }
        self.turn_number = 0
        self.current_faction = Faction.PLAYER
        self.is_extra_turn = False
        self.last_roll = 0
        self.zeros_count = 0
        self.scholar_reroll_used = False
        self.faction_seeds = {Faction.PLAYER: 0, Faction.ENEMY: 0}
        self.faction_scrolls = {Faction.PLAYER: None, Faction.ENEMY: None}
        self.scores = {Faction.PLAYER: 0, Faction.ENEMY: 0}
        self.captured_this_match = []
        self.enemy_captured_total = 0
        self.is_game_over = False
        return self.to_snapshot()

    def _on_board_count(self, faction: Faction) -> int:
        return sum(1 for p in self.pieces[faction] if 0 <= p.position < FINISH_POS)

    def _tick_walls(self, faction: Faction) -> None:
        for tile_id in list(self.walls.keys()):
            remaining: list[WallToken] = []
            for wall in self.walls[tile_id]:
                if wall.owner_faction != faction.value:
                    remaining.append(wall)
                    continue
                wall.lifetime -= 1
                if wall.lifetime > 0:
                    remaining.append(wall)
                else:
                    owner = self.pieces[faction][wall.owner_piece_idx]
                    owner.mason_walls_placed = max(0, owner.mason_walls_placed - 1)
            if remaining:
                self.walls[tile_id] = remaining
            else:
                del self.walls[tile_id]

    def _grant_farmer_seeds(self, faction: Faction) -> None:
        path = self.paths[faction]
        surviving = sum(
            1
            for p in self.pieces[faction]
            if p.piece_class == PieceClass.FARMER
            and 0 <= p.position < FINISH_POS
            and self.board[path[p.position]].is_rosette
        )
        if surviving > 0:
            self.faction_seeds[faction] = min(2, self.faction_seeds[faction] + surviving)

    def _begin_normal_turn(self) -> None:
        self._grant_farmer_seeds(self.current_faction)
        self.scholar_reroll_used = False

    def roll_dice(self, rng_override: list[int] | None = None) -> tuple[int, int]:
        if not self.is_extra_turn:
            self._begin_normal_turn()
        dice = list(rng_override) if rng_override is not None else [self._rng.randint(0, 1) for _ in range(4)]
        roll = sum(dice)
        zeros = dice.count(0)
        self.last_roll = roll
        self.zeros_count = zeros
        return roll, zeros

    def _can_land_on(self, faction: Faction, tile_id: int) -> bool:
        occ = self.board[tile_id].occupant
        if occ is None:
            return True
        if occ.faction == faction:
            return False
        return not self.board[tile_id].is_rosette

    def _resolve_forward_target(self, faction: Faction, start_pos: int, steps: int) -> tuple[int, int] | None:
        target_pos = start_pos + steps
        if target_pos > FINISH_POS or target_pos < 0:
            return None
        path = self.paths[faction]
        actual_steps = steps
        limit = min(target_pos, FINISH_POS - 1)
        for pos in range(start_pos + 1, limit + 1):
            if self.walls.get(path[pos]):
                target_pos = pos
                actual_steps = pos - start_pos
                break
        if target_pos == FINISH_POS:
            return FINISH_POS, actual_steps
        if self._can_land_on(faction, path[target_pos]):
            return target_pos, actual_steps
        return None

    def _can_place_wall(self, piece: PieceData, path: tuple[int, ...]) -> bool:
        if piece.piece_class != PieceClass.MASON or piece.position < 0:
            return False
        if piece.mason_walls_placed >= 2:
            return False
        return not self.walls.get(path[piece.position])

    def _is_snipe_blocked_by_wall(self, origin_tid: int, target_tid: int) -> bool:
        r0, c0 = self.tile_coords[origin_tid]
        r1, c1 = self.tile_coords[target_tid]
        r_min, r_max = min(r0, r1), max(r0, r1)
        c_min, c_max = min(c0, c1), max(c0, c1)
        for tid, wlist in self.walls.items():
            if not wlist or tid == origin_tid or tid == target_tid:
                continue
            rt, ct = self.tile_coords[tid]
            if r_min <= rt <= r_max and c_min <= ct <= c_max:
                return True
        return False

    def _collect_mason_wall_action(self, piece: PieceData, roll: int, path: tuple[int, ...]) -> list[ActionData]:
        if piece.piece_class != PieceClass.MASON or piece.position < 0 or roll < 1:
            return []
        resolved = self._resolve_forward_target(piece.faction, piece.position, roll)
        if resolved is None:
            return []
        target_pos, _ = resolved
        if target_pos >= FINISH_POS:
            return []
        tid = path[target_pos]
        if self.board[tid].occupant is not None or bool(self.walls.get(tid)):
            return []
        return [ActionData(action_type="MASON_WALL", piece_idx=piece.piece_idx, steps=roll, target_tile_id=tid)]

    def _collect_warrior_snipes(self, piece: PieceData, roll: int, path: tuple[int, ...]) -> list[ActionData]:
        if piece.piece_class != PieceClass.WARRIOR or piece.position < 0 or roll < 1:
            return []
        origin_tid = path[piece.position]
        if not self.board[origin_tid].is_rosette:
            return []
        r0, c0 = self.tile_coords[origin_tid]
        snipes: list[ActionData] = []
        for tid, tile in self.board.items():
            if tile.occupant is None or tile.occupant.faction == piece.faction or tile.is_rosette:
                continue
            r1, c1 = self.tile_coords[tid]
            if abs(r0 - r1) + abs(c0 - c1) == roll and not self._is_snipe_blocked_by_wall(origin_tid, tid):
                snipes.append(
                    ActionData(
                        action_type="WARRIOR_SNIPE",
                        piece_idx=piece.piece_idx,
                        steps=roll,
                        target_tile_id=tid,
                        use_farmer_seeds=0,
                    )
                )
        return snipes

    def _has_scribe_on_rosette(self, faction: Faction) -> bool:
        path = self.paths[faction]
        return any(
            p.piece_class == PieceClass.SCRIBE
            and 0 <= p.position < FINISH_POS
            and self.board[path[p.position]].is_rosette
            for p in self.pieces[faction]
        )

    def _has_on_board_class(self, faction: Faction, piece_class: PieceClass) -> bool:
        return any(
            p.piece_class == piece_class and 0 <= p.position < FINISH_POS
            for p in self.pieces[faction]
        )

    def _collect_faction_actions(self, faction: Faction, roll: int, zeros_count: int) -> list[ActionData]:
        actions: list[ActionData] = []
        if zeros_count > 0 and not self.scholar_reroll_used and self._has_scribe_on_rosette(faction):
            actions.append(ActionData(action_type="SCRIBE_REROLL", piece_idx=-1))
        return actions

    def _base_step_options(self, piece: PieceData, roll: int, _scroll: int | None) -> list[tuple[int, bool]]:
        options: list[tuple[int, bool]] = []
        if roll >= 1:
            if piece.piece_class == PieceClass.DIVINER and roll == 4:
                options.extend((s, False) for s in (1, 2, 3))
            else:
                options.append((roll, False))
        return options

    def _collect_piece_moves(
        self, piece: PieceData, roll: int, path: tuple[int, ...], seeds: int, scroll: int | None
    ) -> list[ActionData]:
        moves: list[ActionData] = []
        max_spend = min(1, seeds) if piece.piece_class == PieceClass.FARMER else 0
        for base_steps, use_scroll in self._base_step_options(piece, roll, scroll):
            for used_seeds in range(0, max_spend + 1):
                eff_steps = base_steps + used_seeds + piece.brewer_modifier
                if eff_steps <= 0:
                    continue
                resolved = self._resolve_forward_target(piece.faction, piece.position, eff_steps)
                if resolved is None:
                    continue
                _, actual_steps = resolved
                moves.append(
                    ActionData(
                        action_type="MOVE",
                        piece_idx=piece.piece_idx,
                        steps=actual_steps,
                        use_farmer_seeds=used_seeds,
                        use_scribe_scroll=use_scroll,
                    )
                )
        return moves

    def get_legal_actions(self, roll: int, zeros_count: int) -> list[ActionData]:
        if self.is_game_over:
            return []
        faction = self.current_faction
        actions = self._collect_faction_actions(faction, roll, zeros_count)
        path = self.paths[faction]
        on_board = self._on_board_count(faction)
        seeds = self.faction_seeds[faction]
        scroll = self.faction_scrolls[faction]

        for piece in self.pieces[faction]:
            if piece.position == FINISH_POS:
                continue
            actions.extend(self._collect_warrior_snipes(piece, roll, path))
            actions.extend(self._collect_mason_wall_action(piece, roll, path))
            if piece.position == -1 and on_board >= self.max_on_board:
                continue
            actions.extend(self._collect_piece_moves(piece, roll, path, seeds, scroll))
        return actions

    def resolve_no_action(self) -> list[dict[str, Any]]:
        self.current_faction = self.current_faction.opponent()
        self.is_extra_turn = False
        self.turn_number += 1
        return [{"type": "TURN_SWITCH", "next_faction": self.current_faction.value}]

    def _capture_occupant(self, tile_id: int, events: list[dict[str, Any]]) -> None:
        victim = self.board[tile_id].occupant
        if victim is None:
            return
        victim.position = -1
        victim.brewer_modifier = 0
        self.board[tile_id].occupant = None
        if victim.faction == Faction.ENEMY:
            self.enemy_captured_total += 1
            if victim.piece_class != PieceClass.UNCLASSED:
                self.captured_this_match.append(victim.piece_class.value)
        events.append({
            "type": "CAPTURE",
            "tile_id": tile_id,
            "victim_faction": victim.faction.value,
            "victim_piece_idx": victim.piece_idx,
            "victim_class": victim.piece_class.value,
        })
        if victim.piece_class == PieceClass.PRIEST:
            owners = self.fake_rosettes.setdefault(tile_id, [])
            if victim.faction.value not in owners:
                owners.append(victim.faction.value)
                events.append({
                    "type": "FAKE_ROSETTE_SPAWN",
                    "tile_id": tile_id,
                    "owner_faction": victim.faction.value,
                })

    def _break_walls_on_tile(self, tile_id: int, events: list[dict[str, Any]]) -> None:
        tokens = self.walls.pop(tile_id, [])
        for wall in tokens:
            owner_faction = Faction(wall.owner_faction)
            owner = self.pieces[owner_faction][wall.owner_piece_idx]
            owner.mason_walls_placed = max(0, owner.mason_walls_placed - 1)
            events.append({
                "type": "WALL_BREAK",
                "tile_id": tile_id,
                "owner_faction": wall.owner_faction,
                "owner_piece_idx": wall.owner_piece_idx,
            })

    def _apply_brewer_debuffs(
        self, path: tuple[int, ...], old_pos: int, new_pos: int, events: list[dict[str, Any]]
    ) -> None:
        faction = self.current_faction
        for pos in range(old_pos + 1, min(new_pos, FINISH_POS)):
            occ = self.board[path[pos]].occupant
            if occ is not None:
                mod = -1 if occ.faction != faction else 1
                occ.brewer_modifier = mod
                events.append({
                    "type": "BREW_DEBUFF",
                    "tile_id": path[pos],
                    "target_faction": occ.faction.value,
                    "target_piece_idx": occ.piece_idx,
                    "modifier": mod,
                })

    def _consume_fake_rosette(self, faction: Faction, tile_id: int, events: list[dict[str, Any]]) -> bool:
        owners = self.fake_rosettes.get(tile_id)
        if not owners or faction.value not in owners:
            return False
        owners.remove(faction.value)
        if not owners:
            del self.fake_rosettes[tile_id]
        events.append({
            "type": "FAKE_ROSETTE_CONSUME",
            "tile_id": tile_id,
            "owner_faction": faction.value,
        })
        return True

    def _apply_warrior_snipe(self, action: ActionData, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faction = self.current_faction
        events.append({
            "type": "SNIPE",
            "faction": faction.value,
            "piece_idx": action.piece_idx,
            "target_tile_id": action.target_tile_id,
        })
        self._capture_occupant(action.target_tile_id, events)
        self._switch_turn(events)
        return events

    def _switch_turn(self, events: list[dict[str, Any]]) -> None:
        self.current_faction = self.current_faction.opponent()
        self.is_extra_turn = False
        self.turn_number += 1
        events.append({"type": "TURN_SWITCH", "next_faction": self.current_faction.value})

    def _apply_scholar_reroll(self, rng_die: int | None, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        die = rng_die if rng_die is not None else self._rng.randint(0, 1)
        self.last_roll += die
        self.zeros_count -= 1
        self.scholar_reroll_used = True
        events.append({
            "type": "REROLL",
            "faction": self.current_faction.value,
            "new_die": die,
            "roll": self.last_roll,
            "zeros_count": self.zeros_count,
        })
        return events

    def _apply_scribe_store(self, action: ActionData, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faction = self.current_faction
        self.faction_scrolls[faction] = action.steps
        events.append({
            "type": "SCRIBE_STORE",
            "faction": faction.value,
            "stored_roll": action.steps,
        })
        self._switch_turn(events)
        return events

    def _retreat_single_diviner(
        self, piece: PieceData, path: tuple[int, ...], events: list[dict[str, Any]]
    ) -> dict[str, int] | None:
        old_pos = piece.position
        dest_pos = old_pos - 1
        if dest_pos == -1:
            self.board[path[old_pos]].occupant = None
            piece.position = -1
            piece.brewer_modifier = 0
            return {"piece_idx": piece.piece_idx, "from_pos": old_pos, "to_pos": -1}
        dest_tid = path[dest_pos]
        if self.walls.get(dest_tid) or not self._can_land_on(piece.faction, dest_tid):
            return None
        self.board[path[old_pos]].occupant = None
        if self.board[dest_tid].occupant is not None:
            self._capture_occupant(dest_tid, events)
        self.board[dest_tid].occupant = piece
        piece.position = dest_pos
        piece.brewer_modifier = 0
        return {"piece_idx": piece.piece_idx, "from_pos": old_pos, "to_pos": dest_pos}

    def _apply_diviner_retreat(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faction = self.current_faction
        path = self.paths[faction]
        diviners = sorted(
            [p for p in self.pieces[faction] if p.piece_class == PieceClass.DIVINER and 0 <= p.position < FINISH_POS],
            key=lambda p: p.position,
        )
        moved: list[dict[str, int]] = []
        for piece in diviners:
            result = self._retreat_single_diviner(piece, path, events)
            if result is not None:
                moved.append(result)
        events.append({
            "type": "DIVINER_RETREAT",
            "faction": faction.value,
            "moved": moved,
        })
        self._switch_turn(events)
        return events

    def _consume_move_resources(self, faction: Faction, action: ActionData) -> None:
        if action.use_farmer_seeds > 0:
            self.faction_seeds[faction] = max(0, self.faction_seeds[faction] - action.use_farmer_seeds)
        if action.use_scribe_scroll:
            self.faction_scrolls[faction] = None

    def _apply_move(self, action: ActionData, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faction = self.current_faction
        self._consume_move_resources(faction, action)
        piece = self.pieces[faction][action.piece_idx]
        path = self.paths[faction]
        old_pos = piece.position
        new_pos = old_pos + action.steps

        if old_pos >= 0:
            self.board[path[old_pos]].occupant = None

        piece.position = new_pos
        piece.brewer_modifier = 0
        events.append({
            "type": "MOVE",
            "faction": faction.value,
            "piece_idx": piece.piece_idx,
            "from_pos": old_pos,
            "to_pos": new_pos,
            "steps": action.steps,
        })

        if piece.piece_class == PieceClass.BREWER and action.steps > 0:
            self._apply_brewer_debuffs(path, old_pos, new_pos, events)

        if new_pos == FINISH_POS:
            self.scores[faction] += 1
            events.append({"type": "FINISH", "faction": faction.value, "piece_idx": piece.piece_idx})
            if self.scores[faction] >= WIN_SCORE:
                self.is_game_over = True
                return events
            self._switch_turn(events)
            return events

        target_tile_id = path[new_pos]
        target_tile = self.board[target_tile_id]
        broke_wall = bool(self.walls.get(target_tile_id))
        self._break_walls_on_tile(target_tile_id, events)
        if target_tile.occupant is not None and target_tile.occupant.faction != faction:
            self._capture_occupant(target_tile_id, events)
        target_tile.occupant = piece

        consumed_fake = self._consume_fake_rosette(faction, target_tile_id, events)
        if not broke_wall and (target_tile.is_rosette or consumed_fake):
            self.is_extra_turn = True
            events.append({"type": "EXTRA_TURN", "faction": faction.value, "tile_id": target_tile_id})
        else:
            self._switch_turn(events)
        return events

    def _remove_oldest_mason_wall(
        self, faction: Faction, piece_idx: int, events: list[dict[str, Any]]
    ) -> None:
        oldest_tid = -1
        oldest_idx = -1
        oldest_order = 10**9
        for tid, wlist in self.walls.items():
            for i, w in enumerate(wlist):
                if w.owner_faction == faction.value and w.owner_piece_idx == piece_idx and w.lifetime < oldest_order:
                    oldest_order = w.lifetime
                    oldest_tid = tid
                    oldest_idx = i
        if oldest_tid >= 0:
            wlist = self.walls[oldest_tid]
            wlist.pop(oldest_idx)
            if not wlist:
                del self.walls[oldest_tid]
            owner = self.pieces[faction][piece_idx]
            owner.mason_walls_placed = max(0, owner.mason_walls_placed - 1)
            events.append({
                "type": "WALL_BREAK",
                "tile_id": oldest_tid,
                "owner_faction": faction.value,
                "owner_piece_idx": piece_idx,
            })

    def _next_wall_order(self) -> int:
        best = 0
        for wlist in self.walls.values():
            for w in wlist:
                if w.lifetime > best:
                    best = w.lifetime
        return best + 1

    def _apply_mason_wall(self, action: ActionData, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        faction = self.current_faction
        piece = self.pieces[faction][action.piece_idx]
        if piece.mason_walls_placed >= 2:
            self._remove_oldest_mason_wall(faction, piece.piece_idx, events)
        tid = action.target_tile_id
        order = self._next_wall_order()
        self.walls.setdefault(tid, []).append(WallToken(faction.value, piece.piece_idx, lifetime=order))
        piece.mason_walls_placed += 1
        events.append({
            "type": "WALL_PLACE",
            "tile_id": tid,
            "owner_faction": faction.value,
            "owner_piece_idx": piece.piece_idx,
        })
        self._switch_turn(events)
        return events

    def apply_action(self, action: ActionData, rng_die: int | None = None) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if action.action_type == "SCRIBE_REROLL":
            return self._apply_scholar_reroll(rng_die, events)
        if action.action_type == "WARRIOR_SNIPE":
            return self._apply_warrior_snipe(action, events)
        if action.action_type == "MASON_WALL":
            return self._apply_mason_wall(action, events)
        return self._apply_move(action, events)

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "boss_id": self.boss_id,
            "turn_number": self.turn_number,
            "current_faction": self.current_faction.value,
            "is_extra_turn": self.is_extra_turn,
            "last_roll": self.last_roll,
            "zeros_count": self.zeros_count,
            "scholar_reroll_used": self.scholar_reroll_used,
            "is_king_boss": self.is_king_boss,
            "max_on_board": self.max_on_board,
            "pieces": {
                f.value: [p.to_dict() for p in self.pieces[f]]
                for f in (Faction.PLAYER, Faction.ENEMY)
            },
            "in_match_roster": list(self.in_match_roster),
            "walls": {
                str(tid): [w.to_dict() for w in tokens]
                for tid, tokens in sorted(self.walls.items())
                if tokens
            },
            "fake_rosettes": {
                str(tid): list(owners)
                for tid, owners in sorted(self.fake_rosettes.items())
                if owners
            },
            "faction_seeds": {
                f.value: self.faction_seeds[f] for f in (Faction.PLAYER, Faction.ENEMY)
            },
            "faction_scrolls": {
                f.value: self.faction_scrolls[f] for f in (Faction.PLAYER, Faction.ENEMY)
            },
            "scores": {
                f.value: self.scores[f] for f in (Faction.PLAYER, Faction.ENEMY)
            },
            "captured_this_match": list(self.captured_this_match),
            "enemy_captured_total": self.enemy_captured_total,
            "is_game_over": self.is_game_over,
        }

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> UrEngine:
        engine = cls()
        engine.board = {i: Tile(tile_id=i, is_rosette=(i in ROSETTE_TILES)) for i in range(20)}
        engine.boss_id = str(data["boss_id"])
        engine.turn_number = int(data["turn_number"])
        engine.current_faction = Faction(data["current_faction"])
        engine.is_extra_turn = bool(data["is_extra_turn"])
        engine.last_roll = int(data["last_roll"])
        engine.zeros_count = int(data["zeros_count"])
        engine.scholar_reroll_used = bool(data["scholar_reroll_used"])
        engine.is_king_boss = bool(data["is_king_boss"])
        engine.max_on_board = int(data["max_on_board"])
        engine.in_match_roster = [str(r) for r in data.get("in_match_roster", [])]
        engine.pieces = {
            f: [PieceData.from_dict(p) for p in data["pieces"][f.value]]
            for f in (Faction.PLAYER, Faction.ENEMY)
        }
        for f in (Faction.PLAYER, Faction.ENEMY):
            for p in engine.pieces[f]:
                if 0 <= p.position < FINISH_POS:
                    engine.board[engine.paths[f][p.position]].occupant = p
        engine.walls = {
            int(tid): [WallToken.from_dict(w) for w in tokens]
            for tid, tokens in data.get("walls", {}).items()
            if tokens
        }
        engine.fake_rosettes = {
            int(tid): [str(o) for o in owners]
            for tid, owners in data.get("fake_rosettes", {}).items()
            if owners
        }
        engine.faction_seeds = {
            f: int(data["faction_seeds"][f.value]) for f in (Faction.PLAYER, Faction.ENEMY)
        }
        engine.faction_scrolls = {
            f: (None if data["faction_scrolls"][f.value] is None else int(data["faction_scrolls"][f.value]))
            for f in (Faction.PLAYER, Faction.ENEMY)
        }
        engine.scores = {
            f: int(data["scores"][f.value]) for f in (Faction.PLAYER, Faction.ENEMY)
        }
        engine.captured_this_match = [str(c) for c in data.get("captured_this_match", [])]
        engine.enemy_captured_total = int(data.get("enemy_captured_total", 0))
        engine.is_game_over = bool(data.get("is_game_over", False))
        return engine
