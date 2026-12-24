extends RefCounted
class_name UrEngine

const PieceDataScript = preload("res://src/logic/PieceData.gd")
const ActionDataScript = preload("res://src/logic/ActionData.gd")

const ALL_ROYAL_CLASSES: Array[String] = [
	"MASON", "WARRIOR", "PRIEST", "SCRIBE", "FARMER", "BREWER", "DIVINER"
]
const ROSETTE_TILES: Dictionary = {0: true, 7: true, 12: true, 14: true, 18: true}
const PATHS: Dictionary = {
	"PLAYER": [3, 2, 1, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
	"ENEMY": [17, 16, 15, 14, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19],
}
const TILE_COORDS: Dictionary = {
	0: Vector2i(0, 0), 1: Vector2i(0, 1), 2: Vector2i(0, 2), 3: Vector2i(0, 3),
	12: Vector2i(0, 6), 13: Vector2i(0, 7),
	4: Vector2i(1, 0), 5: Vector2i(1, 1), 6: Vector2i(1, 2), 7: Vector2i(1, 3),
	8: Vector2i(1, 4), 9: Vector2i(1, 5), 10: Vector2i(1, 6), 11: Vector2i(1, 7),
	14: Vector2i(2, 0), 15: Vector2i(2, 1), 16: Vector2i(2, 2), 17: Vector2i(2, 3),
	18: Vector2i(2, 6), 19: Vector2i(2, 7),
}
const FINISH_POS: int = 14
const WIN_SCORE: int = 7

var rng: RandomNumberGenerator = RandomNumberGenerator.new()
var occupants: Dictionary = {}
var pieces: Dictionary = {"PLAYER": [], "ENEMY": []}
var walls: Dictionary = {}
var fake_rosettes: Dictionary = {}
var boss_id: String = "UNCLASSED"
var turn_number: int = 0
var current_faction: String = "PLAYER"
var is_extra_turn: bool = false
var last_roll: int = 0
var zeros_count: int = 0
var scholar_reroll_used: bool = false
var is_king_boss: bool = false
var max_on_board: int = 7
var in_match_roster: Array[String] = []
var faction_seeds: Dictionary = {"PLAYER": 0, "ENEMY": 0}
var faction_scrolls: Dictionary = {"PLAYER": null, "ENEMY": null}
var scores: Dictionary = {"PLAYER": 0, "ENEMY": 0}
var captured_this_match: Array[String] = []
var enemy_captured_total: int = 0
var is_game_over: bool = false


func _init() -> void:
	reset()


static func opponent_of(faction: String) -> String:
	return "ENEMY" if faction == "PLAYER" else "PLAYER"


func _build_single_class_pieces(faction: String, single: String) -> Array:
	var result: Array = []
	for i in range(7):
		var cls: String = single if (single != "UNCLASSED" and i >= 5) else "UNCLASSED"
		result.append(PieceDataScript.new(i, "", faction, cls))
	return result


func _build_pieces(faction: String, classes: Array, roster_ids: Array, king: bool) -> Array:
	var result: Array = []
	if king and faction == "ENEMY":
		for i in range(ALL_ROYAL_CLASSES.size()):
			result.append(PieceDataScript.new(i, "", faction, ALL_ROYAL_CLASSES[i]))
		return result
	if classes.size() == 1 and roster_ids.is_empty():
		return _build_single_class_pieces(faction, str(classes[0]).to_upper())
	for i in range(7):
		var cls_name: String = str(classes[i]).to_upper() if i < classes.size() else "UNCLASSED"
		var r_id: String = str(roster_ids[i]) if i < roster_ids.size() else ""
		result.append(PieceDataScript.new(i, r_id, faction, cls_name))
	return result


func reset(
	p0_classes: Array = [],
	p1_classes: Array = [],
	p_boss_id: String = "UNCLASSED",
	p_king_boss: bool = false,
	p_roster: Array = []
) -> void:
	occupants.clear()
	for tid in range(20):
		occupants[tid] = null
	walls.clear()
	fake_rosettes.clear()
	boss_id = p_boss_id
	is_king_boss = p_king_boss
	max_on_board = 7
	in_match_roster.clear()
	for r in p_roster:
		in_match_roster.append(str(r))
	pieces = {
		"PLAYER": _build_pieces("PLAYER", p0_classes, in_match_roster, false),
		"ENEMY": _build_pieces("ENEMY", p1_classes, [], p_king_boss),
	}
	turn_number = 0
	current_faction = "PLAYER"
	is_extra_turn = false
	last_roll = 0
	zeros_count = 0
	scholar_reroll_used = false
	faction_seeds = {"PLAYER": 0, "ENEMY": 0}
	faction_scrolls = {"PLAYER": null, "ENEMY": null}
	scores = {"PLAYER": 0, "ENEMY": 0}
	captured_this_match.clear()
	enemy_captured_total = 0
	is_game_over = false


func _on_board_count(faction: String) -> int:
	var count := 0
	for p in pieces[faction]:
		if p.position >= 0 and p.position < FINISH_POS:
			count += 1
	return count


func _tick_walls(faction: String) -> void:
	var tids: Array = walls.keys()
	for tid in tids:
		var remaining: Array = []
		for w in walls[tid]:
			if str(w["owner_faction"]) != faction:
				remaining.append(w)
				continue
			w["lifetime"] = int(w["lifetime"]) - 1
			if int(w["lifetime"]) > 0:
				remaining.append(w)
			else:
				var owner = pieces[faction][int(w["owner_piece_idx"])]
				owner.mason_walls_placed = maxi(0, owner.mason_walls_placed - 1)
		if remaining.is_empty():
			walls.erase(tid)
		else:
			walls[tid] = remaining


func _grant_farmer_seeds(faction: String) -> void:
	var path: Array = PATHS[faction]
	var surviving := 0
	for p in pieces[faction]:
		if p.piece_class == "FARMER" and p.position >= 0 and p.position < FINISH_POS:
			if ROSETTE_TILES.has(int(path[p.position])):
				surviving += 1
	if surviving > 0:
		faction_seeds[faction] = mini(2, int(faction_seeds[faction]) + surviving)


func _begin_normal_turn() -> void:
	_grant_farmer_seeds(current_faction)
	scholar_reroll_used = false


func roll_dice(rng_override: Array = []) -> Dictionary:
	if not is_extra_turn:
		_begin_normal_turn()
	var roll := 0
	var zeros := 0
	if rng_override.size() == 4:
		for d in rng_override:
			var v := int(d)
			roll += v
			if v == 0:
				zeros += 1
	else:
		for _i in range(4):
			var v := rng.randi_range(0, 1)
			roll += v
			if v == 0:
				zeros += 1
	last_roll = roll
	zeros_count = zeros
	return {"roll": roll, "zeros_count": zeros}


func _has_wall(tile_id: int) -> bool:
	return walls.has(tile_id) and not walls[tile_id].is_empty()


func _can_land_on(faction: String, tile_id: int) -> bool:
	var occ = occupants.get(tile_id, null)
	if occ == null:
		return true
	if occ.faction == faction:
		return false
	return not ROSETTE_TILES.has(tile_id)


func _resolve_forward_target(faction: String, start_pos: int, steps: int) -> int:
	var target_pos: int = start_pos + steps
	if target_pos > FINISH_POS or target_pos < 0:
		return -1
	var path: Array = PATHS[faction]
	var actual_steps: int = steps
	var limit: int = mini(target_pos, FINISH_POS - 1)
	for pos in range(start_pos + 1, limit + 1):
		if _has_wall(int(path[pos])):
			target_pos = pos
			actual_steps = pos - start_pos
			break
	if target_pos == FINISH_POS:
		return actual_steps
	if _can_land_on(faction, int(path[target_pos])):
		return actual_steps
	return -1


func _can_place_wall(piece, path: Array) -> bool:
	if piece.piece_class != "MASON" or piece.position < 0 or piece.mason_walls_placed >= 2:
		return false
	return not _has_wall(int(path[piece.position]))


func _has_scribe_on_rosette(faction: String) -> bool:
	var path: Array = PATHS[faction]
	for p in pieces[faction]:
		if p.piece_class == "SCRIBE" and p.position >= 0 and p.position < FINISH_POS:
			if ROSETTE_TILES.has(int(path[p.position])):
				return true
	return false


func _has_on_board_class(faction: String, cls_name: String) -> bool:
	for p in pieces[faction]:
		if p.piece_class == cls_name and p.position >= 0 and p.position < FINISH_POS:
			return true
	return false


func _collect_faction_actions(faction: String, _roll: int, zeros: int) -> Array[ActionDataScript]:
	var actions: Array[ActionDataScript] = []
	if zeros > 0 and not scholar_reroll_used and _has_scribe_on_rosette(faction):
		actions.append(ActionDataScript.new("SCRIBE_REROLL", -1))
	return actions


func _is_snipe_blocked_by_wall(origin_tid: int, target_tid: int) -> bool:
	var c0: Vector2i = TILE_COORDS[origin_tid]
	var c1: Vector2i = TILE_COORDS[target_tid]
	var r_min: int = mini(c0.x, c1.x)
	var r_max: int = maxi(c0.x, c1.x)
	var c_min: int = mini(c0.y, c1.y)
	var c_max: int = maxi(c0.y, c1.y)
	for tid in walls.keys():
		var wlist: Array = walls[tid]
		if wlist.is_empty() or int(tid) == origin_tid or int(tid) == target_tid:
			continue
		var ct: Vector2i = TILE_COORDS[int(tid)]
		if ct.x >= r_min and ct.x <= r_max and ct.y >= c_min and ct.y <= c_max:
			return true
	return false


func _collect_mason_wall_action(piece, roll: int, path: Array) -> Array[ActionDataScript]:
	var out: Array[ActionDataScript] = []
	if piece.piece_class != "MASON" or piece.position < 0 or roll < 1:
		return out
	var actual_steps := _resolve_forward_target(piece.faction, piece.position, roll)
	if actual_steps < 0:
		return out
	var target_pos: int = piece.position + actual_steps
	if target_pos >= FINISH_POS:
		return out
	var tid: int = int(path[target_pos])
	if occupants[tid] != null or (walls.has(tid) and not walls[tid].is_empty()):
		return out
	out.append(ActionDataScript.new("MASON_WALL", piece.piece_idx, roll, tid, 0))
	return out


func _collect_warrior_snipes(piece, roll: int, path: Array) -> Array[ActionDataScript]:
	var snipes: Array[ActionDataScript] = []
	if piece.piece_class != "WARRIOR" or piece.position < 0 or roll < 1:
		return snipes
	var origin_tid: int = int(path[piece.position])
	if not ROSETTE_TILES.has(origin_tid):
		return snipes
	var c0: Vector2i = TILE_COORDS[origin_tid]
	for tid in range(20):
		var occ = occupants[tid]
		if occ == null or occ.faction == piece.faction or ROSETTE_TILES.has(tid):
			continue
		var c1: Vector2i = TILE_COORDS[tid]
		if absi(c0.x - c1.x) + absi(c0.y - c1.y) == roll and not _is_snipe_blocked_by_wall(origin_tid, tid):
			snipes.append(ActionDataScript.new("WARRIOR_SNIPE", piece.piece_idx, roll, tid, 0))
	return snipes


func _base_step_options(piece, roll: int, _scroll) -> Array:
	var opts: Array = []
	if roll >= 1:
		if piece.piece_class == "DIVINER" and roll == 4:
			for s in [1, 2, 3]:
				opts.append([s, false])
		else:
			opts.append([roll, false])
	return opts


func _collect_piece_moves(piece, roll: int, path: Array, seeds: int, scroll) -> Array[ActionDataScript]:
	var moves: Array[ActionDataScript] = []
	var max_spend: int = mini(1, seeds) if piece.piece_class == "FARMER" else 0
	for opt in _base_step_options(piece, roll, scroll):
		var base_steps: int = opt[0]
		var use_scroll: bool = opt[1]
		for used_seeds in range(0, max_spend + 1):
			var eff: int = base_steps + used_seeds + piece.brewer_modifier
			if eff <= 0:
				continue
			var actual_steps := _resolve_forward_target(piece.faction, piece.position, eff)
			if actual_steps < 0:
				continue
			moves.append(ActionDataScript.new("MOVE", piece.piece_idx, actual_steps, -1, used_seeds, use_scroll, false))
	return moves


func get_legal_actions(roll: int, zeros: int) -> Array[ActionDataScript]:
	var actions: Array[ActionDataScript] = []
	if is_game_over:
		return actions
	var faction := current_faction
	actions.append_array(_collect_faction_actions(faction, roll, zeros))
	var path: Array = PATHS[faction]
	var on_board := _on_board_count(faction)
	var seeds: int = int(faction_seeds[faction])
	var scroll = faction_scrolls[faction]
	for piece in pieces[faction]:
		if piece.position == FINISH_POS:
			continue
		actions.append_array(_collect_warrior_snipes(piece, roll, path))
		actions.append_array(_collect_mason_wall_action(piece, roll, path))
		if piece.position == -1 and on_board >= max_on_board:
			continue
		actions.append_array(_collect_piece_moves(piece, roll, path, seeds, scroll))
	return actions


func resolve_no_action() -> Array[Dictionary]:
	current_faction = opponent_of(current_faction)
	is_extra_turn = false
	turn_number += 1
	var events: Array[Dictionary] = [{"type": "TURN_SWITCH", "next_faction": current_faction}]
	return events


func _capture_occupant(tile_id: int, events: Array[Dictionary]) -> void:
	var victim = occupants.get(tile_id, null)
	if victim == null:
		return
	victim.position = -1
	victim.brewer_modifier = 0
	occupants[tile_id] = null
	if victim.faction == "ENEMY":
		enemy_captured_total += 1
		if victim.piece_class != "UNCLASSED":
			captured_this_match.append(victim.piece_class)
	events.append({
		"type": "CAPTURE",
		"tile_id": tile_id,
		"victim_faction": victim.faction,
		"victim_piece_idx": victim.piece_idx,
		"victim_class": victim.piece_class,
	})
	if victim.piece_class == "PRIEST":
		if not fake_rosettes.has(tile_id):
			fake_rosettes[tile_id] = []
		var owners: Array = fake_rosettes[tile_id]
		if not owners.has(victim.faction):
			owners.append(victim.faction)
			events.append({
				"type": "FAKE_ROSETTE_SPAWN",
				"tile_id": tile_id,
				"owner_faction": victim.faction,
			})


func _break_walls_on_tile(tile_id: int, events: Array[Dictionary]) -> void:
	if not walls.has(tile_id):
		return
	var tokens: Array = walls[tile_id]
	walls.erase(tile_id)
	for w in tokens:
		var owner = pieces[str(w["owner_faction"])][int(w["owner_piece_idx"])]
		owner.mason_walls_placed = maxi(0, owner.mason_walls_placed - 1)
		events.append({
			"type": "WALL_BREAK",
			"tile_id": tile_id,
			"owner_faction": str(w["owner_faction"]),
			"owner_piece_idx": int(w["owner_piece_idx"]),
		})


func _apply_brewer_debuffs(path: Array, old_pos: int, new_pos: int, events: Array[Dictionary]) -> void:
	var limit: int = mini(new_pos, FINISH_POS)
	for pos in range(old_pos + 1, limit):
		var tid: int = int(path[pos])
		var occ = occupants[tid]
		if occ != null:
			var mod: int = -1 if occ.faction != current_faction else 1
			occ.brewer_modifier = mod
			events.append({
				"type": "BREW_DEBUFF",
				"tile_id": tid,
				"target_faction": occ.faction,
				"target_piece_idx": occ.piece_idx,
				"modifier": mod,
			})


func _consume_fake_rosette(faction: String, tile_id: int, events: Array[Dictionary]) -> bool:
	if not fake_rosettes.has(tile_id):
		return false
	var owners: Array = fake_rosettes[tile_id]
	if not owners.has(faction):
		return false
	owners.erase(faction)
	if owners.is_empty():
		fake_rosettes.erase(tile_id)
	events.append({
		"type": "FAKE_ROSETTE_CONSUME",
		"tile_id": tile_id,
		"owner_faction": faction,
	})
	return true


func _switch_turn(events: Array[Dictionary]) -> void:
	current_faction = opponent_of(current_faction)
	is_extra_turn = false
	turn_number += 1
	events.append({"type": "TURN_SWITCH", "next_faction": current_faction})


func _apply_scholar_reroll(rng_die: int, events: Array[Dictionary]) -> Array[Dictionary]:
	var die: int = rng_die if rng_die >= 0 else rng.randi_range(0, 1)
	last_roll += die
	zeros_count -= 1
	scholar_reroll_used = true
	events.append({
		"type": "REROLL",
		"faction": current_faction,
		"new_die": die,
		"roll": last_roll,
		"zeros_count": zeros_count,
	})
	return events


func _apply_scribe_store(action: ActionDataScript, events: Array[Dictionary]) -> Array[Dictionary]:
	faction_scrolls[current_faction] = action.steps
	events.append({"type": "SCRIBE_STORE", "faction": current_faction, "stored_roll": action.steps})
	_switch_turn(events)
	return events


func _apply_warrior_snipe(action: ActionDataScript, events: Array[Dictionary]) -> Array[Dictionary]:
	events.append({
		"type": "SNIPE",
		"faction": current_faction,
		"piece_idx": action.piece_idx,
		"target_tile_id": action.target_tile_id,
	})
	_capture_occupant(action.target_tile_id, events)
	_switch_turn(events)
	return events


func _retreat_single_diviner(piece, path: Array, events: Array[Dictionary]) -> Dictionary:
	var old_pos: int = piece.position
	var dest_pos: int = old_pos - 1
	if dest_pos == -1:
		occupants[int(path[old_pos])] = null
		piece.position = -1
		piece.brewer_modifier = 0
		return {"piece_idx": piece.piece_idx, "from_pos": old_pos, "to_pos": -1}
	var dest_tid: int = int(path[dest_pos])
	if _has_wall(dest_tid) or not _can_land_on(piece.faction, dest_tid):
		return {}
	occupants[int(path[old_pos])] = null
	if occupants[dest_tid] != null:
		_capture_occupant(dest_tid, events)
	occupants[dest_tid] = piece
	piece.position = dest_pos
	piece.brewer_modifier = 0
	return {"piece_idx": piece.piece_idx, "from_pos": old_pos, "to_pos": dest_pos}


func _apply_diviner_retreat(events: Array[Dictionary]) -> Array[Dictionary]:
	var faction := current_faction
	var path: Array = PATHS[faction]
	var diviners: Array = []
	for p in pieces[faction]:
		if p.piece_class == "DIVINER" and p.position >= 0 and p.position < FINISH_POS:
			diviners.append(p)
	diviners.sort_custom(func(a, b): return a.position < b.position)
	var moved: Array = []
	for piece in diviners:
		var res := _retreat_single_diviner(piece, path, events)
		if not res.is_empty():
			moved.append(res)
	events.append({"type": "DIVINER_RETREAT", "faction": faction, "moved": moved})
	_switch_turn(events)
	return events


func _vacate_origin(_faction: String, _piece, origin_tid: int, _place_wall: bool, _events: Array[Dictionary]) -> void:
	occupants[origin_tid] = null


func _remove_oldest_mason_wall(faction: String, piece_idx: int, events: Array[Dictionary]) -> void:
	var oldest_tid := -1
	var oldest_idx := -1
	var oldest_order := 1000000000
	for tid in walls.keys():
		var wlist: Array = walls[tid]
		for i in range(wlist.size()):
			var w: Dictionary = wlist[i]
			if str(w["owner_faction"]) == faction and int(w["owner_piece_idx"]) == piece_idx and int(w["lifetime"]) < oldest_order:
				oldest_order = int(w["lifetime"])
				oldest_tid = int(tid)
				oldest_idx = i
	if oldest_tid >= 0:
		var wlist: Array = walls[oldest_tid]
		wlist.remove_at(oldest_idx)
		if wlist.is_empty():
			walls.erase(oldest_tid)
		var owner = pieces[faction][piece_idx]
		owner.mason_walls_placed = maxi(0, owner.mason_walls_placed - 1)
		events.append({"type": "WALL_BREAK", "tile_id": oldest_tid, "owner_faction": faction, "owner_piece_idx": piece_idx})


func _next_wall_order() -> int:
	var best := 0
	for tid in walls.keys():
		for w in walls[tid]:
			if int(w["lifetime"]) > best:
				best = int(w["lifetime"])
	return best + 1


func _apply_mason_wall(action: ActionDataScript, events: Array[Dictionary]) -> Array[Dictionary]:
	var faction := current_faction
	var piece = pieces[faction][action.piece_idx]
	if piece.mason_walls_placed >= 2:
		_remove_oldest_mason_wall(faction, piece.piece_idx, events)
	var tid: int = action.target_tile_id
	var order: int = _next_wall_order()
	if not walls.has(tid):
		walls[tid] = []
	walls[tid].append({"owner_faction": faction, "owner_piece_idx": piece.piece_idx, "lifetime": order})
	piece.mason_walls_placed += 1
	events.append({"type": "WALL_PLACE", "tile_id": tid, "owner_faction": faction, "owner_piece_idx": piece.piece_idx})
	_switch_turn(events)
	return events


func _resolve_landing(faction: String, piece, target_tid: int, events: Array[Dictionary]) -> void:
	var broke_wall: bool = walls.has(target_tid) and not walls[target_tid].is_empty()
	_break_walls_on_tile(target_tid, events)
	if occupants[target_tid] != null and occupants[target_tid].faction != faction:
		_capture_occupant(target_tid, events)
	occupants[target_tid] = piece
	var consumed_fake := _consume_fake_rosette(faction, target_tid, events)
	if not broke_wall and (ROSETTE_TILES.has(target_tid) or consumed_fake):
		is_extra_turn = true
		events.append({"type": "EXTRA_TURN", "faction": faction, "tile_id": target_tid})
	else:
		_switch_turn(events)


func _apply_move(action: ActionDataScript, events: Array[Dictionary]) -> Array[Dictionary]:
	var faction := current_faction
	if action.use_farmer_seeds > 0:
		faction_seeds[faction] = maxi(0, int(faction_seeds[faction]) - action.use_farmer_seeds)
	var piece = pieces[faction][action.piece_idx]
	var path: Array = PATHS[faction]
	var old_pos: int = piece.position
	var new_pos: int = old_pos + action.steps

	if old_pos >= 0:
		_vacate_origin(faction, piece, int(path[old_pos]), false, events)
	piece.position = new_pos
	piece.brewer_modifier = 0
	events.append({"type": "MOVE", "faction": faction, "piece_idx": piece.piece_idx, "from_pos": old_pos, "to_pos": new_pos, "steps": action.steps})
	if piece.piece_class == "BREWER" and action.steps > 0:
		_apply_brewer_debuffs(path, old_pos, new_pos, events)
	if new_pos == FINISH_POS:
		scores[faction] = int(scores[faction]) + 1
		events.append({"type": "FINISH", "faction": faction, "piece_idx": piece.piece_idx})
		if int(scores[faction]) >= WIN_SCORE:
			is_game_over = true
			return events
		_switch_turn(events)
		return events
	_resolve_landing(faction, piece, int(path[new_pos]), events)
	return events


func apply_action(action: ActionDataScript, rng_die: int = -1) -> Array[Dictionary]:
	var events: Array[Dictionary] = []
	if action.action_type == "SCRIBE_REROLL":
		return _apply_scholar_reroll(rng_die, events)
	if action.action_type == "WARRIOR_SNIPE":
		return _apply_warrior_snipe(action, events)
	if action.action_type == "MASON_WALL":
		return _apply_mason_wall(action, events)
	return _apply_move(action, events)
