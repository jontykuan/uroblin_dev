extends RefCounted
class_name MatchSnapshot

const PieceDataScript = preload("res://src/logic/PieceData.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")


static func _serialize_walls(engine: UrEngineScript) -> Dictionary:
	var out: Dictionary = {}
	var keys: Array = engine.walls.keys()
	keys.sort()
	for tid in keys:
		var tokens: Array = engine.walls[tid]
		if tokens.is_empty():
			continue
		var arr: Array = []
		for w in tokens:
			arr.append({
				"owner_faction": str(w["owner_faction"]),
				"owner_piece_idx": int(w["owner_piece_idx"]),
				"lifetime": int(w["lifetime"]),
			})
		out[str(tid)] = arr
	return out


static func _serialize_fake_rosettes(engine: UrEngineScript) -> Dictionary:
	var out: Dictionary = {}
	var keys: Array = engine.fake_rosettes.keys()
	keys.sort()
	for tid in keys:
		var owners: Array = engine.fake_rosettes[tid]
		if owners.is_empty():
			continue
		var arr: Array = []
		for o in owners:
			arr.append(str(o))
		out[str(tid)] = arr
	return out


static func to_dict(engine: UrEngineScript) -> Dictionary:
	var p_out: Dictionary = {}
	for f in ["PLAYER", "ENEMY"]:
		var arr: Array = []
		for p in engine.pieces[f]:
			arr.append(p.to_dict())
		p_out[f] = arr
	var roster_copy: Array = []
	for r in engine.in_match_roster:
		roster_copy.append(str(r))
	var cap_copy: Array = []
	for c in engine.captured_this_match:
		cap_copy.append(str(c))
	return {
		"schema_version": "1.0",
		"boss_id": str(engine.boss_id),
		"turn_number": int(engine.turn_number),
		"current_faction": str(engine.current_faction),
		"is_extra_turn": bool(engine.is_extra_turn),
		"last_roll": int(engine.last_roll),
		"zeros_count": int(engine.zeros_count),
		"scholar_reroll_used": bool(engine.scholar_reroll_used),
		"is_king_boss": bool(engine.is_king_boss),
		"max_on_board": int(engine.max_on_board),
		"pieces": p_out,
		"in_match_roster": roster_copy,
		"walls": _serialize_walls(engine),
		"fake_rosettes": _serialize_fake_rosettes(engine),
		"faction_seeds": {
			"PLAYER": int(engine.faction_seeds["PLAYER"]),
			"ENEMY": int(engine.faction_seeds["ENEMY"]),
		},
		"faction_scrolls": {
			"PLAYER": null if engine.faction_scrolls["PLAYER"] == null else int(engine.faction_scrolls["PLAYER"]),
			"ENEMY": null if engine.faction_scrolls["ENEMY"] == null else int(engine.faction_scrolls["ENEMY"]),
		},
		"scores": {
			"PLAYER": int(engine.scores["PLAYER"]),
			"ENEMY": int(engine.scores["ENEMY"]),
		},
		"captured_this_match": cap_copy,
		"enemy_captured_total": int(engine.enemy_captured_total),
		"is_game_over": bool(engine.is_game_over),
	}


static func _restore_pieces(engine: UrEngineScript, pieces_data: Dictionary) -> void:
	engine.occupants.clear()
	for tid in range(20):
		engine.occupants[tid] = null
	engine.pieces = {"PLAYER": [], "ENEMY": []}
	for f in ["PLAYER", "ENEMY"]:
		var path: Array = UrEngineScript.PATHS[f]
		for p_dict in pieces_data[f]:
			var piece = PieceDataScript.from_dict(p_dict)
			engine.pieces[f].append(piece)
			if piece.position >= 0 and piece.position < UrEngineScript.FINISH_POS:
				engine.occupants[int(path[piece.position])] = piece


static func _restore_tokens(engine: UrEngineScript, data: Dictionary) -> void:
	engine.walls.clear()
	var w_data: Dictionary = data.get("walls", {})
	for tid_str in w_data.keys():
		var arr: Array = []
		for w in w_data[tid_str]:
			arr.append({
				"owner_faction": str(w["owner_faction"]),
				"owner_piece_idx": int(w["owner_piece_idx"]),
				"lifetime": int(w["lifetime"]),
			})
		if not arr.is_empty():
			engine.walls[int(tid_str)] = arr
	engine.fake_rosettes.clear()
	var fr_data: Dictionary = data.get("fake_rosettes", {})
	for tid_str in fr_data.keys():
		var owners: Array = []
		for o in fr_data[tid_str]:
			owners.append(str(o))
		if not owners.is_empty():
			engine.fake_rosettes[int(tid_str)] = owners


static func from_dict(data: Dictionary) -> UrEngineScript:
	var engine: UrEngineScript = UrEngineScript.new()
	engine.boss_id = str(data.get("boss_id", "UNCLASSED"))
	engine.turn_number = int(data.get("turn_number", 0))
	engine.current_faction = str(data.get("current_faction", "PLAYER"))
	engine.is_extra_turn = bool(data.get("is_extra_turn", false))
	engine.last_roll = int(data.get("last_roll", 0))
	engine.zeros_count = int(data.get("zeros_count", 0))
	engine.scholar_reroll_used = bool(data.get("scholar_reroll_used", false))
	engine.is_king_boss = bool(data.get("is_king_boss", false))
	engine.max_on_board = int(data.get("max_on_board", 7))
	engine.in_match_roster.clear()
	for r in data.get("in_match_roster", []):
		engine.in_match_roster.append(str(r))
	_restore_pieces(engine, data["pieces"])
	_restore_tokens(engine, data)
	var seeds: Dictionary = data.get("faction_seeds", {})
	engine.faction_seeds = {"PLAYER": int(seeds.get("PLAYER", 0)), "ENEMY": int(seeds.get("ENEMY", 0))}
	var scrolls: Dictionary = data.get("faction_scrolls", {})
	engine.faction_scrolls = {
		"PLAYER": null if scrolls.get("PLAYER", null) == null else int(scrolls["PLAYER"]),
		"ENEMY": null if scrolls.get("ENEMY", null) == null else int(scrolls["ENEMY"]),
	}
	var sc: Dictionary = data.get("scores", {})
	engine.scores = {"PLAYER": int(sc.get("PLAYER", 0)), "ENEMY": int(sc.get("ENEMY", 0))}
	engine.captured_this_match.clear()
	for c in data.get("captured_this_match", []):
		engine.captured_this_match.append(str(c))
	engine.enemy_captured_total = int(data.get("enemy_captured_total", 0))
	engine.is_game_over = bool(data.get("is_game_over", false))
	return engine
