extends RefCounted
class_name CampaignManager

const PieceDataScript = preload("res://src/logic/PieceData.gd")

var save_dir: String = "user://"
var roster: Array[Dictionary] = []
var boss_corruption: Dictionary = {}
var in_match_roster: Array[String] = []
var active_snapshot = null
var _next_goblin_seq: int = 1


func _init(p_save_dir: String = "user://") -> void:
	save_dir = p_save_dir


func _save_path() -> String:
	return save_dir.path_join("save.json")


func _bak_path() -> String:
	return save_dir.path_join("save.bak")


func add_goblin(roster_id: String, piece_class: String) -> void:
	roster.append({"roster_id": roster_id, "piece_class": piece_class.to_upper()})


func _find_goblin(roster_id: String) -> Dictionary:
	for entry in roster:
		if str(entry["roster_id"]) == roster_id:
			return entry
	return {}


func build_match_roster(selected_ids: Array[String]) -> Dictionary:
	if selected_ids.size() > 7:
		return {"ok": false, "error": "TOO_MANY_SELECTED", "pieces": []}
	var seen: Dictionary = {}
	var pieces: Array[PieceDataScript] = []
	for i in range(selected_ids.size()):
		var rid := str(selected_ids[i])
		if seen.has(rid):
			return {"ok": false, "error": "DUPLICATE_ID", "pieces": []}
		seen[rid] = true
		var entry := _find_goblin(rid)
		if entry.is_empty():
			return {"ok": false, "error": "UNKNOWN_ID", "pieces": []}
		pieces.append(PieceDataScript.new(i, rid, "PLAYER", str(entry["piece_class"])))
	while pieces.size() < 7:
		pieces.append(PieceDataScript.new(pieces.size(), "", "PLAYER", "UNCLASSED"))
	return {"ok": true, "error": "", "pieces": pieces}


func _serialize_save() -> Dictionary:
	return {
		"schema_version": "1.0",
		"next_goblin_seq": int(_next_goblin_seq),
		"roster": roster.duplicate(true),
		"boss_corruption": boss_corruption.duplicate(true),
		"in_match_roster": in_match_roster.duplicate(),
		"active_snapshot": active_snapshot,
	}


func _write_atomic_save() -> Error:
	var sp := _save_path()
	var bp := _bak_path()
	if FileAccess.file_exists(sp):
		var existing := FileAccess.get_file_as_string(sp)
		var bf := FileAccess.open(bp, FileAccess.WRITE)
		if bf != null:
			bf.store_string(existing)
			bf.close()
	var payload := JSON.stringify(_serialize_save(), "\t")
	var sf := FileAccess.open(sp, FileAccess.WRITE)
	if sf == null:
		return ERR_CANT_OPEN
	sf.store_string(payload)
	sf.close()
	return OK


func start_match(_boss_id: String, selected_ids: Array[String], initial_snapshot: Dictionary) -> Error:
	in_match_roster.clear()
	for rid in selected_ids:
		in_match_roster.append(str(rid))
	active_snapshot = initial_snapshot.duplicate(true)
	return _write_atomic_save()


func commit_turn_snapshot(snapshot: Dictionary) -> Error:
	active_snapshot = snapshot.duplicate(true)
	return _write_atomic_save()


static func compute_cg_tier(remaining_enemy: int) -> String:
	if remaining_enemy <= 2:
		return "1..2"
	if remaining_enemy <= 5:
		return "3..5"
	return "6..7"


func _apply_permadeath() -> int:
	if in_match_roster.is_empty():
		return 0
	var doomed: Dictionary = {}
	for rid in in_match_roster:
		doomed[rid] = true
	var kept: Array[Dictionary] = []
	var lost := 0
	for entry in roster:
		if doomed.has(str(entry["roster_id"])):
			lost += 1
		else:
			kept.append(entry)
	roster = kept
	return lost


func settle_match(
	boss_id: String,
	winner: String,
	enemy_finished: int,
	enemy_captured_total: int,
	captured_classes: Array[String]
) -> Dictionary:
	var corruption_delta := 0
	var cg_tier := "NONE"
	var added_goblins := 0
	var lost_goblins := 0

	if winner == "PLAYER":
		var rem: int = maxi(0, 7 - enemy_finished)
		corruption_delta = rem + enemy_captured_total
		boss_corruption[boss_id] = int(boss_corruption.get(boss_id, 0)) + corruption_delta
		cg_tier = compute_cg_tier(rem)
		for cls_name in captured_classes:
			var new_id := "goblin_%d" % _next_goblin_seq
			_next_goblin_seq += 1
			add_goblin(new_id, str(cls_name))
			added_goblins += 1
	else:
		lost_goblins = _apply_permadeath()

	active_snapshot = null
	in_match_roster.clear()
	_write_atomic_save()

	return {
		"boss_id": boss_id,
		"corruption_delta": corruption_delta,
		"boss_corruption_total": int(boss_corruption.get(boss_id, 0)),
		"cg_tier": cg_tier,
		"added_goblins": added_goblins,
		"lost_goblins": lost_goblins,
	}


func _try_parse_save_file(path: String):
	if not FileAccess.file_exists(path):
		return null
	var raw := FileAccess.get_file_as_string(path)
	var json := JSON.new()
	if json.parse(raw) != OK:
		return null
	var parsed = json.data
	if not (parsed is Dictionary):
		return null
	if str(parsed.get("schema_version", "")) != "1.0":
		return null
	return parsed


func _hydrate_from_dict(data: Dictionary) -> void:
	_next_goblin_seq = int(data.get("next_goblin_seq", 1))
	roster.clear()
	for entry in data.get("roster", []):
		roster.append({
			"roster_id": str(entry["roster_id"]),
			"piece_class": str(entry["piece_class"]),
		})
	boss_corruption.clear()
	var bc: Dictionary = data.get("boss_corruption", {})
	for k in bc.keys():
		boss_corruption[str(k)] = int(bc[k])
	in_match_roster.clear()
	for rid in data.get("in_match_roster", []):
		in_match_roster.append(str(rid))
	active_snapshot = data.get("active_snapshot", null)


func reset_campaign() -> Error:
	roster.clear()
	boss_corruption.clear()
	in_match_roster.clear()
	active_snapshot = null
	_next_goblin_seq = 1
	var payload := JSON.stringify(_serialize_save(), "\t")
	var sf := FileAccess.open(_save_path(), FileAccess.WRITE)
	if sf == null:
		return ERR_CANT_OPEN
	sf.store_string(payload)
	sf.close()
	var bf := FileAccess.open(_bak_path(), FileAccess.WRITE)
	if bf != null:
		bf.store_string(payload)
		bf.close()
	return OK


func load_save() -> Dictionary:
	var sp := _save_path()
	var bp := _bak_path()
	var has_save := FileAccess.file_exists(sp)
	var has_bak := FileAccess.file_exists(bp)

	if not has_save and not has_bak:
		return {"status": "OK", "resume_snapshot": null}

	var primary = _try_parse_save_file(sp)
	if primary != null:
		_hydrate_from_dict(primary)
		return {"status": "OK", "resume_snapshot": active_snapshot}

	var backup = _try_parse_save_file(bp)
	if backup != null:
		_hydrate_from_dict(backup)
		return {"status": "RECOVERED_FROM_BAK", "resume_snapshot": active_snapshot}

	return {"status": "CORRUPT_BOTH", "resume_snapshot": null}
