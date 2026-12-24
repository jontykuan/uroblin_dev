extends RefCounted
class_name AiController

const ActionDataScript = preload("res://src/logic/ActionData.gd")
const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")

const DICE_PROBS: Array[float] = [0.0625, 0.25, 0.375, 0.25, 0.0625]
const TERMINAL_WIN_SCORE: float = 1000.0

const GLOBAL_KEYS: Array[String] = [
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
]
const STATE_KEYS: Array[String] = [
	"threatened_prob",
	"rosette_control",
	"race_progress_diff",
	"resource_bank",
	"wall_intercept",
	"attack_pressure",
]
const CLASS_KEYS: Array[String] = [
	"UNCLASSED",
	"MASON",
	"WARRIOR",
	"PRIEST",
	"SCRIBE",
	"FARMER",
	"BREWER",
	"DIVINER",
]

var difficulty: String = "NORMAL"
var search_depth: int = 2
var noise: float = 0.0
var global_weights: Dictionary = {}
var state_weights: Dictionary = {}
var class_weights: Dictionary = {}


static func _is_num(val) -> bool:
	return val is float or val is int


func _has_numeric_keys(dict_val, required: Array[String]) -> bool:
	if not (dict_val is Dictionary):
		return false
	for k in required:
		if not dict_val.has(k) or not _is_num(dict_val[k]):
			return false
	return true


func _validate_class_weights(c_w) -> bool:
	if not (c_w is Dictionary):
		return false
	for cls in CLASS_KEYS:
		if not c_w.has(cls) or not (c_w[cls] is Dictionary):
			return false
		var entry: Dictionary = c_w[cls]
		if not _is_num(entry.get("priority", null)) or not _is_num(entry.get("rosette_bonus", null)):
			return false
	return true


static func _is_valid_depth(depth_val) -> bool:
	if not _is_num(depth_val) or float(depth_val) != float(int(depth_val)):
		return false
	var d := int(depth_val)
	return d == 1 or d == 2


func _validate_weights(data) -> bool:
	if not (data is Dictionary) or str(data.get("schema_version", "")) != "1.1":
		return false
	if not _is_valid_depth(data.get("search_depth", null)):
		return false
	var n_val = data.get("noise", -1.0)
	if not _is_num(n_val) or float(n_val) < 0.0 or float(n_val) > 1.0:
		return false
	if not _has_numeric_keys(data.get("global_weights", null), GLOBAL_KEYS):
		return false
	if not _has_numeric_keys(data.get("state_weights", null), STATE_KEYS):
		return false
	return _validate_class_weights(data.get("class_weights", null))


func load_weights(res_path: String) -> Error:
	if not FileAccess.file_exists(res_path):
		return ERR_FILE_NOT_FOUND
	var json := JSON.new()
	if json.parse(FileAccess.get_file_as_string(res_path)) != OK:
		return ERR_INVALID_DATA
	var parsed = json.data
	if not _validate_weights(parsed):
		return ERR_INVALID_DATA
	difficulty = str(parsed.get("difficulty", "NORMAL"))
	search_depth = int(parsed["search_depth"])
	noise = float(parsed["noise"])
	global_weights = parsed["global_weights"].duplicate(true)
	state_weights = parsed["state_weights"].duplicate(true)
	class_weights = parsed["class_weights"].duplicate(true)
	return OK


func _w(key: String) -> float:
	return float(global_weights.get(key, 0.0))


func _clone_apply(engine: UrEngineScript, action: ActionDataScript, rng_die: int = -1) -> UrEngineScript:
	var cloned: UrEngineScript = MatchSnapshotScript.from_dict(MatchSnapshotScript.to_dict(engine))
	cloned.apply_action(action, rng_die)
	return cloned


func _warrior_snipe_threat(engine: UrEngineScript, piece, atk_path: Array, tile_d: int, cd: Vector2i) -> float:
	if piece.piece_class != "WARRIOR" or piece.position < 0:
		return 0.0
	var tile_a: int = int(atk_path[piece.position])
	if not UrEngineScript.ROSETTE_TILES.has(tile_a):
		return 0.0
	var ca: Vector2i = UrEngineScript.TILE_COORDS[tile_a]
	var md: int = absi(ca.x - cd.x) + absi(ca.y - cd.y)
	if md >= 1 and md <= 4 and not engine._is_snipe_blocked_by_wall(tile_a, tile_d):
		return DICE_PROBS[md]
	return 0.0


func _attacker_threat_on_tile(engine: UrEngineScript, atk: String, tile_d: int) -> float:
	var atk_path: Array = UrEngineScript.PATHS[atk]
	var cd: Vector2i = UrEngineScript.TILE_COORDS[tile_d]
	var total := 0.0
	for a in engine.pieces[atk]:
		if a.position < -1 or a.position >= UrEngineScript.FINISH_POS:
			continue
		for dist in range(1, 5):
			var pos: int = a.position + dist
			if pos >= 0 and pos < UrEngineScript.FINISH_POS and int(atk_path[pos]) == tile_d:
				total += DICE_PROBS[dist]
		total += _warrior_snipe_threat(engine, a, atk_path, tile_d, cd)
	return total


func _capture_prob(engine: UrEngineScript, atk: String, dfd: String) -> float:
	var dfd_path: Array = UrEngineScript.PATHS[dfd]
	var total := 0.0
	for d in engine.pieces[dfd]:
		if d.position < 0 or d.position >= UrEngineScript.FINISH_POS:
			continue
		var tile_d: int = int(dfd_path[d.position])
		if UrEngineScript.ROSETTE_TILES.has(tile_d):
			continue
		total += _attacker_threat_on_tile(engine, atk, tile_d)
	return total


func _rosette_control_for(engine: UrEngineScript, faction: String) -> float:
	var path: Array = UrEngineScript.PATHS[faction]
	var total := 0.0
	for p in engine.pieces[faction]:
		if p.position >= 0 and p.position < UrEngineScript.FINISH_POS:
			if UrEngineScript.ROSETTE_TILES.has(int(path[p.position])):
				total += float(class_weights[p.piece_class]["rosette_bonus"])
	return total


func _count_wall_intercepts(engine: UrEngineScript, wall_owner: String, runner: String) -> int:
	var runner_path: Array = UrEngineScript.PATHS[runner]
	var count := 0
	for p in engine.pieces[runner]:
		if p.position < 0 or p.position >= UrEngineScript.FINISH_POS:
			continue
		for dist in range(1, 5):
			var pos: int = p.position + dist
			if pos >= UrEngineScript.FINISH_POS:
				break
			var tid: int = int(runner_path[pos])
			if engine.walls.has(tid):
				for w in engine.walls[tid]:
					if str(w["owner_faction"]) == wall_owner:
						count += 1
						break
	return count


func _sum_progress(engine: UrEngineScript, faction: String) -> float:
	var total := 0.0
	for p in engine.pieces[faction]:
		total += float(p.position + 1)
	return total


func _resource_bank_for(engine: UrEngineScript, faction: String) -> float:
	var scroll_val = engine.faction_scrolls[faction]
	var scroll_num: float = 0.0 if scroll_val == null else float(scroll_val)
	return float(engine.faction_seeds[faction]) + 0.5 * scroll_num


func _evaluate_state(engine: UrEngineScript, root_faction: String) -> float:
	if engine.is_game_over:
		return TERMINAL_WIN_SCORE if int(engine.scores[root_faction]) >= UrEngineScript.WIN_SCORE else -TERMINAL_WIN_SCORE
	var opp: String = UrEngineScript.opponent_of(root_faction)
	var feats := {
		"threatened_prob": _capture_prob(engine, opp, root_faction),
		"rosette_control": _rosette_control_for(engine, root_faction) - _rosette_control_for(engine, opp),
		"race_progress_diff": (_sum_progress(engine, root_faction) - _sum_progress(engine, opp)) / 14.0,
		"resource_bank": _resource_bank_for(engine, root_faction) - _resource_bank_for(engine, opp),
		"wall_intercept": float(_count_wall_intercepts(engine, root_faction, opp) - _count_wall_intercepts(engine, opp, root_faction)),
		"attack_pressure": _capture_prob(engine, root_faction, opp),
	}
	var total := 0.0
	for k in STATE_KEYS:
		total += float(state_weights.get(k, 0.0)) * float(feats[k])
	return total


func _score_brewer_jumps(engine: UrEngineScript, faction: String, old_pos: int, new_pos: int) -> float:
	var path: Array = UrEngineScript.PATHS[faction]
	var total := 0.0
	var limit: int = mini(new_pos, UrEngineScript.FINISH_POS)
	for pos in range(old_pos + 1, limit):
		var occ = engine.occupants[int(path[pos])]
		if occ == null:
			continue
		total += _w("brewer_hit_enemy") if occ.faction != faction else _w("brewer_hit_ally")
	return total


func _score_landing_tile(engine: UrEngineScript, faction: String, tid: int) -> float:
	var bonus := 0.0
	var occ = engine.occupants[tid]
	if occ != null and occ.faction != faction:
		bonus += _w("capture_special") if occ.piece_class != "UNCLASSED" else _w("capture_unclassed")
	if UrEngineScript.ROSETTE_TILES.has(tid):
		bonus += _w("land_rosette")
	if engine.fake_rosettes.has(tid) and engine.fake_rosettes[tid].has(faction):
		bonus += _w("land_fake_rosette")
	return bonus


func _score_move(engine: UrEngineScript, action: ActionDataScript) -> float:
	var faction: String = engine.current_faction
	var piece = engine.pieces[faction][action.piece_idx]
	var path: Array = UrEngineScript.PATHS[faction]
	var new_pos: int = piece.position + action.steps
	var score := float(action.steps) * _w("advance_progress") + float(action.use_farmer_seeds) * _w("use_seed_cost")
	if piece.position == -1:
		score += _w("enter_board")
	if action.place_mason_wall:
		score += _w("place_wall")
	if piece.piece_class == "BREWER":
		score += _score_brewer_jumps(engine, faction, piece.position, new_pos)
	if new_pos == UrEngineScript.FINISH_POS:
		return score + _w("finish_piece")
	score += _score_landing_tile(engine, faction, int(path[new_pos]))
	return score + float(class_weights[piece.piece_class]["priority"])


func _score_action_only(engine: UrEngineScript, action: ActionDataScript) -> float:
	if action.action_type == "SCRIBE_REROLL":
		return _w("scholar_reroll")
	if action.action_type == "WARRIOR_SNIPE":
		var victim = engine.occupants.get(action.target_tile_id, null)
		var cap := _w("capture_special") if (victim != null and victim.piece_class != "UNCLASSED") else _w("capture_unclassed")
		return _w("warrior_snipe") + cap
	if action.action_type == "MASON_WALL":
		return _w("place_wall")
	return _score_move(engine, action)


func _ply2_branch(s1: UrEngineScript, roll: int, root_faction: String) -> float:
	var b_eng: UrEngineScript = MatchSnapshotScript.from_dict(MatchSnapshotScript.to_dict(s1))
	b_eng.last_roll = roll
	b_eng.zeros_count = 4 - roll
	var legal: Array[ActionDataScript] = b_eng.get_legal_actions(roll, 4 - roll)
	if legal.is_empty():
		b_eng.resolve_no_action()
		return _evaluate_state(b_eng, root_faction)
	var is_max: bool = (b_eng.current_faction == root_faction)
	var best: float = -INF if is_max else INF
	for act in legal:
		var val: float = (
			_evaluate_state(b_eng, root_faction)
			if act.action_type == "SCRIBE_REROLL"
			else _evaluate_state(_clone_apply(b_eng, act), root_faction)
		)
		if (is_max and val > best) or (not is_max and val < best):
			best = val
	return best


func _score_expectiminimax(engine: UrEngineScript, action: ActionDataScript) -> float:
	var root: String = engine.current_faction
	var act_s: float = _score_action_only(engine, action)
	if action.action_type == "SCRIBE_REROLL":
		var v0 := _evaluate_state(_clone_apply(engine, action, 0), root)
		var v1 := _evaluate_state(_clone_apply(engine, action, 1), root)
		return act_s + 0.5 * v0 + 0.5 * v1
	var s1 := _clone_apply(engine, action)
	if search_depth == 1 or s1.is_game_over:
		return act_s + _evaluate_state(s1, root)
	var expected := 0.0
	for r in range(5):
		expected += DICE_PROBS[r] * _ply2_branch(s1, r, root)
	return act_s + expected


func choose_action(
	engine: UrEngineScript,
	legal_actions: Array[ActionDataScript],
	rng: RandomNumberGenerator
) -> ActionDataScript:
	if legal_actions.is_empty():
		return null
	var best: ActionDataScript = legal_actions[0]
	var best_score: float = -INF
	for act in legal_actions:
		var s := _score_expectiminimax(engine, act)
		if noise > 0.0 and rng != null:
			s += rng.randf_range(-noise, noise)
		if s > best_score:
			best_score = s
			best = act
	return best
