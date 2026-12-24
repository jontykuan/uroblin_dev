extends RefCounted

const UrEngineScript = preload("res://src/logic/UrEngine.gd")
const AiControllerScript = preload("res://src/logic/AiController.gd")
const CampaignManagerScript = preload("res://src/meta/CampaignManager.gd")
const BoardViewScript = preload("res://src/presentation/BoardView.gd")
const AnimationControllerScript = preload("res://src/presentation/AnimationController.gd")


class SpyCampaignManager extends CampaignManagerScript:
	var commit_count: int = 0

	func commit_turn_snapshot(snapshot: Dictionary) -> Error:
		commit_count += 1
		return super.commit_turn_snapshot(snapshot)


func _cleanup(dir_path: String) -> void:
	for fname in ["save.json", "save.bak"]:
		var full := dir_path.path_join(fname)
		if FileAccess.file_exists(full):
			DirAccess.remove_absolute(full)


func run(_runner) -> Array[String]:
	var failures: Array[String] = []
	var hud_script = load("res://src/presentation/MatchHud.gd")
	if hud_script == null or not hud_script.can_instantiate():
		failures.append("MatchHud.gd must exist and compile cleanly")
		return failures

	var test_dir := "user://test_match_hud_11"
	DirAccess.make_dir_recursive_absolute(test_dir)

	_test_board_hit_testing(test_dir, failures)
	_test_player_roll_select_confirm(hud_script, test_dir, failures)
	_test_zero_action_auto_pass(hud_script, test_dir, failures)
	_test_enemy_ai_turn_step(hud_script, test_dir, failures)

	_cleanup(test_dir)
	return failures


func _make_board(test_dir: String) -> Array:
	var engine = UrEngineScript.new()
	engine.reset(["UNCLASSED"], ["WARRIOR"], "WARRIOR")
	var ai = AiControllerScript.new()
	ai.load_weights("res://data/ai_weights/default_weights.json")
	var cm = SpyCampaignManager.new(test_dir)
	var anim = AnimationControllerScript.new()
	var bv = BoardViewScript.new()
	bv.setup(engine, ai, cm, anim)
	return [bv, engine, cm, anim]


func _test_board_hit_testing(test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var pack := _make_board(test_dir)
	var bv = pack[0]
	var anim = pack[3]
	bv.cell_size = 64.0

	var t7: int = bv.tile_at_local_pos(Vector2(3.5 * 64.0, 1.5 * 64.0))
	if t7 != 7:
		failures.append("Expected tile_at_local_pos(3.5*64, 1.5*64) == 7, got %d" % t7)
	var gap: int = bv.tile_at_local_pos(Vector2(4.5 * 64.0, 0.5 * 64.0))
	if gap != -1:
		failures.append("Expected gap cell tile_at_local_pos == -1, got %d" % gap)
	bv.free()
	anim.free()


func _test_player_roll_select_confirm(hud_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var pack := _make_board(test_dir)
	var bv = pack[0]
	var engine = pack[1]
	var cm = pack[2]
	var anim = pack[3]
	var hud = hud_script.new()
	hud.bind(bv)

	var res: Dictionary = hud.roll_for_current_turn([1, 1, 1, 1])
	if res["auto_passed"] != false or not res["selectable_pieces"].has(0):
		failures.append("Expected auto_passed=false and selectable_pieces containing 0")

	# Non-selectable piece (e.g. index 99) must return []
	var bad_acts: Array = hud.select_piece(99)
	if not bad_acts.is_empty():
		failures.append("select_piece(99) must return []")

	var acts: Array = hud.select_piece(0)
	if acts.is_empty() or acts[0].piece_idx != 0:
		failures.append("select_piece(0) must return >= 1 ActionData for piece_idx=0")
	else:
		hud.confirm_action(acts[0])
		if engine.pieces["PLAYER"][0].position != 3:
			failures.append("Expected piece 0 at position 3 (ROSETTE), got %d" % engine.pieces["PLAYER"][0].position)
		if cm.commit_count != 1:
			failures.append("Expected commit_count == 1 after confirm_action, got %d" % cm.commit_count)

	hud.free()
	bv.free()
	anim.free()


func _test_zero_action_auto_pass(hud_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var pack := _make_board(test_dir)
	var bv = pack[0]
	var engine = pack[1]
	var cm = pack[2]
	var anim = pack[3]
	var hud = hud_script.new()
	hud.bind(bv)

	var res: Dictionary = hud.roll_for_current_turn([0, 0, 0, 0])
	if res["auto_passed"] != true:
		failures.append("Expected auto_passed == true on roll=0 with 0 legal actions")
	if engine.current_faction != "ENEMY":
		failures.append("Expected current_faction == 'ENEMY' after auto-pass, got '%s'" % engine.current_faction)
	if cm.commit_count != 1 or cm.active_snapshot == null:
		failures.append("Expected CampaignManager.active_snapshot committed on auto-pass")

	hud.free()
	bv.free()
	anim.free()


func _test_enemy_ai_turn_step(hud_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var pack := _make_board(test_dir)
	var bv = pack[0]
	var engine = pack[1]
	var anim = pack[3]
	engine.current_faction = "ENEMY"

	var hud = hud_script.new()
	hud.bind(bv)
	var steps: int = hud.step_ai_turn([1, 0, 0, 0])
	if steps < 1:
		failures.append("Expected step_ai_turn step count >= 1, got %d" % steps)
	if engine.current_faction != "PLAYER" and not engine.is_game_over:
		failures.append("Expected current_faction == 'PLAYER' after step_ai_turn, got '%s'" % engine.current_faction)

	hud.free()
	bv.free()
	anim.free()
