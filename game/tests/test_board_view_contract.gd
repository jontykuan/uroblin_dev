extends RefCounted

const ActionDataScript = preload("res://src/logic/ActionData.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")
const AiControllerScript = preload("res://src/logic/AiController.gd")
const CampaignManagerScript = preload("res://src/meta/CampaignManager.gd")


class SpyCampaignManager extends CampaignManagerScript:
	var commit_count: int = 0

	func commit_turn_snapshot(snapshot: Dictionary) -> Error:
		commit_count += 1
		return super.commit_turn_snapshot(snapshot)


func run(runner) -> Array[String]:
	var failures: Array[String] = []
	var bv_script = load("res://src/presentation/BoardView.gd")
	var pn_script = load("res://src/presentation/PieceNode.gd")
	var ac_script = load("res://src/presentation/AnimationController.gd")
	if bv_script == null or pn_script == null or ac_script == null:
		failures.append("BoardView.gd, PieceNode.gd, and AnimationController.gd must exist")
		return failures

	var test_dir := "user://test_board_view_08"
	DirAccess.make_dir_recursive_absolute(test_dir)

	_test_selectable_pieces_and_faction_actions(bv_script, ac_script, runner, test_dir, failures)
	_test_submit_action_and_ai_turn(bv_script, ac_script, runner, test_dir, failures)
	_test_victory_settlement_cg_tier(bv_script, ac_script, test_dir, failures)

	DirAccess.remove_absolute(test_dir.path_join("save.json"))
	DirAccess.remove_absolute(test_dir.path_join("save.bak"))
	return failures


func _test_selectable_pieces_and_faction_actions(bv_script, ac_script, runner, test_dir: String, failures: Array[String]) -> void:
	var engine = UrEngineScript.new()
	engine.reset(["SCRIBE"], ["UNCLASSED"])
	# Finish pieces 1,2,3,4,6 so only piece 0 (staging) and piece 5 (SCRIBE at pos 3 ROSETTE) have moves + SCRIBE_REROLL
	for idx in [1, 2, 3, 4, 6]:
		engine.pieces["PLAYER"][idx].position = 14
	engine.pieces["PLAYER"][5].position = 3
	engine.occupants[0] = engine.pieces["PLAYER"][5]
	engine.last_roll = 2
	engine.zeros_count = 2

	var ai = AiControllerScript.new()
	ai.load_weights("res://data/ai_weights/default_weights.json")
	var cm = SpyCampaignManager.new(test_dir)
	var anim = ac_script.new()
	var bv = bv_script.new()
	bv.setup(engine, ai, cm, anim)

	var selectable: Array[int] = bv.get_selectable_pieces()
	var faction_acts: Array = bv.get_faction_actions()
	if not runner.deep_equals(selectable, [0, 5]):
		failures.append("Expected selectable pieces [0, 5], got %s" % str(selectable))
	if faction_acts.size() != 1 or faction_acts[0].action_type != "SCRIBE_REROLL":
		failures.append("Expected 1 SCRIBE_REROLL faction action, got %d" % faction_acts.size())
	bv.free()
	anim.free()


func _test_submit_action_and_ai_turn(bv_script, ac_script, runner, test_dir: String, failures: Array[String]) -> void:
	var engine = UrEngineScript.new()
	engine.reset(["MASON"], ["WARRIOR"])
	engine.pieces["PLAYER"][5].position = 5
	engine.occupants[5] = engine.pieces["PLAYER"][5]
	engine.last_roll = 2
	engine.zeros_count = 2

	var ai = AiControllerScript.new()
	ai.load_weights("res://data/ai_weights/default_weights.json")
	var cm = SpyCampaignManager.new(test_dir)
	var anim = ac_script.new()
	var bv = bv_script.new()
	bv.setup(engine, ai, cm, anim)

	var act = ActionDataScript.new("MASON_WALL", 5, 2, 7, 0, false, false)
	bv.submit_action(act)
	if cm.commit_count != 1:
		failures.append("Expected commit_turn_snapshot called 1 time after player submit_action, got %d" % cm.commit_count)
	if anim.play_count != 1 or anim.played_events.is_empty():
		failures.append("Expected AnimationController.play_turn_events called once with events")
	var ev_types: Array = []
	for e in anim.played_events:
		ev_types.append(str(e["type"]))
	if not runner.deep_equals(ev_types, ["WALL_PLACE", "TURN_SWITCH"]):
		failures.append("Unexpected played_events: %s" % str(ev_types))

	# Now ENEMY turn
	engine.last_roll = 2
	engine.zeros_count = 2
	bv.execute_ai_turn()
	if cm.commit_count != 2:
		failures.append("Expected commit_turn_snapshot count 2 after execute_ai_turn, got %d" % cm.commit_count)
	if anim.play_count != 2:
		failures.append("Expected AnimationController.play_count == 2 after execute_ai_turn")
	bv.free()
	anim.free()


func _test_victory_settlement_cg_tier(bv_script, ac_script, test_dir: String, failures: Array[String]) -> void:
	var engine = UrEngineScript.new()
	engine.reset(["UNCLASSED"], ["MASON"], "MASON")
	for p in engine.pieces["PLAYER"]:
		p.position = 14
	engine.pieces["PLAYER"][0].position = 12
	engine.occupants[12] = engine.pieces["PLAYER"][0]
	engine.scores["PLAYER"] = 6
	engine.scores["ENEMY"] = 1  # 7 - 1 = 6 -> cg_tier "6..7"
	engine.last_roll = 2
	engine.zeros_count = 2

	var ai = AiControllerScript.new()
	ai.load_weights("res://data/ai_weights/default_weights.json")
	var cm = SpyCampaignManager.new(test_dir)
	var anim = ac_script.new()
	var bv = bv_script.new()
	bv.setup(engine, ai, cm, anim)

	var settled_results: Array = []
	bv.match_settled.connect(func(res: Dictionary): settled_results.append(res))
	bv.submit_action(ActionDataScript.new("MOVE", 0, 2))

	if settled_results.size() != 1 or settled_results[0]["cg_tier"] != "6..7":
		failures.append("Expected match_settled with cg_tier=='6..7', got %s" % str(settled_results))
	if anim.last_cg_tier != "6..7":
		failures.append("Expected AnimationController.last_cg_tier == '6..7', got '%s'" % anim.last_cg_tier)
	bv.free()
	anim.free()
