extends RefCounted

const CampaignManagerScript = preload("res://src/meta/CampaignManager.gd")


func _cleanup(dir_path: String) -> void:
	for fname in ["save.json", "save.bak"]:
		var full := dir_path.path_join(fname)
		if FileAccess.file_exists(full):
			DirAccess.remove_absolute(full)


func run(runner) -> Array[String]:
	var failures: Array[String] = []
	var cv_script = load("res://src/presentation/CampView.gd")
	if cv_script == null or not cv_script.can_instantiate():
		failures.append("CampView.gd must exist and compile cleanly")
		return failures

	var test_dir := "user://test_camp_view_10"
	DirAccess.make_dir_recursive_absolute(test_dir)

	_test_preview_and_corruption(cv_script, runner, test_dir, failures)
	_test_eight_selection_rejected(cv_script, test_dir, failures)
	_test_king_launch_and_invalid_boss(cv_script, test_dir, failures)

	_cleanup(test_dir)
	return failures


func _test_preview_and_corruption(cv_script, runner, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var cm = CampaignManagerScript.new(test_dir)
	cm.add_goblin("g1", "MASON")
	cm.add_goblin("g2", "WARRIOR")
	cm.boss_corruption["MASON"] = 9

	var cv = cv_script.new()
	cv.bind_campaign(cm)
	var toggled: Dictionary = cv.toggle_roster_id("g1")
	var expected_preview: Array = [
		"MASON", "UNCLASSED", "UNCLASSED", "UNCLASSED", "UNCLASSED", "UNCLASSED", "UNCLASSED"
	]
	if toggled["error"] != "":
		failures.append("Expected empty error on toggle_roster_id('g1'), got '%s'" % str(toggled["error"]))
	if not runner.deep_equals(toggled["preview_classes"], expected_preview):
		failures.append("Preview classes mismatch: got %s" % str(toggled["preview_classes"]))
	if cv.get_boss_corruption("MASON") != 9:
		failures.append("Expected get_boss_corruption('MASON') == 9, got %d" % cv.get_boss_corruption("MASON"))
	cv.free()


func _test_eight_selection_rejected(cv_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var cm = CampaignManagerScript.new(test_dir)
	for i in range(1, 9):
		cm.add_goblin("g%d" % i, "MASON")

	var cv = cv_script.new()
	cv.bind_campaign(cm)
	for i in range(1, 8):
		cv.toggle_roster_id("g%d" % i)
	var eighth: Dictionary = cv.toggle_roster_id("g8")
	if eighth["error"] != "TOO_MANY_SELECTED":
		failures.append("Expected TOO_MANY_SELECTED on 8th toggle, got '%s'" % str(eighth["error"]))
	if eighth["selected_ids"].size() != 7:
		failures.append("Expected selected_ids.size() == 7 after rejected 8th toggle, got %d" % eighth["selected_ids"].size())
	cv.free()


func _test_king_launch_and_invalid_boss(cv_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var cm = CampaignManagerScript.new(test_dir)
	cm.add_goblin("g1", "MASON")

	var cv = cv_script.new()
	cv.bind_campaign(cm)
	if cv.select_boss("INVALID_BOSS") != false:
		failures.append("select_boss('INVALID_BOSS') must return false")
	if cv.select_boss("KING") != true:
		failures.append("select_boss('KING') must return true")
	cv.toggle_roster_id("g1")

	var started_calls: Array = []
	cv.match_started.connect(func(eng, b_id: String): started_calls.append([eng, b_id]))

	var res: Dictionary = cv.launch_match()
	if not res["ok"] or res["engine"] == null:
		failures.append("launch_match() must succeed with non-null engine")
		cv.free()
		return
	var eng = res["engine"]
	if not eng.is_king_boss:
		failures.append("King boss match must have engine.is_king_boss == true")
	if eng.pieces["ENEMY"].size() != 7:
		failures.append("King boss must have 7 ENEMY pieces, got %d" % eng.pieces["ENEMY"].size())
	if eng.pieces["PLAYER"][0].piece_class != "MASON":
		failures.append("PLAYER slot 0 must be MASON, got '%s'" % eng.pieces["PLAYER"][0].piece_class)
	if cm.active_snapshot == null:
		failures.append("CampaignManager.active_snapshot must be non-null after launch_match()")
	if started_calls.size() != 1 or started_calls[0][1] != "KING":
		failures.append("match_started signal must fire once with boss_id 'KING'")
	cv.free()
