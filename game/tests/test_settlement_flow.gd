extends RefCounted

const MainAppScript = preload("res://src/presentation/MainApp.gd")
const AnimationControllerScript = preload("res://src/presentation/AnimationController.gd")


func _cleanup(dir_path: String) -> void:
	for fname in ["save.json", "save.bak"]:
		var full := dir_path.path_join(fname)
		if FileAccess.file_exists(full):
			DirAccess.remove_absolute(full)


func run(_runner) -> Array[String]:
	var failures: Array[String] = []
	var sv_script = load("res://src/presentation/SettlementView.gd")
	if sv_script == null or not sv_script.can_instantiate():
		failures.append("SettlementView.gd must exist and compile cleanly")
		return failures

	var test_dir := "user://test_settlement_12"
	DirAccess.make_dir_recursive_absolute(test_dir)

	_test_victory_settlement_and_return_to_camp(test_dir, failures)
	_test_defeat_outcome_mapping(sv_script, failures)
	_test_animation_controller_event_log(failures)

	_cleanup(test_dir)
	return failures


func _test_victory_settlement_and_return_to_camp(test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var app = MainAppScript.new()
	app.boot(test_dir)

	if app.camp_view == null or app.settlement_view == null:
		failures.append("MainApp must initialize camp_view and settlement_view on boot")
		app.free()
		return

	app.campaign_manager.boss_corruption["MASON"] = 9
	app.camp_view.select_boss("MASON")
	app.camp_view.launch_match()

	if app.current_screen != "MATCH":
		failures.append("CampView.launch_match() must transition MainApp to 'MATCH', got '%s'" % app.current_screen)

	var result := {
		"boss_id": "MASON",
		"corruption_delta": 9,
		"boss_corruption_total": 9,
		"cg_tier": "3..5",
		"added_goblins": 2,
		"lost_goblins": 0,
	}
	app.board_view.match_settled.emit(result)

	if app.current_screen != "SETTLEMENT":
		failures.append("Expected MainApp.current_screen == 'SETTLEMENT', got '%s'" % app.current_screen)
	var summary: Dictionary = app.settlement_view.last_summary
	if summary.get("outcome", "") != "VICTORY" or summary.get("cg_tier", "") != "3..5":
		failures.append("Expected VICTORY summary with cg_tier '3..5', got %s" % str(summary))

	app.settlement_view.return_to_camp_requested.emit()
	if app.current_screen != "CAMP":
		failures.append("Expected MainApp.current_screen == 'CAMP' after return_to_camp_requested, got '%s'" % app.current_screen)
	if app.camp_view.get_boss_corruption("MASON") != 9:
		failures.append("Expected CampView.get_boss_corruption('MASON') == 9, got %d" % app.camp_view.get_boss_corruption("MASON"))

	app.free()


func _test_defeat_outcome_mapping(sv_script, failures: Array[String]) -> void:
	var sv = sv_script.new()
	var res := {
		"boss_id": "WARRIOR",
		"corruption_delta": 0,
		"boss_corruption_total": 0,
		"cg_tier": "NONE",
		"added_goblins": 0,
		"lost_goblins": 3,
	}
	var summary: Dictionary = sv.present_result(res)
	if summary.get("outcome", "") != "DEFEAT":
		failures.append("cg_tier == 'NONE' must map outcome to 'DEFEAT', got '%s'" % str(summary.get("outcome", "")))
	if int(summary.get("lost_goblins", -1)) != 3:
		failures.append("Expected lost_goblins == 3, got %s" % str(summary.get("lost_goblins", -1)))
	sv.free()


func _test_animation_controller_event_log(failures: Array[String]) -> void:
	var ac = AnimationControllerScript.new()
	var events: Array[Dictionary] = [{"type": "MOVE"}, {"type": "CAPTURE"}]
	ac.play_turn_events(events)
	if ac.event_log.size() != 2 or ac.play_count != 1:
		failures.append("Expected event_log.size()==2 and play_count==1, got %d / %d" % [ac.event_log.size(), ac.play_count])

	# Verify cap of last 50 lines
	var many: Array[Dictionary] = []
	for _i in range(60):
		many.append({"type": "MOVE"})
	ac.play_turn_events(many)
	if ac.event_log.size() != 50:
		failures.append("Expected event_log capped at 50 lines, got %d" % ac.event_log.size())
	ac.free()
