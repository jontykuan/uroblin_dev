extends RefCounted


func _cleanup_dir(dir_path: String) -> void:
	var save_p := dir_path.path_join("save.json")
	var bak_p := dir_path.path_join("save.bak")
	if FileAccess.file_exists(save_p):
		DirAccess.remove_absolute(save_p)
	if FileAccess.file_exists(bak_p):
		DirAccess.remove_absolute(bak_p)


func run(runner) -> Array[String]:
	var failures: Array[String] = []
	var cm_script = load("res://src/meta/CampaignManager.gd")
	if cm_script == null or not cm_script.can_instantiate():
		failures.append("CampaignManager.gd must exist and compile cleanly")
		return failures

	var test_dir := "user://test_campaign_07"
	DirAccess.make_dir_recursive_absolute(test_dir)
	_cleanup_dir(test_dir)

	_test_roster_builder(cm_script, test_dir, failures)
	_test_victory_settlement(cm_script, test_dir, failures)
	_test_defeat_permadeath(cm_script, test_dir, failures)
	_test_anti_sl_resume_and_backup_recovery(cm_script, runner, test_dir, failures)

	_cleanup_dir(test_dir)
	return failures


func _str_arr(items: Array) -> Array[String]:
	var out: Array[String] = []
	for item in items:
		out.append(str(item))
	return out


func _test_roster_builder(cm_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup_dir(test_dir)
	var cm = cm_script.new(test_dir)
	cm.add_goblin("g1", "MASON")
	cm.add_goblin("g2", "MASON")

	var ok_res: Dictionary = cm.build_match_roster(_str_arr(["g1", "g2"]))
	if not ok_res["ok"] or ok_res["pieces"].size() != 7:
		failures.append("build_match_roster(['g1','g2']) should succeed with 7 pieces")
		return
	if ok_res["pieces"][0].piece_class != "MASON" or ok_res["pieces"][0].roster_id != "g1":
		failures.append("Slot 0 must be MASON g1")
	if ok_res["pieces"][2].piece_class != "UNCLASSED" or ok_res["pieces"][2].roster_id != "":
		failures.append("Slot 2 must auto-fill UNCLASSED with empty roster_id")

	var dup_res: Dictionary = cm.build_match_roster(_str_arr(["g1", "g1"]))
	if dup_res["ok"] or dup_res["error"] != "DUPLICATE_ID":
		failures.append("Expected DUPLICATE_ID error")

	var unk_res: Dictionary = cm.build_match_roster(_str_arr(["missing"]))
	if unk_res["ok"] or unk_res["error"] != "UNKNOWN_ID":
		failures.append("Expected UNKNOWN_ID error")

	var many_ids: Array[String] = ["g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8"]
	var many_res: Dictionary = cm.build_match_roster(many_ids)
	if many_res["ok"] or many_res["error"] != "TOO_MANY_SELECTED":
		failures.append("Expected TOO_MANY_SELECTED error")


func _test_victory_settlement(cm_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup_dir(test_dir)
	var cm = cm_script.new(test_dir)
	cm.add_goblin("g1", "MASON")
	cm.add_goblin("g2", "MASON")
	var snap := {"schema_version": "1.0", "turn_number": 1}
	cm.start_match("MASON", _str_arr(["g1", "g2"]), snap)

	var res: Dictionary = cm.settle_match("MASON", "PLAYER", 2, 4, _str_arr(["WARRIOR", "WARRIOR", "PRIEST"]))
	if res["corruption_delta"] != 9 or res["boss_corruption_total"] != 9:
		failures.append("Expected corruption_delta == 9 and total == 9, got %s" % str(res))
	if res["cg_tier"] != "3..5":
		failures.append("Expected cg_tier == '3..5', got %s" % str(res["cg_tier"]))
	if res["added_goblins"] != 3 or res["lost_goblins"] != 0:
		failures.append("Expected added_goblins=3, lost_goblins=0")

	var cm2 = cm_script.new(test_dir)
	var loaded: Dictionary = cm2.load_save()
	if loaded["status"] != "OK" or loaded["resume_snapshot"] != null:
		failures.append("Active MatchSnapshot must be cleared after victory settlement")


func _test_defeat_permadeath(cm_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup_dir(test_dir)
	var cm = cm_script.new(test_dir)
	cm.add_goblin("g1", "MASON")
	cm.add_goblin("g2", "MASON")
	var snap := {"schema_version": "1.0", "turn_number": 2}
	cm.start_match("WARRIOR", _str_arr(["g1", "g2"]), snap)

	var res: Dictionary = cm.settle_match("WARRIOR", "ENEMY", 7, 1, _str_arr(["WARRIOR"]))
	if res["lost_goblins"] != 2 or res["added_goblins"] != 0:
		failures.append("Defeat must lose 2 deployed goblins and add 0, got %s" % str(res))
	if res["corruption_delta"] != 0 or res["cg_tier"] != "NONE":
		failures.append("Defeat must yield corruption_delta=0 and cg_tier='NONE'")
	if not cm.roster.is_empty():
		failures.append("g1 and g2 must be permanently removed on defeat")

	var cm2 = cm_script.new(test_dir)
	var loaded: Dictionary = cm2.load_save()
	if loaded["resume_snapshot"] != null:
		failures.append("Active MatchSnapshot must be cleared on defeat")


func _test_anti_sl_resume_and_backup_recovery(cm_script, runner, test_dir: String, failures: Array[String]) -> void:
	_cleanup_dir(test_dir)
	var cm = cm_script.new(test_dir)
	cm.add_goblin("g1", "MASON")
	var snap1 := {"schema_version": "1.0", "turn_number": 1, "boss_id": "MASON"}
	cm.start_match("MASON", _str_arr(["g1"]), snap1)
	var snap2 := {"schema_version": "1.0", "turn_number": 5, "boss_id": "MASON"}
	cm.commit_turn_snapshot(snap2)

	var cm_reload = cm_script.new(test_dir)
	var loaded: Dictionary = cm_reload.load_save()
	if loaded["status"] != "OK" or not runner.deep_equals(int(loaded["resume_snapshot"]["turn_number"]), 5):
		failures.append("Reload after commit_turn_snapshot must resume turn_number=5")

	# Corrupt save.json while save.bak is valid -> RECOVERED_FROM_BAK
	var f_bad := FileAccess.open(test_dir.path_join("save.json"), FileAccess.WRITE)
	f_bad.store_string("{")
	f_bad.close()
	var cm_bak = cm_script.new(test_dir)
	var rec: Dictionary = cm_bak.load_save()
	if rec["status"] != "RECOVERED_FROM_BAK":
		failures.append("Expected RECOVERED_FROM_BAK when save.json is corrupt, got %s" % str(rec["status"]))

	# Corrupt BOTH save.json and save.bak -> CORRUPT_BOTH and files remain unmodified
	var f_bak := FileAccess.open(test_dir.path_join("save.bak"), FileAccess.WRITE)
	f_bak.store_string("{")
	f_bak.close()
	var cm_both = cm_script.new(test_dir)
	var both: Dictionary = cm_both.load_save()
	if both["status"] != "CORRUPT_BOTH":
		failures.append("Expected CORRUPT_BOTH, got %s" % str(both["status"]))
	if FileAccess.get_file_as_string(test_dir.path_join("save.json")) != "{":
		failures.append("save.json must remain unmodified on CORRUPT_BOTH")
	if FileAccess.get_file_as_string(test_dir.path_join("save.bak")) != "{":
		failures.append("save.bak must remain unmodified on CORRUPT_BOTH")
