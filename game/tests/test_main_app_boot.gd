extends RefCounted

const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")
const CampaignManagerScript = preload("res://src/meta/CampaignManager.gd")


func _cleanup(dir_path: String) -> void:
	for fname in ["save.json", "save.bak"]:
		var full := dir_path.path_join(fname)
		if FileAccess.file_exists(full):
			DirAccess.remove_absolute(full)


func run(_runner) -> Array[String]:
	var failures: Array[String] = []
	_test_project_main_scene(failures)

	var app_script = load("res://src/presentation/MainApp.gd")
	if app_script == null or not app_script.can_instantiate():
		failures.append("MainApp.gd must exist and compile cleanly")
		return failures

	var test_dir := "user://test_main_app_09"
	DirAccess.make_dir_recursive_absolute(test_dir)

	_test_clean_boot_goes_to_camp(app_script, test_dir, failures)
	_test_active_snapshot_resumes_match(app_script, test_dir, failures)
	_test_corrupt_both_dialog_and_explicit_reset(app_script, test_dir, failures)

	_cleanup(test_dir)
	return failures


func _test_project_main_scene(failures: Array[String]) -> void:
	var cfg := ConfigFile.new()
	var err := cfg.load("res://project.godot")
	if err != OK:
		failures.append("Could not load res://project.godot")
		return
	var main_scene: String = str(cfg.get_value("application", "run/main_scene", ""))
	if main_scene != "res://scenes/Main.tscn":
		failures.append("project.godot run/main_scene must be 'res://scenes/Main.tscn', got '%s'" % main_scene)
	if not FileAccess.file_exists("res://scenes/Main.tscn"):
		failures.append("res://scenes/Main.tscn must exist")


func _test_clean_boot_goes_to_camp(app_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var app = app_script.new()
	var screen: String = app.boot(test_dir)
	if screen != "CAMP" or app.current_screen != "CAMP":
		failures.append("Clean boot must route to CAMP, got '%s' / '%s'" % [screen, app.current_screen])
	app.free()


func _test_active_snapshot_resumes_match(app_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	var engine = UrEngineScript.new()
	engine.reset(["UNCLASSED"], ["MASON"], "MASON")
	var cm = CampaignManagerScript.new(test_dir)
	var empty_ids: Array[String] = []
	cm.start_match("MASON", empty_ids, MatchSnapshotScript.to_dict(engine))

	var app = app_script.new()
	var screen: String = app.boot(test_dir)
	if screen != "MATCH" or app.current_screen != "MATCH":
		failures.append("Active snapshot must route to MATCH, got '%s'" % screen)
	elif app.board_view == null or app.board_view.engine == null or app.board_view.engine.boss_id != "MASON":
		failures.append("Resumed board_view.engine.boss_id must equal 'MASON'")
	app.free()


func _test_corrupt_both_dialog_and_explicit_reset(app_script, test_dir: String, failures: Array[String]) -> void:
	_cleanup(test_dir)
	for fname in ["save.json", "save.bak"]:
		var f := FileAccess.open(test_dir.path_join(fname), FileAccess.WRITE)
		f.store_string("{")
		f.close()

	var app = app_script.new()
	var screen: String = app.boot(test_dir)
	if screen != "CORRUPT_DIALOG" or app.current_screen != "CORRUPT_DIALOG":
		failures.append("CORRUPT_BOTH must route to CORRUPT_DIALOG, got '%s'" % screen)
	if FileAccess.get_file_as_string(test_dir.path_join("save.json")) != "{":
		failures.append("save.json must remain untouched on CORRUPT_BOTH before explicit confirm")

	var after_reset: String = app.confirm_corrupt_reset()
	if after_reset != "CAMP" or app.current_screen != "CAMP":
		failures.append("confirm_corrupt_reset() must route to CAMP, got '%s'" % after_reset)
	var reload_res: Dictionary = app.campaign_manager.load_save()
	if reload_res["status"] != "OK":
		failures.append("After confirm_corrupt_reset(), load_save status must be OK, got '%s'" % str(reload_res["status"]))
	app.free()
