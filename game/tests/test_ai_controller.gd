extends RefCounted

const ActionDataScript = preload("res://src/logic/ActionData.gd")
const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")


func run(runner) -> Array[String]:
	var failures: Array[String] = []
	var ai_script = load("res://src/logic/AiController.gd")
	if ai_script == null or not ai_script.can_instantiate():
		failures.append("AiController.gd must exist and compile cleanly")
		return failures

	_test_ai_eval_fixtures_parity(ai_script, runner, failures)
	_test_empty_actions_returns_null(ai_script, failures)
	_test_malformed_v11_weights_validation(ai_script, failures)
	_test_depth2_does_not_mutate_engine(ai_script, runner, failures)
	return failures


func _test_ai_eval_fixtures_parity(ai_script, runner, failures: Array[String]) -> void:
	var raw := FileAccess.get_file_as_string("res://tests/fixtures/ai_eval_fixtures.json")
	var fixtures = JSON.parse_string(raw)
	if not (fixtures is Array) or fixtures.size() < 6:
		failures.append("ai_eval_fixtures.json must contain >= 6 cases")
		return

	var tmp_w := "user://test_ai_eval_w.json"
	for f in fixtures:
		var name: String = str(f["name"])
		var fw := FileAccess.open(tmp_w, FileAccess.WRITE)
		fw.store_string(JSON.stringify(f["weights"]))
		fw.close()

		var ai = ai_script.new()
		var err: Error = ai.load_weights(tmp_w)
		if err != OK:
			failures.append("Fixture '%s' failed load_weights with %d" % [name, err])
			continue

		var engine = MatchSnapshotScript.from_dict(f["initial_snapshot"])
		var legal: Array[ActionDataScript] = engine.get_legal_actions(int(f["roll"]), int(f["zeros_count"]))
		var rng := RandomNumberGenerator.new()
		rng.seed = 11
		var chosen = ai.choose_action(engine, legal, rng)
		var expected_act = ActionDataScript.from_dict(f["expected_action_dict"]).to_dict()
		if chosen == null or not runner.deep_equals(chosen.to_dict(), expected_act):
			failures.append(
				"AI parity mismatch on '%s': got %s expected %s"
				% [name, "null" if chosen == null else str(chosen.to_dict()), str(expected_act)]
			)
	DirAccess.remove_absolute(tmp_w)


func _test_empty_actions_returns_null(ai_script, failures: Array[String]) -> void:
	var ai = ai_script.new()
	ai.load_weights("res://data/ai_weights/default_weights.json")
	var engine = UrEngineScript.new()
	var empty: Array[ActionDataScript] = []
	var rng := RandomNumberGenerator.new()
	rng.seed = 1
	if ai.choose_action(engine, empty, rng) != null:
		failures.append("Expected null for empty legal_actions")


func _check_invalid_dict(ai_script, bad_dict: Dictionary, label: String, failures: Array[String]) -> void:
	var tmp := "user://test_bad_v11_weights.json"
	var fh := FileAccess.open(tmp, FileAccess.WRITE)
	fh.store_string(JSON.stringify(bad_dict))
	fh.close()
	var ai = ai_script.new()
	if ai.load_weights(tmp) != ERR_INVALID_DATA:
		failures.append("Expected ERR_INVALID_DATA for: " + label)
	DirAccess.remove_absolute(tmp)


func _test_malformed_v11_weights_validation(ai_script, failures: Array[String]) -> void:
	var base: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://data/ai_weights/default_weights.json"))

	var bad_ver: Dictionary = base.duplicate(true)
	bad_ver["schema_version"] = "1.0"
	_check_invalid_dict(ai_script, bad_ver, "schema_version == 1.0", failures)

	var bad_state: Dictionary = base.duplicate(true)
	bad_state["state_weights"].erase("threatened_prob")
	_check_invalid_dict(ai_script, bad_state, "missing threatened_prob", failures)

	var bad_cls: Dictionary = base.duplicate(true)
	bad_cls["class_weights"]["MASON"].erase("rosette_bonus")
	_check_invalid_dict(ai_script, bad_cls, "missing MASON rosette_bonus", failures)

	var bad_depth: Dictionary = base.duplicate(true)
	bad_depth["search_depth"] = 3
	_check_invalid_dict(ai_script, bad_depth, "search_depth == 3", failures)


func _test_depth2_does_not_mutate_engine(ai_script, runner, failures: Array[String]) -> void:
	var ai = ai_script.new()
	if ai.load_weights("res://data/ai_weights/default_weights.json") != OK:
		failures.append("default_weights.json v1.1 must load cleanly")
		return
	var engine = UrEngineScript.new()
	engine.reset(["MASON"], ["WARRIOR"])
	engine.pieces["PLAYER"][5].position = 4
	engine.occupants[4] = engine.pieces["PLAYER"][5]
	engine.pieces["ENEMY"][5].position = 6
	engine.occupants[6] = engine.pieces["ENEMY"][5]
	var snap_before: Dictionary = MatchSnapshotScript.to_dict(engine)

	var legal: Array[ActionDataScript] = engine.get_legal_actions(2, 2)
	var rng := RandomNumberGenerator.new()
	rng.seed = 11
	var _pick = ai.choose_action(engine, legal, rng)
	var snap_after: Dictionary = MatchSnapshotScript.to_dict(engine)
	if not runner.deep_equals(snap_before, snap_after):
		failures.append("Depth-2 choose_action mutated caller's engine state")
