extends RefCounted

const ActionDataScript = preload("res://src/logic/ActionData.gd")
const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")


func run(runner) -> Array[String]:
	var failures: Array[String] = []
	_test_parity_fixtures(runner, failures)
	_test_scholar_and_diviner_legal_actions(runner, failures)
	return failures


func _test_parity_fixtures(runner, failures: Array[String]) -> void:
	var raw := FileAccess.get_file_as_string("res://tests/fixtures/parity_fixtures.json")
	var fixtures = JSON.parse_string(raw)
	if not (fixtures is Array) or fixtures.size() < 14:
		failures.append("parity_fixtures.json must contain >= 14 cases")
		return

	for f in fixtures:
		var name: String = str(f["name"])
		var engine = MatchSnapshotScript.from_dict(f["initial_snapshot"])
		var events: Array = []
		if f["action"] == null:
			events = engine.resolve_no_action()
		else:
			var act = ActionDataScript.from_dict(f["action"])
			var rng_die: int = -1 if f["rng_die"] == null else int(f["rng_die"])
			events = engine.apply_action(act, rng_die)

		var actual_types: Array = []
		for e in events:
			actual_types.append(str(e["type"]))
		var expected_types: Array = f["expected_event_types"]
		if not runner.deep_equals(actual_types, expected_types):
			failures.append("Fixture '%s' event types mismatch: got %s expected %s" % [name, str(actual_types), str(expected_types)])

		var actual_snap: Dictionary = MatchSnapshotScript.to_dict(engine)
		var expected_snap: Dictionary = MatchSnapshotScript.to_dict(MatchSnapshotScript.from_dict(f["expected_snapshot"]))
		if not runner.deep_equals(actual_snap, expected_snap):
			failures.append("Fixture '%s' snapshot mismatch" % name)


func _test_scholar_and_diviner_legal_actions(runner, failures: Array[String]) -> void:
	var engine = UrEngineScript.new()
	engine.reset(["SCRIBE", "DIVINER"], ["UNCLASSED"])
	engine.pieces["PLAYER"][0].position = 3
	engine.occupants[0] = engine.pieces["PLAYER"][0]
	engine.pieces["PLAYER"][1].position = 1
	engine.occupants[2] = engine.pieces["PLAYER"][1]
	engine.last_roll = 0
	engine.zeros_count = 4
	engine.scholar_reroll_used = false

	var actions: Array = engine.get_legal_actions(0, 4)
	var types: Array = []
	for a in actions:
		types.append(a.action_type)
	if not types.has("SCRIBE_REROLL"):
		failures.append("Expected SCRIBE_REROLL, got: %s" % str(types))
		return

	var reroll_act = ActionDataScript.new("SCRIBE_REROLL", -1)
	engine.apply_action(reroll_act, 1)
	if engine.last_roll != 1 or not engine.scholar_reroll_used or engine.current_faction != "PLAYER":
		failures.append("SCRIBE_REROLL did not update last_roll=1 / scholar_reroll_used=true")
	var after_actions: Array = engine.get_legal_actions(1, 3)
	for a in after_actions:
		if a.action_type == "SCRIBE_REROLL":
			failures.append("Unexpected SCRIBE_REROLL after reroll to roll=1")
	if not runner.deep_equals(engine.zeros_count, 3):
		failures.append("Expected zeros_count == 3 after reroll")
