extends SceneTree

var _failures: Array[String] = []


static func deep_equals(a: Variant, b: Variant) -> bool:
	if typeof(a) != typeof(b):
		return false
	if a is Dictionary:
		if a.size() != b.size():
			return false
		for k in a.keys():
			if not b.has(k) or not deep_equals(a[k], b[k]):
				return false
		return true
	if a is Array:
		if a.size() != b.size():
			return false
		for i in range(a.size()):
			if not deep_equals(a[i], b[i]):
				return false
		return true
	return a == b


func _assert_true(cond: bool, msg: String) -> void:
	if not cond:
		_failures.append(msg)
		push_error("FAIL: " + msg)


func _test_layer_purity() -> void:
	var forbidden_words: Array[String] = ["Node", "Control", "Node2D", "SceneTree"]
	var forbidden_paths: Array[String] = ["meta/", "presentation/"]
	var word_regexes: Array[RegEx] = []
	for w in forbidden_words:
		var rx := RegEx.new()
		rx.compile("\\b" + w + "\\b")
		word_regexes.append(rx)
	var dir := DirAccess.open("res://src/logic")
	_assert_true(dir != null, "res://src/logic directory must exist")
	if dir == null:
		return
	dir.list_dir_begin()
	var fname := dir.get_next()
	var checked := 0
	while fname != "":
		if fname.ends_with(".gd"):
			checked += 1
			var text := FileAccess.get_file_as_string("res://src/logic/" + fname)
			for i in range(forbidden_words.size()):
				_assert_true(
					word_regexes[i].search(text) == null,
					"Logic purity violation in %s: found '%s'" % [fname, forbidden_words[i]]
				)
			for p_tok in forbidden_paths:
				_assert_true(text.find(p_tok) == -1, "Logic purity violation in %s: found '%s'" % [fname, p_tok])
		fname = dir.get_next()
	dir.list_dir_end()
	_assert_true(checked >= 4, "Expected at least 4 scripts in res://src/logic, found %d" % checked)


func _test_core_engine_and_snapshot() -> void:
	var engine_script = load("res://src/logic/UrEngine.gd")
	var action_script = load("res://src/logic/ActionData.gd")
	var snap_script = load("res://src/logic/MatchSnapshot.gd")
	var ok_loaded: bool = (
		engine_script != null and engine_script.can_instantiate()
		and action_script != null and action_script.can_instantiate()
		and snap_script != null and snap_script.can_instantiate()
	)
	_assert_true(ok_loaded, "Core logic scripts must load and compile cleanly")
	if not ok_loaded:
		return

	var engine = engine_script.new()
	engine.reset()
	var roll_res: Dictionary = engine.roll_dice([1, 1, 1, 1])
	_assert_true(roll_res["roll"] == 4 and roll_res["zeros_count"] == 0, "roll_dice([1,1,1,1]) == 4,0")

	var act = action_script.new("MOVE", 0, 4)
	var events: Array = engine.apply_action(act)
	var ev_types: Array = []
	for e in events:
		ev_types.append(e["type"])
	_assert_true(deep_equals(ev_types, ["MOVE", "EXTRA_TURN"]), "Rosette move events == [MOVE, EXTRA_TURN]")
	_assert_true(engine.current_faction == "PLAYER" and engine.is_extra_turn == true, "Extra turn state")

	var snap_dict: Dictionary = snap_script.to_dict(engine)
	var parsed = JSON.parse_string(JSON.stringify(snap_dict))
	var restored = snap_script.from_dict(parsed)
	var restored_dict: Dictionary = snap_script.to_dict(restored)
	_assert_true(deep_equals(restored_dict, snap_dict), "MatchSnapshot JSON round-trip with strict int types")

	# resolve_no_action flips faction, clears extra_turn, increments turn_number
	var turn_before: int = engine.turn_number
	var pass_events: Array = engine.resolve_no_action()
	_assert_true(pass_events.size() == 1 and pass_events[0]["type"] == "TURN_SWITCH", "resolve_no_action emits TURN_SWITCH")
	_assert_true(engine.current_faction == "ENEMY", "resolve_no_action flips faction to ENEMY")
	_assert_true(engine.is_extra_turn == false, "resolve_no_action clears is_extra_turn")
	_assert_true(engine.turn_number == turn_before + 1, "resolve_no_action increments turn_number")


func _run_optional_suite(path: String) -> void:
	if not FileAccess.file_exists(path):
		return
	var suite_script = load(path)
	if suite_script == null or not suite_script.can_instantiate():
		_failures.append("Failed to load/compile test suite: " + path)
		return
	var suite = suite_script.new()
	var sub_failures: Array = suite.run(self)
	for f in sub_failures:
		_failures.append(str(f))


func _discover_test_suites() -> Array[String]:
	var suites: Array[String] = []
	var dir := DirAccess.open("res://tests")
	if dir == null:
		return suites
	dir.list_dir_begin()
	var fname := dir.get_next()
	while fname != "":
		if fname.begins_with("test_") and fname.ends_with(".gd"):
			suites.append("res://tests/" + fname)
		fname = dir.get_next()
	dir.list_dir_end()
	suites.sort()
	return suites


func _initialize() -> void:
	_test_layer_purity()
	_test_core_engine_and_snapshot()
	for suite_path in _discover_test_suites():
		_run_optional_suite(suite_path)

	if _failures.is_empty():
		print("ALL GODOT TESTS PASSED")
		quit(0)
	else:
		print("GODOT TESTS FAILED: %d failure(s)" % _failures.size())
		for msg in _failures:
			print("  - " + msg)
		quit(1)
