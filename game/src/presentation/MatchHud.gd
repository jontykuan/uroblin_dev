extends Control
class_name MatchHud

const ActionDataScript = preload("res://src/logic/ActionData.gd")
const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")

const AI_STEP_CAP: int = 16

var board_view = null
var selected_piece_idx: int = -1
var cached_piece_actions: Array[ActionDataScript] = []
var _ui_built: bool = false
var _has_rolled_this_turn: bool = false
var _ai_busy: bool = false
var _info_label: Label = null
var _dice_box: HBoxContainer = null
var _roll_btn: Button = null
var _faction_box: VBoxContainer = null
var _pieces_box: HFlowContainer = null
var _actions_box: VBoxContainer = null
var _log_label: Label = null
var _hud_frame_rect: TextureRect = null
var _turn_banner_rect: TextureRect = null
var _goblin_squad_rect: TextureRect = null
var _boss_portrait_rect: TextureRect = null


func _ensure_ui() -> void:
	if _ui_built:
		return
	_ui_built = true
	_hud_frame_rect = TextureRect.new()
	_hud_frame_rect.texture = AssetRegistryScript.get_hud_frame_texture()
	_hud_frame_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	_hud_frame_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_hud_frame_rect.stretch_mode = TextureRect.STRETCH_SCALE
	_hud_frame_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_hud_frame_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_hud_frame_rect.z_index = -1
	add_child(_hud_frame_rect)

	_turn_banner_rect = TextureRect.new()
	_turn_banner_rect.position = Vector2(96, 16)
	_turn_banner_rect.size = Vector2(464, 72)
	_turn_banner_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_turn_banner_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_turn_banner_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_turn_banner_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_turn_banner_rect)

	_goblin_squad_rect = TextureRect.new()
	_goblin_squad_rect.texture = AssetRegistryScript.get_goblin_squad_texture()
	_goblin_squad_rect.position = Vector2(24, 412)
	_goblin_squad_rect.size = Vector2(200, 224)
	_goblin_squad_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_goblin_squad_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_goblin_squad_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_goblin_squad_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_goblin_squad_rect)

	_boss_portrait_rect = TextureRect.new()
	_boss_portrait_rect.position = Vector2(420, 412)
	_boss_portrait_rect.size = Vector2(168, 224)
	_boss_portrait_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_boss_portrait_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_boss_portrait_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_boss_portrait_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_boss_portrait_rect)

	var panel := PanelContainer.new()
	panel.position = Vector2(660, 20)
	panel.custom_minimum_size = Vector2(460, 600)
	var root := VBoxContainer.new()
	root.add_theme_constant_override("separation", 8)

	_info_label = Label.new()
	_info_label.autowrap_mode = TextServer.AUTOWRAP_WORD
	root.add_child(_info_label)

	_dice_box = HBoxContainer.new()
	_dice_box.add_theme_constant_override("separation", 6)
	root.add_child(_dice_box)

	_roll_btn = Button.new()
	_roll_btn.text = "擲骰 (Roll Dice)"
	_roll_btn.pressed.connect(_on_roll_pressed)
	root.add_child(_roll_btn)

	_faction_box = VBoxContainer.new()
	root.add_child(_faction_box)

	var p_hdr := Label.new()
	p_hdr.text = "可選棋子（或直接點擊左側棋盤）："
	root.add_child(p_hdr)

	_pieces_box = HFlowContainer.new()
	root.add_child(_pieces_box)

	var a_hdr := Label.new()
	a_hdr.text = "子動作選單："
	root.add_child(a_hdr)

	_actions_box = VBoxContainer.new()
	root.add_child(_actions_box)

	var l_hdr := Label.new()
	l_hdr.text = "戰報 (TurnEvent)："
	root.add_child(l_hdr)

	_log_label = Label.new()
	_log_label.autowrap_mode = TextServer.AUTOWRAP_WORD
	root.add_child(_log_label)

	panel.add_child(root)
	add_child(panel)


func _format_action(act: ActionDataScript) -> String:
	if act.action_type == "SCRIBE_REROLL":
		return "書記官重擲 1 顆 0 骰 (SCRIBE_REROLL)"
	if act.action_type == "WARRIOR_SNIPE":
		return "戰士狙擊 格 #%d (距離 %d)" % [act.target_tile_id, act.steps]
	if act.action_type == "MASON_WALL":
		return "石匠放棄移動，於格 #%d 蓋永久牆" % act.target_tile_id
	var seed_txt := " (+1種子)" if act.use_farmer_seeds > 0 else ""
	return "移動棋子 #%d 前進 %d 步%s" % [act.piece_idx, act.steps, seed_txt]


func _clear_box(box: Control) -> void:
	for c in box.get_children():
		c.queue_free()


func _refresh_ui() -> void:
	_ensure_ui()
	_clear_box(_faction_box)
	_clear_box(_pieces_box)
	_clear_box(_actions_box)
	if _dice_box != null:
		_clear_box(_dice_box)
	if board_view == null or board_view.engine == null:
		return
	var eng = board_view.engine
	if _hud_frame_rect != null and _hud_frame_rect.texture == null:
		_hud_frame_rect.texture = AssetRegistryScript.get_hud_frame_texture()
	if _turn_banner_rect != null:
		_turn_banner_rect.texture = AssetRegistryScript.get_turn_banner_texture(eng.current_faction)
	if _goblin_squad_rect != null and _goblin_squad_rect.texture == null:
		_goblin_squad_rect.texture = AssetRegistryScript.get_goblin_squad_texture()
	if _boss_portrait_rect != null:
		_boss_portrait_rect.texture = AssetRegistryScript.get_portrait_texture(eng.boss_id, 0)
	if _dice_box != null:
		var ones: int = clampi(int(eng.last_roll), 0, 4)
		var tex_1: Texture2D = AssetRegistryScript.get_board_texture("dice_1.png")
		var tex_0: Texture2D = AssetRegistryScript.get_board_texture("dice_0.png")
		for di in range(4):
			var dtex: Texture2D = tex_1 if di < ones else tex_0
			if dtex != null:
				var tr := TextureRect.new()
				tr.texture = dtex
				tr.custom_minimum_size = Vector2(36, 36)
				tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
				tr.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
				tr.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST
				_dice_box.add_child(tr)
		var seed_tex: Texture2D = AssetRegistryScript.get_board_texture("icon_seed.png")
		if seed_tex != null:
			for _si in range(int(eng.faction_seeds["PLAYER"])):
				var str_icon := TextureRect.new()
				str_icon.texture = seed_tex
				str_icon.custom_minimum_size = Vector2(28, 28)
				str_icon.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
				str_icon.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
				str_icon.texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST
				_dice_box.add_child(str_icon)
	var est_corruption: int = maxi(0, 7 - int(eng.scores["ENEMY"])) + int(eng.enemy_captured_total)
	_info_label.text = (
		"關主: %s | 回合: %d | 當前: %s\n比分: 玩家 %d/7 vs 敵方 %d/7\n骰點: %d (0骰:%d) | 種子: 玩家 %d / 敵方 %d\n本場捕獲: %d | 預估墮落: +%d"
		% [
			eng.boss_id,
			eng.turn_number,
			eng.current_faction,
			int(eng.scores["PLAYER"]),
			int(eng.scores["ENEMY"]),
			eng.last_roll,
			eng.zeros_count,
			int(eng.faction_seeds["PLAYER"]),
			int(eng.faction_seeds["ENEMY"]),
			eng.captured_this_match.size(),
			est_corruption,
		]
	)
	_roll_btn.disabled = (eng.is_game_over or eng.current_faction != "PLAYER" or _has_rolled_this_turn or _ai_busy)

	if _has_rolled_this_turn and eng.current_faction == "PLAYER" and not eng.is_game_over:
		for fa in board_view.get_faction_actions():
			var fb := Button.new()
			fb.text = _format_action(fa)
			fb.pressed.connect(func(): _on_action_clicked(fa))
			_faction_box.add_child(fb)
		for idx in board_view.get_selectable_pieces():
			var p = eng.pieces["PLAYER"][idx]
			var pb := Button.new()
			pb.text = "#%d %s (pos:%d)" % [idx, p.piece_class, p.position]
			pb.pressed.connect(func(): on_board_piece_clicked(idx))
			_pieces_box.add_child(pb)
		for act in cached_piece_actions:
			var ab := Button.new()
			ab.text = _format_action(act)
			ab.pressed.connect(func(): _on_action_clicked(act))
			_actions_box.add_child(ab)

	if board_view.animation_controller != null:
		var logs: Array = board_view.animation_controller.event_log
		var start_i: int = maxi(0, logs.size() - 8)
		var tail: Array[String] = []
		for i in range(start_i, logs.size()):
			tail.append(str(logs[i]))
		_log_label.text = "\n".join(tail)


func _on_roll_pressed() -> void:
	if board_view == null or board_view.engine == null:
		return
	var res: Dictionary = roll_for_current_turn()
	_has_rolled_this_turn = not bool(res["auto_passed"])
	_refresh_ui()
	if bool(res["auto_passed"]):
		_trigger_ai_if_needed()


func on_board_piece_clicked(piece_idx: int) -> void:
	if not _has_rolled_this_turn:
		return
	select_piece(piece_idx)
	_refresh_ui()


func _on_action_clicked(action: ActionDataScript) -> void:
	var was_reroll: bool = (action.action_type == "SCRIBE_REROLL")
	confirm_action(action)
	if was_reroll:
		_has_rolled_this_turn = true
		var selectable: Array[int] = board_view.get_selectable_pieces()
		board_view.set_highlighted_pieces(selectable)
		if selectable.is_empty() and board_view.get_faction_actions().is_empty():
			var eng = board_view.engine
			var evs: Array[Dictionary] = eng.resolve_no_action()
			if board_view.animation_controller != null:
				board_view.animation_controller.play_turn_events(evs)
			if board_view.campaign_manager != null:
				board_view.campaign_manager.commit_turn_snapshot(MatchSnapshotScript.to_dict(eng))
			_has_rolled_this_turn = false
	else:
		_has_rolled_this_turn = false
	_refresh_ui()
	_trigger_ai_if_needed()


func _trigger_ai_if_needed() -> void:
	if _ai_busy or not is_inside_tree() or board_view == null or board_view.engine == null:
		return
	if board_view.engine.current_faction != "ENEMY" or board_view.engine.is_game_over:
		return
	_ai_busy = true
	_refresh_ui()
	await get_tree().create_timer(0.35).timeout
	if is_instance_valid(self) and board_view != null and board_view.engine != null:
		step_ai_turn()
	_ai_busy = false
	_has_rolled_this_turn = false
	_refresh_ui()


func bind(p_board_view) -> void:
	board_view = p_board_view
	selected_piece_idx = -1
	cached_piece_actions.clear()
	_has_rolled_this_turn = false
	_ai_busy = false
	_refresh_ui()
	_trigger_ai_if_needed()


func _handle_auto_pass(roll_res: Dictionary) -> Dictionary:
	var engine = board_view.engine
	var events: Array[Dictionary] = engine.resolve_no_action()
	if board_view.animation_controller != null:
		board_view.animation_controller.play_turn_events(events)
	if board_view.campaign_manager != null:
		board_view.campaign_manager.commit_turn_snapshot(MatchSnapshotScript.to_dict(engine))
	var empty_pieces: Array[int] = []
	var empty_actions: Array[ActionDataScript] = []
	board_view.set_highlighted_pieces(empty_pieces)
	return {
		"roll": int(roll_res["roll"]),
		"zeros_count": int(roll_res["zeros_count"]),
		"auto_passed": true,
		"selectable_pieces": empty_pieces,
		"faction_actions": empty_actions,
	}


func roll_for_current_turn(rng_override: Array = []) -> Dictionary:
	selected_piece_idx = -1
	cached_piece_actions.clear()
	var engine = board_view.engine
	var roll_res: Dictionary = engine.roll_dice(rng_override)
	var selectable: Array[int] = board_view.get_selectable_pieces()
	var faction_acts: Array[ActionDataScript] = board_view.get_faction_actions()
	if selectable.is_empty() and faction_acts.is_empty():
		return _handle_auto_pass(roll_res)
	board_view.set_highlighted_pieces(selectable)
	return {
		"roll": int(roll_res["roll"]),
		"zeros_count": int(roll_res["zeros_count"]),
		"auto_passed": false,
		"selectable_pieces": selectable,
		"faction_actions": faction_acts,
	}


func select_piece(piece_idx: int) -> Array[ActionDataScript]:
	if board_view == null or not board_view.get_selectable_pieces().has(piece_idx):
		selected_piece_idx = -1
		cached_piece_actions.clear()
		return []
	selected_piece_idx = piece_idx
	cached_piece_actions = board_view.get_actions_for_piece(piece_idx)
	return cached_piece_actions.duplicate()


func confirm_action(action: ActionDataScript) -> void:
	if board_view == null or action == null:
		return
	selected_piece_idx = -1
	cached_piece_actions.clear()
	board_view.submit_action(action)
	var empty_hl: Array[int] = []
	board_view.set_highlighted_pieces(empty_hl)


func step_ai_turn(rng_override: Array = []) -> int:
	if board_view == null or board_view.engine == null:
		return 0
	var engine = board_view.engine
	var steps := 0
	while engine.current_faction == "ENEMY" and not engine.is_game_over and steps < AI_STEP_CAP:
		var override_arg: Array = rng_override if steps == 0 else []
		engine.roll_dice(override_arg)
		board_view.execute_ai_turn()
		steps += 1
	return steps
