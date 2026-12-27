extends Control
class_name CampView

const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")
const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")

const BOSS_IDS: Array[String] = [
	"MASON", "WARRIOR", "PRIEST", "SCRIBE", "FARMER", "BREWER", "DIVINER", "KING"
]

signal match_started(engine, boss_id: String)

var campaign_manager = null
var selected_ids: Array[String] = []
var selected_boss_id: String = "MASON"
var _ui_built: bool = false
var _roster_box: HFlowContainer = null
var _preview_label: Label = null
var _boss_box: HFlowContainer = null
var _status_label: Label = null
var _portrait_rect: TextureRect = null
var _bg_rect: TextureRect = null
var _portrait_frame_rect: TextureRect = null
var _squad_rect: TextureRect = null


func _make_dark_panel_style() -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.07, 0.06, 0.09, 0.84)
	sb.border_color = Color(0.82, 0.68, 0.34, 0.88)
	sb.border_width_left = 2
	sb.border_width_top = 2
	sb.border_width_right = 2
	sb.border_width_bottom = 2
	sb.corner_radius_top_left = 6
	sb.corner_radius_top_right = 6
	sb.corner_radius_bottom_right = 6
	sb.corner_radius_bottom_left = 6
	sb.content_margin_left = 16
	sb.content_margin_top = 16
	sb.content_margin_right = 16
	sb.content_margin_bottom = 16
	return sb


func _ensure_ui() -> void:
	if _ui_built:
		return
	_ui_built = true
	_bg_rect = TextureRect.new()
	_bg_rect.texture = AssetRegistryScript.get_camp_bg_texture()
	_bg_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	_bg_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_bg_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
	_bg_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_bg_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_bg_rect)

	var margin := MarginContainer.new()
	margin.set_anchors_preset(Control.PRESET_FULL_RECT)
	margin.add_theme_constant_override("margin_left", 24)
	margin.add_theme_constant_override("margin_top", 24)
	margin.add_theme_constant_override("margin_right", 24)
	margin.add_theme_constant_override("margin_bottom", 24)
	var hbox := HBoxContainer.new()
	hbox.add_theme_constant_override("separation", 24)

	var left_panel := PanelContainer.new()
	left_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left_panel.add_theme_stylebox_override("panel", _make_dark_panel_style())

	var root := VBoxContainer.new()
	root.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	root.add_theme_constant_override("separation", 12)

	var title := Label.new()
	title.text = "《Uroblin if Royal》營地整備"
	root.add_child(title)

	var r_hdr := Label.new()
	r_hdr.text = "1. 哥布林棋庫（點擊勾選，最多 7 枚，不足自動補 UNCLASSED）："
	root.add_child(r_hdr)

	_roster_box = HFlowContainer.new()
	root.add_child(_roster_box)

	_preview_label = Label.new()
	root.add_child(_preview_label)

	var b_hdr := Label.new()
	b_hdr.text = "2. 選擇關主（★開荒 / ★★中盤 / ★★★高難 / BOSS）："
	root.add_child(b_hdr)

	_boss_box = HFlowContainer.new()
	root.add_child(_boss_box)

	var launch_btn := Button.new()
	launch_btn.text = "開始對戰 (Start Match)"
	launch_btn.custom_minimum_size = Vector2(220, 40)
	launch_btn.pressed.connect(func(): launch_match())
	root.add_child(launch_btn)

	_status_label = Label.new()
	root.add_child(_status_label)

	_squad_rect = TextureRect.new()
	_squad_rect.texture = AssetRegistryScript.get_goblin_squad_texture()
	_squad_rect.custom_minimum_size = Vector2(180, 128)
	_squad_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_squad_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_squad_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_squad_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	_squad_rect.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	root.add_child(_squad_rect)

	left_panel.add_child(root)

	var portrait_slot := Control.new()
	portrait_slot.custom_minimum_size = Vector2(400, 500)
	portrait_slot.size_flags_vertical = Control.SIZE_SHRINK_CENTER

	var portrait_center := CenterContainer.new()
	portrait_center.set_anchors_preset(Control.PRESET_FULL_RECT)
	portrait_center.mouse_filter = Control.MOUSE_FILTER_IGNORE

	_portrait_rect = TextureRect.new()
	_portrait_rect.custom_minimum_size = Vector2(320, 432)
	_portrait_rect.expand_mode = TextureRect.EXPAND_FIT_WIDTH_PROPORTIONAL
	_portrait_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_portrait_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	portrait_center.add_child(_portrait_rect)
	portrait_slot.add_child(portrait_center)

	_portrait_frame_rect = TextureRect.new()
	_portrait_frame_rect.texture = AssetRegistryScript.get_portrait_frame_texture()
	_portrait_frame_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	_portrait_frame_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_portrait_frame_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	_portrait_frame_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_portrait_frame_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	portrait_slot.add_child(_portrait_frame_rect)

	hbox.add_child(left_panel)
	hbox.add_child(portrait_slot)
	margin.add_child(hbox)
	add_child(margin)


func _boss_tier_tag(boss_id: String) -> String:
	if boss_id in ["MASON", "BREWER", "DIVINER"]:
		return "★"
	if boss_id in ["PRIEST", "WARRIOR"]:
		return "★★"
	if boss_id in ["FARMER", "SCRIBE"]:
		return "★★★"
	return "BOSS"


func _refresh_ui() -> void:
	_ensure_ui()
	for child in _roster_box.get_children():
		child.queue_free()
	if campaign_manager == null or campaign_manager.roster.is_empty():
		var empty_lbl := Label.new()
		empty_lbl.text = "（尚無特殊職業哥布林，將以 7 枚 UNCLASSED 出戰）"
		_roster_box.add_child(empty_lbl)
	else:
		for entry in campaign_manager.roster:
			var rid := str(entry["roster_id"])
			var cls := str(entry["piece_class"])
			var btn := Button.new()
			var picked: bool = selected_ids.has(rid)
			btn.text = ("%s [%s] %s" % ["[✓]" if picked else "[ ]", cls, rid])
			btn.pressed.connect(func(): toggle_roster_id(rid))
			_roster_box.add_child(btn)
	_preview_label.text = "出戰陣容 (7): " + ", ".join(_extract_preview_classes(selected_ids))

	for child in _boss_box.get_children():
		child.queue_free()
	for b_id in BOSS_IDS:
		var btn := Button.new()
		var mark := "▶ " if b_id == selected_boss_id else ""
		btn.text = "%s%s %s (墮落:%d)" % [mark, _boss_tier_tag(b_id), b_id, get_boss_corruption(b_id)]
		var b_icon: Texture2D = AssetRegistryScript.get_badge_texture(b_id)
		if b_icon != null:
			btn.icon = b_icon
		btn.pressed.connect(func(): select_boss(b_id))
		_boss_box.add_child(btn)
	_status_label.text = "目前目標關主：%s" % selected_boss_id
	if _bg_rect != null and _bg_rect.texture == null:
		_bg_rect.texture = AssetRegistryScript.get_camp_bg_texture()
	if _squad_rect != null and _squad_rect.texture == null:
		_squad_rect.texture = AssetRegistryScript.get_goblin_squad_texture()
	if _portrait_frame_rect != null and _portrait_frame_rect.texture == null:
		_portrait_frame_rect.texture = AssetRegistryScript.get_portrait_frame_texture()
	if _portrait_rect != null:
		_portrait_rect.texture = AssetRegistryScript.get_portrait_texture(selected_boss_id, 0)


func bind_campaign(p_campaign) -> void:
	campaign_manager = p_campaign
	selected_ids.clear()
	selected_boss_id = "MASON"
	_refresh_ui()


func _extract_preview_classes(roster_ids: Array[String]) -> Array[String]:
	var classes: Array[String] = []
	if campaign_manager == null:
		return classes
	var built: Dictionary = campaign_manager.build_match_roster(roster_ids)
	if not built["ok"]:
		return classes
	for piece in built["pieces"]:
		classes.append(str(piece.piece_class))
	return classes


func _toggle_result(err: String) -> Dictionary:
	_refresh_ui()
	return {
		"selected_ids": selected_ids.duplicate(),
		"preview_classes": _extract_preview_classes(selected_ids),
		"error": err,
	}


func toggle_roster_id(roster_id: String) -> Dictionary:
	if campaign_manager == null:
		return _toggle_result("NO_CAMPAIGN")
	if selected_ids.has(roster_id):
		selected_ids.erase(roster_id)
		return _toggle_result("")
	if selected_ids.size() >= 7:
		return _toggle_result("TOO_MANY_SELECTED")
	var candidate: Array[String] = selected_ids.duplicate()
	candidate.append(roster_id)
	var built: Dictionary = campaign_manager.build_match_roster(candidate)
	if not built["ok"]:
		return _toggle_result(str(built["error"]))
	selected_ids = candidate
	return _toggle_result("")


func select_boss(boss_id: String) -> bool:
	if not BOSS_IDS.has(boss_id):
		return false
	selected_boss_id = boss_id
	_refresh_ui()
	return true


func get_boss_corruption(boss_id: String) -> int:
	if campaign_manager == null:
		return 0
	return int(campaign_manager.boss_corruption.get(boss_id, 0))


func launch_match() -> Dictionary:
	if campaign_manager == null:
		return {"ok": false, "error": "NO_CAMPAIGN", "engine": null}
	var built: Dictionary = campaign_manager.build_match_roster(selected_ids)
	if not built["ok"]:
		return {"ok": false, "error": str(built["error"]), "engine": null}
	var p0_classes: Array = []
	for piece in built["pieces"]:
		p0_classes.append(str(piece.piece_class))
	var is_king: bool = (selected_boss_id == "KING")
	var p1_classes: Array = [] if is_king else [selected_boss_id]
	var engine = UrEngineScript.new()
	engine.reset(p0_classes, p1_classes, selected_boss_id, is_king, selected_ids)
	campaign_manager.start_match(selected_boss_id, selected_ids, MatchSnapshotScript.to_dict(engine))
	match_started.emit(engine, selected_boss_id)
	return {"ok": true, "error": "", "engine": engine}
