extends Control
class_name SettlementView

const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")

signal return_to_camp_requested()

var last_summary: Dictionary = {}
var _ui_built: bool = false
var _summary_label: Label = null
var _portrait_rect: TextureRect = null
var _bg_rect: TextureRect = null
var _portrait_frame_rect: TextureRect = null


func _make_dark_panel_style(alpha: float = 0.86, padding: int = 16) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.07, 0.06, 0.09, alpha)
	sb.border_color = Color(0.82, 0.68, 0.34, 0.88)
	sb.border_width_left = 2
	sb.border_width_top = 2
	sb.border_width_right = 2
	sb.border_width_bottom = 2
	sb.corner_radius_top_left = 6
	sb.corner_radius_top_right = 6
	sb.corner_radius_bottom_right = 6
	sb.corner_radius_bottom_left = 6
	sb.content_margin_left = padding
	sb.content_margin_top = padding
	sb.content_margin_right = padding
	sb.content_margin_bottom = padding
	return sb


func _ensure_ui() -> void:
	if _ui_built:
		return
	_ui_built = true
	_bg_rect = TextureRect.new()
	_bg_rect.set_anchors_preset(Control.PRESET_FULL_RECT)
	_bg_rect.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	_bg_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_COVERED
	_bg_rect.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	_bg_rect.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(_bg_rect)

	var panel := PanelContainer.new()
	panel.set_anchors_preset(Control.PRESET_CENTER)
	panel.custom_minimum_size = Vector2(740, 420)
	panel.add_theme_stylebox_override("panel", _make_dark_panel_style(0.86, 18))
	var hbox := HBoxContainer.new()
	hbox.add_theme_constant_override("separation", 20)
	var box := VBoxContainer.new()
	box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	box.add_theme_constant_override("separation", 12)

	var summary_panel := PanelContainer.new()
	summary_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	summary_panel.add_theme_stylebox_override("panel", _make_dark_panel_style(0.92, 14))
	_summary_label = Label.new()
	_summary_label.autowrap_mode = TextServer.AUTOWRAP_WORD
	summary_panel.add_child(_summary_label)

	var btn := Button.new()
	btn.text = "返回營地 (Return to Camp)"
	btn.pressed.connect(request_return_to_camp)
	box.add_child(summary_panel)
	box.add_child(btn)

	var portrait_slot := Control.new()
	portrait_slot.custom_minimum_size = Vector2(280, 350)
	portrait_slot.size_flags_vertical = Control.SIZE_SHRINK_CENTER

	var portrait_center := CenterContainer.new()
	portrait_center.set_anchors_preset(Control.PRESET_FULL_RECT)
	portrait_center.mouse_filter = Control.MOUSE_FILTER_IGNORE

	_portrait_rect = TextureRect.new()
	_portrait_rect.custom_minimum_size = Vector2(224, 302)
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

	hbox.add_child(box)
	hbox.add_child(portrait_slot)
	panel.add_child(hbox)
	add_child(panel)


func present_result(result: Dictionary) -> Dictionary:
	_ensure_ui()
	var cg_tier: String = str(result.get("cg_tier", "NONE"))
	var outcome: String = "VICTORY" if cg_tier != "NONE" else "DEFEAT"
	last_summary = {
		"outcome": outcome,
		"boss_id": str(result.get("boss_id", "")),
		"corruption_delta": int(result.get("corruption_delta", 0)),
		"boss_corruption_total": int(result.get("boss_corruption_total", 0)),
		"cg_tier": cg_tier,
		"added_goblins": int(result.get("added_goblins", 0)),
		"lost_goblins": int(result.get("lost_goblins", 0)),
	}
	_summary_label.text = (
		"=== %s ===\n關主: %s\n墮落值: +%d (累計 %d)\n捕獲哥布林: +%d | 永久死亡: -%d\n[勝利 CG 圖層佔位: %s]"
		% [
			outcome,
			last_summary["boss_id"],
			last_summary["corruption_delta"],
			last_summary["boss_corruption_total"],
			last_summary["added_goblins"],
			last_summary["lost_goblins"],
			cg_tier,
		]
	)
	if _bg_rect != null:
		_bg_rect.texture = AssetRegistryScript.get_settlement_bg_texture(outcome == "VICTORY")
	if _portrait_frame_rect != null and _portrait_frame_rect.texture == null:
		_portrait_frame_rect.texture = AssetRegistryScript.get_portrait_frame_texture()
	if _portrait_rect != null and not last_summary["boss_id"].is_empty():
		_portrait_rect.texture = AssetRegistryScript.get_portrait_texture(last_summary["boss_id"], 0)
	return last_summary.duplicate(true)


func request_return_to_camp() -> void:
	return_to_camp_requested.emit()
