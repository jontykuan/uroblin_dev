extends Control
class_name SettlementView

const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")

signal return_to_camp_requested()

var last_summary: Dictionary = {}
var _ui_built: bool = false
var _summary_label: Label = null
var _portrait_rect: TextureRect = null


func _ensure_ui() -> void:
	if _ui_built:
		return
	_ui_built = true
	var panel := PanelContainer.new()
	panel.set_anchors_preset(Control.PRESET_CENTER)
	panel.custom_minimum_size = Vector2(680, 380)
	var hbox := HBoxContainer.new()
	hbox.add_theme_constant_override("separation", 16)
	var box := VBoxContainer.new()
	box.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	box.add_theme_constant_override("separation", 12)
	_summary_label = Label.new()
	_summary_label.autowrap_mode = TextServer.AUTOWRAP_WORD
	var btn := Button.new()
	btn.text = "返回營地 (Return to Camp)"
	btn.pressed.connect(request_return_to_camp)
	box.add_child(_summary_label)
	box.add_child(btn)
	_portrait_rect = TextureRect.new()
	_portrait_rect.custom_minimum_size = Vector2(220, 320)
	_portrait_rect.expand_mode = TextureRect.EXPAND_FIT_WIDTH_PROPORTIONAL
	_portrait_rect.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	hbox.add_child(box)
	hbox.add_child(_portrait_rect)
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
	if _portrait_rect != null and not last_summary["boss_id"].is_empty():
		_portrait_rect.texture = AssetRegistryScript.get_portrait_texture(last_summary["boss_id"], 0)
	return last_summary.duplicate(true)


func request_return_to_camp() -> void:
	return_to_camp_requested.emit()
