extends Control
class_name MainApp

const AiControllerScript = preload("res://src/logic/AiController.gd")
const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const CampaignManagerScript = preload("res://src/meta/CampaignManager.gd")
const BoardViewScript = preload("res://src/presentation/BoardView.gd")
const AnimationControllerScript = preload("res://src/presentation/AnimationController.gd")
const CampViewScript = preload("res://src/presentation/CampView.gd")
const MatchHudScript = preload("res://src/presentation/MatchHud.gd")
const SettlementViewScript = preload("res://src/presentation/SettlementView.gd")

const WEIGHTS_PATH: String = "res://data/ai_weights/default_weights.json"

var current_screen: String = "BOOT"
var campaign_manager = null
var ai_controller = null
var board_view = null
var animation_controller = null
var camp_view = null
var match_hud = null
var settlement_view = null
var corrupt_panel: Control = null


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	if current_screen == "BOOT":
		boot("user://")


func _build_corrupt_panel() -> Control:
	var panel := PanelContainer.new()
	panel.set_anchors_preset(Control.PRESET_CENTER)
	panel.custom_minimum_size = Vector2(460, 180)
	var box := VBoxContainer.new()
	var lbl := Label.new()
	lbl.text = "存檔與備份皆已損毀（CORRUPT_BOTH）。\n為避免資料遺失，系統未自動清空。是否確認重置？"
	lbl.autowrap_mode = TextServer.AUTOWRAP_WORD
	var btn := Button.new()
	btn.text = "確認重置存檔並進入營地"
	btn.pressed.connect(confirm_corrupt_reset)
	box.add_child(lbl)
	box.add_child(btn)
	panel.add_child(box)
	return panel


func _update_screen_visibility() -> void:
	if camp_view != null:
		camp_view.visible = (current_screen == "CAMP")
	if board_view != null:
		board_view.visible = (current_screen == "MATCH")
	if match_hud != null:
		match_hud.visible = (current_screen == "MATCH")
	if settlement_view != null:
		settlement_view.visible = (current_screen == "SETTLEMENT")
	if corrupt_panel != null:
		corrupt_panel.visible = (current_screen == "CORRUPT_DIALOG")


func _ensure_views() -> void:
	if animation_controller == null:
		animation_controller = AnimationControllerScript.new()
		add_child(animation_controller)
	if board_view == null:
		board_view = BoardViewScript.new()
		board_view.position = Vector2(72, 150)
		board_view.match_settled.connect(_on_match_settled)
		add_child(board_view)
	if match_hud == null:
		match_hud = MatchHudScript.new()
		match_hud.set_anchors_preset(Control.PRESET_FULL_RECT)
		match_hud.mouse_filter = Control.MOUSE_FILTER_IGNORE
		add_child(match_hud)
		board_view.piece_clicked.connect(match_hud.on_board_piece_clicked)
	if camp_view == null:
		camp_view = CampViewScript.new()
		camp_view.set_anchors_preset(Control.PRESET_FULL_RECT)
		camp_view.match_started.connect(_on_camp_match_started)
		add_child(camp_view)
	if settlement_view == null:
		settlement_view = SettlementViewScript.new()
		settlement_view.set_anchors_preset(Control.PRESET_FULL_RECT)
		settlement_view.return_to_camp_requested.connect(_on_return_to_camp_requested)
		add_child(settlement_view)
	if corrupt_panel == null:
		corrupt_panel = _build_corrupt_panel()
		add_child(corrupt_panel)


func _on_camp_match_started(engine, _boss_id: String) -> void:
	enter_match(engine)


func _on_match_settled(result: Dictionary) -> void:
	_ensure_views()
	settlement_view.present_result(result)
	current_screen = "SETTLEMENT"
	_update_screen_visibility()


func _on_return_to_camp_requested() -> void:
	_ensure_views()
	camp_view.bind_campaign(campaign_manager)
	current_screen = "CAMP"
	_update_screen_visibility()


func enter_camp() -> String:
	_ensure_views()
	camp_view.bind_campaign(campaign_manager)
	current_screen = "CAMP"
	_update_screen_visibility()
	return current_screen


func enter_match(engine) -> String:
	_ensure_views()
	board_view.setup(engine, ai_controller, campaign_manager, animation_controller)
	match_hud.bind(board_view)
	current_screen = "MATCH"
	_update_screen_visibility()
	return current_screen


func boot(p_save_dir: String = "user://") -> String:
	ai_controller = AiControllerScript.new()
	ai_controller.load_weights(WEIGHTS_PATH)
	campaign_manager = CampaignManagerScript.new(p_save_dir)
	_ensure_views()
	var load_res: Dictionary = campaign_manager.load_save()
	var status: String = str(load_res.get("status", "OK"))
	if status == "CORRUPT_BOTH":
		current_screen = "CORRUPT_DIALOG"
		_update_screen_visibility()
		return current_screen
	var resume_snap = load_res.get("resume_snapshot", null)
	if resume_snap is Dictionary:
		return enter_match(MatchSnapshotScript.from_dict(resume_snap))
	return enter_camp()


func confirm_corrupt_reset() -> String:
	if current_screen != "CORRUPT_DIALOG" or campaign_manager == null:
		return current_screen
	campaign_manager.reset_campaign()
	return enter_camp()


func _free_if_orphan(node_ref) -> void:
	if node_ref != null and is_instance_valid(node_ref) and node_ref.get_parent() == null:
		node_ref.free()


func _notification(what: int) -> void:
	if what == NOTIFICATION_PREDELETE:
		_free_if_orphan(board_view)
		_free_if_orphan(animation_controller)
		_free_if_orphan(camp_view)
		_free_if_orphan(match_hud)
		_free_if_orphan(settlement_view)
