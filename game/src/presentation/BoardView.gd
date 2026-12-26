extends Node2D
class_name BoardView

const ActionDataScript = preload("res://src/logic/ActionData.gd")
const MatchSnapshotScript = preload("res://src/logic/MatchSnapshot.gd")
const UrEngineScript = preload("res://src/logic/UrEngine.gd")
const PieceNodeScript = preload("res://src/presentation/PieceNode.gd")
const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")

signal action_submitted(action)
signal match_settled(result: Dictionary)
signal piece_clicked(piece_idx: int)

var engine = null
var ai_controller = null
var campaign_manager = null
var animation_controller = null
var rng: RandomNumberGenerator = RandomNumberGenerator.new()
var piece_nodes: Dictionary = {"PLAYER": [], "ENEMY": []}
var cell_size: float = 64.0


func setup(p_engine, p_ai, p_campaign, p_anim, p_rng: RandomNumberGenerator = null) -> void:
	engine = p_engine
	ai_controller = p_ai
	campaign_manager = p_campaign
	animation_controller = p_anim
	if p_rng != null:
		rng = p_rng
	_rebuild_piece_nodes()


func _rebuild_piece_nodes() -> void:
	for f in ["PLAYER", "ENEMY"]:
		for pn in piece_nodes[f]:
			if is_instance_valid(pn):
				if pn.get_parent() != null:
					pn.get_parent().remove_child(pn)
				pn.free()
		piece_nodes[f].clear()
		if engine == null:
			continue
		for p in engine.pieces[f]:
			var node = PieceNodeScript.new()
			node.sync_from_piece(p, cell_size)
			add_child(node)
			piece_nodes[f].append(node)
	queue_redraw()


func _sync_piece_nodes() -> void:
	if engine == null:
		return
	for f in ["PLAYER", "ENEMY"]:
		var list: Array = piece_nodes[f]
		for i in range(mini(list.size(), engine.pieces[f].size())):
			list[i].sync_from_piece(engine.pieces[f][i], cell_size)
			list[i].queue_redraw()
	queue_redraw()


func _unhandled_input(event: InputEvent) -> void:
	if not visible or engine == null or engine.is_game_over:
		return
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT and event.pressed:
		var local_pos: Vector2 = to_local(event.position)
		var idx: int = piece_idx_at_local_pos(local_pos, "PLAYER")
		if idx >= 0:
			piece_clicked.emit(idx)
	queue_redraw()


func tile_at_local_pos(local_pos: Vector2) -> int:
	if local_pos.x < 0.0 or local_pos.y < 0.0 or cell_size <= 0.0:
		return -1
	var col := int(floor(local_pos.x / cell_size))
	var display_row := int(floor(local_pos.y / cell_size))
	var logical_row := 2 - display_row
	var target := Vector2i(logical_row, col)
	for tid in UrEngineScript.TILE_COORDS.keys():
		if UrEngineScript.TILE_COORDS[tid] == target:
			return int(tid)
	return -1


func piece_idx_at_local_pos(local_pos: Vector2, faction: String = "PLAYER") -> int:
	var hit_r := cell_size * 0.45
	for pn in piece_nodes.get(faction, []):
		if is_instance_valid(pn) and pn.position.distance_to(local_pos) <= hit_r:
			return int(pn.piece_idx)
	return -1


func set_highlighted_pieces(indices: Array[int]) -> void:
	for pn in piece_nodes.get("PLAYER", []):
		if is_instance_valid(pn):
			pn.is_highlighted = indices.has(pn.piece_idx)
			pn.queue_redraw()
	queue_redraw()


func _ready() -> void:
	texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST


func _draw_tile_markers(tid: int, rect: Rect2) -> void:
	if engine == null:
		return
	if engine.walls.has(tid) and not engine.walls[tid].is_empty():
		var wall_tex: Texture2D = AssetRegistryScript.get_board_texture("token_wall.png")
		if wall_tex != null:
			draw_texture_rect(wall_tex, rect, false)
		else:
			draw_rect(rect.grow(-8.0), Color(0.55, 0.55, 0.62, 0.85), false, 4.0)
	if engine.fake_rosettes.has(tid) and not engine.fake_rosettes[tid].is_empty():
		var owners: Array = engine.fake_rosettes[tid]
		for owner_f in owners:
			var f_name := "token_fake_rosette_player.png" if str(owner_f) == "PLAYER" else "token_fake_rosette_enemy.png"
			var f_tex: Texture2D = AssetRegistryScript.get_board_texture(f_name)
			if f_tex != null:
				draw_texture_rect(f_tex, rect, false)
			else:
				draw_arc(rect.get_center(), cell_size * 0.22, 0.0, TAU, 16, Color(0.75, 0.35, 0.90), 2.5)


func _draw() -> void:
	var bg_tex: Texture2D = AssetRegistryScript.get_board_texture("board_bg.png")
	if bg_tex != null:
		draw_texture_rect(bg_tex, Rect2(-72.0, -150.0, 1280.0, 720.0), false)
	var normal_tex: Texture2D = AssetRegistryScript.get_board_texture("tile_normal.png")
	var rosette_tex: Texture2D = AssetRegistryScript.get_board_texture("tile_rosette.png")
	for tid in UrEngineScript.TILE_COORDS.keys():
		var coord: Vector2i = UrEngineScript.TILE_COORDS[tid]
		var display_row: int = 2 - coord.x
		var rect := Rect2(float(coord.y) * cell_size, float(display_row) * cell_size, cell_size, cell_size)
		var is_ros: bool = UrEngineScript.ROSETTE_TILES.has(tid)
		var tile_tex: Texture2D = rosette_tex if is_ros else normal_tex
		if tile_tex != null:
			draw_texture_rect(tile_tex, rect, false)
		else:
			var bg := Color(0.24, 0.20, 0.16) if is_ros else Color(0.16, 0.17, 0.20)
			draw_rect(rect, bg, true)
			draw_rect(rect, Color(0.45, 0.48, 0.54), false, 2.0)
			if is_ros:
				draw_circle(rect.get_center(), cell_size * 0.16, Color(0.95, 0.78, 0.25))
		_draw_tile_markers(int(tid), rect)


func _current_legal_actions() -> Array[ActionDataScript]:
	if engine == null:
		return []
	return engine.get_legal_actions(engine.last_roll, engine.zeros_count)


func get_selectable_pieces() -> Array[int]:
	var seen: Dictionary = {}
	var out: Array[int] = []
	for act in _current_legal_actions():
		if act.piece_idx >= 0 and not seen.has(act.piece_idx):
			seen[act.piece_idx] = true
			out.append(act.piece_idx)
	out.sort()
	return out


func get_faction_actions() -> Array[ActionDataScript]:
	var out: Array[ActionDataScript] = []
	for act in _current_legal_actions():
		if act.piece_idx == -1:
			out.append(act)
	return out


func get_actions_for_piece(piece_idx: int) -> Array[ActionDataScript]:
	var out: Array[ActionDataScript] = []
	for act in _current_legal_actions():
		if act.piece_idx == piece_idx:
			out.append(act)
	return out


func _settle_completed_match() -> void:
	var winner: String = "PLAYER" if int(engine.scores["PLAYER"]) >= UrEngineScript.WIN_SCORE else "ENEMY"
	var captured: Array[String] = []
	for c in engine.captured_this_match:
		captured.append(str(c))
	var result: Dictionary = {}
	if campaign_manager != null:
		result = campaign_manager.settle_match(
			engine.boss_id,
			winner,
			int(engine.scores["ENEMY"]),
			int(engine.enemy_captured_total),
			captured
		)
	if animation_controller != null and result.has("cg_tier"):
		animation_controller.show_victory_cg(str(result["cg_tier"]))
	match_settled.emit(result)


func submit_action(action: ActionDataScript) -> void:
	if engine == null or action == null:
		return
	action_submitted.emit(action)
	var events: Array[Dictionary] = engine.apply_action(action)
	_sync_piece_nodes()
	if animation_controller != null:
		animation_controller.play_turn_events(events)
	if engine.is_game_over:
		_settle_completed_match()
	elif campaign_manager != null:
		campaign_manager.commit_turn_snapshot(MatchSnapshotScript.to_dict(engine))


func execute_ai_turn() -> void:
	if engine == null or engine.is_game_over:
		return
	var legal: Array[ActionDataScript] = _current_legal_actions()
	if legal.is_empty():
		var events: Array[Dictionary] = engine.resolve_no_action()
		if animation_controller != null:
			animation_controller.play_turn_events(events)
		if campaign_manager != null:
			campaign_manager.commit_turn_snapshot(MatchSnapshotScript.to_dict(engine))
		return
	var chosen: ActionDataScript = ai_controller.choose_action(engine, legal, rng)
	if chosen != null:
		submit_action(chosen)


func _notification(what: int) -> void:
	if what == NOTIFICATION_PREDELETE:
		for f in ["PLAYER", "ENEMY"]:
			for pn in piece_nodes[f]:
				if is_instance_valid(pn) and pn.get_parent() == null:
					pn.free()
			piece_nodes[f].clear()
