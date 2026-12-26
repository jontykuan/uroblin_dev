extends Node2D
class_name PieceNode

const UrEngineScript = preload("res://src/logic/UrEngine.gd")
const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")

var faction: String = "PLAYER"
var piece_idx: int = 0
var piece_class: String = "UNCLASSED"
var board_position: int = -1
var brewer_modifier: int = 0
var is_highlighted: bool = false
var radius: float = 20.0
var _cell_size: float = 64.0


func _ready() -> void:
	texture_filter = CanvasItem.TEXTURE_FILTER_NEAREST


func sync_from_piece(piece, cell_size: float = 64.0) -> void:
	faction = piece.faction
	piece_idx = piece.piece_idx
	piece_class = piece.piece_class
	board_position = piece.position
	brewer_modifier = int(piece.brewer_modifier)
	_cell_size = cell_size
	radius = cell_size * 0.32
	if board_position >= 0 and board_position < UrEngineScript.FINISH_POS:
		var tid: int = int(UrEngineScript.PATHS[faction][board_position])
		var coord: Vector2i = UrEngineScript.TILE_COORDS[tid]
		var display_row: int = 2 - coord.x
		position = Vector2((float(coord.y) + 0.5) * cell_size, (float(display_row) + 0.5) * cell_size)
	elif board_position == -1:
		var row_y: float = 3.6 if faction == "PLAYER" else -0.6
		position = Vector2((float(piece_idx) + 0.5) * (cell_size * 0.65), row_y * cell_size)
	else:
		var row_y: float = 2.5 if faction == "PLAYER" else 0.5
		position = Vector2(8.75 * cell_size, row_y * cell_size)
	queue_redraw()


func _class_short() -> String:
	if piece_class == "UNCLASSED":
		return ""
	return piece_class.substr(0, 1)


func _draw() -> void:
	var half: float = _cell_size * 0.48
	var sprite_rect := Rect2(-half, -half, half * 2.0, half * 2.0)
	if is_highlighted:
		var hover_tex: Texture2D = AssetRegistryScript.get_board_texture("outline_hover.png")
		if hover_tex != null:
			draw_texture_rect(hover_tex, Rect2(-_cell_size * 0.5, -_cell_size * 0.5, _cell_size, _cell_size), false)
		else:
			draw_arc(Vector2.ZERO, radius + 5.0, 0.0, TAU, 24, Color(1.0, 0.90, 0.25), 3.0)

	var piece_tex: Texture2D = AssetRegistryScript.get_piece_texture(faction, piece_class)
	if piece_tex != null:
		draw_texture_rect(piece_tex, sprite_rect, false)
	else:
		var fill := Color(0.22, 0.78, 0.45) if faction == "PLAYER" else Color(0.82, 0.24, 0.30)
		draw_circle(Vector2.ZERO, radius, fill)
		if piece_class != "UNCLASSED":
			draw_arc(Vector2.ZERO, radius - 2.0, 0.0, TAU, 24, Color(1.0, 1.0, 1.0, 0.9), 2.0)

	if brewer_modifier != 0:
		var fx_name := "fx_brewer_buff.png" if brewer_modifier > 0 else "fx_brewer_debuff.png"
		var fx_tex: Texture2D = AssetRegistryScript.get_board_texture(fx_name)
		if fx_tex != null:
			var fx_sz := _cell_size * 0.36
			draw_texture_rect(fx_tex, Rect2(half - fx_sz, -half, fx_sz, fx_sz), false)

	var font: Font = ThemeDB.fallback_font
	if font != null:
		var tag := "%d%s" % [piece_idx, _class_short()]
		draw_string(font, Vector2(-radius * 0.65, half - 2.0), tag, HORIZONTAL_ALIGNMENT_CENTER, radius * 1.3, 12, Color.WHITE)
