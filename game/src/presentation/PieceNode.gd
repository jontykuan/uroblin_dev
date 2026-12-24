extends Node2D
class_name PieceNode

const UrEngineScript = preload("res://src/logic/UrEngine.gd")

var faction: String = "PLAYER"
var piece_idx: int = 0
var piece_class: String = "UNCLASSED"
var board_position: int = -1
var is_highlighted: bool = false
var radius: float = 20.0


func sync_from_piece(piece, cell_size: float = 64.0) -> void:
	faction = piece.faction
	piece_idx = piece.piece_idx
	piece_class = piece.piece_class
	board_position = piece.position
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
	var fill := Color(0.22, 0.78, 0.45) if faction == "PLAYER" else Color(0.82, 0.24, 0.30)
	if is_highlighted:
		draw_arc(Vector2.ZERO, radius + 5.0, 0.0, TAU, 24, Color(1.0, 0.90, 0.25), 3.0)
	draw_circle(Vector2.ZERO, radius, fill)
	if piece_class != "UNCLASSED":
		draw_arc(Vector2.ZERO, radius - 2.0, 0.0, TAU, 24, Color(1.0, 1.0, 1.0, 0.9), 2.0)
	var font: Font = ThemeDB.fallback_font
	if font != null:
		var tag := "%d%s" % [piece_idx, _class_short()]
		draw_string(font, Vector2(-radius * 0.65, 5.0), tag, HORIZONTAL_ALIGNMENT_CENTER, radius * 1.3, 14, Color.WHITE)
