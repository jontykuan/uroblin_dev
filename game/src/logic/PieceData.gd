extends RefCounted
class_name PieceData

var piece_idx: int = 0
var roster_id: String = ""
var faction: String = "PLAYER"
var piece_class: String = "UNCLASSED"
var position: int = -1
var mason_walls_placed: int = 0
var brewer_modifier: int = 0


func _init(
	p_idx: int = 0,
	p_roster_id: String = "",
	p_faction: String = "PLAYER",
	p_class: String = "UNCLASSED",
	p_pos: int = -1,
	p_walls: int = 0,
	p_brewer: int = 0
) -> void:
	piece_idx = p_idx
	roster_id = p_roster_id
	faction = p_faction
	piece_class = p_class
	position = p_pos
	mason_walls_placed = p_walls
	brewer_modifier = p_brewer


func to_dict() -> Dictionary:
	return {
		"piece_idx": int(piece_idx),
		"roster_id": str(roster_id),
		"faction": str(faction),
		"piece_class": str(piece_class),
		"position": int(position),
		"mason_walls_placed": int(mason_walls_placed),
		"brewer_modifier": int(brewer_modifier),
	}


static func from_dict(data: Dictionary) -> PieceData:
	return new(
		int(data.get("piece_idx", 0)),
		str(data.get("roster_id", "")),
		str(data.get("faction", "PLAYER")),
		str(data.get("piece_class", "UNCLASSED")),
		int(data.get("position", -1)),
		int(data.get("mason_walls_placed", 0)),
		int(data.get("brewer_modifier", 0))
	)
