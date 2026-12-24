extends RefCounted
class_name ActionData

var action_type: String = "MOVE"
var piece_idx: int = -1
var steps: int = 0
var target_tile_id: int = -1
var use_farmer_seeds: int = 0
var use_scribe_scroll: bool = false
var place_mason_wall: bool = false


func _init(
	p_type: String = "MOVE",
	p_piece_idx: int = -1,
	p_steps: int = 0,
	p_target_tile_id: int = -1,
	p_seeds: int = 0,
	p_scroll: bool = false,
	p_wall: bool = false
) -> void:
	action_type = p_type
	piece_idx = p_piece_idx
	steps = p_steps
	target_tile_id = p_target_tile_id
	use_farmer_seeds = p_seeds
	use_scribe_scroll = p_scroll
	place_mason_wall = p_wall


func to_dict() -> Dictionary:
	return {
		"action_type": str(action_type),
		"piece_idx": int(piece_idx),
		"steps": int(steps),
		"target_tile_id": int(target_tile_id),
		"use_farmer_seeds": int(use_farmer_seeds),
		"use_scribe_scroll": bool(use_scribe_scroll),
		"place_mason_wall": bool(place_mason_wall),
	}


static func from_dict(data: Dictionary) -> ActionData:
	return new(
		str(data.get("action_type", "MOVE")),
		int(data.get("piece_idx", -1)),
		int(data.get("steps", 0)),
		int(data.get("target_tile_id", -1)),
		int(data.get("use_farmer_seeds", 0)),
		bool(data.get("use_scribe_scroll", false)),
		bool(data.get("place_mason_wall", false))
	)
