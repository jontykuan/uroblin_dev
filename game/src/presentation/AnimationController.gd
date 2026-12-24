extends Node
class_name AnimationController

const MAX_EVENT_LOG_LINES: int = 50

var played_events: Array[Dictionary] = []
var play_count: int = 0
var last_cg_tier: String = ""
var event_log: Array[String] = []


static func _format_event(ev: Dictionary) -> String:
	var ev_type: String = str(ev.get("type", "UNKNOWN"))
	if ev.has("faction") and ev.has("piece_idx"):
		return "%s (%s #%s)" % [ev_type, str(ev["faction"]), str(ev["piece_idx"])]
	if ev.has("tile_id"):
		return "%s @ tile %s" % [ev_type, str(ev["tile_id"])]
	if ev.has("next_faction"):
		return "%s -> %s" % [ev_type, str(ev["next_faction"])]
	return ev_type


func play_turn_events(events: Array[Dictionary]) -> void:
	played_events = events.duplicate(true)
	play_count += 1
	for ev in events:
		event_log.append(_format_event(ev))
	while event_log.size() > MAX_EVENT_LOG_LINES:
		event_log.remove_at(0)


func show_victory_cg(cg_tier: String) -> void:
	last_cg_tier = cg_tier
