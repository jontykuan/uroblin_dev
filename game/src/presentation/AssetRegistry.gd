extends RefCounted
class_name AssetRegistry

## Centralized runtime asset loader with safe headless fallback and live variant switching.
## Keeps Godot presentation views cleanly decoupled from hardcoded paths.

static var board_mood: String = "sunlit_sandstone"  # sunlit_sandstone | obsidian_temple | royal_crimson
static var ui_theme: String = "lapis_gold"          # lapis_gold | obsidian_crimson | sandstone_bronze
static var badge_style: String = "gold_lapis"       # gold_lapis | carved_stone
static var vfx_style: String = "royal_gold"         # royal_gold | dark_cursed
static var goblin_variant: String = "pupils_right"  # default | pupils_right | pupils_left

static var _cache: Dictionary = {}


static func clear_cache() -> void:
	_cache.clear()


static func load_texture(res_path: String) -> Texture2D:
	if _cache.has(res_path):
		return _cache[res_path]
	var tex: Texture2D = null
	if ResourceLoader.exists(res_path):
		var res = ResourceLoader.load(res_path)
		if res is Texture2D:
			tex = res
	if tex == null:
		var abs_path: String = ProjectSettings.globalize_path(res_path)
		if FileAccess.file_exists(abs_path):
			var img := Image.new()
			if img.load(abs_path) == OK:
				tex = ImageTexture.create_from_image(img)
	_cache[res_path] = tex
	return tex


static func get_board_texture(filename: String) -> Texture2D:
	if board_mood != "sunlit_sandstone":
		var variant_path := "res://assets/board/variants/%s/%s" % [board_mood, filename]
		var vtex := load_texture(variant_path)
		if vtex != null:
			return vtex
	return load_texture("res://assets/board/%s" % filename)


static func get_piece_texture(faction: String, piece_class: String) -> Texture2D:
	var f_prefix := "player" if faction == "PLAYER" else "enemy"
	var cls_low := piece_class.to_lower()
	if f_prefix == "player" and goblin_variant != "default":
		var vpath := "res://assets/pieces/_variants/%s/player_%s.png" % [goblin_variant, cls_low]
		var vtex := load_texture(vpath)
		if vtex != null:
			return vtex
	return load_texture("res://assets/pieces/%s_%s.png" % [f_prefix, cls_low])


static func get_portrait_texture(boss_id: String, stage: int = 0) -> Texture2D:
	var bid := boss_id.to_lower()
	var path := "res://assets/portraits/%s/stage_%d.png" % [bid, stage]
	var tex := load_texture(path)
	if tex != null:
		return tex
	if stage > 0:
		return load_texture("res://assets/portraits/%s/stage_0.png" % bid)
	return null


static func get_badge_texture(piece_class: String) -> Texture2D:
	return load_texture("res://assets/badges/%s/badge_%s.png" % [badge_style, piece_class.to_lower()])


static func get_ui_texture(filename: String) -> Texture2D:
	return load_texture("res://assets/ui/themes/%s/%s" % [ui_theme, filename])


static func get_hud_frame_texture() -> Texture2D:
	return load_texture("res://assets/ui/hud_frame.png")


static func get_goblin_squad_texture() -> Texture2D:
	return load_texture("res://assets/portraits/goblin_squad.png")


static func get_camp_bg_texture() -> Texture2D:
	return load_texture("res://assets/ui/camp_bg.png")


static func get_settlement_bg_texture(is_victory: bool) -> Texture2D:
	var fname := "settlement_victory_bg.png" if is_victory else "settlement_defeat_bg.png"
	return load_texture("res://assets/ui/%s" % fname)


static func get_turn_banner_texture(faction: String) -> Texture2D:
	var is_player := faction.strip_edges().to_upper() == "PLAYER"
	var fname := "banner_turn_player.png" if is_player else "banner_turn_enemy.png"
	return load_texture("res://assets/ui/%s" % fname)


static func get_portrait_frame_texture() -> Texture2D:
	return load_texture("res://assets/ui/portrait_frame.png")


static func get_vfx_texture(event_name: String) -> Texture2D:
	return load_texture("res://assets/vfx/%s/vfx_%s.png" % [vfx_style, event_name.to_lower()])
