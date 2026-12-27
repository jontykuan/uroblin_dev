extends RefCounted

const AssetRegistryScript = preload("res://src/presentation/AssetRegistry.gd")


func run(_runner) -> Array[String]:
	var failures: Array[String] = []
	AssetRegistryScript.clear_cache()

	# 1. Board assets (all 12 across all 3 moods)
	var board_files := [
		"board_bg.png", "tile_normal.png", "tile_rosette.png",
		"token_wall.png", "token_fake_rosette_player.png", "token_fake_rosette_enemy.png",
		"dice_0.png", "dice_1.png", "icon_seed.png",
		"fx_brewer_buff.png", "fx_brewer_debuff.png", "outline_hover.png",
	]
	for mood in ["sunlit_sandstone", "obsidian_temple", "royal_crimson"]:
		AssetRegistryScript.board_mood = mood
		for f in board_files:
			if AssetRegistryScript.get_board_texture(f) == null:
				failures.append("Missing board texture (%s): %s" % [mood, f])
	AssetRegistryScript.board_mood = "sunlit_sandstone"

	# 2. Pieces (all 16 across default + pupils_right + pupils_left)
	var classes := ["UNCLASSED", "MASON", "BREWER", "DIVINER", "PRIEST", "WARRIOR", "FARMER", "SCRIBE"]
	for gv in ["default", "pupils_right", "pupils_left"]:
		AssetRegistryScript.goblin_variant = gv
		for cls in classes:
			if AssetRegistryScript.get_piece_texture("PLAYER", cls) == null:
				failures.append("Missing PLAYER piece (%s): %s" % [gv, cls])
			if AssetRegistryScript.get_piece_texture("ENEMY", cls) == null:
				failures.append("Missing ENEMY piece: %s" % cls)
	AssetRegistryScript.goblin_variant = "pupils_right"

	# 3. Portraits (all 8 stage_0 + stage_1 fallback to stage_0)
	var bosses := ["MASON", "BREWER", "DIVINER", "PRIEST", "WARRIOR", "FARMER", "SCRIBE", "KING"]
	for b in bosses:
		if AssetRegistryScript.get_portrait_texture(b, 0) == null:
			failures.append("Missing portrait stage_0: %s" % b)
		if AssetRegistryScript.get_portrait_texture(b, 1) == null:
			failures.append("Portrait stage_1 fallback failed: %s" % b)

	# 4. Badges (9 classes x 2 styles)
	for bs in ["gold_lapis", "carved_stone"]:
		AssetRegistryScript.badge_style = bs
		for cls in ["UNCLASSED", "MASON", "BREWER", "DIVINER", "PRIEST", "WARRIOR", "FARMER", "SCRIBE", "KING"]:
			if AssetRegistryScript.get_badge_texture(cls) == null:
				failures.append("Missing badge (%s): %s" % [bs, cls])
	AssetRegistryScript.badge_style = "gold_lapis"

	# 5. UI themes (3 themes x 11 assets) + HUD frame
	if AssetRegistryScript.get_hud_frame_texture() == null:
		failures.append("Missing ui/hud_frame.png")
	var ui_files := [
		"panel_9slice.png", "btn_normal.png", "btn_hover.png", "btn_pressed.png", "btn_disabled.png",
		"dice_tray.png", "bar_bg.png", "bar_fill.png", "star_filled.png", "star_empty.png", "icon_skull.png",
	]
	for ut in ["lapis_gold", "obsidian_crimson", "sandstone_bronze"]:
		AssetRegistryScript.ui_theme = ut
		for uf in ui_files:
			if AssetRegistryScript.get_ui_texture(uf) == null:
				failures.append("Missing UI texture (%s): %s" % [ut, uf])
	AssetRegistryScript.ui_theme = "lapis_gold"

	# 6. VFX sheets (8 events x 2 styles)
	var vfx_events := ["wall_place", "wall_break", "snipe_arrow", "brew_buff", "brew_debuff", "fake_rosette", "reroll_gold", "capture_hit"]
	for vs in ["royal_gold", "dark_cursed"]:
		AssetRegistryScript.vfx_style = vs
		for ev in vfx_events:
			if AssetRegistryScript.get_vfx_texture(ev) == null:
				failures.append("Missing VFX sheet (%s): %s" % [vs, ev])
	AssetRegistryScript.vfx_style = "royal_gold"

	# 7. New SFW presentation assets (camp/settlement BGs, turn banners, portrait frame)
	# Note: portraits/goblin_squad.png is intentionally held by strict visual QA until model-authored anime pass
	if AssetRegistryScript.get_camp_bg_texture() == null:
		failures.append("Missing ui/camp_bg.png")
	if AssetRegistryScript.get_settlement_bg_texture(true) == null:
		failures.append("Missing ui/settlement_victory_bg.png")
	if AssetRegistryScript.get_settlement_bg_texture(false) == null:
		failures.append("Missing ui/settlement_defeat_bg.png")
	if AssetRegistryScript.get_turn_banner_texture("PLAYER") == null:
		failures.append("Missing ui/banner_turn_player.png")
	if AssetRegistryScript.get_turn_banner_texture("ENEMY") == null:
		failures.append("Missing ui/banner_turn_enemy.png")
	if AssetRegistryScript.get_portrait_frame_texture() == null:
		failures.append("Missing ui/portrait_frame.png")

	return failures
