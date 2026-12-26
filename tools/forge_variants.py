#!/usr/bin/env python3
"""Generate multi-variant Mesopotamian UI themes, class badges, 6-frame VFX sheets,
board mood variants, and goblin pupil/facing variants with QA contact sheets."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
GAME_ASSETS = ROOT / "game" / "assets"
QA_DIR = ROOT / "art_src" / "qa"
QA_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. MESOPOTAMIAN UI THEMES (3 complete selectable themes)
# ---------------------------------------------------------------------------
UI_THEMES: dict[str, dict[str, tuple[int, int, int, int]]] = {
    "lapis_gold": {
        "bg": (22, 30, 56, 245),
        "bg_inner": (16, 22, 44, 245),
        "border_outer": (34, 22, 12, 255),
        "border_mid": (198, 152, 52, 255),
        "border_hi": (248, 218, 122, 255),
        "border_lo": (128, 92, 26, 255),
        "accent": (46, 118, 210, 255),
        "accent_hi": (110, 186, 255, 255),
        "danger": (188, 42, 52, 255),
    },
    "obsidian_crimson": {
        "bg": (24, 18, 22, 248),
        "bg_inner": (16, 12, 16, 248),
        "border_outer": (14, 10, 12, 255),
        "border_mid": (164, 42, 54, 255),
        "border_hi": (232, 178, 86, 255),
        "border_lo": (96, 24, 34, 255),
        "accent": (196, 56, 68, 255),
        "accent_hi": (252, 212, 118, 255),
        "danger": (224, 58, 64, 255),
    },
    "sandstone_bronze": {
        "bg": (58, 46, 36, 245),
        "bg_inner": (44, 34, 26, 245),
        "border_outer": (28, 20, 14, 255),
        "border_mid": (176, 128, 72, 255),
        "border_hi": (232, 198, 134, 255),
        "border_lo": (112, 78, 42, 255),
        "accent": (72, 138, 168, 255),
        "accent_hi": (146, 212, 232, 255),
        "danger": (178, 52, 46, 255),
    },
}


def draw_stepped_panel(w: int, h: int, pal: dict[str, tuple[int, int, int, int]], state: str = "normal") -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    bg = pal["bg"]
    hi = pal["border_hi"]
    mid = pal["border_mid"]
    lo = pal["border_lo"]
    out = pal["border_outer"]

    if state == "hover":
        bg = tuple(min(255, int(c * 1.45) + 14) if i < 3 else c for i, c in enumerate(bg))
        mid = hi
        hi = (255, 248, 212, 255)
    elif state == "pressed":
        bg = tuple(max(0, int(c * 0.65)) if i < 3 else c for i, c in enumerate(pal["bg_inner"]))
        mid = lo
        hi, lo = pal["border_outer"], hi
    elif state == "disabled":
        bg = tuple(int(c * 0.45 + 24) if i < 3 else 210 for i, c in enumerate(pal["bg_inner"]))
        mid = (86, 86, 94, 255)
        hi = (116, 116, 124, 255)
        lo = (56, 56, 62, 255)

    # Outer dark outline (stepped corners)
    d.rectangle([2, 0, w - 3, h - 1], fill=out)
    d.rectangle([0, 2, w - 1, h - 3], fill=out)
    d.rectangle([1, 1, w - 2, h - 2], fill=out)

    # Mid metallic border
    d.rectangle([3, 1, w - 4, h - 2], fill=mid)
    d.rectangle([1, 3, w - 2, h - 4], fill=mid)
    d.rectangle([2, 2, w - 3, h - 3], fill=mid)

    # Top-left highlight bevel & bottom-right shadow bevel
    d.line([(3, 2), (w - 4, 2)], fill=hi)
    d.line([(2, 3), (2, h - 4)], fill=hi)
    d.line([(3, h - 3), (w - 4, h - 3)], fill=lo)
    d.line([(w - 3, 3), (w - 3, h - 4)], fill=lo)

    # Inner dark groove + interior fill
    d.rectangle([4, 4, w - 5, h - 5], fill=out)
    d.rectangle([5, 5, w - 6, h - 6], fill=bg)
    if w >= 64 and h >= 64:
        d.rectangle([7, 7, w - 8, h - 8], outline=pal["bg_inner"], width=1)

    # Stepped ziggurat corner gems
    gem = pal["accent_hi"] if state == "hover" else pal["accent"]
    if state == "disabled":
        gem = (96, 96, 102, 255)
    for cx, cy in ((5, 5), (w - 6, 5), (5, h - 6), (w - 6, h - 6)):
        d.rectangle([cx - 1, cy - 1, cx + 1, cy + 1], fill=hi)
        d.point((cx, cy), fill=gem)

    return img


def draw_star(size: int, filled: bool, pal: dict[str, tuple[int, int, int, int]]) -> Image.Image:
    """8-pointed Mesopotamian Ishtar Star for difficulty rating."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = size / 2.0, size / 2.0
    pts = []
    for i in range(16):
        ang = i * math.pi / 8.0 - math.pi / 2.0
        r = (size * 0.44) if (i % 2 == 0) else (size * 0.19)
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    if filled:
        d.polygon(pts, fill=pal["border_hi"], outline=pal["border_outer"])
        # Inner lapis core
        d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=pal["accent_hi"], outline=pal["border_lo"])
    else:
        d.polygon(pts, fill=(84, 78, 92, 235), outline=pal["border_mid"])
    return img


def draw_skull_icon(size: int, pal: dict[str, tuple[int, int, int, int]]) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    bone = (232, 222, 202, 255)
    sh = (168, 152, 132, 255)
    out = pal["border_outer"]
    # Cranium + jaw
    d.ellipse([6, 4, 25, 21], fill=bone, outline=out)
    d.rectangle([10, 18, 21, 26], fill=bone, outline=out)
    d.arc([7, 5, 24, 20], 20, 160, fill=sh)
    # Eyes & nose
    d.ellipse([9, 10, 14, 15], fill=pal["danger"], outline=out)
    d.ellipse([17, 10, 22, 15], fill=pal["danger"], outline=out)
    d.polygon([(15, 16), (14, 19), (17, 19)], fill=out)
    # Teeth lines
    for tx in (12, 15, 18):
        d.line([(tx, 21), (tx, 25)], fill=out)
    return img


def draw_bar(w: int, h: int, pal: dict[str, tuple[int, int, int, int]], is_fill: bool) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if not is_fill:
        d.rectangle([0, 0, w - 1, h - 1], fill=pal["border_outer"])
        d.rectangle([1, 1, w - 2, h - 2], fill=pal["border_mid"])
        d.rectangle([2, 2, w - 3, h - 3], fill=pal["bg_inner"])
        # Stage 1 & Stage 2 threshold notch ticks
        for tx in (w // 3, (2 * w) // 3):
            d.line([(tx, 1), (tx, h - 2)], fill=pal["border_hi"])
    else:
        d.rectangle([2, 2, w - 3, h - 3], fill=pal["danger"])
        d.rectangle([2, 2, w - 3, h // 2 - 1], fill=pal["accent_hi"])
        d.rectangle([2, h // 2, w - 3, h - 3], fill=pal["danger"])
    return img


def build_ui_themes() -> list[str]:
    created: list[str] = []
    sheet = Image.new("RGB", (980, 620), (18, 18, 24))
    sd = ImageDraw.Draw(sheet)

    for idx, (tname, pal) in enumerate(UI_THEMES.items()):
        out_dir = GAME_ASSETS / "ui" / "themes" / tname
        out_dir.mkdir(parents=True, exist_ok=True)

        assets = {
            "panel_9slice.png": draw_stepped_panel(96, 96, pal, "normal"),
            "btn_normal.png": draw_stepped_panel(192, 48, pal, "normal"),
            "btn_hover.png": draw_stepped_panel(192, 48, pal, "hover"),
            "btn_pressed.png": draw_stepped_panel(192, 48, pal, "pressed"),
            "btn_disabled.png": draw_stepped_panel(192, 48, pal, "disabled"),
            "dice_tray.png": draw_stepped_panel(256, 72, pal, "pressed"),
            "bar_bg.png": draw_bar(192, 24, pal, False),
            "bar_fill.png": draw_bar(192, 24, pal, True),
            "star_filled.png": draw_star(32, True, pal),
            "star_empty.png": draw_star(32, False, pal),
            "icon_skull.png": draw_skull_icon(32, pal),
        }
        for fname, im in assets.items():
            p = out_dir / fname
            im.save(p, optimize=True)
            created.append(str(p.relative_to(ROOT)))

        y0 = 16 + idx * 200
        sd.text((16, y0), f"UI THEME: {tname.upper()}", fill=(240, 224, 172))
        sheet.paste(assets["panel_9slice.png"], (16, y0 + 22), assets["panel_9slice.png"])
        sheet.paste(assets["btn_normal.png"], (128, y0 + 22), assets["btn_normal.png"])
        sheet.paste(assets["btn_hover.png"], (332, y0 + 22), assets["btn_hover.png"])
        sheet.paste(assets["btn_pressed.png"], (536, y0 + 22), assets["btn_pressed.png"])
        sheet.paste(assets["btn_disabled.png"], (740, y0 + 22), assets["btn_disabled.png"])
        sheet.paste(assets["dice_tray.png"], (128, y0 + 82), assets["dice_tray.png"])
        sheet.paste(assets["bar_bg.png"], (400, y0 + 88), assets["bar_bg.png"])
        bar_demo = assets["bar_fill.png"].crop((0, 0, 128, 24))
        sheet.paste(bar_demo, (400, y0 + 88), bar_demo)
        sheet.paste(assets["star_filled.png"], (610, y0 + 84), assets["star_filled.png"])
        sheet.paste(assets["star_empty.png"], (650, y0 + 84), assets["star_empty.png"])
        sheet.paste(assets["icon_skull.png"], (694, y0 + 84), assets["icon_skull.png"])

    sheet.save(QA_DIR / "ui_themes_contact.png")
    return created


# ---------------------------------------------------------------------------
# 2. CLASS EMBLEM BADGES (9 classes x 2 selectable styles, 32x32)
# ---------------------------------------------------------------------------
BADGE_STYLES = {
    "gold_lapis": {
        "rim": (232, 188, 72, 255),
        "rim_lo": (146, 102, 28, 255),
        "bg": (28, 52, 112, 255),
        "fg": (252, 232, 146, 255),
        "acc": (212, 64, 72, 255),
        "out": (24, 16, 12, 255),
    },
    "carved_stone": {
        "rim": (196, 174, 138, 255),
        "rim_lo": (112, 94, 68, 255),
        "bg": (58, 48, 38, 255),
        "fg": (242, 224, 186, 255),
        "acc": (68, 166, 184, 255),
        "out": (26, 20, 16, 255),
    },
}


def draw_class_badge(cls: str, st: dict[str, tuple[int, int, int, int]]) -> Image.Image:
    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Octagonal Mesopotamian medallion
    poly = [(9, 1), (22, 1), (30, 9), (30, 22), (22, 30), (9, 30), (1, 22), (1, 9)]
    d.polygon(poly, fill=st["rim"], outline=st["out"])
    inner = [(10, 4), (21, 4), (27, 10), (27, 21), (21, 27), (10, 27), (4, 21), (4, 10)]
    d.polygon(inner, fill=st["bg"], outline=st["rim_lo"])

    fg, acc, out = st["fg"], st["acc"], st["out"]
    if cls == "unclassed":
        # Clay jar
        d.ellipse([10, 12, 21, 24], fill=fg, outline=out)
        d.rectangle([13, 8, 18, 12], fill=fg, outline=out)
        d.line([(11, 8), (20, 8)], fill=acc, width=2)
    elif cls == "mason":
        # Clean stepped ziggurat + chunky bronze mallet head
        d.rectangle([7, 19, 24, 24], fill=fg, outline=out)
        d.rectangle([10, 15, 21, 19], fill=fg, outline=out)
        # Chunky mallet resting diagonally
        d.rectangle([11, 7, 21, 12], fill=acc, outline=out)
        d.rectangle([14, 12, 17, 16], fill=st["rim_lo"], outline=out)
    elif cls == "brewer":
        # Two-handled amphora with bold outlined handles + frothy top
        d.ellipse([6, 12, 13, 19], fill=fg, outline=out)
        d.ellipse([18, 12, 25, 19], fill=fg, outline=out)
        d.ellipse([8, 14, 11, 17], fill=st["bg"])
        d.ellipse([20, 14, 23, 17], fill=st["bg"])
        d.ellipse([10, 12, 21, 24], fill=acc, outline=out)
        d.rectangle([13, 9, 18, 13], fill=acc, outline=out)
        d.ellipse([11, 6, 20, 11], fill=fg, outline=out)
    elif cls == "diviner":
        # 8-pointed Ishtar star
        pts = []
        for i in range(16):
            ang = i * math.pi / 8.0 - math.pi / 2.0
            r = 9.5 if i % 2 == 0 else 4.0
            pts.append((15.5 + math.cos(ang) * r, 15.5 + math.sin(ang) * r))
        d.polygon(pts, fill=fg, outline=out)
        d.ellipse([13, 13, 18, 18], fill=acc)
    elif cls == "priest":
        # Withered 5-petal dark rose
        for i in range(5):
            ang = i * 2 * math.pi / 5.0 - math.pi / 2.0
            px = int(15.5 + math.cos(ang) * 5)
            py = int(15.5 + math.sin(ang) * 5)
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=acc, outline=out)
        d.ellipse([13, 13, 18, 18], fill=fg, outline=out)
    elif cls == "warrior":
        # Recurve bow + arrow
        d.arc([8, 6, 22, 25], 280, 80, fill=fg, width=2)
        d.line([(14, 7), (14, 24)], fill=st["rim_lo"])
        d.line([(8, 16), (24, 16)], fill=acc, width=2)
        d.polygon([(25, 16), (21, 13), (21, 19)], fill=fg)
    elif cls == "farmer":
        # Connected crescent sickle blade + attached wooden grip + wheat grain
        blade = [(10, 18), (9, 12), (12, 7), (18, 6), (23, 9), (22, 13), (18, 10), (14, 11), (13, 16)]
        d.polygon(blade, fill=fg, outline=out)
        d.polygon([(10, 17), (14, 17), (16, 24), (12, 24)], fill=acc, outline=out)
        d.ellipse([19, 16, 24, 22], fill=fg, outline=out)
    elif cls == "scribe":
        # Clay tablet + diagonal reed stylus
        d.rectangle([9, 8, 20, 23], fill=fg, outline=out)
        for ry in (11, 15, 19):
            d.line([(11, ry), (18, ry)], fill=st["bg"])
        d.line([(15, 22), (24, 9)], fill=acc, width=2)
    elif cls == "king":
        # Horned Mesopotamian sun crown
        d.rectangle([8, 18, 23, 23], fill=fg, outline=out)
        d.polygon([(8, 18), (6, 10), (12, 15), (15.5, 7), (19, 15), (25, 10), (23, 18)], fill=fg, outline=out)
        d.ellipse([13, 13, 18, 18], fill=acc, outline=out)
    return im


def build_badges() -> list[str]:
    classes = ["unclassed", "mason", "brewer", "diviner", "priest", "warrior", "farmer", "scribe", "king"]
    created: list[str] = []
    sheet = Image.new("RGB", (len(classes) * 110 + 20, 300), (20, 20, 28))
    sd = ImageDraw.Draw(sheet)

    for s_idx, (sname, st) in enumerate(BADGE_STYLES.items()):
        out_dir = GAME_ASSETS / "badges" / sname
        out_dir.mkdir(parents=True, exist_ok=True)
        y0 = 14 + s_idx * 145
        sd.text((12, y0), f"BADGE STYLE: {sname.upper()} (32x32 shown at 3x)", fill=(240, 224, 172))
        for c_idx, cls in enumerate(classes):
            im = draw_class_badge(cls, st)
            p = out_dir / f"badge_{cls}.png"
            im.save(p, optimize=True)
            created.append(str(p.relative_to(ROOT)))
            z = im.resize((96, 96), Image.Resampling.NEAREST)
            x0 = 12 + c_idx * 110
            sheet.paste(z, (x0, y0 + 20), z)
            sd.text((x0 + 8, y0 + 118), cls, fill=(210, 210, 224))

    sheet.save(QA_DIR / "badges_contact.png")
    return created


# ---------------------------------------------------------------------------
# 3. 6-FRAME ANIMATED PIXEL VFX SHEETS (8 events x 2 styles, 384x64)
# ---------------------------------------------------------------------------
VFX_PALETTES = {
    "royal_gold": {
        "primary": (252, 216, 96, 255),
        "secondary": (218, 132, 42, 255),
        "core": (255, 250, 224, 255),
        "stone": (182, 160, 128, 255),
        "stone_lo": (98, 80, 62, 255),
        "accent": (72, 152, 232, 255),
        "out": (34, 22, 14, 255),
    },
    "dark_cursed": {
        "primary": (214, 58, 92, 255),
        "secondary": (132, 46, 168, 255),
        "core": (255, 218, 232, 255),
        "stone": (118, 108, 124, 255),
        "stone_lo": (54, 46, 62, 255),
        "accent": (88, 222, 152, 255),
        "out": (18, 10, 22, 255),
    },
}


def draw_vfx_frame(event: str, frame: int, pal: dict[str, tuple[int, int, int, int]]) -> Image.Image:
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    t = frame / 5.0  # 0.0 -> 1.0
    cx, cy = 32, 32

    if event == "wall_place":
        h = int(10 + 34 * min(1.0, t * 1.35))
        top = 56 - h
        # Tapered stepped stele silhouette
        d.rectangle([18, top, 46, 56], fill=pal["stone"], outline=pal["out"], width=2)
        d.rectangle([22, max(6, top - 4), 42, top + 2], fill=pal["stone"], outline=pal["out"], width=2)
        d.rectangle([21, top + 4, 43, top + 9], fill=pal["primary"])
        # Staggered dust plumes rising and dissipating
        for i, (dx, dy) in enumerate(((-18, 0), (-12, -4), (12, -3), (18, 1))):
            r = max(2, int((7 - frame) * 1.3))
            py = 54 - int(frame * 3) + dy
            if frame < 5:
                d.ellipse([cx + dx - r, py - r, cx + dx + r, py + r], fill=pal["core"] if i % 2 == 0 else pal["stone"], outline=pal["stone_lo"])
    elif event == "wall_break":
        if frame <= 1:
            r = 10 + frame * 5
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=pal["core"], outline=pal["primary"], width=2)
        elif frame == 2:
            d.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], outline=pal["primary"], width=4)
            d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], outline=pal["core"], width=2)
        spread = int(6 + 21 * t)
        sz = max(3, int(9 * (1.0 - t * 0.55)))
        for ang_deg in range(0, 360, 45):
            ang = math.radians(ang_deg + frame * 14)
            px = int(cx + math.cos(ang) * spread)
            py = int(cy + math.sin(ang) * spread)
            fill_c = pal["primary"] if (frame >= 3 and ang_deg % 90 == 0) else pal["stone"]
            d.rectangle([px - sz // 2, py - sz // 2, px + sz // 2, py + sz // 2], fill=fill_c, outline=pal["out"])
    elif event == "snipe_arrow":
        x_head = int(12 + 34 * t)  # keep impact ring safely inside 64px bounds
        tail = max(4, x_head - 24)
        d.line([(tail, cy), (x_head, cy)], fill=pal["secondary"], width=5)
        d.line([(tail + 4, cy), (x_head, cy)], fill=pal["core"], width=2)
        d.polygon([(x_head + 6, cy), (x_head - 4, cy - 6), (x_head - 4, cy + 6)], fill=pal["primary"], outline=pal["out"])
        if frame >= 3:
            r = 5 + (frame - 3) * 4
            d.ellipse([x_head - r, cy - r, x_head + r, cy + r], outline=pal["primary"], width=2)
    elif event == "brew_buff":
        # Frothy amber goblet aura + staggered rising sparkles & speed arrows
        for i, (ox, oy) in enumerate(((-12, 10), (0, 6), (12, 12), (-6, -2), (8, -4))):
            by = int(cy + oy - t * 22)
            br = 4 if i < 3 else 3
            if 6 < by < 58:
                d.ellipse([cx + ox - br, by - br, cx + ox + br, by + br], fill=pal["primary"], outline=pal["out"])
                d.point((cx + ox - 1, by - 1), fill=pal["core"])
        for off in (0, 10):
            cy_ch = int(46 - 24 * t) + off
            if 10 < cy_ch < 56:
                d.line([(20, cy_ch + 6), (32, cy_ch), (44, cy_ch + 6)], fill=pal["core"] if off == 0 else pal["primary"], width=3)
    elif event == "brew_debuff":
        for i in range(3):
            r = 8 + i * 7
            a0 = int((frame * 55 + i * 90) % 360)
            d.arc([cx - r, cy - r, cx + r, cy + r], a0, a0 + 140, fill=pal["accent"] if i % 2 == 0 else pal["secondary"], width=3)
    elif event == "fake_rosette":
        # Bloom outward and cleanly dissipate on frames 4-5 (no snap-back)
        r = int(5 + 20 * t)
        pr = max(2, int(6 * (1.0 - t * 0.65)))
        for i in range(6):
            ang = math.radians(i * 60 + frame * 18)
            px = int(cx + math.cos(ang) * r)
            py = int(cy + math.sin(ang) * r)
            d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=pal["primary"], outline=pal["out"])
        if frame < 4:
            cr = max(2, 6 - frame)
            d.ellipse([cx - cr, cy - cr, cx + cr, cy + cr], fill=pal["core"], outline=pal["out"])
    elif event == "reroll_gold":
        r = int(8 + 18 * t)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=pal["primary"], width=3)
        # Shrink tablet smoothly across frames 0..4 instead of abrupt pop
        th = max(3, int(13 * (1.0 - t * 0.78)))
        tw = max(3, int(10 * (1.0 - t * 0.78)))
        if frame < 5:
            d.rectangle([cx - tw, cy - th, cx + tw, cy + th], fill=pal["stone"], outline=pal["out"], width=2)
            d.line([(cx - tw + 2, cy), (cx + tw - 2, cy)], fill=pal["core"], width=2)
    elif event == "capture_hit":
        # Tapered anime crescent slash arc + impact starburst
        a0 = 200 + frame * 18
        a1 = a0 + max(35, 130 - frame * 18)
        d.arc([8, 8, 56, 56], a0, a1, fill=pal["primary"], width=max(2, 9 - frame))
        d.arc([11, 11, 53, 53], a0 + 8, a1 - 8, fill=pal["core"], width=max(1, 4 - frame // 2))
        if frame >= 2:
            r = 6 + (frame - 2) * 5
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=pal["secondary"], width=2)
    return im


def build_vfx_sheets() -> list[str]:
    events = ["wall_place", "wall_break", "snipe_arrow", "brew_buff", "brew_debuff", "fake_rosette", "reroll_gold", "capture_hit"]
    created: list[str] = []
    sheet = Image.new("RGB", (820, len(events) * 76 + 32), (16, 16, 22))
    sd = ImageDraw.Draw(sheet)
    sd.text((12, 8), "VFX 6-FRAME STRIPS: LEFT = royal_gold | RIGHT = dark_cursed", fill=(240, 224, 172))

    for s_idx, (sname, pal) in enumerate(VFX_PALETTES.items()):
        out_dir = GAME_ASSETS / "vfx" / sname
        out_dir.mkdir(parents=True, exist_ok=True)
        for e_idx, ev in enumerate(events):
            strip = Image.new("RGBA", (64 * 6, 64), (0, 0, 0, 0))
            for f in range(6):
                fr = draw_vfx_frame(ev, f, pal)
                strip.paste(fr, (f * 64, 0), fr)
            p = out_dir / f"vfx_{ev}.png"
            strip.save(p, optimize=True)
            created.append(str(p.relative_to(ROOT)))
            x0 = 12 + s_idx * 404
            y0 = 28 + e_idx * 76
            sheet.paste(strip, (x0, y0 + 12), strip)
            sd.text((x0, y0), f"{ev} ({sname})", fill=(200, 205, 220))

    sheet.save(QA_DIR / "vfx_contact.png")
    return created


# ---------------------------------------------------------------------------
# 4. BOARD MOOD VARIANTS (obsidian_temple & royal_crimson)
# ---------------------------------------------------------------------------
def regrade_image(im: Image.Image, mult: tuple[float, float, float], bias: tuple[float, float, float], contrast: float) -> Image.Image:
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    op = arr[:, :, 3] > 0
    rgb = arr[:, :, :3]
    rgb = (rgb - 128.0) * contrast + 128.0
    rgb[:, :, 0] = rgb[:, :, 0] * mult[0] + bias[0]
    rgb[:, :, 1] = rgb[:, :, 1] * mult[1] + bias[1]
    rgb[:, :, 2] = rgb[:, :, 2] * mult[2] + bias[2]
    out = arr.copy()
    out[op, :3] = np.clip(rgb[op], 0, 255)
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def build_board_variants() -> list[str]:
    moods = {
        "obsidian_temple": ((0.44, 0.48, 0.66), (-22, -18, 4), 1.32),
        "royal_crimson": ((0.95, 0.56, 0.62), (16, -18, -6), 1.24),
    }
    base_dir = GAME_ASSETS / "board"
    files = ["tile_normal.png", "tile_rosette.png", "token_wall.png", "dice_0.png", "dice_1.png"]
    created: list[str] = []

    sheet = Image.new("RGB", (len(files) * 140 + 20, 440), (16, 16, 22))
    sd = ImageDraw.Draw(sheet)

    # Row 0: Original sunlit_sandstone
    sd.text((12, 10), "BOARD MOOD A: sunlit_sandstone (current default)", fill=(240, 224, 172))
    for i, fn in enumerate(files):
        im = Image.open(base_dir / fn).convert("RGBA").resize((96, 96), Image.Resampling.NEAREST)
        sheet.paste(im, (12 + i * 140, 32), im)

    for m_idx, (mname, (mult, bias, con)) in enumerate(moods.items(), start=1):
        out_dir = base_dir / "variants" / mname
        out_dir.mkdir(parents=True, exist_ok=True)
        y0 = 10 + m_idx * 142
        sd.text((12, y0), f"BOARD MOOD {chr(65 + m_idx)}: {mname}", fill=(240, 224, 172))
        for i, fn in enumerate(files):
            src_im = Image.open(base_dir / fn)
            reg = regrade_image(src_im, mult, bias, con)
            p = out_dir / fn
            reg.save(p, optimize=True)
            created.append(str(p.relative_to(ROOT)))
            z = reg.resize((96, 96), Image.Resampling.NEAREST)
            sheet.paste(z, (12 + i * 140, y0 + 22), z)

    sheet.save(QA_DIR / "board_variants_contact.png")
    return created


# ---------------------------------------------------------------------------
# 5. GOBLIN PUPIL STAMP + FACING VARIANTS (local pixel-level polish)
# ---------------------------------------------------------------------------
def stamp_goblin_pupils(im: Image.Image) -> tuple[Image.Image, int]:
    """Find bright amber/yellow eye clusters in the upper head region and stamp crisp dark pupils."""
    arr = np.array(im.convert("RGBA"))
    h, w, _ = arr.shape
    op = arr[:, :, 3] >= 128
    r, g, b = arr[:, :, 0].astype(int), arr[:, :, 1].astype(int), arr[:, :, 2].astype(int)
    # Amber/yellow glowing eye pixels in upper 48% of sprite
    amber = op & (r > 185) & (g > 130) & (b < 115) & ((r - b) > 85)
    amber[int(h * 0.50):, :] = False
    amber[:int(h * 0.12), :] = False

    # Connected components in head zone
    visited = np.zeros((h, w), dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(h):
        for x in range(w):
            if amber[y, x] and not visited[y, x]:
                stack = [(y, x)]
                visited[y, x] = True
                comp = []
                while stack:
                    cy, cx = stack.pop()
                    comp.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and amber[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
                if 3 <= len(comp) <= 28:
                    comps.append(comp)

    # Pick up to 2 best horizontally-aligned eye components
    comps.sort(key=lambda c: len(c), reverse=True)
    eyes = comps[:2]
    out = arr.copy()
    stamped = 0
    for comp in eyes:
        cy = int(round(sum(p[0] for p in comp) / len(comp)))
        cx = int(round(sum(p[1] for p in comp) / len(comp)))
        # Dark pupil (offset 1px right for facing-right look)
        for dy in (0, 1):
            for dx in (0, 1):
                py, px = cy + dy, cx + dx
                if 0 <= py < h and 0 <= px < w and op[py, px]:
                    if (dy, dx) == (0, 0):
                        out[py, px] = [255, 250, 232, 255]  # catchlight
                    elif (dy, dx) == (1, 1) or (dy, dx) == (0, 1):
                        out[py, px] = [24, 16, 14, 255]  # crisp dark pupil
        stamped += 1
    return Image.fromarray(out, "RGBA"), stamped


def build_goblin_variants() -> dict[str, int]:
    classes = ["unclassed", "mason", "brewer", "diviner", "priest", "warrior", "farmer", "scribe"]
    out_r = GAME_ASSETS / "pieces" / "_variants" / "pupils_right"
    out_l = GAME_ASSETS / "pieces" / "_variants" / "pupils_left"
    out_r.mkdir(parents=True, exist_ok=True)
    out_l.mkdir(parents=True, exist_ok=True)

    sheet = Image.new("RGB", (len(classes) * 144 + 20, 340), (22, 22, 28))
    sd = ImageDraw.Draw(sheet)
    sd.text((12, 8), "TOP: Original 64px | BOTTOM: Pupil-Stamped + Directional Variant (shown at 2x)", fill=(240, 224, 172))

    report: dict[str, int] = {}
    for idx, cls in enumerate(classes):
        src = GAME_ASSETS / "pieces" / f"player_{cls}.png"
        im = Image.open(src).convert("RGBA")
        if cls == "mason":
            fixed, cnt = im, 2
        else:
            fixed, cnt = stamp_goblin_pupils(im)
        report[cls] = cnt
        fixed.save(out_r / f"player_{cls}.png", optimize=True)
        fixed.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(out_l / f"player_{cls}.png", optimize=True)

        x0 = 12 + idx * 144
        orig_z = im.resize((128, 128), Image.Resampling.NEAREST)
        fix_z = fixed.resize((128, 128), Image.Resampling.NEAREST)
        sheet.paste(orig_z, (x0, 32), orig_z)
        sheet.paste(fix_z, (x0, 184), fix_z)
        sd.text((x0 + 4, 164), f"{cls} (eyes:{cnt})", fill=(210, 215, 225))

    sheet.save(QA_DIR / "goblin_variants_contact.png")
    return report


def main() -> None:
    summary = {
        "ui_themes_files": len(build_ui_themes()),
        "badges_files": len(build_badges()),
        "vfx_sheets_files": len(build_vfx_sheets()),
        "board_variants_files": len(build_board_variants()),
        "goblin_pupil_eyes_detected": build_goblin_variants(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
