#!/usr/bin/env python3
"""Reusable headless 32-bit RGBA renderer, pixelizer, variant archiver, progression sheet builder, and §9.1 gate verifier."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from pixel_pipeline import (
    ART_SRC,
    GAME_ASSETS,
    ROOT,
    add_pixel_outline,
    cleanup_lone_pixels,
    compute_structural_delta,
    crop_and_pad,
    key_border_flood,
    key_chroma,
    qa_asset,
    quantize_no_dither,
)

VARIANTS_ROOT = ART_SRC / "variants"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]
EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CLASSES_8 = ["unclassed", "mason", "brewer", "diviner", "priest", "warrior", "farmer", "scribe"]
CLASSES_9 = CLASSES_8 + ["king"]
BOSS_IDS = ["mason", "brewer", "diviner", "priest", "warrior", "farmer", "scribe", "king"]
UI_THEMES = ["lapis_gold", "obsidian_crimson", "sandstone_bronze"]
UI_THEME_SPECS: dict[str, tuple[int, int]] = {
    "panel_9slice": (96, 96),
    "btn_normal": (192, 48),
    "btn_hover": (192, 48),
    "btn_pressed": (192, 48),
    "btn_disabled": (192, 48),
    "dice_tray": (256, 72),
    "bar_bg": (192, 24),
    "bar_fill": (192, 24),
    "star_filled": (32, 32),
    "star_empty": (32, 32),
    "icon_skull": (32, 32),
}
BADGE_STYLES = ["gold_lapis", "carved_stone"]
VFX_STYLES = ["royal_gold", "dark_cursed"]
VFX_EVENTS = [
    "wall_place",
    "wall_break",
    "snipe_arrow",
    "brew_buff",
    "brew_debuff",
    "fake_rosette",
    "reroll_gold",
    "capture_hit",
]

CANONICAL_ITEMS: dict[str, list[str]] = {
    "pieces": [f"player_{c}" for c in CLASSES_8] + [f"enemy_{c}" for c in CLASSES_8],
    "portraits": [f"{b}_stage_0" for b in BOSS_IDS] + ["goblin_squad"],
    "board": [
        "board_bg",
        "tile_normal",
        "tile_rosette",
        "token_wall",
        "token_fake_rosette_player",
        "token_fake_rosette_enemy",
        "dice_0",
        "dice_1",
        "icon_seed",
        "fx_brewer_buff",
        "fx_brewer_debuff",
        "outline_hover",
    ],
    "ui": [
        "hud_frame",
        "camp_bg",
        "settlement_victory_bg",
        "settlement_defeat_bg",
        "banner_turn_player",
        "banner_turn_enemy",
        "portrait_frame",
    ]
    + [f"{theme}_{elem}" for theme in UI_THEMES for elem in UI_THEME_SPECS],
    "badges": [f"{style}_badge_{c}" for style in BADGE_STYLES for c in CLASSES_9],
    "vfx": [f"vfx_{ev}_{style}" for ev in VFX_EVENTS for style in VFX_STYLES],
}


def _find_browser() -> list[Path]:
    found: list[Path] = []
    env_exe = os.environ.get("UROBLIN_HEADLESS_BROWSER")
    if env_exe:
        p = Path(env_exe)
        if p.exists():
            found.append(p)
    for p in CHROME_CANDIDATES + EDGE_CANDIDATES:
        if p.exists() and p not in found:
            found.append(p)
    for name in ("chrome", "google-chrome", "msedge", "chromium"):
        resolved = shutil.which(name)
        if resolved and Path(resolved) not in found:
            found.append(Path(resolved))
    return found


def matte_extract(black_png: Path, white_png: Path) -> Image.Image:
    """Deterministic two-pass black + white background alpha extraction (linear un-premultiplied RGBA)."""
    b = np.array(Image.open(black_png).convert("RGB"), dtype=np.float32) / 255.0
    w = np.array(Image.open(white_png).convert("RGB"), dtype=np.float32) / 255.0
    diff = np.mean(w - b, axis=2)
    alpha = np.clip(1.0 - diff, 0.0, 1.0)
    safe_a = np.where(alpha > 1e-4, alpha, 1.0)[:, :, None]
    fg = np.where(alpha[:, :, None] > 1e-4, np.clip(b / safe_a, 0.0, 1.0), 0.0)
    rgba = np.concatenate([fg * 255.0, (alpha * 255.0)[:, :, None]], axis=2)
    return Image.fromarray(np.clip(np.round(rgba), 0, 255).astype(np.uint8), "RGBA")


def _wrap_html(html_str: str, width: int, height: int, bg_css: str) -> str:
    lower = html_str.lower()
    if "<html" in lower:
        if "background" not in lower:
            inject = (
                f"<style>html,body{{width:{width}px;height:{height}px;"
                f"margin:0;padding:0;overflow:hidden;background:{bg_css};}}</style>"
            )
            if "</head>" in lower:
                idx = lower.index("</head>")
                return html_str[:idx] + inject + html_str[idx:]
            return inject + html_str
        return html_str
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "*{margin:0;padding:0;box-sizing:border-box;}"
        f"html,body{{width:{width}px;height:{height}px;overflow:hidden;background:{bg_css};}}"
        f"</style></head><body>{html_str}</body></html>"
    )


def _run_browser_screenshot(
    exe: Path,
    html_file: Path,
    out_png: Path,
    width: int,
    height: int,
    bg_hex: str,
    timeout_sec: int = 30,
) -> None:
    cmd = [
        str(exe),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--no-first-run",
        "--no-default-browser-check",
        f"--window-size={width},{height}",
        f"--default-background-color={bg_hex}",
        f"--screenshot={out_png}",
        html_file.as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Browser screenshot failed ({exe.name}, rc={proc.returncode}): {proc.stderr.strip()}")


def render_html_to_rgba(
    html_str: str,
    width: int,
    height: int,
    out_png: Path | str,
    transparent: bool = True,
) -> Path:
    """Render HTML/SVG/Canvas to an exact-size 32-bit RGBA PNG using headless Chrome (with Edge / matte fallback)."""
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    browsers = _find_browser()
    if not browsers:
        raise RuntimeError("No headless Chrome or Edge executable found on PATH or standard install paths.")

    last_err: Exception | None = None
    with tempfile.TemporaryDirectory(prefix="uroblin_render_") as tmpdir:
        tmp = Path(tmpdir)
        for exe in browsers:
            try:
                if transparent:
                    html_file = tmp / "render.html"
                    raw_png = tmp / "raw.png"
                    html_file.write_text(_wrap_html(html_str, width, height, "transparent !important"), encoding="utf-8")
                    _run_browser_screenshot(exe, html_file, raw_png, width, height, "00000000")
                    img = Image.open(raw_png)
                    if img.mode == "RGBA":
                        arr = np.array(img)
                        if img.size != (width, height):
                            img = img.resize((width, height), Image.Resampling.LANCZOS)
                        # Verify transparency actually took effect if page is non-full-screen
                        if np.any(arr[:, :, 3] < 255):
                            img.save(out_path, optimize=True)
                            return out_path
                    # Fallback to two-pass black+white matte extraction if alpha channel was flat 255
                    black_html = tmp / "black.html"
                    white_html = tmp / "white.html"
                    black_png = tmp / "black.png"
                    white_png = tmp / "white.png"
                    black_html.write_text(_wrap_html(html_str, width, height, "#000000 !important"), encoding="utf-8")
                    white_html.write_text(_wrap_html(html_str, width, height, "#ffffff !important"), encoding="utf-8")
                    _run_browser_screenshot(exe, black_html, black_png, width, height, "ff000000")
                    _run_browser_screenshot(exe, white_html, white_png, width, height, "ffffffff")
                    extracted = matte_extract(black_png, white_png)
                    if extracted.size != (width, height):
                        extracted = extracted.resize((width, height), Image.Resampling.LANCZOS)
                    extracted.save(out_path, optimize=True)
                    return out_path
                else:
                    html_file = tmp / "opaque.html"
                    raw_png = tmp / "opaque.png"
                    html_file.write_text(_wrap_html(html_str, width, height, "#000000"), encoding="utf-8")
                    _run_browser_screenshot(exe, html_file, raw_png, width, height, "ff000000")
                    img = Image.open(raw_png).convert("RGBA")
                    if img.size != (width, height):
                        img = img.resize((width, height), Image.Resampling.LANCZOS)
                    img.save(out_path, optimize=True)
                    return out_path
            except Exception as exc:
                last_err = exc
                continue

    raise RuntimeError(f"All headless browser backends failed: {last_err}")


def render_concept_to_pixel(
    concept_png: Path | str,
    out_png: Path | str,
    target_size: int | tuple[int, int],
    colors: int = 28,
    pad: int = 2,
    outline_rgb: tuple[int, int, int] = (34, 24, 18),
    full_bleed: bool = False,
    min_component: int = 3,
    apply_outline: bool = True,
) -> Path:
    """Convert a high-res transparent (or chroma/solid BG) concept image to crisp binary-alpha pixel art."""
    src_path = Path(concept_png)
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tw, th = (target_size, target_size) if isinstance(target_size, int) else target_size

    img = Image.open(src_path).convert("RGBA")
    if full_bleed:
        rgba = img
    else:
        arr = np.array(img, dtype=np.float32)
        corners = np.array([arr[2, 2], arr[2, -3], arr[-3, 2], arr[-3, -3]])
        if np.median(corners[:, 3]) < 24:
            rgba = img
        else:
            med = np.median(corners[:, :3], axis=0)
            if med[0] > 180 and med[2] > 180 and med[1] < 90:
                rgba = key_chroma(img, (255, 0, 255))
            elif med[1] > 180 and med[0] < 90 and med[2] < 90:
                rgba = key_chroma(img, (0, 255, 0))
            else:
                rgba = key_border_flood(img, tol=42.0)

    snapped = crop_and_pad(rgba, tw, th, pad=pad, full_bleed=full_bleed)
    snapped = quantize_no_dither(snapped, colors=colors)
    if not full_bleed:
        snapped = cleanup_lone_pixels(snapped, min_component=min_component)
        if apply_outline:
            snapped = add_pixel_outline(snapped, outline_rgb=outline_rgb)
    snapped.save(out_path, optimize=True)
    return out_path


def _normalize_version(version: str | int) -> str:
    if isinstance(version, int):
        return f"v{version}"
    v = str(version).strip().lower()
    if not v.startswith("v"):
        v = f"v{v}"
    return v


def _version_sort_key(ver: str) -> tuple[int, str]:
    m = re.match(r"^v(\d+)$", ver)
    return (int(m.group(1)), ver) if m else (9999, ver)


def archive_variant(
    category: str,
    item_id: str,
    version: str | int,
    asset_path: Path | str,
    concept_path: Path | str | None = None,
    meta: dict[str, Any] | None = None,
    critique_note: str | None = None,
    variants_root: Path | None = None,
) -> Path:
    """Archive an asset version strictly to art_src/variants/<category>/<item_id>/ with critique_log.md and meta.json."""
    vroot = Path(variants_root) if variants_root is not None else VARIANTS_ROOT
    ver = _normalize_version(version)
    item_dir = vroot / category / item_id
    item_dir.mkdir(parents=True, exist_ok=True)

    src_asset = Path(asset_path)
    dst_asset = item_dir / f"{ver}.png"
    img = Image.open(src_asset)
    if img.mode == "P":
        raise ValueError(f"Refusing to archive indexed P-mode asset: {src_asset}")
    if src_asset.resolve() != dst_asset.resolve():
        shutil.copy2(src_asset, dst_asset)

    dst_concept: Path | None = None
    if concept_path is not None:
        src_concept = Path(concept_path)
        if src_concept.exists():
            dst_concept = item_dir / f"concept_{ver}.png"
            if src_concept.suffix.lower() == ".png":
                if src_concept.resolve() != dst_concept.resolve():
                    shutil.copy2(src_concept, dst_concept)
            else:
                Image.open(src_concept).convert("RGBA").save(dst_concept, optimize=True)

    # Update critique_log.md without duplicating identical version headers
    log_path = item_dir / "critique_log.md"
    if not log_path.exists():
        log_path.write_text(f"# Critique Log: {category}/{item_id}\n\n", encoding="utf-8")
    if critique_note:
        existing_log = log_path.read_text(encoding="utf-8")
        section_hdr = f"## {ver}"
        entry = f"{section_hdr}\n{critique_note.strip()}\n"
        pattern = re.compile(rf"(?ms)^## {re.escape(ver)}\b.*?(?=^## |\Z)")
        if pattern.search(existing_log):
            updated_log = pattern.sub(entry + "\n", existing_log)
        else:
            updated_log = existing_log.rstrip() + "\n\n" + entry
        log_path.write_text(updated_log.rstrip() + "\n", encoding="utf-8")

    # Update meta.json
    meta_path = item_dir / "meta.json"
    record: dict[str, Any] = {}
    if meta_path.exists():
        try:
            record = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            record = {}

    record.setdefault("category", category)
    record.setdefault("item_id", item_id)
    versions_map: dict[str, Any] = record.setdefault("versions", {})

    arr = np.array(img.convert("RGBA"))
    fill_ratio = round(float(np.mean(arr[:, :, 3] >= 128)), 4)
    versions_map[ver] = {
        "file": dst_asset.name,
        "concept": dst_concept.name if dst_concept else None,
        "size": [img.width, img.height],
        "mode": img.mode,
        "fill_ratio": fill_ratio,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # Recompute consecutive structural deltas
    ordered = sorted(versions_map.keys(), key=_version_sort_key)
    deltas: dict[str, Any] = {}
    for a_ver, b_ver in zip(ordered, ordered[1:]):
        pa = item_dir / f"{a_ver}.png"
        pb = item_dir / f"{b_ver}.png"
        if pa.exists() and pb.exists():
            deltas[f"{a_ver}->{b_ver}"] = compute_structural_delta(pa, pb)
    record["deltas"] = deltas

    if meta:
        for k, v in meta.items():
            record[k] = v
    record.setdefault("selected_version", ordered[-1])
    record.setdefault("critic_status", "PENDING")

    meta_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst_asset


def _make_checkerboard(w: int, h: int, cell: int = 8) -> Image.Image:
    ys, xs = np.indices((h, w))
    chk = ((xs // cell) + (ys // cell)) % 2 == 0
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[chk] = (46, 48, 58)
    rgb[~chk] = (34, 36, 44)
    return Image.fromarray(rgb, "RGB")


def build_progression_sheet(
    category: str,
    items_or_ids: list[str] | list[tuple[str, list[Path]]],
    versions: list[str] | None = None,
    out_path: Path | str | None = None,
    zoom: int = 4,
    variants_root: Path | None = None,
) -> Path:
    """Build side-by-side v1 | v2 | v3+ comparison contact sheet in art_src/qa/."""
    vroot = Path(variants_root) if variants_root is not None else VARIANTS_ROOT
    vers = [_normalize_version(v) for v in (versions or ["v1", "v2", "v3"])]
    target_out = Path(out_path) if out_path is not None else (ART_SRC / "qa" / f"v1_v2_v3_{category}_contact.png")
    target_out.parent.mkdir(parents=True, exist_ok=True)

    rows_data: list[tuple[str, list[tuple[str, Path | None]]]] = []
    for entry in items_or_ids:
        if isinstance(entry, str):
            item_dir = vroot / category / entry
            # Include any v4+ present if versions wasn't explicitly locked
            item_vers = list(vers)
            if versions is None and item_dir.exists():
                extra = sorted(
                    [p.stem for p in item_dir.glob("v*.png") if p.stem not in item_vers],
                    key=_version_sort_key,
                )
                item_vers.extend(extra)
            cols = [(v, item_dir / f"{v}.png" if (item_dir / f"{v}.png").exists() else None) for v in item_vers]
            rows_data.append((entry, cols))
        else:
            label, paths = entry
            cols = [(f"v{i+1}", p if p and Path(p).exists() else None) for i, p in enumerate(paths)]
            rows_data.append((label, cols))

    if not rows_data:
        blank = Image.new("RGB", (640, 120), (24, 24, 30))
        blank.save(target_out)
        return target_out

    max_cols = max(len(c) for _, c in rows_data)
    # Inspect sample dimensions to pick pixel vs high-res layout
    sample_sizes: list[tuple[int, int]] = []
    for _, cols in rows_data:
        for _, p in cols:
            if p is not None and p.exists():
                with Image.open(p) as im:
                    sample_sizes.append(im.size)
                break
    max_w = max((s[0] for s in sample_sizes), default=64)
    max_h = max((s[1] for s in sample_sizes), default=64)
    is_pixel_sheet = max_h <= 96 and max_w <= 512

    if is_pixel_sheet:
        # Cap zoomed width for wide 384x64 VFX strips while preserving integer Nearest scaling
        eff_zoom = zoom if max_w * zoom <= 384 else max(1, min(zoom, 420 // max(1, max_w)))
        disp_w = max(96, max_w * eff_zoom)
        disp_h = max(96, max_h * eff_zoom)
        col_w = disp_w + 28
        row_h = disp_h + max(44, min(72, max_h + 12)) + 48
    else:
        disp_w = 270
        disp_h = 320
        col_w = disp_w + 24
        row_h = disp_h + 44

    label_col_w = 210
    sheet_w = label_col_w + max_cols * col_w + 20
    sheet_h = len(rows_data) * row_h + 24
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    for r_idx, (item_label, cols) in enumerate(rows_data):
        y0 = 12 + r_idx * row_h
        draw.rectangle([8, y0, sheet_w - 8, y0 + row_h - 8], outline=(58, 62, 74), width=1)
        draw.text((16, y0 + 14), item_label, fill=(240, 220, 160))

        prev_path: Path | None = None
        for c_idx, (ver, p) in enumerate(cols):
            x0 = label_col_w + c_idx * col_w
            if p is None or not p.exists():
                draw.rectangle([x0 + 4, y0 + 26, x0 + col_w - 10, y0 + row_h - 16], outline=(90, 40, 40))
                draw.text((x0 + 12, y0 + 40), f"{ver}: MISSING", fill=(220, 90, 90))
                prev_path = None
                continue

            img = Image.open(p).convert("RGBA")
            arr = np.array(img)
            fill_r = float(np.mean(arr[:, :, 3] >= 128))
            delta_txt = ""
            if prev_path is not None and prev_path.exists():
                d_info = compute_structural_delta(prev_path, p)
                delta_txt = f" d={d_info['structural_delta']:.3f}"
                if d_info["is_trivial_color_shift"]:
                    delta_txt += "!"

            hdr = f"{ver} ({img.width}x{img.height}) f={fill_r:.2f}{delta_txt}"
            draw.text((x0 + 6, y0 + 6), hdr, fill=(215, 220, 232))

            if is_pixel_sheet:
                zw = img.width * eff_zoom
                zh = img.height * eff_zoom
                zimg = img.resize((zw, zh), Image.Resampling.NEAREST)
                dark_bg = Image.new("RGBA", (zw + 8, zh + 8), (28, 28, 36, 255))
                dark_bg.alpha_composite(zimg, (4, 4))
                sheet.paste(dark_bg.convert("RGB"), (x0 + 6, y0 + 26))

                # 1x on light + dark micro swatches below zoomed sprite
                ly = y0 + 30 + zh + 6
                lw = min(col_w - 20, img.width + 8)
                lh = min(72, img.height + 8)
                thumb = img if (img.width <= lw - 8 and img.height <= lh - 8) else img.resize(
                    (max(1, min(img.width, lw - 8)), max(1, min(img.height, lh - 8))),
                    Image.Resampling.NEAREST,
                )
                light_bg = Image.new("RGBA", (thumb.width + 6, thumb.height + 6), (222, 224, 232, 255))
                light_bg.alpha_composite(thumb, (3, 3))
                sheet.paste(light_bg.convert("RGB"), (x0 + 6, ly))
            else:
                scale = min((disp_w - 8) / img.width, (disp_h - 8) / img.height)
                pw, ph = max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))
                scaled = img.resize((pw, ph), Image.Resampling.LANCZOS)
                panel = _make_checkerboard(disp_w, disp_h, cell=12).convert("RGBA")
                ox = (disp_w - pw) // 2
                oy = (disp_h - ph) // 2
                panel.alpha_composite(scaled, (ox, oy))
                sheet.paste(panel.convert("RGB"), (x0 + 6, y0 + 26))

            prev_path = p

    sheet.save(target_out, optimize=True)
    return target_out


def _expected_game_asset_specs(assets_root: Path) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    # 1. pieces (16) + _variants (16)
    for cls in CLASSES_8:
        specs.append({
            "path": assets_root / "pieces" / f"player_{cls}.png",
            "size": (64, 64), "full_bleed": False, "highres_aa": False, "fill_range": (0.32, 0.72),
        })
        specs.append({
            "path": assets_root / "pieces" / f"enemy_{cls}.png",
            "size": (64, 64), "full_bleed": False, "highres_aa": False, "fill_range": (0.32, 0.72),
        })
        for vdir in ("pupils_right", "pupils_left"):
            specs.append({
                "path": assets_root / "pieces" / "_variants" / vdir / f"player_{cls}.png",
                "size": (64, 64), "full_bleed": False, "highres_aa": False, "fill_range": (0.32, 0.72),
            })

    # 2. portraits (9)
    for b in BOSS_IDS:
        specs.append({
            "path": assets_root / "portraits" / b / "stage_0.png",
            "size": (800, 1080), "full_bleed": False, "highres_aa": True,
        })
    specs.append({
        "path": assets_root / "portraits" / "goblin_squad.png",
        "size": (960, 1080), "full_bleed": False, "highres_aa": True,
    })

    # 3. board (12) + mood variants (10)
    specs.extend([
        {"path": assets_root / "board" / "board_bg.png", "size": (1920, 1080), "full_bleed": True, "highres_aa": True},
        {"path": assets_root / "board" / "tile_normal.png", "size": (64, 64), "full_bleed": True, "highres_aa": False},
        {"path": assets_root / "board" / "tile_rosette.png", "size": (64, 64), "full_bleed": True, "highres_aa": False},
        {"path": assets_root / "board" / "token_wall.png", "size": (64, 64), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "token_fake_rosette_player.png", "size": (64, 64), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "token_fake_rosette_enemy.png", "size": (64, 64), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "dice_0.png", "size": (32, 32), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "dice_1.png", "size": (32, 32), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "icon_seed.png", "size": (48, 48), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "fx_brewer_buff.png", "size": (48, 48), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "fx_brewer_debuff.png", "size": (48, 48), "full_bleed": False, "highres_aa": False},
        {"path": assets_root / "board" / "outline_hover.png", "size": (64, 64), "full_bleed": False, "highres_aa": False, "hollow_rect": (8, 8, 56, 56)},
    ])
    for mood in ("obsidian_temple", "royal_crimson"):
        for fname, sz, fb in (
            ("tile_normal.png", (64, 64), True),
            ("tile_rosette.png", (64, 64), True),
            ("token_wall.png", (64, 64), False),
            ("dice_0.png", (32, 32), False),
            ("dice_1.png", (32, 32), False),
        ):
            specs.append({
                "path": assets_root / "board" / "variants" / mood / fname,
                "size": sz, "full_bleed": fb, "highres_aa": False,
            })

    # 4. ui (7 standalone + 33 theme elements)
    specs.extend([
        {"path": assets_root / "ui" / "hud_frame.png", "size": (1920, 1080), "full_bleed": False, "highres_aa": True, "hollow_rect": (118, 117, 1802, 963)},
        {"path": assets_root / "ui" / "camp_bg.png", "size": (1920, 1080), "full_bleed": True, "highres_aa": True},
        {"path": assets_root / "ui" / "settlement_victory_bg.png", "size": (1920, 1080), "full_bleed": True, "highres_aa": True},
        {"path": assets_root / "ui" / "settlement_defeat_bg.png", "size": (1920, 1080), "full_bleed": True, "highres_aa": True},
        {"path": assets_root / "ui" / "banner_turn_player.png", "size": (512, 96), "full_bleed": False, "highres_aa": True},
        {"path": assets_root / "ui" / "banner_turn_enemy.png", "size": (512, 96), "full_bleed": False, "highres_aa": True},
        {"path": assets_root / "ui" / "portrait_frame.png", "size": (512, 640), "full_bleed": False, "highres_aa": True, "hollow_rect": (32, 32, 480, 608)},
    ])
    for theme in UI_THEMES:
        for elem, sz in UI_THEME_SPECS.items():
            specs.append({
                "path": assets_root / "ui" / "themes" / theme / f"{elem}.png",
                "size": sz,
                "full_bleed": elem in ("panel_9slice", "bar_bg", "bar_fill"),
                "highres_aa": True,
            })

    # 5. badges (18)
    for style in BADGE_STYLES:
        for c in CLASSES_9:
            specs.append({
                "path": assets_root / "badges" / style / f"badge_{c}.png",
                "size": (32, 32), "full_bleed": False, "highres_aa": False,
            })

    # 6. vfx (16)
    for style in VFX_STYLES:
        for ev in VFX_EVENTS:
            specs.append({
                "path": assets_root / "vfx" / style / f"vfx_{ev}.png",
                "size": (384, 64), "full_bleed": False, "highres_aa": False,
            })

    return specs


def _is_pixel_variant_item(category: str, item_id: str) -> bool:
    if category in ("pieces", "badges", "vfx"):
        return True
    if category == "board" and item_id != "board_bg":
        return True
    if category == "ui" and any(item_id.endswith(s) for s in ("star_filled", "star_empty", "icon_skull")):
        return True
    return False


def verify_all_variants_gate(
    variants_root: Path | None = None,
    assets_root: Path | None = None,
) -> dict[str, Any]:
    """Verify SPEC.md §9.1 automated asset integrity contract (111 canonical items, >=3 variants, structural delta, qa_asset, sync)."""
    vroot = Path(variants_root) if variants_root is not None else VARIANTS_ROOT
    aroot = Path(assets_root) if assets_root is not None else GAME_ASSETS

    variant_failures: list[dict[str, Any]] = []
    delta_failures: list[dict[str, Any]] = []
    asset_qa_failures: list[dict[str, Any]] = []
    variant_sync_failures: list[dict[str, Any]] = []

    total_canonical = sum(len(ids) for ids in CANONICAL_ITEMS.values())

    for category, item_ids in CANONICAL_ITEMS.items():
        for item_id in item_ids:
            item_dir = vroot / category / item_id
            if not item_dir.exists():
                variant_failures.append({"item": f"{category}/{item_id}", "reason": "missing_variant_dir"})
                continue
            ver_files = sorted(item_dir.glob("v*.png"), key=lambda p: _version_sort_key(p.stem))
            if len(ver_files) < 3:
                variant_failures.append({
                    "item": f"{category}/{item_id}",
                    "reason": f"fewer_than_3_versions:{len(ver_files)}",
                })
            for req_name in ("v1.png", "v2.png", "v3.png", "critique_log.md", "meta.json"):
                if not (item_dir / req_name).exists():
                    variant_failures.append({"item": f"{category}/{item_id}", "reason": f"missing:{req_name}"})

            is_pixel = _is_pixel_variant_item(category, item_id)
            min_thresh = 0.08 if is_pixel else 0.04
            for pa, pb in zip(ver_files, ver_files[1:]):
                d = compute_structural_delta(pa, pb)
                if d["is_trivial_color_shift"] or d["structural_delta"] < min_thresh:
                    delta_failures.append({
                        "item": f"{category}/{item_id}",
                        "pair": f"{pa.stem}->{pb.stem}",
                        "threshold": min_thresh,
                        **d,
                    })

    specs = _expected_game_asset_specs(aroot)
    for sp in specs:
        p: Path = sp["path"]
        if not p.exists():
            asset_qa_failures.append({"file": str(p), "reason": "missing_asset"})
            continue
        res = qa_asset(
            p,
            expected_size=sp["size"],
            full_bleed=sp["full_bleed"],
            highres_aa=sp["highres_aa"],
            hollow_rect=sp.get("hollow_rect"),
        )
        errs = list(res["fails"])
        if not sp["highres_aa"] and not sp["full_bleed"] and res["semi_transparent_px"] > 0:
            errs.append(f"semi_transparent_px:{res['semi_transparent_px']}")
        fill_range = sp.get("fill_range")
        if fill_range is not None:
            lo, hi = fill_range
            if not (lo <= res["fill_ratio"] <= hi):
                errs.append(f"fill_ratio_out_of_range:{res['fill_ratio']}_not_in_[{lo},{hi}]")
        if errs:
            asset_qa_failures.append({"file": res["file"], "errors": errs, "qa": res})

    # Verify _variants/pupils_right & pupils_left sync with pieces/player_*.png
    for cls in CLASSES_8:
        base_p = aroot / "pieces" / f"player_{cls}.png"
        right_p = aroot / "pieces" / "_variants" / "pupils_right" / f"player_{cls}.png"
        left_p = aroot / "pieces" / "_variants" / "pupils_left" / f"player_{cls}.png"
        if not (base_p.exists() and right_p.exists() and left_p.exists()):
            variant_sync_failures.append({"class": cls, "reason": "missing_base_or_variant"})
            continue
        base_arr = np.array(Image.open(base_p).convert("RGBA"))
        right_arr = np.array(Image.open(right_p).convert("RGBA"))
        left_arr = np.array(Image.open(left_p).convert("RGBA"))
        flipped_arr = np.array(Image.open(base_p).convert("RGBA").transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        if not np.array_equal(base_arr, right_arr):
            variant_sync_failures.append({"class": cls, "reason": "pupils_right_mismatch_base"})
        if not np.array_equal(flipped_arr, left_arr):
            variant_sync_failures.append({"class": cls, "reason": "pupils_left_not_mirror_of_base"})

    passed = not (variant_failures or delta_failures or asset_qa_failures or variant_sync_failures)
    return {
        "passed": passed,
        "total_canonical": total_canonical,
        "checked_game_assets": len(specs),
        "variant_failures_count": len(variant_failures),
        "delta_failures_count": len(delta_failures),
        "asset_qa_failures_count": len(asset_qa_failures),
        "variant_sync_failures_count": len(variant_sync_failures),
        "variant_failures": variant_failures,
        "delta_failures": delta_failures,
        "asset_qa_failures": asset_qa_failures,
        "variant_sync_failures": variant_sync_failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Uroblin Art Renderer & §9.1 Gate CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gate = sub.add_parser("gate", help="Run §9.1 verification gate")
    p_gate.add_argument("--out", type=Path, default=None)

    p_sheet = sub.add_parser("sheet", help="Build v1|v2|v3 comparison sheet for a category")
    p_sheet.add_argument("category", choices=list(CANONICAL_ITEMS.keys()))
    p_sheet.add_argument("--zoom", type=int, default=4)
    p_sheet.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "gate":
        res = verify_all_variants_gate()
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt, encoding="utf-8")
        print(txt)
        raise SystemExit(0 if res["passed"] else 1)
    elif args.cmd == "sheet":
        out = build_progression_sheet(args.category, CANONICAL_ITEMS[args.category], out_path=args.out, zoom=args.zoom)
        print(str(out))


if __name__ == "__main__":
    main()
