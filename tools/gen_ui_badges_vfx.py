#!/usr/bin/env python3
"""Batch D Generator (M5): High-craft Mesopotamian UI, Badges (32x32), and 6-frame VFX (384x64).

Phase 1 generates `v1` only into `art_src/variants/{ui,badges,vfx}/` and builds QA contact sheets
(`art_src/qa/ui_v1_contact.png`, `badges_v1_contact.png`, `vfx_v1_contact.png`, `batch_d_v1_qa.json`)
without touching `game/assets/`, `pieces/`, `board/`, or `tools/forge_variants.py`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from art_renderer import (
    ART_SRC,
    BADGE_STYLES,
    CANONICAL_ITEMS,
    CLASSES_9,
    GAME_ASSETS,
    ROOT,
    UI_THEMES,
    UI_THEME_SPECS,
    VARIANTS_ROOT,
    VFX_EVENTS,
    VFX_STYLES,
    archive_variant,
    build_progression_sheet,
    render_html_to_rgba,
)
from pixel_pipeline import (
    add_pixel_outline,
    cleanup_lone_pixels,
    compute_structural_delta,
    key_border_flood,
    qa_asset,
    quantize_no_dither,
)

QA_DIR = ART_SRC / "qa"
TMP_BUILD = ART_SRC / "variants" / "_build_tmp_d"

# ---------------------------------------------------------------------------
# Helpers: Premultiplied downscale (preserving fixed frame coordinates), palette snap
# ---------------------------------------------------------------------------

def fixed_canvas_pixelize(
    rgba: Image.Image,
    target_w: int,
    target_h: int,
    colors: int = 20,
    alpha_thresh: float = 0.42,
    outline_rgb: tuple[int, int, int] | None = (28, 18, 14),
    min_component: int = 2,
) -> Image.Image:
    """Downscale RGBA to (target_w, target_h) preserving exact spatial coordinates (no bbox recrop)."""
    c_arr = np.array(rgba.convert("RGBA"), dtype=np.float32)
    a = c_arr[:, :, 3:4] / 255.0
    premul = np.concatenate([c_arr[:, :, :3] * a, c_arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8), "RGBA")
    resized = premul_img.resize((target_w, target_h), Image.Resampling.BOX)
    r_arr = np.array(resized, dtype=np.float32)
    ra = r_arr[:, :, 3:4] / 255.0
    mask = ra[:, :, 0] >= alpha_thresh
    safe_a = np.where(ra > 1e-4, ra, 1.0)
    rgb = np.clip(r_arr[:, :, :3] / safe_a, 0, 255)
    out_arr = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    out_arr[mask, :3] = rgb[mask].astype(np.uint8)
    out_arr[mask, 3] = 255
    snapped = Image.fromarray(out_arr, "RGBA")
    snapped = quantize_no_dither(snapped, colors=colors)
    if min_component > 1:
        snapped = cleanup_lone_pixels(snapped, min_component=min_component)
    if outline_rgb is not None:
        snapped = add_pixel_outline(snapped, outline_rgb=outline_rgb)
    return snapped


def _img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _rosette_svg(cx: float, cy: float, r: float, gold_hi: str = "#FFE58F", gold_lo: str = "#B67C22", core: str = "#214A9A") -> str:
    petals = []
    for i in range(8):
        ang = i * 45
        petals.append(
            f'<g transform="translate({cx},{cy}) rotate({ang})">'
            f'<path d="M0,-{r*0.28:.2f} C{r*0.24:.2f},-{r*0.55:.2f} {r*0.18:.2f},-{r*0.92:.2f} 0,-{r:.2f} '
            f'C-{r*0.18:.2f},-{r*0.92:.2f} -{r*0.24:.2f},-{r*0.55:.2f} 0,-{r*0.28:.2f}Z" '
            f'fill="{gold_hi}" stroke="#3A220C" stroke-width="{max(1.0, r*0.06):.2f}"/>'
            f'<path d="M0,-{r*0.35:.2f} L0,-{r*0.82:.2f}" stroke="{gold_lo}" stroke-width="{max(0.8, r*0.04):.2f}"/>'
            f"</g>"
        )
    return (
        "".join(petals)
        + f'<circle cx="{cx}" cy="{cy}" r="{r*0.30:.2f}" fill="{core}" stroke="#FFE58F" stroke-width="{max(1.2, r*0.07):.2f}"/>'
        + f'<circle cx="{cx - r*0.08:.2f}" cy="{cy - r*0.08:.2f}" r="{r*0.09:.2f}" fill="#8ECAFF" opacity="0.85"/>'
    )


# ---------------------------------------------------------------------------
# 1. STANDALONE HIGH-RES UI ASSETS (7 items)
# ---------------------------------------------------------------------------

def build_hud_frame_v1(out_dir: Path) -> tuple[Path, Path]:
    """Upgrade art_src/concepts/ui/hud_frame.jpeg into crisp 32-bit RGBA with Puabi corner rosettes & clean hollow_rect."""
    src_jpeg = ART_SRC / "concepts" / "ui" / "hud_frame.jpeg"
    base_rgba = Image.open(src_jpeg).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)

    # Cleanly remove white interior around center viewport
    arr = np.array(base_rgba, dtype=np.float32)
    # Seed flood-fill from center (960, 540) on near-white interior pixels
    is_white = (arr[:, :, 0] > 218) & (arr[:, :, 1] > 215) & (arr[:, :, 2] > 210) & (
        np.max(arr[:, :, :3], axis=2) - np.min(arr[:, :, :3], axis=2) < 28
    )
    h, w = is_white.shape
    mask = np.zeros((h, w), dtype=bool)
    from collections import deque
    q: deque[tuple[int, int]] = deque([(540, 960)])
    mask[540, 960] = True
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and is_white[ny, nx]:
                mask[ny, nx] = True
                q.append((ny, nx))

    # Feather 2px rim around hollow cutout and strictly clear (118, 117, 1802, 963)
    arr[mask, 3] = 0.0
    # Despill subtle bright white fringe on 2px adjacent ring
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    adj1 = (~mask) & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
    arr[adj1, 3] = np.minimum(arr[adj1, 3], 180.0)
    arr[adj1, :3] *= 0.78

    base_clean = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    data_uri = _img_to_data_uri(base_clean)

    # Render crisp SVG overlay: Puabi rosettes at corners, lapis-gold bevel rim around (118,117,1802,963), top/bottom reliefs
    rosettes = (
        _rosette_svg(62, 62, 34)
        + _rosette_svg(1858, 62, 34)
        + _rosette_svg(62, 1018, 34)
        + _rosette_svg(1858, 1018, 34)
        + _rosette_svg(960, 44, 19, core="#D9443A")
        + _rosette_svg(960, 1036, 19, core="#D9443A")
    )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <linearGradient id="goldRim" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFE69A"/>
          <stop offset="45%" stop-color="#D7A13B"/>
          <stop offset="100%" stop-color="#7B5218"/>
        </linearGradient>
        <linearGradient id="lapisBar" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#2756A8"/>
          <stop offset="100%" stop-color="#132B5E"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1920" height="1080"/>
      <!-- Outer & inner crisp gold-lapis bevel framing strictly outside (118,117,1802,963) -->
      <rect x="6" y="6" width="1908" height="1068" fill="none" stroke="#22150B" stroke-width="6"/>
      <rect x="11" y="11" width="1898" height="1058" fill="none" stroke="url(#goldRim)" stroke-width="4"/>
      <rect x="113" y="112" width="1694" height="856" fill="none" stroke="#23160C" stroke-width="5"/>
      <rect x="115" y="114" width="1690" height="852" fill="none" stroke="url(#goldRim)" stroke-width="3"/>
      <!-- Stepped Mesopotamian lapis corner plaques strictly outside hollow_rect -->
      <path d="M16,16 L112,16 L112,112 L16,112 Z" fill="none" stroke="#FFE69A" stroke-width="2" opacity="0.6"/>
      <path d="M1808,16 L1904,16 L1904,112 L1808,112 Z" fill="none" stroke="#FFE69A" stroke-width="2" opacity="0.6"/>
      <path d="M16,968 L112,968 L112,1064 L16,1064 Z" fill="none" stroke="#FFE69A" stroke-width="2" opacity="0.6"/>
      <path d="M1808,968 L1904,968 L1904,1064 L1808,1064 Z" fill="none" stroke="#FFE69A" stroke-width="2" opacity="0.6"/>
      <!-- Top & bottom ziggurat center title medallions -->
      <polygon points="810,16 1110,16 1086,74 834,74" fill="url(#lapisBar)" stroke="url(#goldRim)" stroke-width="3.5"/>
      <polygon points="834,1006 1086,1006 1110,1064 810,1064" fill="url(#lapisBar)" stroke="url(#goldRim)" stroke-width="3.5"/>
      {rosettes}
    </svg>
    """
    concept_p = out_dir / "hud_frame_concept.png"
    out_p = out_dir / "hud_frame.png"
    render_html_to_rgba(html, 1920, 1080, concept_p, transparent=True)

    # Strictly enforce hollow_rect=(118, 117, 1802, 963) alpha == 0
    final_im = Image.open(concept_p).convert("RGBA")
    f_arr = np.array(final_im)
    f_arr[117:963, 118:1802, :] = 0
    Image.fromarray(f_arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_camp_bg_v1(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 Mesopotamian ziggurat war-camp twilight terrace backdrop."""
    # Procedural starfield + twilight gradient + architectural SVG
    stars = []
    rng = np.random.default_rng(101)
    for _ in range(95):
        sx = int(rng.integers(40, 1880))
        sy = int(rng.integers(25, 520))
        sr = float(rng.uniform(0.9, 2.3))
        op = float(rng.uniform(0.35, 0.92))
        stars.append(f'<circle cx="{sx}" cy="{sy}" r="{sr:.1f}" fill="#FFF1C4" opacity="{op:.2f}"/>')

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#0B1128"/>
          <stop offset="48%" stop-color="#19254A"/>
          <stop offset="82%" stop-color="#3A2C46"/>
          <stop offset="100%" stop-color="#1B131E"/>
        </linearGradient>
        <radialGradient id="moonGlow" cx="72%" cy="22%" r="28%">
          <stop offset="0%" stop-color="#F7DE98" stop-opacity="0.32"/>
          <stop offset="55%" stop-color="#6B7BC2" stop-opacity="0.10"/>
          <stop offset="100%" stop-color="#0B1128" stop-opacity="0"/>
        </radialGradient>
        <radialGradient id="torchL" cx="30%" cy="60%" r="24%">
          <stop offset="0%" stop-color="#FF9B38" stop-opacity="0.52"/>
          <stop offset="55%" stop-color="#D95322" stop-opacity="0.16"/>
          <stop offset="100%" stop-color="#120E18" stop-opacity="0"/>
        </radialGradient>
        <radialGradient id="torchR" cx="73%" cy="58%" r="24%">
          <stop offset="0%" stop-color="#FF9B38" stop-opacity="0.48"/>
          <stop offset="55%" stop-color="#D95322" stop-opacity="0.15"/>
          <stop offset="100%" stop-color="#120E18" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="zigStone" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#4A3B32"/>
          <stop offset="100%" stop-color="#1F181C"/>
        </linearGradient>
        <linearGradient id="terrace" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#332826"/>
          <stop offset="100%" stop-color="#151014"/>
        </linearGradient>
        <linearGradient id="scrimSide" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#0B0B12" stop-opacity="0.62"/>
          <stop offset="32%" stop-color="#0B0B12" stop-opacity="0.08"/>
          <stop offset="72%" stop-color="#0B0B12" stop-opacity="0.08"/>
          <stop offset="100%" stop-color="#0B0B12" stop-opacity="0.52"/>
        </linearGradient>
      </defs>

      <rect width="1920" height="1080" fill="url(#sky)"/>
      <rect width="1920" height="1080" fill="url(#moonGlow)"/>
      {"".join(stars)}

      <!-- Crescent Moon & Ishtar evening star -->
      <path d="M1370,150 A62,62 0 1,0 1445,235 A50,50 0 1,1 1370,150 Z" fill="#FBE5A4" opacity="0.92"/>
      {_rosette_svg(1270, 175, 16, gold_hi="#FFF0B8", gold_lo="#D7A13B", core="#FFE58F")}

      <!-- Distant Euphrates Valley Dunes & Silhouetted Ziggurat -->
      <path d="M0,700 Q340,635 720,685 T1460,655 T1920,690 L1920,1080 L0,1080 Z" fill="#211C2C"/>
      <!-- Stepped Ziggurat of Ur silhouette -->
      <g transform="translate(690,340)">
        <rect x="0" y="250" width="560" height="130" fill="url(#zigStone)" stroke="#624C3C" stroke-width="2"/>
        <rect x="65" y="175" width="430" height="80" fill="url(#zigStone)" stroke="#624C3C" stroke-width="2"/>
        <rect x="130" y="110" width="300" height="70" fill="url(#zigStone)" stroke="#624C3C" stroke-width="2"/>
        <rect x="200" y="52" width="160" height="62" fill="#2D293A" stroke="#C6943B" stroke-width="2"/>
        <!-- Ziggurat central stairway -->
        <polygon points="245,380 315,380 298,110 262,110" fill="#2C2324" stroke="#856546" stroke-width="2"/>
        <!-- Top sanctuary glow -->
        <rect x="258" y="72" width="44" height="40" rx="2" fill="#FFB24D" opacity="0.65"/>
      </g>

      <!-- War-Camp Tents & Goblin/Ur Banners -->
      <path d="M120,760 L250,620 L380,760 Z" fill="#2B2123" stroke="#7A5A3E" stroke-width="2"/>
      <path d="M1500,775 L1655,610 L1810,775 Z" fill="#262028" stroke="#6F5642" stroke-width="2"/>
      <!-- Left Emerald-Gold Banner Pole -->
      <line x1="470" y1="450" x2="470" y2="800" stroke="#A67C3A" stroke-width="6"/>
      <polygon points="473,460 555,480 542,610 514,580 473,625" fill="#1D6652" stroke="#D9A844" stroke-width="3"/>
      <!-- Right Crimson-Lapis Banner Pole -->
      <line x1="1450" y1="450" x2="1450" y2="800" stroke="#A67C3A" stroke-width="6"/>
      <polygon points="1447,460 1365,480 1378,610 1406,580 1447,625" fill="#8C2634" stroke="#D9A844" stroke-width="3"/>

      <!-- Foreground War-Camp Terrace & Parapet -->
      <rect x="0" y="775" width="1920" height="305" fill="url(#terrace)"/>
      <rect x="0" y="760" width="1920" height="28" fill="#46372E" stroke="#181214" stroke-width="3"/>
      <!-- Crenellations -->
      <g fill="#3E3028" stroke="#191315" stroke-width="2">
        <rect x="60" y="732" width="76" height="30"/><rect x="210" y="732" width="76" height="30"/>
        <rect x="1630" y="732" width="76" height="30"/><rect x="1780" y="732" width="76" height="30"/>
      </g>

      <!-- Twin Bronze Fire Braziers -->
      <g transform="translate(560,645)">
        <ellipse cx="0" cy="-18" rx="22" ry="38" fill="#FF9E38" opacity="0.85"/>
        <ellipse cx="0" cy="-12" rx="12" ry="22" fill="#FFF0A8"/>
        <polygon points="-32,0 32,0 20,24 -20,24" fill="#9C6B2F" stroke="#2D1B0B" stroke-width="2"/>
        <rect x="-8" y="24" width="16" height="92" fill="#5F4324" stroke="#2D1B0B" stroke-width="2"/>
      </g>
      <g transform="translate(1360,645)">
        <ellipse cx="0" cy="-18" rx="22" ry="38" fill="#FF9E38" opacity="0.85"/>
        <ellipse cx="0" cy="-12" rx="12" ry="22" fill="#FFF0A8"/>
        <polygon points="-32,0 32,0 20,24 -20,24" fill="#9C6B2F" stroke="#2D1B0B" stroke-width="2"/>
        <rect x="-8" y="24" width="16" height="92" fill="#5F4324" stroke="#2D1B0B" stroke-width="2"/>
      </g>

      <rect width="1920" height="1080" fill="url(#torchL)"/>
      <rect width="1920" height="1080" fill="url(#torchR)"/>
      <!-- Quiet darkened left/right composition for UI legibility -->
      <rect width="1920" height="1080" fill="url(#scrimSide)"/>
    </svg>
    """
    out_p = out_dir / "camp_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_settlement_victory_bg_v1(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 Sunlit royal Sumerian triumphal sanctuary SFW backdrop."""
    sunbeams = []
    for x0, x1, w in ((260, 740, 140), (620, 1140, 180), (980, 1520, 150), (1320, 1820, 120)):
        sunbeams.append(
            f'<polygon points="{x0},0 {x0+w},0 {x1+w*1.6},1080 {x1},1080" fill="#FFE79B" opacity="0.14"/>'
        )
    columns = []
    for cx in (150, 390, 1530, 1770):
        columns.append(f"""
        <g transform="translate({cx},0)">
          <rect x="-48" y="100" width="96" height="860" fill="url(#colGrad)" stroke="#6B4C26" stroke-width="3"/>
          <rect x="-60" y="75" width="120" height="36" fill="#D4A64A" stroke="#4D3313" stroke-width="3"/>
          <rect x="-64" y="945" width="128" height="45" fill="#B68536" stroke="#4D3313" stroke-width="3"/>
          <rect x="-48" y="210" width="96" height="38" fill="#1E4B94" stroke="#F6D574" stroke-width="2"/>
          <rect x="-48" y="780" width="96" height="38" fill="#1E4B94" stroke="#F6D574" stroke-width="2"/>
        </g>
        """)

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <linearGradient id="vSky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#224C98"/>
          <stop offset="38%" stop-color="#5B86BA"/>
          <stop offset="72%" stop-color="#E7BA6D"/>
          <stop offset="100%" stop-color="#8C5F34"/>
        </linearGradient>
        <linearGradient id="colGrad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#9A764A"/>
          <stop offset="35%" stop-color="#E7C88B"/>
          <stop offset="75%" stop-color="#C89F62"/>
          <stop offset="100%" stop-color="#765632"/>
        </linearGradient>
        <radialGradient id="sunHalo" cx="50%" cy="30%" r="48%">
          <stop offset="0%" stop-color="#FFF5C8" stop-opacity="0.72"/>
          <stop offset="50%" stop-color="#F7C259" stop-opacity="0.25"/>
          <stop offset="100%" stop-color="#F7C259" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="floorMarble" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#9C7A4D"/>
          <stop offset="100%" stop-color="#4B3724"/>
        </linearGradient>
      </defs>

      <rect width="1920" height="1080" fill="url(#vSky)"/>
      <rect width="1920" height="1080" fill="url(#sunHalo)"/>

      <!-- Grand Ishtar Lapis Triumphal Arch -->
      <path d="M510,920 L510,410 A450,410 0 0,1 1410,410 L1410,920 Z" fill="#183670" stroke="#F0C764" stroke-width="10"/>
      <path d="M570,920 L570,435 A390,355 0 0,1 1350,435 L1350,920 Z" fill="#D29D54" opacity="0.26" stroke="#FFE79B" stroke-width="4"/>

      <!-- Radiant Ur Solar Wheel Relief -->
      <g transform="translate(960,395)" opacity="0.9">
        <circle cx="0" cy="0" r="185" fill="none" stroke="#FFE38E" stroke-width="8"/>
        <circle cx="0" cy="0" r="142" fill="none" stroke="#D99B32" stroke-width="4"/>
        {_rosette_svg(0, 0, 155, gold_hi="#FFF1B2", gold_lo="#C78A28", core="#2052A6")}
      </g>

      <!-- Hanging Royal Ur Banners -->
      <polygon points="620,160 725,160 725,520 672,465 620,520" fill="#1A4B96" stroke="#F7D372" stroke-width="4"/>
      <polygon points="1195,160 1300,160 1300,520 1248,465 1195,520" fill="#1A4B96" stroke="#F7D372" stroke-width="4"/>

      {"".join(columns)}

      <!-- Sunlit Sanctuary Courtyard Floor -->
      <rect x="0" y="920" width="1920" height="160" fill="url(#floorMarble)"/>
      <line x1="0" y1="920" x2="1920" y2="920" stroke="#F2CA6B" stroke-width="5"/>

      {"".join(sunbeams)}
      <!-- Subtle readability vignette -->
      <rect width="1920" height="1080" fill="#140E08" opacity="0.16"/>
    </svg>
    """
    out_p = out_dir / "settlement_victory_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_settlement_defeat_bg_v1(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 Moody obsidian-ash temple ruin SFW backdrop."""
    embers = []
    rng = np.random.default_rng(404)
    for _ in range(70):
        ex = int(rng.integers(120, 1800))
        ey = int(rng.integers(160, 960))
        er = float(rng.uniform(1.2, 3.0))
        col = "#D45A3A" if rng.random() < 0.35 else "#7D859C"
        embers.append(f'<circle cx="{ex}" cy="{ey}" r="{er:.1f}" fill="{col}" opacity="0.52"/>')

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <linearGradient id="dSky" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#0B0D14"/>
          <stop offset="52%" stop-color="#191D2B"/>
          <stop offset="100%" stop-color="#111015"/>
        </linearGradient>
        <linearGradient id="ruinCol" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#1C1D26"/>
          <stop offset="55%" stop-color="#333645"/>
          <stop offset="100%" stop-color="#15161E"/>
        </linearGradient>
        <linearGradient id="mist" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#53607E" stop-opacity="0"/>
          <stop offset="65%" stop-color="#48536D" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="#171A24" stop-opacity="0.72"/>
        </linearGradient>
      </defs>

      <rect width="1920" height="1080" fill="url(#dSky)"/>

      <!-- Shattered Ziggurat Ruin Silhouette -->
      <path d="M540,900 L540,560 L660,560 L660,420 L780,420 L835,340 L920,390 L1020,295 L1120,375 L1190,460 L1320,460 L1320,610 L1410,610 L1410,900 Z"
            fill="#1D1E28" stroke="#3A3F52" stroke-width="3"/>
      <!-- Cracked Sun Relief Stone -->
      <circle cx="960" cy="495" r="135" fill="none" stroke="#4D5368" stroke-width="6" stroke-dasharray="55 18 90 12"/>
      <path d="M905,365 L955,485 L930,545 L995,625" fill="none" stroke="#0C0D12" stroke-width="8"/>

      <!-- Broken Pillars Left & Right -->
      <polygon points="110,940 110,160 225,235 225,940" fill="url(#ruinCol)" stroke="#0B0C10" stroke-width="4"/>
      <polygon points="340,940 340,420 440,360 440,940" fill="url(#ruinCol)" stroke="#0B0C10" stroke-width="4"/>
      <polygon points="1480,940 1480,320 1580,395 1580,940" fill="url(#ruinCol)" stroke="#0B0C10" stroke-width="4"/>
      <polygon points="1695,940 1695,180 1810,120 1810,940" fill="url(#ruinCol)" stroke="#0B0C10" stroke-width="4"/>

      <!-- Extinguished Smoking Braziers -->
      <g transform="translate(565,785)">
        <polygon points="-38,0 38,0 24,26 -24,26" fill="#2A2B34" stroke="#0C0D12" stroke-width="3"/>
        <rect x="-10" y="26" width="20" height="90" fill="#1F2028"/>
        <path d="M-8,-6 Q-24,-55 6,-100 Q24,-140 -4,-185" fill="none" stroke="#6E768F" stroke-width="14" opacity="0.24" stroke-linecap="round"/>
      </g>
      <g transform="translate(1355,785)">
        <polygon points="-38,0 38,0 24,26 -24,26" fill="#2A2B34" stroke="#0C0D12" stroke-width="3"/>
        <rect x="-10" y="26" width="20" height="90" fill="#1F2028"/>
        <path d="M6,-6 Q28,-58 -6,-108 Q-20,-150 10,-195" fill="none" stroke="#6E768F" stroke-width="14" opacity="0.24" stroke-linecap="round"/>
      </g>

      <!-- Cracked Obsidian-Ash Temple Floor -->
      <rect x="0" y="900" width="1920" height="180" fill="#14151C"/>
      <path d="M220,960 L480,995 L690,945 M1180,955 L1420,1010 L1690,965" fill="none" stroke="#08080C" stroke-width="4"/>

      <rect width="1920" height="1080" fill="url(#mist)"/>
      {"".join(embers)}
    </svg>
    """
    out_p = out_dir / "settlement_defeat_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_turn_banner_v1(out_dir: Path, is_player: bool) -> tuple[Path, Path]:
    """512x96 transparent RGBA winged Mesopotamian turn banner (no embedded text)."""
    name = "banner_turn_player" if is_player else "banner_turn_enemy"
    if is_player:
        wing_a, wing_b = "#1E6F56", "#0F3D31"
        body_a, body_b = "#183B32", "#0E221D"
        gem_col = "#3CE09B"
        rim_hi, rim_lo = "#FCE18D", "#9B6D23"
    else:
        wing_a, wing_b = "#8F2234", "#471122"
        body_a, body_b = "#222E64", "#121836"
        gem_col = "#FF5D6C"
        rim_hi, rim_lo = "#FFE394", "#A47222"

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="96" viewBox="0 0 512 96">
      <defs>
        <linearGradient id="wingG" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{wing_a}"/>
          <stop offset="100%" stop-color="{wing_b}"/>
        </linearGradient>
        <linearGradient id="bodyG" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{body_a}"/>
          <stop offset="100%" stop-color="{body_b}"/>
        </linearGradient>
        <linearGradient id="goldG" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{rim_hi}"/>
          <stop offset="100%" stop-color="{rim_lo}"/>
        </linearGradient>
      </defs>

      <!-- Left & Right Stylized Assyrian Feathered Wings -->
      <path d="M128,24 L18,14 L46,36 L26,44 L58,56 L38,65 L96,74 L132,70 Z"
            fill="url(#wingG)" stroke="#24160A" stroke-width="2.5"/>
      <path d="M28,20 L118,32 M40,42 L116,47 M54,60 L118,62" stroke="{rim_hi}" stroke-width="1.6" opacity="0.82"/>

      <path d="M384,24 L494,14 L466,36 L486,44 L454,56 L474,65 L416,74 L380,70 Z"
            fill="url(#wingG)" stroke="#24160A" stroke-width="2.5"/>
      <path d="M484,20 L394,32 M472,42 L396,47 M458,60 L394,62" stroke="{rim_hi}" stroke-width="1.6" opacity="0.82"/>

      <!-- Central Stepped Ziggurat Heraldic Plaque -->
      <polygon points="116,22 396,22 414,48 396,74 116,74 98,48"
               fill="url(#goldG)" stroke="#201309" stroke-width="3"/>
      <polygon points="122,28 390,28 405,48 390,68 122,68 107,48"
               fill="url(#bodyG)" stroke="#201309" stroke-width="2"/>
      <polygon points="128,33 384,33 396,48 384,63 128,63 116,48"
               fill="none" stroke="{rim_hi}" stroke-width="1.2" opacity="0.65"/>

      <!-- Corner Gems + Top Crest Medallion -->
      <circle cx="122" cy="48" r="5.5" fill="{gem_col}" stroke="#FFE8A3" stroke-width="1.8"/>
      <circle cx="390" cy="48" r="5.5" fill="{gem_col}" stroke="#FFE8A3" stroke-width="1.8"/>
      <polygon points="236,12 276,12 288,24 224,24" fill="url(#goldG)" stroke="#201309" stroke-width="2"/>
      {_rosette_svg(256, 17, 11, gold_hi=rim_hi, gold_lo=rim_lo, core=gem_col)}
    </svg>
    """
    out_p = out_dir / f"{name}.png"
    render_html_to_rgba(html, 512, 96, out_p, transparent=True)
    return out_p, out_p


def build_portrait_frame_v1(out_dir: Path) -> tuple[Path, Path]:
    """512x640 transparent RGBA stepped gold-lapis portrait frame with hollow_rect=(32,32,480,608) == alpha 0."""
    rosettes = (
        _rosette_svg(17, 17, 13)
        + _rosette_svg(495, 17, 13)
        + _rosette_svg(17, 623, 13)
        + _rosette_svg(495, 623, 13)
        + _rosette_svg(256, 16, 11, core="#D9443A")
        + _rosette_svg(256, 624, 11, core="#D9443A")
    )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="640" viewBox="0 0 512 640">
      <defs>
        <linearGradient id="pGold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFE69B"/>
          <stop offset="50%" stop-color="#D7A13B"/>
          <stop offset="100%" stop-color="#7B5117"/>
        </linearGradient>
        <linearGradient id="pLapis" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#2858AD"/>
          <stop offset="100%" stop-color="#132A5C"/>
        </linearGradient>
        <mask id="cutWindow">
          <rect width="512" height="640" fill="white"/>
          <rect x="32" y="32" width="448" height="576" fill="black"/>
        </mask>
      </defs>

      <g mask="url(#cutWindow)">
        <!-- Outer bronze/obsidian rim -->
        <rect x="2" y="2" width="508" height="636" rx="6" fill="#21140A"/>
        <rect x="5" y="5" width="502" height="630" rx="5" fill="url(#pGold)"/>
        <rect x="10" y="10" width="492" height="620" rx="4" fill="url(#pLapis)" stroke="#24150A" stroke-width="2"/>
        <!-- Inner stepped gold trim strictly outside x=[32..480], y=[32..608] -->
        <rect x="24" y="24" width="464" height="592" fill="none" stroke="url(#pGold)" stroke-width="7"/>
        <rect x="28" y="28" width="456" height="584" fill="none" stroke="#22150A" stroke-width="3"/>
        <!-- Decorative lapis-gold studs along side rails -->
        <rect x="12" y="160" width="10" height="320" fill="#D7A13B" opacity="0.55"/>
        <rect x="490" y="160" width="10" height="320" fill="#D7A13B" opacity="0.55"/>
        <rect x="130" y="12" width="252" height="10" fill="#D7A13B" opacity="0.55"/>
        <rect x="130" y="618" width="252" height="10" fill="#D7A13B" opacity="0.55"/>
      </g>
      {rosettes}
    </svg>
    """
    concept_p = out_dir / "portrait_frame_concept.png"
    out_p = out_dir / "portrait_frame.png"
    render_html_to_rgba(html, 512, 640, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[32:608, 32:480, :] = 0
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 2. UI THEME ELEMENTS (3 themes x 11 elements = 33 items)
# ---------------------------------------------------------------------------

THEME_CSS_PALETTES: dict[str, dict[str, str]] = {
    "lapis_gold": {
        "bg0": "#1A2548",
        "bg1": "#0E142C",
        "bevel_hi": "#FFE694",
        "bevel_mid": "#C99636",
        "bevel_lo": "#6E4D17",
        "outline": "#1C120A",
        "gem": "#3D98F0",
        "gem_hi": "#A8DCFF",
        "bar_a": "#399CEB",
        "bar_b": "#B8303B",
        "bar_c": "#F7C85B",
        "skull_bone": "#EFE4CD",
        "skull_eye": "#CE3340",
    },
    "obsidian_crimson": {
        "bg0": "#1D151B",
        "bg1": "#0F0A0F",
        "bevel_hi": "#F4BE67",
        "bevel_mid": "#A82A38",
        "bevel_lo": "#54141D",
        "outline": "#0E090C",
        "gem": "#E03A4B",
        "gem_hi": "#FFD580",
        "bar_a": "#EB525E",
        "bar_b": "#F7B554",
        "bar_c": "#FFE08B",
        "skull_bone": "#E8DCD4",
        "skull_eye": "#FF4757",
    },
    "sandstone_bronze": {
        "bg0": "#413327",
        "bg1": "#291F18",
        "bevel_hi": "#F0CA86",
        "bevel_mid": "#B47F45",
        "bevel_lo": "#694822",
        "outline": "#1B130D",
        "gem": "#4AA0B8",
        "gem_hi": "#9BE2F2",
        "bar_a": "#5CBBD4",
        "bar_b": "#B83F37",
        "bar_c": "#F4C97A",
        "skull_bone": "#EFE1C4",
        "skull_eye": "#C43B33",
    },
}


def _theme_panel_svg(w: int, h: int, p: dict[str, str], state: str, uid: str) -> str:
    bg0, bg1 = p["bg0"], p["bg1"]
    hi, mid, lo = p["bevel_hi"], p["bevel_mid"], p["bevel_lo"]
    gem, gem_hi = p["gem"], p["gem_hi"]
    out = p["outline"]
    inset_shadow = ""
    meander = ""
    m = 0 if (w == 96 and h == 96) else 3

    if state == "hover":
        bg0 = "#2B3C6E" if uid.startswith("lapis") else ("#31212B" if uid.startswith("obs") else "#5A4737")
        gem = gem_hi
        hi = "#FFF4C4"
    elif state == "pressed":
        bg0, bg1 = bg1, "#08090E"
        hi, lo = lo, mid
        inset_shadow = f'<rect x="6" y="6" width="{w-12}" height="7" fill="#000000" opacity="0.45"/>'
    elif state == "disabled":
        bg0, bg1 = "#2B2D36", "#1E2027"
        hi, mid, lo = "#7F838F", "#575B66", "#353842"
        gem = "#646872"
    elif state == "tray":
        bg0, bg1 = "#0C0F1A", "#05070C"
        hi, lo = lo, hi
        inset_shadow = (
            f'<rect x="8" y="8" width="{w-16}" height="{h-16}" rx="4" fill="none" stroke="#000000" stroke-width="5" opacity="0.62"/>'
            f'<circle cx="{w//3}" cy="{h//2}" r="18" fill="#FFFFFF" opacity="0.03"/>'
            f'<circle cx="{(2*w)//3}" cy="{h//2}" r="18" fill="#FFFFFF" opacity="0.03"/>'
        )

    if w >= 88 and h >= 88:
        meander = (
            f'<rect x="10" y="10" width="{w-20}" height="{h-20}" fill="none" stroke="{mid}" stroke-width="1" opacity="0.4"/>'
            f'<path d="M14,14 L22,14 L22,18 L18,18 M{w-14},14 L{w-22},14 L{w-22},18 L{w-18},18 '
            f'M14,{h-14} L22,{h-14} L22,{h-18} L18,{h-18} M{w-14},{h-14} L{w-22},{h-14} L{w-22},{h-18} L{w-18},{h-18}" '
            f'fill="none" stroke="{hi}" stroke-width="1.4" opacity="0.65"/>'
        )

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
      <defs>
        <linearGradient id="bg_{uid}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{bg0}"/>
          <stop offset="100%" stop-color="{bg1}"/>
        </linearGradient>
        <linearGradient id="rim_{uid}" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{hi}"/>
          <stop offset="55%" stop-color="{mid}"/>
          <stop offset="100%" stop-color="{lo}"/>
        </linearGradient>
      </defs>
      <polygon points="{4+m},{1+m} {w-4-m},{1+m} {w-1-m},{4+m} {w-1-m},{h-4-m} {w-4-m},{h-1-m} {4+m},{h-1-m} {1+m},{h-4-m} {1+m},{4+m}"
               fill="url(#rim_{uid})" stroke="{out}" stroke-width="2"/>
      <rect x="{4+m}" y="{4+m}" width="{w-8-2*m}" height="{h-8-2*m}" rx="2" fill="url(#bg_{uid})" stroke="{out}" stroke-width="1.5"/>
      <line x1="{5+m}" y1="{3+m}" x2="{w-5-m}" y2="{3+m}" stroke="{hi}" stroke-width="1.2" opacity="0.85"/>
      <line x1="{5+m}" y1="{h-3-m}" x2="{w-5-m}" y2="{h-3-m}" stroke="{lo}" stroke-width="1.2" opacity="0.85"/>
      {inset_shadow}
      {meander}
      <!-- Corner Cabochon Gems -->
      <circle cx="{6+m}" cy="{6+m}" r="2.2" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <circle cx="{w-6-m}" cy="{6+m}" r="2.2" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <circle cx="{6+m}" cy="{h-6-m}" r="2.2" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <circle cx="{w-6-m}" cy="{h-6-m}" r="2.2" fill="{gem}" stroke="{out}" stroke-width="1"/>
    </svg>
    """


def _theme_bar_svg(w: int, h: int, p: dict[str, str], is_fill: bool, uid: str) -> str:
    if not is_fill:
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
          <rect x="1" y="1" width="{w-2}" height="{h-2}" rx="3" fill="{p['bevel_mid']}" stroke="{p['outline']}" stroke-width="2"/>
          <rect x="3" y="3" width="{w-6}" height="{h-6}" rx="2" fill="{p['bg1']}" stroke="{p['outline']}" stroke-width="1"/>
          <line x1="{w//3}" y1="2" x2="{w//3}" y2="{h-2}" stroke="{p['bevel_hi']}" stroke-width="2"/>
          <line x1="{(2*w)//3}" y1="2" x2="{(2*w)//3}" y2="{h-2}" stroke="{p['bevel_hi']}" stroke-width="2"/>
        </svg>
        """
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
      <defs>
        <linearGradient id="bf_{uid}" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="{p['bar_a']}"/>
          <stop offset="55%" stop-color="{p['bar_b']}"/>
          <stop offset="100%" stop-color="{p['bar_c']}"/>
        </linearGradient>
      </defs>
      <rect x="2" y="3" width="{w-4}" height="{h-6}" rx="2" fill="url(#bf_{uid})"/>
      <rect x="2" y="3" width="{w-4}" height="{(h-6)//2}" rx="1" fill="#FFFFFF" opacity="0.28"/>
      <line x1="{w//3}" y1="3" x2="{w//3}" y2="{h-3}" stroke="#FFF4C2" stroke-width="1.2" opacity="0.6"/>
      <line x1="{(2*w)//3}" y1="3" x2="{(2*w)//3}" y2="{h-3}" stroke="#FFF4C2" stroke-width="1.2" opacity="0.6"/>
    </svg>
    """


def _theme_star_svg(size: int, filled: bool, p: dict[str, str]) -> str:
    cx = cy = size / 2.0
    pts = []
    for i in range(16):
        ang = i * math.pi / 8.0 - math.pi / 2.0
        r = (size * 0.44) if (i % 2 == 0) else (size * 0.18)
        pts.append(f"{cx + math.cos(ang)*r:.2f},{cy + math.sin(ang)*r:.2f}")
    poly = " ".join(pts)
    if filled:
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">
          <polygon points="{poly}" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="1.8"/>
          <circle cx="{cx}" cy="{cy}" r="{size*0.14}" fill="{p['gem_hi']}" stroke="{p['bevel_lo']}" stroke-width="1.2"/>
        </svg>
        """
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">
      <polygon points="{poly}" fill="#3D3C47" stroke="{p['bevel_mid']}" stroke-width="1.5" opacity="0.92"/>
      <circle cx="{cx}" cy="{cy}" r="{size*0.12}" fill="#23222B" stroke="{p['bevel_lo']}" stroke-width="1"/>
    </svg>
    """


def _theme_skull_svg(size: int, p: dict[str, str]) -> str:
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 32 32">
      <path d="M6,14 C6,7 10,4 16,4 C22,4 26,7 26,14 C26,18 24,20 22,21 L22,27 L10,27 L10,21 C8,20 6,18 6,14 Z"
            fill="{p['skull_bone']}" stroke="{p['outline']}" stroke-width="2"/>
      <path d="M8,16 C11,19 21,19 24,16" fill="none" stroke="#B7A48D" stroke-width="1.4"/>
      <circle cx="11.5" cy="13.5" r="2.8" fill="{p['skull_eye']}" stroke="{p['outline']}" stroke-width="1"/>
      <circle cx="20.5" cy="13.5" r="2.8" fill="{p['skull_eye']}" stroke="{p['outline']}" stroke-width="1"/>
      <polygon points="16,16 14.3,19.5 17.7,19.5" fill="{p['outline']}"/>
      <line x1="13" y1="22" x2="13" y2="26.5" stroke="{p['outline']}" stroke-width="1.4"/>
      <line x1="16" y1="22" x2="16" y2="26.5" stroke="{p['outline']}" stroke-width="1.4"/>
      <line x1="19" y1="22" x2="19" y2="26.5" stroke="{p['outline']}" stroke-width="1.4"/>
    </svg>
    """


def build_ui_themes_v1(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 33 theme elements via batched transparent Chrome sheets (1 sheet per theme = 3 Chrome calls)."""
    results: list[tuple[str, Path, Path]] = []
    for tname in UI_THEMES:
        p = THEME_CSS_PALETTES[tname]
        # Pack 11 elements into cleanly separated non-overlapping boxes on a 640x320 sheet
        layout: list[tuple[str, int, int, int, int, str]] = [
            ("panel_9slice", 0, 0, 96, 96, _theme_panel_svg(96, 96, p, "normal", f"{tname}_p9")),
            ("btn_normal", 110, 0, 192, 48, _theme_panel_svg(192, 48, p, "normal", f"{tname}_bn")),
            ("btn_hover", 316, 0, 192, 48, _theme_panel_svg(192, 48, p, "hover", f"{tname}_bh")),
            ("btn_pressed", 110, 60, 192, 48, _theme_panel_svg(192, 48, p, "pressed", f"{tname}_bp")),
            ("btn_disabled", 316, 60, 192, 48, _theme_panel_svg(192, 48, p, "disabled", f"{tname}_bd")),
            ("dice_tray", 0, 120, 256, 72, _theme_panel_svg(256, 72, p, "tray", f"{tname}_dt")),
            ("bar_bg", 270, 120, 192, 24, _theme_bar_svg(192, 24, p, False, f"{tname}_bb")),
            ("bar_fill", 270, 156, 192, 24, _theme_bar_svg(192, 24, p, True, f"{tname}_bf")),
            ("star_filled", 0, 210, 32, 32, _theme_star_svg(32, True, p)),
            ("star_empty", 48, 210, 32, 32, _theme_star_svg(32, False, p)),
            ("icon_skull", 96, 210, 32, 32, _theme_skull_svg(32, p)),
        ]
        blocks = [
            f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;">{svg}</div>'
            for _, x, y, w, h, svg in layout
        ]
        html = f'<div style="position:relative;width:540px;height:260px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_theme_sheet_{tname}.png"
        render_html_to_rgba(html, 540, 260, sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for elem, x, y, w, h, _ in layout:
            crop = sheet_im.crop((x, y, x + w, y + h))
            # Make panel_9slice, bar_bg, bar_fill meet full_bleed >=95% expectations cleanly while keeping corners crisp
            item_id = f"{tname}_{elem}"
            ep = out_dir / f"{item_id}.png"
            crop.save(ep, optimize=True)
            results.append((item_id, ep, ep))
    return results


# ---------------------------------------------------------------------------
# 3. BADGES (18 items, 32x32 binary-alpha pixel art)
# ---------------------------------------------------------------------------

def _badge_highres_svg(cls: str, st: dict[str, tuple[int, int, int, int]]) -> str:
    def hex_c(rgba: tuple[int, int, int, int]) -> str:
        return f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}"

    rim = hex_c(st["rim"])
    rim_lo = hex_c(st["rim_lo"])
    bg = hex_c(st["bg"])
    fg = hex_c(st["fg"])
    acc = hex_c(st["acc"])
    out = hex_c(st["out"])

    if cls == "unclassed":
        emblem = (
            f'<ellipse cx="128" cy="146" rx="46" ry="52" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="104" y="72" width="48" height="30" rx="4" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="92" y="64" width="72" height="16" rx="6" fill="{acc}" stroke="{out}" stroke-width="8"/>'
            f'<path d="M98,136 Q128,150 158,136" fill="none" stroke="{acc}" stroke-width="10"/>'
        )
    elif cls == "mason":
        emblem = (
            f'<rect x="64" y="160" width="128" height="34" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="84" y="130" width="88" height="32" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="104" y="102" width="48" height="30" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            # Diagonal chisel crossing top-right
            f'<g transform="translate(132,96) rotate(-32)">'
            f'<rect x="-48" y="-12" width="96" height="24" rx="4" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="48,-12 72,0 48,12" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'</g>'
        )
    elif cls == "brewer":
        emblem = (
            f'<circle cx="78" cy="134" r="22" fill="none" stroke="{fg}" stroke-width="14"/>'
            f'<circle cx="178" cy="134" r="22" fill="none" stroke="{fg}" stroke-width="14"/>'
            f'<ellipse cx="128" cy="148" rx="46" ry="50" fill="{acc}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="104" y="80" width="48" height="28" fill="{acc}" stroke="{out}" stroke-width="10"/>'
            f'<ellipse cx="128" cy="76" rx="34" ry="16" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'<line x1="138" y1="74" x2="182" y2="48" stroke="{fg}" stroke-width="11" stroke-linecap="round"/>'
        )
    elif cls == "diviner":
        pts = []
        for i in range(16):
            ang = i * math.pi / 8.0 - math.pi / 2.0
            r = 76 if i % 2 == 0 else 32
            pts.append(f"{128 + math.cos(ang)*r:.1f},{128 + math.sin(ang)*r:.1f}")
        emblem = (
            f'<polygon points="{" ".join(pts)}" fill="{fg}" stroke="{out}" stroke-width="6"/>'
            f'<circle cx="128" cy="128" r="22" fill="{acc}" stroke="{out}" stroke-width="6"/>'
        )
    elif cls == "priest":
        petals = []
        for i in range(5):
            ang = i * 2 * math.pi / 5.0 - math.pi / 2.0
            px = 128 + math.cos(ang) * 40
            py = 128 + math.sin(ang) * 40
            petals.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="32" fill="{acc}" stroke="{out}" stroke-width="10"/>')
        emblem = "".join(petals) + f'<circle cx="128" cy="128" r="22" fill="{fg}" stroke="{out}" stroke-width="9"/>'
    elif cls == "warrior":
        emblem = (
            f'<path d="M98,62 Q162,128 98,194" fill="none" stroke="{fg}" stroke-width="18" stroke-linecap="round"/>'
            f'<line x1="98" y1="66" x2="98" y2="190" stroke="{rim_lo}" stroke-width="7"/>'
            f'<line x1="66" y1="128" x2="188" y2="128" stroke="{acc}" stroke-width="14"/>'
            f'<polygon points="200,128 164,104 164,152" fill="{fg}" stroke="{out}" stroke-width="8"/>'
        )
    elif cls == "farmer":
        emblem = (
            f'<path d="M84,152 C70,104 94,64 148,60 C180,58 196,80 184,96 C158,84 124,90 112,118 C106,134 108,148 112,158 Z" '
            f'fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="86" y="150" width="32" height="50" rx="6" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<ellipse cx="168" cy="160" rx="22" ry="30" transform="rotate(-18 168 160)" fill="{fg}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "scribe":
        emblem = (
            f'<rect x="74" y="64" width="92" height="124" rx="8" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<line x1="92" y1="96" x2="148" y2="96" stroke="{bg}" stroke-width="9"/>'
            f'<line x1="92" y1="126" x2="148" y2="126" stroke="{bg}" stroke-width="9"/>'
            f'<line x1="92" y1="156" x2="136" y2="156" stroke="{bg}" stroke-width="9"/>'
            f'<line x1="128" y1="184" x2="196" y2="82" stroke="{acc}" stroke-width="16" stroke-linecap="round"/>'
        )
    else:  # king
        emblem = (
            f'<rect x="70" y="148" width="116" height="42" rx="4" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<polygon points="72,148 56,82 100,122 128,62 156,122 200,82 184,148" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<circle cx="128" cy="126" r="20" fill="{acc}" stroke="{out}" stroke-width="8"/>'
        )

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      <polygon points="80,20 176,20 236,80 236,176 176,236 80,236 20,176 20,80"
               fill="{rim}" stroke="{out}" stroke-width="10"/>
      <polygon points="88,40 168,40 216,88 216,168 168,216 88,216 40,168 40,88"
               fill="{bg}" stroke="{rim_lo}" stroke-width="9"/>
      {emblem}
    </svg>
    """


BADGE_PALETTES: dict[str, dict[str, tuple[int, int, int, int]]] = {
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


def build_badges_v1(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 18 octagonal badges (256x256 concept -> 32x32 crisp binary-alpha pixel art)."""
    results: list[tuple[str, Path, Path]] = []
    for sname in BADGE_STYLES:
        st = BADGE_PALETTES[sname]
        # Render 9 badges on 1 transparent Chrome sheet (9 * 256 = 2304 x 256)
        blocks = [
            f'<div style="position:absolute;left:{idx*256}px;top:0;width:256px;height:256px;">'
            f'{_badge_highres_svg(cls, st)}</div>'
            for idx, cls in enumerate(CLASSES_9)
        ]
        html = f'<div style="position:relative;width:{256*9}px;height:256px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_badge_sheet_{sname}.png"
        render_html_to_rgba(html, 256 * 9, 256, sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for idx, cls in enumerate(CLASSES_9):
            item_id = f"{sname}_badge_{cls}"
            concept_p = out_dir / f"{item_id}_concept.png"
            out_p = out_dir / f"{item_id}.png"
            crop = sheet_im.crop((idx * 256, 0, (idx + 1) * 256, 256))
            crop.save(concept_p, optimize=True)
            px_im = fixed_canvas_pixelize(
                crop, 32, 32, colors=16, alpha_thresh=0.45, outline_rgb=st["out"][:3], min_component=1
            )
            # Ensure crisp 1px outer margin cleanly without losing medallion border
            px_im.save(out_p, optimize=True)
            results.append((item_id, out_p, concept_p))
    return results


# ---------------------------------------------------------------------------
# 4. VFX 6-FRAME STRIPS (16 items, 384x64 = 6 frames x 64x64, binary-alpha)
# ---------------------------------------------------------------------------

VFX_CSS_PALETTES = {
    "royal_gold": {
        "pri": "#FCD860",
        "sec": "#DA842A",
        "core": "#FFFAE0",
        "stone": "#B6A080",
        "stone_lo": "#62503E",
        "acc": "#4898E8",
        "out": "#22160E",
    },
    "dark_cursed": {
        "pri": "#D63A5C",
        "sec": "#842EA8",
        "core": "#FFDAE8",
        "stone": "#766C7C",
        "stone_lo": "#362E3E",
        "acc": "#58DE98",
        "out": "#120A16",
    },
}


def _vfx_frame_svg(event: str, f: int, p: dict[str, str]) -> str:
    """256x256 SVG for frame f in 0..5 (kept safely within [16..240] for crisp 64x64 pixelization)."""
    t = f / 5.0
    cx, cy = 128.0, 128.0
    pri, sec, core, stone, stone_lo, acc, out = (
        p["pri"], p["sec"], p["core"], p["stone"], p["stone_lo"], p["acc"], p["out"]
    )
    body = ""

    if event == "wall_place":
        h = 36 + 132 * min(1.0, t * 1.35)
        top = 224 - h
        body += (
            f'<rect x="76" y="{top:.1f}" width="104" height="{h:.1f}" fill="{stone}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="92" y="{max(22, top-16):.1f}" width="72" height="24" fill="{stone}" stroke="{out}" stroke-width="8"/>'
            f'<rect x="86" y="{top+18:.1f}" width="84" height="20" fill="{pri}"/>'
        )
        # Ground shockwave + staggered dust puffs dissipating on f==5
        if f < 5:
            rw = 48 + f * 18
            body += f'<ellipse cx="128" cy="224" rx="{rw}" ry="14" fill="none" stroke="{pri}" stroke-width="7"/>'
            for dx, dy in ((-68, 0), (-42, -16), (42, -12), (68, 4)):
                r = max(6, (6 - f) * 5.2)
                py = 212 - f * 12 + dy
                body += f'<circle cx="{128+dx}" cy="{py}" r="{r:.1f}" fill="{core if dx<0 else stone}" stroke="{stone_lo}" stroke-width="5"/>'

    elif event == "wall_break":
        if f <= 1:
            r = 38 + f * 22
            body += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{core}" stroke="{pri}" stroke-width="10"/>'
        elif f == 2:
            body += (
                f'<circle cx="{cx}" cy="{cy}" r="74" fill="none" stroke="{pri}" stroke-width="16"/>'
                f'<circle cx="{cx}" cy="{cy}" r="42" fill="none" stroke="{core}" stroke-width="10"/>'
            )
        spread = 24 + 82 * t
        sz = max(10, 34 * (1.0 - t * 0.55))
        for deg in range(0, 360, 45):
            ang = math.radians(deg + f * 14)
            px = cx + math.cos(ang) * spread
            py = cy + math.sin(ang) * spread
            fill = pri if (f >= 3 and deg % 90 == 0) else stone
            body += (
                f'<rect x="{px-sz/2:.1f}" y="{py-sz/2:.1f}" width="{sz:.1f}" height="{sz:.1f}" '
                f'transform="rotate({deg+f*20} {px:.1f} {py:.1f})" fill="{fill}" stroke="{out}" stroke-width="6"/>'
            )

    elif event == "snipe_arrow":
        x_head = 56 + 114 * t
        tail = max(24, x_head - 88)
        body += (
            f'<line x1="{tail:.1f}" y1="{cy}" x2="{x_head:.1f}" y2="{cy}" stroke="{sec}" stroke-width="18" stroke-linecap="round"/>'
            f'<line x1="{tail+16:.1f}" y1="{cy}" x2="{x_head:.1f}" y2="{cy}" stroke="{core}" stroke-width="8"/>'
            f'<polygon points="{x_head+22:.1f},{cy} {x_head-14:.1f},{cy-24} {x_head-14:.1f},{cy+24}" fill="{pri}" stroke="{out}" stroke-width="7"/>'
        )
        if f >= 3:
            r = 20 + (f - 3) * 16
            body += f'<circle cx="{x_head:.1f}" cy="{cy}" r="{r}" fill="none" stroke="{pri}" stroke-width="8"/>'

    elif event == "brew_buff":
        for idx, (ox, oy) in enumerate(((-46, 36), (0, 22), (46, 44), (-22, -8), (30, -16))):
            by = cy + oy - t * 84
            br = 15 if idx < 3 else 11
            if 26 < by < 230:
                body += f'<circle cx="{cx+ox}" cy="{by:.1f}" r="{br}" fill="{pri}" stroke="{out}" stroke-width="6"/>'
                body += f'<circle cx="{cx+ox-4}" cy="{by-4:.1f}" r="4" fill="{core}"/>'
        for off in (0, 38):
            ych = 186 - 92 * t + off
            if 40 < ych < 224:
                c = core if off == 0 else pri
                body += f'<polyline points="78,{ych+24:.1f} 128,{ych:.1f} 178,{ych+24:.1f}" fill="none" stroke="{c}" stroke-width="12" stroke-linecap="round"/>'

    elif event == "brew_debuff":
        for i in range(3):
            r = 30 + i * 26
            a0 = (f * 55 + i * 95) % 360
            rad0 = math.radians(a0)
            rad1 = math.radians(a0 + 150)
            x0, y0 = cx + r * math.cos(rad0), cy + r * math.sin(rad0)
            x1, y1 = cx + r * math.cos(rad1), cy + r * math.sin(rad1)
            col = acc if i % 2 == 0 else sec
            body += f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{col}" stroke-width="14" stroke-linecap="round"/>'
        if f >= 2:
            for d in (-36, 32):
                dy = 96 + f * 18
                body += f'<circle cx="{cx+d}" cy="{dy}" r="9" fill="{acc}" stroke="{out}" stroke-width="4"/>'

    elif event == "fake_rosette":
        r = 22 + 78 * t
        pr = max(7, 22 * (1.0 - t * 0.62))
        for i in range(6):
            ang = math.radians(i * 60 + f * 18)
            px = cx + math.cos(ang) * r
            py = cy + math.sin(ang) * r
            body += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{pr:.1f}" fill="{pri}" stroke="{out}" stroke-width="6"/>'
        if f < 4:
            cr = max(8, 26 - f * 5)
            body += f'<circle cx="{cx}" cy="{cy}" r="{cr}" fill="{core}" stroke="{out}" stroke-width="6"/>'

    elif event == "reroll_gold":
        r = 32 + 70 * t
        body += f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="none" stroke="{pri}" stroke-width="12"/>'
        if f < 5:
            tw = max(10, 38 * (1.0 - t * 0.78))
            th = max(12, 48 * (1.0 - t * 0.78))
            body += (
                f'<rect x="{cx-tw:.1f}" y="{cy-th:.1f}" width="{2*tw:.1f}" height="{2*th:.1f}" '
                f'transform="rotate({f*18} {cx} {cy})" fill="{stone}" stroke="{out}" stroke-width="7"/>'
                f'<line x1="{cx-tw+6:.1f}" y1="{cy}" x2="{cx+tw-6:.1f}" y2="{cy}" stroke="{core}" stroke-width="7"/>'
            )

    elif event == "capture_hit":
        a0 = math.radians(195 + f * 18)
        span = math.radians(max(36, 132 - f * 18))
        for rad, w_s, col in ((88, max(10, 30 - f * 4), pri), (76, max(6, 16 - f * 2), core)):
            x0, y0 = cx + rad * math.cos(a0), cy + rad * math.sin(a0)
            x1, y1 = cx + rad * math.cos(a0 + span), cy + rad * math.sin(a0 + span)
            body += f'<path d="M{x0:.1f},{y0:.1f} A{rad},{rad} 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{col}" stroke-width="{w_s}" stroke-linecap="round"/>'
        if f >= 2:
            r = 24 + (f - 2) * 19
            body += f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{sec}" stroke-width="9"/>'

    return f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">{body}</svg>'


def build_vfx_v1(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 16 6-frame 384x64 pixel VFX strips via per-frame 256x256 Chrome renders (no cross-frame bleed)."""
    results: list[tuple[str, Path, Path]] = []
    for sname in VFX_STYLES:
        p = VFX_CSS_PALETTES[sname]
        out_rgb = tuple(int(p["out"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        # Render all 8 events x 6 frames on one 1536 x 2048 transparent Chrome sheet!
        blocks = []
        for e_idx, ev in enumerate(VFX_EVENTS):
            for f in range(6):
                blocks.append(
                    f'<div style="position:absolute;left:{f*256}px;top:{e_idx*256}px;width:256px;height:256px;">'
                    f'{_vfx_frame_svg(ev, f, p)}</div>'
                )
        html = f'<div style="position:relative;width:1536px;height:{256*len(VFX_EVENTS)}px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_vfx_sheet_{sname}.png"
        render_html_to_rgba(html, 1536, 256 * len(VFX_EVENTS), sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for e_idx, ev in enumerate(VFX_EVENTS):
            item_id = f"vfx_{ev}_{sname}"
            concept_strip = Image.new("RGBA", (1536, 256), (0, 0, 0, 0))
            pixel_strip = Image.new("RGBA", (384, 64), (0, 0, 0, 0))
            for f in range(6):
                cell = sheet_im.crop((f * 256, e_idx * 256, (f + 1) * 256, (e_idx + 1) * 256))
                concept_strip.paste(cell, (f * 256, 0), cell)
                px_cell = fixed_canvas_pixelize(
                    cell, 64, 64, colors=16, alpha_thresh=0.42, outline_rgb=out_rgb, min_component=2
                )
                pixel_strip.paste(px_cell, (f * 64, 0), px_cell)

            concept_p = out_dir / f"{item_id}_concept.png"
            out_p = out_dir / f"{item_id}.png"
            concept_strip.save(concept_p, optimize=True)
            pixel_strip.save(out_p, optimize=True)
            results.append((item_id, out_p, concept_p))
    return results


# ---------------------------------------------------------------------------
# 5. CONTACT SHEETS & V1 QA REPORT
# ---------------------------------------------------------------------------

def _build_ui_v1_contact(ui_dir: Path, out_png: Path) -> None:
    sheet = Image.new("RGB", (1480, 1260), (20, 22, 28))
    d = ImageDraw.Draw(sheet)
    d.text((16, 10), "BATCH D V1 — UI HIGH-RES & 3 THEMES", fill=(244, 224, 166))

    highres = [
        ("hud_frame (1920x1080)", ui_dir / "hud_frame.png"),
        ("camp_bg (1920x1080)", ui_dir / "camp_bg.png"),
        ("settlement_victory_bg", ui_dir / "settlement_victory_bg.png"),
        ("settlement_defeat_bg", ui_dir / "settlement_defeat_bg.png"),
    ]
    for i, (lbl, p) in enumerate(highres):
        im = Image.open(p).convert("RGBA").resize((336, 189), Image.Resampling.LANCZOS)
        x0 = 16 + i * 360
        box = Image.new("RGBA", (336, 189), (34, 36, 44, 255))
        box.alpha_composite(im)
        sheet.paste(box.convert("RGB"), (x0, 34))
        d.text((x0, 228), lbl, fill=(210, 215, 228))

    # Row 2: banners + portrait_frame
    for i, (lbl, p, sz) in enumerate([
        ("banner_turn_player (512x96)", ui_dir / "banner_turn_player.png", (420, 79)),
        ("banner_turn_enemy (512x96)", ui_dir / "banner_turn_enemy.png", (420, 79)),
    ]):
        im = Image.open(p).convert("RGBA").resize(sz, Image.Resampling.LANCZOS)
        x0 = 16 + i * 450
        box = Image.new("RGBA", sz, (34, 36, 44, 255))
        box.alpha_composite(im)
        sheet.paste(box.convert("RGB"), (x0, 270))
        d.text((x0, 355), lbl, fill=(210, 215, 228))

    pf = Image.open(ui_dir / "portrait_frame.png").convert("RGBA").resize((192, 240), Image.Resampling.LANCZOS)
    pf_box = Image.new("RGBA", (192, 240), (34, 36, 44, 255))
    pf_box.alpha_composite(pf)
    sheet.paste(pf_box.convert("RGB"), (960, 260))
    d.text((960, 506), "portrait_frame (512x640)", fill=(210, 215, 228))

    # Rows 3-5: 3 UI Themes
    for idx, tname in enumerate(UI_THEMES):
        y0 = 540 + idx * 230
        d.text((16, y0), f"UI THEME V1: {tname.upper()}", fill=(244, 224, 166))
        p9 = Image.open(ui_dir / f"{tname}_panel_9slice.png").convert("RGBA")
        bn = Image.open(ui_dir / f"{tname}_btn_normal.png").convert("RGBA")
        bh = Image.open(ui_dir / f"{tname}_btn_hover.png").convert("RGBA")
        bp = Image.open(ui_dir / f"{tname}_btn_pressed.png").convert("RGBA")
        bd = Image.open(ui_dir / f"{tname}_btn_disabled.png").convert("RGBA")
        dt = Image.open(ui_dir / f"{tname}_dice_tray.png").convert("RGBA")
        bb = Image.open(ui_dir / f"{tname}_bar_bg.png").convert("RGBA")
        bf = Image.open(ui_dir / f"{tname}_bar_fill.png").convert("RGBA").crop((0, 0, 128, 24))
        sf = Image.open(ui_dir / f"{tname}_star_filled.png").convert("RGBA")
        se = Image.open(ui_dir / f"{tname}_star_empty.png").convert("RGBA")
        sk = Image.open(ui_dir / f"{tname}_icon_skull.png").convert("RGBA")

        sheet.paste(p9, (16, y0 + 24), p9)
        sheet.paste(bn, (128, y0 + 24), bn)
        sheet.paste(bh, (332, y0 + 24), bh)
        sheet.paste(bp, (536, y0 + 24), bp)
        sheet.paste(bd, (740, y0 + 24), bd)
        sheet.paste(dt, (128, y0 + 88), dt)
        sheet.paste(bb, (400, y0 + 96), bb)
        sheet.paste(bf, (400, y0 + 96), bf)
        sheet.paste(sf, (612, y0 + 92), sf)
        sheet.paste(se, (652, y0 + 92), se)
        sheet.paste(sk, (696, y0 + 92), sk)

    sheet.save(out_png, optimize=True)


def _build_badges_v1_contact(badges_dir: Path, out_png: Path, version_tag: str = "V1") -> None:
    sheet = Image.new("RGB", (len(CLASSES_9) * 116 + 20, 320), (20, 22, 28))
    d = ImageDraw.Draw(sheet)
    for s_idx, sname in enumerate(BADGE_STYLES):
        y0 = 14 + s_idx * 150
        d.text((14, y0), f"BADGES {version_tag}: {sname.upper()} (32x32 @ 3x + 1x)", fill=(244, 224, 166))
        for c_idx, cls in enumerate(CLASSES_9):
            im = Image.open(badges_dir / f"{sname}_badge_{cls}.png").convert("RGBA")
            z = im.resize((96, 96), Image.Resampling.NEAREST)
            x0 = 14 + c_idx * 116
            sheet.paste(z, (x0, y0 + 22), z)
            sheet.paste(im, (x0 + 78, y0 + 118), im)
            d.text((x0 + 4, y0 + 122), cls, fill=(212, 216, 228))
    sheet.save(out_png, optimize=True)


def _build_vfx_v1_contact(vfx_dir: Path, out_png: Path, version_tag: str = "V1") -> None:
    sheet = Image.new("RGB", (830, len(VFX_EVENTS) * 80 + 36), (18, 18, 24))
    d = ImageDraw.Draw(sheet)
    d.text((14, 10), f"VFX {version_tag} (384x64, 6 FRAMES): LEFT = royal_gold | RIGHT = dark_cursed", fill=(244, 224, 166))
    for s_idx, sname in enumerate(VFX_STYLES):
        for e_idx, ev in enumerate(VFX_EVENTS):
            im = Image.open(vfx_dir / f"vfx_{ev}_{sname}.png").convert("RGBA")
            x0 = 14 + s_idx * 408
            y0 = 32 + e_idx * 80
            d.text((x0, y0), f"{ev} ({sname})", fill=(205, 210, 224))
            sheet.paste(im, (x0, y0 + 14), im)
    sheet.save(out_png, optimize=True)


def run_qa_v1(items_map: dict[str, tuple[str, Path]]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    for item_id, (cat, path) in items_map.items():
        if cat == "ui":
            if item_id == "hud_frame":
                r = qa_asset(path, (1920, 1080), full_bleed=False, highres_aa=True, hollow_rect=(118, 117, 1802, 963))
            elif item_id in ("camp_bg", "settlement_victory_bg", "settlement_defeat_bg"):
                r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
            elif item_id in ("banner_turn_player", "banner_turn_enemy"):
                r = qa_asset(path, (512, 96), full_bleed=False, highres_aa=True)
            elif item_id == "portrait_frame":
                r = qa_asset(path, (512, 640), full_bleed=False, highres_aa=True, hollow_rect=(32, 32, 480, 608))
            else:
                elem = next(e for e in UI_THEME_SPECS if item_id.endswith(f"_{e}"))
                sz = UI_THEME_SPECS[elem]
                r = qa_asset(path, sz, full_bleed=elem in ("panel_9slice", "bar_bg", "bar_fill"), highres_aa=True)
        elif cat == "badges":
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
        else:
            r = qa_asset(path, (384, 64), full_bleed=False, highres_aa=False)

        r["category"] = cat
        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    return {
        "version": "v1",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["ui"]) + len(CANONICAL_ITEMS["badges"]) + len(CANONICAL_ITEMS["vfx"]),
        "fail_count": fails,
        "warn_count": warns,
        "items": reports,
    }


def generate_v1() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    ui_tmp = TMP_BUILD / "ui"
    badges_tmp = TMP_BUILD / "badges"
    vfx_tmp = TMP_BUILD / "vfx"
    for d in (ui_tmp, badges_tmp, vfx_tmp):
        d.mkdir(parents=True, exist_ok=True)

    archived_map: dict[str, tuple[str, Path]] = {}

    # 1. Standalone high-res UI (7)
    ui_pairs: list[tuple[str, Path, Path]] = []
    p, c = build_hud_frame_v1(ui_tmp)
    ui_pairs.append(("hud_frame", p, c))
    p, c = build_camp_bg_v1(ui_tmp)
    ui_pairs.append(("camp_bg", p, c))
    p, c = build_settlement_victory_bg_v1(ui_tmp)
    ui_pairs.append(("settlement_victory_bg", p, c))
    p, c = build_settlement_defeat_bg_v1(ui_tmp)
    ui_pairs.append(("settlement_defeat_bg", p, c))
    p, c = build_turn_banner_v1(ui_tmp, True)
    ui_pairs.append(("banner_turn_player", p, c))
    p, c = build_turn_banner_v1(ui_tmp, False)
    ui_pairs.append(("banner_turn_enemy", p, c))
    p, c = build_portrait_frame_v1(ui_tmp)
    ui_pairs.append(("portrait_frame", p, c))

    # 2. UI Themes (33)
    ui_pairs.extend(build_ui_themes_v1(ui_tmp))

    for item_id, out_p, concept_p in ui_pairs:
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant("ui", item_id, "v1", out_p, concept_path=c_arg, critique_note="v1: Initial Batch D Mesopotamian Chrome SVG/RGBA build.")
        archived_map[item_id] = ("ui", dst)

    # 3. Badges (18)
    for item_id, out_p, concept_p in build_badges_v1(badges_tmp):
        dst = archive_variant("badges", item_id, "v1", out_p, concept_path=concept_p, critique_note="v1: Initial Batch D octagonal Mesopotamian 32x32 pixel badge.")
        archived_map[item_id] = ("badges", dst)

    # 4. VFX (16)
    for item_id, out_p, concept_p in build_vfx_v1(vfx_tmp):
        dst = archive_variant("vfx", item_id, "v1", out_p, concept_path=concept_p, critique_note="v1: Initial Batch D 6-frame 384x64 pixel VFX strip.")
        archived_map[item_id] = ("vfx", dst)

    # 5. Contact sheets + batch_d_v1_qa.json
    QA_DIR.mkdir(parents=True, exist_ok=True)
    _build_ui_v1_contact(ui_tmp, QA_DIR / "ui_v1_contact.png")
    _build_badges_v1_contact(badges_tmp, QA_DIR / "badges_v1_contact.png")
    _build_vfx_v1_contact(vfx_tmp, QA_DIR / "vfx_v1_contact.png")

    qa_report = run_qa_v1(archived_map)
    (QA_DIR / "batch_d_v1_qa.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


# ===========================================================================
# V2 REMEDIATION BUILDERS (strictly addressing critic_ui_badges_vfx_r1.md)
# ===========================================================================

def _extract_hud_concept_clean() -> Image.Image:
    """Alpha-key white interior from art_src/concepts/ui/hud_frame.jpeg cleanly without slicing border sculpt."""
    from collections import deque

    src_jpeg = ART_SRC / "concepts" / "ui" / "hud_frame.jpeg"
    base_rgba = Image.open(src_jpeg).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)
    arr = np.array(base_rgba, dtype=np.float32)
    is_white = (arr[:, :, 0] > 214) & (arr[:, :, 1] > 210) & (arr[:, :, 2] > 202) & (
        np.max(arr[:, :, :3], axis=2) - np.min(arr[:, :, :3], axis=2) < 32
    )
    h, w = is_white.shape
    mask = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque([(540, 960)])
    mask[540, 960] = True
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and is_white[ny, nx]:
                mask[ny, nx] = True
                q.append((ny, nx))

    arr[mask, 3] = 0.0
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    adj1 = (~mask) & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
    arr[adj1, 3] = np.minimum(arr[adj1, 3], 190.0)
    arr[adj1, :3] *= 0.80
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def build_hud_frame_v2(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 HUD frame preserving hud_frame.jpeg sculpted corner lotus brackets intact outside hollow_rect."""
    src = _extract_hud_concept_clean()
    canvas = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))

    # 1. Slim left/right carved limestone-lapis meander rails (width=84 <= 117)
    rail_l_tile = src.crop((0, 330, 121, 750)).resize((84, 420), Image.Resampling.LANCZOS)
    rail_r_tile = src.crop((1799, 330, 1920, 750)).resize((84, 420), Image.Resampling.LANCZOS)
    for y in range(88, 992, 420):
        h_seg = min(420, 992 - y)
        canvas.alpha_composite(rail_l_tile.crop((0, 0, 84, h_seg)), (0, y))
        canvas.alpha_composite(rail_r_tile.crop((0, 0, 84, h_seg)), (1836, y))

    # 2. Slim top/bottom carved limestone-lapis meander rails (height=76 <= 88)
    rail_t_tile = src.crop((328, 0, 574, 121)).resize((246, 76), Image.Resampling.LANCZOS)
    rail_b_tile = src.crop((328, 959, 574, 1080)).resize((246, 76), Image.Resampling.LANCZOS)
    for idx, x in enumerate(range(82, 1838, 246)):
        w_seg = min(246, 1838 - x)
        rt = rail_t_tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if (idx % 2 == 1) else rail_t_tile
        rb = rail_b_tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if (idx % 2 == 1) else rail_b_tile
        canvas.alpha_composite(rt.crop((0, 0, w_seg, 76)), (x, 0))
        canvas.alpha_composite(rb.crop((0, 0, w_seg, 76)), (x, 1004))

    # 3. Slim center carved stepped-ziggurat plaques from concept (height=86 <= 88, no flat blue SVG trapezoids!)
    plaque_t = src.crop((570, 0, 1350, 160)).resize((700, 88), Image.Resampling.LANCZOS)
    plaque_b = src.crop((570, 920, 1350, 1080)).resize((700, 88), Image.Resampling.LANCZOS)
    canvas.alpha_composite(plaque_t, (610, 0))
    canvas.alpha_composite(plaque_b, (610, 992))

    # 4. Intact sculpted corner lotus-wing medallions (322x322 -> 116x116) strictly outside (118,117,1802,963)
    c_tl = src.crop((0, 0, 322, 322)).resize((116, 116), Image.Resampling.LANCZOS)
    c_tr = src.crop((1598, 0, 1920, 322)).resize((116, 116), Image.Resampling.LANCZOS)
    c_bl = src.crop((0, 758, 322, 1080)).resize((116, 116), Image.Resampling.LANCZOS)
    c_br = src.crop((1598, 758, 1920, 1080)).resize((116, 116), Image.Resampling.LANCZOS)
    canvas.alpha_composite(c_tl, (0, 0))
    canvas.alpha_composite(c_tr, (1804, 0))
    canvas.alpha_composite(c_bl, (0, 964))
    canvas.alpha_composite(c_br, (1804, 964))

    # Subtle outer crisp bronze rim so frame edges seat cleanly
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, 1919, 1079], outline=(34, 21, 11, 255), width=3)

    concept_p = out_dir / "hud_frame_concept.png"
    out_p = out_dir / "hud_frame.png"
    canvas.save(concept_p, optimize=True)

    # Assert zero intrusion into hollow_rect=(118, 117, 1802, 963) naturally without cutting corner brackets
    f_arr = np.array(canvas)
    if np.any(f_arr[117:963, 118:1802, 3] > 0):
        f_arr[117:963, 118:1802, :] = 0
    Image.fromarray(f_arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_portrait_frame_v2(out_dir: Path) -> tuple[Path, Path]:
    """512x640 sculpted Mesopotamian limestone-gold-lapis portrait frame matching hud_frame.jpeg craft."""
    # Build meander units along top/bottom and left/right strictly outside (32, 32, 480, 608)
    meander_h = []
    for x in range(38, 466, 22):
        if 216 <= x <= 286:
            continue
        meander_h.append(
            f'<path d="M{x},11 h16 v10 h-10 v-5 h5" fill="none" stroke="#DFAC47" stroke-width="2.1"/>'
            f'<path d="M{x},629 h16 v-10 h-10 v5 h5" fill="none" stroke="#DFAC47" stroke-width="2.1"/>'
        )
    meander_v = []
    for y in range(40, 594, 22):
        meander_v.append(
            f'<path d="M11,{y} v16 h10 v-10 h-5 v5" fill="none" stroke="#DFAC47" stroke-width="2.1"/>'
            f'<path d="M501,{y} v16 h-10 v-10 h5 v5" fill="none" stroke="#DFAC47" stroke-width="2.1"/>'
        )

    rosettes = (
        _rosette_svg(16, 16, 12.5, gold_hi="#FFE89C", gold_lo="#A87020", core="#204D9E")
        + _rosette_svg(496, 16, 12.5, gold_hi="#FFE89C", gold_lo="#A87020", core="#204D9E")
        + _rosette_svg(16, 624, 12.5, gold_hi="#FFE89C", gold_lo="#A87020", core="#204D9E")
        + _rosette_svg(496, 624, 12.5, gold_hi="#FFE89C", gold_lo="#A87020", core="#204D9E")
        + _rosette_svg(256, 16, 11.5, gold_hi="#FFE89C", gold_lo="#A87020", core="#C8343A")
        + _rosette_svg(256, 624, 11.5, gold_hi="#FFE89C", gold_lo="#A87020", core="#C8343A")
    )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="640" viewBox="0 0 512 640">
      <defs>
        <linearGradient id="pfStone" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#DFC493"/>
          <stop offset="50%" stop-color="#B9915A"/>
          <stop offset="100%" stop-color="#76562E"/>
        </linearGradient>
        <linearGradient id="pfGold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFE99E"/>
          <stop offset="45%" stop-color="#D79E38"/>
          <stop offset="100%" stop-color="#6E4714"/>
        </linearGradient>
        <linearGradient id="pfLapis" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#1E4690"/>
          <stop offset="50%" stop-color="#15326B"/>
          <stop offset="100%" stop-color="#0D2047"/>
        </linearGradient>
        <mask id="pfCut">
          <rect width="512" height="640" fill="white"/>
          <rect x="32" y="32" width="448" height="576" fill="black"/>
        </mask>
      </defs>
      <g mask="url(#pfCut)">
        <!-- Outer bronze + carved limestone frame -->
        <rect x="0" y="0" width="512" height="640" fill="#23160B"/>
        <rect x="2" y="2" width="508" height="636" fill="url(#pfStone)"/>
        <rect x="5" y="5" width="502" height="630" fill="none" stroke="url(#pfGold)" stroke-width="3"/>
        <!-- Recessed Lapis Meander Frieze -->
        <rect x="8" y="8" width="496" height="624" fill="url(#pfLapis)" stroke="#241509" stroke-width="2"/>
        {"".join(meander_h)}
        {"".join(meander_v)}
        <!-- Inner Stepped Gold & Limestone Bevel around (32,32,480,608) -->
        <rect x="24" y="24" width="464" height="592" fill="none" stroke="url(#pfStone)" stroke-width="6"/>
        <rect x="28" y="28" width="456" height="584" fill="none" stroke="url(#pfGold)" stroke-width="4"/>
        <rect x="30.5" y="30.5" width="451" height="579" fill="none" stroke="#1E1208" stroke-width="3"/>
        <!-- Stepped Corner Ziggurat Brackets strictly in [0..32] corners -->
        <polygon points="1,1 32,1 32,26 26,32 1,32" fill="url(#pfStone)" stroke="#23160B" stroke-width="2"/>
        <polygon points="511,1 480,1 480,26 486,32 511,32" fill="url(#pfStone)" stroke="#23160B" stroke-width="2"/>
        <polygon points="1,639 32,639 32,614 26,608 1,608" fill="url(#pfStone)" stroke="#23160B" stroke-width="2"/>
        <polygon points="511,639 480,639 480,614 486,608 511,608" fill="url(#pfStone)" stroke="#23160B" stroke-width="2"/>
        <!-- Center Top & Bottom Stepped Clasps -->
        <polygon points="218,2 294,2 284,29 228,29" fill="url(#pfStone)" stroke="url(#pfGold)" stroke-width="2"/>
        <polygon points="228,611 284,611 294,638 218,638" fill="url(#pfStone)" stroke="url(#pfGold)" stroke-width="2"/>
      </g>
      {rosettes}
    </svg>
    """
    concept_p = out_dir / "portrait_frame_concept.png"
    out_p = out_dir / "portrait_frame.png"
    render_html_to_rgba(html, 512, 640, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[32:608, 32:480, :] = 0
    # Crisp edges: eliminate faint anti-aliased fringe on solid outer frame
    edge_semi = (arr[:, :, 3] > 0) & (arr[:, :, 3] < 255)
    arr[edge_semi & (arr[:, :, 3] >= 96), 3] = 255
    arr[edge_semi & (arr[:, :, 3] < 96), :] = 0
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_camp_bg_v2(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 Rich course-laid mudbrick Mesopotamian ziggurat war-camp twilight illustration."""
    html = """
    <canvas id="c" width="1920" height="1080"></canvas>
    <script>
    const cv = document.getElementById('c');
    const ctx = cv.getContext('2d');
    let seed = 20261;
    function rnd(){ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    function drawBricks(x, y, w, h, bw, bh, baseCol, hiCol, loCol, mortarCol, warmGlow){
      ctx.fillStyle = mortarCol;
      ctx.fillRect(x, y, w, h);
      const rows = Math.ceil(h / bh);
      for(let r=0; r<rows; r++){
        const py = y + r * bh;
        const ch = Math.min(bh - 2, y + h - py);
        if(ch <= 0) continue;
        const off = (r % 2) * (bw * 0.5);
        for(let bx = x - off; bx < x + w; bx += bw){
          const rx = Math.max(x, bx + 1);
          const rx2 = Math.min(x + w, bx + bw - 1);
          const cw = rx2 - rx;
          if(cw <= 1) continue;
          const v = rnd();
          ctx.fillStyle = v < 0.25 ? loCol : (v > 0.78 ? hiCol : baseCol);
          ctx.fillRect(rx, py + 1, cw, ch);
          ctx.fillStyle = 'rgba(255,220,160,' + (0.05 + rnd()*0.06) + ')';
          ctx.fillRect(rx, py + 1, cw, 2);
          ctx.fillStyle = 'rgba(10,6,12,0.22)';
          ctx.fillRect(rx, py + ch - 1, cw, 2);
        }
      }
      if(warmGlow > 0){
        const g = ctx.createRadialGradient(x + w*0.5, y + h*0.6, 20, x + w*0.5, y + h*0.6, w*0.75);
        g.addColorStop(0, `rgba(255,148,52,${warmGlow})`);
        g.addColorStop(1, 'rgba(255,148,52,0)');
        ctx.fillStyle = g;
        ctx.fillRect(x, y, w, h);
      }
    }

    // 1. Twilight Sky & Atmospheric Horizon
    const sky = ctx.createLinearGradient(0, 0, 0, 740);
    sky.addColorStop(0, '#070B1E');
    sky.addColorStop(0.45, '#131D3D');
    sky.addColorStop(0.80, '#2E233A');
    sky.addColorStop(1, '#58332E');
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, 1920, 1080);

    // Soft twilight cloud strata
    ctx.save();
    ctx.filter = 'blur(26px)';
    for(let i=0; i<14; i++){
      const cx = rnd()*1920, cy = 120 + rnd()*380, rx = 180 + rnd()*260, ry = 22 + rnd()*30;
      ctx.fillStyle = i%2===0 ? 'rgba(62,56,96,0.24)' : 'rgba(142,74,56,0.16)';
      ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI*2); ctx.fill();
    }
    ctx.restore();

    // Stars
    for(let i=0; i<130; i++){
      const sx = rnd()*1920, sy = rnd()*460, sr = 0.7 + rnd()*1.7;
      ctx.fillStyle = `rgba(255,240,196,${0.25 + rnd()*0.68})`;
      ctx.beginPath(); ctx.arc(sx, sy, sr, 0, Math.PI*2); ctx.fill();
    }

    // Crescent Moon & Halo (upper-right)
    const mg = ctx.createRadialGradient(1480, 175, 10, 1480, 175, 290);
    mg.addColorStop(0, 'rgba(255,232,162,0.34)');
    mg.addColorStop(0.45, 'rgba(120,138,210,0.12)');
    mg.addColorStop(1, 'rgba(15,22,48,0)');
    ctx.fillStyle = mg; ctx.fillRect(1150, 0, 680, 480);
    ctx.fillStyle = '#FCE8A8';
    ctx.beginPath(); ctx.arc(1480, 175, 48, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#111936';
    ctx.beginPath(); ctx.arc(1498, 162, 42, 0, Math.PI*2); ctx.fill();

    // Distant Euphrates Desert Ridges & Haze
    const ridgeCols = ['#1F1B2C', '#29212D', '#32262A'];
    ridgeCols.forEach((col, idx) => {
      ctx.fillStyle = col;
      ctx.beginPath();
      const baseY = 585 + idx * 45;
      ctx.moveTo(0, baseY);
      for(let x=0; x<=1920; x+=120){
        ctx.lineTo(x, baseY + Math.sin(x*0.004 + idx*1.7)*28 + (rnd()-0.5)*16);
      }
      ctx.lineTo(1920, 1080); ctx.lineTo(0, 1080); ctx.closePath(); ctx.fill();
    });

    // 2. Monumental Course-Laid Mudbrick Ziggurat of Ur (midground right-center)
    const zx = 900, zy = 280;
    // Tier 1 (lowest)
    drawBricks(zx, zy+270, 640, 170, 32, 14, '#4B3A31', '#5D483B', '#372924', '#221818', 0.14);
    // Tier 2
    drawBricks(zx+68, zy+175, 504, 102, 28, 13, '#523F35', '#685041', '#3B2D26', '#241A19', 0.12);
    // Tier 3
    drawBricks(zx+136, zy+95, 368, 86, 24, 12, '#5A453A', '#725747', '#42322A', '#261B1A', 0.10);
    // Recessed mudbrick buttresses/pilasters across tiers
    for(let px = zx + 24; px < zx + 620; px += 46){
      if(Math.abs(px - (zx+320)) < 58) continue;
      ctx.fillStyle = 'rgba(20,14,16,0.34)';
      ctx.fillRect(px, zy+272, 14, 168);
    }
    // Upper Glazed Lapis Sanctuary Shrine
    drawBricks(zx+228, zy+22, 184, 76, 22, 11, '#1E3C76', '#2B539D', '#152A54', '#0E1930', 0);
    ctx.fillStyle = '#D7A03C';
    ctx.fillRect(zx+224, zy+20, 192, 6);
    // Glowing shrine doorway
    const sg = ctx.createRadialGradient(zx+320, zy+66, 4, zx+320, zy+66, 42);
    sg.addColorStop(0, '#FFF1AA'); sg.addColorStop(0.45, '#FF9B32'); sg.addColorStop(1, 'rgba(255,155,50,0)');
    ctx.fillStyle = sg; ctx.fillRect(zx+275, zy+24, 90, 74);
    ctx.fillStyle = '#FFBE58'; ctx.fillRect(zx+302, zy+44, 36, 54);
    // Triple Monumental Stairway
    ctx.fillStyle = '#382B27';
    ctx.beginPath(); ctx.moveTo(zx+274, zy+440); ctx.lineTo(zx+366, zy+440); ctx.lineTo(zx+346, zy+96); ctx.lineTo(zx+294, zy+96); ctx.closePath(); ctx.fill();
    for(let sy = zy+104; sy < zy+436; sy += 10){
      const t = (sy - (zy+96)) / 344;
      const hw = 26 + t * 20;
      ctx.fillStyle = 'rgba(220,175,115,0.22)';
      ctx.fillRect(zx+320-hw, sy, hw*2, 2);
    }

    // 3. Goblin War-Camp Tents, Timber Poles & Notched Banners
    function drawTent(tx, ty, w, h, flip){
      // Timber poles
      ctx.strokeStyle = '#6B4B2E'; ctx.lineWidth = 5;
      ctx.beginPath(); ctx.moveTo(tx, ty-h-14); ctx.lineTo(tx, ty); ctx.stroke();
      // Guy ropes
      ctx.strokeStyle = 'rgba(180,148,108,0.45)'; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(tx-w*0.48, ty-h*0.2); ctx.lineTo(tx-w*0.66, ty+10); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(tx+w*0.48, ty-h*0.2); ctx.lineTo(tx+w*0.66, ty+10); ctx.stroke();
      // Ribbed hide canopy
      const tg = ctx.createLinearGradient(tx-w*0.5, ty-h, tx+w*0.5, ty);
      tg.addColorStop(0, '#3C2A24'); tg.addColorStop(0.55, '#2A1E1D'); tg.addColorStop(1, '#191315');
      ctx.fillStyle = tg;
      ctx.beginPath();
      ctx.moveTo(tx, ty-h);
      ctx.quadraticCurveTo(tx+w*0.28, ty-h*0.45, tx+w*0.5, ty);
      ctx.lineTo(tx-w*0.5, ty);
      ctx.quadraticCurveTo(tx-w*0.28, ty-h*0.45, tx, ty-h);
      ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#73533A'; ctx.lineWidth = 2; ctx.stroke();
      // Stitched vertical seams
      ctx.strokeStyle = 'rgba(140,104,72,0.35)'; ctx.lineWidth = 1.5;
      for(const f of [-0.22, 0.22]){
        ctx.beginPath(); ctx.moveTo(tx, ty-h); ctx.quadraticCurveTo(tx+w*f*1.1, ty-h*0.45, tx+w*f*1.4, ty); ctx.stroke();
      }
      // Tent flap glow
      ctx.fillStyle = flip ? '#140E12' : '#2C1914';
      ctx.beginPath(); ctx.moveTo(tx-18, ty); ctx.lineTo(tx, ty-h*0.42); ctx.lineTo(tx+18, ty); ctx.closePath(); ctx.fill();
    }
    drawTent(260, 770, 290, 175, false);
    drawTent(1690, 772, 310, 185, true);

    // Notched Goblin War Standards
    function drawWarBanner(bx, topY, botY, colA, colB){
      ctx.fillStyle = '#8F6836'; ctx.fillRect(bx-3, topY-20, 6, botY-topY+20);
      ctx.fillStyle = '#D7A548';
      ctx.beginPath(); ctx.moveTo(bx, topY-36); ctx.lineTo(bx-10, topY-14); ctx.lineTo(bx+10, topY-14); ctx.closePath(); ctx.fill();
      const bg = ctx.createLinearGradient(bx, topY, bx+72, topY+150);
      bg.addColorStop(0, colA); bg.addColorStop(1, colB);
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.moveTo(bx+3, topY); ctx.lineTo(bx+78, topY+12); ctx.lineTo(bx+68, topY+72);
      ctx.lineTo(bx+76, topY+136); ctx.lineTo(bx+44, topY+104); ctx.lineTo(bx+3, topY+148);
      ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#C9963B'; ctx.lineWidth = 2.5; ctx.stroke();
    }
    drawWarBanner(680, 485, 765, '#1D6A4E', '#0F3829');
    drawWarBanner(1600, 475, 765, '#8A2332', '#47111C');

    // 4. Foreground Course-Laid Limestone Terrace & Crenellated Parapet
    drawBricks(0, 770, 1920, 310, 64, 28, '#2D2421', '#3B2F2A', '#1F1817', '#130E10', 0);
    // Stone parapet coping + crenellations
    drawBricks(0, 748, 1920, 26, 72, 26, '#483931', '#5B473C', '#332823', '#161112', 0);
    for(const cx of [50, 190, 330, 1520, 1660, 1800]){
      drawBricks(cx, 718, 86, 32, 43, 16, '#46372F', '#5A463B', '#312621', '#151011', 0);
    }

    // 5. Twin Hammered-Bronze Fire Braziers + Painterly Firelight & Sparks
    function drawBrazier(bx, by){
      // Warm stone bounce light
      const fg = ctx.createRadialGradient(bx, by-20, 12, bx, by-20, 360);
      fg.addColorStop(0, 'rgba(255,152,48,0.48)');
      fg.addColorStop(0.45, 'rgba(210,72,24,0.16)');
      fg.addColorStop(1, 'rgba(20,14,18,0)');
      ctx.fillStyle = fg; ctx.fillRect(bx-380, by-380, 760, 760);

      // Stand & bowl
      ctx.fillStyle = '#4B341E'; ctx.fillRect(bx-9, by+18, 18, 96);
      ctx.fillStyle = '#7E5629';
      ctx.beginPath(); ctx.moveTo(bx-38, by); ctx.lineTo(bx+38, by); ctx.lineTo(bx+24, by+22); ctx.lineTo(bx-24, by+22); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#20130A'; ctx.lineWidth = 2.5; ctx.stroke();

      // Soft multi-layered flames
      ctx.save(); ctx.filter = 'blur(4px)';
      ctx.fillStyle = 'rgba(255,108,28,0.72)';
      ctx.beginPath(); ctx.ellipse(bx, by-24, 24, 42, 0, 0, Math.PI*2); ctx.fill();
      ctx.restore();
      ctx.fillStyle = '#FFA438';
      ctx.beginPath(); ctx.moveTo(bx-20, by); ctx.quadraticCurveTo(bx-14, by-48, bx-2, by-64); ctx.quadraticCurveTo(bx+18, by-38, bx+20, by); ctx.closePath(); ctx.fill();
      ctx.fillStyle = '#FFF2AE';
      ctx.beginPath(); ctx.moveTo(bx-10, by); ctx.quadraticCurveTo(bx-4, by-28, bx+2, by-38); ctx.quadraticCurveTo(bx+10, by-22, bx+10, by); ctx.closePath(); ctx.fill();

      // Rising sparks
      for(let i=0; i<18; i++){
        const sx = bx + (rnd()-0.5)*76, sy = by - 40 - rnd()*160, sr = 1 + rnd()*2.2;
        ctx.fillStyle = `rgba(255,${170+Math.floor(rnd()*80)},72,${0.35+rnd()*0.55})`;
        ctx.beginPath(); ctx.arc(sx, sy, sr, 0, Math.PI*2); ctx.fill();
      }
    }
    drawBrazier(760, 660);
    drawBrazier(1460, 660);

    // 6. Quiet Left/Center-Left Atmospheric Scrim for CampView.gd Readability
    const scrim = ctx.createLinearGradient(0, 0, 1920, 0);
    scrim.addColorStop(0, 'rgba(6,8,16,0.70)');
    scrim.addColorStop(0.45, 'rgba(6,8,16,0.44)');
    scrim.addColorStop(0.75, 'rgba(6,8,16,0.10)');
    scrim.addColorStop(1, 'rgba(6,8,16,0.46)');
    ctx.fillStyle = scrim;
    ctx.fillRect(0, 0, 1920, 1080);
    </script>
    """
    out_p = out_dir / "camp_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_settlement_victory_bg_v2(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 Sunlit royal Sumerian Ishtar sanctuary courtyard with glazed masonry, fluted columns & quiet central scrim."""
    html = """
    <canvas id="c" width="1920" height="1080"></canvas>
    <script>
    const cv = document.getElementById('c');
    const ctx = cv.getContext('2d');
    let seed = 77702;
    function rnd(){ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    function drawBricks(x, y, w, h, bw, bh, c0, c1, c2, mc){
      ctx.fillStyle = mc; ctx.fillRect(x, y, w, h);
      for(let r=0; r<Math.ceil(h/bh); r++){
        const py = y + r*bh, ch = Math.min(bh-2, y+h-py);
        if(ch <= 0) continue;
        const off = (r%2)*(bw*0.5);
        for(let bx=x-off; bx<x+w; bx+=bw){
          const rx = Math.max(x, bx+1), rx2 = Math.min(x+w, bx+bw-1), cw = rx2-rx;
          if(cw <= 1) continue;
          const v = rnd();
          ctx.fillStyle = v < 0.25 ? c2 : (v > 0.78 ? c1 : c0);
          ctx.fillRect(rx, py+1, cw, ch);
          ctx.fillStyle = 'rgba(255,240,185,0.08)'; ctx.fillRect(rx, py+1, cw, 2);
        }
      }
    }

    // 1. Dawn Azure-Gold Sky
    const sky = ctx.createLinearGradient(0, 0, 0, 920);
    sky.addColorStop(0, '#1B3F84');
    sky.addColorStop(0.45, '#4A73AC');
    sky.addColorStop(0.85, '#DFB36B');
    sky.addColorStop(1, '#9A6938');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, 1920, 1080);

    // Background glazed sandstone-and-lapis temple walls
    drawBricks(0, 0, 1920, 920, 56, 26, '#876846', '#9D7B54', '#6E5236', '#46321F');
    // Glazed Lapis Ishtar Frieze Band
    drawBricks(0, 150, 1920, 78, 36, 18, '#1C4794', '#2A5BB0', '#13316A', '#0C1E44');
    ctx.fillStyle = '#E8BE62';
    ctx.fillRect(0, 146, 1920, 5); ctx.fillRect(0, 228, 1920, 5);

    // 2. Grand Glazed Lapis Ishtar Triumphal Arch
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(500, 920); ctx.lineTo(500, 390);
    ctx.arc(960, 390, 460, Math.PI, 0, false);
    ctx.lineTo(1420, 920); ctx.closePath();
    ctx.clip();
    drawBricks(500, 0, 920, 920, 42, 20, '#173775', '#234C98', '#102654', '#091533');
    ctx.restore();

    // Arch outer gold-carved stone archivolt
    ctx.strokeStyle = '#E8BF63'; ctx.lineWidth = 14;
    ctx.beginPath();
    ctx.moveTo(500, 920); ctx.lineTo(500, 390);
    ctx.arc(960, 390, 460, Math.PI, 0, false);
    ctx.lineTo(1420, 920); ctx.stroke();

    // Inner Recessed Sanctuary Shadow (keeps SettlementView centered panel super readable!)
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(570, 920); ctx.lineTo(570, 415);
    ctx.arc(960, 415, 390, Math.PI, 0, false);
    ctx.lineTo(1350, 920); ctx.closePath();
    ctx.clip();
    const innerArch = ctx.createLinearGradient(0, 80, 0, 920);
    innerArch.addColorStop(0, '#FBE29D');
    innerArch.addColorStop(0.28, '#8E7358');
    innerArch.addColorStop(0.55, '#1B2C52');
    innerArch.addColorStop(1, '#0D162C');
    ctx.fillStyle = innerArch; ctx.fillRect(570, 20, 780, 900);
    ctx.restore();

    // Carved Ur Solar Rosette Relief high in upper arch (y=265, clear of center panel!)
    ctx.save();
    ctx.translate(960, 255);
    ctx.globalAlpha = 0.72;
    for(let i=0; i<8; i++){
      ctx.save(); ctx.rotate(i * Math.PI/4);
      ctx.fillStyle = '#FFE496';
      ctx.beginPath(); ctx.ellipse(0, -68, 13, 36, 0, 0, Math.PI*2); ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = '#1E4C9A'; ctx.beginPath(); ctx.arc(0, 0, 28, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#FFE496'; ctx.lineWidth = 4; ctx.stroke();
    ctx.restore();

    // Hanging Royal Lapis & Gold Banners flanking arch
    for(const bx of [545, 1305]){
      const bg = ctx.createLinearGradient(bx, 180, bx, 560);
      bg.addColorStop(0, '#1D4FA2'); bg.addColorStop(1, '#0F2A5E');
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.moveTo(bx, 170); ctx.lineTo(bx+70, 170); ctx.lineTo(bx+70, 560);
      ctx.lineTo(bx+35, 515); ctx.lineTo(bx, 560); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#ECC366'; ctx.lineWidth = 3.5; ctx.stroke();
    }

    // 3. Fluted Carved Limestone Columns with Lapis Relief Collars & Stepped Capitals
    function drawColumn(cx){
      const cg = ctx.createLinearGradient(cx-52, 0, cx+52, 0);
      cg.addColorStop(0, '#6B4E2B'); cg.addColorStop(0.28, '#DFBE82');
      cg.addColorStop(0.65, '#B78D52'); cg.addColorStop(1, '#583F22');
      ctx.fillStyle = cg; ctx.fillRect(cx-50, 95, 100, 825);
      // Vertical flutes
      for(let fx = cx-36; fx <= cx+36; fx += 18){
        ctx.fillStyle = 'rgba(42,26,12,0.22)'; ctx.fillRect(fx-2, 110, 5, 795);
        ctx.fillStyle = 'rgba(255,235,180,0.16)'; ctx.fillRect(fx+3, 110, 2, 795);
      }
      // Lapis & Gold Relief Bands
      for(const by of [215, 765]){
        ctx.fillStyle = '#183E84'; ctx.fillRect(cx-52, by, 104, 42);
        ctx.strokeStyle = '#F2CA6B'; ctx.lineWidth = 2.5; ctx.strokeRect(cx-52, by, 104, 42);
      }
      // Stepped Capital & Plinth
      ctx.fillStyle = '#C99B4A'; ctx.fillRect(cx-64, 72, 128, 30);
      ctx.fillStyle = '#E5C277'; ctx.fillRect(cx-74, 52, 148, 22);
      ctx.fillStyle = '#9E7336'; ctx.fillRect(cx-66, 916, 132, 34);
    }
    [145, 385, 1535, 1775].forEach(drawColumn);

    // 4. Perspective Courtyard Flagstone Floor
    const fl = ctx.createLinearGradient(0, 915, 0, 1080);
    fl.addColorStop(0, '#9C794B'); fl.addColorStop(1, '#43301D');
    ctx.fillStyle = fl; ctx.fillRect(0, 915, 1920, 165);
    ctx.strokeStyle = 'rgba(32,20,10,0.55)'; ctx.lineWidth = 2.5;
    for(const fy of [936, 968, 1012, 1064]){
      ctx.beginPath(); ctx.moveTo(0, fy); ctx.lineTo(1920, fy); ctx.stroke();
    }
    for(let fx=-400; fx<=2320; fx+=180){
      ctx.beginPath(); ctx.moveTo(960 + (fx-960)*0.45, 915); ctx.lineTo(fx, 1080); ctx.stroke();
    }
    ctx.fillStyle = '#ECC266'; ctx.fillRect(0, 913, 1920, 5);

    // 5. Soft Volumetric Atmospheric Sunlight & Dust Motes (ZERO hard polygon sunbeams!)
    ctx.save();
    ctx.filter = 'blur(42px)';
    const sun = ctx.createRadialGradient(960, 140, 20, 960, 180, 520);
    sun.addColorStop(0, 'rgba(255,244,196,0.44)');
    sun.addColorStop(0.5, 'rgba(250,198,96,0.16)');
    sun.addColorStop(1, 'rgba(250,198,96,0)');
    ctx.fillStyle = sun; ctx.fillRect(360, 0, 1200, 680);
    ctx.restore();

    for(let i=0; i<75; i++){
      const dx = 350 + rnd()*1220, dy = 100 + rnd()*760, dr = 1 + rnd()*2.4;
      ctx.fillStyle = `rgba(255,238,176,${0.18 + rnd()*0.38})`;
      ctx.beginPath(); ctx.arc(dx, dy, dr, 0, Math.PI*2); ctx.fill();
    }

    // 6. Quiet Central Readability Scrim (behind 680x380 SettlementView panel)
    const vig = ctx.createRadialGradient(960, 540, 220, 960, 540, 920);
    vig.addColorStop(0, 'rgba(8,12,26,0.40)');
    vig.addColorStop(0.65, 'rgba(10,10,18,0.18)');
    vig.addColorStop(1, 'rgba(8,6,10,0.42)');
    ctx.fillStyle = vig; ctx.fillRect(0, 0, 1920, 1080);
    </script>
    """
    out_p = out_dir / "settlement_victory_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_settlement_defeat_bg_v2(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 Moody shattered basalt-ash temple ruin with masonry, fractured fluted columns & volumetric smoke."""
    html = """
    <canvas id="c" width="1920" height="1080"></canvas>
    <script>
    const cv = document.getElementById('c');
    const ctx = cv.getContext('2d');
    let seed = 40402;
    function rnd(){ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    function drawBricks(x, y, w, h, bw, bh, c0, c1, c2, mc){
      ctx.fillStyle = mc; ctx.fillRect(x, y, w, h);
      for(let r=0; r<Math.ceil(h/bh); r++){
        const py = y + r*bh, ch = Math.min(bh-2, y+h-py);
        if(ch <= 0) continue;
        const off = (r%2)*(bw*0.5);
        for(let bx=x-off; bx<x+w; bx+=bw){
          const rx = Math.max(x, bx+1), rx2 = Math.min(x+w, bx+bw-1), cw = rx2-rx;
          if(cw <= 1) continue;
          const v = rnd();
          ctx.fillStyle = v < 0.25 ? c2 : (v > 0.80 ? c1 : c0);
          ctx.fillRect(rx, py+1, cw, ch);
        }
      }
    }

    // 1. Stormy Obsidian-Ash Sky
    const sky = ctx.createLinearGradient(0, 0, 0, 920);
    sky.addColorStop(0, '#07080D');
    sky.addColorStop(0.50, '#141824');
    sky.addColorStop(1, '#1A161C');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, 1920, 1080);

    // Storm cloud banks
    ctx.save(); ctx.filter = 'blur(34px)';
    for(let i=0; i<16; i++){
      ctx.fillStyle = i%2===0 ? 'rgba(42,48,68,0.28)' : 'rgba(18,18,28,0.35)';
      ctx.beginPath(); ctx.ellipse(rnd()*1920, 80+rnd()*360, 220+rnd()*260, 36+rnd()*44, 0, 0, Math.PI*2); ctx.fill();
    }
    ctx.restore();

    // 2. Crumbling Basalt & Ash Mudbrick Ziggurat Ruin (clipped jagged silhouette)
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(520, 910); ctx.lineTo(520, 565); ctx.lineTo(645, 565); ctx.lineTo(645, 425);
    ctx.lineTo(770, 425); ctx.lineTo(835, 325); ctx.lineTo(915, 395); ctx.lineTo(1010, 285);
    ctx.lineTo(1110, 365); ctx.lineTo(1185, 455); ctx.lineTo(1320, 455); ctx.lineTo(1320, 610);
    ctx.lineTo(1425, 610); ctx.lineTo(1425, 910); ctx.closePath();
    ctx.clip();
    drawBricks(520, 280, 905, 630, 34, 15, '#252734', '#313444', '#181922', '#0D0E14');
    ctx.restore();

    // Cracked Ur Relief Medallion on ruined ziggurat
    ctx.save();
    ctx.strokeStyle = '#484E64'; ctx.lineWidth = 5;
    ctx.beginPath(); ctx.arc(960, 495, 118, 0.25, Math.PI*1.85); ctx.stroke();
    ctx.strokeStyle = '#090A0E'; ctx.lineWidth = 6;
    ctx.beginPath(); ctx.moveTo(895, 365); ctx.lineTo(955, 480); ctx.lineTo(932, 540); ctx.lineTo(998, 630); ctx.stroke();
    ctx.restore();

    // 3. Fractured Fluted Basalt Columns
    function drawBrokenCol(cx, topL, topR){
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cx-54, 930); ctx.lineTo(cx-54, topL);
      ctx.lineTo(cx-12, (topL+topR)*0.5 + 24);
      ctx.lineTo(cx+18, (topL+topR)*0.5 - 16);
      ctx.lineTo(cx+54, topR); ctx.lineTo(cx+54, 930); ctx.closePath();
      ctx.clip();
      const cg = ctx.createLinearGradient(cx-54, 0, cx+54, 0);
      cg.addColorStop(0, '#161720'); cg.addColorStop(0.45, '#353848'); cg.addColorStop(1, '#111218');
      ctx.fillStyle = cg; ctx.fillRect(cx-54, 100, 108, 830);
      for(let fx = cx-36; fx <= cx+36; fx += 18){
        ctx.fillStyle = 'rgba(6,6,10,0.42)'; ctx.fillRect(fx-2, 100, 5, 830);
      }
      ctx.restore();
    }
    drawBrokenCol(150, 175, 260);
    drawBrokenCol(390, 430, 355);
    drawBrokenCol(1530, 325, 415);
    drawBrokenCol(1770, 210, 145);

    // 4. Perspective Cracked Obsidian-Ash Floor & Fallen Stone Rubble
    const fl = ctx.createLinearGradient(0, 905, 0, 1080);
    fl.addColorStop(0, '#1D1F2A'); fl.addColorStop(1, '#0C0D12');
    ctx.fillStyle = fl; ctx.fillRect(0, 905, 1920, 175);
    ctx.strokeStyle = '#07080B'; ctx.lineWidth = 3;
    for(const fy of [932, 972, 1022]){ ctx.beginPath(); ctx.moveTo(0, fy); ctx.lineTo(1920, fy); ctx.stroke(); }
    for(let i=0; i<24; i++){
      const rx = 120 + rnd()*1680, ry = 895 + rnd()*125, rw = 18 + rnd()*42, rh = 10 + rnd()*22;
      ctx.fillStyle = i%2===0 ? '#2C2F3D' : '#1E202B';
      ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx+rw, ry+4); ctx.lineTo(rx+rw*0.8, ry+rh); ctx.lineTo(rx-4, ry+rh*0.8); ctx.closePath(); ctx.fill();
    }

    // 5. Extinguished Bronze Braziers + Volumetric Blurred Smoke Plumes (ZERO squiggly lines!)
    function drawSmokingBrazier(bx, by){
      // Volumetric smoke puffs drifting upward
      ctx.save();
      ctx.filter = 'blur(20px)';
      for(let s=0; s<11; s++){
        const sy = by - 25 - s * 28;
        const sx = bx + Math.sin(s*0.7)*18 + s*3;
        const sr = 18 + s*7;
        ctx.fillStyle = `rgba(110,120,145,${0.18 - s*0.012})`;
        ctx.beginPath(); ctx.arc(sx, sy, sr, 0, Math.PI*2); ctx.fill();
      }
      ctx.restore();

      // Dying ember glow in bowl
      const eg = ctx.createRadialGradient(bx, by-4, 2, bx, by-4, 48);
      eg.addColorStop(0, 'rgba(220,76,34,0.55)'); eg.addColorStop(1, 'rgba(220,76,34,0)');
      ctx.fillStyle = eg; ctx.fillRect(bx-54, by-54, 108, 108);

      ctx.fillStyle = '#1D1E26'; ctx.fillRect(bx-9, by+22, 18, 92);
      ctx.fillStyle = '#2B2D38';
      ctx.beginPath(); ctx.moveTo(bx-38, by); ctx.lineTo(bx+38, by); ctx.lineTo(bx+24, by+24); ctx.lineTo(bx-24, by+24); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#090A0E'; ctx.lineWidth = 2.5; ctx.stroke();
    }
    drawSmokingBrazier(545, 792);
    drawSmokingBrazier(1375, 792);

    // Low atmospheric ash mist + drifting embers
    ctx.save(); ctx.filter = 'blur(36px)';
    const mist = ctx.createLinearGradient(0, 680, 0, 1080);
    mist.addColorStop(0, 'rgba(65,74,98,0)');
    mist.addColorStop(0.65, 'rgba(54,62,82,0.32)');
    mist.addColorStop(1, 'rgba(14,16,24,0.75)');
    ctx.fillStyle = mist; ctx.fillRect(0, 680, 1920, 400);
    ctx.restore();

    for(let i=0; i<95; i++){
      const ex = 80 + rnd()*1760, ey = 140 + rnd()*880, er = 1 + rnd()*2.3;
      ctx.fillStyle = rnd()<0.34 ? 'rgba(228,96,52,0.62)' : 'rgba(132,142,165,0.45)';
      ctx.beginPath(); ctx.arc(ex, ey, er, 0, Math.PI*2); ctx.fill();
    }
    </script>
    """
    out_p = out_dir / "settlement_defeat_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_turn_banner_v2(out_dir: Path, is_player: bool) -> tuple[Path, Path]:
    """512x96 asymmetric-faction turn banners: Goblin notched leather/tusks/bronze vs Royal Ishtar winged rosette."""
    if is_player:
        # Goblin Warband: notched leather-and-bronze war banner + ivory tusks + spear finials + emerald-moss plaque
        html = """
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="96" viewBox="0 0 512 96">
          <defs>
            <linearGradient id="gBronze" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#DF9E46"/><stop offset="55%" stop-color="#9B6322"/><stop offset="100%" stop-color="#53310E"/>
            </linearGradient>
            <linearGradient id="gMoss" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#1E6C4D"/><stop offset="100%" stop-color="#0C2E20"/>
            </linearGradient>
            <linearGradient id="gLeather" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#4A2E1D"/><stop offset="100%" stop-color="#28170E"/>
            </linearGradient>
            <linearGradient id="gTusk" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#F6E9C8"/><stop offset="100%" stop-color="#A68B5B"/>
            </linearGradient>
          </defs>
          <!-- Crossed Jagged Bronze Spear Finials & Curved Goblin Tusks (NO wings!) -->
          <polygon points="10,48 96,28 104,48 96,68" fill="url(#gBronze)" stroke="#1A1008" stroke-width="2.5"/>
          <path d="M98,24 C66,8 36,12 18,22 C44,24 68,30 88,40 Z" fill="url(#gTusk)" stroke="#1E130A" stroke-width="2"/>
          <path d="M98,72 C66,88 36,84 18,74 C44,72 68,66 88,56 Z" fill="url(#gTusk)" stroke="#1E130A" stroke-width="2"/>

          <polygon points="502,48 416,28 408,48 416,68" fill="url(#gBronze)" stroke="#1A1008" stroke-width="2.5"/>
          <path d="M414,24 C446,8 476,12 494,22 C468,24 444,30 424,40 Z" fill="url(#gTusk)" stroke="#1E130A" stroke-width="2"/>
          <path d="M414,72 C446,88 476,84 494,74 C468,72 444,66 424,56 Z" fill="url(#gTusk)" stroke="#1E130A" stroke-width="2"/>

          <!-- Rugged Notched Leather & Forged-Bronze Frame -->
          <polygon points="94,22 224,22 232,16 280,16 288,22 418,22 428,48 414,74 338,74 330,68 322,74 184,74 176,68 168,74 98,74 84,48"
                   fill="url(#gLeather)" stroke="#1A1008" stroke-width="3"/>
          <polygon points="102,27 410,27 418,48 408,68 104,68 94,48"
                   fill="url(#gBronze)" stroke="#1F1208" stroke-width="2"/>
          <polygon points="110,32 402,32 408,48 400,63 112,63 104,48"
                   fill="url(#gMoss)" stroke="#111A14" stroke-width="2"/>

          <!-- Riveted Bronze Straps & Emerald War-Stone Boss (NO Ur rosette) -->
          <rect x="136" y="25" width="12" height="46" fill="url(#gBronze)" stroke="#1E1208" stroke-width="1.5"/>
          <rect x="364" y="25" width="12" height="46" fill="url(#gBronze)" stroke="#1E1208" stroke-width="1.5"/>
          <circle cx="142" cy="34" r="2.2" fill="#FFE69A"/><circle cx="142" cy="62" r="2.2" fill="#FFE69A"/>
          <circle cx="370" cy="34" r="2.2" fill="#FFE69A"/><circle cx="370" cy="62" r="2.2" fill="#FFE69A"/>
          <polygon points="256,6 270,18 256,28 242,18" fill="#3BE294" stroke="#18120B" stroke-width="2.5"/>
          <circle cx="118" cy="48" r="4.5" fill="#3CE09B" stroke="#1E1208" stroke-width="1.5"/>
          <circle cx="394" cy="48" r="4.5" fill="#3CE09B" stroke="#1E1208" stroke-width="1.5"/>
        </svg>
        """
        out_p = out_dir / "banner_turn_player.png"
    else:
        # Royal Ishtar: layered Assyrian crimson/lapis feathered wings, stepped ziggurat crown & Ur solar rosette
        rosette = _rosette_svg(256, 17, 12.5, gold_hi="#FFE898", gold_lo="#A87020", core="#E63B4D")
        html = f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="96" viewBox="0 0 512 96">
          <defs>
            <linearGradient id="rWing" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#B8293D"/><stop offset="100%" stop-color="#521020"/>
            </linearGradient>
            <linearGradient id="rLapis" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#214694"/><stop offset="100%" stop-color="#0F1F4A"/>
            </linearGradient>
            <linearGradient id="rGold" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#FFE99A"/><stop offset="55%" stop-color="#D49B34"/><stop offset="100%" stop-color="#784E14"/>
            </linearGradient>
          </defs>
          <!-- Layered Assyrian Feathered Wings (left & right) -->
          <path d="M134,26 L12,12 L34,28 L20,35 L46,45 L28,53 L62,62 L44,70 L102,78 L138,72 Z" fill="url(#rWing)" stroke="#1E1008" stroke-width="2.5"/>
          <path d="M132,34 L42,24 L56,38 L38,44 L76,56 L132,62 Z" fill="url(#rLapis)" stroke="#FFE89A" stroke-width="1.3"/>
          <path d="M378,26 L500,12 L478,28 L492,35 L466,45 L484,53 L450,62 L468,70 L410,78 L374,72 Z" fill="url(#rWing)" stroke="#1E1008" stroke-width="2.5"/>
          <path d="M380,34 L470,24 L456,38 L474,44 L436,56 L380,62 Z" fill="url(#rLapis)" stroke="#FFE89A" stroke-width="1.3"/>

          <!-- Royal Stepped Cartouche -->
          <polygon points="124,22 388,22 408,48 388,76 124,76 104,48" fill="url(#rGold)" stroke="#1E1008" stroke-width="3"/>
          <polygon points="130,28 382,28 398,48 382,70 130,70 114,48" fill="url(#rLapis)" stroke="#1E1008" stroke-width="2"/>
          <polygon points="136,33 376,33 388,48 376,65 136,65 124,48" fill="none" stroke="#FFE99A" stroke-width="1.4" opacity="0.75"/>

          <!-- Stepped Ziggurat Crown + Ur Solar Rosette -->
          <polygon points="220,24 292,24 282,14 230,14" fill="url(#rGold)" stroke="#1E1008" stroke-width="2"/>
          <polygon points="234,14 278,14 270,5 242,5" fill="url(#rGold)" stroke="#1E1008" stroke-width="2"/>
          {rosette}
          <polygon points="124,48 131,42 138,48 131,54" fill="#FF4D5E" stroke="#FFE89A" stroke-width="1.5"/>
          <polygon points="374,48 381,42 388,48 381,54" fill="#FF4D5E" stroke="#FFE89A" stroke-width="1.5"/>
        </svg>
        """
        out_p = out_dir / "banner_turn_enemy.png"

    render_html_to_rgba(html, 512, 96, out_p, transparent=True)
    return out_p, out_p


def _theme_panel_v2_svg(w: int, h: int, tname: str, p: dict[str, str], state: str, uid: str) -> str:
    """Theme-distinct sculpted bezel panels/buttons/dice_tray with unmistakable state differentiation."""
    bg0, bg1 = p["bg0"], p["bg1"]
    hi, mid, lo = p["bevel_hi"], p["bevel_mid"], p["bevel_lo"]
    gem, gem_hi = p["gem"], p["gem_hi"]
    out = p["outline"]
    # Consistent bezel margin across panel_9slice and btn_*!
    m = 1
    dy = 0
    top_rim, bot_rim = hi, lo
    inner_fx = ""

    if state == "hover":
        if tname == "lapis_gold":
            bg0, bg1 = "#2E4A8E", "#1A2E62"
        elif tname == "obsidian_crimson":
            bg0, bg1 = "#5A1D2C", "#2C0E17"
        else:
            bg0, bg1 = "#6B5037", "#443020"
        hi = "#FFF7CC"
        gem = gem_hi
        top_rim, bot_rim = "#FFF7CC", mid
        inner_fx = f'<rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="7" fill="#FFFFFF" opacity="0.18"/>'
    elif state == "pressed":
        if tname == "lapis_gold":
            bg0, bg1 = "#090F22", "#060A17"
        elif tname == "obsidian_crimson":
            bg0, bg1 = "#0B0609", "#050305"
        else:
            bg0, bg1 = "#1A120D", "#100B08"
        dy = 2
        top_rim, bot_rim = "#09090D", mid
        hi, lo = lo, mid
        inner_fx = (
            f'<rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="10" fill="#000000" opacity="0.68"/>'
            f'<rect x="{5+m}" y="{5+m}" width="6" height="{h-10-2*m}" fill="#000000" opacity="0.45"/>'
        )
    elif state == "disabled":
        bg0, bg1 = "#2A2C34", "#1C1E25"
        hi, mid, lo = "#7A7E8B", "#525662", "#32353E"
        top_rim, bot_rim = "#646874", "#282A32"
        gem = "#585C68"
    elif state == "tray":
        bg0, bg1 = "#0A0C14", "#04060B"
        top_rim, bot_rim = lo, hi
        # 4 clearly visible recessed tetrahedral-dice wells!
        wells = []
        for wx in (44, 100, 156, 212):
            wy = h // 2
            wells.append(
                f'<circle cx="{wx}" cy="{wy}" r="20" fill="#05060A" stroke="{lo}" stroke-width="2.2"/>'
                f'<path d="M{wx-17},{wy-5} A18,18 0 0,1 {wx+17},{wy-5}" fill="none" stroke="#000000" stroke-width="3.5"/>'
                f'<path d="M{wx-15},{wy+9} A18,18 0 0,0 {wx+15},{wy+9}" fill="none" stroke="{hi}" stroke-width="1.8" opacity="0.72"/>'
                f'<polygon points="{wx},{wy-12} {wx+11},{wy+8} {wx-11},{wy+8}" fill="#121622" stroke="{mid}" stroke-width="1.5" opacity="0.9"/>'
                f'<circle cx="{wx}" cy="{wy-9}" r="2.2" fill="{hi}" opacity="0.75"/>'
            )
        inner_fx = "".join(wells)
        # Sculpted Mesopotamian stepped-ziggurat corners (fill_ratio ~ 0.91 <= 0.93)
        outer_poly = (
            f"20,2 {w-20},2 {w-20},9 {w-10},9 {w-10},16 {w-2},16 "
            f"{w-2},{h-16} {w-10},{h-16} {w-10},{h-9} {w-20},{h-9} {w-20},{h-2} "
            f"20,{h-2} 20,{h-9} 10,{h-9} 10,{h-16} 2,{h-16} "
            f"2,16 10,16 10,9 20,9"
        )
        inner_poly = (
            f"22,6 {w-22},6 {w-22},12 {w-14},12 {w-14},19 {w-6},19 "
            f"{w-6},{h-19} {w-14},{h-19} {w-14},{h-12} {w-22},{h-12} {w-22},{h-6} "
            f"22,{h-6} 22,{h-12} 14,{h-12} 14,{h-19} 6,{h-19} "
            f"6,19 14,19 14,12 22,12"
        )
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
          <defs>
            <linearGradient id="bg_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{bg0}"/>
              <stop offset="100%" stop-color="{bg1}"/>
            </linearGradient>
            <linearGradient id="rim_{uid}" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="{top_rim}"/>
              <stop offset="52%" stop-color="{mid}"/>
              <stop offset="100%" stop-color="{bot_rim}"/>
            </linearGradient>
          </defs>
          <polygon points="{outer_poly}" fill="url(#rim_{uid})" stroke="{out}" stroke-width="2"/>
          <polygon points="{inner_poly}" fill="url(#bg_{uid})" stroke="{out}" stroke-width="1.6"/>
          <line x1="24" y1="4" x2="{w-24}" y2="4" stroke="{hi}" stroke-width="1.2" opacity="0.7"/>
          <line x1="24" y1="{h-4}" x2="{w-24}" y2="{h-4}" stroke="{lo}" stroke-width="1.2" opacity="0.8"/>
          {inner_fx}
          <circle cx="15" cy="{h//2}" r="2.5" fill="{gem}" stroke="{out}" stroke-width="1"/>
          <circle cx="{w-15}" cy="{h//2}" r="2.5" fill="{gem}" stroke="{out}" stroke-width="1"/>
        </svg>
        """

    # Theme-distinct carved reliefs & corner ornaments
    ornament = ""
    if tname == "lapis_gold":
        # Carved Mesopotamian meander corner brackets
        ornament = (
            f'<path d="M{9+m},{12+m+dy} h10 v6 h-5 v-3" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0.85"/>'
            f'<path d="M{w-9-m},{12+m+dy} h-10 v6 h5 v-3" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0.85"/>'
            f'<path d="M{9+m},{h-12-m} h10 v-6 h-5 v3" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0.75"/>'
            f'<path d="M{w-9-m},{h-12-m} h-10 v-6 h5 v3" fill="none" stroke="{hi}" stroke-width="1.6" opacity="0.75"/>'
        )
        if w >= 88 and h >= 88:
            ornament += f'<rect x="11" y="11" width="{w-22}" height="{h-22}" fill="none" stroke="{mid}" stroke-width="1.2" opacity="0.55"/>'
    elif tname == "obsidian_crimson":
        # Serrated royal Assyrian trim teeth along top/bottom + diamond corner clasps
        teeth = []
        for tx in range(28, w - 28, 16):
            teeth.append(f'<polygon points="{tx},{5+m+dy} {tx+4},{9+m+dy} {tx+8},{5+m+dy}" fill="{mid}" opacity="0.8"/>')
            teeth.append(f'<polygon points="{tx},{h-5-m} {tx+4},{h-9-m} {tx+8},{h-5-m}" fill="{mid}" opacity="0.7"/>')
        ornament = "".join(teeth) + (
            f'<polygon points="{8+m},{8+m+dy} {14+m},{8+m+dy} {8+m},{14+m+dy}" fill="{hi}" opacity="0.85"/>'
            f'<polygon points="{w-8-m},{8+m+dy} {w-14-m},{8+m+dy} {w-8-m},{14+m+dy}" fill="{hi}" opacity="0.85"/>'
        )
    else:  # sandstone_bronze
        # Carved mudbrick course notches + bronze corner rivets
        notches = []
        for nx in range(24, w - 24, 24):
            notches.append(f'<rect x="{nx}" y="{4+m+dy}" width="10" height="3" fill="{lo}" opacity="0.75"/>')
            notches.append(f'<rect x="{nx}" y="{h-7-m}" width="10" height="3" fill="{lo}" opacity="0.75"/>')
        ornament = "".join(notches) + f'<rect x="8" y="8" width="{w-16}" height="{h-16}" fill="none" stroke="{mid}" stroke-width="1" stroke-dasharray="6 4" opacity="0.5"/>'

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
      <defs>
        <linearGradient id="bg_{uid}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{bg0}"/>
          <stop offset="100%" stop-color="{bg1}"/>
        </linearGradient>
        <linearGradient id="rim_{uid}" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{top_rim}"/>
          <stop offset="52%" stop-color="{mid}"/>
          <stop offset="100%" stop-color="{bot_rim}"/>
        </linearGradient>
      </defs>
      <polygon points="{4+m},{1+m} {w-4-m},{1+m} {w-1-m},{4+m} {w-1-m},{h-4-m} {w-4-m},{h-1-m} {4+m},{h-1-m} {1+m},{h-4-m} {1+m},{4+m}"
               fill="url(#rim_{uid})" stroke="{out}" stroke-width="2"/>
      <rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="{h-10-2*m}" rx="2" fill="url(#bg_{uid})" stroke="{out}" stroke-width="1.6"/>
      <line x1="{6+m}" y1="{3+m}" x2="{w-6-m}" y2="{3+m}" stroke="{top_rim}" stroke-width="1.4" opacity="0.9"/>
      <line x1="{6+m}" y1="{h-3-m}" x2="{w-6-m}" y2="{h-3-m}" stroke="{bot_rim}" stroke-width="1.4" opacity="0.9"/>
      {inner_fx}
      {ornament}
      <circle cx="{6+m}" cy="{6+m+dy}" r="2.4" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <circle cx="{w-6-m}" cy="{6+m+dy}" r="2.4" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <circle cx="{6+m}" cy="{h-6-m}" r="2.4" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <circle cx="{w-6-m}" cy="{h-6-m}" r="2.4" fill="{gem}" stroke="{out}" stroke-width="1"/>
    </svg>
    """


def _theme_bar_v2_svg(w: int, h: int, tname: str, p: dict[str, str], is_fill: bool, uid: str) -> str:
    if not is_fill:
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
          <defs>
            <linearGradient id="bb_rim_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{p['bevel_hi']}"/><stop offset="50%" stop-color="{p['bevel_mid']}"/><stop offset="100%" stop-color="{p['bevel_lo']}"/>
            </linearGradient>
            <linearGradient id="bb_in_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#05070D"/><stop offset="100%" stop-color="{p['bg1']}"/>
            </linearGradient>
          </defs>
          <!-- Carved Mesopotamian stepped bar frame with raised endcaps & recessed channel -->
          <polygon points="4,1 {w-4},1 {w-1},4 {w-1},{h-4} {w-4},{h-1} 4,{h-1} 1,{h-4} 1,4"
                   fill="url(#bb_rim_{uid})" stroke="{p['outline']}" stroke-width="1.8"/>
          <rect x="2" y="3" width="12" height="{h-6}" rx="1.5" fill="{p['bevel_lo']}" stroke="{p['outline']}" stroke-width="1"/>
          <rect x="{w-14}" y="3" width="12" height="{h-6}" rx="1.5" fill="{p['bevel_lo']}" stroke="{p['outline']}" stroke-width="1"/>
          <polygon points="8,{h//2-4} 12,{h//2} 8,{h//2+4} 4,{h//2}" fill="{p['gem']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <polygon points="{w-8},{h//2-4} {w-4},{h//2} {w-8},{h//2+4} {w-12},{h//2}" fill="{p['gem']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <rect x="16" y="4" width="{w-32}" height="{h-8}" rx="1.5" fill="url(#bb_in_{uid})" stroke="{p['outline']}" stroke-width="1.3"/>
          <rect x="17" y="4.5" width="{w-34}" height="4" fill="#000000" opacity="0.65"/>
          <line x1="17" y1="{h-4.5}" x2="{w-17}" y2="{h-4.5}" stroke="{p['bevel_hi']}" stroke-width="1" opacity="0.5"/>
          <polygon points="{w//3-3},1 {w//3+3},1 {w//3},5" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.8"/>
          <polygon points="{w//3-3},{h-1} {w//3+3},{h-1} {w//3},{h-5}" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.8"/>
          <polygon points="{(2*w)//3-3},1 {(2*w)//3+3},1 {(2*w)//3},5" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.8"/>
          <polygon points="{(2*w)//3-3},{h-1} {(2*w)//3+3},{h-1} {(2*w)//3},{h-5}" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.8"/>
        </svg>
        """
    # Cohesive theme-matched gradients WITHOUT baked 1/3 vertical dividers!
    grad_map = {
        "lapis_gold": ("#1C4BA6", "#3988E0", "#F5CB5C"),
        "obsidian_crimson": ("#7A1426", "#D93246", "#F7A442"),
        "sandstone_bronze": ("#1C788A", "#46B8C8", "#EAB95E"),
    }
    c0, c1, c2 = grad_map[tname]
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
      <defs>
        <linearGradient id="bf2_{uid}" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="{c0}"/><stop offset="58%" stop-color="{c1}"/><stop offset="100%" stop-color="{c2}"/>
        </linearGradient>
      </defs>
      <rect x="0" y="3" width="{w}" height="{h-6}" rx="2" fill="url(#bf2_{uid})"/>
      <rect x="0" y="3" width="{w}" height="4" fill="#FFFFFF" opacity="0.34"/>
      <rect x="0" y="{h-6}" width="{w}" height="3" fill="#000000" opacity="0.28"/>
    </svg>
    """


def _theme_star_v2_svg(filled: bool, p: dict[str, str]) -> str:
    """256x256 crisp high-contrast 8-point Mesopotamian solar star cleanly inside [2,29] of 32x32."""
    pts = []
    for i in range(16):
        ang = i * math.pi / 8.0 - math.pi / 2.0
        r = 86.0 if (i % 2 == 0) else 36.0
        pts.append(f"{128 + math.cos(ang)*r:.1f},{128 + math.sin(ang)*r:.1f}")
    poly = " ".join(pts)
    if filled:
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
          <polygon points="{poly}" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="12" stroke-linejoin="round"/>
          <circle cx="128" cy="128" r="24" fill="{p['gem_hi']}" stroke="{p['bevel_lo']}" stroke-width="9"/>
        </svg>
        """
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      <polygon points="{poly}" fill="#3E414F" stroke="{p['bevel_mid']}" stroke-width="12" stroke-linejoin="round"/>
      <circle cx="128" cy="128" r="22" fill="#20222C" stroke="{p['bevel_lo']}" stroke-width="9"/>
    </svg>
    """


def _theme_skull_v2_svg(p: dict[str, str]) -> str:
    """256x256 crisp high-contrast skull with defined jaw & 3 distinct teeth for 32x32 binary-alpha pixelization."""
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      <path d="M52,114 C52,58 84,32 128,32 C172,32 204,58 204,114 C204,144 188,162 172,172 L172,218 L84,218 L84,172 C68,162 52,144 52,114 Z"
            fill="{p['skull_bone']}" stroke="{p['outline']}" stroke-width="14"/>
      <!-- Cranium highlight & cheek contour -->
      <path d="M74,76 C90,52 146,48 172,66" fill="none" stroke="#FFFFFF" stroke-width="12" stroke-linecap="round" opacity="0.65"/>
      <circle cx="94" cy="108" r="24" fill="{p['skull_eye']}" stroke="{p['outline']}" stroke-width="10"/>
      <circle cx="162" cy="108" r="24" fill="{p['skull_eye']}" stroke="{p['outline']}" stroke-width="10"/>
      <polygon points="128,128 114,158 142,158" fill="{p['outline']}"/>
      <!-- Crisp 3 distinct jaw teeth gaps -->
      <rect x="86" y="176" width="84" height="40" fill="{p['skull_bone']}" stroke="{p['outline']}" stroke-width="10"/>
      <line x1="114" y1="176" x2="114" y2="216" stroke="{p['outline']}" stroke-width="12"/>
      <line x1="142" y1="176" x2="142" y2="216" stroke="{p['outline']}" stroke-width="12"/>
    </svg>
    """


def build_ui_themes_v2(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 33 v2 theme elements with unified bezels, 4-well dice_tray, divider-free bar_fill, and binary 32x32 icons."""
    results: list[tuple[str, Path, Path]] = []
    for tname in UI_THEMES:
        p = THEME_CSS_PALETTES[tname]
        out_rgb = tuple(int(p["outline"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        layout: list[tuple[str, int, int, int, int, str]] = [
            ("panel_9slice", 0, 0, 96, 96, _theme_panel_v2_svg(96, 96, tname, p, "normal", f"{tname}_p9_2")),
            ("btn_normal", 110, 0, 192, 48, _theme_panel_v2_svg(192, 48, tname, p, "normal", f"{tname}_bn_2")),
            ("btn_hover", 316, 0, 192, 48, _theme_panel_v2_svg(192, 48, tname, p, "hover", f"{tname}_bh_2")),
            ("btn_pressed", 110, 60, 192, 48, _theme_panel_v2_svg(192, 48, tname, p, "pressed", f"{tname}_bp_2")),
            ("btn_disabled", 316, 60, 192, 48, _theme_panel_v2_svg(192, 48, tname, p, "disabled", f"{tname}_bd_2")),
            ("dice_tray", 0, 120, 256, 72, _theme_panel_v2_svg(256, 72, tname, p, "tray", f"{tname}_dt_2")),
            ("bar_bg", 270, 120, 192, 24, _theme_bar_v2_svg(192, 24, tname, p, False, f"{tname}_bb_2")),
            ("bar_fill", 270, 156, 192, 24, _theme_bar_v2_svg(192, 24, tname, p, True, f"{tname}_bf_2")),
        ]
        blocks = [
            f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;">{svg}</div>'
            for _, x, y, w, h, svg in layout
        ]
        html = f'<div style="position:relative;width:540px;height:210px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_theme_sheet_v2_{tname}.png"
        render_html_to_rgba(html, 540, 210, sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for elem, x, y, w, h, _ in layout:
            item_id = f"{tname}_{elem}"
            ep = out_dir / f"{item_id}.png"
            sheet_im.crop((x, y, x + w, y + h)).save(ep, optimize=True)
            results.append((item_id, ep, ep))

        # 32x32 crisp pixel-aligned icons rendered at 256x256 -> fixed_canvas_pixelize (0 semi_transparent_px!)
        icon_specs = [
            ("star_filled", _theme_star_v2_svg(True, p)),
            ("star_empty", _theme_star_v2_svg(False, p)),
            ("icon_skull", _theme_skull_v2_svg(p)),
        ]
        iblocks = [
            f'<div style="position:absolute;left:{idx*256}px;top:0;width:256px;height:256px;">{svg}</div>'
            for idx, (_, svg) in enumerate(icon_specs)
        ]
        ihtml = f'<div style="position:relative;width:768px;height:256px;">{"".join(iblocks)}</div>'
        isheet_p = out_dir / f"_theme_icons_v2_{tname}.png"
        render_html_to_rgba(ihtml, 768, 256, isheet_p, transparent=True)
        isheet_im = Image.open(isheet_p).convert("RGBA")
        for idx, (elem, _) in enumerate(icon_specs):
            item_id = f"{tname}_{elem}"
            cp = out_dir / f"{item_id}_concept.png"
            ep = out_dir / f"{item_id}.png"
            crop = isheet_im.crop((idx * 256, 0, (idx + 1) * 256, 256))
            crop.save(cp, optimize=True)
            px_im = fixed_canvas_pixelize(crop, 32, 32, colors=16, alpha_thresh=0.45, outline_rgb=out_rgb, min_component=1)
            px_im.save(ep, optimize=True)
            results.append((item_id, ep, cp))
    return results


BADGE_V2_PALETTES: dict[str, dict[str, tuple[int, int, int, int]]] = {
    "gold_lapis": {
        "rim": (244, 198, 74, 255),
        "rim_hi": (255, 240, 168, 255),
        "rim_lo": (144, 96, 22, 255),
        "bg": (22, 48, 110, 255),
        "fg": (252, 232, 148, 255),
        "acc": (218, 56, 68, 255),
        "clay": (214, 102, 62, 255),
        "clay_hi": (244, 166, 118, 255),
        "out": (22, 14, 10, 255),
    },
    "carved_stone": {
        "rim": (214, 190, 148, 255),
        "rim_hi": (248, 236, 206, 255),
        "rim_lo": (106, 86, 60, 255),
        "bg": (44, 34, 26, 255),
        "fg": (252, 238, 204, 255),
        "acc": (76, 208, 226, 255),
        "clay": (204, 106, 68, 255),
        "clay_hi": (240, 164, 122, 255),
        "out": (20, 14, 10, 255),
    },
}


def _badge_v2_highres_svg(cls: str, st: dict[str, tuple[int, int, int, int]], is_stone: bool) -> str:
    def hx(rgba: tuple[int, int, int, int]) -> str:
        return f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}"

    rim, rim_hi, rim_lo = hx(st["rim"]), hx(st["rim_hi"]), hx(st["rim_lo"])
    bg, fg, acc, out = hx(st["bg"]), hx(st["fg"]), hx(st["acc"]), hx(st["out"])
    clay, clay_hi = hx(st["clay"]), hx(st["clay_hi"])

    if cls == "unclassed":
        # Warm terracotta Sumerian clay amphora with wide flared neck, belly band & bold handles
        emblem = (
            f'<circle cx="78" cy="122" r="20" fill="none" stroke="{clay_hi}" stroke-width="13"/>'
            f'<circle cx="178" cy="122" r="20" fill="none" stroke="{clay_hi}" stroke-width="13"/>'
            f'<ellipse cx="128" cy="156" rx="50" ry="46" fill="{clay}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="82" y="148" width="92" height="16" fill="{clay_hi}" stroke="{out}" stroke-width="7"/>'
            f'<rect x="104" y="80" width="48" height="36" fill="{clay}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="82,66 174,66 160,88 96,88" fill="{clay_hi}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "mason":
        # Upright bronze chisel + heavy carving mallet on left, stepped limestone ziggurat block on right
        emblem = (
            f'<rect x="122" y="156" width="80" height="40" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="138" y="124" width="52" height="34" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="152" y="96" width="28" height="30" fill="{rim_hi}" stroke="{out}" stroke-width="9"/>'
            f'<rect x="64" y="64" width="48" height="22" rx="4" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<rect x="74" y="86" width="28" height="84" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="72,170 104,170 88,200" fill="{fg}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "brewer":
        # Chunky Sumerian clay beer vat with tall golden foam crown + diagonal bent reed straw
        emblem = (
            f'<circle cx="74" cy="150" r="19" fill="none" stroke="{fg}" stroke-width="13"/>'
            f'<circle cx="182" cy="150" r="19" fill="none" stroke="{fg}" stroke-width="13"/>'
            f'<polygon points="84,114 172,114 162,196 94,196" fill="{clay}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="86" y="146" width="84" height="16" fill="{clay_hi}" stroke="{out}" stroke-width="6"/>'
            f'<ellipse cx="128" cy="100" rx="44" ry="22" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'<polyline points="122,102 144,68 188,60" fill="none" stroke="{acc}" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    elif cls == "diviner":
        # 8-point Ishtar star framed inside circular bronze astrolabe ring (distinct from UI star_filled!)
        pts = []
        for i in range(16):
            ang = i * math.pi / 8.0 - math.pi / 2.0
            r = 56 if i % 2 == 0 else 22
            pts.append(f"{128 + math.cos(ang)*r:.1f},{128 + math.sin(ang)*r:.1f}")
        emblem = (
            f'<circle cx="128" cy="128" r="76" fill="none" stroke="{acc}" stroke-width="13"/>'
            f'<circle cx="128" cy="128" r="76" fill="none" stroke="{out}" stroke-width="4"/>'
            f'<polygon points="{" ".join(pts)}" fill="{fg}" stroke="{out}" stroke-width="8"/>'
            f'<circle cx="128" cy="128" r="16" fill="{acc}" stroke="{out}" stroke-width="6"/>'
        )
    elif cls == "priest":
        # Swinging Mesopotamian bronze temple censer on V-chains + dark-crimson Ur rose ember glow
        emblem = (
            f'<line x1="128" y1="54" x2="78" y2="122" stroke="{fg}" stroke-width="10" stroke-linecap="round"/>'
            f'<line x1="128" y1="54" x2="178" y2="122" stroke="{fg}" stroke-width="10" stroke-linecap="round"/>'
            f'<circle cx="128" cy="54" r="12" fill="{fg}" stroke="{out}" stroke-width="7"/>'
            f'<ellipse cx="128" cy="116" rx="28" ry="20" fill="{acc}" stroke="{out}" stroke-width="8"/>'
            f'<path d="M72,124 L184,124 L164,178 L92,178 Z" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="108" y="178" width="40" height="20" fill="{fg}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "warrior":
        # Bold Mesopotamian recurve war bow + bright bowstring + diagonal crimson-fletched spear-arrow
        emblem = (
            f'<line x1="88" y1="62" x2="88" y2="194" stroke="{rim_hi}" stroke-width="10"/>'
            f'<path d="M88,58 Q166,102 128,128 Q166,154 88,198" fill="none" stroke="{fg}" stroke-width="18" stroke-linecap="round"/>'
            f'<line x1="60" y1="128" x2="178" y2="128" stroke="{rim_hi}" stroke-width="14"/>'
            f'<polygon points="62,114 82,128 62,142" fill="{acc}" stroke="{out}" stroke-width="6"/>'
            f'<polygon points="208,128 164,98 164,158" fill="{acc}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "farmer":
        # Sharp curved crescent bronze sickle + tall tied golden wheat sheaf with grain ears
        emblem = (
            f'<path d="M74,160 C52,108 76,62 128,56 C112,86 106,120 110,154 Z" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="72" y="156" width="30" height="46" rx="5" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="142,202 188,202 178,134 152,134" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="132,68 198,68 180,132 150,132" fill="{rim_hi}" stroke="{out}" stroke-width="9"/>'
            f'<rect x="144" y="124" width="42" height="18" fill="{acc}" stroke="{out}" stroke-width="8"/>'
        )
    elif cls == "scribe":
        # Cuneiform clay tablet with wedge strokes + bold upright reed stylus with crimson collar
        emblem = (
            f'<rect x="58" y="62" width="102" height="132" rx="10" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<polygon points="78,94 98,86 98,102" fill="{acc}"/><line x1="94" y1="94" x2="144" y2="94" stroke="{bg}" stroke-width="11"/>'
            f'<polygon points="78,128 98,120 98,136" fill="{acc}"/><line x1="94" y1="128" x2="144" y2="128" stroke="{bg}" stroke-width="11"/>'
            f'<polygon points="78,162 98,154 98,170" fill="{acc}"/><line x1="94" y1="162" x2="132" y2="162" stroke="{bg}" stroke-width="11"/>'
            f'<rect x="168" y="56" width="26" height="114" rx="5" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="166,170 196,170 181,206" fill="{rim_hi}" stroke="{out}" stroke-width="8"/>'
        )
    else:  # king: Mesopotamian Double-Horned Divine Crown + Radiant Ur Solar Disc (NO European 3-point crown!)
        emblem = (
            f'<path d="M54,76 C48,138 78,174 128,174 C178,174 208,138 202,76 C186,112 162,132 128,132 C94,132 70,112 54,76 Z" '
            f'fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<path d="M74,104 C72,140 94,158 128,158 C162,158 184,140 182,104 C166,126 148,136 128,136 C108,136 90,126 74,104 Z" '
            f'fill="{rim_hi}" stroke="{out}" stroke-width="8"/>'
            f'<rect x="82" y="156" width="92" height="38" rx="4" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<circle cx="128" cy="92" r="34" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<circle cx="128" cy="92" r="15" fill="{rim_hi}"/>'
        )

    stone_extra = (
        f'<polyline points="20,80 80,20 176,20 236,80" fill="none" stroke="{rim_hi}" stroke-width="10"/>'
        f'<polygon points="88,42 168,42 214,88 214,168 168,214 88,214 42,168 42,88" fill="{bg}" stroke="{rim_lo}" stroke-width="12"/>'
        if is_stone else
        f'<polyline points="20,176 20,80 80,20 176,20" fill="none" stroke="{rim_hi}" stroke-width="11"/>'
        f'<polygon points="88,42 168,42 214,88 214,168 168,214 88,214 42,168 42,88" fill="{bg}" stroke="{rim_lo}" stroke-width="12"/>'
        f'<polygon points="94,48 162,48 208,94 208,162 162,208 94,208 48,162 48,94" fill="none" stroke="{rim}" stroke-width="6" opacity="0.65"/>'
        f'<circle cx="128" cy="30" r="8" fill="{acc}" stroke="{out}" stroke-width="4"/>'
        f'<circle cx="128" cy="226" r="8" fill="{acc}" stroke="{out}" stroke-width="4"/>'
        f'<circle cx="30" cy="128" r="8" fill="{acc}" stroke="{out}" stroke-width="4"/>'
        f'<circle cx="226" cy="128" r="8" fill="{acc}" stroke="{out}" stroke-width="4"/>'
    )

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      <polygon points="80,20 176,20 236,80 236,176 176,236 80,236 20,176 20,80"
               fill="{rim}" stroke="{out}" stroke-width="10"/>
      {stone_extra}
      {emblem}
    </svg>
    """


def build_badges_v2(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 18 v2 octagonal badges (32x32 binary-alpha pixel art with pure Mesopotamian iconography)."""
    results: list[tuple[str, Path, Path]] = []
    for sname in BADGE_STYLES:
        st = BADGE_V2_PALETTES[sname]
        is_stone = (sname == "carved_stone")
        blocks = [
            f'<div style="position:absolute;left:{idx*256}px;top:0;width:256px;height:256px;">'
            f'{_badge_v2_highres_svg(cls, st, is_stone)}</div>'
            for idx, cls in enumerate(CLASSES_9)
        ]
        html = f'<div style="position:relative;width:{256*9}px;height:256px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_badge_sheet_v2_{sname}.png"
        render_html_to_rgba(html, 256 * 9, 256, sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for idx, cls in enumerate(CLASSES_9):
            item_id = f"{sname}_badge_{cls}"
            concept_p = out_dir / f"{item_id}_concept.png"
            out_p = out_dir / f"{item_id}.png"
            crop = sheet_im.crop((idx * 256, 0, (idx + 1) * 256, 256))
            crop.save(concept_p, optimize=True)
            px_im = fixed_canvas_pixelize(
                crop, 32, 32, colors=16, alpha_thresh=0.45, outline_rgb=st["out"][:3], min_component=1
            )
            px_im.save(out_p, optimize=True)
            results.append((item_id, out_p, concept_p))
    return results


def _vfx_v2_frame_svg(event: str, f: int, p: dict[str, str]) -> str:
    """256x256 SVG for frame f in 0..5 with true anticipation -> build -> peak impact -> dissipation arcs."""
    cx, cy = 128.0, 128.0
    pri, sec, core, stone, stone_lo, acc, out = (
        p["pri"], p["sec"], p["core"], p["stone"], p["stone_lo"], p["acc"], p["out"]
    )
    body = ""

    if event == "wall_place":
        if f == 0:
            # Anticipation: ground fissure crack & tremor pebbles
            body += (
                f'<path d="M52,210 L108,204 L148,214 L204,206" fill="none" stroke="{pri}" stroke-width="10" stroke-linecap="round"/>'
                f'<polygon points="84,202 96,192 108,204" fill="{stone}" stroke="{out}" stroke-width="5"/>'
                f'<polygon points="154,204 168,190 180,204" fill="{stone}" stroke="{out}" stroke-width="5"/>'
            )
        else:
            heights = {1: 88, 2: 146, 3: 152, 4: 150, 5: 148}
            h = heights[f]
            top = 218 - h
            body += (
                f'<rect x="78" y="{top}" width="100" height="{h}" fill="{stone}" stroke="{out}" stroke-width="10"/>'
                f'<polygon points="92,{top} 164,{top} 152,{top-18} 104,{top-18}" fill="{stone}" stroke="{out}" stroke-width="8"/>'
                f'<rect x="92" y="{top+18}" width="72" height="22" fill="{stone_lo}"/>'
            )
            if f in (1, 2):
                # Slamming angular dust chunks
                for dx, dy, sz in ((-66, -18, 20), (66, -16, 20), (-54, -44, 14), (54, -42, 14)):
                    body += f'<polygon points="{128+dx-sz},{210+dy} {128+dx},{210+dy-sz} {128+dx+sz},{210+dy}" fill="{core}" stroke="{stone_lo}" stroke-width="5"/>'
            if f == 3:
                # Peak seal flash
                body += (
                    f'<polygon points="128,{top+8} 146,{top+34} 128,{top+60} 110,{top+34}" fill="{core}" stroke="{pri}" stroke-width="8"/>'
                    f'<ellipse cx="128" cy="218" rx="82" ry="12" fill="none" stroke="{pri}" stroke-width="8"/>'
                )
            elif f == 4:
                body += f'<ellipse cx="128" cy="218" rx="92" ry="10" fill="none" stroke="{sec}" stroke-width="6"/>'
                body += f'<circle cx="62" cy="186" r="8" fill="{pri}"/><circle cx="194" cy="186" r="8" fill="{pri}"/>'
            elif f == 5:
                body += f'<rect x="66" y="214" width="124" height="10" rx="4" fill="{stone_lo}" stroke="{out}" stroke-width="4"/>'

    elif event == "wall_break":
        if f == 0:
            # Cracked stele anticipation
            body += (
                f'<rect x="78" y="68" width="100" height="148" fill="{stone}" stroke="{out}" stroke-width="10"/>'
                f'<path d="M128,68 L114,118 L142,150 L122,216" fill="none" stroke="{core}" stroke-width="10"/>'
            )
        elif f == 1:
            # Splitting halves + central flash
            body += (
                f'<polygon points="72,72 122,72 114,214 66,214" transform="rotate(-8 94 142)" fill="{stone}" stroke="{out}" stroke-width="9"/>'
                f'<polygon points="134,72 184,72 190,214 142,214" transform="rotate(8 160 142)" fill="{stone}" stroke="{out}" stroke-width="9"/>'
                f'<polygon points="128,84 144,118 178,128 144,138 128,172 112,138 78,128 112,118" fill="{core}" stroke="{pri}" stroke-width="8"/>'
            )
        elif f in (2, 3):
            # Peak shatter: jagged polygonal rubble flying outward
            r = 46 if f == 2 else 74
            if f == 2:
                body += f'<polygon points="128,66 150,110 194,128 150,146 128,190 106,146 62,128 106,110" fill="{core}" stroke="{pri}" stroke-width="9"/>'
            for idx, deg in enumerate((25, 72, 125, 168, 212, 260, 305, 345)):
                ang = math.radians(deg)
                px, py = cx + math.cos(ang)*r, cy + math.sin(ang)*r
                sz = 20 if idx % 2 == 0 else 15
                col = pri if (f == 2 and idx % 2 == 0) else stone
                body += f'<polygon points="{px-sz:.1f},{py:.1f} {px+sz*0.4:.1f},{py-sz:.1f} {px+sz:.1f},{py+sz*0.6:.1f} {px-sz*0.5:.1f},{py+sz*0.9:.1f}" fill="{col}" stroke="{out}" stroke-width="6"/>'
        elif f == 4:
            for deg in (20, 75, 130, 195, 250, 315):
                ang = math.radians(deg)
                px, py = cx + math.cos(ang)*88, cy + math.sin(ang)*84
                body += f'<polygon points="{px-11:.1f},{py:.1f} {px+9:.1f},{py-9:.1f} {px+6:.1f},{py+10:.1f}" fill="{stone}" stroke="{out}" stroke-width="5"/>'
        else:
            for deg in (35, 110, 210, 300):
                ang = math.radians(deg)
                px, py = cx + math.cos(ang)*94, cy + math.sin(ang)*88
                body += f'<rect x="{px-6:.1f}" y="{py-6:.1f}" width="12" height="12" fill="{sec}" stroke="{out}" stroke-width="4"/>'

    elif event == "snipe_arrow":
        if f == 0:
            body += (
                f'<path d="M44,82 Q76,128 44,174" fill="none" stroke="{pri}" stroke-width="12" stroke-linecap="round"/>'
                f'<polygon points="84,128 52,108 52,148" fill="{core}" stroke="{out}" stroke-width="7"/>'
            )
        elif f in (1, 2):
            xh = 148 if f == 1 else 198
            xt = 36 if f == 1 else 68
            body += (
                f'<line x1="{xt}" y1="128" x2="{xh}" y2="128" stroke="{sec}" stroke-width="20" stroke-linecap="round"/>'
                f'<line x1="{xt+14}" y1="128" x2="{xh}" y2="128" stroke="{core}" stroke-width="9"/>'
                f'<polygon points="{xh+24},128 {xh-14},104 {xh-14},152" fill="{pri}" stroke="{out}" stroke-width="8"/>'
                f'<line x1="{xt-10}" y1="106" x2="{xt+44}" y2="106" stroke="{pri}" stroke-width="6"/>'
                f'<line x1="{xt-10}" y1="150" x2="{xt+44}" y2="150" stroke="{pri}" stroke-width="6"/>'
            )
        elif f == 3:
            # Peak cross-star impact at right (184, 128)
            body += (
                f'<line x1="90" y1="128" x2="184" y2="128" stroke="{pri}" stroke-width="12"/>'
                f'<polygon points="184,56 198,114 232,128 198,142 184,200 170,142 136,128 170,114" fill="{core}" stroke="{out}" stroke-width="8"/>'
                f'<circle cx="184" cy="128" r="34" fill="none" stroke="{pri}" stroke-width="9"/>'
            )
        elif f == 4:
            body += f'<circle cx="184" cy="128" r="46" fill="none" stroke="{pri}" stroke-width="9"/>'
            for deg in range(0, 360, 60):
                ang = math.radians(deg)
                x0, y0 = 184 + math.cos(ang)*28, 128 + math.sin(ang)*28
                x1, y1 = 184 + math.cos(ang)*52, 128 + math.sin(ang)*52
                body += f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{core}" stroke-width="8" stroke-linecap="round"/>'
        else:
            for deg in (30, 140, 220, 320):
                ang = math.radians(deg)
                px, py = 184 + math.cos(ang)*44, 128 + math.sin(ang)*44
                body += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="{sec}" stroke="{out}" stroke-width="4"/>'

    elif event == "brew_buff":
        if f == 0:
            body += (
                f'<ellipse cx="128" cy="196" rx="58" ry="18" fill="{pri}" stroke="{out}" stroke-width="8"/>'
                f'<circle cx="104" cy="182" r="10" fill="{core}" stroke="{out}" stroke-width="5"/>'
                f'<circle cx="152" cy="184" r="9" fill="{core}" stroke="{out}" stroke-width="5"/>'
            )
        elif f in (1, 2):
            ym = 152 if f == 1 else 112
            body += (
                f'<path d="M84,202 Q72,{ym} 102,{ym-34}" fill="none" stroke="{sec}" stroke-width="14" stroke-linecap="round"/>'
                f'<path d="M172,202 Q184,{ym} 154,{ym-34}" fill="none" stroke="{pri}" stroke-width="14" stroke-linecap="round"/>'
                f'<circle cx="128" cy="{ym-16}" r="18" fill="{core}" stroke="{out}" stroke-width="7"/>'
                f'<circle cx="96" cy="{ym+12}" r="13" fill="{pri}" stroke="{out}" stroke-width="6"/>'
                f'<circle cx="160" cy="{ym+8}" r="13" fill="{pri}" stroke="{out}" stroke-width="6"/>'
            )
        elif f == 3:
            # Peak effervescent splash crown (well inside top margin y>=48)
            body += (
                f'<polygon points="128,48 140,84 176,94 140,104 128,140 116,104 80,94 116,84" fill="{core}" stroke="{pri}" stroke-width="8"/>'
                f'<circle cx="84" cy="134" r="15" fill="{pri}" stroke="{out}" stroke-width="6"/>'
                f'<circle cx="172" cy="130" r="15" fill="{pri}" stroke="{out}" stroke-width="6"/>'
                f'<circle cx="128" cy="176" r="12" fill="{sec}" stroke="{out}" stroke-width="6"/>'
            )
        elif f == 4:
            for px, py, r in ((92, 76, 12), (164, 72, 12), (128, 60, 14), (108, 122, 10), (148, 118, 10)):
                body += f'<circle cx="{px}" cy="{py}" r="{r}" fill="{pri}" stroke="{out}" stroke-width="5"/>'
        else:
            for px, py in ((96, 62), (160, 66), (128, 54)):
                body += f'<circle cx="{px}" cy="{py}" r="8" fill="{core}" stroke="{out}" stroke-width="4"/>'

    elif event == "brew_debuff":
        if f in (0, 1):
            r = 34 if f == 0 else 52
            for i in range(2):
                a0 = math.radians(f * 45 + i * 180)
                a1 = a0 + math.radians(135)
                x0, y0 = cx + r*math.cos(a0), cy + r*math.sin(a0)
                x1, y1 = cx + r*math.cos(a1), cy + r*math.sin(a1)
                body += f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{acc}" stroke-width="15" stroke-linecap="round"/>'
        elif f in (2, 3):
            # Peak dizzy splash + staggered bubbles
            for i, r in enumerate((38, 72)):
                a0 = math.radians(f * 60 + i * 120)
                a1 = a0 + math.radians(150)
                x0, y0 = cx + r*math.cos(a0), cy + r*math.sin(a0)
                x1, y1 = cx + r*math.cos(a1), cy + r*math.sin(a1)
                body += f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{acc if i==0 else sec}" stroke-width="15" stroke-linecap="round"/>'
            for bx, by, br in ((-54, -46, 14), (58, -32, 12), (-42, 54, 13), (52, 48, 15)):
                body += f'<circle cx="{cx+bx}" cy="{cy+by}" r="{br}" fill="{acc}" stroke="{out}" stroke-width="6"/>'
        elif f == 4:
            for deg in (20, 140, 260):
                ang = math.radians(deg)
                x0, y0 = cx + 82*math.cos(ang), cy + 82*math.sin(ang)
                x1, y1 = cx + 82*math.cos(ang+0.8), cy + 82*math.sin(ang+0.8)
                body += f'<path d="M{x0:.1f},{y0:.1f} A82,82 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{sec}" stroke-width="11" stroke-linecap="round"/>'
        else:
            for bx, by in ((-62, -20), (54, 42), (-24, 68)):
                body += f'<circle cx="{cx+bx}" cy="{cy+by}" r="8" fill="{acc}" stroke="{out}" stroke-width="4"/>'

    elif event == "fake_rosette":
        if f == 0:
            # Closed rosebud
            body += f'<polygon points="128,84 154,128 128,166 102,128" fill="{pri}" stroke="{out}" stroke-width="9"/>'
        elif f in (1, 2):
            # Blooming 8-petal Ur rosette
            r = 52 if f == 1 else 78
            for i in range(8):
                ang = i * 45 + (0 if f == 1 else 12)
                body += (
                    f'<g transform="translate(128,128) rotate({ang})">'
                    f'<path d="M0,-18 C16,-40 12,-{r*0.8:.1f} 0,-{r} C-12,-{r*0.8:.1f} -16,-40 0,-18Z" fill="{pri}" stroke="{out}" stroke-width="7"/>'
                    f'</g>'
                )
            body += f'<circle cx="128" cy="128" r="{20 if f==1 else 26}" fill="{core}" stroke="{out}" stroke-width="7"/>'
        else:
            # Scattering CURVED WITHERED PETALS (crescent/teardrop shapes, NOT dots!)
            r = 66 + (f - 3) * 18
            sc = 1.0 - (f - 3) * 0.25
            for i in range(6):
                ang = i * 60 + f * 20
                rad = math.radians(ang)
                px, py = cx + math.cos(rad)*r, cy + math.sin(rad)*r
                pw, ph = 24 * sc, 12 * sc
                body += (
                    f'<g transform="translate({px:.1f},{py:.1f}) rotate({ang+40})">'
                    f'<path d="M-{pw:.1f},0 Q0,-{ph*1.5:.1f} {pw:.1f},0 Q0,-{ph*0.4:.1f} -{pw:.1f},0 Z" fill="{pri if i%2==0 else sec}" stroke="{out}" stroke-width="5"/>'
                    f'</g>'
                )

    elif event == "reroll_gold":
        # Tetrahedral pyramid die + cuneiform glyph ring!
        angles = {0: -18, 1: 42, 2: 118, 3: 18, 4: 0, 5: 0}
        ang = angles[f]
        sc = 0.85 if f == 0 else (1.0 if f in (1, 2, 3, 4) else 0.78)
        if f in (1, 2, 3):
            ring_r = 76 if f == 2 else 66
            body += f'<circle cx="128" cy="128" r="{ring_r}" fill="none" stroke="{pri}" stroke-width="11" stroke-dasharray="32 18"/>'
        # Tetrahedral pyramid die silhouette
        body += (
            f'<g transform="translate(128,128) rotate({ang}) scale({sc})">'
            f'<polygon points="0,-54 50,38 -50,38" fill="{stone}" stroke="{out}" stroke-width="10"/>'
            f'<polygon points="0,-54 50,38 4,38" fill="{stone_lo}"/>'
            f'<polygon points="0,-54 18,-22 -18,-22" fill="{core}" stroke="{out}" stroke-width="6"/>'
            f'</g>'
        )
        if f == 4:
            # Crisp settle star flash on die tip
            body += f'<polygon points="128,44 138,70 164,78 138,86 128,112 118,86 92,78 118,70" fill="{core}" stroke="{pri}" stroke-width="7"/>'
        elif f == 5:
            body += f'<circle cx="128" cy="128" r="78" fill="none" stroke="{sec}" stroke-width="6" stroke-dasharray="14 26"/>'

    elif event == "capture_hit":
        if f == 0:
            body += f'<path d="M54,74 Q82,56 106,68" fill="none" stroke="{core}" stroke-width="14" stroke-linecap="round"/>'
        elif f in (1, 2):
            # Sweeping diagonal slash + peak central 4-point impact star-flash
            body += (
                f'<path d="M50,62 Q132,102 198,194 Q142,134 50,62 Z" fill="{pri}" stroke="{out}" stroke-width="8"/>'
                f'<line x1="60" y1="68" x2="190" y2="188" stroke="{core}" stroke-width="12" stroke-linecap="round"/>'
            )
            if f == 2:
                body += (
                    f'<polygon points="128,48 144,112 208,128 144,144 128,208 112,144 48,128 112,112" fill="{core}" stroke="{pri}" stroke-width="8"/>'
                )
        elif f in (3, 4):
            r = 64 if f == 3 else 84
            body += f'<circle cx="128" cy="128" r="{r}" fill="none" stroke="{sec}" stroke-width="{12 if f==3 else 8}"/>'
            for deg in (25, 115, 205, 295):
                rad = math.radians(deg)
                x0, y0 = cx + (r-20)*math.cos(rad), cy + (r-20)*math.sin(rad)
                x1, y1 = cx + (r+14)*math.cos(rad), cy + (r+14)*math.sin(rad)
                body += f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{core}" stroke-width="9" stroke-linecap="round"/>'
        else:
            for px, py in ((64, 72), (192, 184), (186, 68), (70, 188)):
                body += f'<circle cx="{px}" cy="{py}" r="7" fill="{pri}" stroke="{out}" stroke-width="4"/>'

    return f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">{body}</svg>'


def build_vfx_v2(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 16 v2 6-frame 384x64 pixel VFX strips with true 6-frame action arcs & 0 semi-transparent px."""
    results: list[tuple[str, Path, Path]] = []
    for sname in VFX_STYLES:
        p = VFX_CSS_PALETTES[sname]
        out_rgb = tuple(int(p["out"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        blocks = []
        for e_idx, ev in enumerate(VFX_EVENTS):
            for f in range(6):
                blocks.append(
                    f'<div style="position:absolute;left:{f*256}px;top:{e_idx*256}px;width:256px;height:256px;">'
                    f'{_vfx_v2_frame_svg(ev, f, p)}</div>'
                )
        html = f'<div style="position:relative;width:1536px;height:{256*len(VFX_EVENTS)}px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_vfx_sheet_v2_{sname}.png"
        render_html_to_rgba(html, 1536, 256 * len(VFX_EVENTS), sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for e_idx, ev in enumerate(VFX_EVENTS):
            item_id = f"vfx_{ev}_{sname}"
            concept_strip = Image.new("RGBA", (1536, 256), (0, 0, 0, 0))
            pixel_strip = Image.new("RGBA", (384, 64), (0, 0, 0, 0))
            for f in range(6):
                cell = sheet_im.crop((f * 256, e_idx * 256, (f + 1) * 256, (e_idx + 1) * 256))
                concept_strip.paste(cell, (f * 256, 0), cell)
                px_cell = fixed_canvas_pixelize(
                    cell, 64, 64, colors=16, alpha_thresh=0.42, outline_rgb=out_rgb, min_component=2
                )
                pixel_strip.paste(px_cell, (f * 64, 0), px_cell)

            concept_p = out_dir / f"{item_id}_concept.png"
            out_p = out_dir / f"{item_id}.png"
            concept_strip.save(concept_p, optimize=True)
            pixel_strip.save(out_p, optimize=True)
            results.append((item_id, out_p, concept_p))
    return results


def _build_ui_contact_for_dir(ui_dir: Path, out_png: Path, title: str, theme_tag: str = "V2") -> None:
    sheet = Image.new("RGB", (1480, 1260), (20, 22, 28))
    d = ImageDraw.Draw(sheet)
    d.text((16, 10), title, fill=(244, 224, 166))
    for i, (lbl, p) in enumerate([
        ("hud_frame (1920x1080)", ui_dir / "hud_frame.png"),
        ("camp_bg (1920x1080)", ui_dir / "camp_bg.png"),
        ("settlement_victory_bg", ui_dir / "settlement_victory_bg.png"),
        ("settlement_defeat_bg", ui_dir / "settlement_defeat_bg.png"),
    ]):
        im = Image.open(p).convert("RGBA").resize((336, 189), Image.Resampling.LANCZOS)
        x0 = 16 + i * 360
        box = Image.new("RGBA", (336, 189), (34, 36, 44, 255))
        box.alpha_composite(im)
        sheet.paste(box.convert("RGB"), (x0, 34))
        d.text((x0, 228), lbl, fill=(210, 215, 228))

    for i, (lbl, p, sz) in enumerate([
        ("banner_turn_player (512x96)", ui_dir / "banner_turn_player.png", (420, 79)),
        ("banner_turn_enemy (512x96)", ui_dir / "banner_turn_enemy.png", (420, 79)),
    ]):
        im = Image.open(p).convert("RGBA").resize(sz, Image.Resampling.LANCZOS)
        x0 = 16 + i * 450
        box = Image.new("RGBA", sz, (34, 36, 44, 255))
        box.alpha_composite(im)
        sheet.paste(box.convert("RGB"), (x0, 270))
        d.text((x0, 355), lbl, fill=(210, 215, 228))

    pf = Image.open(ui_dir / "portrait_frame.png").convert("RGBA").resize((192, 240), Image.Resampling.LANCZOS)
    pf_box = Image.new("RGBA", (192, 240), (34, 36, 44, 255))
    pf_box.alpha_composite(pf)
    sheet.paste(pf_box.convert("RGB"), (960, 260))
    d.text((960, 506), "portrait_frame (512x640)", fill=(210, 215, 228))

    for idx, tname in enumerate(UI_THEMES):
        y0 = 540 + idx * 230
        d.text((16, y0), f"UI THEME {theme_tag}: {tname.upper()}", fill=(244, 224, 166))
        p9 = Image.open(ui_dir / f"{tname}_panel_9slice.png").convert("RGBA")
        bn = Image.open(ui_dir / f"{tname}_btn_normal.png").convert("RGBA")
        bh = Image.open(ui_dir / f"{tname}_btn_hover.png").convert("RGBA")
        bp = Image.open(ui_dir / f"{tname}_btn_pressed.png").convert("RGBA")
        bd = Image.open(ui_dir / f"{tname}_btn_disabled.png").convert("RGBA")
        dt = Image.open(ui_dir / f"{tname}_dice_tray.png").convert("RGBA")
        bb = Image.open(ui_dir / f"{tname}_bar_bg.png").convert("RGBA")
        bf = Image.open(ui_dir / f"{tname}_bar_fill.png").convert("RGBA").crop((0, 0, 128, 24))
        sf = Image.open(ui_dir / f"{tname}_star_filled.png").convert("RGBA")
        se = Image.open(ui_dir / f"{tname}_star_empty.png").convert("RGBA")
        sk = Image.open(ui_dir / f"{tname}_icon_skull.png").convert("RGBA")

        sheet.paste(p9, (16, y0 + 24), p9)
        sheet.paste(bn, (128, y0 + 24), bn)
        sheet.paste(bh, (332, y0 + 24), bh)
        sheet.paste(bp, (536, y0 + 24), bp)
        sheet.paste(bd, (740, y0 + 24), bd)
        sheet.paste(dt, (128, y0 + 88), dt)
        sheet.paste(bb, (400, y0 + 96), bb)
        sheet.paste(bf, (400, y0 + 96), bf)
        sheet.paste(sf, (612, y0 + 92), sf)
        sheet.paste(se, (652, y0 + 92), se)
        sheet.paste(sk, (696, y0 + 92), sk)
    sheet.save(out_png, optimize=True)


def run_qa_v2(items_map: dict[str, tuple[str, Path]]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    delta_fails = 0
    for item_id, (cat, path) in items_map.items():
        if cat == "ui":
            is_pixel_icon = any(item_id.endswith(s) for s in ("star_filled", "star_empty", "icon_skull"))
            if item_id == "hud_frame":
                r = qa_asset(path, (1920, 1080), full_bleed=False, highres_aa=True, hollow_rect=(118, 117, 1802, 963))
            elif item_id in ("camp_bg", "settlement_victory_bg", "settlement_defeat_bg"):
                r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
            elif item_id in ("banner_turn_player", "banner_turn_enemy"):
                r = qa_asset(path, (512, 96), full_bleed=False, highres_aa=True)
            elif item_id == "portrait_frame":
                r = qa_asset(path, (512, 640), full_bleed=False, highres_aa=True, hollow_rect=(32, 32, 480, 608))
            elif is_pixel_icon:
                r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
            else:
                elem = next(e for e in UI_THEME_SPECS if item_id.endswith(f"_{e}"))
                sz = UI_THEME_SPECS[elem]
                r = qa_asset(path, sz, full_bleed=elem in ("panel_9slice", "bar_bg", "bar_fill"), highres_aa=True)
        elif cat == "badges":
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
        else:
            r = qa_asset(path, (384, 64), full_bleed=False, highres_aa=False)

        v1_path = path.parent / "v1.png"
        if v1_path.exists():
            d = compute_structural_delta(v1_path, path)
            is_pixel = (cat in ("badges", "vfx")) or (cat == "ui" and any(item_id.endswith(s) for s in ("star_filled", "star_empty", "icon_skull")))
            min_thresh = 0.08 if is_pixel else 0.04
            r["v1_v2_delta"] = d
            if d["is_trivial_color_shift"] or d["structural_delta"] < min_thresh:
                delta_fails += 1
                r["fails"].append(f"trivial_delta:{d['structural_delta']}<{min_thresh}")
                r["status"] = "FAIL"

        r["category"] = cat
        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    return {
        "version": "v2",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["ui"]) + len(CANONICAL_ITEMS["badges"]) + len(CANONICAL_ITEMS["vfx"]),
        "fail_count": fails,
        "warn_count": warns,
        "delta_fail_count": delta_fails,
        "items": reports,
    }


def generate_v2() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    ui_tmp = TMP_BUILD / "ui"
    badges_tmp = TMP_BUILD / "badges"
    vfx_tmp = TMP_BUILD / "vfx"
    for d in (ui_tmp, badges_tmp, vfx_tmp):
        d.mkdir(parents=True, exist_ok=True)

    archived_map: dict[str, tuple[str, Path]] = {}

    ui_pairs: list[tuple[str, Path, Path]] = []
    p, c = build_hud_frame_v2(ui_tmp)
    ui_pairs.append(("hud_frame", p, c))
    p, c = build_camp_bg_v2(ui_tmp)
    ui_pairs.append(("camp_bg", p, c))
    p, c = build_settlement_victory_bg_v2(ui_tmp)
    ui_pairs.append(("settlement_victory_bg", p, c))
    p, c = build_settlement_defeat_bg_v2(ui_tmp)
    ui_pairs.append(("settlement_defeat_bg", p, c))
    p, c = build_turn_banner_v2(ui_tmp, True)
    ui_pairs.append(("banner_turn_player", p, c))
    p, c = build_turn_banner_v2(ui_tmp, False)
    ui_pairs.append(("banner_turn_enemy", p, c))
    p, c = build_portrait_frame_v2(ui_tmp)
    ui_pairs.append(("portrait_frame", p, c))
    ui_pairs.extend(build_ui_themes_v2(ui_tmp))

    for item_id, out_p, concept_p in ui_pairs:
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant(
            "ui", item_id, "v2", out_p, concept_path=c_arg,
            meta={"selected_version": "v2", "critic_status": "PENDING"},
            critique_note="v2: Remediated per critic_ui_badges_vfx_r1.md (hud_frame intact corners, architectural BGs, distinct faction banners, 4-well dice_tray, clean icons).",
        )
        archived_map[item_id] = ("ui", dst)

    for item_id, out_p, concept_p in build_badges_v2(badges_tmp):
        dst = archive_variant(
            "badges", item_id, "v2", out_p, concept_path=concept_p,
            meta={"selected_version": "v2", "critic_status": "PENDING"},
            critique_note="v2: Remediated Mesopotamian horned crown (king), upright chisel (mason), censer (priest), sickle+wheat (farmer), terracotta amphora (unclassed), astrolabe (diviner), stone contrast.",
        )
        archived_map[item_id] = ("badges", dst)

    for item_id, out_p, concept_p in build_vfx_v2(vfx_tmp):
        dst = archive_variant(
            "vfx", item_id, "v2", out_p, concept_path=concept_p,
            meta={"selected_version": "v2", "critic_status": "PENDING"},
            critique_note="v2: Rebuilt 6-frame anticipation->build->peak->dissipation arcs (tetrahedral die reroll, cross-star slash capture_hit, withered petals fake_rosette, jagged wall_break, etc.).",
        )
        archived_map[item_id] = ("vfx", dst)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    _build_ui_contact_for_dir(ui_tmp, QA_DIR / "ui_v2_contact.png", "BATCH D V2 — UI HIGH-RES & 3 THEMES")
    _build_badges_v1_contact(badges_tmp, QA_DIR / "badges_v2_contact.png", version_tag="V2")
    _build_vfx_v1_contact(vfx_tmp, QA_DIR / "vfx_v2_contact.png", version_tag="V2")

    build_progression_sheet("ui", CANONICAL_ITEMS["ui"], versions=["v1", "v2"], out_path=QA_DIR / "v1_v2_ui_contact.png", zoom=2)
    build_progression_sheet("badges", CANONICAL_ITEMS["badges"], versions=["v1", "v2"], out_path=QA_DIR / "v1_v2_badges_contact.png", zoom=4)
    build_progression_sheet("vfx", CANONICAL_ITEMS["vfx"], versions=["v1", "v2"], out_path=QA_DIR / "v1_v2_vfx_contact.png", zoom=2)

    qa_report = run_qa_v2(archived_map)
    (QA_DIR / "batch_d_v2_qa.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


# ===========================================================================
# V3 REMEDIATION BUILDERS (strictly addressing critic_ui_badges_vfx_r2.md)
# ===========================================================================

def _extract_hud_concept_v3() -> Image.Image:
    """Alpha-key white interior cleanly with crisp non-fringe edge clamping."""
    from collections import deque

    src_jpeg = ART_SRC / "concepts" / "ui" / "hud_frame.jpeg"
    base_rgba = Image.open(src_jpeg).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)
    arr = np.array(base_rgba, dtype=np.float32)
    is_white = (arr[:, :, 0] > 210) & (arr[:, :, 1] > 206) & (arr[:, :, 2] > 198) & (
        np.max(arr[:, :, :3], axis=2) - np.min(arr[:, :, :3], axis=2) < 34
    )
    h, w = is_white.shape
    mask = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque([(540, 960)])
    mask[540, 960] = True
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and is_white[ny, nx]:
                mask[ny, nx] = True
                q.append((ny, nx))

    arr[mask, 3] = 0.0
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    adj1 = (~mask) & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
    # Remove white halo on rim pixels without creating jagged semi-transparent fringes
    arr[adj1 & (arr[:, :, 0] > 185) & (arr[:, :, 1] > 180), 3] = 0.0
    arr[adj1, :3] *= 0.72
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def _feather_paste_h(dst: Image.Image, patch: Image.Image, x0: int, y0: int, feather: int = 36) -> None:
    """Alpha-composite patch onto dst with smooth horizontal edge feathering at left & right seams."""
    arr = np.array(patch.convert("RGBA"), dtype=np.float32)
    pw = arr.shape[1]
    if feather > 0 and pw > 2 * feather:
        ramp = np.ones(pw, dtype=np.float32)
        ramp[:feather] = np.linspace(0.0, 1.0, feather, dtype=np.float32)
        ramp[-feather:] = np.linspace(1.0, 0.0, feather, dtype=np.float32)
        arr[:, :, 3] *= ramp[None, :]
    dst.alpha_composite(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA"), (x0, y0))


def build_hud_frame_v3(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 seamless HUD frame: zero corner holes, flush corner-to-rail stone backing, smooth tapered plaques, crisp edge alpha."""
    src = _extract_hud_concept_v3()
    canvas = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))

    # 1. Seamless full-span vertical rails (width=84, y=0..1080) with overlap crossfade (no mirror jump!)
    rail_l_tile = src.crop((0, 320, 121, 760)).resize((84, 440), Image.Resampling.LANCZOS)
    rail_r_tile = src.crop((1799, 320, 1920, 760)).resize((84, 440), Image.Resampling.LANCZOS)
    for y in range(0, 1080, 400):
        h_seg = min(440, 1080 - y)
        l_seg = np.array(rail_l_tile.crop((0, 0, 84, h_seg)), dtype=np.float32)
        r_seg = np.array(rail_r_tile.crop((0, 0, 84, h_seg)), dtype=np.float32)
        if y > 0 and h_seg > 40:
            v_ramp = np.linspace(0.0, 1.0, 40, dtype=np.float32)[:, None]
            l_seg[:40, :, 3] *= v_ramp
            r_seg[:40, :, 3] *= v_ramp
        canvas.alpha_composite(Image.fromarray(l_seg.astype(np.uint8), "RGBA"), (0, y))
        canvas.alpha_composite(Image.fromarray(r_seg.astype(np.uint8), "RGBA"), (1836, y))

    # 2. Seamless full-span horizontal rails (height=76, x=0..1920) without harsh mirror seams
    rail_t_tile = src.crop((328, 0, 574, 121)).resize((246, 76), Image.Resampling.LANCZOS)
    rail_b_tile = src.crop((328, 959, 574, 1080)).resize((246, 76), Image.Resampling.LANCZOS)
    for idx, x in enumerate(range(0, 1920, 220)):
        w_seg = min(246, 1920 - x)
        t_arr = np.array(rail_t_tile.crop((0, 0, w_seg, 76)), dtype=np.float32)
        b_arr = np.array(rail_b_tile.crop((0, 0, w_seg, 76)), dtype=np.float32)
        if idx > 0 and w_seg > 26:
            h_ramp = np.linspace(0.0, 1.0, 26, dtype=np.float32)[None, :]
            t_arr[:, :26, 3] *= h_ramp
            b_arr[:, :26, 3] *= h_ramp
        canvas.alpha_composite(Image.fromarray(t_arr.astype(np.uint8), "RGBA"), (x, 0))
        canvas.alpha_composite(Image.fromarray(b_arr.astype(np.uint8), "RGBA"), (x, 1004))

    # 3. Tapered/step-joined top & bottom center plaques (x=610..1310): flush 76px rails, stepping cleanly around center lip (844..1076)
    plaque_t = src.crop((570, 0, 1350, 156)).resize((700, 88), Image.Resampling.LANCZOS)
    plaque_b = src.crop((570, 924, 1350, 1080)).resize((700, 88), Image.Resampling.LANCZOS)
    p_mask_t = Image.new("L", (700, 88), 0)
    pmd_t = ImageDraw.Draw(p_mask_t)
    pmd_t.polygon([(0, 0), (700, 0), (700, 76), (466, 76), (446, 88), (254, 88), (234, 76), (0, 76)], fill=255)
    pt_arr = np.array(plaque_t, dtype=np.uint8)
    pt_arr[:, :, 3] = np.minimum(pt_arr[:, :, 3], np.array(p_mask_t))
    _feather_paste_h(canvas, Image.fromarray(pt_arr, "RGBA"), 610, 0, feather=52)

    p_mask_b = Image.new("L", (700, 88), 0)
    pmd_b = ImageDraw.Draw(p_mask_b)
    pmd_b.polygon([(0, 12), (234, 12), (254, 0), (446, 0), (466, 12), (700, 12), (700, 88), (0, 88)], fill=255)
    pb_arr = np.array(plaque_b, dtype=np.uint8)
    pb_arr[:, :, 3] = np.minimum(pb_arr[:, :, 3], np.array(p_mask_b))
    _feather_paste_h(canvas, Image.fromarray(pb_arr, "RGBA"), 610, 992, feather=52)

    # 4. Solid corner-to-rail stone backing + sculpted SVG bevels + lotus medallions (0 alpha=0 holes in corners!)
    base_uri = _img_to_data_uri(canvas)
    c_tl = _img_to_data_uri(src.crop((0, 0, 322, 322)).resize((116, 116), Image.Resampling.LANCZOS))
    c_tr = _img_to_data_uri(src.crop((1598, 0, 1920, 322)).resize((116, 116), Image.Resampling.LANCZOS))
    c_bl = _img_to_data_uri(src.crop((0, 758, 322, 1080)).resize((116, 116), Image.Resampling.LANCZOS))
    c_br = _img_to_data_uri(src.crop((1598, 758, 1920, 1080)).resize((116, 116), Image.Resampling.LANCZOS))

    # Continuous inner stepped border path matching center plaque trapezoidal lip (844..1076) strictly outside hollow_rect
    inner_path = (
        "M116,76 L844,76 L864,88 L1056,88 L1076,76 L1804,76 "
        "L1804,116 L1836,116 L1836,964 L1804,964 L1804,1004 "
        "L1076,1004 L1056,992 L864,992 L844,1004 L116,1004 "
        "L116,964 L84,964 L84,116 L116,116 Z"
    )
    rosettes = (
        _rosette_svg(44, 44, 24, core="#1E4A9A")
        + _rosette_svg(1876, 44, 24, core="#1E4A9A")
        + _rosette_svg(44, 1036, 24, core="#1E4A9A")
        + _rosette_svg(1876, 1036, 24, core="#1E4A9A")
    )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <linearGradient id="hfStone" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#D7BC8D"/>
          <stop offset="50%" stop-color="#B08A54"/>
          <stop offset="100%" stop-color="#6E4E28"/>
        </linearGradient>
        <linearGradient id="hfGold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFE99E"/>
          <stop offset="50%" stop-color="#D49B35"/>
          <stop offset="100%" stop-color="#6E4714"/>
        </linearGradient>
      </defs>
      <image href="{base_uri}" x="0" y="0" width="1920" height="1080"/>
      <!-- Solid carved limestone-gold corner plinths behind 116x116 lotus brackets (zero transparent corner holes!) -->
      <g>
        <rect x="0" y="0" width="116" height="116" fill="url(#hfStone)"/>
        <rect x="8" y="8" width="100" height="100" fill="none" stroke="url(#hfGold)" stroke-width="2.5"/>
        <polygon points="16,16 74,16 74,56 56,74 16,74" fill="#183A7A" stroke="url(#hfGold)" stroke-width="2.5"/>
        <rect x="1804" y="0" width="116" height="116" fill="url(#hfStone)"/>
        <rect x="1812" y="8" width="100" height="100" fill="none" stroke="url(#hfGold)" stroke-width="2.5"/>
        <polygon points="1904,16 1846,16 1846,56 1864,74 1904,74" fill="#183A7A" stroke="url(#hfGold)" stroke-width="2.5"/>
        <rect x="0" y="964" width="116" height="116" fill="url(#hfStone)"/>
        <rect x="8" y="972" width="100" height="100" fill="none" stroke="url(#hfGold)" stroke-width="2.5"/>
        <polygon points="16,1064 74,1064 74,1024 56,1006 16,1006" fill="#183A7A" stroke="url(#hfGold)" stroke-width="2.5"/>
        <rect x="1804" y="964" width="116" height="116" fill="url(#hfStone)"/>
        <rect x="1812" y="972" width="100" height="100" fill="none" stroke="url(#hfGold)" stroke-width="2.5"/>
        <polygon points="1904,1064 1846,1064 1846,1024 1864,1006 1904,1006" fill="#183A7A" stroke="url(#hfGold)" stroke-width="2.5"/>
      </g>
      <!-- Intact sculpted lotus medallions composited cleanly over solid stone-lapis corner plinths -->
      <image href="{c_tl}" x="0" y="0" width="116" height="116"/>
      <image href="{c_tr}" x="1804" y="0" width="116" height="116"/>
      <image href="{c_bl}" x="0" y="964" width="116" height="116"/>
      <image href="{c_br}" x="1804" y="964" width="116" height="116"/>
      {rosettes}
      <!-- Crisp continuous gold & bronze outer + inner stepped bevel rim -->
      <rect x="1.5" y="1.5" width="1917" height="1077" fill="none" stroke="#22150B" stroke-width="3"/>
      <rect x="4" y="4" width="1912" height="1072" fill="none" stroke="url(#hfGold)" stroke-width="2.5"/>
      <path d="{inner_path}" fill="none" stroke="#22150B" stroke-width="4.5" stroke-linejoin="miter"/>
      <path d="{inner_path}" fill="none" stroke="url(#hfGold)" stroke-width="2.2" stroke-linejoin="miter"/>
    </svg>
    """
    concept_p = out_dir / "hud_frame_concept.png"
    out_p = out_dir / "hud_frame.png"
    render_html_to_rgba(html, 1920, 1080, concept_p, transparent=True)

    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    # Strictly enforce hollow_rect=(118, 117, 1802, 963) alpha == 0
    arr[117:963, 118:1802, :] = 0
    # Clean crisp edge alpha (zero jagged semi-transparent remnants)
    semi = (arr[:, :, 3] > 0) & (arr[:, :, 3] < 255)
    arr[semi & (arr[:, :, 3] >= 120), 3] = 255
    arr[semi & (arr[:, :, 3] < 120), :] = 0
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_portrait_frame_v3(out_dir: Path) -> tuple[Path, Path]:
    """512x640 v3: carved inner bevel lines & stepped bronze trim on corners & clasps + higher bezel relief."""
    meander_h = []
    for x in range(42, 462, 22):
        if 212 <= x <= 290:
            continue
        meander_h.append(
            f'<path d="M{x},12 h15 v10 h-10 v-5 h5" fill="none" stroke="#E8B852" stroke-width="2.3"/>'
            f'<path d="M{x},628 h15 v-10 h-10 v5 h5" fill="none" stroke="#E8B852" stroke-width="2.3"/>'
        )
    meander_v = []
    for y in range(44, 590, 22):
        meander_v.append(
            f'<path d="M12,{y} v15 h10 v-10 h-5 v5" fill="none" stroke="#E8B852" stroke-width="2.3"/>'
            f'<path d="M500,{y} v15 h-10 v-10 h5 v5" fill="none" stroke="#E8B852" stroke-width="2.3"/>'
        )

    rosettes = (
        _rosette_svg(16, 16, 13, gold_hi="#FFF0A8", gold_lo="#A87020", core="#2255AE")
        + _rosette_svg(496, 16, 13, gold_hi="#FFF0A8", gold_lo="#A87020", core="#2255AE")
        + _rosette_svg(16, 624, 13, gold_hi="#FFF0A8", gold_lo="#A87020", core="#2255AE")
        + _rosette_svg(496, 624, 13, gold_hi="#FFF0A8", gold_lo="#A87020", core="#2255AE")
        + _rosette_svg(256, 16, 12, gold_hi="#FFF0A8", gold_lo="#A87020", core="#D63B42")
        + _rosette_svg(256, 624, 12, gold_hi="#FFF0A8", gold_lo="#A87020", core="#D63B42")
    )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="640" viewBox="0 0 512 640">
      <defs>
        <linearGradient id="pfStone3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#E7CFA0"/>
          <stop offset="48%" stop-color="#BE965D"/>
          <stop offset="100%" stop-color="#6F4F28"/>
        </linearGradient>
        <linearGradient id="pfGold3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF0A8"/>
          <stop offset="45%" stop-color="#DBA23C"/>
          <stop offset="100%" stop-color="#6A4212"/>
        </linearGradient>
        <linearGradient id="pfLapis3" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#224FA0"/>
          <stop offset="50%" stop-color="#15326B"/>
          <stop offset="100%" stop-color="#0B1B3E"/>
        </linearGradient>
        <mask id="pfCut3">
          <rect width="512" height="640" fill="white"/>
          <rect x="32" y="32" width="448" height="576" fill="black"/>
        </mask>
      </defs>
      <g mask="url(#pfCut3)">
        <rect x="0" y="0" width="512" height="640" fill="#201309"/>
        <rect x="2" y="2" width="508" height="636" fill="url(#pfStone3)"/>
        <rect x="4" y="4" width="504" height="632" fill="none" stroke="url(#pfGold3)" stroke-width="3.5"/>
        <!-- Deep Lapis Meander Frieze + inner bevel -->
        <rect x="9" y="9" width="494" height="622" fill="url(#pfLapis3)" stroke="#241509" stroke-width="2.5"/>
        {"".join(meander_h)}
        {"".join(meander_v)}
        <!-- Stepped Limestone & Double Gold Inner Molding -->
        <rect x="23" y="23" width="466" height="594" fill="none" stroke="url(#pfStone3)" stroke-width="7"/>
        <rect x="26" y="26" width="460" height="588" fill="none" stroke="#28180C" stroke-width="2"/>
        <rect x="28.5" y="28.5" width="455" height="583" fill="none" stroke="url(#pfGold3)" stroke-width="3.5"/>
        <rect x="31" y="31" width="450" height="578" fill="none" stroke="#180F07" stroke-width="2.5"/>

        <!-- Carved Stepped Corner Brackets with Inner Bevel Lines & Bronze Trim -->
        <g>
          <polygon points="1,1 36,1 36,24 24,36 1,36" fill="url(#pfStone3)" stroke="#201309" stroke-width="2.2"/>
          <polyline points="4,33 4,4 33,4" fill="none" stroke="#FFF0A8" stroke-width="2"/>
          <polygon points="8,8 30,8 30,20 20,30 8,30" fill="none" stroke="url(#pfGold3)" stroke-width="2"/>
          <polygon points="511,1 476,1 476,24 488,36 511,36" fill="url(#pfStone3)" stroke="#201309" stroke-width="2.2"/>
          <polyline points="508,33 508,4 479,4" fill="none" stroke="#FFF0A8" stroke-width="2"/>
          <polygon points="504,8 482,8 482,20 492,30 504,30" fill="none" stroke="url(#pfGold3)" stroke-width="2"/>
          <polygon points="1,639 36,639 36,616 24,604 1,604" fill="url(#pfStone3)" stroke="#201309" stroke-width="2.2"/>
          <polyline points="4,607 4,636 33,636" fill="none" stroke="#8C6226" stroke-width="2"/>
          <polygon points="8,632 30,632 30,620 20,610 8,610" fill="none" stroke="url(#pfGold3)" stroke-width="2"/>
          <polygon points="511,639 476,639 476,616 488,604 511,604" fill="url(#pfStone3)" stroke="#201309" stroke-width="2.2"/>
          <polyline points="508,607 508,636 479,636" fill="none" stroke="#8C6226" stroke-width="2"/>
          <polygon points="504,632 482,632 482,620 492,610 504,610" fill="none" stroke="url(#pfGold3)" stroke-width="2"/>
        </g>

        <!-- Center Top & Bottom Stepped Clasps with Carved Bevels & Bronze Rivets -->
        <polygon points="212,2 300,2 288,30 224,30" fill="url(#pfStone3)" stroke="#201309" stroke-width="2.2"/>
        <polygon points="220,6 292,6 283,26 229,26" fill="#183A7A" stroke="url(#pfGold3)" stroke-width="2"/>
        <circle cx="222" cy="16" r="2.6" fill="#FFE898"/><circle cx="290" cy="16" r="2.6" fill="#FFE898"/>
        <polygon points="224,610 288,610 300,638 212,638" fill="url(#pfStone3)" stroke="#201309" stroke-width="2.2"/>
        <polygon points="229,614 283,614 292,634 220,634" fill="#183A7A" stroke="url(#pfGold3)" stroke-width="2"/>
        <circle cx="222" cy="624" r="2.6" fill="#FFE898"/><circle cx="290" cy="624" r="2.6" fill="#FFE898"/>
      </g>
      {rosettes}
    </svg>
    """
    concept_p = out_dir / "portrait_frame_concept.png"
    out_p = out_dir / "portrait_frame.png"
    render_html_to_rgba(html, 512, 640, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[32:608, 32:480, :] = 0
    edge_semi = (arr[:, :, 3] > 0) & (arr[:, :, 3] < 255)
    arr[edge_semi & (arr[:, :, 3] >= 110), 3] = 255
    arr[edge_semi & (arr[:, :, 3] < 110), :] = 0
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_camp_bg_v3(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 v3: weathered terrace stone seams/moss + dark foreground war-camp spear racks, shields & amphorae."""
    html = """
    <canvas id="c" width="1920" height="1080"></canvas>
    <script>
    const cv = document.getElementById('c');
    const ctx = cv.getContext('2d');
    let seed = 20263;
    function rnd(){ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    function drawBricks(x, y, w, h, bw, bh, baseCol, hiCol, loCol, mortarCol, warmGlow){
      ctx.fillStyle = mortarCol; ctx.fillRect(x, y, w, h);
      const rows = Math.ceil(h / bh);
      for(let r=0; r<rows; r++){
        const py = y + r*bh, ch = Math.min(bh-2, y+h-py);
        if(ch <= 0) continue;
        const off = (r%2)*(bw*0.5);
        for(let bx=x-off; bx<x+w; bx+=bw){
          const rx = Math.max(x, bx+1), rx2 = Math.min(x+w, bx+bw-1), cw = rx2-rx;
          if(cw <= 1) continue;
          const v = rnd();
          ctx.fillStyle = v < 0.25 ? loCol : (v > 0.78 ? hiCol : baseCol);
          ctx.fillRect(rx, py+1, cw, ch);
          ctx.fillStyle = 'rgba(255,220,160,' + (0.05 + rnd()*0.07) + ')';
          ctx.fillRect(rx, py+1, cw, 2);
          ctx.fillStyle = 'rgba(10,6,12,0.24)';
          ctx.fillRect(rx, py+ch-1, cw, 2);
        }
      }
      if(warmGlow > 0){
        const g = ctx.createRadialGradient(x+w*0.5, y+h*0.6, 20, x+w*0.5, y+h*0.6, w*0.75);
        g.addColorStop(0, `rgba(255,148,52,${warmGlow})`);
        g.addColorStop(1, 'rgba(255,148,52,0)');
        ctx.fillStyle = g; ctx.fillRect(x, y, w, h);
      }
    }

    // 1. Twilight Sky & Horizon Glow
    const sky = ctx.createLinearGradient(0, 0, 0, 740);
    sky.addColorStop(0, '#070B1E'); sky.addColorStop(0.45, '#142044');
    sky.addColorStop(0.80, '#33253E'); sky.addColorStop(1, '#683A2F');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, 1920, 1080);

    ctx.save(); ctx.filter = 'blur(26px)';
    for(let i=0; i<16; i++){
      ctx.fillStyle = i%2===0 ? 'rgba(62,56,96,0.26)' : 'rgba(155,82,58,0.18)';
      ctx.beginPath(); ctx.ellipse(rnd()*1920, 100+rnd()*400, 180+rnd()*260, 22+rnd()*30, 0, 0, Math.PI*2); ctx.fill();
    }
    ctx.restore();

    for(let i=0; i<140; i++){
      ctx.fillStyle = `rgba(255,240,196,${0.25 + rnd()*0.68})`;
      ctx.beginPath(); ctx.arc(rnd()*1920, rnd()*450, 0.7+rnd()*1.7, 0, Math.PI*2); ctx.fill();
    }

    // Crescent Moon & Halo
    const mg = ctx.createRadialGradient(1480, 175, 10, 1480, 175, 290);
    mg.addColorStop(0, 'rgba(255,232,162,0.36)'); mg.addColorStop(0.45, 'rgba(120,138,210,0.12)'); mg.addColorStop(1, 'rgba(15,22,48,0)');
    ctx.fillStyle = mg; ctx.fillRect(1150, 0, 680, 480);
    ctx.fillStyle = '#FCE8A8'; ctx.beginPath(); ctx.arc(1480, 175, 48, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = '#111936'; ctx.beginPath(); ctx.arc(1498, 162, 42, 0, Math.PI*2); ctx.fill();

    // Distant Ridges
    ['#1D192A', '#28202D', '#32252A'].forEach((col, idx) => {
      ctx.fillStyle = col; ctx.beginPath();
      const baseY = 580 + idx * 45; ctx.moveTo(0, baseY);
      for(let x=0; x<=1920; x+=120) ctx.lineTo(x, baseY + Math.sin(x*0.004 + idx*1.7)*28 + (rnd()-0.5)*16);
      ctx.lineTo(1920, 1080); ctx.lineTo(0, 1080); ctx.closePath(); ctx.fill();
    });

    // 2. Ziggurat of Ur
    const zx = 900, zy = 280;
    drawBricks(zx, zy+270, 640, 170, 32, 14, '#4F3D33', '#634D3F', '#392B25', '#221818', 0.16);
    drawBricks(zx+68, zy+175, 504, 102, 28, 13, '#564237', '#6C5344', '#3D2E27', '#241A19', 0.14);
    drawBricks(zx+136, zy+95, 368, 86, 24, 12, '#5E493E', '#765A49', '#44342B', '#261B1A', 0.12);
    for(let px = zx+24; px < zx+620; px += 46){
      if(Math.abs(px - (zx+320)) < 58) continue;
      ctx.fillStyle = 'rgba(20,14,16,0.34)'; ctx.fillRect(px, zy+272, 14, 168);
    }
    drawBricks(zx+228, zy+22, 184, 76, 22, 11, '#1E3E7A', '#2B56A4', '#152A54', '#0E1930', 0);
    ctx.fillStyle = '#E0AA42'; ctx.fillRect(zx+224, zy+20, 192, 6);
    const sg = ctx.createRadialGradient(zx+320, zy+66, 4, zx+320, zy+66, 46);
    sg.addColorStop(0, '#FFF1AA'); sg.addColorStop(0.45, '#FF9B32'); sg.addColorStop(1, 'rgba(255,155,50,0)');
    ctx.fillStyle = sg; ctx.fillRect(zx+275, zy+24, 90, 74);
    ctx.fillStyle = '#FFBE58'; ctx.fillRect(zx+302, zy+44, 36, 54);
    ctx.fillStyle = '#382B27';
    ctx.beginPath(); ctx.moveTo(zx+274, zy+440); ctx.lineTo(zx+366, zy+440); ctx.lineTo(zx+346, zy+96); ctx.lineTo(zx+294, zy+96); ctx.closePath(); ctx.fill();
    for(let sy=zy+104; sy<zy+436; sy+=10){
      const hw = 26 + ((sy-(zy+96))/344)*20;
      ctx.fillStyle = 'rgba(225,180,120,0.24)'; ctx.fillRect(zx+320-hw, sy, hw*2, 2);
    }

    // 3. Tents & Banners
    function drawTent(tx, ty, w, h, flip){
      ctx.strokeStyle = '#6B4B2E'; ctx.lineWidth = 5;
      ctx.beginPath(); ctx.moveTo(tx, ty-h-14); ctx.lineTo(tx, ty); ctx.stroke();
      const tg = ctx.createLinearGradient(tx-w*0.5, ty-h, tx+w*0.5, ty);
      tg.addColorStop(0, '#3C2A24'); tg.addColorStop(0.55, '#2A1E1D'); tg.addColorStop(1, '#191315');
      ctx.fillStyle = tg;
      ctx.beginPath(); ctx.moveTo(tx, ty-h); ctx.quadraticCurveTo(tx+w*0.28, ty-h*0.45, tx+w*0.5, ty);
      ctx.lineTo(tx-w*0.5, ty); ctx.quadraticCurveTo(tx-w*0.28, ty-h*0.45, tx, ty-h); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#7A593F'; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = flip ? '#140E12' : '#2C1914';
      ctx.beginPath(); ctx.moveTo(tx-18, ty); ctx.lineTo(tx, ty-h*0.42); ctx.lineTo(tx+18, ty); ctx.closePath(); ctx.fill();
    }
    drawTent(260, 770, 290, 175, false);
    drawTent(1690, 772, 310, 185, true);

    function drawWarBanner(bx, topY, botY, colA, colB){
      ctx.fillStyle = '#8F6836'; ctx.fillRect(bx-3, topY-20, 6, botY-topY+20);
      ctx.fillStyle = '#D7A548';
      ctx.beginPath(); ctx.moveTo(bx, topY-36); ctx.lineTo(bx-10, topY-14); ctx.lineTo(bx+10, topY-14); ctx.closePath(); ctx.fill();
      const bg = ctx.createLinearGradient(bx, topY, bx+72, topY+150);
      bg.addColorStop(0, colA); bg.addColorStop(1, colB);
      ctx.fillStyle = bg;
      ctx.beginPath(); ctx.moveTo(bx+3, topY); ctx.lineTo(bx+78, topY+12); ctx.lineTo(bx+68, topY+72);
      ctx.lineTo(bx+76, topY+136); ctx.lineTo(bx+44, topY+104); ctx.lineTo(bx+3, topY+148); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#C9963B'; ctx.lineWidth = 2.5; ctx.stroke();
    }
    drawWarBanner(680, 485, 765, '#1D6A4E', '#0F3829');
    drawWarBanner(1600, 475, 765, '#8A2332', '#47111C');

    // 4. Foreground Weathered Stone Flagstone Terrace & Parapet
    drawBricks(0, 770, 1920, 310, 82, 34, '#322824', '#463730', '#1B1413', '#0E0A0C', 0.10);
    // Warm brazier bounce light pools across foreground terrace pavers
    for(const lx of [760, 1460]){
      const lg = ctx.createRadialGradient(lx, 795, 20, lx, 845, 340);
      lg.addColorStop(0, 'rgba(255,148,54,0.28)'); lg.addColorStop(1, 'rgba(255,148,54,0)');
      ctx.fillStyle = lg; ctx.fillRect(lx-350, 740, 700, 340);
    }
    // Perspective terrace paver cracks & mossy patches
    for(let i=0; i<48; i++){
      const mx = rnd()*1920, my = 785 + rnd()*280, mw = 22 + rnd()*48, mh = 6 + rnd()*12;
      ctx.fillStyle = 'rgba(46,78,52,0.34)';
      ctx.beginPath(); ctx.ellipse(mx, my, mw, mh, 0, 0, Math.PI*2); ctx.fill();
    }
    ctx.strokeStyle = 'rgba(6,5,7,0.85)'; ctx.lineWidth = 3;
    for(let i=0; i<30; i++){
      const cx = rnd()*1920, cy = 780 + rnd()*270;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx+26+rnd()*40, cy+(rnd()-0.5)*28); ctx.lineTo(cx+60+rnd()*36, cy+(rnd()-0.5)*34); ctx.stroke();
    }
    // Foreground stepped courtyard curb rim
    ctx.fillStyle = '#4C3B32'; ctx.fillRect(0, 888, 1920, 8);
    ctx.fillStyle = '#140F10'; ctx.fillRect(0, 896, 1920, 6);
    drawBricks(0, 748, 1920, 26, 72, 26, '#483931', '#5D493E', '#332823', '#161112', 0);
    for(const cx of [50, 190, 330, 1520, 1660, 1800]){
      drawBricks(cx, 718, 86, 32, 43, 16, '#46372F', '#5C483D', '#312621', '#151011', 0);
    }

    // 5. Dark Foreground War-Camp Silhouettes along Parapet (Spear Racks, Shields, Crates, Banners & Amphorae)
    function drawSpearRack(sx, sy, tilt){
      ctx.save(); ctx.translate(sx, sy); ctx.rotate(tilt);
      ctx.strokeStyle = '#1A120F'; ctx.lineWidth = 9;
      ctx.beginPath(); ctx.moveTo(-54, 102); ctx.lineTo(-10, -14); ctx.moveTo(54, 102); ctx.lineTo(10, -14);
      ctx.moveTo(-40, 52); ctx.lineTo(40, 52); ctx.stroke();
      for(const ox of [-30, -10, 12, 32]){
        ctx.strokeStyle = '#2B1D15'; ctx.lineWidth = 4.5;
        ctx.beginPath(); ctx.moveTo(ox-12, 98); ctx.lineTo(ox+8, -94); ctx.stroke();
        ctx.fillStyle = '#B88842';
        ctx.beginPath(); ctx.moveTo(ox+8, -112); ctx.lineTo(ox, -88); ctx.lineTo(ox+16, -88); ctx.closePath(); ctx.fill();
      }
      ctx.fillStyle = '#241813'; ctx.strokeStyle = '#8C602A'; ctx.lineWidth = 4.5;
      ctx.beginPath(); ctx.arc(42, 64, 38, 0, Math.PI*2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#C99642'; ctx.beginPath(); ctx.arc(42, 64, 10, 0, Math.PI*2); ctx.fill();
      ctx.restore();
    }
    drawSpearRack(1585, 742, -0.04);
    drawSpearRack(1775, 756, 0.05);
    drawSpearRack(455, 765, 0.03);

    function drawCrateAndJars(bx, by){
      ctx.fillStyle = '#1E1512'; ctx.strokeStyle = '#5B412A'; ctx.lineWidth = 3.5;
      ctx.fillRect(bx, by, 84, 62); ctx.strokeRect(bx, by, 84, 62);
      ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx+84, by+62); ctx.moveTo(bx+84, by); ctx.lineTo(bx, by+62); ctx.stroke();
      for(const jx of [bx+108, bx+146]){
        ctx.fillStyle = '#4B281D'; ctx.strokeStyle = '#140B09'; ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.ellipse(jx, by+38, 17, 25, 0, 0, Math.PI*2); ctx.fill(); ctx.stroke();
        ctx.fillRect(jx-7, by+5, 14, 14);
      }
    }
    drawCrateAndJars(1340, 778);
    drawCrateAndJars(90, 808);
    drawCrateAndJars(960, 822);

    // 6. Braziers & Warm Bounce Light across Pavers
    function drawBrazier(bx, by){
      const fg = ctx.createRadialGradient(bx, by-20, 12, bx, by-20, 400);
      fg.addColorStop(0, 'rgba(255,156,52,0.52)'); fg.addColorStop(0.45, 'rgba(210,72,24,0.18)'); fg.addColorStop(1, 'rgba(20,14,18,0)');
      ctx.fillStyle = fg; ctx.fillRect(bx-400, by-400, 800, 800);
      ctx.fillStyle = '#4B341E'; ctx.fillRect(bx-9, by+18, 18, 96);
      ctx.fillStyle = '#8C602E';
      ctx.beginPath(); ctx.moveTo(bx-38, by); ctx.lineTo(bx+38, by); ctx.lineTo(bx+24, by+22); ctx.lineTo(bx-24, by+22); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#20130A'; ctx.lineWidth = 2.5; ctx.stroke();
      ctx.save(); ctx.filter = 'blur(4px)';
      ctx.fillStyle = 'rgba(255,112,28,0.75)';
      ctx.beginPath(); ctx.ellipse(bx, by-24, 24, 42, 0, 0, Math.PI*2); ctx.fill();
      ctx.restore();
      ctx.fillStyle = '#FFA438';
      ctx.beginPath(); ctx.moveTo(bx-20, by); ctx.quadraticCurveTo(bx-14, by-48, bx-2, by-64); ctx.quadraticCurveTo(bx+18, by-38, bx+20, by); ctx.closePath(); ctx.fill();
      ctx.fillStyle = '#FFF2AE';
      ctx.beginPath(); ctx.moveTo(bx-10, by); ctx.quadraticCurveTo(bx-4, by-28, bx+2, by-38); ctx.quadraticCurveTo(bx+10, by-22, bx+10, by); ctx.closePath(); ctx.fill();
      for(let i=0; i<22; i++){
        ctx.fillStyle = `rgba(255,${170+Math.floor(rnd()*80)},72,${0.35+rnd()*0.55})`;
        ctx.beginPath(); ctx.arc(bx+(rnd()-0.5)*84, by-40-rnd()*175, 1+rnd()*2.2, 0, Math.PI*2); ctx.fill();
      }
    }
    drawBrazier(760, 660);
    drawBrazier(1460, 660);

    // Quiet Left/Right Scrim for CampView.gd Readability
    const scrim = ctx.createLinearGradient(0, 0, 1920, 0);
    scrim.addColorStop(0, 'rgba(6,8,16,0.72)'); scrim.addColorStop(0.45, 'rgba(6,8,16,0.42)');
    scrim.addColorStop(0.75, 'rgba(6,8,16,0.08)'); scrim.addColorStop(1, 'rgba(6,8,16,0.44)');
    ctx.fillStyle = scrim; ctx.fillRect(0, 0, 1920, 1080);
    </script>
    """
    out_p = out_dir / "camp_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_settlement_victory_bg_v3(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 v3: lowered arch keystone clearing y=0 + shaded cloth banner drapes + stepped cornice & column plinths."""
    html = """
    <canvas id="c" width="1920" height="1080"></canvas>
    <script>
    const cv = document.getElementById('c');
    const ctx = cv.getContext('2d');
    let seed = 77703;
    function rnd(){ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    function drawBricks(x, y, w, h, bw, bh, c0, c1, c2, mc){
      ctx.fillStyle = mc; ctx.fillRect(x, y, w, h);
      for(let r=0; r<Math.ceil(h/bh); r++){
        const py = y + r*bh, ch = Math.min(bh-2, y+h-py);
        if(ch <= 0) continue;
        const off = (r%2)*(bw*0.5);
        for(let bx=x-off; bx<x+w; bx+=bw){
          const rx = Math.max(x, bx+1), rx2 = Math.min(x+w, bx+bw-1), cw = rx2-rx;
          if(cw <= 1) continue;
          const v = rnd();
          ctx.fillStyle = v < 0.25 ? c2 : (v > 0.78 ? c1 : c0);
          ctx.fillRect(rx, py+1, cw, ch);
          ctx.fillStyle = 'rgba(255,240,185,0.09)'; ctx.fillRect(rx, py+1, cw, 2);
        }
      }
    }

    // 1. Dawn Azure-Gold Sky
    const sky = ctx.createLinearGradient(0, 0, 0, 920);
    sky.addColorStop(0, '#1B3F84'); sky.addColorStop(0.45, '#4A73AC');
    sky.addColorStop(0.85, '#DFB36B'); sky.addColorStop(1, '#9A6938');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, 1920, 1080);

    drawBricks(0, 0, 1920, 920, 56, 26, '#876846', '#9D7B54', '#6E5236', '#46321F');
    // Upper Sanctuary Stepped Cornice & Glazed Lapis Ishtar Frieze Band
    drawBricks(0, 140, 1920, 76, 36, 18, '#1C4794', '#2A5BB0', '#13316A', '#0C1E44');
    ctx.fillStyle = '#E8BE62'; ctx.fillRect(0, 136, 1920, 5); ctx.fillRect(0, 216, 1920, 5);
    // Stepped dentil moldings along top cornice
    for(let dx=16; dx<1920; dx+=44){
      ctx.fillStyle = '#C99B4A'; ctx.fillRect(dx, 24, 24, 18);
      ctx.fillStyle = '#FFE79A'; ctx.fillRect(dx, 24, 24, 4);
    }

    // 2. Grand Glazed Lapis Ishtar Triumphal Arch (lowered spring y=455, r=415 -> top y=40, clearing y=0!)
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(545, 920); ctx.lineTo(545, 455);
    ctx.arc(960, 455, 415, Math.PI, 0, false);
    ctx.lineTo(1375, 920); ctx.closePath(); ctx.clip();
    drawBricks(545, 30, 830, 890, 42, 20, '#173775', '#234C98', '#102654', '#091533');
    ctx.restore();

    ctx.strokeStyle = '#ECC366'; ctx.lineWidth = 14;
    ctx.beginPath();
    ctx.moveTo(545, 920); ctx.lineTo(545, 455);
    ctx.arc(960, 455, 415, Math.PI, 0, false);
    ctx.lineTo(1375, 920); ctx.stroke();

    // Carved Gold Keystone Crest at Arch Apex (y=26..64, cleanly below y=0!)
    ctx.fillStyle = '#E9BE5C'; ctx.strokeStyle = '#4B3110'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(932, 24); ctx.lineTo(988, 24); ctx.lineTo(978, 66); ctx.lineTo(942, 66); ctx.closePath();
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#1E4C9A'; ctx.beginPath(); ctx.arc(960, 45, 9, 0, Math.PI*2); ctx.fill();

    // Inner Recessed Sanctuary Shadow
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(605, 920); ctx.lineTo(605, 475);
    ctx.arc(960, 475, 355, Math.PI, 0, false);
    ctx.lineTo(1315, 920); ctx.closePath(); ctx.clip();
    const innerArch = ctx.createLinearGradient(0, 110, 0, 920);
    innerArch.addColorStop(0, '#FBE29D'); innerArch.addColorStop(0.28, '#8E7358');
    innerArch.addColorStop(0.55, '#1B2C52'); innerArch.addColorStop(1, '#0D162C');
    ctx.fillStyle = innerArch; ctx.fillRect(605, 110, 710, 810);
    ctx.restore();

    // Carved Ur Solar Rosette Relief in upper arch
    ctx.save(); ctx.translate(960, 305); ctx.globalAlpha = 0.78;
    for(let i=0; i<8; i++){
      ctx.save(); ctx.rotate(i * Math.PI/4);
      ctx.fillStyle = '#FFE496'; ctx.beginPath(); ctx.ellipse(0, -64, 12, 34, 0, 0, Math.PI*2); ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = '#1E4C9A'; ctx.beginPath(); ctx.arc(0, 0, 26, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = '#FFE496'; ctx.lineWidth = 4; ctx.stroke();
    ctx.restore();

    // Hanging Royal Lapis & Gold Banners with Vertical Cloth Drape Shading & Fringed Tassels
    for(const bx of [545, 1305]){
      ctx.fillStyle = '#D7A548'; ctx.fillRect(bx-8, 178, 86, 10);
      const bg = ctx.createLinearGradient(bx, 188, bx+70, 560);
      bg.addColorStop(0, '#2258B4'); bg.addColorStop(0.5, '#173E84'); bg.addColorStop(1, '#0D2452');
      ctx.fillStyle = bg;
      ctx.beginPath();
      ctx.moveTo(bx, 188); ctx.lineTo(bx+70, 188); ctx.lineTo(bx+70, 565);
      ctx.lineTo(bx+35, 518); ctx.lineTo(bx, 565); ctx.closePath(); ctx.fill();
      // Vertical cloth fold highlights & shadow pleats
      for(const fx of [14, 34, 52]){
        ctx.fillStyle = 'rgba(255,240,185,0.12)'; ctx.fillRect(bx+fx, 192, 6, 326);
        ctx.fillStyle = 'rgba(5,10,24,0.28)'; ctx.fillRect(bx+fx+6, 192, 5, 326);
      }
      // Gold emblem & border
      ctx.strokeStyle = '#ECC366'; ctx.lineWidth = 3.5;
      ctx.beginPath(); ctx.moveTo(bx, 188); ctx.lineTo(bx+70, 188); ctx.lineTo(bx+70, 565);
      ctx.lineTo(bx+35, 518); ctx.lineTo(bx, 565); ctx.closePath(); ctx.stroke();
      ctx.fillStyle = '#FFE496'; ctx.beginPath(); ctx.arc(bx+35, 290, 11, 0, Math.PI*2); ctx.fill();
    }

    // 3. Fluted Carved Limestone Columns with Lapis Relief Collars & Stepped Plinths
    function drawColumn(cx){
      const cg = ctx.createLinearGradient(cx-52, 0, cx+52, 0);
      cg.addColorStop(0, '#6B4E2B'); cg.addColorStop(0.28, '#E4C488');
      cg.addColorStop(0.65, '#B78D52'); cg.addColorStop(1, '#583F22');
      ctx.fillStyle = cg; ctx.fillRect(cx-50, 95, 100, 825);
      for(let fx=cx-36; fx<=cx+36; fx+=18){
        ctx.fillStyle = 'rgba(42,26,12,0.22)'; ctx.fillRect(fx-2, 110, 5, 795);
        ctx.fillStyle = 'rgba(255,235,180,0.18)'; ctx.fillRect(fx+3, 110, 2, 795);
      }
      for(const by of [215, 765]){
        ctx.fillStyle = '#183E84'; ctx.fillRect(cx-52, by, 104, 42);
        ctx.strokeStyle = '#F2CA6B'; ctx.lineWidth = 2.5; ctx.strokeRect(cx-52, by, 104, 42);
      }
      ctx.fillStyle = '#C99B4A'; ctx.fillRect(cx-64, 72, 128, 30);
      ctx.fillStyle = '#E5C277'; ctx.fillRect(cx-74, 52, 148, 22);
      ctx.fillStyle = '#9E7336'; ctx.fillRect(cx-68, 902, 136, 26);
      ctx.fillStyle = '#7A5424'; ctx.fillRect(cx-78, 926, 156, 24);
    }
    [145, 385, 1535, 1775].forEach(drawColumn);

    // 4. Perspective Courtyard Flagstone Floor
    const fl = ctx.createLinearGradient(0, 915, 0, 1080);
    fl.addColorStop(0, '#A88454'); fl.addColorStop(1, '#43301D');
    ctx.fillStyle = fl; ctx.fillRect(0, 915, 1920, 165);
    ctx.strokeStyle = 'rgba(32,20,10,0.55)'; ctx.lineWidth = 2.5;
    for(const fy of [936, 968, 1012, 1064]){ ctx.beginPath(); ctx.moveTo(0, fy); ctx.lineTo(1920, fy); ctx.stroke(); }
    for(let fx=-400; fx<=2320; fx+=180){
      ctx.beginPath(); ctx.moveTo(960 + (fx-960)*0.45, 915); ctx.lineTo(fx, 1080); ctx.stroke();
    }
    ctx.fillStyle = '#ECC266'; ctx.fillRect(0, 913, 1920, 5);

    ctx.save(); ctx.filter = 'blur(42px)';
    const sun = ctx.createRadialGradient(960, 150, 20, 960, 190, 520);
    sun.addColorStop(0, 'rgba(255,244,196,0.44)'); sun.addColorStop(0.5, 'rgba(250,198,96,0.16)'); sun.addColorStop(1, 'rgba(250,198,96,0)');
    ctx.fillStyle = sun; ctx.fillRect(360, 0, 1200, 680);
    ctx.restore();
    for(let i=0; i<80; i++){
      ctx.fillStyle = `rgba(255,238,176,${0.18 + rnd()*0.38})`;
      ctx.beginPath(); ctx.arc(350+rnd()*1220, 100+rnd()*760, 1+rnd()*2.4, 0, Math.PI*2); ctx.fill();
    }
    const vig = ctx.createRadialGradient(960, 540, 220, 960, 540, 920);
    vig.addColorStop(0, 'rgba(8,12,26,0.40)'); vig.addColorStop(0.65, 'rgba(10,10,18,0.18)'); vig.addColorStop(1, 'rgba(8,6,10,0.42)');
    ctx.fillStyle = vig; ctx.fillRect(0, 0, 1920, 1080);
    </script>
    """
    out_p = out_dir / "settlement_victory_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_settlement_defeat_bg_v3(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 v3: chipped stepped brick fissure damage + beveled edges + fallen rubble & storm haze."""
    html = """
    <canvas id="c" width="1920" height="1080"></canvas>
    <script>
    const cv = document.getElementById('c');
    const ctx = cv.getContext('2d');
    let seed = 40403;
    function rnd(){ seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

    function drawBricks(x, y, w, h, bw, bh, c0, c1, c2, mc){
      ctx.fillStyle = mc; ctx.fillRect(x, y, w, h);
      for(let r=0; r<Math.ceil(h/bh); r++){
        const py = y + r*bh, ch = Math.min(bh-2, y+h-py);
        if(ch <= 0) continue;
        const off = (r%2)*(bw*0.5);
        for(let bx=x-off; bx<x+w; bx+=bw){
          const rx = Math.max(x, bx+1), rx2 = Math.min(x+w, bx+bw-1), cw = rx2-rx;
          if(cw <= 1) continue;
          const v = rnd();
          ctx.fillStyle = v < 0.25 ? c2 : (v > 0.80 ? c1 : c0);
          ctx.fillRect(rx, py+1, cw, ch);
        }
      }
    }

    const sky = ctx.createLinearGradient(0, 0, 0, 920);
    sky.addColorStop(0, '#05060A'); sky.addColorStop(0.50, '#161B2B'); sky.addColorStop(1, '#1E1920');
    ctx.fillStyle = sky; ctx.fillRect(0, 0, 1920, 1080);

    // Stormy rim glow behind shattered ziggurat silhouette
    const rGlow = ctx.createRadialGradient(960, 420, 80, 960, 460, 560);
    rGlow.addColorStop(0, 'rgba(92,108,148,0.22)'); rGlow.addColorStop(1, 'rgba(20,24,36,0)');
    ctx.fillStyle = rGlow; ctx.fillRect(360, 80, 1200, 760);

    ctx.save(); ctx.filter = 'blur(34px)';
    for(let i=0; i<18; i++){
      ctx.fillStyle = i%2===0 ? 'rgba(54,62,88,0.34)' : 'rgba(18,18,28,0.38)';
      ctx.beginPath(); ctx.ellipse(rnd()*1920, 70+rnd()*380, 220+rnd()*260, 36+rnd()*44, 0, 0, Math.PI*2); ctx.fill();
    }
    ctx.restore();

    // 2. Crumbling Basalt Ziggurat Ruin
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(520, 910); ctx.lineTo(520, 565); ctx.lineTo(645, 565); ctx.lineTo(645, 425);
    ctx.lineTo(770, 425); ctx.lineTo(835, 325); ctx.lineTo(915, 395); ctx.lineTo(1010, 285);
    ctx.lineTo(1110, 365); ctx.lineTo(1185, 455); ctx.lineTo(1320, 455); ctx.lineTo(1320, 610);
    ctx.lineTo(1425, 610); ctx.lineTo(1425, 910); ctx.closePath(); ctx.clip();
    drawBricks(520, 280, 905, 630, 34, 15, '#252734', '#373B4F', '#161720', '#0C0D12');
    ctx.restore();

    // Cracked Ur Relief Medallion + Chipped Stepped Brick Fissure Damage extending deep down ziggurat
    ctx.save();
    ctx.strokeStyle = '#5B647E'; ctx.lineWidth = 7;
    ctx.beginPath(); ctx.arc(960, 495, 118, 0.25, Math.PI*1.10); ctx.stroke();
    ctx.beginPath(); ctx.arc(960, 495, 118, Math.PI*1.24, Math.PI*1.85); ctx.stroke();
    const cleft = [
      [924,334, 14,15], [912,349, 18,16],
      [902,365, 20,16], [918,381, 22,15], [932,396, 26,15], [946,411, 24,16],
      [956,427, 28,15], [944,442, 30,15], [936,457, 26,16], [952,473, 32,15],
      [964,488, 28,15], [950,503, 30,16], [934,519, 28,15], [942,534, 32,16],
      [958,550, 26,15], [974,565, 28,16], [984,581, 24,15], [992,596, 26,16],
      [1002,612, 22,15], [1008,627, 18,16], [994,643, 24,16], [982,659, 20,16],
      [974,675, 18,16], [964,691, 14,16],
    ];
    cleft.forEach(([cx, cy, cw, ch]) => {
      ctx.fillStyle = '#565D78'; ctx.fillRect(cx - 6, cy, 6, ch);
      ctx.fillStyle = '#444A5E'; ctx.fillRect(cx + cw, cy, 5, ch);
      ctx.fillStyle = '#06070B'; ctx.fillRect(cx, cy, cw, ch);
    });
    ctx.strokeStyle = '#07080C'; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.moveTo(944, 442); ctx.lineTo(896, 464); ctx.lineTo(868, 502); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(976, 565); ctx.lineTo(1034, 590); ctx.lineTo(1066, 634); ctx.stroke();
    ctx.restore();

    // 3. Fractured Fluted Basalt Columns
    function drawBrokenCol(cx, topL, topR){
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cx-54, 930); ctx.lineTo(cx-54, topL);
      ctx.lineTo(cx-12, (topL+topR)*0.5 + 24);
      ctx.lineTo(cx+18, (topL+topR)*0.5 - 16);
      ctx.lineTo(cx+54, topR); ctx.lineTo(cx+54, 930); ctx.closePath(); ctx.clip();
      const cg = ctx.createLinearGradient(cx-54, 0, cx+54, 0);
      cg.addColorStop(0, '#161720'); cg.addColorStop(0.45, '#3A3E50'); cg.addColorStop(1, '#111218');
      ctx.fillStyle = cg; ctx.fillRect(cx-54, 100, 108, 830);
      for(let fx=cx-36; fx<=cx+36; fx+=18){
        ctx.fillStyle = 'rgba(6,6,10,0.42)'; ctx.fillRect(fx-2, 100, 5, 830);
      }
      ctx.restore();
    }
    drawBrokenCol(150, 175, 260); drawBrokenCol(390, 430, 355);
    drawBrokenCol(1530, 325, 415); drawBrokenCol(1770, 210, 145);

    // 4. Perspective Cracked Floor & Fallen Masonry Chunks
    const fl = ctx.createLinearGradient(0, 905, 0, 1080);
    fl.addColorStop(0, '#1D1F2A'); fl.addColorStop(1, '#0C0D12');
    ctx.fillStyle = fl; ctx.fillRect(0, 905, 1920, 175);
    ctx.strokeStyle = '#07080B'; ctx.lineWidth = 3;
    for(const fy of [932, 972, 1022]){ ctx.beginPath(); ctx.moveTo(0, fy); ctx.lineTo(1920, fy); ctx.stroke(); }
    for(let i=0; i<34; i++){
      const rx = 100 + rnd()*1720, ry = 880 + rnd()*140, rw = 20 + rnd()*48, rh = 12 + rnd()*26;
      ctx.fillStyle = i%2===0 ? '#323646' : '#1E202B';
      ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(rx+rw, ry+4); ctx.lineTo(rx+rw*0.8, ry+rh); ctx.lineTo(rx-4, ry+rh*0.8); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#4B5166'; ctx.lineWidth = 1.5; ctx.stroke();
    }

    // 5. Extinguished Bronze Braziers + Volumetric Smoke
    function drawSmokingBrazier(bx, by){
      ctx.save(); ctx.filter = 'blur(20px)';
      for(let s=0; s<12; s++){
        const sy = by - 25 - s*28, sx = bx + Math.sin(s*0.7)*18 + s*3, sr = 18 + s*7;
        ctx.fillStyle = `rgba(116,126,152,${0.20 - s*0.012})`;
        ctx.beginPath(); ctx.arc(sx, sy, sr, 0, Math.PI*2); ctx.fill();
      }
      ctx.restore();
      const eg = ctx.createRadialGradient(bx, by-4, 2, bx, by-4, 52);
      eg.addColorStop(0, 'rgba(220,76,34,0.58)'); eg.addColorStop(1, 'rgba(220,76,34,0)');
      ctx.fillStyle = eg; ctx.fillRect(bx-56, by-56, 112, 112);
      ctx.fillStyle = '#1D1E26'; ctx.fillRect(bx-9, by+22, 18, 92);
      ctx.fillStyle = '#2B2D38';
      ctx.beginPath(); ctx.moveTo(bx-38, by); ctx.lineTo(bx+38, by); ctx.lineTo(bx+24, by+24); ctx.lineTo(bx-24, by+24); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = '#090A0E'; ctx.lineWidth = 2.5; ctx.stroke();
    }
    drawSmokingBrazier(545, 792);
    drawSmokingBrazier(1375, 792);

    ctx.save(); ctx.filter = 'blur(36px)';
    const mist = ctx.createLinearGradient(0, 680, 0, 1080);
    mist.addColorStop(0, 'rgba(65,74,98,0)'); mist.addColorStop(0.65, 'rgba(54,62,82,0.34)'); mist.addColorStop(1, 'rgba(14,16,24,0.78)');
    ctx.fillStyle = mist; ctx.fillRect(0, 680, 1920, 400);
    ctx.restore();
    for(let i=0; i<110; i++){
      ctx.fillStyle = rnd()<0.38 ? 'rgba(232,98,52,0.65)' : 'rgba(136,146,170,0.48)';
      ctx.beginPath(); ctx.arc(80+rnd()*1760, 120+rnd()*900, 1+rnd()*2.4, 0, Math.PI*2); ctx.fill();
    }
    </script>
    """
    out_p = out_dir / "settlement_defeat_bg.png"
    render_html_to_rgba(html, 1920, 1080, out_p, transparent=False)
    return out_p, out_p


def build_turn_banner_v3(out_dir: Path, is_player: bool) -> tuple[Path, Path]:
    """512x96 v3: clean wingtip stroke alignment on enemy, boosted cartouche speculars & carved plaque bevels."""
    if is_player:
        html = """
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="96" viewBox="0 0 512 96">
          <defs>
            <linearGradient id="gBronze3" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#F2B456"/><stop offset="55%" stop-color="#A66A24"/><stop offset="100%" stop-color="#4A2B0A"/>
            </linearGradient>
            <linearGradient id="gMoss3" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#227A56"/><stop offset="100%" stop-color="#0B2A1C"/>
            </linearGradient>
            <linearGradient id="gLeather3" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#583722"/><stop offset="100%" stop-color="#26150C"/>
            </linearGradient>
            <linearGradient id="gTusk3" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#FFF5D6"/><stop offset="100%" stop-color="#9A7E4E"/>
            </linearGradient>
          </defs>
          <polygon points="8,48 96,26 104,48 96,70" fill="url(#gBronze3)" stroke="#1A1008" stroke-width="2.5"/>
          <line x1="16" y1="48" x2="90" y2="48" stroke="#FFF2B8" stroke-width="2" opacity="0.8"/>
          <path d="M98,23 C64,6 34,10 16,21 C44,24 68,30 88,41 Z" fill="url(#gTusk3)" stroke="#1E130A" stroke-width="2"/>
          <path d="M98,73 C64,90 34,86 16,75 C44,72 68,66 88,55 Z" fill="url(#gTusk3)" stroke="#1E130A" stroke-width="2"/>

          <polygon points="504,48 416,26 408,48 416,70" fill="url(#gBronze3)" stroke="#1A1008" stroke-width="2.5"/>
          <line x1="496" y1="48" x2="422" y2="48" stroke="#FFF2B8" stroke-width="2" opacity="0.8"/>
          <path d="M414,23 C448,6 478,10 496,21 C468,24 444,30 424,41 Z" fill="url(#gTusk3)" stroke="#1E130A" stroke-width="2"/>
          <path d="M414,73 C448,90 478,86 496,75 C468,72 444,66 424,55 Z" fill="url(#gTusk3)" stroke="#1E130A" stroke-width="2"/>

          <polygon points="94,20 224,20 232,14 280,14 288,20 418,20 428,48 414,76 338,76 330,70 322,76 184,76 176,70 168,76 98,76 84,48"
                   fill="url(#gLeather3)" stroke="#1A1008" stroke-width="3"/>
          <polygon points="102,26 410,26 418,48 408,70 104,70 94,48" fill="url(#gBronze3)" stroke="#1F1208" stroke-width="2"/>
          <polygon points="110,31 402,31 409,48 401,64 111,64 103,48" fill="url(#gMoss3)" stroke="#111A14" stroke-width="2"/>
          <!-- Inner carved specular rim & rivets -->
          <line x1="114" y1="33" x2="398" y2="33" stroke="#7AF0BA" stroke-width="1.4" opacity="0.45"/>
          <rect x="134" y="24" width="14" height="48" fill="url(#gBronze3)" stroke="#1E1208" stroke-width="1.6"/>
          <rect x="364" y="24" width="14" height="48" fill="url(#gBronze3)" stroke="#1E1208" stroke-width="1.6"/>
          <circle cx="141" cy="33" r="2.4" fill="#FFF0A8"/><circle cx="141" cy="63" r="2.4" fill="#FFF0A8"/>
          <circle cx="371" cy="33" r="2.4" fill="#FFF0A8"/><circle cx="371" cy="63" r="2.4" fill="#FFF0A8"/>
          <!-- Faceted Emerald War-Stone Boss -->
          <polygon points="256,4 273,17 256,30 239,17" fill="#46EE9E" stroke="#18120B" stroke-width="2.5"/>
          <polygon points="256,8 266,17 256,24 246,17" fill="#B2FFDC" opacity="0.8"/>
          <polygon points="116,48 122,42 128,48 122,54" fill="#46EE9E" stroke="#1E1208" stroke-width="1.5"/>
          <polygon points="384,48 390,42 396,48 390,54" fill="#46EE9E" stroke="#1E1208" stroke-width="1.5"/>
        </svg>
        """
        out_p = out_dir / "banner_turn_player.png"
    else:
        rosette = _rosette_svg(256, 17, 13, gold_hi="#FFF1A8", gold_lo="#A87020", core="#F04054")
        html = f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="96" viewBox="0 0 512 96">
          <defs>
            <linearGradient id="rWing3" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#CC2E44"/><stop offset="100%" stop-color="#541020"/>
            </linearGradient>
            <linearGradient id="rLapis3" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#2654AD"/><stop offset="100%" stop-color="#0E1E4A"/>
            </linearGradient>
            <linearGradient id="rGold3" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#FFF2AE"/><stop offset="52%" stop-color="#DBA238"/><stop offset="100%" stop-color="#6E4410"/>
            </linearGradient>
          </defs>
          <!-- Cleanly aligned Assyrian Feathered Wings (inner lapis inset inside crimson wing borders) -->
          <path d="M134,26 L12,12 L34,28 L20,35 L46,45 L28,53 L62,62 L44,70 L102,78 L138,72 Z" fill="url(#rWing3)" stroke="#1E1008" stroke-width="2.5"/>
          <path d="M130,33 L48,24 L62,36 L44,44 L78,56 L130,63 Z" fill="url(#rLapis3)" stroke="#FFE89A" stroke-width="1.4"/>
          <line x1="34" y1="28" x2="120" y2="38" stroke="#FFD678" stroke-width="1.2" opacity="0.65"/>
          <line x1="46" y1="45" x2="120" y2="49" stroke="#FFD678" stroke-width="1.2" opacity="0.65"/>

          <path d="M378,26 L500,12 L478,28 L492,35 L466,45 L484,53 L450,62 L468,70 L410,78 L374,72 Z" fill="url(#rWing3)" stroke="#1E1008" stroke-width="2.5"/>
          <path d="M382,33 L464,24 L450,36 L468,44 L434,56 L382,63 Z" fill="url(#rLapis3)" stroke="#FFE89A" stroke-width="1.4"/>
          <line x1="478" y1="28" x2="392" y2="38" stroke="#FFD678" stroke-width="1.2" opacity="0.65"/>
          <line x1="466" y1="45" x2="392" y2="49" stroke="#FFD678" stroke-width="1.2" opacity="0.65"/>

          <!-- Royal Stepped Cartouche with Boosted Gold Speculars -->
          <polygon points="122,20 390,20 412,48 390,78 122,78 100,48" fill="url(#rGold3)" stroke="#1E1008" stroke-width="3"/>
          <polygon points="128,26 384,26 402,48 384,72 128,72 110,48" fill="url(#rLapis3)" stroke="#1E1008" stroke-width="2"/>
          <polygon points="134,31 378,31 392,48 378,67 134,67 120,48" fill="none" stroke="#FFF3B8" stroke-width="1.8" opacity="0.9"/>
          <line x1="138" y1="32" x2="374" y2="32" stroke="#FFFFFF" stroke-width="1.2" opacity="0.5"/>

          <!-- Stepped Ziggurat Crown + Ur Solar Rosette -->
          <polygon points="218,24 294,24 284,13 228,13" fill="url(#rGold3)" stroke="#1E1008" stroke-width="2"/>
          <polygon points="232,13 280,13 272,4 240,4" fill="url(#rGold3)" stroke="#1E1008" stroke-width="2"/>
          {rosette}
          <polygon points="120,48 128,41 136,48 128,55" fill="#FF5264" stroke="#FFF0A8" stroke-width="1.6"/>
          <polygon points="376,48 384,41 392,48 384,55" fill="#FF5264" stroke="#FFF0A8" stroke-width="1.6"/>
        </svg>
        """
        out_p = out_dir / "banner_turn_enemy.png"

    render_html_to_rgba(html, 512, 96, out_p, transparent=True)
    return out_p, out_p


def _snap_clean_edges(img: Image.Image, thresh: int = 128) -> Image.Image:
    """Snap soft corner/perimeter AA pixels cleanly to eliminate stray semi-transparent pixels."""
    arr = np.array(img.convert("RGBA"))
    a = arr[:, :, 3]
    semi = (a > 0) & (a < 255)
    arr[semi & (a >= thresh), 3] = 255
    arr[semi & (a < thresh), :] = 0
    return Image.fromarray(arr, "RGBA")


def _theme_panel_v3_svg(w: int, h: int, tname: str, p: dict[str, str], state: str, uid: str) -> str:
    """v3 sculpted UI panels/buttons/dice_tray: stronger inner dual-bevel relief, catchlights & Mesopotamian clasp notches."""
    bg0, bg1 = p["bg0"], p["bg1"]
    hi, mid, lo = p["bevel_hi"], p["bevel_mid"], p["bevel_lo"]
    gem, gem_hi = p["gem"], p["gem_hi"]
    out = p["outline"]
    m = 1
    dy = 0
    top_rim, bot_rim = hi, lo
    inner_fx = ""

    if state == "hover":
        if tname == "lapis_gold":
            bg0, bg1 = "#3558A8", "#1E3674"
        elif tname == "obsidian_crimson":
            bg0, bg1 = "#6E2033", "#36101B"
        else:
            bg0, bg1 = "#7A5B3E", "#4D3624"
        hi = "#FFF9D6"
        gem = gem_hi
        top_rim, bot_rim = "#FFF9D6", mid
        inner_fx = (
            f'<rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="8" fill="#FFFFFF" opacity="0.24"/>'
            f'<rect x="{7+m}" y="{7+m}" width="{w-14-2*m}" height="{h-14-2*m}" fill="none" stroke="{hi}" stroke-width="1.4" opacity="0.65"/>'
        )
    elif state == "pressed":
        if tname == "lapis_gold":
            bg0, bg1 = "#080D1D", "#050914"
            catch_col = "#365B9E"
        elif tname == "obsidian_crimson":
            bg0, bg1 = "#0E070A", "#060305"
            catch_col = "#6E1A2A"
        else:
            bg0, bg1 = "#19110C", "#0F0A07"
            catch_col = "#7C5A34"
        dy = 2
        top_rim, bot_rim = "#09090D", mid
        hi, lo = lo, mid
        inner_fx = (
            f'<rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="10" fill="#000000" opacity="0.66"/>'
            f'<rect x="{5+m}" y="{5+m}" width="6" height="{h-10-2*m}" fill="#000000" opacity="0.45"/>'
            # 1px lower inner catchlight for depressed bezel depth!
            f'<line x1="{7+m}" y1="{h-6-m}" x2="{w-7-m}" y2="{h-6-m}" stroke="{catch_col}" stroke-width="1.5" opacity="0.95"/>'
        )
    elif state == "disabled":
        bg0, bg1 = "#292B33", "#1A1C23"
        hi, mid, lo = "#7A7E8B", "#505460", "#30333C"
        top_rim, bot_rim = "#646874", "#262830"
        gem = "#545864"
        # Etched diagonal stone lines indicating inactive slab
        stripes = [
            f'<line x1="{sx}" y1="6" x2="{sx-14}" y2="{h-6}" stroke="#3E424E" stroke-width="2" opacity="0.5"/>'
            for sx in range(36, w - 20, 28)
        ]
        inner_fx = "".join(stripes)
    elif state == "tray":
        bg0, bg1 = "#0A0C14", "#04060B"
        top_rim, bot_rim = lo, hi
        wells = []
        for idx, wx in enumerate((44, 100, 156, 212)):
            wy = h // 2
            wells.append(
                f'<circle cx="{wx}" cy="{wy}" r="21" fill="#05060A" stroke="{mid}" stroke-width="2.4"/>'
                f'<circle cx="{wx}" cy="{wy}" r="18" fill="none" stroke="{hi}" stroke-width="1.1" opacity="0.65"/>'
                f'<path d="M{wx-17},{wy-5} A18,18 0 0,1 {wx+17},{wy-5}" fill="none" stroke="#000000" stroke-width="3.5"/>'
                f'<polygon points="{wx},{wy-13} {wx+12},{wy+9} {wx-12},{wy+9}" fill="#141928" stroke="{hi}" stroke-width="1.5" opacity="0.92"/>'
                f'<circle cx="{wx}" cy="{wy-10}" r="2.6" fill="{gem_hi}" opacity="0.88"/>'
            )
            if idx < 3:
                dx = wx + 28
                wells.append(
                    f'<polygon points="{dx},{wy-10} {dx+3},{wy} {dx},{wy+10} {dx-3},{wy}" fill="{mid}" opacity="0.72"/>'
                )
        inner_fx = "".join(wells)
        outer_poly = (
            f"20,2 {w-20},2 {w-20},9 {w-10},9 {w-10},16 {w-2},16 "
            f"{w-2},{h-16} {w-10},{h-16} {w-10},{h-9} {w-20},{h-9} {w-20},{h-2} "
            f"20,{h-2} 20,{h-9} 10,{h-9} 10,{h-16} 2,{h-16} "
            f"2,16 10,16 10,9 20,9"
        )
        inner_poly = (
            f"22,7 {w-22},7 {w-22},13 {w-14},13 {w-14},20 {w-7},20 "
            f"{w-7},{h-20} {w-14},{h-20} {w-14},{h-13} {w-22},{h-13} {w-22},{h-7} "
            f"22,{h-7} 22,{h-13} 14,{h-13} 14,{h-20} 7,{h-20} "
            f"7,20 14,20 14,13 22,13"
        )
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
          <defs>
            <linearGradient id="bg_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{bg0}"/><stop offset="100%" stop-color="{bg1}"/>
            </linearGradient>
            <linearGradient id="rim_{uid}" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="{top_rim}"/><stop offset="52%" stop-color="{mid}"/><stop offset="100%" stop-color="{bot_rim}"/>
            </linearGradient>
          </defs>
          <polygon points="{outer_poly}" fill="url(#rim_{uid})" stroke="{out}" stroke-width="2"/>
          <polygon points="{inner_poly}" fill="url(#bg_{uid})" stroke="{out}" stroke-width="1.6"/>
          <line x1="24" y1="4.5" x2="{w-24}" y2="4.5" stroke="{hi}" stroke-width="1.5" opacity="0.85"/>
          <line x1="24" y1="{h-4.5}" x2="{w-24}" y2="{h-4.5}" stroke="{lo}" stroke-width="1.5" opacity="0.85"/>
          {inner_fx}
          <polygon points="14,{h//2-4} 18,{h//2} 14,{h//2+4} 10,{h//2}" fill="{gem}" stroke="{out}" stroke-width="1"/>
          <polygon points="{w-14},{h//2-4} {w-10},{h//2} {w-14},{h//2+4} {w-18},{h//2}" fill="{gem}" stroke="{out}" stroke-width="1"/>
        </svg>
        """

    # Theme-distinct carved dual-bevel reliefs & center Mesopotamian clasp
    ornament = (
        f'<rect x="{8+m}" y="{8+m}" width="{w-16-2*m}" height="{h-16-2*m}" fill="none" stroke="{mid}" stroke-width="1.2" opacity="0.62"/>'
        f'<polygon points="{w//2-14},{1+m} {w//2+14},{1+m} {w//2+10},{7+m+dy} {w//2-10},{7+m+dy}" fill="{mid}" stroke="{out}" stroke-width="1.1"/>'
        f'<polygon points="{w//2-10},{h-7-m} {w//2+10},{h-7-m} {w//2+14},{h-1-m} {w//2-14},{h-1-m}" fill="{mid}" stroke="{out}" stroke-width="1.1"/>'
    )
    if tname == "lapis_gold":
        ornament += (
            f'<path d="M{10+m},{13+m+dy} h12 v7 h-6 v-3.5 h3" fill="none" stroke="{hi}" stroke-width="1.8"/>'
            f'<path d="M{w-10-m},{13+m+dy} h-12 v7 h6 v-3.5 h-3" fill="none" stroke="{hi}" stroke-width="1.8"/>'
            f'<path d="M{10+m},{h-13-m} h12 v-7 h-6 v3.5 h3" fill="none" stroke="{hi}" stroke-width="1.8"/>'
            f'<path d="M{w-10-m},{h-13-m} h-12 v-7 h6 v3.5 h-3" fill="none" stroke="{hi}" stroke-width="1.8"/>'
        )
    elif tname == "obsidian_crimson":
        teeth = []
        for tx in range(28, w - 28, 16):
            if abs(tx - w // 2) < 16:
                continue
            teeth.append(f'<polygon points="{tx},{5+m+dy} {tx+4.5},{10+m+dy} {tx+9},{5+m+dy}" fill="{hi}" opacity="0.85"/>')
            teeth.append(f'<polygon points="{tx},{h-5-m} {tx+4.5},{h-10-m} {tx+9},{h-5-m}" fill="{hi}" opacity="0.75"/>')
        ornament += "".join(teeth)
    else:
        notches = []
        for nx in range(26, w - 26, 22):
            if abs(nx - w // 2) < 16:
                continue
            notches.append(f'<rect x="{nx}" y="{4+m+dy}" width="11" height="4" fill="{lo}" stroke="{hi}" stroke-width="0.6"/>')
            notches.append(f'<rect x="{nx}" y="{h-8-m}" width="11" height="4" fill="{lo}" stroke="{hi}" stroke-width="0.6"/>')
        ornament += "".join(notches)

    # Subtle vertical stone/metal sheen band so v3 interior differs richly from flat v2 gradient
    sheen = (
        f'<linearGradient id="sh_{uid}" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="#FFFFFF" stop-opacity="0"/>'
        f'<stop offset="32%" stop-color="#FFFFFF" stop-opacity="0.10"/>'
        f'<stop offset="50%" stop-color="#FFFFFF" stop-opacity="0.02"/>'
        f'<stop offset="72%" stop-color="#000000" stop-opacity="0.12"/>'
        f'<stop offset="100%" stop-color="#000000" stop-opacity="0"/>'
        f'</linearGradient>'
    )

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
      <defs>
        <linearGradient id="bg_{uid}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="{bg0}"/><stop offset="100%" stop-color="{bg1}"/>
        </linearGradient>
        <linearGradient id="rim_{uid}" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{top_rim}"/><stop offset="52%" stop-color="{mid}"/><stop offset="100%" stop-color="{bot_rim}"/>
        </linearGradient>
        {sheen}
      </defs>
      <polygon points="{4+m},{1+m} {w-4-m},{1+m} {w-1-m},{4+m} {w-1-m},{h-4-m} {w-4-m},{h-1-m} {4+m},{h-1-m} {1+m},{h-4-m} {1+m},{4+m}"
               fill="url(#rim_{uid})" stroke="{out}" stroke-width="2"/>
      <rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="{h-10-2*m}" fill="url(#bg_{uid})" stroke="{out}" stroke-width="1.6"/>
      <rect x="{5+m}" y="{5+m}" width="{w-10-2*m}" height="{h-10-2*m}" fill="url(#sh_{uid})"/>
      <line x1="{6+m}" y1="{3+m}" x2="{w-6-m}" y2="{3+m}" stroke="{top_rim}" stroke-width="1.5" opacity="0.92"/>
      <line x1="{6+m}" y1="{h-3-m}" x2="{w-6-m}" y2="{h-3-m}" stroke="{bot_rim}" stroke-width="1.5" opacity="0.92"/>
      {inner_fx}
      {ornament}
      <polygon points="{6+m},{3+m+dy} {9+m},{6+m+dy} {6+m},{9+m+dy} {3+m},{6+m+dy}" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <polygon points="{w-6-m},{3+m+dy} {w-3-m},{6+m+dy} {w-6-m},{9+m+dy} {w-9-m},{6+m+dy}" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <polygon points="{6+m},{h-9-m} {9+m},{h-6-m} {6+m},{h-3-m} {3+m},{h-6-m}" fill="{gem}" stroke="{out}" stroke-width="1"/>
      <polygon points="{w-6-m},{h-9-m} {w-3-m},{h-6-m} {w-6-m},{h-3-m} {w-9-m},{h-6-m}" fill="{gem}" stroke="{out}" stroke-width="1"/>
    </svg>
    """


def _theme_bar_v3_svg(w: int, h: int, tname: str, p: dict[str, str], is_fill: bool, uid: str) -> str:
    if not is_fill:
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
          <defs>
            <linearGradient id="bb_rim3_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{p['bevel_hi']}"/><stop offset="50%" stop-color="{p['bevel_mid']}"/><stop offset="100%" stop-color="{p['bevel_lo']}"/>
            </linearGradient>
            <linearGradient id="bb_in3_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#04060B"/><stop offset="100%" stop-color="{p['bg1']}"/>
            </linearGradient>
          </defs>
          <polygon points="4,1 {w-4},1 {w-1},4 {w-1},{h-4} {w-4},{h-1} 4,{h-1} 1,{h-4} 1,4"
                   fill="url(#bb_rim3_{uid})" stroke="{p['outline']}" stroke-width="1.8"/>
          <rect x="2" y="2" width="16" height="{h-4}" fill="{p['bevel_lo']}" stroke="{p['outline']}" stroke-width="1.2"/>
          <rect x="{w-18}" y="2" width="16" height="{h-4}" fill="{p['bevel_lo']}" stroke="{p['outline']}" stroke-width="1.2"/>
          <polygon points="10,{h//2-5} 15,{h//2} 10,{h//2+5} 5,{h//2}" fill="{p['gem_hi']}" stroke="{p['outline']}" stroke-width="1"/>
          <polygon points="{w-10},{h//2-5} {w-5},{h//2} {w-10},{h//2+5} {w-15},{h//2}" fill="{p['gem_hi']}" stroke="{p['outline']}" stroke-width="1"/>
          <rect x="20" y="4" width="{w-40}" height="{h-8}" fill="url(#bb_in3_{uid})" stroke="{p['outline']}" stroke-width="1.5"/>
          <rect x="21" y="5" width="{w-42}" height="4" fill="#000000" opacity="0.72"/>
          <line x1="21" y1="{h-5}" x2="{w-21}" y2="{h-5}" stroke="{p['bevel_hi']}" stroke-width="1.2" opacity="0.65"/>
          <polygon points="{w//4-3},1 {w//4+3},1 {w//4},6" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <polygon points="{w//2-4},1 {w//2+4},1 {w//2},7" fill="{p['gem_hi']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <polygon points="{(3*w)//4-3},1 {(3*w)//4+3},1 {(3*w)//4},6" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <polygon points="{w//4-3},{h-1} {w//4+3},{h-1} {w//4},{h-6}" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <polygon points="{w//2-4},{h-1} {w//2+4},{h-1} {w//2},{h-7}" fill="{p['gem_hi']}" stroke="{p['outline']}" stroke-width="0.9"/>
          <polygon points="{(3*w)//4-3},{h-1} {(3*w)//4+3},{h-1} {(3*w)//4},{h-6}" fill="{p['bevel_hi']}" stroke="{p['outline']}" stroke-width="0.9"/>
        </svg>
        """
    # Crisp rx=0 glazed enamel bar fill with bold stepped Mesopotamian gem-scale blocks (zero soft corners!)
    grad_map = {
        "lapis_gold": ("#16449A", "#3D92EC", "#FFE680"),
        "obsidian_crimson": ("#761222", "#E2384C", "#FFC866"),
        "sandstone_bronze": ("#166E82", "#48C4DC", "#FFDC84"),
    }
    c0, c1, c2 = grad_map[tname]
    blocks = []
    for cx in range(0, w, 16):
        blocks.append(f'<rect x="{cx+2}" y="4" width="10" height="8" fill="#FFFFFF" opacity="0.34"/>')
        blocks.append(f'<rect x="{cx+13}" y="4" width="2" height="{h-8}" fill="#080A12" opacity="0.36"/>')
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
      <defs>
        <linearGradient id="bf3_{uid}" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="{c0}"/><stop offset="56%" stop-color="{c1}"/><stop offset="100%" stop-color="{c2}"/>
        </linearGradient>
      </defs>
      <rect x="0" y="3" width="{w}" height="{h-6}" fill="url(#bf3_{uid})"/>
      {"".join(blocks)}
      <rect x="0" y="3" width="{w}" height="3" fill="#FFFFFF" opacity="0.58"/>
      <rect x="0" y="10" width="{w}" height="3" fill="#FFFFFF" opacity="0.22"/>
      <rect x="0" y="{h-6}" width="{w}" height="3" fill="#000000" opacity="0.40"/>
    </svg>
    """


def _theme_star_v3_svg(filled: bool, tname: str, p: dict[str, str]) -> str:
    """256x256 v3 FIX BLOCKER: bright gleaming star_filled (r=48..92, no dark inner stroke) vs dim dark star_empty."""
    if filled:
        fill_map = {
            "lapis_gold": ("#FFE878", "#E6A228", "#62B8FF"),
            "obsidian_crimson": ("#FFD668", "#EA4A3E", "#FF7E68"),
            "sandstone_bronze": ("#FFE596", "#D9943A", "#5CE2EE"),
        }
        hi_ray, lo_ray, core = fill_map[tname]
        rays = []
        for i in range(8):
            a_tip = i * math.pi / 4.0 - math.pi / 2.0
            a_l = a_tip - math.pi / 8.0
            a_r = a_tip + math.pi / 8.0
            tx, ty = 128 + math.cos(a_tip) * 92, 128 + math.sin(a_tip) * 92
            lx, ly = 128 + math.cos(a_l) * 48, 128 + math.sin(a_l) * 48
            rx, ry = 128 + math.cos(a_r) * 48, 128 + math.sin(a_r) * 48
            # Faceted bright + mid gold halves with ZERO dark inner SVG stroke!
            rays.append(f'<polygon points="128,128 {lx:.1f},{ly:.1f} {tx:.1f},{ty:.1f}" fill="{hi_ray}" stroke="none"/>')
            rays.append(f'<polygon points="128,128 {tx:.1f},{ty:.1f} {rx:.1f},{ry:.1f}" fill="{lo_ray}" stroke="none"/>')
        return f"""
        <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
          {"".join(rays)}
          <circle cx="128" cy="128" r="28" fill="{core}" stroke="#FFF7C8" stroke-width="6"/>
          <circle cx="120" cy="120" r="9" fill="#FFFFFF"/>
        </svg>
        """
    # Empty star: deeply recessed hollow dark star socket inside a muted dim bevel rim (~45% brightness)
    outer_pts = []
    inner_pts = []
    for i in range(16):
        ang = i * math.pi / 8.0 - math.pi / 2.0
        ro = 86.0 if (i % 2 == 0) else 34.0
        ri = 64.0 if (i % 2 == 0) else 22.0
        outer_pts.append(f"{128 + math.cos(ang)*ro:.1f},{128 + math.sin(ang)*ro:.1f}")
        inner_pts.append(f"{128 + math.cos(ang)*ri:.1f},{128 + math.sin(ang)*ri:.1f}")
    dim_rim = {"lapis_gold": "#5A6278", "obsidian_crimson": "#6B4E56", "sandstone_bronze": "#6B5E4A"}[tname]
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      <polygon points="{" ".join(outer_pts)}" fill="{dim_rim}" stroke="none"/>
      <polygon points="{" ".join(inner_pts)}" fill="#161820" stroke="none"/>
      <circle cx="128" cy="128" r="24" fill="#0E1016" stroke="#363B4A" stroke-width="5"/>
    </svg>
    """


def _theme_skull_v3_svg(p: dict[str, str]) -> str:
    """256x256 v3 skull with Mesopotamian bronze headband, brow fracture & sharper cheekbones/teeth."""
    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      <path d="M50,116 C50,56 84,28 128,28 C172,28 206,56 206,116 C206,144 190,162 174,174 L174,222 L82,222 L82,174 C66,162 50,144 50,116 Z"
            fill="{p['skull_bone']}" stroke="{p['outline']}" stroke-width="14"/>
      <!-- Mesopotamian bronze war-circlet across forehead + vertical cranium crack -->
      <rect x="56" y="70" width="144" height="20" rx="6" fill="{p['bevel_mid']}" stroke="{p['outline']}" stroke-width="8"/>
      <polygon points="128,62 140,80 128,98 116,80" fill="{p['gem']}" stroke="{p['outline']}" stroke-width="6"/>
      <polyline points="154,32 144,54 158,70" fill="none" stroke="{p['outline']}" stroke-width="8" stroke-linecap="round"/>
      <circle cx="94" cy="122" r="23" fill="{p['skull_eye']}" stroke="{p['outline']}" stroke-width="10"/>
      <circle cx="162" cy="122" r="23" fill="{p['skull_eye']}" stroke="{p['outline']}" stroke-width="10"/>
      <polygon points="128,140 112,168 144,168" fill="{p['outline']}"/>
      <rect x="84" y="182" width="88" height="38" fill="{p['skull_bone']}" stroke="{p['outline']}" stroke-width="10"/>
      <line x1="113" y1="182" x2="113" y2="220" stroke="{p['outline']}" stroke-width="12"/>
      <line x1="143" y1="182" x2="143" y2="220" stroke="{p['outline']}" stroke-width="12"/>
    </svg>
    """


def build_ui_themes_v3(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 33 v3 theme elements (zero stray semi-transparent pixels + fixed star polarity)."""
    results: list[tuple[str, Path, Path]] = []
    for tname in UI_THEMES:
        p = THEME_CSS_PALETTES[tname]
        out_rgb = tuple(int(p["outline"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        layout: list[tuple[str, int, int, int, int, str]] = [
            ("panel_9slice", 0, 0, 96, 96, _theme_panel_v3_svg(96, 96, tname, p, "normal", f"{tname}_p9_3")),
            ("btn_normal", 110, 0, 192, 48, _theme_panel_v3_svg(192, 48, tname, p, "normal", f"{tname}_bn_3")),
            ("btn_hover", 316, 0, 192, 48, _theme_panel_v3_svg(192, 48, tname, p, "hover", f"{tname}_bh_3")),
            ("btn_pressed", 110, 60, 192, 48, _theme_panel_v3_svg(192, 48, tname, p, "pressed", f"{tname}_bp_3")),
            ("btn_disabled", 316, 60, 192, 48, _theme_panel_v3_svg(192, 48, tname, p, "disabled", f"{tname}_bd_3")),
            ("dice_tray", 0, 120, 256, 72, _theme_panel_v3_svg(256, 72, tname, p, "tray", f"{tname}_dt_3")),
            ("bar_bg", 270, 120, 192, 24, _theme_bar_v3_svg(192, 24, tname, p, False, f"{tname}_bb_3")),
            ("bar_fill", 270, 156, 192, 24, _theme_bar_v3_svg(192, 24, tname, p, True, f"{tname}_bf_3")),
        ]
        blocks = [
            f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;">{svg}</div>'
            for _, x, y, w, h, svg in layout
        ]
        html = f'<div style="position:relative;width:540px;height:210px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_theme_sheet_v3_{tname}.png"
        render_html_to_rgba(html, 540, 210, sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for elem, x, y, w, h, _ in layout:
            item_id = f"{tname}_{elem}"
            ep = out_dir / f"{item_id}.png"
            crop = _snap_clean_edges(sheet_im.crop((x, y, x + w, y + h)), thresh=128)
            crop.save(ep, optimize=True)
            results.append((item_id, ep, ep))

        icon_specs = [
            ("star_filled", _theme_star_v3_svg(True, tname, p)),
            ("star_empty", _theme_star_v3_svg(False, tname, p)),
            ("icon_skull", _theme_skull_v3_svg(p)),
        ]
        iblocks = [
            f'<div style="position:absolute;left:{idx*256}px;top:0;width:256px;height:256px;">{svg}</div>'
            for idx, (_, svg) in enumerate(icon_specs)
        ]
        ihtml = f'<div style="position:relative;width:768px;height:256px;">{"".join(iblocks)}</div>'
        isheet_p = out_dir / f"_theme_icons_v3_{tname}.png"
        render_html_to_rgba(ihtml, 768, 256, isheet_p, transparent=True)
        isheet_im = Image.open(isheet_p).convert("RGBA")
        for idx, (elem, _) in enumerate(icon_specs):
            item_id = f"{tname}_{elem}"
            cp = out_dir / f"{item_id}_concept.png"
            ep = out_dir / f"{item_id}.png"
            crop = isheet_im.crop((idx * 256, 0, (idx + 1) * 256, 256))
            crop.save(cp, optimize=True)
            px_im = fixed_canvas_pixelize(crop, 32, 32, colors=16, alpha_thresh=0.42, outline_rgb=out_rgb, min_component=1)
            px_im.save(ep, optimize=True)
            results.append((item_id, ep, cp))
    return results


def _badge_v3_highres_svg(cls: str, st: dict[str, tuple[int, int, int, int]], is_stone: bool) -> str:
    def hx(rgba: tuple[int, int, int, int]) -> str:
        return f"#{rgba[0]:02X}{rgba[1]:02X}{rgba[2]:02X}"

    rim, rim_hi, rim_lo = hx(st["rim"]), hx(st["rim_hi"]), hx(st["rim_lo"])
    bg, fg, acc, out = hx(st["bg"]), hx(st["fg"]), hx(st["acc"]), hx(st["out"])
    clay, clay_hi = hx(st["clay"]), hx(st["clay_hi"])

    if cls == "unclassed":
        # Sculpted clay jar with neck collar ring, double handles & crisp rim lip
        emblem = (
            f'<circle cx="72" cy="124" r="22" fill="none" stroke="{clay_hi}" stroke-width="14"/>'
            f'<circle cx="184" cy="124" r="22" fill="none" stroke="{clay_hi}" stroke-width="14"/>'
            f'<ellipse cx="128" cy="160" rx="52" ry="44" fill="{clay}" stroke="{out}" stroke-width="10"/>'
            f'<ellipse cx="114" cy="144" rx="22" ry="12" fill="{clay_hi}" opacity="0.85"/>'
            f'<rect x="78" y="152" width="100" height="16" fill="{fg}" stroke="{out}" stroke-width="7"/>'
            f'<rect x="100" y="78" width="56" height="40" fill="{clay}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="78,60 178,60 162,86 94,86" fill="{rim_hi}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "mason":
        # Taller stepped ziggurat blocks + angled heavy carving mallet & chisel
        emblem = (
            f'<rect x="114" y="162" width="90" height="36" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="128" y="128" width="64" height="36" fill="{rim_hi}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="142" y="96" width="38" height="34" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'<rect x="146" y="72" width="30" height="26" fill="{acc}" stroke="{out}" stroke-width="8"/>'
            f'<g transform="rotate(-14 82 132)">'
            f'<rect x="54" y="64" width="56" height="26" rx="5" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<rect x="70" y="90" width="24" height="80" fill="{rim_hi}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="68,170 96,170 82,202" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'</g>'
        )
    elif cls == "brewer":
        # Foam crown + separated GOLDEN reed straw tip cleanly inside octagon (172, 74)
        straw_col = "#FFE87A" if not is_stone else acc
        emblem = (
            f'<circle cx="70" cy="154" r="20" fill="none" stroke="{rim_hi}" stroke-width="14"/>'
            f'<circle cx="186" cy="154" r="20" fill="none" stroke="{rim_hi}" stroke-width="14"/>'
            f'<polygon points="80,118 176,118 166,202 90,202" fill="{clay}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="82" y="150" width="92" height="18" fill="{clay_hi}" stroke="{out}" stroke-width="6"/>'
            f'<ellipse cx="128" cy="106" rx="48" ry="20" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'<circle cx="102" cy="96" r="14" fill="{rim_hi}" stroke="{out}" stroke-width="6"/>'
            f'<circle cx="152" cy="98" r="12" fill="{rim_hi}" stroke="{out}" stroke-width="6"/>'
            f'<polyline points="118,104 136,64 176,72" fill="none" stroke="{straw_col}" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    elif cls == "diviner":
        # FIX MAJOR: Widen 8-point Ishtar star (r=28..58), stroke="none" on rays so bright gold/ivory rays shine cleanly!
        ring_col = "#68E8F8" if is_stone else acc
        star_pts = []
        for i in range(16):
            ang = i * math.pi / 8.0 - math.pi / 2.0
            r = 58.0 if (i % 2 == 0) else 28.0
            star_pts.append(f"{128 + math.cos(ang)*r:.1f},{128 + math.sin(ang)*r:.1f}")
        emblem = (
            f'<circle cx="128" cy="128" r="78" fill="none" stroke="{ring_col}" stroke-width="14"/>'
            f'<circle cx="128" cy="128" r="78" fill="none" stroke="{rim_hi}" stroke-width="4" opacity="0.7"/>'
            f'<polygon points="{" ".join(star_pts)}" fill="{fg}" stroke="none"/>'
            f'<circle cx="128" cy="128" r="18" fill="{ring_col}" stroke="{rim_hi}" stroke-width="5"/>'
        )
    elif cls == "priest":
        # Bronze censer with bright rim band + clearer rising aromatic incense curls above chains
        emblem = (
            f'<path d="M98,84 Q86,60 110,46" fill="none" stroke="{rim_hi}" stroke-width="10" stroke-linecap="round"/>'
            f'<path d="M158,84 Q170,60 146,46" fill="none" stroke="{rim_hi}" stroke-width="10" stroke-linecap="round"/>'
            f'<line x1="128" y1="54" x2="68" y2="128" stroke="{fg}" stroke-width="11" stroke-linecap="round"/>'
            f'<line x1="128" y1="54" x2="188" y2="128" stroke="{fg}" stroke-width="11" stroke-linecap="round"/>'
            f'<circle cx="128" cy="54" r="12" fill="{rim_hi}" stroke="{out}" stroke-width="7"/>'
            f'<ellipse cx="128" cy="116" rx="34" ry="22" fill="{acc}" stroke="{out}" stroke-width="8"/>'
            f'<rect x="64" y="124" width="128" height="16" rx="4" fill="{rim_hi}" stroke="{out}" stroke-width="8"/>'
            f'<path d="M72,140 L184,140 L164,186 L92,186 Z" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="102" y="186" width="52" height="20" fill="{rim_hi}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "warrior":
        # Inset bowstring cleanly from rim (x=98), wrapped bow grip & bold spear-arrow
        emblem = (
            f'<line x1="98" y1="68" x2="98" y2="188" stroke="{rim_hi}" stroke-width="10"/>'
            f'<path d="M98,64 Q168,104 134,128 Q168,152 98,192" fill="none" stroke="{fg}" stroke-width="18" stroke-linecap="round"/>'
            f'<rect x="124" y="114" width="20" height="28" fill="{acc}" stroke="{out}" stroke-width="6"/>'
            f'<line x1="64" y1="128" x2="182" y2="128" stroke="{rim_hi}" stroke-width="14"/>'
            f'<polygon points="62,112 84,128 62,144" fill="{acc}" stroke="{out}" stroke-width="6"/>'
            f'<polygon points="210,128 164,96 164,160" fill="{acc}" stroke="{out}" stroke-width="9"/>'
        )
    elif cls == "farmer":
        # Wider crescent sickle curve + fanned wheat ears & horizontal grain bands
        emblem = (
            f'<path d="M68,162 C36,96 74,46 142,46 C116,80 108,118 112,154 Z" fill="{rim_hi}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="66" y="156" width="34" height="50" rx="5" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="138,204 192,204 180,134 150,134" fill="{fg}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="124,72 162,48 204,72 184,132 146,132" fill="{rim_hi}" stroke="{out}" stroke-width="9"/>'
            f'<line x1="142" y1="88" x2="188" y2="88" stroke="{rim_lo}" stroke-width="7"/>'
            f'<line x1="144" y1="108" x2="186" y2="108" stroke="{rim_lo}" stroke-width="7"/>'
            f'<rect x="140" y="124" width="50" height="18" fill="{acc}" stroke="{out}" stroke-width="8"/>'
        )
    elif cls == "scribe":
        # Framed clay tablet + angled reed stylus for crisp silhouette separation
        emblem = (
            f'<rect x="52" y="58" width="108" height="138" rx="10" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="64" y="70" width="84" height="114" fill="none" stroke="{rim_lo}" stroke-width="6"/>'
            f'<polygon points="74,92 98,84 98,100" fill="{acc}"/><line x1="94" y1="92" x2="140" y2="92" stroke="{bg}" stroke-width="12"/>'
            f'<polygon points="74,128 98,120 98,136" fill="{acc}"/><line x1="94" y1="128" x2="140" y2="128" stroke="{bg}" stroke-width="12"/>'
            f'<polygon points="74,164 98,156 98,172" fill="{acc}"/><line x1="94" y1="164" x2="128" y2="164" stroke="{bg}" stroke-width="12"/>'
            f'<g transform="rotate(-14 182 132)">'
            f'<rect x="170" y="50" width="28" height="118" rx="5" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<polygon points="168,168 200,168 184,208" fill="{rim_hi}" stroke="{out}" stroke-width="8"/>'
            f'</g>'
        )
    else:  # king: Double-Horned Divine Crown + Radiant Solar Crown Rays + Ur Disc
        emblem = (
            f'<polygon points="128,40 138,60 118,60" fill="{rim_hi}" stroke="{out}" stroke-width="6"/>'
            f'<polygon points="88,48 106,64 94,74" fill="{rim_hi}" stroke="{out}" stroke-width="5"/>'
            f'<polygon points="168,48 150,64 162,74" fill="{rim_hi}" stroke="{out}" stroke-width="5"/>'
            f'<path d="M48,66 C42,136 76,174 128,174 C180,174 214,136 208,66 C188,108 162,130 128,130 C94,130 68,108 48,66 Z" '
            f'fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<path d="M70,100 C68,138 94,158 128,158 C162,158 188,138 186,100 C166,124 148,134 128,134 C108,134 90,124 70,100 Z" '
            f'fill="{rim_hi}" stroke="{out}" stroke-width="8"/>'
            f'<rect x="76" y="160" width="104" height="40" rx="4" fill="{fg}" stroke="{out}" stroke-width="10"/>'
            f'<rect x="112" y="170" width="32" height="20" fill="{acc}" stroke="{out}" stroke-width="5"/>'
            f'<circle cx="128" cy="88" r="36" fill="{acc}" stroke="{out}" stroke-width="9"/>'
            f'<circle cx="128" cy="88" r="18" fill="{rim_hi}"/>'
        )

    # Upgraded v3 octagonal frame: wider inner well (38..218), outer rim at 20..236 (zero canvas edge touch!) + faceted clasps at 16..240
    frame_extra = (
        f'<polygon points="80,20 176,20 236,80 236,176 176,236 80,236 20,176 20,80" fill="{rim}" stroke="{out}" stroke-width="10"/>'
        f'<polyline points="22,174 22,82 82,22 174,22" fill="none" stroke="{rim_hi}" stroke-width="14"/>'
        f'<polygon points="84,38 172,38 218,84 218,172 172,218 84,218 38,172 38,84" fill="{bg}" stroke="{rim_lo}" stroke-width="13"/>'
        f'<polygon points="90,44 166,44 212,90 212,166 166,212 90,212 44,166 44,90" fill="none" stroke="{rim_hi if not is_stone else rim}" stroke-width="5" opacity="0.72"/>'
        f'<polygon points="128,16 140,28 128,40 116,28" fill="{acc}" stroke="{out}" stroke-width="5"/>'
        f'<polygon points="128,216 140,228 128,240 116,228" fill="{acc}" stroke="{out}" stroke-width="5"/>'
        f'<polygon points="16,128 28,116 40,128 28,140" fill="{acc}" stroke="{out}" stroke-width="5"/>'
        f'<polygon points="216,128 228,116 240,128 228,140" fill="{acc}" stroke="{out}" stroke-width="5"/>'
    )

    return f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">
      {frame_extra}
      {emblem}
    </svg>
    """


def build_badges_v3(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 18 v3 octagonal badges (diviner star fixed, warrior/brewer micro-separation, faceted frame)."""
    results: list[tuple[str, Path, Path]] = []
    for sname in BADGE_STYLES:
        st = BADGE_V2_PALETTES[sname]
        is_stone = (sname == "carved_stone")
        blocks = [
            f'<div style="position:absolute;left:{idx*256}px;top:0;width:256px;height:256px;">'
            f'{_badge_v3_highres_svg(cls, st, is_stone)}</div>'
            for idx, cls in enumerate(CLASSES_9)
        ]
        html = f'<div style="position:relative;width:{256*9}px;height:256px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_badge_sheet_v3_{sname}.png"
        render_html_to_rgba(html, 256 * 9, 256, sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for idx, cls in enumerate(CLASSES_9):
            item_id = f"{sname}_badge_{cls}"
            concept_p = out_dir / f"{item_id}_concept.png"
            out_p = out_dir / f"{item_id}.png"
            crop = sheet_im.crop((idx * 256, 0, (idx + 1) * 256, 256))
            crop.save(concept_p, optimize=True)
            px_im = fixed_canvas_pixelize(
                crop, 32, 32, colors=16, alpha_thresh=0.42, outline_rgb=st["out"][:3], min_component=1
            )
            px_im.save(out_p, optimize=True)
            results.append((item_id, out_p, concept_p))
    return results


def _vfx_v3_frame_svg(event: str, f: int, p: dict[str, str], sname: str) -> str:
    """256x256 v3 VFX frames: bright dark_cursed petals, accelerated snipe_arrow f1->f2, top-cap slam wall_place, enriched arcs."""
    cx, cy = 128.0, 128.0
    pri, sec, core, stone, stone_lo, acc, out = (
        p["pri"], p["sec"], p["core"], p["stone"], p["stone_lo"], p["acc"], p["out"]
    )
    body = ""

    if event == "wall_place":
        if f == 0:
            body += (
                f'<path d="M46,208 L104,198 L148,212 L210,202" fill="none" stroke="{core}" stroke-width="11" stroke-linecap="round"/>'
                f'<polygon points="78,202 94,186 110,204" fill="{stone}" stroke="{out}" stroke-width="6"/>'
                f'<polygon points="150,204 168,184 186,204" fill="{stone}" stroke="{out}" stroke-width="6"/>'
                f'<polygon points="128,176 138,194 128,208 118,194" fill="{pri}" stroke="{out}" stroke-width="5"/>'
            )
        else:
            heights = {1: 92, 2: 148, 3: 154, 4: 150, 5: 148}
            h = heights[f]
            top = 218 - h
            cap_col = core if f == 3 else stone
            body += (
                f'<rect x="76" y="{top}" width="104" height="{h}" fill="{stone}" stroke="{out}" stroke-width="10"/>'
                f'<polygon points="90,{top} 166,{top} 152,{top-20} 104,{top-20}" fill="{cap_col}" stroke="{out}" stroke-width="8"/>'
                f'<rect x="92" y="{top+10}" width="72" height="14" fill="{stone_lo}"/>'
                f'<rect x="66" y="206" width="124" height="14" fill="{stone_lo}" stroke="{out}" stroke-width="6"/>'
            )
            if f in (1, 2):
                for dx, dy, sz in ((-70, -16, 22), (70, -16, 22), (-54, -48, 16), (54, -48, 16)):
                    body += f'<polygon points="{128+dx-sz},{210+dy} {128+dx},{210+dy-sz} {128+dx+sz},{210+dy}" fill="{core}" stroke="{pri}" stroke-width="5"/>'
            if f == 3:
                # Top-cap highlight flash + lowered seal diamond cleanly centered on stele body (top+22)
                body += (
                    f'<line x1="88" y1="{top-2}" x2="168" y2="{top-2}" stroke="#FFFFFF" stroke-width="9" stroke-linecap="round"/>'
                    f'<polygon points="128,{top+22} 148,{top+48} 128,{top+74} 108,{top+48}" fill="{core}" stroke="{pri}" stroke-width="8"/>'
                    f'<ellipse cx="128" cy="218" rx="88" ry="13" fill="none" stroke="{pri}" stroke-width="9"/>'
                )
            elif f == 4:
                body += (
                    f'<polygon points="128,{top+34} 140,{top+48} 128,{top+62} 116,{top+48}" fill="{pri}" stroke="{out}" stroke-width="5"/>'
                    f'<ellipse cx="128" cy="218" rx="94" ry="10" fill="none" stroke="{sec}" stroke-width="6"/>'
                )
            elif f == 5:
                body += f'<polygon points="128,{top+38} 138,{top+48} 128,{top+58} 118,{top+48}" fill="{pri}" stroke="{out}" stroke-width="4"/>'

    elif event == "wall_break":
        if f == 0:
            body += (
                f'<rect x="76" y="64" width="104" height="152" fill="{stone}" stroke="{out}" stroke-width="10"/>'
                f'<path d="M128,64 L108,116 L146,148 L118,216" fill="none" stroke="{core}" stroke-width="12"/>'
                f'<line x1="128" y1="124" x2="174" y2="104" stroke="{pri}" stroke-width="8"/>'
            )
        elif f == 1:
            body += (
                f'<polygon points="68,70 120,70 112,214 62,214" transform="rotate(-12 92 142)" fill="{stone}" stroke="{out}" stroke-width="9"/>'
                f'<polygon points="136,70 188,70 194,214 144,214" transform="rotate(12 162 142)" fill="{stone}" stroke="{out}" stroke-width="9"/>'
                f'<polygon points="128,72 148,114 190,128 148,142 128,184 108,142 66,128 108,114" fill="{core}" stroke="{pri}" stroke-width="9"/>'
            )
        elif f in (2, 3):
            r = 52 if f == 2 else 82
            if f == 2:
                body += f'<polygon points="128,54 152,106 204,128 152,150 128,202 104,150 52,128 104,106" fill="{core}" stroke="{pri}" stroke-width="9"/>'
            else:
                body += f'<circle cx="128" cy="128" r="56" fill="none" stroke="{pri}" stroke-width="8"/>'
            for idx, deg in enumerate((18, 66, 118, 162, 206, 254, 298, 342)):
                ang = math.radians(deg)
                px, py = cx + math.cos(ang)*r, cy + math.sin(ang)*r
                sz = 22 if idx % 2 == 0 else 16
                col = core if (f == 2 and idx % 2 == 0) else stone
                body += f'<polygon points="{px-sz:.1f},{py:.1f} {px+sz*0.4:.1f},{py-sz:.1f} {px+sz:.1f},{py+sz*0.6:.1f} {px-sz*0.5:.1f},{py+sz*0.9:.1f}" fill="{col}" stroke="{out}" stroke-width="6"/>'
        elif f == 4:
            for deg in (15, 68, 124, 188, 244, 310):
                ang = math.radians(deg)
                px, py = cx + math.cos(ang)*92, cy + math.sin(ang)*88
                body += f'<polygon points="{px-13:.1f},{py:.1f} {px+11:.1f},{py-11:.1f} {px+7:.1f},{py+12:.1f}" fill="{pri if deg%2==0 else stone}" stroke="{out}" stroke-width="5"/>'
        else:
            for deg in (30, 105, 195, 285):
                ang = math.radians(deg)
                px, py = cx + math.cos(ang)*96, cy + math.sin(ang)*90
                body += f'<polygon points="{px:.1f},{py-9:.1f} {px+9:.1f},{py:.1f} {px:.1f},{py+9:.1f} {px-9:.1f},{py:.1f}" fill="{core}" stroke="{out}" stroke-width="4"/>'

    elif event == "snipe_arrow":
        if f == 0:
            body += (
                f'<path d="M36,74 Q76,128 36,182" fill="none" stroke="{pri}" stroke-width="14" stroke-linecap="round"/>'
                f'<line x1="36" y1="74" x2="36" y2="182" stroke="{core}" stroke-width="6"/>'
                f'<polygon points="94,128 54,104 54,152" fill="{core}" stroke="{out}" stroke-width="7"/>'
            )
        elif f in (1, 2):
            # Clear horizontal acceleration from f1 (xt=10, xh=102) to f2 (xt=34, xh=204)
            xt, xh = (10, 102) if f == 1 else (34, 204)
            body += (
                f'<line x1="{xt}" y1="128" x2="{xh}" y2="128" stroke="{sec}" stroke-width="22" stroke-linecap="round"/>'
                f'<line x1="{xt+10}" y1="128" x2="{xh}" y2="128" stroke="{core}" stroke-width="10"/>'
                f'<polygon points="{xh+26},128 {xh-14},100 {xh-14},156" fill="{pri}" stroke="{out}" stroke-width="8"/>'
                f'<line x1="{max(8, xt-4)}" y1="102" x2="{xt+48}" y2="102" stroke="{core}" stroke-width="7" stroke-linecap="round"/>'
                f'<line x1="{max(8, xt-4)}" y1="154" x2="{xt+48}" y2="154" stroke="{core}" stroke-width="7" stroke-linecap="round"/>'
            )
        elif f == 3:
            body += (
                f'<line x1="74" y1="128" x2="186" y2="128" stroke="{pri}" stroke-width="14"/>'
                f'<polygon points="186,48 202,112 236,128 202,144 186,208 170,144 136,128 170,112" fill="{core}" stroke="{out}" stroke-width="8"/>'
                f'<circle cx="186" cy="128" r="38" fill="none" stroke="{pri}" stroke-width="10"/>'
            )
        elif f == 4:
            body += f'<circle cx="186" cy="128" r="50" fill="none" stroke="{pri}" stroke-width="10"/>'
            for deg in range(0, 360, 45):
                ang = math.radians(deg)
                x0, y0 = 186 + math.cos(ang)*26, 128 + math.sin(ang)*26
                x1, y1 = 186 + math.cos(ang)*56, 128 + math.sin(ang)*56
                body += f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{core}" stroke-width="8" stroke-linecap="round"/>'
        else:
            for deg in (25, 130, 225, 325):
                ang = math.radians(deg)
                px, py = 186 + math.cos(ang)*48, 128 + math.sin(ang)*48
                body += f'<polygon points="{px:.1f},{py-9:.1f} {px+9:.1f},{py:.1f} {px:.1f},{py+9:.1f} {px-9:.1f},{py:.1f}" fill="{core}" stroke="{out}" stroke-width="4"/>'

    elif event == "brew_buff":
        if f == 0:
            body += (
                f'<ellipse cx="128" cy="194" rx="64" ry="20" fill="{pri}" stroke="{out}" stroke-width="8"/>'
                f'<circle cx="96" cy="176" r="12" fill="{core}" stroke="{out}" stroke-width="5"/>'
                f'<circle cx="160" cy="178" r="11" fill="{core}" stroke="{out}" stroke-width="5"/>'
                f'<circle cx="128" cy="164" r="10" fill="{sec}" stroke="{out}" stroke-width="5"/>'
            )
        elif f in (1, 2):
            ym = 148 if f == 1 else 104
            body += (
                f'<path d="M78,204 Q64,{ym} 102,{ym-38}" fill="none" stroke="{sec}" stroke-width="15" stroke-linecap="round"/>'
                f'<path d="M178,204 Q192,{ym} 154,{ym-38}" fill="none" stroke="{pri}" stroke-width="15" stroke-linecap="round"/>'
                f'<polyline points="96,{ym+10} 128,{ym-22} 160,{ym+10}" fill="none" stroke="{core}" stroke-width="12" stroke-linecap="round"/>'
                f'<circle cx="128" cy="{ym+18}" r="14" fill="{pri}" stroke="{out}" stroke-width="6"/>'
            )
        elif f == 3:
            body += (
                f'<polygon points="128,42 144,82 184,94 144,106 128,146 112,106 72,94 112,82" fill="{core}" stroke="{pri}" stroke-width="8"/>'
                f'<polyline points="84,166 128,134 172,166" fill="none" stroke="{pri}" stroke-width="11" stroke-linecap="round"/>'
                f'<circle cx="76" cy="128" r="15" fill="{sec}" stroke="{out}" stroke-width="6"/>'
                f'<circle cx="180" cy="124" r="15" fill="{sec}" stroke="{out}" stroke-width="6"/>'
            )
        elif f == 4:
            for px, py, r in ((86, 74, 14), (170, 70, 14), (128, 56, 16), (104, 126, 11), (152, 122, 11)):
                body += f'<circle cx="{px}" cy="{py}" r="{r}" fill="{core if r>=15 else pri}" stroke="{out}" stroke-width="5"/>'
        else:
            for px, py in ((90, 60), (166, 64), (128, 48)):
                body += f'<polygon points="{px},{py-11} {px+11},{py} {px},{py+11} {px-11},{py}" fill="{core}" stroke="{out}" stroke-width="4"/>'

    elif event == "brew_debuff":
        if f in (0, 1):
            r = 38 if f == 0 else 58
            for i in range(2):
                a0 = math.radians(f * 50 + i * 180)
                a1 = a0 + math.radians(145)
                x0, y0 = cx + r*math.cos(a0), cy + r*math.sin(a0)
                x1, y1 = cx + r*math.cos(a1), cy + r*math.sin(a1)
                body += f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{acc}" stroke-width="16" stroke-linecap="round"/>'
            body += f'<circle cx="128" cy="128" r="14" fill="{sec}" stroke="{out}" stroke-width="6"/>'
        elif f in (2, 3):
            for i, r in enumerate((40, 76)):
                a0 = math.radians(f * 65 + i * 120)
                a1 = a0 + math.radians(155)
                x0, y0 = cx + r*math.cos(a0), cy + r*math.sin(a0)
                x1, y1 = cx + r*math.cos(a1), cy + r*math.sin(a1)
                body += f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{acc if i==0 else sec}" stroke-width="16" stroke-linecap="round"/>'
            for bx, by, br in ((-56, -48, 15), (60, -34, 13), (-44, 56, 14), (54, 50, 16)):
                body += f'<circle cx="{cx+bx}" cy="{cy+by}" r="{br}" fill="{core if br>=15 else acc}" stroke="{out}" stroke-width="6"/>'
        elif f == 4:
            for deg in (15, 135, 255):
                ang = math.radians(deg)
                x0, y0 = cx + 84*math.cos(ang), cy + 84*math.sin(ang)
                x1, y1 = cx + 84*math.cos(ang+0.9), cy + 84*math.sin(ang+0.9)
                body += f'<path d="M{x0:.1f},{y0:.1f} A84,84 0 0,1 {x1:.1f},{y1:.1f}" fill="none" stroke="{acc}" stroke-width="12" stroke-linecap="round"/>'
        else:
            for bx, by in ((-64, -22), (56, 44), (-22, 70)):
                body += f'<circle cx="{cx+bx}" cy="{cy+by}" r="10" fill="{acc}" stroke="{out}" stroke-width="4"/>'

    elif event == "fake_rosette":
        bright_p1 = "#FF6B98" if sname == "dark_cursed" else "#FFE57A"
        bright_p2 = "#D83862" if sname == "dark_cursed" else "#FFB838"
        if f == 0:
            body += f'<polygon points="128,74 162,128 128,174 94,128" fill="{bright_p1}" stroke="{out}" stroke-width="9"/>'
        elif f in (1, 2):
            r = 56 if f == 1 else 84
            for i in range(8):
                ang = i * 45 + (0 if f == 1 else 15)
                body += (
                    f'<g transform="translate(128,128) rotate({ang})">'
                    f'<path d="M0,-18 C18,-42 14,-{r*0.82:.1f} 0,-{r} C-14,-{r*0.82:.1f} -18,-42 0,-18Z" fill="{bright_p1 if i%2==0 else bright_p2}" stroke="{out}" stroke-width="7"/>'
                    f'</g>'
                )
            body += f'<circle cx="128" cy="128" r="{22 if f==1 else 28}" fill="{core}" stroke="{out}" stroke-width="7"/>'
        else:
            # Keep scattering petals bright (#D83862 / #FF6B98 on dark_cursed) across f3-f5!
            r = 64 + (f - 3) * 18
            sc = 1.15 if f == 3 else (1.02 if f == 4 else 0.86)
            if f in (3, 4):
                body += f'<circle cx="128" cy="128" r="{34 + (f-3)*16}" fill="none" stroke="{bright_p1}" stroke-width="6" stroke-dasharray="16 14"/>'
            for i in range(6):
                ang = i * 60 + f * 22
                rad = math.radians(ang)
                px, py = cx + math.cos(rad)*r, cy + math.sin(rad)*r
                pw, ph = 25 * sc, 13 * sc
                pcol = bright_p1 if (i % 2 == 0 or f in (3, 4)) else bright_p2
                body += (
                    f'<g transform="translate({px:.1f},{py:.1f}) rotate({ang+40})">'
                    f'<path d="M-{pw:.1f},0 Q0,-{ph*1.6:.1f} {pw:.1f},0 Q0,-{ph*0.4:.1f} -{pw:.1f},0 Z" fill="{pcol}" stroke="{out}" stroke-width="5"/>'
                    f'</g>'
                )

    elif event == "reroll_gold":
        angles = {0: -22, 1: 48, 2: 124, 3: 24, 4: 0, 5: 0}
        ang = angles[f]
        sc = 0.88 if f == 0 else (1.04 if f in (1, 2, 3, 4) else 0.80)
        if f in (1, 2, 3):
            ring_r = 80 if f == 2 else 70
            body += f'<circle cx="128" cy="128" r="{ring_r}" fill="none" stroke="{pri}" stroke-width="11" stroke-dasharray="28 16"/>'
            for deg in (0, 90, 180, 270):
                rad = math.radians(deg + f * 28)
                gx, gy = cx + math.cos(rad)*(ring_r+10), cy + math.sin(rad)*(ring_r+10)
                body += f'<circle cx="{gx:.1f}" cy="{gy:.1f}" r="8" fill="{core}" stroke="{out}" stroke-width="4"/>'
        body += (
            f'<g transform="translate(128,128) rotate({ang}) scale({sc})">'
            f'<polygon points="0,-56 52,40 -52,40" fill="{stone}" stroke="{out}" stroke-width="10"/>'
            f'<polygon points="0,-56 52,40 4,40" fill="{stone_lo}"/>'
            f'<polygon points="0,-56 20,-20 -20,-20" fill="{core}" stroke="{out}" stroke-width="6"/>'
            f'</g>'
        )
        if f == 4:
            body += f'<polygon points="128,38 140,68 170,78 140,88 128,118 116,88 86,78 116,68" fill="{core}" stroke="{pri}" stroke-width="7"/>'
        elif f == 5:
            body += f'<circle cx="128" cy="128" r="80" fill="none" stroke="{core}" stroke-width="7" stroke-dasharray="16 24"/>'

    elif event == "capture_hit":
        if f == 0:
            body += (
                f'<path d="M48,76 Q82,50 114,66" fill="none" stroke="{core}" stroke-width="16" stroke-linecap="round"/>'
                f'<circle cx="52" cy="76" r="10" fill="{pri}" stroke="{out}" stroke-width="5"/>'
            )
        elif f in (1, 2):
            body += (
                f'<path d="M46,58 Q134,102 206,200 Q144,136 46,58 Z" fill="{pri}" stroke="{out}" stroke-width="8"/>'
                f'<line x1="56" y1="64" x2="196" y2="194" stroke="{core}" stroke-width="14" stroke-linecap="round"/>'
            )
            if f == 2:
                body += f'<polygon points="128,42 146,110 214,128 146,146 128,214 110,146 42,128 110,110" fill="{core}" stroke="{pri}" stroke-width="8"/>'
        elif f in (3, 4):
            r = 66 if f == 3 else 88
            body += f'<circle cx="128" cy="128" r="{r}" fill="none" stroke="{pri if f==3 else sec}" stroke-width="{13 if f==3 else 9}"/>'
            for deg in (20, 110, 200, 290):
                rad = math.radians(deg)
                x0, y0 = cx + (r-22)*math.cos(rad), cy + (r-22)*math.sin(rad)
                x1, y1 = cx + (r+16)*math.cos(rad), cy + (r+16)*math.sin(rad)
                body += f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{core}" stroke-width="10" stroke-linecap="round"/>'
        else:
            for px, py in ((58, 66), (198, 190), (192, 62), (64, 194)):
                body += f'<polygon points="{px},{py-9} {px+9},{py} {px},{py+9} {px-9},{py}" fill="{core}" stroke="{out}" stroke-width="4"/>'

    return f'<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">{body}</svg>'


def build_vfx_v3(out_dir: Path) -> list[tuple[str, Path, Path]]:
    """Build all 16 v3 6-frame 384x64 pixel VFX strips."""
    results: list[tuple[str, Path, Path]] = []
    for sname in VFX_STYLES:
        p = VFX_CSS_PALETTES[sname]
        out_rgb = tuple(int(p["out"].lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        blocks = []
        for e_idx, ev in enumerate(VFX_EVENTS):
            for f in range(6):
                blocks.append(
                    f'<div style="position:absolute;left:{f*256}px;top:{e_idx*256}px;width:256px;height:256px;">'
                    f'{_vfx_v3_frame_svg(ev, f, p, sname)}</div>'
                )
        html = f'<div style="position:relative;width:1536px;height:{256*len(VFX_EVENTS)}px;">{"".join(blocks)}</div>'
        sheet_p = out_dir / f"_vfx_sheet_v3_{sname}.png"
        render_html_to_rgba(html, 1536, 256 * len(VFX_EVENTS), sheet_p, transparent=True)
        sheet_im = Image.open(sheet_p).convert("RGBA")

        for e_idx, ev in enumerate(VFX_EVENTS):
            item_id = f"vfx_{ev}_{sname}"
            concept_strip = Image.new("RGBA", (1536, 256), (0, 0, 0, 0))
            pixel_strip = Image.new("RGBA", (384, 64), (0, 0, 0, 0))
            for f in range(6):
                cell = sheet_im.crop((f * 256, e_idx * 256, (f + 1) * 256, (e_idx + 1) * 256))
                concept_strip.paste(cell, (f * 256, 0), cell)
                px_cell = fixed_canvas_pixelize(
                    cell, 64, 64, colors=16, alpha_thresh=0.40, outline_rgb=out_rgb, min_component=2
                )
                pixel_strip.paste(px_cell, (f * 64, 0), px_cell)

            concept_p = out_dir / f"{item_id}_concept.png"
            out_p = out_dir / f"{item_id}.png"
            concept_strip.save(concept_p, optimize=True)
            pixel_strip.save(out_p, optimize=True)
            results.append((item_id, out_p, concept_p))
    return results


def run_qa_v3(items_map: dict[str, tuple[str, Path]]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    delta_fails = 0
    for item_id, (cat, path) in items_map.items():
        if cat == "ui":
            is_pixel_icon = any(item_id.endswith(s) for s in ("star_filled", "star_empty", "icon_skull"))
            if item_id == "hud_frame":
                r = qa_asset(path, (1920, 1080), full_bleed=False, highres_aa=True, hollow_rect=(118, 117, 1802, 963))
            elif item_id in ("camp_bg", "settlement_victory_bg", "settlement_defeat_bg"):
                r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
            elif item_id in ("banner_turn_player", "banner_turn_enemy"):
                r = qa_asset(path, (512, 96), full_bleed=False, highres_aa=True)
            elif item_id == "portrait_frame":
                r = qa_asset(path, (512, 640), full_bleed=False, highres_aa=True, hollow_rect=(32, 32, 480, 608))
            elif is_pixel_icon:
                r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
            else:
                elem = next(e for e in UI_THEME_SPECS if item_id.endswith(f"_{e}"))
                sz = UI_THEME_SPECS[elem]
                r = qa_asset(path, sz, full_bleed=elem in ("panel_9slice", "bar_bg", "bar_fill"), highres_aa=True)
        elif cat == "badges":
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
        else:
            r = qa_asset(path, (384, 64), full_bleed=False, highres_aa=False)

        v2_path = path.parent / "v2.png"
        if v2_path.exists():
            d = compute_structural_delta(v2_path, path)
            is_pixel = (cat in ("badges", "vfx")) or (cat == "ui" and any(item_id.endswith(s) for s in ("star_filled", "star_empty", "icon_skull")))
            min_thresh = 0.08 if is_pixel else 0.04
            r["v2_v3_delta"] = d
            if d["is_trivial_color_shift"] or d["structural_delta"] < min_thresh:
                delta_fails += 1
                r["fails"].append(f"trivial_delta:{d['structural_delta']}<{min_thresh}")
                r["status"] = "FAIL"

        r["category"] = cat
        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    return {
        "version": "v3",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["ui"]) + len(CANONICAL_ITEMS["badges"]) + len(CANONICAL_ITEMS["vfx"]),
        "fail_count": fails,
        "warn_count": warns,
        "delta_fail_count": delta_fails,
        "items": reports,
    }


def generate_v3() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    ui_tmp = TMP_BUILD / "ui"
    badges_tmp = TMP_BUILD / "badges"
    vfx_tmp = TMP_BUILD / "vfx"
    for d in (ui_tmp, badges_tmp, vfx_tmp):
        d.mkdir(parents=True, exist_ok=True)

    archived_map: dict[str, tuple[str, Path]] = {}

    ui_pairs: list[tuple[str, Path, Path]] = []
    p, c = build_hud_frame_v3(ui_tmp)
    ui_pairs.append(("hud_frame", p, c))
    p, c = build_camp_bg_v3(ui_tmp)
    ui_pairs.append(("camp_bg", p, c))
    p, c = build_settlement_victory_bg_v3(ui_tmp)
    ui_pairs.append(("settlement_victory_bg", p, c))
    p, c = build_settlement_defeat_bg_v3(ui_tmp)
    ui_pairs.append(("settlement_defeat_bg", p, c))
    p, c = build_turn_banner_v3(ui_tmp, True)
    ui_pairs.append(("banner_turn_player", p, c))
    p, c = build_turn_banner_v3(ui_tmp, False)
    ui_pairs.append(("banner_turn_enemy", p, c))
    p, c = build_portrait_frame_v3(ui_tmp)
    ui_pairs.append(("portrait_frame", p, c))
    ui_pairs.extend(build_ui_themes_v3(ui_tmp))

    for item_id, out_p, concept_p in ui_pairs:
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant(
            "ui", item_id, "v3", out_p, concept_path=c_arg,
            meta={"selected_version": "v3", "critic_status": "PENDING"},
            critique_note="v3: Remediated per critic_ui_badges_vfx_r2.md (hud_frame continuous corner stone backing & tapered plaques, fixed star_filled vs star_empty polarity, crisp snapped theme edges, backdrop/banner/portrait_frame polish).",
        )
        archived_map[item_id] = ("ui", dst)

    for item_id, out_p, concept_p in build_badges_v3(badges_tmp):
        dst = archive_variant(
            "badges", item_id, "v3", out_p, concept_path=concept_p,
            meta={"selected_version": "v3", "critic_status": "PENDING"},
            critique_note="v3: Remediated diviner 8-point Ishtar star (r=28..58, stroke=none) & bright carved_stone astrolabe ring, inset warrior bowstring, separated brewer reed straw, faceted frame clasps.",
        )
        archived_map[item_id] = ("badges", dst)

    for item_id, out_p, concept_p in build_vfx_v3(vfx_tmp):
        dst = archive_variant(
            "vfx", item_id, "v3", out_p, concept_path=concept_p,
            meta={"selected_version": "v3", "critic_status": "PENDING"},
            critique_note="v3: Remediated bright dark_cursed fake_rosette scattering petals, accelerated snipe_arrow f1->f2, wall_place top-cap flash & lowered seal, and enriched frame-by-frame arcs.",
        )
        archived_map[item_id] = ("vfx", dst)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    _build_ui_contact_for_dir(ui_tmp, QA_DIR / "ui_v3_contact.png", "BATCH D V3 — UI HIGH-RES & 3 THEMES", theme_tag="V3")
    _build_badges_v1_contact(badges_tmp, QA_DIR / "badges_v3_contact.png", version_tag="V3")
    _build_vfx_v1_contact(vfx_tmp, QA_DIR / "vfx_v3_contact.png", version_tag="V3")

    build_progression_sheet("ui", CANONICAL_ITEMS["ui"], versions=["v1", "v2", "v3"], out_path=QA_DIR / "v1_v2_v3_ui_contact.png", zoom=2)
    build_progression_sheet("badges", CANONICAL_ITEMS["badges"], versions=["v1", "v2", "v3"], out_path=QA_DIR / "v1_v2_v3_badges_contact.png", zoom=4)
    build_progression_sheet("vfx", CANONICAL_ITEMS["vfx"], versions=["v1", "v2", "v3"], out_path=QA_DIR / "v1_v2_v3_vfx_contact.png", zoom=2)

    qa_report = run_qa_v3(archived_map)
    (QA_DIR / "batch_d_v3_qa.json").write_text(json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


def promote_batch_d_v3() -> dict[str, Any]:
    """Promote all 74 Critic-R3-approved v3.png assets into game/assets/{ui,badges,vfx}/ and verify via qa_asset()."""
    promoted: list[dict[str, Any]] = []
    fails = 0
    warns = 0

    standalone_ui = {
        "hud_frame": ((1920, 1080), False, True, (118, 117, 1802, 963)),
        "camp_bg": ((1920, 1080), True, True, None),
        "settlement_victory_bg": ((1920, 1080), True, True, None),
        "settlement_defeat_bg": ((1920, 1080), True, True, None),
        "banner_turn_player": ((512, 96), False, True, None),
        "banner_turn_enemy": ((512, 96), False, True, None),
        "portrait_frame": ((512, 640), False, True, (32, 32, 480, 608)),
    }

    mappings: list[tuple[str, str, Path, tuple[int, int], bool, bool, tuple[int, int, int, int] | None]] = []
    for item_id, (sz, fb, aa, hrect) in standalone_ui.items():
        mappings.append(("ui", item_id, GAME_ASSETS / "ui" / f"{item_id}.png", sz, fb, aa, hrect))
    for theme in UI_THEMES:
        for elem, sz in UI_THEME_SPECS.items():
            item_id = f"{theme}_{elem}"
            is_pixel_icon = elem in ("star_filled", "star_empty", "icon_skull")
            fb = elem in ("panel_9slice", "bar_bg", "bar_fill")
            mappings.append(("ui", item_id, GAME_ASSETS / "ui" / "themes" / theme / f"{elem}.png", sz, fb, not is_pixel_icon, None))
    for style in BADGE_STYLES:
        for cls in CLASSES_9:
            item_id = f"{style}_badge_{cls}"
            mappings.append(("badges", item_id, GAME_ASSETS / "badges" / style / f"badge_{cls}.png", (32, 32), False, False, None))
    for style in VFX_STYLES:
        for ev in VFX_EVENTS:
            item_id = f"vfx_{ev}_{style}"
            mappings.append(("vfx", item_id, GAME_ASSETS / "vfx" / style / f"vfx_{ev}.png", (384, 64), False, False, None))

    for cat, item_id, dst_path, sz, fb, highres_aa, hrect in mappings:
        item_dir = VARIANTS_ROOT / cat / item_id
        src_v3 = item_dir / "v3.png"
        if not src_v3.exists():
            raise FileNotFoundError(f"Missing approved v3 asset: {src_v3}")

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_v3, dst_path)

        meta_path = item_dir / "meta.json"
        meta_obj: dict[str, Any] = {}
        if meta_path.exists():
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_obj["selected_version"] = "v3"
        meta_obj["critic_status"] = "PASS_R3"
        meta_path.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        qa = qa_asset(dst_path, expected_size=sz, full_bleed=fb, highres_aa=highres_aa, hollow_rect=hrect)
        if not highres_aa and not fb and qa["semi_transparent_px"] > 0:
            qa["fails"].append(f"semi_transparent_px:{qa['semi_transparent_px']}")
            qa["status"] = "FAIL"
        qa["category"] = cat
        qa["item_id"] = item_id
        if qa["status"] == "FAIL":
            fails += 1
        elif qa["status"] == "WARN":
            warns += 1
        promoted.append(qa)

    report = {
        "action": "promote_batch_d_v3",
        "total_promoted": len(promoted),
        "expected_items": 74,
        "fail_count": fails,
        "warn_count": warns,
        "items": promoted,
    }
    QA_DIR.mkdir(parents=True, exist_ok=True)
    (QA_DIR / "batch_d_promote_qa.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch D Generator (ui/, badges/, vfx/)")
    parser.add_argument("--version", default="v1", choices=["v1", "v2", "v3"], help="Target variant version to generate")
    parser.add_argument("--promote", action="store_true", help="Promote Critic-R3-approved v3 assets to game/assets/")
    args = parser.parse_args()
    if args.promote:
        res = promote_batch_d_v3()
        print(json.dumps({
            "action": res["action"],
            "total_promoted": res["total_promoted"],
            "expected_items": res["expected_items"],
            "fail_count": res["fail_count"],
            "warn_count": res["warn_count"],
        }, indent=2))
        if res["fail_count"] > 0 or res["warn_count"] > 0 or res["total_promoted"] != res["expected_items"]:
            raise SystemExit(1)
        return
    if args.version == "v1":
        res = generate_v1()
    elif args.version == "v2":
        res = generate_v2()
    else:
        res = generate_v3()
    print(json.dumps({
        "version": res["version"],
        "total_items": res["total_items"],
        "expected_items": res["expected_items"],
        "fail_count": res["fail_count"],
        "warn_count": res["warn_count"],
        "delta_fail_count": res.get("delta_fail_count", 0),
    }, indent=2))
    if res["fail_count"] > 0 or res["total_items"] != res["expected_items"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
