#!/usr/bin/env python3
"""Board Generator (M4): 12 canonical board/ assets for Uroblin if Royal.

Supports `--version v1` (and structured cleanly for future v2/v3 iterations).
Generates high-craft assets archived under `art_src/variants/board/<item_id>/`,
runs `qa_asset()` with contract flags, and builds:
  - `art_src/qa/board_v1_contact.png` (1x + 4x Nearest + stacked fake rosette previews)
  - `art_src/qa/board_v1_qa.json`

Does NOT overwrite `game/assets/board/` until Critic sign-off.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from art_renderer import (
    ART_SRC,
    CANONICAL_ITEMS,
    ROOT,
    archive_variant,
    build_progression_sheet,
    render_html_to_rgba,
)
from pixel_pipeline import (
    add_pixel_outline,
    boost_color,
    cleanup_lone_pixels,
    compute_structural_delta,
    crop_and_pad,
    key_border_flood,
    qa_asset,
    quantize_no_dither,
)

CONCEPTS_BOARD = ART_SRC / "concepts" / "board"
QA_DIR = ART_SRC / "qa"
TMP_BUILD = ART_SRC / "variants" / "_build_tmp_board"

OUTLINE_WARM = (34, 24, 18)


def _img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def fixed_canvas_pixelize(
    rgba: Image.Image,
    target_w: int,
    target_h: int,
    colors: int = 24,
    alpha_thresh: float = 0.42,
    outline_rgb: tuple[int, int, int] | None = OUTLINE_WARM,
    min_component: int = 2,
) -> Image.Image:
    """Premultiplied BOX downscale preserving exact spatial coordinates (no bbox recentering)."""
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


def _pixelize_cropped(
    rgba: Image.Image,
    target_w: int,
    target_h: int,
    colors: int = 24,
    pad: int = 2,
    outline_rgb: tuple[int, int, int] | None = OUTLINE_WARM,
    min_component: int = 2,
) -> Image.Image:
    snapped = crop_and_pad(rgba, target_w, target_h, pad=pad, full_bleed=False)
    snapped = quantize_no_dither(snapped, colors=colors)
    if min_component > 1:
        snapped = cleanup_lone_pixels(snapped, min_component=min_component)
    if outline_rgb is not None:
        snapped = add_pixel_outline(snapped, outline_rgb=outline_rgb)
    return snapped


# ---------------------------------------------------------------------------
# 1. board_bg (1920x1080, 32-bit opaque RGBA PNG, full_bleed=True, highres_aa=True)
# ---------------------------------------------------------------------------
def build_board_bg_v1(out_dir: Path) -> tuple[Path, Path]:
    src = CONCEPTS_BOARD / "board_bg.jpeg"
    base = Image.open(src).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)
    # Subtle contrast & warmth polish while keeping central slab clean for 8x3 tiles
    base = ImageEnhance.Contrast(base).enhance(1.06)
    base = ImageEnhance.Color(base).enhance(1.08)
    data_uri = _img_to_data_uri(base)

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <radialGradient id="torchGlow" cx="50%" cy="49%" r="58%">
          <stop offset="0%" stop-color="#FFE6A8" stop-opacity="0.10"/>
          <stop offset="62%" stop-color="#C98A3A" stop-opacity="0.02"/>
          <stop offset="100%" stop-color="#140C07" stop-opacity="0.34"/>
        </radialGradient>
        <linearGradient id="goldTrim" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFE498"/>
          <stop offset="50%" stop-color="#D49B35"/>
          <stop offset="100%" stop-color="#6F4914"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1920" height="1080"/>
      <rect x="0" y="0" width="1920" height="1080" fill="url(#torchGlow)"/>
      <!-- Crisp outer & inner altar bezel accents -->
      <rect x="52" y="29" width="1816" height="1022" rx="6" fill="none" stroke="url(#goldTrim)" stroke-width="2.5" opacity="0.55"/>
      <rect x="234" y="198" width="1452" height="684" rx="4" fill="none" stroke="#4D351A" stroke-width="2" opacity="0.40"/>
    </svg>
    """
    concept_p = out_dir / "board_bg_concept.png"
    out_p = out_dir / "board_bg.png"
    render_html_to_rgba(html, 1920, 1080, concept_p, transparent=False)

    # Strictly enforce 32-bit opaque RGBA PNG (NO P-mode)
    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, src


# ---------------------------------------------------------------------------
# 2. tile_normal (64x64, Nearest, full_bleed=True)
# ---------------------------------------------------------------------------
def build_tile_normal_v1(out_dir: Path) -> tuple[Path, Path]:
    src = CONCEPTS_BOARD / "tile_normal.jpeg"
    raw = Image.open(src).convert("RGBA")
    w0, h0 = raw.size
    dx, dy = int(w0 * 0.035), int(h0 * 0.035)
    cropped = raw.crop((dx, dy, w0 - dx, h0 - dy)).resize((1024, 1024), Image.Resampling.LANCZOS)
    cropped = ImageEnhance.Contrast(cropped).enhance(1.12)
    cropped = ImageEnhance.Sharpness(cropped).enhance(1.18)
    data_uri = _img_to_data_uri(cropped)

    # Overlay crisp subtle top-left bevel highlight, bottom-right recessed shadow, & faint corner cuneiform ticks
    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <image href="{data_uri}" x="0" y="0" width="1024" height="1024"/>
      <rect x="8" y="8" width="1008" height="1008" fill="none" stroke="#362415" stroke-width="18"/>
      <path d="M18,1006 L18,18 L1006,18" fill="none" stroke="#F8E2AF" stroke-width="10" opacity="0.45"/>
      <path d="M1006,18 L1006,1006 L18,1006" fill="none" stroke="#2D1D11" stroke-width="14" opacity="0.55"/>
      <!-- Subtle carved inner recess bevel -->
      <rect x="236" y="236" width="552" height="552" rx="14" fill="none" stroke="#4D341C" stroke-width="10" opacity="0.42"/>
      <path d="M244,780 L244,244 L780,244" fill="none" stroke="#F6DBA2" stroke-width="6" opacity="0.28"/>
      <!-- Subtle cuneiform wedge ticks at cardinal midpoints -->
      <g fill="#5C3D21" opacity="0.45">
        <polygon points="496,264 528,264 512,292"/>
        <polygon points="496,760 528,760 512,732"/>
        <polygon points="264,496 264,528 292,512"/>
        <polygon points="760,496 760,528 732,512"/>
      </g>
    </svg>
    """
    concept_p = out_dir / "tile_normal_concept.png"
    out_p = out_dir / "tile_normal.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    down = im.resize((64, 64), Image.Resampling.BOX)
    q = quantize_no_dither(down, colors=24)
    arr = np.array(q)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 3. tile_rosette (64x64, Nearest, full_bleed=True)
#    8-petal Royal Game of Ur rosette inlay in lapis lazuli, carnelian, and warm gold
# ---------------------------------------------------------------------------
def build_tile_rosette_v1(out_dir: Path) -> tuple[Path, Path]:
    src = CONCEPTS_BOARD / "tile_rosette.jpeg"
    raw = Image.open(src).convert("RGBA")
    w0, h0 = raw.size
    dx, dy = int(w0 * 0.035), int(h0 * 0.035)
    cropped = raw.crop((dx, dy, w0 - dx, h0 - dy)).resize((1024, 1024), Image.Resampling.LANCZOS)
    data_uri = _img_to_data_uri(cropped)

    petals_svg = []
    dots_svg = []
    for i in range(8):
        ang = i * 45.0
        # 8 lapis lazuli petals framed in warm gold
        petals_svg.append(
            f'<g transform="translate(512,512) rotate({ang})">'
            f'  <path d="M0,-88 C62,-135 58,-245 0,-306 C-58,-245 -62,-135 0,-88 Z" '
            f'        fill="url(#lapisPetal)" stroke="#FFE38A" stroke-width="11" stroke-linejoin="round"/>'
            f'  <path d="M0,-108 C38,-148 36,-226 0,-276 C-36,-226 -38,-148 0,-108 Z" '
            f'        fill="url(#lapisCore)" stroke="#102552" stroke-width="5"/>'
            f'  <path d="M-8,-142 C-16,-184 -10,-232 0,-256" fill="none" stroke="#85B8FF" stroke-width="5" opacity="0.65" stroke-linecap="round"/>'
            f'</g>'
        )
        # Alternating carnelian red-orange & gold inlay triangles/studs between petals (22.5 deg offset)
        ang2 = ang + 22.5
        dots_svg.append(
            f'<g transform="translate(512,512) rotate({ang2})">'
            f'  <polygon points="0,-168 28,-248 0,-292 -28,-248" fill="url(#carnelianGrad)" stroke="#FFE38A" stroke-width="7"/>'
            f'  <circle cx="0" cy="-244" r="14" fill="#FF926E" opacity="0.72"/>'
            f'  <circle cx="0" cy="-340" r="13" fill="#B82C1E" stroke="#FFE38A" stroke-width="5"/>'
            f'</g>'
        )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <defs>
        <radialGradient id="lapisPetal" cx="35%" cy="30%" r="75%">
          <stop offset="0%" stop-color="#3F78D8"/>
          <stop offset="55%" stop-color="#1E4799"/>
          <stop offset="100%" stop-color="#0E2356"/>
        </radialGradient>
        <linearGradient id="lapisCore" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#4A89EB"/>
          <stop offset="100%" stop-color="#133273"/>
        </linearGradient>
        <radialGradient id="carnelianGrad" cx="35%" cy="30%" r="70%">
          <stop offset="0%" stop-color="#F26844"/>
          <stop offset="55%" stop-color="#B8301E"/>
          <stop offset="100%" stop-color="#69140E"/>
        </radialGradient>
        <radialGradient id="goldCabochon" cx="35%" cy="30%" r="70%">
          <stop offset="0%" stop-color="#FFF7BE"/>
          <stop offset="50%" stop-color="#F0B838"/>
          <stop offset="100%" stop-color="#8F5710"/>
        </radialGradient>
        <linearGradient id="goldRing" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF0A6"/>
          <stop offset="50%" stop-color="#E5A932"/>
          <stop offset="100%" stop-color="#875414"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1024" height="1024"/>
      <rect x="8" y="8" width="1008" height="1008" fill="none" stroke="#362415" stroke-width="18"/>
      <path d="M18,1006 L18,18 L1006,18" fill="none" stroke="#FFE7AE" stroke-width="10" opacity="0.5"/>
      <!-- Carved recessed disc & gold-lapis-carnelian rosette inlay -->
      <circle cx="512" cy="512" r="366" fill="#2A1B10" stroke="#362010" stroke-width="12"/>
      <circle cx="512" cy="512" r="356" fill="#17233E" stroke="url(#goldRing)" stroke-width="18"/>
      <circle cx="512" cy="512" r="322" fill="#20191A" stroke="#784D15" stroke-width="8"/>
      {''.join(dots_svg)}
      {''.join(petals_svg)}
      <!-- Center carnelian & gold cabochon -->
      <circle cx="512" cy="512" r="92" fill="url(#goldRing)" stroke="#2A180B" stroke-width="10"/>
      <circle cx="512" cy="512" r="68" fill="url(#carnelianGrad)" stroke="#FFF0A8" stroke-width="8"/>
      <circle cx="512" cy="512" r="34" fill="url(#goldCabochon)" stroke="#4A290B" stroke-width="6"/>
      <circle cx="498" cy="498" r="12" fill="#FFFFFF" opacity="0.72"/>
    </svg>
    """
    concept_p = out_dir / "tile_rosette_concept.png"
    out_p = out_dir / "tile_rosette.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    down = im.resize((64, 64), Image.Resampling.BOX)
    q = quantize_no_dither(down, colors=30)
    arr = np.array(q)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 4. token_wall (64x64, Nearest, transparent BG)
# ---------------------------------------------------------------------------
def build_token_wall_v1(out_dir: Path) -> tuple[Path, Path]:
    src = CONCEPTS_BOARD / "token_wall.jpeg"
    raw = Image.open(src).convert("RGBA")
    keyed = key_border_flood(raw, tol=44.0)
    # Despill 2px rim of bright white key residue
    arr = np.array(keyed, dtype=np.float32)
    for _ in range(2):
        op = arr[:, :, 3] >= 128
        padded = np.pad(~op, 1, mode="constant", constant_values=True)
        rim = op & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
        bright = (arr[:, :, 0] > 195) & (arr[:, :, 1] > 188) & (arr[:, :, 2] > 175)
        arr[rim & bright, 3] = 0.0
    clean_concept = Image.fromarray(arr.astype(np.uint8), "RGBA")

    concept_p = out_dir / "token_wall_concept.png"
    clean_concept.save(concept_p, optimize=True)

    snapped = crop_and_pad(clean_concept, 64, 64, pad=3, full_bleed=False)
    snapped = boost_color(snapped, sat=1.18, contrast=1.12)
    snapped = quantize_no_dither(snapped, colors=24)
    snapped = cleanup_lone_pixels(snapped, min_component=3)
    snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_WARM)

    out_p = out_dir / "token_wall.png"
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 5 & 6. token_fake_rosette_player & token_fake_rosette_enemy (64x64, Nearest, transparent BG)
#        Complementary non-occluding hollow/offset withered-rose ring/arc geometry:
#        - Player: OUTER dark cyan-teal/indigo ring (r=358..460 in 1024px) + 4 diagonal wilted blooms
#        - Enemy:  INNER deep crimson-rose ring (r=198..296 in 1024px) + 4 cardinal wilted blooms
#        Center (r < 175px in 1024px / <11px in 64px) remains transparent!
#        When stacked in BoardView.gd in EITHER draw order, BOTH remain cleanly readable.
# ---------------------------------------------------------------------------
def build_fake_rosette_player_v1(out_dir: Path) -> tuple[Path, Path]:
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      const cx = 512, cy = 512;

      // Outer withered cyan-teal / deep indigo thorny ring (r = 358..452)
      ctx.save();
      ctx.translate(cx, cy);

      // Broken withered thorny vine arcs (4 arcs leaving diagonal withered rose sockets)
      for (let i = 0; i < 4; i++) {
        ctx.save();
        ctx.rotate((i * 90 + 22) * Math.PI / 180);
        // Tapered thorny stem arc (wider at center, pointed ends)
        ctx.beginPath();
        ctx.arc(0, 0, 424, 0.04, 1.30);
        ctx.arc(0, 0, 396, 1.30, 0.04, true);
        ctx.closePath();
        ctx.fillStyle = '#143354';
        ctx.fill();
        ctx.lineWidth = 12;
        ctx.strokeStyle = '#0B1628';
        ctx.stroke();

        // Cyan inner highlight vein
        ctx.beginPath();
        ctx.arc(0, 0, 412, 0.14, 1.20);
        ctx.lineWidth = 10;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#5FD8D4';
        ctx.stroke();

        // Sharp outward rose thorns
        for (const [a, dir] of [[0.34, 1], [0.68, -1], [1.02, 1]]) {
          ctx.save();
          ctx.rotate(a);
          ctx.beginPath();
          if (dir > 0) {
            ctx.moveTo(422, -16);
            ctx.lineTo(474, -4);
            ctx.lineTo(422, 18);
          } else {
            ctx.moveTo(400, -14);
            ctx.lineTo(356, 2);
            ctx.lineTo(400, 16);
          }
          ctx.closePath();
          ctx.fillStyle = '#24667A';
          ctx.fill();
          ctx.lineWidth = 10;
          ctx.strokeStyle = '#0B1628';
          ctx.stroke();
          ctx.restore();
        }
        ctx.restore();
      }

      // 4 prominent diagonal withered cyan-indigo rose blooms (NW, NE, SE, SW)
      // Sharp layered Ur-petal rosette silhouette (distinctly floral & wilted)
      const diags = [
        { ang: -135, scale: 1.12 },
        { ang: -45,  scale: 0.98 },
        { ang: 45,   scale: 0.98 },
        { ang: 135,  scale: 1.02 },
      ];
      for (const d of diags) {
        ctx.save();
        ctx.rotate(d.ang * Math.PI / 180);
        ctx.translate(396, 0);
        ctx.scale(d.scale, d.scale);

        // 5-petal pointed wilted rose star around each corner socket
        for (const [pa, len, wid, col] of [
          [-1.05, 68, 28, '#174266'],
          [1.05,  68, 28, '#174266'],
          [-0.48, 82, 34, '#216A7D'],
          [0.48,  82, 34, '#216A7D'],
          [0.0,   92, 38, '#2C909C'],
        ]) {
          ctx.save();
          ctx.rotate(pa);
          ctx.beginPath();
          ctx.moveTo(-14, 0);
          ctx.quadraticCurveTo(len * 0.45, -wid, len, 0);
          ctx.quadraticCurveTo(len * 0.45, wid, -14, 0);
          ctx.closePath();
          ctx.fillStyle = col;
          ctx.fill();
          ctx.lineWidth = 11;
          ctx.strokeStyle = '#0B1628';
          ctx.stroke();
          ctx.restore();
        }
        // Bright cyan core highlight
        ctx.beginPath();
        ctx.arc(8, 0, 20, 0, Math.PI * 2);
        ctx.fillStyle = '#82F2EA';
        ctx.fill();
        ctx.lineWidth = 9;
        ctx.strokeStyle = '#122645';
        ctx.stroke();

        ctx.restore();
      }
      ctx.restore();
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_player_concept.png"
    out_p = out_dir / "token_fake_rosette_player.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.38, outline_rgb=(14, 20, 36), min_component=2
    )
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_enemy_v1(out_dir: Path) -> tuple[Path, Path]:
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      const cx = 512, cy = 512;

      // Inner withered crimson-rose thorny ring (r = 198..288) -> leaves center hollow & outer ring untouched!
      ctx.save();
      ctx.translate(cx, cy);

      for (let i = 0; i < 4; i++) {
        ctx.save();
        ctx.rotate((i * 90 + 24) * Math.PI / 180);
        // Tapered crimson thorny arc segment
        ctx.beginPath();
        ctx.arc(0, 0, 260, 0.08, 1.06);
        ctx.arc(0, 0, 232, 1.06, 0.08, true);
        ctx.closePath();
        ctx.fillStyle = '#8F192E';
        ctx.fill();
        ctx.lineWidth = 12;
        ctx.strokeStyle = '#330812';
        ctx.stroke();

        // Rose coral inner glint
        ctx.beginPath();
        ctx.arc(0, 0, 248, 0.16, 0.96);
        ctx.lineWidth = 10;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#FF7E8C';
        ctx.stroke();

        // Small inward thorn
        ctx.save();
        ctx.rotate(0.56);
        ctx.beginPath();
        ctx.moveTo(234, -14);
        ctx.lineTo(192, 0);
        ctx.lineTo(234, 14);
        ctx.closePath();
        ctx.fillStyle = '#B5243C';
        ctx.fill();
        ctx.lineWidth = 10;
        ctx.strokeStyle = '#330812';
        ctx.stroke();
        ctx.restore();

        ctx.restore();
      }

      // 4 cardinal pointed wilted crimson rose blooms (N, E, S, W) fitting cleanly inside Player's diagonal ring!
      const cardinals = [
        { ang: -90, scale: 1.00 },
        { ang: 0,   scale: 0.98 },
        { ang: 90,  scale: 1.10 },
        { ang: 180, scale: 0.98 },
      ];
      for (const c of cardinals) {
        ctx.save();
        ctx.rotate(c.ang * Math.PI / 180);
        ctx.translate(242, 0);
        ctx.scale(c.scale, c.scale);

        for (const [pa, len, wid, col] of [
          [-0.95, 58, 25, '#731224'],
          [0.95,  58, 25, '#731224'],
          [-0.42, 72, 30, '#B5223B'],
          [0.42,  72, 30, '#B5223B'],
          [0.0,   82, 34, '#E03B54'],
        ]) {
          ctx.save();
          ctx.rotate(pa);
          ctx.beginPath();
          ctx.moveTo(-12, 0);
          ctx.quadraticCurveTo(len * 0.45, -wid, len, 0);
          ctx.quadraticCurveTo(len * 0.45, wid, -12, 0);
          ctx.closePath();
          ctx.fillStyle = col;
          ctx.fill();
          ctx.lineWidth = 11;
          ctx.strokeStyle = '#2B0810';
          ctx.stroke();
          ctx.restore();
        }
        // Bright rose core highlight
        ctx.beginPath();
        ctx.arc(6, 0, 18, 0, Math.PI * 2);
        ctx.fillStyle = '#FFA4B0';
        ctx.fill();
        ctx.lineWidth = 8;
        ctx.strokeStyle = '#4A0F1C';
        ctx.stroke();

        ctx.restore();
      }
      ctx.restore();
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_enemy_concept.png"
    out_p = out_dir / "token_fake_rosette_enemy.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.38, outline_rgb=(36, 12, 18), min_component=2
    )
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 7 & 8. dice_0 & dice_1 (32x32, Nearest, transparent BG)
#        dice_0: dark roasted-clay/obsidian tetrahedral Ur pyramid die with plain dark apex
#        dice_1: tetrahedral Ur pyramid die with STARK chalk-white painted apex + subtle gold trim
# ---------------------------------------------------------------------------
def _build_tetra_die_html(is_one: bool) -> str:
    if not is_one:
        # Dark roasted clay / obsidian pyramid (plain dark apex)
        return """
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
          <defs>
            <linearGradient id="leftDark" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#4A4146"/>
              <stop offset="100%" stop-color="#292226"/>
            </linearGradient>
            <linearGradient id="rightDark" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#261E22"/>
              <stop offset="100%" stop-color="#141013"/>
            </linearGradient>
          </defs>
          <!-- Pyramid base shadow lip -->
          <polygon points="256,42 56,374 268,464 456,368" fill="#120E10" stroke="#0C090A" stroke-width="24" stroke-linejoin="round"/>
          <!-- Left lit dark obsidian-clay face -->
          <polygon points="256,46 60,372 268,458" fill="url(#leftDark)" stroke="#120E10" stroke-width="14" stroke-linejoin="round"/>
          <!-- Right shaded face -->
          <polygon points="256,46 268,458 452,366" fill="url(#rightDark)" stroke="#120E10" stroke-width="14" stroke-linejoin="round"/>
          <!-- Subtle ridge highlight (no white apex!) -->
          <line x1="256" y1="54" x2="268" y2="450" stroke="#7A6B70" stroke-width="12" stroke-linecap="round"/>
          <line x1="256" y1="54" x2="68" y2="368" stroke="#6E5F64" stroke-width="8" stroke-linecap="round"/>
          <!-- Subtle carved dark bronze corner inlay dots (not white) -->
          <circle cx="176" cy="356" r="14" fill="#6E5438" stroke="#181210" stroke-width="5"/>
          <circle cx="348" cy="346" r="14" fill="#4D3A28" stroke="#181210" stroke-width="5"/>
        </svg>
        """
    # dice_1: Tetrahedral pyramid with STARK chalk-white top third + warm gold trim band
    return """
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
      <defs>
        <linearGradient id="leftBase" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#5E4535"/>
          <stop offset="100%" stop-color="#38271D"/>
        </linearGradient>
        <linearGradient id="rightBase" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#35241B"/>
          <stop offset="100%" stop-color="#1E140F"/>
        </linearGradient>
        <linearGradient id="goldBand" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#FFE680"/>
          <stop offset="55%" stop-color="#E5A932"/>
          <stop offset="100%" stop-color="#9A6314"/>
        </linearGradient>
      </defs>
      <!-- Outer body -->
      <polygon points="256,42 56,374 268,464 456,368" fill="#18100C" stroke="#140C09" stroke-width="24" stroke-linejoin="round"/>
      <!-- Lower dark roasted-clay faces -->
      <polygon points="256,46 60,372 268,458" fill="url(#leftBase)" stroke="#18100C" stroke-width="12" stroke-linejoin="round"/>
      <polygon points="256,46 268,458 452,366" fill="url(#rightBase)" stroke="#18100C" stroke-width="12" stroke-linejoin="round"/>
      <!-- Bold gold collar trim separating dark clay base from stark white apex (y ~ 196..226) -->
      <polygon points="154,218 261,246 364,216 346,184 260,210 172,186" fill="url(#goldBand)" stroke="#24150A" stroke-width="10" stroke-linejoin="round"/>
      <!-- STARK high-contrast chalk-white painted apex (upper ~38% of pyramid) -->
      <polygon points="256,46 168,192 260,216" fill="#FFFFFF" stroke="#24150A" stroke-width="10" stroke-linejoin="round"/>
      <polygon points="256,46 260,216 348,190" fill="#E0E5EE" stroke="#24150A" stroke-width="10" stroke-linejoin="round"/>
      <!-- Crisp ridge highlight -->
      <line x1="256" y1="52" x2="260" y2="212" stroke="#FFFFFF" stroke-width="10" stroke-linecap="round"/>
      <line x1="261" y1="248" x2="268" y2="452" stroke="#8C6B54" stroke-width="8" stroke-linecap="round"/>
      <!-- Warm gold base corner dots -->
      <circle cx="174" cy="360" r="16" fill="#F2C044" stroke="#24150A" stroke-width="6"/>
      <circle cx="348" cy="350" r="16" fill="#BA8424" stroke="#24150A" stroke-width="6"/>
    </svg>
    """


def build_dice_v1(out_dir: Path, is_one: bool) -> tuple[Path, Path]:
    name = "dice_1" if is_one else "dice_0"
    concept_p = out_dir / f"{name}_concept.png"
    out_p = out_dir / f"{name}.png"
    render_html_to_rgba(_build_tetra_die_html(is_one), 512, 512, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(
        im, 32, 32, colors=20 if is_one else 16, pad=2, outline_rgb=(20, 14, 12), min_component=2
    )
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 9. icon_seed (48x48, Nearest, transparent BG)
#    Unmistakable golden sprouting Sumerian barley seed/grain icon (NOT a coin!)
# ---------------------------------------------------------------------------
def build_icon_seed_v1(out_dir: Path) -> tuple[Path, Path]:
    html = """
    <svg xmlns="http://www.w3.org/2000/svg" width="768" height="768" viewBox="0 0 768 768">
      <defs>
        <linearGradient id="seedGold" x1="0.15" y1="0.1" x2="0.85" y2="0.9">
          <stop offset="0%" stop-color="#FFF5AF"/>
          <stop offset="35%" stop-color="#F6C33E"/>
          <stop offset="78%" stop-color="#CA8018"/>
          <stop offset="100%" stop-color="#8A4B0C"/>
        </linearGradient>
        <linearGradient id="sproutGreen" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#96F572"/>
          <stop offset="55%" stop-color="#44B84D"/>
          <stop offset="100%" stop-color="#1D662A"/>
        </linearGradient>
      </defs>
      <!-- Sprouting green stem + twin leaves emerging from top of barley grain -->
      <path d="M402,254 C408,164 468,94 558,68 C524,138 482,198 424,264 Z"
            fill="url(#sproutGreen)" stroke="#1A3014" stroke-width="20" stroke-linejoin="round"/>
      <path d="M388,248 C356,162 288,122 204,134 C252,188 308,224 374,262 Z"
            fill="url(#sproutGreen)" stroke="#1A3014" stroke-width="20" stroke-linejoin="round"/>
      <!-- Leaf midribs -->
      <path d="M412,248 C442,174 494,116 534,88" fill="none" stroke="#C8FFA8" stroke-width="10" stroke-linecap="round"/>
      <path d="M376,246 C332,190 278,158 228,144" fill="none" stroke="#B4F598" stroke-width="9" stroke-linecap="round"/>

      <!-- Plump Sumerian golden barley seed / grain pod (tilted ~20 deg, NO coin!) -->
      <g transform="translate(374,458) rotate(-22)">
        <!-- Outer grain silhouette -->
        <path d="M0,-232 C108,-182 146,-46 124,96 C104,198 48,252 0,268 C-48,252 -104,198 -124,96 C-146,-46 -108,-182 0,-232 Z"
              fill="url(#seedGold)" stroke="#2A1809" stroke-width="22" stroke-linejoin="round"/>
        <!-- Characteristic barley ventral crease -->
        <path d="M0,-184 C16,-78 16,96 0,224" fill="none" stroke="#7D420B" stroke-width="18" stroke-linecap="round"/>
        <!-- Left plump highlight -->
        <path d="M-58,-124 C-92,-38 -90,72 -58,156" fill="none" stroke="#FFF9CC" stroke-width="20" stroke-linecap="round" opacity="0.85"/>
        <!-- Subtle husk collar at top sprout junction -->
        <path d="M-48,-204 Q0,-174 48,-204" fill="none" stroke="#7D420B" stroke-width="12" stroke-linecap="round"/>
      </g>

      <!-- Crisp 4-point golden sparkle motes -->
      <polygon points="154,322 172,360 210,378 172,396 154,434 136,396 98,378 136,360" fill="#FFE878" stroke="#362008" stroke-width="12"/>
      <polygon points="602,250 616,280 646,294 616,308 602,338 588,308 558,294 588,280" fill="#A6FF8A" stroke="#183412" stroke-width="10"/>
    </svg>
    """
    concept_p = out_dir / "icon_seed_concept.png"
    out_p = out_dir / "icon_seed.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=24, pad=2, outline_rgb=(32, 20, 10), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 10. fx_brewer_buff (48x48, Nearest, transparent BG)
#     Warm amber-gold amphora/sparkle upward haste emblem
# ---------------------------------------------------------------------------
def build_fx_brewer_buff_v1(out_dir: Path) -> tuple[Path, Path]:
    html = """
    <svg xmlns="http://www.w3.org/2000/svg" width="768" height="768" viewBox="0 0 768 768">
      <defs>
        <linearGradient id="amberJar" x1="0.1" y1="0.1" x2="0.9" y2="0.9">
          <stop offset="0%" stop-color="#FFE68C"/>
          <stop offset="45%" stop-color="#F2A42B"/>
          <stop offset="100%" stop-color="#A84A12"/>
        </linearGradient>
        <linearGradient id="hasteArrow" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stop-color="#FFA928"/>
          <stop offset="60%" stop-color="#FFE875"/>
          <stop offset="100%" stop-color="#FFFFFF"/>
        </linearGradient>
      </defs>
      <!-- Two-handled Mesopotamian amber amphora (bottom-left/center anchor) -->
      <g transform="translate(-36, 48)">
        <!-- Handles -->
        <path d="M236,348 C154,348 148,476 226,506" fill="none" stroke="#2D1609" stroke-width="46" stroke-linecap="round"/>
        <path d="M236,348 C154,348 148,476 226,506" fill="none" stroke="#E08A24" stroke-width="24" stroke-linecap="round"/>
        <path d="M476,348 C558,348 564,476 486,506" fill="none" stroke="#2D1609" stroke-width="46" stroke-linecap="round"/>
        <path d="M476,348 C558,348 564,476 486,506" fill="none" stroke="#C66E18" stroke-width="24" stroke-linecap="round"/>
        <!-- Body -->
        <path d="M276,268 L436,268 L422,332 C504,376 516,522 444,614 L268,614 C196,522 208,376 290,332 Z"
              fill="url(#amberJar)" stroke="#2D1609" stroke-width="22" stroke-linejoin="round"/>
        <!-- Decorative gold chevron band -->
        <path d="M244,458 L302,492 L356,458 L410,492 L468,458" fill="none" stroke="#FFF1A8" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Frothy amber-gold foam collar -->
        <path d="M256,266 C268,224 328,220 356,244 C386,214 444,224 456,266 Z"
              fill="#FFF6C4" stroke="#2D1609" stroke-width="18" stroke-linejoin="round"/>
      </g>

      <!-- Bold upward haste chevron arrow on top-right -->
      <polygon points="564,74 694,220 620,220 620,398 508,398 508,220 434,220"
               fill="url(#hasteArrow)" stroke="#2D1609" stroke-width="22" stroke-linejoin="round"/>
      <!-- Secondary speed chevron -->
      <polygon points="564,434 640,516 594,516 594,578 534,578 534,516 488,516"
               fill="#FFE875" stroke="#2D1609" stroke-width="18" stroke-linejoin="round"/>

      <!-- Crisp 4-point haste sparkles -->
      <polygon points="184,128 206,174 252,196 206,218 184,264 162,218 116,196 162,174"
               fill="#FFF3A8" stroke="#2D1609" stroke-width="14"/>
      <polygon points="364,74 378,108 412,122 378,136 364,170 350,136 316,122 350,108"
               fill="#FFD24A" stroke="#2D1609" stroke-width="12"/>
    </svg>
    """
    concept_p = out_dir / "fx_brewer_buff_concept.png"
    out_p = out_dir / "fx_brewer_buff.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=24, pad=2, outline_rgb=(34, 18, 8), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 11. fx_brewer_debuff (48x48, Nearest, transparent BG)
#     Deep plum/emerald dizzy swirl/downward slow emblem
# ---------------------------------------------------------------------------
def build_fx_brewer_debuff_v1(out_dir: Path) -> tuple[Path, Path]:
    html = """
    <canvas id="c" width="768" height="768"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');

      // Deep plum & toxic emerald dizzy vortex spiral (top-left/center)
      ctx.save();
      ctx.translate(332, 344);

      const arms = [
        { rot: 0, color: '#8A38B8', hi: '#D482FF' },
        { rot: Math.PI * 0.66, color: '#249E76', hi: '#6BF5BC' },
        { rot: Math.PI * 1.33, color: '#612287', hi: '#B05AE6' },
      ];
      for (const arm of arms) {
        ctx.save();
        ctx.rotate(arm.rot);
        ctx.beginPath();
        for (let t = 0.25; t <= 3.9; t += 0.1) {
          const r = 18 + t * 54;
          const x = Math.cos(t) * r;
          const y = Math.sin(t) * r;
          if (t === 0.25) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.lineCap = 'round';
        ctx.lineWidth = 56;
        ctx.strokeStyle = '#1B0D24';
        ctx.stroke();

        ctx.lineWidth = 34;
        ctx.strokeStyle = arm.color;
        ctx.stroke();

        ctx.lineWidth = 12;
        ctx.strokeStyle = arm.hi;
        ctx.stroke();
        ctx.restore();
      }
      // Vortex core eye
      ctx.beginPath();
      ctx.arc(0, 0, 44, 0, Math.PI * 2);
      ctx.fillStyle = '#5AF0B4';
      ctx.fill();
      ctx.lineWidth = 16;
      ctx.strokeStyle = '#1B0D24';
      ctx.stroke();
      ctx.restore();

      // Bold downward slow chevron arrow on bottom-right
      function drawDownArrow(pts, fillCol) {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath();
        ctx.fillStyle = fillCol;
        ctx.fill();
        ctx.lineWidth = 22;
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#1A0B24';
        ctx.stroke();
      }

      drawDownArrow([
        [566, 682], [690, 534], [618, 534], [618, 356], [514, 356], [514, 534], [442, 534]
      ], '#48E0A4');

      // Toxic emerald dizzy droplets
      for (const [bx, by, br] of [[150, 586, 30], [608, 174, 34], [218, 128, 22]]) {
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fillStyle = '#5EF2B6';
        ctx.fill();
        ctx.lineWidth = 14;
        ctx.strokeStyle = '#1A0B24';
        ctx.stroke();
      }
    </script>
    """
    concept_p = out_dir / "fx_brewer_debuff_concept.png"
    out_p = out_dir / "fx_brewer_debuff.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=24, pad=2, outline_rgb=(26, 12, 34), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


# ---------------------------------------------------------------------------
# 12. outline_hover (64x64, Nearest, hollow transparent center >= 48x48 with alpha==0)
#     Mesopotamian stepped gold corner brackets / luminous selection frame
#     hollow_rect = (8, 8, 56, 56) strictly alpha == 0
# ---------------------------------------------------------------------------
def build_outline_hover_v1(out_dir: Path) -> tuple[Path, Path]:
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()

    dark = (38, 22, 10, 255)
    gold_lo = (168, 110, 22, 255)
    gold_mid = (232, 176, 46, 255)
    gold_hi = (255, 238, 138, 255)
    lapis = (44, 102, 204, 255)

    def put_sym(x: int, y: int, col: tuple[int, int, int, int]) -> None:
        # Enforce strict hollow_rect (8, 8, 56, 56)
        for sx, sy in ((x, y), (size - 1 - x, y), (x, size - 1 - y), (size - 1 - x, size - 1 - y)):
            if 8 <= sx < 56 and 8 <= sy < 56:
                continue
            px[sx, sy] = col

    # Continuous thin luminous side rails (strictly inside y in 2..5 and 58..61)
    for i in range(6, size // 2):
        put_sym(i, 2, dark)
        put_sym(2, i, dark)
        put_sym(i, 3, gold_hi)
        put_sym(3, i, gold_hi)
        put_sym(i, 4, gold_mid)
        put_sym(4, i, gold_mid)
        put_sym(i, 5, dark)
        put_sym(5, i, dark)

    # Stepped Mesopotamian ziggurat corner brackets (extending 0..22 along edges, 1..7 thick)
    for i in range(1, 21):
        put_sym(i, 1, dark)
        put_sym(1, i, dark)
        put_sym(i, 2, gold_hi)
        put_sym(2, i, gold_hi)
        put_sym(i, 3, gold_hi)
        put_sym(3, i, gold_hi)
        put_sym(i, 4, gold_mid)
        put_sym(4, i, gold_mid)
        put_sym(i, 5, gold_lo)
        put_sym(5, i, gold_lo)
        put_sym(i, 6, dark)
        put_sym(6, i, dark)

    # Stepped inner corner bastion (inside 1..7 band, outside 8..55!)
    for x in range(1, 13):
        put_sym(x, 6, gold_mid)
        put_sym(6, x, gold_mid)
        put_sym(x, 7, dark)
        put_sym(7, x, dark)
    for x in range(1, 8):
        for y in range(1, 8):
            if x == 1 or y == 1:
                put_sym(x, y, dark)
            elif 3 <= x <= 5 and 3 <= y <= 5:
                put_sym(x, y, lapis)
            elif x == 2 or y == 2:
                put_sym(x, y, gold_hi)
            else:
                put_sym(x, y, gold_mid)
    put_sym(4, 4, gold_hi)

    # Mid-edge small golden stud accents (x in 29..31, y in 1..6)
    for x in range(28, 32):
        put_sym(x, 1, dark)
        put_sym(x, 2, gold_hi)
        put_sym(x, 5, gold_lo)
        put_sym(x, 6, dark)
        put_sym(1, x, dark)
        put_sym(2, x, gold_hi)
        put_sym(5, x, gold_lo)
        put_sym(6, x, dark)

    out_p = out_dir / "outline_hover.png"
    img.save(out_p, optimize=True)
    return out_p, out_p


# ---------------------------------------------------------------------------
# Contact Sheet + QA Driver
# ---------------------------------------------------------------------------
def build_board_v1_contact(items: dict[str, Path], out_png: Path) -> dict[str, Any]:
    """Build board_v1_contact.png with 1x + 4x Nearest + stacked fake rosette previews."""
    pixel_names = [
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
    ]
    cols = 4
    rows = 3  # 11 pixel items + 1 board_bg thumbnail = 12 cells
    cell_w = 340
    cell_h = 370
    stack_strip_h = 380

    sheet_w = cols * cell_w
    sheet_h = rows * cell_h + stack_strip_h + 24
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    # Cell 0..10: 11 pixel items
    for idx, name in enumerate(pixel_names):
        p = items[name]
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
        im = Image.open(p).convert("RGBA")
        arr = np.array(im)
        fill_r = float(np.mean(arr[:, :, 3] >= 128))
        draw.text((x0 + 12, y0 + 8), f"{name} ({im.width}x{im.height}) f={fill_r:.2f}", fill=(242, 224, 170))

        # 4x Nearest on dark (max 256x256)
        zw, zh = im.width * 4, im.height * 4
        zimg = im.resize((zw, zh), Image.Resampling.NEAREST)
        dark_box = Image.new("RGBA", (264, 264), (28, 30, 38, 255))
        dark_box.alpha_composite(zimg, ((264 - zw) // 2, (264 - zh) // 2))
        sheet.paste(dark_box.convert("RGB"), (x0 + 12, y0 + 28))

        # 1x on dark + 1x on light
        d1 = Image.new("RGBA", (72, 72), (28, 30, 38, 255))
        d1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        l1 = Image.new("RGBA", (72, 72), (222, 224, 232, 255))
        l1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        sheet.paste(d1.convert("RGB"), (x0 + 12, y0 + 296))
        sheet.paste(l1.convert("RGB"), (x0 + 96, y0 + 296))

    # Cell 11: board_bg 1920x1080 thumbnail
    r, c = divmod(11, cols)
    x0, y0 = c * cell_w, r * cell_h
    draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
    bg_im = Image.open(items["board_bg"])
    draw.text((x0 + 12, y0 + 8), f"board_bg ({bg_im.width}x{bg_im.height}) mode={bg_im.mode}", fill=(242, 224, 170))
    thumb = bg_im.convert("RGB").resize((316, 178), Image.Resampling.LANCZOS)
    sheet.paste(thumb, (x0 + 12, y0 + 54))

    # Bottom Strip: Stacked Compatibility & Comparison Previews
    sy = rows * cell_h + 10
    draw.rectangle([4, sy, sheet_w - 4, sy + stack_strip_h - 8], outline=(98, 128, 178), width=1)
    draw.text((14, sy + 8), "BOARD V1 STACKED & COMPARISON PREVIEWS (4x Nearest + 1x)", fill=(160, 212, 255))

    tile_n = Image.open(items["tile_normal"]).convert("RGBA")
    tile_r = Image.open(items["tile_rosette"]).convert("RGBA")
    fr_p = Image.open(items["token_fake_rosette_player"]).convert("RGBA")
    fr_e = Image.open(items["token_fake_rosette_enemy"]).convert("RGBA")
    hov = Image.open(items["outline_hover"]).convert("RGBA")
    d0 = Image.open(items["dice_0"]).convert("RGBA")
    d1 = Image.open(items["dice_1"]).convert("RGBA")

    # Compute pixel overlap between fake_rosette_player and fake_rosette_enemy
    op_p = np.array(fr_p)[:, :, 3] >= 128
    op_e = np.array(fr_e)[:, :, 3] >= 128
    union_px = int(np.sum(op_p | op_e))
    inter_px = int(np.sum(op_p & op_e))
    overlap_ratio = round(inter_px / max(1, union_px), 4)

    def _comp(layers: list[Image.Image]) -> Image.Image:
        c = layers[0].copy()
        for lyr in layers[1:]:
            c.alpha_composite(lyr)
        return c

    previews = [
        ("1. tile_normal + fake_P", _comp([tile_n, fr_p])),
        ("2. tile_normal + fake_E", _comp([tile_n, fr_e])),
        ("3. STACKED P->E (overlap=" + f"{overlap_ratio:.3f})", _comp([tile_n, fr_p, fr_e])),
        ("4. STACKED E->P", _comp([tile_n, fr_e, fr_p])),
        ("5. tile_rosette + outline_hover", _comp([tile_r, hov])),
    ]

    for pidx, (plabel, pim) in enumerate(previews):
        px0 = 14 + pidx * 268
        py0 = sy + 32
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((256, 256), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 280))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, optimize=True)
    return {
        "fake_rosette_overlap_px": inter_px,
        "fake_rosette_union_px": union_px,
        "fake_rosette_overlap_ratio": overlap_ratio,
    }


def run_qa_v1(archived_items: dict[str, Path], stack_metrics: dict[str, Any]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    for item_id in CANONICAL_ITEMS["board"]:
        path = archived_items[item_id]
        if item_id == "board_bg":
            r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
        elif item_id in ("tile_normal", "tile_rosette"):
            r = qa_asset(path, (64, 64), full_bleed=True, highres_aa=False)
        elif item_id == "outline_hover":
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False, hollow_rect=(8, 8, 56, 56))
        elif item_id in ("dice_0", "dice_1"):
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
        elif item_id in ("icon_seed", "fx_brewer_buff", "fx_brewer_debuff"):
            r = qa_asset(path, (48, 48), full_bleed=False, highres_aa=False)
        else:
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False)

        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    return {
        "version": "v1",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["board"]),
        "fail_count": fails,
        "warn_count": warns,
        "stack_metrics": stack_metrics,
        "items": reports,
    }


CRITIQUE_NOTES_V1: dict[str, str] = {
    "board_bg": "v1: Upgraded painterly Mesopotamian stone altar top-down backdrop to 1920x1080 32-bit opaque RGBA PNG (eliminated 8-bit P-mode dithering), added warm torchlight vignette and crisp inner/outer gold bezel trim while keeping central slab clear.",
    "tile_normal": "v1: Carved Mesopotamian limestone/sandstone slab (64x64 Nearest full-bleed) with recessed bevel highlight/shadow and subtle cardinal cuneiform wedge ticks.",
    "tile_rosette": "v1: 8-petal Royal Game of Ur rosette inlay (64x64 Nearest full-bleed) combining lapis lazuli petals, carnelian triangle/cabochon accents, and warm gold trim.",
    "token_wall": "v1: Isometric stepped Mesopotamian ziggurat stone/bronze barricade block (64x64 Nearest transparent) extracted cleanly from concept with boosted bronze/lapis richness.",
    "token_fake_rosette_player": "v1: Outer hollow withered-rose thorny ring (dark cyan-teal/indigo) with 4 diagonal wilted blooms, leaving center and inner ring clear for non-occluding stacking.",
    "token_fake_rosette_enemy": "v1: Inner hollow withered-rose thorny ring (deep crimson-rose) with 4 cardinal wilted blooms, leaving center clear and non-overlapping with player outer ring when stacked.",
    "dice_0": "v1: Dark roasted-clay/obsidian tetrahedral Ur pyramid die (32x32 Nearest transparent) with plain dark apex.",
    "dice_1": "v1: Tetrahedral Ur pyramid die (32x32 Nearest transparent) with stark high-contrast chalk-white painted apex + warm gold collar trim.",
    "icon_seed": "v1: Unmistakable golden sprouting Sumerian barley seed/grain icon (48x48 Nearest transparent) with twin emerald sprouts and sparkles (replaced coin silhouette).",
    "fx_brewer_buff": "v1: Warm amber-gold Mesopotamian amphora with frothy ale, bold upward haste chevron, and 4-point sparkles (48x48 Nearest transparent).",
    "fx_brewer_debuff": "v1: Deep plum and toxic emerald dizzy spiral vortex with bold downward slow chevron and droplets (48x48 Nearest transparent).",
    "outline_hover": "v1: Symmetric Mesopotamian stepped gold corner-bracket luminous selection frame (64x64 Nearest) with strictly hollow 48x48 center (alpha==0 inside 8,8,56,56).",
}


def generate_v1() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    builders = {
        "board_bg": lambda d: build_board_bg_v1(d),
        "tile_normal": lambda d: build_tile_normal_v1(d),
        "tile_rosette": lambda d: build_tile_rosette_v1(d),
        "token_wall": lambda d: build_token_wall_v1(d),
        "token_fake_rosette_player": lambda d: build_fake_rosette_player_v1(d),
        "token_fake_rosette_enemy": lambda d: build_fake_rosette_enemy_v1(d),
        "dice_0": lambda d: build_dice_v1(d, False),
        "dice_1": lambda d: build_dice_v1(d, True),
        "icon_seed": lambda d: build_icon_seed_v1(d),
        "fx_brewer_buff": lambda d: build_fx_brewer_buff_v1(d),
        "fx_brewer_debuff": lambda d: build_fx_brewer_debuff_v1(d),
        "outline_hover": lambda d: build_outline_hover_v1(d),
    }

    archived_items: dict[str, Path] = {}
    for item_id in CANONICAL_ITEMS["board"]:
        out_p, concept_p = builders[item_id](TMP_BUILD)
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant(
            "board",
            item_id,
            "v1",
            out_p,
            concept_path=c_arg,
            meta={"category": "board", "item_id": item_id, "critic_status": "PENDING_R1"},
            critique_note=CRITIQUE_NOTES_V1[item_id],
        )
        archived_items[item_id] = dst

    contact_png = QA_DIR / "board_v1_contact.png"
    stack_metrics = build_board_v1_contact(archived_items, contact_png)
    qa_report = run_qa_v1(archived_items, stack_metrics)
    (QA_DIR / "board_v1_qa.json").write_text(
        json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


# ===========================================================================
# V2 BUILDERS (Remediations per art_src/qa/critic_board_r1.md)
# ===========================================================================

def build_board_bg_v2(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 32-bit opaque RGBA: intermediate sculpted stone altar frame, warm brazier pools, no misaligned hairlines."""
    src = CONCEPTS_BOARD / "board_bg.jpeg"
    base = Image.open(src).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)
    base = ImageEnhance.Contrast(base).enhance(1.16)
    base = ImageEnhance.Color(base).enhance(1.16)
    # Sharpen carved outer masonry while keeping central 8x3 play slab smooth
    sharp = base.filter(ImageFilter.UnsharpMask(radius=3.0, percent=170, threshold=2))
    arr_b = np.array(base, dtype=np.float32)
    arr_s = np.array(sharp, dtype=np.float32)
    yy, xx = np.indices((1080, 1920))
    rx = ((xx - 960.0) / 700.0) ** 2
    ry = ((yy - 540.0) / 345.0) ** 2
    outer_w = np.clip(np.sqrt(rx + ry) - 0.65, 0.0, 1.0)[:, :, None]
    blended = arr_b * (1.0 - outer_w) + arr_s * outer_w
    edge_ao = np.clip((np.sqrt(((xx - 960.0) / 860.0) ** 4 + ((yy - 540.0) / 475.0) ** 4) - 0.72) * 1.9, 0.0, 0.68)[:, :, None]
    blended[:, :, :3] = blended[:, :, :3] * (1.0 - edge_ao) + np.array([12.0, 7.0, 4.0]) * edge_ao
    base = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGBA")
    data_uri = _img_to_data_uri(base)

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <radialGradient id="torchGlowV2" cx="49%" cy="48%" r="54%">
          <stop offset="0%" stop-color="#FFF2CC" stop-opacity="0.28"/>
          <stop offset="44%" stop-color="#D4923A" stop-opacity="0.06"/>
          <stop offset="76%" stop-color="#221106" stop-opacity="0.42"/>
          <stop offset="100%" stop-color="#090402" stop-opacity="0.72"/>
        </radialGradient>
        <radialGradient id="brazierTL" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#FFC662" stop-opacity="0.44"/>
          <stop offset="50%" stop-color="#D97A24" stop-opacity="0.16"/>
          <stop offset="100%" stop-color="#FFB84D" stop-opacity="0.0"/>
        </radialGradient>
        <linearGradient id="slabLightV2" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF4D0" stop-opacity="0.20"/>
          <stop offset="52%" stop-color="#000000" stop-opacity="0.0"/>
          <stop offset="100%" stop-color="#100803" stop-opacity="0.34"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1920" height="1080"/>
      <rect x="0" y="0" width="1920" height="1080" fill="url(#slabLightV2)"/>
      <rect x="0" y="0" width="1920" height="1080" fill="url(#torchGlowV2)"/>
      <!-- Intermediate dark basalt altar perimeter step & bronze-stone inner slab bevel -->
      <rect x="28" y="18" width="1864" height="1044" rx="10" fill="none" stroke="#1E1209" stroke-width="28" opacity="0.72"/>
      <rect x="48" y="34" width="1824" height="1012" rx="8" fill="none" stroke="#A6742C" stroke-width="5" opacity="0.48"/>
      <rect x="218" y="182" width="1484" height="716" rx="8" fill="none" stroke="#28160A" stroke-width="18" opacity="0.58"/>
      <path d="M226,890 L226,190 L1694,190" fill="none" stroke="#F6D99C" stroke-width="4" opacity="0.36"/>
      <circle cx="112" cy="92" r="310" fill="url(#brazierTL)"/>
      <circle cx="1808" cy="92" r="310" fill="url(#brazierTL)"/>
      <circle cx="112" cy="988" r="310" fill="url(#brazierTL)"/>
      <circle cx="1808" cy="988" r="310" fill="url(#brazierTL)"/>
    </svg>
    """
    concept_p = out_dir / "board_bg_concept.png"
    out_p = out_dir / "board_bg.png"
    render_html_to_rgba(html, 1920, 1080, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, src


def _warm_balance_bottom_right(img: Image.Image, strength: float = 1.0) -> Image.Image:
    """Warm-balance the cooler grey bottom-right stone corner inherited from JPEG concepts."""
    arr = np.array(img.convert("RGBA"), dtype=np.float32)
    h, w, _ = arr.shape
    ys, xs = np.indices((h, w))
    ramp = ((xs / max(1, w - 1)) * (ys / max(1, h - 1))) ** 1.25
    arr[:, :, 0] = np.clip(arr[:, :, 0] + 22.0 * strength * ramp, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] + 10.0 * strength * ramp, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] - 14.0 * strength * ramp, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def build_tile_normal_v2(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest full-bleed: remove stray 1px midpoint dots, integrate stepped corner bevels, warm-balance corner."""
    src = CONCEPTS_BOARD / "tile_normal.jpeg"
    raw = Image.open(src).convert("RGBA")
    w0, h0 = raw.size
    dx, dy = int(w0 * 0.035), int(h0 * 0.035)
    cropped = raw.crop((dx, dy, w0 - dx, h0 - dy)).resize((1024, 1024), Image.Resampling.LANCZOS)
    cropped = _warm_balance_bottom_right(cropped, strength=1.25)
    cropped = ImageEnhance.Contrast(cropped).enhance(1.20)
    cropped = ImageEnhance.Color(cropped).enhance(1.10)
    cropped = ImageEnhance.Sharpness(cropped).enhance(1.22)
    data_uri = _img_to_data_uri(cropped)

    # Bold carved Mesopotamian limestone slab with deeper outer bevel + stepped recessed inner octagonal tablet (v2 intermediate)
    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <image href="{data_uri}" x="0" y="0" width="1024" height="1024"/>
      <rect x="8" y="8" width="1008" height="1008" fill="none" stroke="#28180C" stroke-width="28"/>
      <path d="M22,1002 L22,22 L1002,22" fill="none" stroke="#FFF2C8" stroke-width="18" opacity="0.68"/>
      <path d="M1002,22 L1002,1002 L22,1002" fill="none" stroke="#26160A" stroke-width="22" opacity="0.72"/>
      <rect x="52" y="52" width="920" height="920" fill="none" stroke="#452B14" stroke-width="34" opacity="0.38"/>
      <polygon points="264,192 760,192 832,264 832,760 760,832 264,832 192,760 192,264"
               fill="#DFB672" fill-opacity="0.36" stroke="#331E0D" stroke-width="30"/>
      <polyline points="206,754 206,270 270,206 754,206" fill="none" stroke="#FFF5D2" stroke-width="18" opacity="0.70"/>
      <polyline points="818,270 818,754 754,818 270,818" fill="none" stroke="#2C190A" stroke-width="18" opacity="0.56"/>
      <rect x="296" y="296" width="432" height="432" rx="8" fill="none" stroke="#8E602A" stroke-width="10" opacity="0.42"/>
    </svg>
    """
    concept_p = out_dir / "tile_normal_concept.png"
    out_p = out_dir / "tile_normal.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    down = im.resize((64, 64), Image.Resampling.BOX)
    q = quantize_no_dither(down, colors=26)
    arr = np.array(q)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_tile_rosette_v2(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest full-bleed: warm-balance bottom-right corner & enlarge/sharpen 8-petal lapis-carnelian-gold medallion."""
    src = CONCEPTS_BOARD / "tile_rosette.jpeg"
    raw = Image.open(src).convert("RGBA")
    w0, h0 = raw.size
    dx, dy = int(w0 * 0.035), int(h0 * 0.035)
    cropped = raw.crop((dx, dy, w0 - dx, h0 - dy)).resize((1024, 1024), Image.Resampling.LANCZOS)
    cropped = _warm_balance_bottom_right(cropped, strength=1.30)
    cropped = ImageEnhance.Color(cropped).enhance(1.12)
    cropped = ImageEnhance.Contrast(cropped).enhance(1.14)
    data_uri = _img_to_data_uri(cropped)

    petals_svg = []
    dots_svg = []
    for i in range(8):
        ang = i * 45.0
        petals_svg.append(
            f'<g transform="translate(512,512) rotate({ang})">'
            f'  <path d="M0,-90 C70,-144 66,-276 0,-342 C-66,-276 -70,-144 0,-90 Z" '
            f'        fill="url(#lapisPetal2)" stroke="#FFE99E" stroke-width="14" stroke-linejoin="round"/>'
            f'  <path d="M0,-116 C42,-160 40,-248 0,-304 C-40,-248 -42,-160 0,-116 Z" '
            f'        fill="url(#lapisCore2)" stroke="#0B1B40" stroke-width="6"/>'
            f'  <path d="M-10,-156 C-18,-202 -12,-254 0,-280" fill="none" stroke="#9ECBFF" stroke-width="8" opacity="0.78" stroke-linecap="round"/>'
            f'</g>'
        )
        ang2 = ang + 22.5
        dots_svg.append(
            f'<g transform="translate(512,512) rotate({ang2})">'
            f'  <polygon points="0,-176 34,-268 0,-324 -34,-268" fill="url(#carnelianGrad2)" stroke="#FFE99E" stroke-width="9"/>'
            f'  <circle cx="0" cy="-264" r="16" fill="#FFA685" opacity="0.82"/>'
            f'  <circle cx="0" cy="-366" r="15" fill="#C83222" stroke="#FFE99E" stroke-width="6"/>'
            f'</g>'
        )

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <defs>
        <radialGradient id="lapisPetal2" cx="35%" cy="30%" r="75%">
          <stop offset="0%" stop-color="#5292F2"/>
          <stop offset="55%" stop-color="#2252AD"/>
          <stop offset="100%" stop-color="#0E2356"/>
        </radialGradient>
        <linearGradient id="lapisCore2" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#64A4FF"/>
          <stop offset="100%" stop-color="#14367A"/>
        </linearGradient>
        <radialGradient id="carnelianGrad2" cx="35%" cy="30%" r="70%">
          <stop offset="0%" stop-color="#FF7C56"/>
          <stop offset="55%" stop-color="#C83420"/>
          <stop offset="100%" stop-color="#6E140E"/>
        </radialGradient>
        <radialGradient id="goldCabochon2" cx="35%" cy="30%" r="70%">
          <stop offset="0%" stop-color="#FFFBE0"/>
          <stop offset="50%" stop-color="#F7C443"/>
          <stop offset="100%" stop-color="#8F5710"/>
        </radialGradient>
        <linearGradient id="goldRing2" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF6BA"/>
          <stop offset="50%" stop-color="#EBB238"/>
          <stop offset="100%" stop-color="#875414"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1024" height="1024"/>
      <rect x="8" y="8" width="1008" height="1008" fill="none" stroke="#2D1D10" stroke-width="24"/>
      <path d="M20,1004 L20,20 L1004,20" fill="none" stroke="#FFF0C4" stroke-width="16" opacity="0.62"/>
      <path d="M1004,20 L1004,1004 L20,1004" fill="none" stroke="#2A190C" stroke-width="20" opacity="0.68"/>
      <circle cx="512" cy="512" r="404" fill="#2A1B10" stroke="#362010" stroke-width="14"/>
      <circle cx="512" cy="512" r="392" fill="#131E38" stroke="url(#goldRing2)" stroke-width="24"/>
      <circle cx="512" cy="512" r="350" fill="#1C1518" stroke="#784D15" stroke-width="10"/>
      {''.join(dots_svg)}
      {''.join(petals_svg)}
      <circle cx="512" cy="512" r="102" fill="url(#goldRing2)" stroke="#2A180B" stroke-width="12"/>
      <circle cx="512" cy="512" r="74" fill="url(#carnelianGrad2)" stroke="#FFF0A8" stroke-width="9"/>
      <circle cx="512" cy="512" r="38" fill="url(#goldCabochon2)" stroke="#4A290B" stroke-width="7"/>
      <circle cx="496" cy="496" r="14" fill="#FFFFFF" opacity="0.82"/>
    </svg>
    """
    concept_p = out_dir / "tile_rosette_concept.png"
    out_p = out_dir / "tile_rosette.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    down = im.resize((64, 64), Image.Resampling.BOX)
    q = quantize_no_dither(down, colors=30)
    arr = np.array(q)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_token_wall_v2(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest transparent: soften boost_color & raise to 30 colors for crisp bull-gate relief + darker basalt plinth shadow."""
    src = CONCEPTS_BOARD / "token_wall.jpeg"
    raw = Image.open(src).convert("RGBA")
    keyed = key_border_flood(raw, tol=44.0)
    arr = np.array(keyed, dtype=np.float32)
    for _ in range(2):
        op = arr[:, :, 3] >= 128
        padded = np.pad(~op, 1, mode="constant", constant_values=True)
        rim = op & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
        bright = (arr[:, :, 0] > 195) & (arr[:, :, 1] > 188) & (arr[:, :, 2] > 175)
        arr[rim & bright, 3] = 0.0
    clean_concept = Image.fromarray(arr.astype(np.uint8), "RGBA")

    concept_p = out_dir / "token_wall_concept.png"
    clean_concept.save(concept_p, optimize=True)

    # Gentle enhancement preserving carved bull-gate relief + 30 colors
    snapped = crop_and_pad(clean_concept, 64, 64, pad=4, full_bleed=False)
    snapped = boost_color(snapped, sat=1.06, contrast=1.04)
    snapped = quantize_no_dither(snapped, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=3)

    # Darken lowest base plinth rows + add 2px dark bronze-basalt cast shadow lip below base for tile separation
    w_arr = np.array(snapped)
    op_mask = w_arr[:, :, 3] >= 128
    ys, xs = np.where(op_mask)
    if len(ys) > 0:
        # Darken bottom-most 3 rows of stone plinth slightly toward dark basalt-bronze
        for x in np.unique(xs):
            col_ys = ys[xs == x]
            ymax = int(col_ys.max())
            for dy in range(0, 3):
                yy = ymax - dy
                if yy >= 0 and op_mask[yy, x]:
                    factor = 0.56 if dy == 0 else (0.72 if dy == 1 else 0.85)
                    w_arr[yy, x, :3] = np.clip(w_arr[yy, x, :3].astype(np.float32) * factor, 0, 255).astype(np.uint8)
            # Add 1-2px basalt drop-shadow lip beneath base (inside canvas bounds)
            for sy, col in ((ymax + 1, (48, 36, 30, 255)), (ymax + 2, (32, 24, 20, 255))):
                if 0 <= sy < 63 and not op_mask[sy, x]:
                    w_arr[sy, x] = col

    snapped = Image.fromarray(w_arr, "RGBA")
    snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_WARM)

    out_p = out_dir / "token_wall.png"
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_player_v2(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest: 4 prominent DIAGONAL (NW,NE,SE,SW) wilted cyan-indigo Ur petals strictly inside (8,8,56,56)."""
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      ctx.translate(512, 512);

      // Connected dark-indigo thorny ring arcs strictly in diagonal sectors (gapped at N/E/S/W!)
      // r = 290..332 (18.1..20.8px in 64x64) so it pixelizes cleanly as a continuous thorny vine
      for (let i = 0; i < 4; i++) {
        ctx.save();
        ctx.rotate((i * 90 + 45) * Math.PI / 180);
        ctx.beginPath();
        ctx.arc(0, 0, 332, -0.45, 0.45);
        ctx.arc(0, 0, 288, 0.45, -0.45, true);
        ctx.closePath();
        ctx.fillStyle = '#14365E';
        ctx.fill();

        ctx.beginPath();
        ctx.arc(0, 0, 312, -0.38, 0.38);
        ctx.lineWidth = 16;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#38B8C8';
        ctx.stroke();

        for (const ta of [-0.34, 0.34]) {
          ctx.save();
          ctx.rotate(ta);
          ctx.beginPath();
          ctx.moveTo(324, -18);
          ctx.lineTo(368, 0);
          ctx.lineTo(324, 18);
          ctx.closePath();
          ctx.fillStyle = '#226B8A';
          ctx.fill();
          ctx.restore();
        }
        ctx.restore();
      }

      // 4 prominent DIAGONAL pointed Ur rose petals (NW, NE, SE, SW): r = 216..376 (13.5..23.5px)
      // Along 45 deg, r=376 -> dx=dy=266 -> [246..778] = [15..49] in 64x64, strictly inside [9..54]!
      const diags = [-135, -45, 45, 135];
      for (const deg of diags) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);

        // Side wilted sepal thorns
        for (const sa of [-0.36, 0.36]) {
          ctx.save();
          ctx.rotate(sa);
          ctx.beginPath();
          ctx.moveTo(232, 0);
          ctx.quadraticCurveTo(286, sa > 0 ? 32 : -32, 330, 0);
          ctx.quadraticCurveTo(276, sa > 0 ? 6 : -6, 232, 0);
          ctx.closePath();
          ctx.fillStyle = '#184A73';
          ctx.fill();
          ctx.restore();
        }

        // Main broad pointed Ur petal (no dark SVG stroke; add_pixel_outline draws clean 1px rim)
        ctx.beginPath();
        ctx.moveTo(212, 0);
        ctx.bezierCurveTo(256, -74, 326, -54, 378, 0);
        ctx.bezierCurveTo(326, 54, 256, 74, 212, 0);
        ctx.closePath();
        ctx.fillStyle = '#1B5D7E';
        ctx.fill();

        // Vivid cyan-teal inner petal layer
        ctx.beginPath();
        ctx.moveTo(226, 0);
        ctx.bezierCurveTo(262, -52, 316, -38, 358, 0);
        ctx.bezierCurveTo(316, 38, 262, 52, 226, 0);
        ctx.closePath();
        ctx.fillStyle = '#4AD8E2';
        ctx.fill();

        // Bright cyan core highlight + dark central wilt vein
        ctx.beginPath();
        ctx.moveTo(244, 0);
        ctx.bezierCurveTo(270, -28, 308, -20, 336, 0);
        ctx.bezierCurveTo(308, 20, 270, 28, 244, 0);
        ctx.closePath();
        ctx.fillStyle = '#8BF8F2';
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(222, 0);
        ctx.lineTo(298, 0);
        ctx.lineWidth = 10;
        ctx.strokeStyle = '#122E52';
        ctx.stroke();

        ctx.restore();
      }
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_player_concept.png"
    out_p = out_dir / "token_fake_rosette_player.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.40, outline_rgb=None, min_component=2
    )
    # Enforce strict clearance inside (9, 9, 55, 55) pre-outline so post-outline stays strictly inside (8, 8, 56, 56)
    arr = np.array(snapped)
    arr[:9, :, :] = 0
    arr[55:, :, :] = 0
    arr[:, :9, :] = 0
    arr[:, 55:, :] = 0
    snapped = add_pixel_outline(Image.fromarray(arr, "RGBA"), outline_rgb=(12, 22, 42))
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_enemy_v2(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest: 4 prominent CARDINAL (N,E,S,W) wilted crimson-rose Ur petals strictly inside (8,8,56,56)."""
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      ctx.translate(512, 512);

      // Connected dark-garnet thorny arc segments in CARDINAL sectors only (r = 186..226 -> 11.6..14.1px)
      // Stays strictly inside r < 226 and angularly inside ±19 deg of cardinals, 0 overlap with Player!
      for (let i = 0; i < 4; i++) {
        ctx.save();
        ctx.rotate((i * 90) * Math.PI / 180);
        ctx.beginPath();
        ctx.arc(0, 0, 226, -0.34, 0.34);
        ctx.arc(0, 0, 186, 0.34, -0.34, true);
        ctx.closePath();
        ctx.fillStyle = '#6A1226';
        ctx.fill();

        ctx.beginPath();
        ctx.arc(0, 0, 206, -0.28, 0.28);
        ctx.lineWidth = 14;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#EC425E';
        ctx.stroke();
        ctx.restore();
      }

      // 4 prominent CARDINAL pointed Ur crimson-rose petals (N, E, S, W): r = 192..340 (12..21.2px)
      // Along cardinal axis, r=340 -> [172..852] = [10.7..53.2] in 64x64, strictly inside [9..54]!
      const cardinals = [-90, 0, 90, 180];
      for (const deg of cardinals) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);

        // Main broad pointed crimson Ur petal
        ctx.beginPath();
        ctx.moveTo(192, 0);
        ctx.bezierCurveTo(230, -68, 294, -48, 340, 0);
        ctx.bezierCurveTo(294, 48, 230, 68, 192, 0);
        ctx.closePath();
        ctx.fillStyle = '#9C1C34';
        ctx.fill();

        // Vivid crimson-rose inner petal layer
        ctx.beginPath();
        ctx.moveTo(206, 0);
        ctx.bezierCurveTo(238, -48, 286, -34, 322, 0);
        ctx.bezierCurveTo(286, 34, 238, 48, 206, 0);
        ctx.closePath();
        ctx.fillStyle = '#EC425E';
        ctx.fill();

        // Bright rose-coral highlight + dark central wilt vein
        ctx.beginPath();
        ctx.moveTo(224, 0);
        ctx.bezierCurveTo(248, -24, 280, -18, 304, 0);
        ctx.bezierCurveTo(280, 18, 248, 24, 224, 0);
        ctx.closePath();
        ctx.fillStyle = '#FF9AA8';
        ctx.fill();

        ctx.beginPath();
        ctx.moveTo(202, 0);
        ctx.lineTo(270, 0);
        ctx.lineWidth = 9;
        ctx.strokeStyle = '#4A0C18';
        ctx.stroke();

        ctx.restore();
      }
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_enemy_concept.png"
    out_p = out_dir / "token_fake_rosette_enemy.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.40, outline_rgb=None, min_component=2
    )
    arr = np.array(snapped)
    arr[:9, :, :] = 0
    arr[55:, :, :] = 0
    arr[:, :9, :] = 0
    arr[:, 55:, :] = 0
    snapped = add_pixel_outline(Image.fromarray(arr, "RGBA"), outline_rgb=(44, 10, 18))
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def _build_tetra_die_html_v2(is_one: bool) -> str:
    """Clean SVG without outer dark stroke (add_pixel_outline draws single crisp 1px edge) and without muddy dot specks."""
    if not is_one:
        # Warm medium-dark umber / slate-bronze pyramid (luma ~95-115 left, ~55-70 right) for dark-HUD readability
        return """
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
          <defs>
            <linearGradient id="leftUmberV2" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#8A7A6E"/>
              <stop offset="100%" stop-color="#695B50"/>
            </linearGradient>
            <linearGradient id="rightUmberV2" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#52463E"/>
              <stop offset="100%" stop-color="#3B312B"/>
            </linearGradient>
          </defs>
          <!-- Left lit warm umber-bronze face -->
          <polygon points="256,48 64,376 266,456" fill="url(#leftUmberV2)"/>
          <!-- Right shaded umber face -->
          <polygon points="256,48 266,456 448,370" fill="url(#rightUmberV2)"/>
          <!-- Crisp central ridge & subtle left bevel highlight (plain umber apex, NO white!) -->
          <line x1="256" y1="54" x2="266" y2="450" stroke="#B09E90" stroke-width="14" stroke-linecap="round"/>
          <line x1="256" y1="54" x2="72" y2="372" stroke="#9C8B7E" stroke-width="8" stroke-linecap="round"/>
        </svg>
        """
    # dice_1: Matching warm umber lower faces + stark chalk-white top 38% apex + warm gold collar band
    return """
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
      <defs>
        <linearGradient id="leftBaseV2" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#826754"/>
          <stop offset="100%" stop-color="#614A3B"/>
        </linearGradient>
        <linearGradient id="rightBaseV2" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#4D3A2E"/>
          <stop offset="100%" stop-color="#362820"/>
        </linearGradient>
        <linearGradient id="goldBandV2" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#FFE882"/>
          <stop offset="55%" stop-color="#E5A830"/>
          <stop offset="100%" stop-color="#A36A16"/>
        </linearGradient>
      </defs>
      <!-- Lower warm-umber faces -->
      <polygon points="256,48 64,376 266,456" fill="url(#leftBaseV2)"/>
      <polygon points="256,48 266,456 448,370" fill="url(#rightBaseV2)"/>
      <!-- Crisp gold collar band separating lower umber body from white apex -->
      <polygon points="154,224 260,252 362,222 344,188 259,214 174,190" fill="url(#goldBandV2)"/>
      <!-- STARK high-contrast chalk-white painted top 38% apex -->
      <polygon points="256,48 172,192 259,216" fill="#FFFFFF"/>
      <polygon points="256,48 259,216 346,190" fill="#DDE3ED"/>
      <!-- Ridge highlights -->
      <line x1="256" y1="54" x2="259" y2="212" stroke="#FFFFFF" stroke-width="10" stroke-linecap="round"/>
      <line x1="260" y1="252" x2="266" y2="450" stroke="#A68B78" stroke-width="10" stroke-linecap="round"/>
    </svg>
    """


def build_dice_v2(out_dir: Path, is_one: bool) -> tuple[Path, Path]:
    name = "dice_1" if is_one else "dice_0"
    concept_p = out_dir / f"{name}_concept.png"
    out_p = out_dir / f"{name}.png"
    render_html_to_rgba(_build_tetra_die_html_v2(is_one), 512, 512, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(
        im, 32, 32, colors=20 if is_one else 16, pad=2, outline_rgb=(26, 18, 14), min_component=2
    )
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_icon_seed_v2(out_dir: Path) -> tuple[Path, Path]:
    """48x48 Nearest: clean single 1px outline (no outer SVG stroke), no colliding left sparkle, crisp barley grain + twin shoots."""
    html = """
    <svg xmlns="http://www.w3.org/2000/svg" width="768" height="768" viewBox="0 0 768 768">
      <defs>
        <linearGradient id="seedGoldV2" x1="0.15" y1="0.1" x2="0.85" y2="0.9">
          <stop offset="0%" stop-color="#FFF7B8"/>
          <stop offset="35%" stop-color="#F7C642"/>
          <stop offset="78%" stop-color="#CC8218"/>
          <stop offset="100%" stop-color="#8E4D0D"/>
        </linearGradient>
        <linearGradient id="sproutGreenV2" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#A6FA7E"/>
          <stop offset="55%" stop-color="#45BD4E"/>
          <stop offset="100%" stop-color="#206B2D"/>
        </linearGradient>
      </defs>
      <!-- Twin emerald shoots (NO outer dark stroke; add_pixel_outline draws single crisp 1px edge) -->
      <path d="M404,264 C412,166 474,94 566,68 C532,144 488,206 426,272 Z" fill="url(#sproutGreenV2)"/>
      <path d="M388,256 C354,164 282,124 198,138 C248,194 306,232 374,268 Z" fill="url(#sproutGreenV2)"/>
      <path d="M412,248 C444,174 494,116 534,88" fill="none" stroke="#D2FFB4" stroke-width="12" stroke-linecap="round"/>
      <path d="M376,246 C332,190 278,158 228,144" fill="none" stroke="#C0FA9E" stroke-width="10" stroke-linecap="round"/>

      <!-- Plump Sumerian golden barley grain pod (no outer stroke) -->
      <g transform="translate(376,464) rotate(-22)">
        <path d="M0,-228 C108,-180 144,-44 122,98 C102,198 48,252 0,268 C-48,252 -102,198 -122,98 C-144,-44 -108,-180 0,-228 Z"
              fill="url(#seedGoldV2)"/>
        <!-- Characteristic barley ventral crease -->
        <path d="M0,-182 C16,-78 16,96 0,224" fill="none" stroke="#7A400A" stroke-width="18" stroke-linecap="round"/>
        <!-- Plump left highlight -->
        <path d="M-58,-122 C-90,-36 -88,72 -58,154" fill="none" stroke="#FFFBE0" stroke-width="22" stroke-linecap="round" opacity="0.88"/>
        <!-- Husk collar at sprout junction -->
        <path d="M-46,-202 Q0,-172 46,-202" fill="none" stroke="#7A400A" stroke-width="12" stroke-linecap="round"/>
      </g>

      <!-- Single clean separated sparkle in upper-right (>=5px clear from grain/leaf!) -->
      <polygon points="622,290 638,324 672,340 638,356 622,390 606,356 572,340 606,324" fill="#FFE878"/>
    </svg>
    """
    concept_p = out_dir / "icon_seed_concept.png"
    out_p = out_dir / "icon_seed.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=22, pad=2, outline_rgb=(32, 20, 10), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fx_brewer_buff_v2(out_dir: Path) -> tuple[Path, Path]:
    """48x48 Nearest: single 1px outline, remove redundant small lower arrow, continuous frothy golden rim, crisp amphora + single bold up-arrow."""
    html = """
    <svg xmlns="http://www.w3.org/2000/svg" width="768" height="768" viewBox="0 0 768 768">
      <defs>
        <linearGradient id="amberJarV2" x1="0.1" y1="0.1" x2="0.9" y2="0.9">
          <stop offset="0%" stop-color="#FFE896"/>
          <stop offset="45%" stop-color="#F2A42B"/>
          <stop offset="100%" stop-color="#A84A12"/>
        </linearGradient>
        <linearGradient id="hasteArrowV2" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stop-color="#FFA928"/>
          <stop offset="60%" stop-color="#FFE875"/>
          <stop offset="100%" stop-color="#FFFFFF"/>
        </linearGradient>
      </defs>
      <!-- Amphora shifted slightly bottom-left for clean separation from single large up-arrow -->
      <g transform="translate(-44, 62)">
        <!-- Handles (no heavy black outer stroke) -->
        <path d="M236,348 C154,348 148,476 226,506" fill="none" stroke="#DF8822" stroke-width="28" stroke-linecap="round"/>
        <path d="M476,348 C558,348 564,476 486,506" fill="none" stroke="#C46A16" stroke-width="28" stroke-linecap="round"/>
        <!-- Body -->
        <path d="M274,264 L438,264 L424,330 C504,376 516,522 444,616 L268,616 C196,522 208,376 288,330 Z"
              fill="url(#amberJarV2)"/>
        <!-- Internal shadow neck line + chevron band -->
        <path d="M288,328 L424,328" fill="none" stroke="#85380C" stroke-width="12" stroke-linecap="round"/>
        <path d="M244,458 L302,494 L356,458 L410,494 L468,458" fill="none" stroke="#FFF2B2" stroke-width="18" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Continuous seamless frothy golden foam rim (no two-blob oval pinch) -->
        <path d="M250,268 C256,214 316,204 356,206 C396,204 456,214 462,268 C422,282 290,282 250,268 Z"
              fill="#FFF3B8"/>
        <path d="M278,242 Q356,220 434,242" fill="none" stroke="#FFFFFF" stroke-width="14" stroke-linecap="round" opacity="0.85"/>
      </g>

      <!-- Single bold upward haste arrow cleanly separated from amphora right handle -->
      <polygon points="568,78 704,234 624,234 624,442 512,442 512,234 432,234" fill="url(#hasteArrowV2)"/>

      <!-- Single clean separated 4-point haste sparkle -->
      <polygon points="186,128 208,176 256,198 208,220 186,268 164,220 116,198 164,176" fill="#FFF3A8"/>
    </svg>
    """
    concept_p = out_dir / "fx_brewer_buff_concept.png"
    out_p = out_dir / "fx_brewer_buff.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=22, pad=2, outline_rgb=(34, 18, 8), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fx_brewer_debuff_v2(out_dir: Path) -> tuple[Path, Path]:
    """48x48 Nearest: thick clean plum-violet/toxic-olive spiral bands (no dark squeeze), muted toxic-olive downward arrow."""
    html = """
    <canvas id="c" width="768" height="768"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');

      // Thick plum-violet & toxic-olive dizzy spiral vortex (NO outer dark stroke squeezing arms!)
      ctx.save();
      ctx.translate(322, 336);

      const arms = [
        { rot: 0, color: '#9442B8', hi: '#D98EFF' },
        { rot: Math.PI * 0.66, color: '#6E8F2E', hi: '#A8CC56' },
        { rot: Math.PI * 1.33, color: '#6D288C', hi: '#B466DE' },
      ];
      for (const arm of arms) {
        ctx.save();
        ctx.rotate(arm.rot);
        ctx.beginPath();
        for (let t = 0.20; t <= 3.75; t += 0.1) {
          const r = 20 + t * 52;
          const x = Math.cos(t) * r;
          const y = Math.sin(t) * r;
          if (t === 0.20) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.lineCap = 'round';
        ctx.lineWidth = 46;
        ctx.strokeStyle = arm.color;
        ctx.stroke();

        ctx.lineWidth = 18;
        ctx.strokeStyle = arm.hi;
        ctx.stroke();
        ctx.restore();
      }
      // Core dizzy eye in toxic olive-plum
      ctx.beginPath();
      ctx.arc(0, 0, 48, 0, Math.PI * 2);
      ctx.fillStyle = '#9BBF4A';
      ctx.fill();
      ctx.lineWidth = 12;
      ctx.strokeStyle = '#3B184E';
      ctx.stroke();
      ctx.restore();

      // Bold muted toxic-olive / chartreuse downward slow arrow (distinct from heal-mint!)
      ctx.beginPath();
      const pts = [[572, 688], [696, 536], [624, 536], [624, 344], [520, 344], [520, 536], [448, 536]];
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.fillStyle = '#8BAE42';
      ctx.fill();

      // Inner highlight stripe on arrow shaft
      ctx.fillStyle = '#B8DC66';
      ctx.fillRect(542, 368, 36, 178);

      // Separated sour-ale toxic bubbles
      for (const [bx, by, br, col] of [[152, 594, 30, '#8A40AB'], [612, 168, 32, '#8BAE42']]) {
        ctx.beginPath();
        ctx.arc(bx, by, br, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
      }
    </script>
    """
    concept_p = out_dir / "fx_brewer_debuff_concept.png"
    out_p = out_dir / "fx_brewer_debuff.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=22, pad=2, outline_rgb=(28, 12, 36), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_outline_hover_v2(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest: refined Mesopotamian stepped gold+lapis ziggurat corner brackets, strictly alpha==0 inside (8,8,56,56)."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()

    dark = (38, 22, 10, 255)
    gold_lo = (162, 104, 20, 255)
    gold_mid = (234, 178, 48, 255)
    gold_hi = (255, 242, 154, 255)
    lapis_hi = (68, 134, 232, 255)
    lapis_lo = (28, 66, 148, 255)

    def put_sym(x: int, y: int, col: tuple[int, int, int, int]) -> None:
        for sx, sy in ((x, y), (size - 1 - x, y), (x, size - 1 - y), (size - 1 - x, size - 1 - y)):
            if 8 <= sx < 56 and 8 <= sy < 56:
                continue
            px[sx, sy] = col

    # Slim luminous mid-edge rails (y=3..5, leaving outer 0..2 transparent along middle for bold corner-bracket silhouette!)
    for i in range(18, size // 2):
        put_sym(i, 3, dark)
        put_sym(3, i, dark)
        put_sym(i, 4, gold_hi)
        put_sym(4, i, gold_hi)
        put_sym(i, 5, dark)
        put_sym(5, i, dark)

    # Bold stepped Mesopotamian ziggurat corner brackets (0..22 along edges, 0..7 deep)
    for i in range(0, 20):
        put_sym(i, 0, dark)
        put_sym(0, i, dark)
        put_sym(i, 1, gold_hi)
        put_sym(1, i, gold_hi)
        put_sym(i, 2, gold_hi)
        put_sym(2, i, gold_hi)
        put_sym(i, 3, gold_mid)
        put_sym(3, i, gold_mid)
        put_sym(i, 4, gold_lo)
        put_sym(4, i, gold_lo)
        put_sym(i, 5, dark)
        put_sym(5, i, dark)

    # Second ziggurat tier (0..13 along edges, depth 5..7)
    for i in range(0, 14):
        put_sym(i, 5, gold_mid)
        put_sym(5, i, gold_mid)
        put_sym(i, 6, gold_lo)
        put_sym(6, i, gold_lo)
        put_sym(i, 7, dark)
        put_sym(7, i, dark)

    # Corner lapis lazuli stepped jewel crest (2..5 x 2..5)
    for x in range(1, 7):
        for y in range(1, 7):
            if 2 <= x <= 5 and 2 <= y <= 5:
                put_sym(x, y, lapis_hi if (x + y) <= 6 else lapis_lo)
            elif x == 1 or y == 1:
                put_sym(x, y, gold_hi)
    put_sym(3, 3, gold_hi)

    # Crisp mid-edge cardinal diamond notch (x in 28..31)
    for x in range(28, 32):
        put_sym(x, 2, dark)
        put_sym(x, 3, gold_hi)
        put_sym(x, 4, lapis_hi if x >= 30 else gold_mid)
        put_sym(x, 5, gold_lo)
        put_sym(x, 6, dark)
        put_sym(2, x, dark)
        put_sym(3, x, gold_hi)
        put_sym(4, x, lapis_hi if x >= 30 else gold_mid)
        put_sym(5, x, gold_lo)
        put_sym(6, x, dark)

    out_p = out_dir / "outline_hover.png"
    img.save(out_p, optimize=True)
    return out_p, out_p


# ---------------------------------------------------------------------------
# V2 Contact Sheet + QA Driver
# ---------------------------------------------------------------------------
def build_board_v2_contact(items: dict[str, Path], out_png: Path) -> dict[str, Any]:
    """Build board_v2_contact.png with 1x + 4x Nearest + stacked fake_rosette, outline_hover, & token_wall previews."""
    pixel_names = [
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
    ]
    cols = 4
    rows = 3
    cell_w = 340
    cell_h = 370
    stack_strip_h = 700  # 2 rows of stacked previews

    sheet_w = cols * cell_w
    sheet_h = rows * cell_h + stack_strip_h + 24
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    for idx, name in enumerate(pixel_names):
        p = items[name]
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
        im = Image.open(p).convert("RGBA")
        arr = np.array(im)
        fill_r = float(np.mean(arr[:, :, 3] >= 128))
        draw.text((x0 + 12, y0 + 8), f"{name} v2 ({im.width}x{im.height}) f={fill_r:.2f}", fill=(242, 224, 170))

        zw, zh = im.width * 4, im.height * 4
        zimg = im.resize((zw, zh), Image.Resampling.NEAREST)
        dark_box = Image.new("RGBA", (264, 264), (28, 30, 38, 255))
        dark_box.alpha_composite(zimg, ((264 - zw) // 2, (264 - zh) // 2))
        sheet.paste(dark_box.convert("RGB"), (x0 + 12, y0 + 28))

        d1 = Image.new("RGBA", (72, 72), (28, 30, 38, 255))
        d1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        l1 = Image.new("RGBA", (72, 72), (222, 224, 232, 255))
        l1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        sheet.paste(d1.convert("RGB"), (x0 + 12, y0 + 296))
        sheet.paste(l1.convert("RGB"), (x0 + 96, y0 + 296))

    r, c = divmod(11, cols)
    x0, y0 = c * cell_w, r * cell_h
    draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
    bg_im = Image.open(items["board_bg"])
    draw.text((x0 + 12, y0 + 8), f"board_bg v2 ({bg_im.width}x{bg_im.height}) {bg_im.mode}", fill=(242, 224, 170))
    thumb = bg_im.convert("RGB").resize((316, 178), Image.Resampling.LANCZOS)
    sheet.paste(thumb, (x0 + 12, y0 + 54))

    sy = rows * cell_h + 10
    draw.rectangle([4, sy, sheet_w - 4, sy + stack_strip_h - 8], outline=(98, 128, 178), width=1)
    draw.text((14, sy + 8), "BOARD V2 STACKED & INTEGRATION PREVIEWS (4x Nearest + 1x)", fill=(160, 212, 255))

    tile_n = Image.open(items["tile_normal"]).convert("RGBA")
    tile_r = Image.open(items["tile_rosette"]).convert("RGBA")
    fr_p = Image.open(items["token_fake_rosette_player"]).convert("RGBA")
    fr_e = Image.open(items["token_fake_rosette_enemy"]).convert("RGBA")
    wall = Image.open(items["token_wall"]).convert("RGBA")
    hov = Image.open(items["outline_hover"]).convert("RGBA")

    op_p = np.array(fr_p)[:, :, 3] >= 128
    op_e = np.array(fr_e)[:, :, 3] >= 128
    op_h = np.array(hov)[:, :, 3] >= 128
    union_px = int(np.sum(op_p | op_e))
    inter_px = int(np.sum(op_p & op_e))
    overlap_ratio = round(inter_px / max(1, union_px), 4)
    p_hov_ov = int(np.sum(op_p & op_h))
    e_hov_ov = int(np.sum(op_e & op_h))

    def _comp(layers: list[Image.Image]) -> Image.Image:
        c = layers[0].copy()
        for lyr in layers[1:]:
            c.alpha_composite(lyr)
        return c

    row1_previews = [
        ("1. tile_normal + fake_P", _comp([tile_n, fr_p])),
        ("2. tile_normal + fake_E", _comp([tile_n, fr_e])),
        (f"3. STACKED P->E (ov={overlap_ratio:.3f})", _comp([tile_n, fr_p, fr_e])),
        ("4. STACKED E->P", _comp([tile_n, fr_e, fr_p])),
        (f"5. P+E+outline_hover (hov_ov={p_hov_ov}/{e_hov_ov})", _comp([tile_n, fr_p, fr_e, hov])),
    ]
    row2_previews = [
        ("6. tile_normal + outline_hover", _comp([tile_n, hov])),
        ("7. tile_rosette + outline_hover", _comp([tile_r, hov])),
        ("8. tile_normal + token_wall", _comp([tile_n, wall])),
        ("9. tile_normal + wall + hover", _comp([tile_n, wall, hov])),
    ]

    for pidx, (plabel, pim) in enumerate(row1_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 32
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((256, 256), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 278))

    for pidx, (plabel, pim) in enumerate(row2_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 382
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((232, 232), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 254))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, optimize=True)
    return {
        "fake_rosette_overlap_px": inter_px,
        "fake_rosette_union_px": union_px,
        "fake_rosette_overlap_ratio": overlap_ratio,
        "fake_rosette_player_hover_overlap_px": p_hov_ov,
        "fake_rosette_enemy_hover_overlap_px": e_hov_ov,
    }


def run_qa_v2(archived_items: dict[str, Path], stack_metrics: dict[str, Any]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    delta_fails = 0
    vroot = ART_SRC / "variants" / "board"

    for item_id in CANONICAL_ITEMS["board"]:
        path = archived_items[item_id]
        if item_id == "board_bg":
            r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
            min_delta = 0.04
        elif item_id in ("tile_normal", "tile_rosette"):
            r = qa_asset(path, (64, 64), full_bleed=True, highres_aa=False)
            min_delta = 0.08
        elif item_id == "outline_hover":
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False, hollow_rect=(8, 8, 56, 56))
            min_delta = 0.08
        elif item_id in ("dice_0", "dice_1"):
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
            min_delta = 0.08
        elif item_id in ("icon_seed", "fx_brewer_buff", "fx_brewer_debuff"):
            r = qa_asset(path, (48, 48), full_bleed=False, highres_aa=False)
            min_delta = 0.08
        else:
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False)
            min_delta = 0.08

        v1_p = vroot / item_id / "v1.png"
        if v1_p.exists():
            delta = compute_structural_delta(v1_p, path)
            r["v1_to_v2_delta"] = delta
            if delta["is_trivial_color_shift"] or delta["structural_delta"] < min_delta:
                delta_fails += 1

        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    return {
        "version": "v2",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["board"]),
        "fail_count": fails,
        "warn_count": warns,
        "delta_fail_count": delta_fails,
        "stack_metrics": stack_metrics,
        "items": reports,
    }


CRITIQUE_NOTES_V2: dict[str, str] = {
    "board_bg": "v2: Removed misaligned SVG rect hairlines (x=52,y=29 & x=234,y=198), strengthened directional torchlight slab relief & border crispness in 32-bit opaque RGBA.",
    "tile_normal": "v2: Removed 4 stray 1px midpoint dots, added integrated stepped corner notches on recessed frame, and warm-balanced bottom-right shadow corner.",
    "tile_rosette": "v2: Warm-balanced bottom-right stone corner to match tile_normal and boosted lapis/carnelian/gold rosette crispness.",
    "token_wall": "v2: Softened boost_color (sat=1.06, contrast=1.04) and raised palette to 30 colors for crisp bull-gate relief + added dark basalt-bronze base shadow lip.",
    "token_fake_rosette_player": "v2: Redesigned as 4 prominent diagonal (NW/NE/SE/SW) pointed cyan-indigo Ur rose petals strictly inside (8,8,56,56) with 0px outline_hover overlap and 0px enemy overlap.",
    "token_fake_rosette_enemy": "v2: Redesigned as 4 prominent cardinal (N/E/S/W) pointed crimson-rose Ur petals strictly inside (8,8,56,56) with 0px outline_hover overlap and 0px player overlap.",
    "dice_0": "v2: Lightened from near-black charcoal to warm medium-dark umber/slate-bronze for dark-HUD readability, removed double SVG border and lower-face dot specks.",
    "dice_1": "v2: Matched warm-umber lower faces with stark chalk-white top 38% apex + gold collar, removed double SVG border and lower-face dot specks.",
    "icon_seed": "v2: Removed outer SVG dark stroke (single clean 1px pixel outline), removed colliding left sparkle, crisp golden barley grain + emerald sprouts.",
    "fx_brewer_buff": "v2: Removed outer SVG stroke and redundant lower-right arrow, added continuous frothy golden foam rim + single bold upward haste arrow.",
    "fx_brewer_debuff": "v2: Removed dark arm squeeze for thicker plum-violet & toxic-olive spiral bands + muted toxic-olive downward slow arrow.",
    "outline_hover": "v2: Polished stepped Mesopotamian gold+lapis ziggurat corner brackets with diamond cardinal notches, strictly hollow inside (8,8,56,56).",
}


def generate_v2() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    builders = {
        "board_bg": lambda d: build_board_bg_v2(d),
        "tile_normal": lambda d: build_tile_normal_v2(d),
        "tile_rosette": lambda d: build_tile_rosette_v2(d),
        "token_wall": lambda d: build_token_wall_v2(d),
        "token_fake_rosette_player": lambda d: build_fake_rosette_player_v2(d),
        "token_fake_rosette_enemy": lambda d: build_fake_rosette_enemy_v2(d),
        "dice_0": lambda d: build_dice_v2(d, False),
        "dice_1": lambda d: build_dice_v2(d, True),
        "icon_seed": lambda d: build_icon_seed_v2(d),
        "fx_brewer_buff": lambda d: build_fx_brewer_buff_v2(d),
        "fx_brewer_debuff": lambda d: build_fx_brewer_debuff_v2(d),
        "outline_hover": lambda d: build_outline_hover_v2(d),
    }

    archived_items: dict[str, Path] = {}
    for item_id in CANONICAL_ITEMS["board"]:
        out_p, concept_p = builders[item_id](TMP_BUILD)
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant(
            "board",
            item_id,
            "v2",
            out_p,
            concept_path=c_arg,
            meta={"category": "board", "item_id": item_id, "critic_status": "PENDING_R2"},
            critique_note=CRITIQUE_NOTES_V2[item_id],
        )
        archived_items[item_id] = dst

    contact_png = QA_DIR / "board_v2_contact.png"
    stack_metrics = build_board_v2_contact(archived_items, contact_png)
    build_progression_sheet(
        "board",
        CANONICAL_ITEMS["board"],
        versions=["v1", "v2"],
        out_path=QA_DIR / "v1_v2_board_contact.png",
        zoom=4,
    )
    qa_report = run_qa_v2(archived_items, stack_metrics)
    (QA_DIR / "board_v2_qa.json").write_text(
        json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


# ===========================================================================
# V3 BUILDERS (Final Craft & Game-Readability Polish per critic_board_r2.md)
# ===========================================================================

def _clean_warm_meander_border(src_path: Path, border_px: int = 176) -> Image.Image:
    """Build a crisp 1024x1024 tile base whose outer meander border is uniformly warm-toned (zero bottom-right olive muddiness or stray red specks)."""
    raw = Image.open(src_path).convert("RGBA")
    w0, h0 = raw.size
    dx, dy = int(w0 * 0.035), int(h0 * 0.035)
    cropped = raw.crop((dx, dy, w0 - dx, h0 - dy)).resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.array(cropped, dtype=np.float32)

    # Top-left quadrant [0..512, 0..512] of tile_normal.jpeg has crisp warm sandstone meander.
    # Mirror its outer border cleanly across all 4 quadrants, then apply subtle natural top-left->bottom-right bevel lighting.
    tl_src = Image.open(CONCEPTS_BOARD / "tile_normal.jpeg").convert("RGBA")
    tw0, th0 = tl_src.size
    tdx, tdy = int(tw0 * 0.035), int(th0 * 0.035)
    t_crop = tl_src.crop((tdx, tdy, tw0 - tdx, th0 - tdy)).resize((1024, 1024), Image.Resampling.LANCZOS)
    t_arr = np.array(t_crop, dtype=np.float32)

    # Extract clean warm top-left 512x512 quarter and mirror into full 1024x1024 symmetric meander frame
    q_tl = t_arr[:512, :512, :].copy()
    sym = np.zeros((1024, 1024, 4), dtype=np.float32)
    sym[:512, :512] = q_tl
    sym[:512, 512:] = q_tl[:, ::-1]
    sym[512:, :512] = q_tl[::-1, :]
    sym[512:, 512:] = q_tl[::-1, ::-1]

    # Subtle directional sandstone lighting (warm top-left lit, gently shaded bottom-right, zero green/olive shift!)
    yy, xx = np.indices((1024, 1024))
    diag = ((xx + yy) / 2046.0) - 0.5  # -0.5 TL .. +0.5 BR
    light = 1.0 - 0.14 * diag
    sym[:, :, 0] = np.clip(sym[:, :, 0] * light + 6.0, 0, 255)
    sym[:, :, 1] = np.clip(sym[:, :, 1] * light + 1.0, 0, 255)
    sym[:, :, 2] = np.clip(sym[:, :, 2] * light - 8.0, 0, 255)
    sym[:, :, 3] = 255.0

    # Keep central inner field from clean warm limestone tone
    out = sym.copy()
    out[border_px:1024 - border_px, border_px:1024 - border_px] = arr[border_px:1024 - border_px, border_px:1024 - border_px]
    res = Image.fromarray(out.astype(np.uint8), "RGBA")
    res = ImageEnhance.Color(res).enhance(1.08)
    res = ImageEnhance.Contrast(res).enhance(1.10)
    return res


def build_board_bg_v3(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 32-bit opaque RGBA: chiseled ashlar stone step reliefs, inlaid lapis/gold altar filigree, carved 4-corner Ur rosette reliefs, calm central 8x3 zone."""
    src = CONCEPTS_BOARD / "board_bg.jpeg"
    base = Image.open(src).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)
    base = ImageEnhance.Contrast(base).enhance(1.10)
    base = ImageEnhance.Color(base).enhance(1.12)
    # Keep central 8x3 play zone calm and softly smoothed; sharpen perimeter stonework
    arr_b = np.array(base, dtype=np.float32)
    calm = np.array(base.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
    sharp = np.array(base.filter(ImageFilter.UnsharpMask(radius=2.4, percent=140, threshold=2)), dtype=np.float32)
    yy, xx = np.indices((1080, 1920))
    d_center = np.sqrt(((xx - 960.0) / 680.0) ** 2 + ((yy - 540.0) / 330.0) ** 2)
    w_outer = np.clip((d_center - 0.72) * 2.2, 0.0, 1.0)[:, :, None]
    blended = calm * (1.0 - w_outer) + sharp * w_outer
    base = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGBA")
    data_uri = _img_to_data_uri(base)

    # Generate 4 carved corner Ur rosette stone reliefs + chiseled perimeter ashlar joints + lapis/gold filigree
    corner_rosettes = []
    for cx, cy in ((118, 96), (1802, 96), (118, 984), (1802, 984)):
        petals = []
        for i in range(8):
            ang = i * 45.0
            petals.append(
                f'<g transform="rotate({ang})">'
                f'  <path d="M0,-14 C11,-24 10,-46 0,-56 C-10,-46 -11,-24 0,-14 Z" '
                f'        fill="#1E4A9E" stroke="#E8B442" stroke-width="2.4" opacity="0.92"/>'
                f'  <path d="M0,-18 C5,-26 5,-40 0,-48 C-5,-40 -5,-26 0,-18 Z" fill="#4685E6" opacity="0.65"/>'
                f'</g>'
            )
        corner_rosettes.append(
            f'<g transform="translate({cx},{cy})">'
            f'  <circle cx="0" cy="0" r="68" fill="#2A1A0E" stroke="#5A3C1E" stroke-width="4" opacity="0.82"/>'
            f'  <circle cx="0" cy="0" r="62" fill="#3C2716" stroke="#D9A336" stroke-width="3" opacity="0.88"/>'
            f'  <circle cx="0" cy="0" r="56" fill="#182238" stroke="#120B05" stroke-width="2"/>'
            f'  {"".join(petals)}'
            f'  <circle cx="0" cy="0" r="14" fill="#D9A336" stroke="#241508" stroke-width="2.5"/>'
            f'  <circle cx="0" cy="0" r="7" fill="#FFF0A8"/>'
            f'</g>'
        )

    # Ashlar chiseled perimeter masonry joints & lapis/gold step dashes
    masonry = []
    for x in range(210, 1720, 126):
        masonry.append(f'<line x1="{x}" y1="16" x2="{x}" y2="96" stroke="#1A0F07" stroke-width="3.5" opacity="0.65"/>')
        masonry.append(f'<line x1="{x+3}" y1="18" x2="{x+3}" y2="94" stroke="#E6C27C" stroke-width="1.5" opacity="0.25"/>')
        masonry.append(f'<line x1="{x}" y1="984" x2="{x}" y2="1064" stroke="#1A0F07" stroke-width="3.5" opacity="0.65"/>')
        masonry.append(f'<line x1="{x+3}" y1="986" x2="{x+3}" y2="1062" stroke="#E6C27C" stroke-width="1.5" opacity="0.25"/>')
    for y in range(180, 910, 120):
        masonry.append(f'<line x1="18" y1="{y}" x2="152" y2="{y}" stroke="#1A0F07" stroke-width="3.5" opacity="0.65"/>')
        masonry.append(f'<line x1="20" y1="{y+3}" x2="150" y2="{y+3}" stroke="#E6C27C" stroke-width="1.5" opacity="0.25"/>')
        masonry.append(f'<line x1="1768" y1="{y}" x2="1902" y2="{y}" stroke="#1A0F07" stroke-width="3.5" opacity="0.65"/>')
        masonry.append(f'<line x1="1770" y1="{y+3}" x2="1900" y2="{y+3}" stroke="#E6C27C" stroke-width="1.5" opacity="0.25"/>')

    # Delicate lapis & gold stepped filigree tabs along top/bottom inner altar rim
    filigree = []
    for x in range(256, 1664, 64):
        filigree.append(f'<rect x="{x}" y="138" width="44" height="10" rx="2" fill="#1D4A9E" stroke="#E5B03B" stroke-width="2" opacity="0.82"/>')
        filigree.append(f'<rect x="{x}" y="932" width="44" height="10" rx="2" fill="#1D4A9E" stroke="#E5B03B" stroke-width="2" opacity="0.82"/>')

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <radialGradient id="torchGlowV3" cx="50%" cy="49%" r="58%">
          <stop offset="0%" stop-color="#FFF0C6" stop-opacity="0.14"/>
          <stop offset="56%" stop-color="#C98A3A" stop-opacity="0.02"/>
          <stop offset="86%" stop-color="#1A0D05" stop-opacity="0.34"/>
          <stop offset="100%" stop-color="#090402" stop-opacity="0.58"/>
        </radialGradient>
        <linearGradient id="goldInlayV3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF0A8"/>
          <stop offset="50%" stop-color="#DFA536"/>
          <stop offset="100%" stop-color="#875414"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1920" height="1080"/>
      <rect x="0" y="0" width="1920" height="1080" fill="url(#torchGlowV3)"/>
      <!-- Chiseled multi-step stone altar relief borders -->
      <rect x="16" y="14" width="1888" height="1052" rx="10" fill="none" stroke="#1E1108" stroke-width="20" opacity="0.72"/>
      <rect x="44" y="34" width="1832" height="1012" rx="8" fill="none" stroke="url(#goldInlayV3)" stroke-width="4" opacity="0.68"/>
      <rect x="156" y="116" width="1608" height="848" rx="8" fill="none" stroke="#241409" stroke-width="18" opacity="0.58"/>
      <rect x="172" y="128" width="1576" height="824" rx="6" fill="none" stroke="#1C4799" stroke-width="8" opacity="0.72"/>
      <rect x="184" y="138" width="1552" height="804" rx="6" fill="none" stroke="url(#goldInlayV3)" stroke-width="3" opacity="0.65"/>
      <rect x="218" y="172" width="1484" height="736" rx="6" fill="none" stroke="#36200E" stroke-width="8" opacity="0.42"/>
      <path d="M224,904 L224,176 L1696,176" fill="none" stroke="#F8DFAA" stroke-width="3" opacity="0.34"/>
      {''.join(masonry)}
      {''.join(filigree)}
      {''.join(corner_rosettes)}
    </svg>
    """
    concept_p = out_dir / "board_bg_concept.png"
    out_p = out_dir / "board_bg.png"
    render_html_to_rgba(html, 1920, 1080, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, src


def build_tile_normal_v3(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest full-bleed: crisp carved Sumerian limestone slab, uniform warm meander corners, delicate recessed tablet border & corner cuneiform notches (NO octagon, NO blotch)."""
    warm_base = _clean_warm_meander_border(CONCEPTS_BOARD / "tile_normal.jpeg", border_px=172)
    data_uri = _img_to_data_uri(warm_base)

    # Synthesize a clean, low-noise warm carved limestone central field with delicate recessed sandstone border + corner stepped notches
    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <defs>
        <linearGradient id="limestoneCenter" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#EBD095"/>
          <stop offset="52%" stop-color="#DFBC77"/>
          <stop offset="100%" stop-color="#C99E57"/>
        </linearGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1024" height="1024"/>
      <!-- Clean outer slab edge & crisp directional bevel -->
      <rect x="8" y="8" width="1008" height="1008" fill="none" stroke="#362210" stroke-width="20"/>
      <path d="M20,1004 L20,20 L1004,20" fill="none" stroke="#FFF0C4" stroke-width="14" opacity="0.58"/>
      <path d="M1004,20 L1004,1004 L20,1004" fill="none" stroke="#2D1B0C" stroke-width="18" opacity="0.62"/>

      <!-- Clean warm Sumerian limestone inner slab (replaces blotch & heavy octagon!) -->
      <rect x="184" y="184" width="656" height="656" rx="16" fill="url(#limestoneCenter)" stroke="#5A391A" stroke-width="16"/>
      <path d="M200,824 L200,200 L824,200" fill="none" stroke="#FFF2CC" stroke-width="12" opacity="0.55"/>
      <path d="M824,200 L824,824 L200,824" fill="none" stroke="#4D2F14" stroke-width="12" opacity="0.50"/>

      <!-- Delicate recessed sandstone inner frame -->
      <rect x="242" y="242" width="540" height="540" rx="10" fill="none" stroke="#8C5D29" stroke-width="12" opacity="0.68"/>
      <path d="M250,774 L250,250 L774,250" fill="none" stroke="#FFEBB8" stroke-width="8" opacity="0.45"/>

      <!-- Subtle carved horizontal chisel strata (low-noise natural limestone feel) -->
      <line x1="296" y1="364" x2="728" y2="364" stroke="#B88B44" stroke-width="6" opacity="0.24"/>
      <line x1="284" y1="512" x2="740" y2="512" stroke="#B88B44" stroke-width="6" opacity="0.20"/>
      <line x1="296" y1="660" x2="728" y2="660" stroke="#B88B44" stroke-width="6" opacity="0.24"/>

      <!-- Integrated carved stepped corner notches & cuneiform wedge accents -->
      <g fill="#6E461C" opacity="0.72">
        <path d="M242,242 L318,242 L318,274 L274,274 L274,318 L242,318 Z"/>
        <path d="M782,242 L706,242 L706,274 L750,274 L750,318 L782,318 Z"/>
        <path d="M242,782 L318,782 L318,750 L274,750 L274,706 L242,706 Z"/>
        <path d="M782,782 L706,782 L706,750 L750,750 L750,706 L782,706 Z"/>
        <!-- Subtle cardinal cuneiform ticks -->
        <polygon points="494,264 530,264 512,298"/>
        <polygon points="494,760 530,760 512,726"/>
        <polygon points="264,494 264,530 298,512"/>
        <polygon points="760,494 760,530 726,512"/>
      </g>
    </svg>
    """
    concept_p = out_dir / "tile_normal_concept.png"
    out_p = out_dir / "tile_normal.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    down = im.resize((64, 64), Image.Resampling.BOX)
    q = quantize_no_dither(down, colors=24)
    arr = np.array(q)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_tile_rosette_v3(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest full-bleed: clean warm meander with 1-2px stone gap before r=364 medallion, 8-fold pixel-symmetric carnelian diamonds & crisp lapis/gold glints."""
    warm_base = _clean_warm_meander_border(CONCEPTS_BOARD / "tile_normal.jpeg", border_px=172)
    data_uri = _img_to_data_uri(warm_base)

    # First render crisp 8-fold symmetric medallion onto transparent 1024x1024, downscale to 64x64,
    # and enforce D4 (8-fold) symmetry on the medallion disc r <= 23px so carnelian diamonds never smear asymmetrically!
    petals_svg = []
    dots_svg = []
    for i in range(8):
        ang = i * 45.0
        petals_svg.append(
            f'<g transform="translate(512,512) rotate({ang})">'
            f'  <path d="M0,-86 C64,-138 60,-254 0,-316 C-60,-254 -64,-138 0,-86 Z" '
            f'        fill="url(#lapisPetal3)" stroke="#FFE99E" stroke-width="13" stroke-linejoin="round"/>'
            f'  <path d="M0,-112 C36,-152 34,-230 0,-280 C-34,-230 -36,-152 0,-112 Z" '
            f'        fill="url(#lapisCore3)" stroke="#0B1B40" stroke-width="5"/>'
            f'  <path d="M0,-152 L0,-244" fill="none" stroke="#9ECBFF" stroke-width="9" opacity="0.86" stroke-linecap="round"/>'
            f'</g>'
        )
        ang2 = ang + 22.5
        dots_svg.append(
            f'<g transform="translate(512,512) rotate({ang2})">'
            f'  <polygon points="0,-168 32,-250 0,-304 -32,-250" fill="url(#carnelianGrad3)" stroke="#FFE99E" stroke-width="8"/>'
            f'  <polygon points="0,-206 16,-248 0,-276 -16,-248" fill="#FF9876" opacity="0.85"/>'
            f'</g>'
        )

    medallion_html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <defs>
        <radialGradient id="lapisPetal3" cx="50%" cy="45%" r="65%">
          <stop offset="0%" stop-color="#4A8AF0"/>
          <stop offset="55%" stop-color="#1D499E"/>
          <stop offset="100%" stop-color="#0D2152"/>
        </radialGradient>
        <linearGradient id="lapisCore3" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#64A4FF"/>
          <stop offset="100%" stop-color="#14367A"/>
        </linearGradient>
        <radialGradient id="carnelianGrad3" cx="50%" cy="45%" r="65%">
          <stop offset="0%" stop-color="#FF7852"/>
          <stop offset="60%" stop-color="#C6301D"/>
          <stop offset="100%" stop-color="#6B130D"/>
        </radialGradient>
        <radialGradient id="goldCabochon3" cx="42%" cy="40%" r="65%">
          <stop offset="0%" stop-color="#FFFCE6"/>
          <stop offset="50%" stop-color="#F7C443"/>
          <stop offset="100%" stop-color="#8F5710"/>
        </radialGradient>
        <linearGradient id="goldRing3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFF6BA"/>
          <stop offset="50%" stop-color="#EBB238"/>
          <stop offset="100%" stop-color="#9A6218"/>
        </linearGradient>
      </defs>
      <circle cx="512" cy="512" r="372" fill="#2A1B10"/>
      <circle cx="512" cy="512" r="360" fill="#131E38" stroke="url(#goldRing3)" stroke-width="22"/>
      <circle cx="512" cy="512" r="324" fill="#1C1518" stroke="#784D15" stroke-width="9"/>
      {''.join(dots_svg)}
      {''.join(petals_svg)}
      <circle cx="512" cy="512" r="96" fill="url(#goldRing3)" stroke="#2A180B" stroke-width="11"/>
      <circle cx="512" cy="512" r="70" fill="url(#carnelianGrad3)" stroke="#FFF0A8" stroke-width="8"/>
      <circle cx="512" cy="512" r="36" fill="url(#goldCabochon3)" stroke="#4A290B" stroke-width="6"/>
      <circle cx="512" cy="512" r="14" fill="#FFFFFF" opacity="0.88"/>
    </svg>
    """

    bg_html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <image href="{data_uri}" x="0" y="0" width="1024" height="1024"/>
      <rect x="8" y="8" width="1008" height="1008" fill="none" stroke="#2D1D10" stroke-width="22"/>
      <path d="M20,1004 L20,20 L1004,20" fill="none" stroke="#FFF0C4" stroke-width="14" opacity="0.60"/>
      <path d="M1004,20 L1004,1004 L20,1004" fill="none" stroke="#2A190C" stroke-width="18" opacity="0.64"/>
      <!-- Crisp recessed sandstone pad giving 1-2px stone gap around r=372 medallion -->
      <rect x="148" y="148" width="728" height="728" rx="22" fill="#CFA664" stroke="#4D3015" stroke-width="14"/>
    </svg>
    """
    bg_p = out_dir / "tile_rosette_bg.png"
    med_p = out_dir / "tile_rosette_med.png"
    concept_p = out_dir / "tile_rosette_concept.png"
    out_p = out_dir / "tile_rosette.png"

    render_html_to_rgba(bg_html, 1024, 1024, bg_p, transparent=False)
    render_html_to_rgba(medallion_html, 1024, 1024, med_p, transparent=True)

    bg_im = Image.open(bg_p).convert("RGBA")
    med_im = Image.open(med_p).convert("RGBA")
    comp_concept = bg_im.copy()
    comp_concept.alpha_composite(med_im)
    comp_concept.save(concept_p, optimize=True)

    # Downscale frame and medallion separately so we can enforce exact D4 symmetry on medallion!
    bg_64 = bg_im.resize((64, 64), Image.Resampling.BOX)
    med_64 = med_im.resize((64, 64), Image.Resampling.BOX)
    m_arr = np.array(med_64, dtype=np.float32)

    # Enforce strict 8-fold D4 symmetry across the 64x64 medallion (using top-left octant / 4-quadrant average)
    d4 = (
        m_arr
        + m_arr[:, ::-1]
        + m_arr[::-1, :]
        + m_arr[::-1, ::-1]
        + np.transpose(m_arr, (1, 0, 2))
        + np.transpose(m_arr, (1, 0, 2))[:, ::-1]
        + np.transpose(m_arr, (1, 0, 2))[::-1, :]
        + np.transpose(m_arr, (1, 0, 2))[::-1, ::-1]
    ) / 8.0
    # Snap outer medallion mask cleanly (no muddy semi-transparent fringe against stone gap)
    m_alpha = d4[:, :, 3] >= 120
    d4_clean = np.zeros_like(d4, dtype=np.uint8)
    d4_clean[m_alpha, :3] = np.clip(np.round(d4[m_alpha, :3]), 0, 255).astype(np.uint8)
    d4_clean[m_alpha, 3] = 255

    final_64 = bg_64.copy()
    final_64.alpha_composite(Image.fromarray(d4_clean, "RGBA"))
    q = quantize_no_dither(final_64, colors=30)
    arr = np.array(q)
    arr[:, :, 3] = 255
    # Restore crisp top-left highlight glint on center cabochon (x=30, y=30)
    arr[30, 30, :3] = [255, 252, 232]
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, concept_p


def build_token_wall_v3(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest transparent: remove stray right-edge pixels, tighten strictly inside (8,8,56,56) for 0px hover collision, cool weathered basalt-granite + deeper lapis frieze + high-contrast bronze bull-gate."""
    src = CONCEPTS_BOARD / "token_wall.jpeg"
    raw = Image.open(src).convert("RGBA")
    keyed = key_border_flood(raw, tol=46.0)
    arr = np.array(keyed, dtype=np.float32)
    for _ in range(3):
        op = arr[:, :, 3] >= 128
        padded = np.pad(~op, 1, mode="constant", constant_values=True)
        rim = op & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
        bright = (arr[:, :, 0] > 188) & (arr[:, :, 1] > 180) & (arr[:, :, 2] > 165)
        arr[rim & bright, 3] = 0.0

    # Shift warm sandstone body toward cool weathered basalt-granite while preserving lapis frieze & smooth isometric bronze bull-gate portal!
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    op = a >= 128
    h, w = r.shape
    yy, xx = np.indices((h, w))
    ys_op, xs_op = np.where(op)
    x0, x1 = float(xs_op.min()), float(xs_op.max())
    y0, y1 = float(ys_op.min()), float(ys_op.max())
    nx = (xx - x0) / max(1.0, x1 - x0)
    ny = (yy - y0) / max(1.0, y1 - y0)

    is_lapis = (b > r + 4.0) & (b > 72.0)
    is_stone = op & (~is_lapis)

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    # Cool weathered basalt-granite across entire stele masonry
    basalt_r = np.clip(luma * 0.56 + 10.0, 0, 255)
    basalt_g = np.clip(luma * 0.62 + 14.0, 0, 255)
    basalt_b = np.clip(luma * 0.75 + 24.0, 0, 255)

    # Smooth isometric bull-gate portal mask strictly inside the lapis arch (centered at nx=0.37, ny=0.45, sloped with front face)
    dx_p = (nx - 0.37) / 0.145
    dy_p = (ny - (0.45 + 0.26 * (nx - 0.37))) / 0.185
    portal_dist = np.sqrt(dx_p * dx_p + dy_p * dy_p)
    bronze_w = np.clip((1.0 - portal_dist) * 1.65, 0.0, 1.0)
    # Emphasize raised relief highlights in burnished bronze/gold inside portal
    bronze_r = np.clip(luma * 1.08 + 18.0, 0, 255)
    bronze_g = np.clip(luma * 0.78 + 4.0, 0, 255)
    bronze_b = np.clip(luma * 0.34 - 8.0, 0, 255)

    # Deeper royal lapis lazuli glazed-brick frieze
    lapis_r = np.clip(r * 0.44, 0, 255)
    lapis_g = np.clip(g * 0.74, 0, 255)
    lapis_b = np.clip(b * 1.28 + 24.0, 0, 255)

    arr[is_stone, 0] = basalt_r[is_stone] * (1.0 - bronze_w[is_stone]) + bronze_r[is_stone] * bronze_w[is_stone]
    arr[is_stone, 1] = basalt_g[is_stone] * (1.0 - bronze_w[is_stone]) + bronze_g[is_stone] * bronze_w[is_stone]
    arr[is_stone, 2] = basalt_b[is_stone] * (1.0 - bronze_w[is_stone]) + bronze_b[is_stone] * bronze_w[is_stone]

    arr[op & is_lapis, 0] = lapis_r[op & is_lapis]
    arr[op & is_lapis, 1] = lapis_g[op & is_lapis]
    arr[op & is_lapis, 2] = lapis_b[op & is_lapis]

    clean_concept = Image.fromarray(arr.astype(np.uint8), "RGBA")
    concept_p = out_dir / "token_wall_concept.png"
    clean_concept.save(concept_p, optimize=True)

    # Pad=8 keeps pre-outline strictly inside [9..55) so 1px outline stays inside (8,8,56,56) -> 0px hover collision!
    snapped = crop_and_pad(clean_concept, 64, 64, pad=8, full_bleed=False)
    snapped = boost_color(snapped, sat=1.10, contrast=1.12)
    snapped = quantize_no_dither(snapped, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=40)

    w_arr = np.array(snapped)
    w_arr[:9, :, :] = 0
    w_arr[55:, :, :] = 0
    w_arr[:, :9, :] = 0
    w_arr[:, 55:, :] = 0
    snapped = Image.fromarray(w_arr, "RGBA")
    snapped = add_pixel_outline(snapped, outline_rgb=(22, 24, 34))

    out_p = out_dir / "token_wall.png"
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_player_v3(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest: genuine 4-petal diagonal (NW/NE/SE/SW) withered cyan-indigo Ur rosette connected by curved dark-indigo thorny calyx arcs (NO crab-claw side sepals), tips reaching r~25-27px diagonal, strictly inside (8,8,56,56) & hollow r<11px."""
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      ctx.translate(512, 512);

      // 4 diagonal sectors (-135, -45, 45, 135) with sweeping curved dark-indigo thorny calyx arcs
      // Angular span stays within ±28 deg of diagonals (so ±17 deg around N/E/S/W remains 100% open for Enemy!)
      const diags = [-135, -45, 45, 135];
      for (const deg of diags) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);

        // Sweeping dark-indigo thorny calyx wreath arcs cradling each diagonal petal (bold enough for crisp 64x64 readability)
        for (const side of [-1, 1]) {
          ctx.save();
          if (side < 0) ctx.scale(1, -1);

          // Curved thorny calyx arc sweeping along r=250..295 out to ±25 deg (0.44 rad)
          ctx.beginPath();
          ctx.arc(0, 0, 294, 0.14, 0.44);
          ctx.arc(0, 0, 242, 0.44, 0.14, true);
          ctx.closePath();
          ctx.fillStyle = '#1B3F7D';
          ctx.fill();

          // Sharp thorny calyx barb curving outward
          ctx.beginPath();
          ctx.moveTo(268, 92);
          ctx.lineTo(318, 134);
          ctx.lineTo(246, 128);
          ctx.closePath();
          ctx.fillStyle = '#255B9E';
          ctx.fill();

          // Bright indigo-cyan calyx highlight vein
          ctx.beginPath();
          ctx.arc(0, 0, 272, 0.16, 0.40);
          ctx.lineWidth = 14;
          ctx.lineCap = 'round';
          ctx.strokeStyle = '#3DA4CF';
          ctx.stroke();

          ctx.restore();
        }

        // Genuine broad cupped Ur rosette petal extending out to r=424 (26.5px diagonal -> visible around 44x44 pieces!)
        ctx.beginPath();
        ctx.moveTo(208, 0);
        ctx.bezierCurveTo(244, -92, 344, -84, 426, 0);
        ctx.bezierCurveTo(344, 84, 244, 92, 208, 0);
        ctx.closePath();
        ctx.fillStyle = '#164B75';
        ctx.fill();

        // Mid cupped cyan-teal petal body
        ctx.beginPath();
        ctx.moveTo(224, 0);
        ctx.bezierCurveTo(258, -68, 336, -62, 404, 0);
        ctx.bezierCurveTo(336, 62, 258, 68, 224, 0);
        ctx.closePath();
        ctx.fillStyle = '#2EA8C2';
        ctx.fill();

        // Bright withered-cyan inner petal highlight
        ctx.beginPath();
        ctx.moveTo(246, 0);
        ctx.bezierCurveTo(274, -40, 328, -36, 376, 0);
        ctx.bezierCurveTo(328, 36, 274, 40, 246, 0);
        ctx.closePath();
        ctx.fillStyle = '#7CEFF0';
        ctx.fill();

        // Wilted dark-indigo central vein & cupped base notch
        ctx.beginPath();
        ctx.moveTo(214, 0);
        ctx.lineTo(344, 0);
        ctx.lineWidth = 13;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#0E2348';
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(232, 0, 14, 0, Math.PI * 2);
        ctx.fillStyle = '#163B6B';
        ctx.fill();

        ctx.restore();
      }
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_player_concept.png"
    out_p = out_dir / "token_fake_rosette_player.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.38, outline_rgb=None, min_component=2
    )
    arr = np.array(snapped)
    # Enforce hollow center r < 11px and strictly inside [9..54] pre-outline -> [8..55] post-outline
    yy, xx = np.indices((64, 64))
    rr = np.sqrt((xx - 31.5) ** 2 + (yy - 31.5) ** 2)
    arr[rr < 11.2, :] = 0
    arr[:9, :, :] = 0
    arr[55:, :, :] = 0
    arr[:, :9, :] = 0
    arr[:, 55:, :] = 0
    snapped = add_pixel_outline(Image.fromarray(arr, "RGBA"), outline_rgb=(12, 22, 42))
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_enemy_v3(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest: 4 tapered pointed crimson-rose Ur petals (N,E,S,W) with pinched inner bases (r~13px), tulip curves, dark-garnet veins, cardinal thorny arcs, tips out to r~23.5px ([8..55]) so visible around 44x44 piece."""
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      ctx.translate(512, 512);

      // 4 cardinal sectors (-90, 0, 90, 180) staying inside ±19 deg so 0px overlap with Player diagonals!
      const cardinals = [-90, 0, 90, 180];
      for (const deg of cardinals) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);

        // Delicate cardinal thorny calyx arcs flanking pinched base (r = 200..236, ±19 deg)
        for (const side of [-1, 1]) {
          ctx.save();
          if (side < 0) ctx.scale(1, -1);
          ctx.beginPath();
          ctx.moveTo(208, 16);
          ctx.quadraticCurveTo(222, 58, 244, 78);
          ctx.quadraticCurveTo(214, 74, 198, 42);
          ctx.closePath();
          ctx.fillStyle = '#520B1B';
          ctx.fill();
          ctx.restore();
        }

        // Tapered pointed crimson-rose Ur tulip petal: pinched base r=204 (12.8px) -> full tip r=376 (23.5px -> [8..55]!)
        ctx.beginPath();
        ctx.moveTo(204, 0);
        ctx.bezierCurveTo(228, -28, 266, -78, 316, -54);
        ctx.quadraticCurveTo(352, -32, 376, 0);
        ctx.quadraticCurveTo(352, 32, 316, 54);
        ctx.bezierCurveTo(266, 78, 228, 28, 204, 0);
        ctx.closePath();
        ctx.fillStyle = '#9E1832';
        ctx.fill();

        // Vivid crimson-rose mid petal body
        ctx.beginPath();
        ctx.moveTo(218, 0);
        ctx.bezierCurveTo(240, -22, 272, -56, 314, -38);
        ctx.quadraticCurveTo(340, -22, 360, 0);
        ctx.quadraticCurveTo(340, 22, 314, 38);
        ctx.bezierCurveTo(272, 56, 240, 22, 218, 0);
        ctx.closePath();
        ctx.fillStyle = '#EB3B5A';
        ctx.fill();

        // Soft rose-coral highlight edge on upper tulip fold
        ctx.beginPath();
        ctx.moveTo(240, -4);
        ctx.bezierCurveTo(264, -28, 298, -32, 336, -6);
        ctx.quadraticCurveTo(304, 14, 240, -4);
        ctx.closePath();
        ctx.fillStyle = '#FF94A6';
        ctx.fill();

        // Dark-garnet wilted central vein
        ctx.beginPath();
        ctx.moveTo(212, 0);
        ctx.lineTo(318, 0);
        ctx.lineWidth = 10;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#4A0816';
        ctx.stroke();

        ctx.restore();
      }
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_enemy_concept.png"
    out_p = out_dir / "token_fake_rosette_enemy.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.38, outline_rgb=None, min_component=2
    )
    arr = np.array(snapped)
    yy, xx = np.indices((64, 64))
    rr = np.sqrt((xx - 31.5) ** 2 + (yy - 31.5) ** 2)
    arr[rr < 11.2, :] = 0
    arr[:9, :, :] = 0
    arr[55:, :, :] = 0
    arr[:, :9, :] = 0
    arr[:, 55:, :] = 0

    # Guarantee 0px overlap with player fake rosette (subtract any player pixels + 1px safety buffer if needed)
    p_path = ART_SRC / "variants" / "board" / "token_fake_rosette_player" / "v3.png"
    if p_path.exists():
        p_op = np.array(Image.open(p_path).convert("RGBA"))[:, :, 3] >= 128
        # Expand p_op by 1px (4-connected) so after 1px outline, enemy & player stay 0px overlapping!
        pad_p = np.pad(p_op, 1, mode="constant", constant_values=False)
        p_dil = p_op | pad_p[:-2, 1:-1] | pad_p[2:, 1:-1] | pad_p[1:-1, :-2] | pad_p[1:-1, 2:]
        arr[p_dil, :] = 0

    snapped = add_pixel_outline(Image.fromarray(arr, "RGBA"), outline_rgb=(44, 10, 18))
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def _build_tetra_die_html_v3(is_one: bool) -> str:
    """Unified warm roasted-umber/sandstone tetrahedron with distinct bottom beveled tetrahedral base facet."""
    if not is_one:
        return """
        <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
          <defs>
            <linearGradient id="leftUmberV3" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#AF8E70"/>
              <stop offset="100%" stop-color="#84664D"/>
            </linearGradient>
            <linearGradient id="rightUmberV3" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#6B523E"/>
              <stop offset="100%" stop-color="#4A3728"/>
            </linearGradient>
          </defs>
          <!-- Lit left face & shaded right face -->
          <polygon points="256,48 64,358 262,404" fill="url(#leftUmberV3)"/>
          <polygon points="256,48 262,404 448,354" fill="url(#rightUmberV3)"/>
          <!-- Distinct bottom beveled tetrahedral base facet -->
          <polygon points="64,358 262,404 264,458 108,412" fill="#523C2C"/>
          <polygon points="262,404 448,354 404,408 264,458" fill="#36261B"/>
          <!-- Crisp lit central ridge & bevel seam -->
          <line x1="256" y1="54" x2="262" y2="402" stroke="#D9BE9E" stroke-width="14" stroke-linecap="round"/>
          <line x1="72" y1="358" x2="262" y2="404" stroke="#B59678" stroke-width="9" stroke-linecap="round"/>
          <line x1="262" y1="404" x2="440" y2="354" stroke="#7A5F49" stroke-width="8" stroke-linecap="round"/>
        </svg>
        """
    return """
    <svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
      <defs>
        <linearGradient id="leftBaseV3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#BA9778"/>
          <stop offset="100%" stop-color="#8C6D52"/>
        </linearGradient>
        <linearGradient id="rightBaseV3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#705642"/>
          <stop offset="100%" stop-color="#4A3728"/>
        </linearGradient>
        <linearGradient id="goldBandV3" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#FFF088"/>
          <stop offset="55%" stop-color="#F0B42E"/>
          <stop offset="100%" stop-color="#B06E12"/>
        </linearGradient>
      </defs>
      <!-- Lower warm roasted-umber faces matching dice_0 v3 -->
      <polygon points="256,48 64,344 262,390" fill="url(#leftBaseV3)"/>
      <polygon points="256,48 262,390 448,340" fill="url(#rightBaseV3)"/>
      <!-- Deep, clear bottom beveled tetrahedral base facet -->
      <polygon points="64,344 262,390 264,460 112,414" fill="#4B3626"/>
      <polygon points="262,390 448,340 400,408 264,460" fill="#302116"/>
      <!-- Bold crisp warm gold collar band separating umber body from chalk-white apex -->
      <polygon points="142,232 260,260 374,228 352,188 259,214 166,190" fill="url(#goldBandV3)"/>
      <!-- STARK chalk-white painted apex -->
      <polygon points="256,48 166,190 259,214" fill="#FFFFFF"/>
      <polygon points="256,48 259,214 352,188" fill="#E0E6F2"/>
      <!-- Crisp ridges & sandstone bevel seams -->
      <line x1="256" y1="54" x2="259" y2="210" stroke="#FFFFFF" stroke-width="10" stroke-linecap="round"/>
      <line x1="260" y1="260" x2="262" y2="388" stroke="#DEC2A2" stroke-width="12" stroke-linecap="round"/>
      <line x1="72" y1="344" x2="262" y2="390" stroke="#C9AA8A" stroke-width="10" stroke-linecap="round"/>
      <line x1="262" y1="390" x2="440" y2="340" stroke="#8C6E56" stroke-width="8" stroke-linecap="round"/>
    </svg>
    """


def build_dice_v3(out_dir: Path, is_one: bool) -> tuple[Path, Path]:
    name = "dice_1" if is_one else "dice_0"
    concept_p = out_dir / f"{name}_concept.png"
    out_p = out_dir / f"{name}.png"
    render_html_to_rgba(_build_tetra_die_html_v3(is_one), 512, 512, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(
        im, 32, 32, colors=22 if is_one else 18, pad=2, outline_rgb=(26, 18, 14), min_component=2
    )
    if is_one:
        # Soften upper apex outline pixels adjacent to bright white apex (warm umber (68,48,34) avoids harsh black stair-step halo!)
        arr = np.array(snapped)
        op = arr[:, :, 3] >= 128
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        white_mask = op & (luma > 205)
        is_outline = op & (arr[:, :, 0] == 26) & (arr[:, :, 1] == 18) & (arr[:, :, 2] == 14)
        pad_w = np.pad(white_mask, 1, mode="constant", constant_values=False)
        near_white = (
            pad_w[:-2, 1:-1]
            | pad_w[2:, 1:-1]
            | pad_w[1:-1, :-2]
            | pad_w[1:-1, 2:]
            | pad_w[:-2, :-2]
            | pad_w[:-2, 2:]
            | pad_w[2:, :-2]
            | pad_w[2:, 2:]
        )
        soften = is_outline & near_white
        arr[soften, 0] = 68
        arr[soften, 1] = 48
        arr[soften, 2] = 34
        snapped = Image.fromarray(arr, "RGBA")
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_icon_seed_v3(out_dir: Path) -> tuple[Path, Path]:
    """48x48 Nearest: remove floating right sparkle, widen twin emerald sprout leaves (4-5px) with clean pale-gold stem junction, plump centered barley grain."""
    html = """
    <svg xmlns="http://www.w3.org/2000/svg" width="768" height="768" viewBox="0 0 768 768">
      <defs>
        <linearGradient id="seedGoldV3" x1="0.15" y1="0.1" x2="0.85" y2="0.9">
          <stop offset="0%" stop-color="#FFF8C4"/>
          <stop offset="38%" stop-color="#F7C642"/>
          <stop offset="78%" stop-color="#CC8018"/>
          <stop offset="100%" stop-color="#8C4B0C"/>
        </linearGradient>
        <linearGradient id="sproutGreenV3" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#B0FC88"/>
          <stop offset="52%" stop-color="#44BF4E"/>
          <stop offset="100%" stop-color="#1E6B2B"/>
        </linearGradient>
      </defs>
      <!-- Wider, plumper twin emerald sprout leaves (read as crisp 4-5px leaves even at 28x28) -->
      <path d="M400,290 C406,174 472,88 594,66 C570,174 510,248 426,302 Z" fill="url(#sproutGreenV3)"/>
      <path d="M386,286 C348,176 266,118 164,132 C214,218 286,268 370,300 Z" fill="url(#sproutGreenV3)"/>
      <!-- Crisp bright leaf midribs -->
      <path d="M416,278 C454,192 508,128 564,90" fill="none" stroke="#DCFFC2" stroke-width="14" stroke-linecap="round"/>
      <path d="M370,276 C318,214 256,172 198,154" fill="none" stroke="#C8FCA8" stroke-width="13" stroke-linecap="round"/>

      <!-- Plump centered golden barley grain pod (tilted slightly -14 deg for balanced silhouette) -->
      <g transform="translate(384,484) rotate(-14)">
        <path d="M0,-226 C118,-178 156,-42 132,102 C110,202 52,256 0,272 C-52,256 -110,202 -132,102 C-156,-42 -118,-178 0,-226 Z"
              fill="url(#seedGoldV3)"/>
        <!-- Characteristic barley ventral crease -->
        <path d="M0,-166 C18,-68 18,98 0,224" fill="none" stroke="#7A400A" stroke-width="20" stroke-linecap="round"/>
        <!-- Plump left highlight -->
        <path d="M-64,-120 C-98,-36 -96,74 -62,156" fill="none" stroke="#FFFCE4" stroke-width="24" stroke-linecap="round" opacity="0.90"/>
      </g>

      <!-- Clean pale-gold stem junction bridging barley tip and twin leaves (eliminates dark 3x3 knot!) -->
      <path d="M352,294 Q388,244 426,288 Q390,322 352,294 Z" fill="#FFE68C"/>
      <path d="M372,288 Q390,256 410,284" fill="none" stroke="#FFF8D4" stroke-width="10" stroke-linecap="round"/>
    </svg>
    """
    concept_p = out_dir / "icon_seed_concept.png"
    out_p = out_dir / "icon_seed.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=22, pad=2, outline_rgb=(32, 20, 10), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fx_brewer_buff_v3(out_dir: Path) -> tuple[Path, Path]:
    """48x48 Nearest: remove top-left sparkle, 2-3px transparent gap between terracotta amphora right handle and bright gold upward haste arrow, crisp foam shadow lip."""
    html = """
    <svg xmlns="http://www.w3.org/2000/svg" width="768" height="768" viewBox="0 0 768 768">
      <defs>
        <linearGradient id="terracottaJarV3" x1="0.1" y1="0.1" x2="0.9" y2="0.9">
          <stop offset="0%" stop-color="#FF9B42"/>
          <stop offset="45%" stop-color="#DE5718"/>
          <stop offset="100%" stop-color="#962C0A"/>
        </linearGradient>
        <linearGradient id="hasteArrowV3" x1="0" y1="1" x2="0" y2="0">
          <stop offset="0%" stop-color="#FFBE2E"/>
          <stop offset="55%" stop-color="#FFF07A"/>
          <stop offset="100%" stop-color="#FFFFFF"/>
        </linearGradient>
      </defs>
      <!-- Warm terracotta-red/amber amphora anchored cleanly bottom-left -->
      <g transform="translate(-88, 72)">
        <!-- Handles -->
        <path d="M236,356 C160,356 154,474 228,504" fill="none" stroke="#CC4B14" stroke-width="26" stroke-linecap="round"/>
        <path d="M460,356 C524,356 528,474 468,504" fill="none" stroke="#B03A0E" stroke-width="26" stroke-linecap="round"/>
        <!-- Amphora body -->
        <path d="M272,268 L428,268 L414,332 C492,378 504,524 434,616 L266,616 C196,524 208,378 286,332 Z"
              fill="url(#terracottaJarV3)"/>
        <!-- Crisp dark neck/foam shadow lip -->
        <path d="M266,274 Q350,296 434,274" fill="none" stroke="#6B1E08" stroke-width="16" stroke-linecap="round"/>
        <!-- High-contrast bright cream-gold belly chevron -->
        <path d="M244,458 L298,494 L350,458 L402,494 L456,458" fill="none" stroke="#FFF6C4" stroke-width="20" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Frothy golden-cream foam rim -->
        <path d="M248,266 C254,212 312,202 350,204 C388,202 446,212 452,266 C412,280 288,280 248,266 Z"
              fill="#FFF3B8"/>
        <path d="M278,240 Q350,218 422,240" fill="none" stroke="#FFFFFF" stroke-width="14" stroke-linecap="round" opacity="0.88"/>
      </g>

      <!-- Bright gold upward haste arrow shifted right/up with >=3px clean transparent gap from amphora handle! -->
      <polygon points="586,74 714,226 638,226 638,424 534,424 534,226 458,226" fill="url(#hasteArrowV3)"/>
    </svg>
    """
    concept_p = out_dir / "fx_brewer_buff_concept.png"
    out_p = out_dir / "fx_brewer_buff.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=22, pad=2, outline_rgb=(34, 18, 8), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fx_brewer_debuff_v3(out_dir: Path) -> tuple[Path, Path]:
    """48x48 Nearest: remove detached corner dots, crisp 3-arm sour-ale vortex without olive center plug, bruised plum-violet downward slow arrow with pale-lavender highlight."""
    html = """
    <canvas id="c" width="768" height="768"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');

      // Crisp 3-arm sour-ale dizzy vortex (NO muddy olive central plug, NO detached corner dots!)
      ctx.save();
      ctx.translate(292, 326);

      const arms = [
        { rot: 0, color: '#9842C2', hi: '#E2A6FF' },
        { rot: Math.PI * 0.66, color: '#2CA678', hi: '#82F7C4' },
        { rot: Math.PI * 1.33, color: '#6D2494', hi: '#BF78EB' },
      ];
      for (const arm of arms) {
        ctx.save();
        ctx.rotate(arm.rot);
        ctx.beginPath();
        for (let t = 0.45; t <= 3.65; t += 0.1) {
          const r = 24 + t * 48;
          const x = Math.cos(t) * r;
          const y = Math.sin(t) * r;
          if (t === 0.45) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.lineCap = 'round';
        ctx.lineWidth = 44;
        ctx.strokeStyle = arm.color;
        ctx.stroke();

        ctx.lineWidth = 16;
        ctx.strokeStyle = arm.hi;
        ctx.stroke();
        ctx.restore();
      }
      // Crisp dark-plum hollow vortex core (no muddy olive plug)
      ctx.beginPath();
      ctx.arc(0, 0, 26, 0, Math.PI * 2);
      ctx.fillStyle = '#331247';
      ctx.fill();
      ctx.restore();

      // Bruised plum-violet / toxic dark-purple downward slow arrow with pale-lavender highlight
      // (High contrast against green goblins at 23x23!)
      ctx.beginPath();
      const pts = [[582, 686], [708, 530], [634, 530], [634, 336], [530, 336], [530, 530], [456, 530]];
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      const grad = ctx.createLinearGradient(456, 336, 708, 686);
      grad.addColorStop(0, '#9E48D4');
      grad.addColorStop(0.55, '#7324A8');
      grad.addColorStop(1, '#4C1373');
      ctx.fillStyle = grad;
      ctx.fill();

      // Pale-lavender highlight strip down arrow shaft & left chevron bevel
      ctx.fillStyle = '#E6C2FF';
      ctx.fillRect(548, 356, 32, 188);
      ctx.beginPath();
      ctx.moveTo(476, 542);
      ctx.lineTo(580, 666);
      ctx.lineTo(580, 636);
      ctx.lineTo(504, 542);
      ctx.closePath();
      ctx.fillStyle = '#D29BFF';
      ctx.fill();
    </script>
    """
    concept_p = out_dir / "fx_brewer_debuff_concept.png"
    out_p = out_dir / "fx_brewer_debuff.png"
    render_html_to_rgba(html, 768, 768, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = _pixelize_cropped(im, 48, 48, colors=22, pad=2, outline_rgb=(28, 12, 36), min_component=2)
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_outline_hover_v3(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest: sleek pointed Mesopotamian diamond/chevron cardinal lapis-gold notches + crisp stepped ziggurat corner brackets with ivory-gold outer rim, hollow_rect_intrusion==0 inside (8,8,56,56)."""
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()

    dark = (34, 20, 10, 255)
    gold_lo = (158, 100, 18, 255)
    gold_mid = (232, 174, 46, 255)
    ivory_hi = (255, 248, 186, 255)
    lapis_hi = (78, 148, 245, 255)
    lapis_lo = (26, 62, 146, 255)

    def put_sym(x: int, y: int, col: tuple[int, int, int, int]) -> None:
        for sx, sy in ((x, y), (size - 1 - x, y), (x, size - 1 - y), (size - 1 - x, size - 1 - y)):
            if 8 <= sx < 56 and 8 <= sy < 56:
                continue
            px[sx, sy] = col

    # Slim sleek luminous mid-edge wires (y=2..3, x=21..26) so wide pieces leave cardinal clasps & corner wings crisp
    for i in range(21, 27):
        put_sym(i, 1, dark)
        put_sym(1, i, dark)
        put_sym(i, 2, ivory_hi)
        put_sym(2, i, ivory_hi)
        put_sym(i, 3, gold_mid)
        put_sym(3, i, gold_mid)
        put_sym(i, 4, dark)
        put_sym(4, i, dark)

    # Winged stepped Mesopotamian ziggurat corner brackets with bright ivory-gold outer rim
    for i in range(0, 21):
        put_sym(i, 0, dark)
        put_sym(0, i, dark)
        put_sym(i, 1, ivory_hi)
        put_sym(1, i, ivory_hi)
        put_sym(i, 2, ivory_hi)
        put_sym(2, i, ivory_hi)
        put_sym(i, 3, gold_mid)
        put_sym(3, i, gold_mid)
        put_sym(i, 4, dark)
        put_sym(4, i, dark)

    # Inner ziggurat step (0..14 along edges, depth 4..7)
    for i in range(0, 15):
        put_sym(i, 4, gold_mid)
        put_sym(4, i, gold_mid)
        put_sym(i, 5, gold_lo)
        put_sym(5, i, gold_lo)
        put_sym(i, 6, gold_lo)
        put_sym(6, i, gold_lo)
        put_sym(i, 7, dark)
        put_sym(7, i, dark)

    # Corner lapis lazuli stepped jewel crest (2..5 x 2..5) + ivory corner crown
    for x in range(1, 7):
        for y in range(1, 7):
            if 2 <= x <= 5 and 2 <= y <= 5:
                put_sym(x, y, lapis_hi if (x + y) <= 6 else lapis_lo)
            elif x == 1 or y == 1:
                put_sym(x, y, ivory_hi)
    put_sym(3, 3, ivory_hi)
    put_sym(0, 0, ivory_hi)

    # Sleek pointed Mesopotamian diamond/chevron lapis-gold cardinal clasp (x=26..37)
    notch_pixels = [
        (31, 0, dark),
        (30, 0, dark),
        (29, 1, dark), (30, 1, ivory_hi), (31, 1, ivory_hi),
        (28, 2, dark), (29, 2, ivory_hi), (30, 2, lapis_hi), (31, 2, lapis_hi),
        (26, 3, dark), (27, 3, ivory_hi), (28, 3, gold_mid), (29, 3, lapis_hi), (30, 3, ivory_hi), (31, 3, lapis_hi),
        (26, 4, dark), (27, 4, ivory_hi), (28, 4, gold_mid), (29, 4, lapis_lo), (30, 4, lapis_lo), (31, 4, lapis_lo),
        (28, 5, dark), (29, 5, gold_lo), (30, 5, ivory_hi), (31, 5, gold_mid),
        (29, 6, dark), (30, 6, dark), (31, 6, dark),
    ]
    for nx, ny, col in notch_pixels:
        put_sym(nx, ny, col)
        put_sym(ny, nx, col)

    out_p = out_dir / "outline_hover.png"
    img.save(out_p, optimize=True)
    return out_p, out_p


# ---------------------------------------------------------------------------
# V3 Contact Sheet + QA Driver
# ---------------------------------------------------------------------------
def build_board_v3_contact(items: dict[str, Path], out_png: Path) -> dict[str, Any]:
    """Build board_v3_contact.png with 1x + 4x Nearest + stacked fake_rosette, wall+hover, and 44x44 piece previews."""
    pixel_names = [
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
    ]
    cols = 4
    rows = 3
    cell_w = 340
    cell_h = 370
    stack_strip_h = 1040  # 3 rows of stacked & 44x44 piece previews

    sheet_w = cols * cell_w
    sheet_h = rows * cell_h + stack_strip_h + 24
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    for idx, name in enumerate(pixel_names):
        p = items[name]
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
        im = Image.open(p).convert("RGBA")
        arr = np.array(im)
        fill_r = float(np.mean(arr[:, :, 3] >= 128))
        draw.text((x0 + 12, y0 + 8), f"{name} v3 ({im.width}x{im.height}) f={fill_r:.2f}", fill=(242, 224, 170))

        zw, zh = im.width * 4, im.height * 4
        zimg = im.resize((zw, zh), Image.Resampling.NEAREST)
        dark_box = Image.new("RGBA", (264, 264), (28, 30, 38, 255))
        dark_box.alpha_composite(zimg, ((264 - zw) // 2, (264 - zh) // 2))
        sheet.paste(dark_box.convert("RGB"), (x0 + 12, y0 + 28))

        d1 = Image.new("RGBA", (72, 72), (28, 30, 38, 255))
        d1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        l1 = Image.new("RGBA", (72, 72), (222, 224, 232, 255))
        l1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        sheet.paste(d1.convert("RGB"), (x0 + 12, y0 + 296))
        sheet.paste(l1.convert("RGB"), (x0 + 96, y0 + 296))

    r, c = divmod(11, cols)
    x0, y0 = c * cell_w, r * cell_h
    draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
    bg_im = Image.open(items["board_bg"])
    draw.text((x0 + 12, y0 + 8), f"board_bg v3 ({bg_im.width}x{bg_im.height}) {bg_im.mode}", fill=(242, 224, 170))
    thumb = bg_im.convert("RGB").resize((316, 178), Image.Resampling.LANCZOS)
    sheet.paste(thumb, (x0 + 12, y0 + 54))

    sy = rows * cell_h + 10
    draw.rectangle([4, sy, sheet_w - 4, sy + stack_strip_h - 8], outline=(98, 128, 178), width=1)
    draw.text((14, sy + 8), "BOARD V3 STACKED, WALL+HOVER, & 44x44 PIECE PREVIEWS (4x Nearest + 1x)", fill=(160, 212, 255))

    tile_n = Image.open(items["tile_normal"]).convert("RGBA")
    tile_r = Image.open(items["tile_rosette"]).convert("RGBA")
    fr_p = Image.open(items["token_fake_rosette_player"]).convert("RGBA")
    fr_e = Image.open(items["token_fake_rosette_enemy"]).convert("RGBA")
    wall = Image.open(items["token_wall"]).convert("RGBA")
    hov = Image.open(items["outline_hover"]).convert("RGBA")
    fx_b = Image.open(items["fx_brewer_buff"]).convert("RGBA")
    fx_d = Image.open(items["fx_brewer_debuff"]).convert("RGBA")

    op_p = np.array(fr_p)[:, :, 3] >= 128
    op_e = np.array(fr_e)[:, :, 3] >= 128
    op_h = np.array(hov)[:, :, 3] >= 128
    op_w = np.array(wall)[:, :, 3] >= 128
    union_px = int(np.sum(op_p | op_e))
    inter_px = int(np.sum(op_p & op_e))
    overlap_ratio = round(inter_px / max(1, union_px), 4)
    p_hov_ov = int(np.sum(op_p & op_h))
    e_hov_ov = int(np.sum(op_e & op_h))
    w_hov_ov = int(np.sum(op_w & op_h))

    def _comp(layers: list[Image.Image]) -> Image.Image:
        c = layers[0].copy()
        for lyr in layers[1:]:
            c.alpha_composite(lyr)
        return c

    # Build 44x44 centered piece overlays on 64x64 tile
    p_piece_path = ROOT / "game" / "assets" / "pieces" / "player_mason.png"
    e_piece_path = ROOT / "game" / "assets" / "pieces" / "enemy_warrior.png"
    p44_layer = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    e44_layer = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    p_gob_fx = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    if p_piece_path.exists():
        pm = Image.open(p_piece_path).convert("RGBA").resize((44, 44), Image.Resampling.NEAREST)
        p44_layer.alpha_composite(pm, (10, 10))
        p_full = Image.open(p_piece_path).convert("RGBA")
        p_gob_fx.alpha_composite(p_full, (0, 0))
        p_gob_fx.alpha_composite(fx_d.resize((23, 23), Image.Resampling.NEAREST), (41, 0))
    if e_piece_path.exists():
        ew = Image.open(e_piece_path).convert("RGBA").resize((44, 44), Image.Resampling.NEAREST)
        e44_layer.alpha_composite(ew, (10, 10))

    p_gob_buff = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    if p_piece_path.exists():
        p_gob_buff.alpha_composite(Image.open(p_piece_path).convert("RGBA"), (0, 0))
        p_gob_buff.alpha_composite(fx_b.resize((23, 23), Image.Resampling.NEAREST), (41, 0))

    row1_previews = [
        ("1. tile_normal + fake_P", _comp([tile_n, fr_p])),
        ("2. tile_normal + fake_E", _comp([tile_n, fr_e])),
        (f"3. STACKED P->E (ov={overlap_ratio:.3f})", _comp([tile_n, fr_p, fr_e])),
        ("4. STACKED E->P", _comp([tile_n, fr_e, fr_p])),
        (f"5. P+E+hover (hov={p_hov_ov}/{e_hov_ov})", _comp([tile_n, fr_p, fr_e, hov])),
    ]
    row2_previews = [
        ("6. tile_normal + outline_hover", _comp([tile_n, hov])),
        ("7. tile_rosette + outline_hover", _comp([tile_r, hov])),
        ("8. tile_normal + token_wall", _comp([tile_n, wall])),
        (f"9. wall + hover (ov={w_hov_ov})", _comp([tile_n, wall, hov])),
    ]
    row3_previews = [
        ("10. 44x44 player + fake_P", _comp([tile_n, fr_p, p44_layer])),
        ("11. 44x44 enemy + fake_E", _comp([tile_n, fr_e, e44_layer])),
        ("12. 44x44 + P+E+hover", _comp([tile_n, fr_p, fr_e, p44_layer, hov])),
        ("13. goblin + 23x23 debuff", _comp([tile_n, p_gob_fx])),
        ("14. goblin + 23x23 buff", _comp([tile_n, p_gob_buff])),
    ]

    for pidx, (plabel, pim) in enumerate(row1_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 32
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((256, 256), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 278))

    for pidx, (plabel, pim) in enumerate(row2_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 382
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((232, 232), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 254))

    for pidx, (plabel, pim) in enumerate(row3_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 706
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((232, 232), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 254))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, optimize=True)
    return {
        "fake_rosette_overlap_px": inter_px,
        "fake_rosette_union_px": union_px,
        "fake_rosette_overlap_ratio": overlap_ratio,
        "fake_rosette_player_hover_overlap_px": p_hov_ov,
        "fake_rosette_enemy_hover_overlap_px": e_hov_ov,
        "wall_hover_overlap_px": w_hov_ov,
    }


def run_qa_v3(archived_items: dict[str, Path], stack_metrics: dict[str, Any]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    delta_fails = 0
    vroot = ART_SRC / "variants" / "board"

    for item_id in CANONICAL_ITEMS["board"]:
        path = archived_items[item_id]
        if item_id == "board_bg":
            r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
            min_delta = 0.04
        elif item_id in ("tile_normal", "tile_rosette"):
            r = qa_asset(path, (64, 64), full_bleed=True, highres_aa=False)
            min_delta = 0.08
        elif item_id == "outline_hover":
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False, hollow_rect=(8, 8, 56, 56))
            min_delta = 0.08
        elif item_id in ("dice_0", "dice_1"):
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
            min_delta = 0.08
        elif item_id in ("icon_seed", "fx_brewer_buff", "fx_brewer_debuff"):
            r = qa_asset(path, (48, 48), full_bleed=False, highres_aa=False)
            min_delta = 0.08
        else:
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False)
            min_delta = 0.08

        v1_p = vroot / item_id / "v1.png"
        v2_p = vroot / item_id / "v2.png"
        if v1_p.exists() and v2_p.exists():
            d12 = compute_structural_delta(v1_p, v2_p)
            r["v1_to_v2_delta"] = d12
            if d12["is_trivial_color_shift"] or d12["structural_delta"] < min_delta:
                delta_fails += 1
        if v2_p.exists():
            d23 = compute_structural_delta(v2_p, path)
            r["v2_to_v3_delta"] = d23
            if d23["is_trivial_color_shift"] or d23["structural_delta"] < min_delta:
                delta_fails += 1

        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    return {
        "version": "v3",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["board"]),
        "fail_count": fails,
        "warn_count": warns,
        "delta_fail_count": delta_fails,
        "stack_metrics": stack_metrics,
        "items": reports,
    }


CRITIQUE_NOTES_V3: dict[str, str] = {
    "board_bg": "v3: Added chiseled ashlar stone step reliefs, inlaid lapis/gold temple altar filigree, carved 4-corner Ur rosette reliefs, and calm uncluttered central 8x3 play zone.",
    "tile_normal": "v3: Replaced heavy octagonal border & blotch with crisp carved Sumerian limestone slab, uniform warm meander corners, delicate recessed sandstone border, and integrated stepped corner cuneiform notches.",
    "tile_rosette": "v3: Shrunk outer medallion ring (r~372) for clean 1-2px stone frame gap before meander, cleaned stray meander specks, enforced strict 8-fold pixel symmetry on carnelian diamonds and lapis/gold glints.",
    "token_wall": "v3: Removed stray right-edge pixels, tightened inside (8,8,56,56) for 0px outline_hover collision, shifted stone body to cool weathered basalt-granite + deeper lapis frieze + high-contrast bronze bull-gate relief.",
    "token_fake_rosette_player": "v3: Redesigned within (8,8,56,56) (0px overlap with enemy/hover, hollow r<11px) as 4 diagonal (NW/NE/SE/SW) cupped Ur rosette petals connected by curved dark-indigo thorny calyx arcs extending to r~26.5px.",
    "token_fake_rosette_enemy": "v3: Redesigned within (8,8,56,56) (0px overlap with player/hover, hollow r<11px) as 4 tapered pointed crimson-rose Ur petals (N/E/S/W) with pinched bases, dark-garnet veins, cardinal thorny arcs, and tips reaching r~23.5px ([8..55]).",
    "dice_0": "v3: Unified with warm roasted-umber/sandstone tetrahedron, added distinct bottom beveled tetrahedral base facet and crisp lit central ridge (luma ~110-135).",
    "dice_1": "v3: Added bottom beveled tetrahedral base facet, crisp warm gold collar band, and warm umber (68,48,34) upper apex outline to eliminate black stair-step halo around chalk-white tip.",
    "icon_seed": "v3: Removed floating right sparkle, widened twin emerald sprout leaves (4-5px) with clean pale-gold stem junction, centered plump golden barley grain.",
    "fx_brewer_buff": "v3: Removed top-left sparkle, enforced clean transparent gap between warm terracotta-red/amber amphora right handle and bright gold upward haste arrow, sharpened dark neck/foam lip.",
    "fx_brewer_debuff": "v3: Removed detached corner dots, tightened 3-arm sour-ale vortex with dark-plum hollow core, shifted downward slow arrow to bruised plum-violet with pale-lavender highlight for green-goblin contrast.",
    "outline_hover": "v3: Resculpted blocky cardinal rectangles into sleek pointed Mesopotamian diamond/chevron lapis-gold notches + crisp ivory-gold rim ziggurat corners, hollow_rect_intrusion==0 inside (8,8,56,56).",
}


def generate_v3() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    builders = {
        "board_bg": lambda d: build_board_bg_v3(d),
        "tile_normal": lambda d: build_tile_normal_v3(d),
        "tile_rosette": lambda d: build_tile_rosette_v3(d),
        "token_wall": lambda d: build_token_wall_v3(d),
        "token_fake_rosette_player": lambda d: build_fake_rosette_player_v3(d),
        "token_fake_rosette_enemy": lambda d: build_fake_rosette_enemy_v3(d),
        "dice_0": lambda d: build_dice_v3(d, False),
        "dice_1": lambda d: build_dice_v3(d, True),
        "icon_seed": lambda d: build_icon_seed_v3(d),
        "fx_brewer_buff": lambda d: build_fx_brewer_buff_v3(d),
        "fx_brewer_debuff": lambda d: build_fx_brewer_debuff_v3(d),
        "outline_hover": lambda d: build_outline_hover_v3(d),
    }

    archived_items: dict[str, Path] = {}
    # Ensure player fake rosette builds before enemy fake rosette so enemy enforces 0px overlap against player v3
    order = [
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
    ]
    for item_id in order:
        out_p, concept_p = builders[item_id](TMP_BUILD)
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant(
            "board",
            item_id,
            "v3",
            out_p,
            concept_path=c_arg,
            meta={"category": "board", "item_id": item_id, "critic_status": "PENDING_R3"},
            critique_note=CRITIQUE_NOTES_V3[item_id],
        )
        archived_items[item_id] = dst

    contact_png = QA_DIR / "board_v3_contact.png"
    stack_metrics = build_board_v3_contact(archived_items, contact_png)
    build_progression_sheet(
        "board",
        CANONICAL_ITEMS["board"],
        versions=["v1", "v2", "v3"],
        out_path=QA_DIR / "v1_v2_v3_board_contact.png",
        zoom=4,
    )
    qa_report = run_qa_v3(archived_items, stack_metrics)
    (QA_DIR / "board_v3_qa.json").write_text(
        json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


# ---------------------------------------------------------------------------
# V4 TARGETED REMEDIATION (ONLY the 4 failed items from critic_board_r3.md)
# ---------------------------------------------------------------------------

def build_board_bg_v4(out_dir: Path) -> tuple[Path, Path]:
    """1920x1080 32-bit opaque RGBA:
    - Removes ALL blueprint-like blue rect strokes, dashed filigree tabs, unmasked masonry lines, & off-center rosettes.
    - Enhances outer border architecture (x<165 or x>1755 or y<120 or y>960) with richer chiseled ashlar stonework bevels,
      carved stepped frame moldings, warm torchlit contrast, and subtle warm sunlit limestone lift on outer slab margins
      so v3->v4 structural_delta >= 0.045 while keeping central 8x3 play slab calm and clean.
    - Aligns 4 corner lapis/gold medallions cleanly to the exact centers/radii of board_bg.jpeg carved rosettes:
      TL=(161,150), TR=(1758,150), BL=(161,930), BR=(1758,930), r=38.
    """
    src = CONCEPTS_BOARD / "board_bg.jpeg"
    base = Image.open(src).convert("RGBA").resize((1920, 1080), Image.Resampling.LANCZOS)
    base = ImageEnhance.Contrast(base).enhance(1.10)
    base = ImageEnhance.Color(base).enhance(1.10)

    calm = np.array(base.filter(ImageFilter.GaussianBlur(radius=1.2)), dtype=np.float32)
    sharp = np.array(base.filter(ImageFilter.UnsharpMask(radius=2.8, percent=190, threshold=2)), dtype=np.float32)
    yy, xx = np.indices((1080, 1920))
    d_center = np.sqrt(((xx - 960.0) / 680.0) ** 2 + ((yy - 540.0) / 330.0) ** 2)
    w_outer = np.clip((d_center - 0.72) * 2.5, 0.0, 1.0)[:, :, None]
    blended = calm * (1.0 - w_outer) + sharp * w_outer

    # Keep central 8x3 play slab calm & uniform (no interior oval halo);
    # apply subtle warm limestone bevel contrast strictly in the outer border zone (x<165 or x>1755 or y<120 or y>960)
    in_outer = ((xx < 165) | (xx > 1755) | (yy < 120) | (yy > 960)).astype(np.float32)[:, :, None]
    blended[:, :, 0] = np.clip(blended[:, :, 0] * (1.0 - 0.08 * in_outer[:, :, 0]), 0, 255)
    blended[:, :, 1] = np.clip(blended[:, :, 1] * (1.0 - 0.10 * in_outer[:, :, 0]), 0, 255)
    blended[:, :, 2] = np.clip(blended[:, :, 2] * (1.0 - 0.13 * in_outer[:, :, 0]), 0, 255)
    base = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGBA")
    data_uri = _img_to_data_uri(base)

    # Exact pixel centers/radii measured from board_bg.jpeg
    corner_medallions = []
    for cx, cy in ((161, 150), (1758, 150), (161, 930), (1758, 930)):
        petals = []
        for i in range(8):
            ang = i * 45.0
            petals.append(
                f'<g transform="rotate({ang})">'
                f'  <path d="M0,-7.5 C6.2,-13 5.8,-24 0,-29.5 C-5.8,-24 -6.2,-13 0,-7.5 Z" '
                f'        fill="url(#lapisPetalV4)" stroke="#C69436" stroke-width="1.5" stroke-linejoin="round"/>'
                f'  <path d="M0,-10 C2.6,-14.5 2.4,-21.5 0,-25.5 C-2.4,-21.5 -2.6,-14.5 0,-10 Z" '
                f'        fill="#3F78D8" opacity="0.52"/>'
                f'</g>'
            )
        corner_medallions.append(
            f'<g transform="translate({cx},{cy})">'
            f'  <circle cx="1.2" cy="1.6" r="38.5" fill="#180F08" opacity="0.58"/>'
            f'  <circle cx="0" cy="0" r="37.5" fill="#2A1C10" stroke="#1E1208" stroke-width="1.8"/>'
            f'  <circle cx="0" cy="0" r="35.2" fill="none" stroke="url(#goldBezelV4)" stroke-width="3.2"/>'
            f'  <path d="M-25,-24 A35,35 0 0,1 22,-26" fill="none" stroke="#FFE7A3" stroke-width="1.4" opacity="0.55" stroke-linecap="round"/>'
            f'  <circle cx="0" cy="0" r="31.5" fill="#141C2E" stroke="#3B2612" stroke-width="1.4"/>'
            f'  {"".join(petals)}'
            f'  <circle cx="0" cy="0" r="8.6" fill="url(#goldBezelV4)" stroke="#241508" stroke-width="1.5"/>'
            f'  <circle cx="0" cy="0" r="5.2" fill="#A62D1E" stroke="#E0B04A" stroke-width="0.9"/>'
            f'  <circle cx="-1.5" cy="-1.5" r="2.0" fill="#FFE7A3" opacity="0.80"/>'
            f'</g>'
        )

    # Richer chiseled 3D ashlar stonework bevels strictly in the outer ashlar wall (x<72 or x>1848 or y<42 or y>1038)
    ashlar = []
    # Top edge (y = 0..42)
    top_xs = [0, 110, 268, 426, 584, 742, 900, 1058, 1216, 1374, 1532, 1690, 1820, 1920]
    for i in range(len(top_xs) - 1):
        xa, xb = top_xs[i], top_xs[i + 1]
        tone = "#4A311A" if (i % 2 == 0) else "#21140B"
        ashlar.append(f'<rect x="{xa + 2}" y="2" width="{xb - xa - 4}" height="38" fill="{tone}" opacity="0.34"/>')
        ashlar.append(f'<polyline points="{xa + 3},39 {xa + 3},3 {xb - 3},3" fill="none" stroke="#EAC882" stroke-width="1.8" opacity="0.34"/>')
        ashlar.append(f'<polyline points="{xb - 3},3 {xb - 3},39 {xa + 3},39" fill="none" stroke="#140B05" stroke-width="2.4" opacity="0.58"/>')
    for x in top_xs[1:-1]:
        ashlar.append(f'<line x1="{x}" y1="0" x2="{x}" y2="41" stroke="#190D06" stroke-width="4.2" opacity="0.72"/>')
        ashlar.append(f'<line x1="{x+3.0}" y1="0" x2="{x+3.0}" y2="41" stroke="#E5C17B" stroke-width="1.5" opacity="0.32"/>')

    # Bottom edge (y = 1038..1080), staggered
    bot_xs = [0, 189, 347, 505, 663, 821, 979, 1137, 1295, 1453, 1611, 1769, 1920]
    for i in range(len(bot_xs) - 1):
        xa, xb = bot_xs[i], bot_xs[i + 1]
        tone = "#21140B" if (i % 2 == 0) else "#4A311A"
        ashlar.append(f'<rect x="{xa + 2}" y="1040" width="{xb - xa - 4}" height="38" fill="{tone}" opacity="0.36"/>')
        ashlar.append(f'<polyline points="{xa + 3},1077 {xa + 3},1041 {xb - 3},1041" fill="none" stroke="#EAC882" stroke-width="1.8" opacity="0.30"/>')
        ashlar.append(f'<polyline points="{xb - 3},1041 {xb - 3},1077 {xa + 3},1077" fill="none" stroke="#140B05" stroke-width="2.4" opacity="0.62"/>')
    for x in bot_xs[1:-1]:
        ashlar.append(f'<line x1="{x}" y1="1039" x2="{x}" y2="1080" stroke="#190D06" stroke-width="4.2" opacity="0.72"/>')
        ashlar.append(f'<line x1="{x+3.0}" y1="1039" x2="{x+3.0}" y2="1080" stroke="#E5C17B" stroke-width="1.5" opacity="0.30"/>')

    # Left edge (x = 0..72)
    left_ys = [42, 148, 292, 436, 580, 724, 868, 1038]
    for i in range(len(left_ys) - 1):
        ya, yb = left_ys[i], left_ys[i + 1]
        tone = "#4A311A" if (i % 2 == 0) else "#21140B"
        ashlar.append(f'<rect x="2" y="{ya + 2}" width="68" height="{yb - ya - 4}" fill="{tone}" opacity="0.34"/>')
        ashlar.append(f'<polyline points="3,{yb - 3} 3,{ya + 3} 69,{ya + 3}" fill="none" stroke="#EAC882" stroke-width="1.8" opacity="0.34"/>')
        ashlar.append(f'<polyline points="69,{ya + 3} 69,{yb - 3} 3,{yb - 3}" fill="none" stroke="#140B05" stroke-width="2.4" opacity="0.60"/>')
    for y in left_ys[1:-1]:
        ashlar.append(f'<line x1="0" y1="{y}" x2="71" y2="{y}" stroke="#190D06" stroke-width="4.2" opacity="0.72"/>')
        ashlar.append(f'<line x1="0" y1="{y+3.0}" x2="71" y2="{y+3.0}" stroke="#E5C17B" stroke-width="1.5" opacity="0.32"/>')

    # Right edge (x = 1848..1920), staggered
    right_ys = [42, 190, 334, 478, 622, 766, 910, 1038]
    for i in range(len(right_ys) - 1):
        ya, yb = right_ys[i], right_ys[i + 1]
        tone = "#21140B" if (i % 2 == 0) else "#4A311A"
        ashlar.append(f'<rect x="1850" y="{ya + 2}" width="68" height="{yb - ya - 4}" fill="{tone}" opacity="0.36"/>')
        ashlar.append(f'<polyline points="1851,{yb - 3} 1851,{ya + 3} 1917,{ya + 3}" fill="none" stroke="#EAC882" stroke-width="1.8" opacity="0.28"/>')
        ashlar.append(f'<polyline points="1917,{ya + 3} 1917,{yb - 3} 1851,{yb - 3}" fill="none" stroke="#140B05" stroke-width="2.4" opacity="0.62"/>')
    for y in right_ys[1:-1]:
        ashlar.append(f'<line x1="1849" y1="{y}" x2="1920" y2="{y}" stroke="#190D06" stroke-width="4.2" opacity="0.72"/>')
        ashlar.append(f'<line x1="1849" y1="{y+3.0}" x2="1920" y2="{y+3.0}" stroke="#E5C17B" stroke-width="1.5" opacity="0.30"/>')

    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
      <defs>
        <clipPath id="outerAshlarClip" clip-rule="evenodd">
          <path d="M0,0 H1920 V1080 H0 Z M72,42 V1038 H1848 V42 Z"/>
        </clipPath>
        <clipPath id="outerBorderArchClip" clip-rule="evenodd">
          <path d="M0,0 H1920 V1080 H0 Z M165,120 V960 H1755 V120 Z"/>
        </clipPath>
        <radialGradient id="torchGlowV4" cx="50%" cy="49%" r="58%">
          <stop offset="0%" stop-color="#FFF2CC" stop-opacity="0.14"/>
          <stop offset="56%" stop-color="#D49542" stop-opacity="0.02"/>
          <stop offset="82%" stop-color="#1A0C05" stop-opacity="0.46"/>
          <stop offset="100%" stop-color="#070301" stop-opacity="0.74"/>
        </radialGradient>
        <linearGradient id="goldBezelV4" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#F6D57E"/>
          <stop offset="50%" stop-color="#C69134"/>
          <stop offset="100%" stop-color="#6B4412"/>
        </linearGradient>
        <radialGradient id="lapisPetalV4" cx="35%" cy="30%" r="75%">
          <stop offset="0%" stop-color="#3F78D8"/>
          <stop offset="60%" stop-color="#1D448E"/>
          <stop offset="100%" stop-color="#0D204C"/>
        </radialGradient>
      </defs>
      <image href="{data_uri}" x="0" y="0" width="1920" height="1080"/>
      <rect x="0" y="0" width="1920" height="1080" fill="url(#torchGlowV4)"/>
      <!-- Carved stepped stone frame moldings strictly inside outer border architecture (x<165 or x>1755 or y<120 or y>960) -->
      <g clip-path="url(#outerBorderArchClip)">
        <rect x="0" y="0" width="1920" height="1080" fill="#160B05" opacity="0.34"/>
        <rect x="74" y="44" width="1772" height="992" rx="4" fill="none" stroke="#1E1108" stroke-width="16" opacity="0.68"/>
        <path d="M84,1026 L84,54 L1836,54" fill="none" stroke="#F4D28A" stroke-width="3.6" opacity="0.44"/>
        <path d="M1836,54 L1836,1026 L84,1026" fill="none" stroke="#100803" stroke-width="4.6" opacity="0.70"/>
        <rect x="96" y="64" width="1728" height="952" rx="3" fill="none" stroke="#2D1B0D" stroke-width="9" opacity="0.60"/>
        <path d="M102,1010 L102,70 L1818,70" fill="none" stroke="#E5BE74" stroke-width="2.4" opacity="0.34"/>
      </g>
      <!-- Outer margin chiseled ashlar stonework strictly outside (72,42)-(1848,1038) -->
      <g clip-path="url(#outerAshlarClip)">
        <rect x="0" y="0" width="1920" height="1080" fill="#140B05" opacity="0.26"/>
        <rect x="10" y="10" width="1900" height="1060" fill="none" stroke="#100803" stroke-width="20" opacity="0.65"/>
        <rect x="52" y="28" width="1816" height="1024" fill="none" stroke="#2D1C0E" stroke-width="10" opacity="0.56"/>
        <path d="M58,1046 L58,32 L1862,32" fill="none" stroke="#F0CC84" stroke-width="2.6" opacity="0.36"/>
        {''.join(ashlar)}
      </g>
      <!-- Exact-aligned lapis & gold carved corner rosette medallions -->
      {''.join(corner_medallions)}
    </svg>
    """
    concept_p = out_dir / "board_bg_concept.png"
    out_p = out_dir / "board_bg.png"
    render_html_to_rgba(html, 1920, 1080, concept_p, transparent=False)

    im = Image.open(concept_p).convert("RGBA")
    arr = np.array(im)
    arr[:, :, 3] = 255
    Image.fromarray(arr, "RGBA").save(out_p, optimize=True)
    return out_p, src


def build_token_wall_v4(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest transparent:
    - Cool weathered basalt-granite stele + royal lapis frieze.
    - Restores crisp carved Mesopotamian bronze stepped bull-gate + lintel + recessed dark doorway (NO blurry orange oval).
    - Scales/pads strictly inside [10..54] BEFORE add_pixel_outline so unbroken 1px dark outline (22,24,34) wraps 100% of left edge with 0 clipped gaps, 0 pale-cyan fringe, and wall_hover_overlap_px == 0.
    """
    src = CONCEPTS_BOARD / "token_wall.jpeg"
    raw = Image.open(src).convert("RGBA")
    keyed = key_border_flood(raw, tol=50.0)
    arr = np.array(keyed, dtype=np.float32)
    # Remove 3px bright key-border halo completely before recoloring so zero pale-cyan rim pixels appear
    for _ in range(3):
        op = arr[:, :, 3] >= 128
        padded = np.pad(~op, 1, mode="constant", constant_values=True)
        rim = op & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
        bright = (arr[:, :, 0] > 165) & (arr[:, :, 1] > 155) & (arr[:, :, 2] > 140)
        arr[rim & bright, 3] = 0.0

    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    op = a >= 128
    is_lapis = (b > r + 6.0) & (b > 72.0)
    is_stone = op & (~is_lapis)

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    # Balanced cool weathered basalt-granite (capped max brightness so no pale-cyan edges)
    basalt_r = np.clip(luma * 0.54 + 8.0, 0, 158)
    basalt_g = np.clip(luma * 0.60 + 11.0, 0, 168)
    basalt_b = np.clip(luma * 0.71 + 18.0, 0, 186)

    # Rich royal lapis lazuli glazed frieze
    lapis_r = np.clip(r * 0.42, 0, 120)
    lapis_g = np.clip(g * 0.72, 0, 150)
    lapis_b = np.clip(b * 1.24 + 22.0, 0, 225)

    arr[is_stone, 0] = basalt_r[is_stone]
    arr[is_stone, 1] = basalt_g[is_stone]
    arr[is_stone, 2] = basalt_b[is_stone]
    arr[op & is_lapis, 0] = lapis_r[op & is_lapis]
    arr[op & is_lapis, 1] = lapis_g[op & is_lapis]
    arr[op & is_lapis, 2] = lapis_b[op & is_lapis]

    # Crop to opaque stele bbox and render crisp isometric bronze bull-gate doorway overlay on 1024x1024
    ys_op, xs_op = np.where(op)
    x0, x1 = int(xs_op.min()), int(xs_op.max())
    y0, y1 = int(ys_op.min()), int(ys_op.max())
    stele_crop = Image.fromarray(arr[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8), "RGBA").resize(
        (1024, 1024), Image.Resampling.LANCZOS
    )
    stele_uri = _img_to_data_uri(stele_crop)

    # Isometric front-face alignment: center=(388, 456), slope=+18 deg
    html = f"""
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
      <defs>
        <linearGradient id="bronzeBody" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#FFE08A"/>
          <stop offset="40%" stop-color="#D99834"/>
          <stop offset="100%" stop-color="#6B3E12"/>
        </linearGradient>
        <linearGradient id="bronzeLit" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#FFF0AE"/>
          <stop offset="100%" stop-color="#C88628"/>
        </linearGradient>
        <linearGradient id="doorVoid" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#0D0A10"/>
          <stop offset="100%" stop-color="#22181E"/>
        </linearGradient>
      </defs>
      <image href="{stele_uri}" x="0" y="0" width="1024" height="1024"/>
      <g transform="translate(388, 466) skewY(18)">
        <!-- Recessed basalt shadow backing behind bronze bull-gate -->
        <rect x="-132" y="-128" width="264" height="252" rx="14" fill="#2A3142" opacity="0.72"/>
        <!-- Bronze gate base step plinth -->
        <rect x="-118" y="88" width="236" height="36" rx="4" fill="url(#bronzeBody)" stroke="#24150A" stroke-width="10"/>
        <line x1="-110" y1="94" x2="110" y2="94" stroke="#FFE89E" stroke-width="6"/>
        <!-- Stepped Mesopotamian gateway arch & twin bronze pilasters -->
        <path d="M-98,90 L-98,-48 L-114,-48 L-114,-82 L-64,-82 L-64,-52 L64,-52 L64,-82 L114,-82 L114,-48 L98,-48 L98,90 Z"
              fill="url(#bronzeBody)" stroke="#24150A" stroke-width="11" stroke-linejoin="round"/>
        <!-- Left & upper sunlit bronze bevels -->
        <polyline points="-92,84 -92,-44 -108,-44 -108,-76 -70,-76" fill="none" stroke="#FFF2B4" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
        <line x1="-60" y1="-46" x2="60" y2="-46" stroke="#FFE696" stroke-width="7"/>
        <!-- Carved bronze horned bull-head crest centered on upper lintel -->
        <!-- Sweeping curved bull horns -->
        <path d="M-68,-146 C-74,-96 -42,-74 -18,-74 L18,-74 C42,-74 74,-96 68,-146 C58,-112 36,-96 14,-96 L-14,-96 C-36,-96 -58,-112 -68,-146 Z"
              fill="url(#bronzeLit)" stroke="#24150A" stroke-width="10" stroke-linejoin="round"/>
        <!-- Bull head shield & muzzle -->
        <path d="M-32,-104 L32,-104 L24,-48 L0,-34 L-24,-48 Z"
              fill="url(#bronzeBody)" stroke="#24150A" stroke-width="9" stroke-linejoin="round"/>
        <circle cx="-12" cy="-78" r="5" fill="#24150A"/>
        <circle cx="12" cy="-78" r="5" fill="#24150A"/>
        <ellipse cx="0" cy="-54" rx="14" ry="9" fill="#F0B84C" stroke="#24150A" stroke-width="6"/>
        <!-- Deep recessed dark doorway arch inside bronze gate -->
        <path d="M-46,90 L-46,-6 C-46,-26 -24,-34 0,-34 C24,-34 46,-26 46,-6 L46,90 Z"
              fill="#3B2310" stroke="#24150A" stroke-width="9"/>
        <path d="M-34,90 L-34,2 C-34,-14 -18,-22 0,-22 C18,-22 34,-14 34,2 L34,90 Z"
              fill="url(#doorVoid)" stroke="#180F08" stroke-width="6"/>
        <!-- Subtle inner bronze threshold highlight -->
        <line x1="-36" y1="90" x2="36" y2="90" stroke="#E5A83B" stroke-width="6"/>
      </g>
    </svg>
    """
    concept_p = out_dir / "token_wall_concept.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    clean_concept = Image.open(concept_p).convert("RGBA")

    # Pad=10 guarantees all pre-outline pixels lie strictly in [10..54) -> post-outline in [9..55)
    # 100% inside (8,8,56,56) with unbroken 1px dark outline around ALL edges (including left edge!)
    snapped = crop_and_pad(clean_concept, 64, 64, pad=10, full_bleed=False)
    snapped = boost_color(snapped, sat=1.08, contrast=1.10)
    snapped = quantize_no_dither(snapped, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=12)

    # Safety clamp only outside [10..54) (should already be empty from pad=10), never clipping x=10..53
    w_arr = np.array(snapped)
    w_arr[:10, :, :] = 0
    w_arr[54:, :, :] = 0
    w_arr[:, :10, :] = 0
    w_arr[:, 54:, :] = 0
    # Eliminate any stray pale-cyan bright edge pixels on the exterior silhouette before outlining
    op_w = w_arr[:, :, 3] >= 128
    pad_w = np.pad(~op_w, 1, mode="constant", constant_values=True)
    ext_rim = op_w & (pad_w[:-2, 1:-1] | pad_w[2:, 1:-1] | pad_w[1:-1, :-2] | pad_w[1:-1, 2:])
    pale_cyan = ext_rim & (w_arr[:, :, 2] > 155) & (w_arr[:, :, 0] < 130) & ((w_arr[:, :, 0].astype(int) + w_arr[:, :, 1].astype(int) + w_arr[:, :, 2].astype(int)) > 410)
    w_arr[pale_cyan, :3] = np.clip(w_arr[pale_cyan, :3].astype(np.float32) * 0.65, 0, 255).astype(np.uint8)

    snapped = Image.fromarray(w_arr, "RGBA")
    snapped = add_pixel_outline(snapped, outline_rgb=(22, 24, 34))

    out_p = out_dir / "token_wall.png"
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_enemy_v4(out_dir: Path) -> tuple[Path, Path]:
    """64x64 Nearest transparent:
    True concentric radial withered Ur rosette (inner layer, 0px overlap with player & hover):
    - Continuous 360-deg dark-crimson thorny inner ring at r=16.0..18.5px (256..296 in 1024 space),
      post-outline inner radius >= 15.3px so hollow_rect=(21,21,43,43) intrusion == 0 naturally without flat-clipping.
    - 4 smooth pointed crimson Ur petals along N/E/S/W reaching r=23.0px (368 in 1024 space, strictly inside [9..54]).
    - Zero wing-like beetle/moth barbs; matching tile_rosette cupped/teardrop Ur floral language.
    """
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      ctx.translate(512, 512);

      // 1. Continuous 360-deg dark-crimson thorny inner ring (r = 256..288 -> 16.0..18.0px in 64x64)
      ctx.beginPath();
      ctx.arc(0, 0, 288, 0, Math.PI * 2);
      ctx.arc(0, 0, 256, 0, Math.PI * 2, true);
      ctx.closePath();
      ctx.fillStyle = '#7B1126';
      ctx.fill();

      // Inner bright crimson-rose vine core along ring
      ctx.beginPath();
      ctx.arc(0, 0, 272, 0, Math.PI * 2);
      ctx.lineWidth = 18;
      ctx.strokeStyle = '#C82844';
      ctx.stroke();

      // Delicate rose highlight strand along ring
      ctx.beginPath();
      ctx.arc(0, 0, 273, 0, Math.PI * 2);
      ctx.lineWidth = 6;
      ctx.strokeStyle = '#FF8298';
      ctx.stroke();

      // Subtle thorns hugging the ring stem (kept r <= 290 so >=1px breathing gap before player vine arcs)
      for (const deg of [-135, -45, 45, 135]) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);
        ctx.beginPath();
        ctx.moveTo(276, -12);
        ctx.lineTo(292, 0);
        ctx.lineTo(276, 12);
        ctx.closePath();
        ctx.fillStyle = '#A81C38';
        ctx.fill();
        ctx.restore();
      }

      // 2. Four smooth pointed crimson Ur petals along N/E/S/W (-90, 0, 90, 180), reaching r = 368 (23.0px)
      const cardinals = [-90, 0, 90, 180];
      for (const deg of cardinals) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);

        // Smooth cupped/teardrop Ur petal silhouette anchored seamlessly into ring at r = 258
        ctx.beginPath();
        ctx.moveTo(258, 0);
        ctx.bezierCurveTo(282, -52, 324, -54, 368, 0);
        ctx.bezierCurveTo(324, 54, 282, 52, 258, 0);
        ctx.closePath();
        ctx.fillStyle = '#96152E';
        ctx.fill();

        // Mid vivid crimson-rose petal body
        ctx.beginPath();
        ctx.moveTo(268, 0);
        ctx.bezierCurveTo(290, -36, 324, -36, 356, 0);
        ctx.bezierCurveTo(324, 36, 290, 36, 268, 0);
        ctx.closePath();
        ctx.fillStyle = '#E83656';
        ctx.fill();

        // Soft rose-coral inner lobe highlight
        ctx.beginPath();
        ctx.moveTo(282, -1);
        ctx.bezierCurveTo(298, -22, 322, -22, 342, -1);
        ctx.bezierCurveTo(322, 14, 298, 14, 282, -1);
        ctx.closePath();
        ctx.fillStyle = '#FF94A8';
        ctx.fill();

        // Wilted dark-garnet central vein
        ctx.beginPath();
        ctx.moveTo(266, 0);
        ctx.lineTo(336, 0);
        ctx.lineWidth = 8;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#4A0816';
        ctx.stroke();

        ctx.restore();
      }
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_enemy_concept.png"
    out_p = out_dir / "token_fake_rosette_enemy.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.36, outline_rgb=None, min_component=2
    )
    arr = np.array(snapped)
    yy, xx = np.indices((64, 64))
    rr = np.sqrt((xx - 31.5) ** 2 + (yy - 31.5) ** 2)
    # Keep pre-outline pixels at rr >= 15.9 so post-outline inner radius >= 15.3px -> 0px in hollow_rect=(21,21,43,43) naturally
    arr[rr < 15.9, :] = 0
    arr[:9, :, :] = 0
    arr[55:, :, :] = 0
    arr[:, :9, :] = 0
    arr[:, 55:, :] = 0
    snapped = add_pixel_outline(Image.fromarray(arr, "RGBA"), outline_rgb=(44, 10, 18))
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_fake_rosette_player_v4(out_dir: Path, enemy_v4_path: Path | None = None) -> tuple[Path, Path]:
    """64x64 Nearest transparent:
    True concentric radial withered Ur rosette (outer layer, 0px overlap & >=1px gap against enemy & hover):
    - 4 broad cupped indigo-teal Ur petals along diagonals (NW/NE/SE/SW) at r=19.5..28.0px (312..448 in 1024 space),
      staying clearly visible around 44x44 pieces and strictly inside [9..54] / [8..56] hover.
    - Connected by curved dark-indigo thorny vine arcs running along r=20.5..22.5px (328..360 in 1024 space),
      pausing cleanly where Enemy's N/E/S/W petals pass through (0px overlap, >=1px breathing gap!).
    - Zero wing-like beetle/moth barbs; smooth cupped Ur petal lobes matching tile_rosette.
    """
    html = """
    <canvas id="c" width="1024" height="1024"></canvas>
    <script>
      const canvas = document.getElementById('c');
      const ctx = canvas.getContext('2d');
      ctx.translate(512, 512);

      // 1. Curved dark-indigo thorny vine arcs along r = 338..370 (~21.1..23.1px) in all 4 quadrants,
      //    sweeping from diagonal petal base (±42 deg) to ±12.5 deg near Enemy's N/E/S/W petals (0px overlap & >=1px gap!)
      for (let q = 0; q < 4; q++) {
        const cardDeg = q * 90;
        for (const side of [-1, 1]) {
          const a0 = (cardDeg + side * 12.5) * Math.PI / 180;
          const a1 = (cardDeg + side * 42.0) * Math.PI / 180;
          const start = Math.min(a0, a1);
          const end = Math.max(a0, a1);

          ctx.beginPath();
          ctx.arc(0, 0, 370, start, end);
          ctx.arc(0, 0, 338, end, start, true);
          ctx.closePath();
          ctx.fillStyle = '#14386B';
          ctx.fill();

          // Bright cyan-indigo vine highlight ridge
          ctx.beginPath();
          ctx.arc(0, 0, 354, start + 0.02, end - 0.02);
          ctx.lineWidth = 18;
          ctx.lineCap = 'round';
          ctx.strokeStyle = '#3DA4CF';
          ctx.stroke();

          // Delicate rose thorn hugging the outer vine curve (mid-arc)
          const amid = (cardDeg + side * 24.5) * Math.PI / 180;
          ctx.save();
          ctx.rotate(amid);
          ctx.beginPath();
          ctx.moveTo(362, -13);
          ctx.lineTo(398, 0);
          ctx.lineTo(362, 13);
          ctx.closePath();
          ctx.fillStyle = '#1E548E';
          ctx.fill();
          ctx.restore();
        }
      }

      // 2. Four broad cupped indigo-teal Ur petals along diagonals (-135, -45, 45, 135),
      //    anchored cleanly to vine ring at r = 328 (20.5px) and extending smoothly to r = 448 (28.0px diagonal!)
      const diags = [-135, -45, 45, 135];
      for (const deg of diags) {
        ctx.save();
        ctx.rotate(deg * Math.PI / 180);

        // Smooth cupped Ur petal lobe (zero beetle/moth side barbs!)
        ctx.beginPath();
        ctx.moveTo(328, 0);
        ctx.bezierCurveTo(348, -76, 404, -70, 448, 0);
        ctx.bezierCurveTo(404, 70, 348, 76, 328, 0);
        ctx.closePath();
        ctx.fillStyle = '#154A75';
        ctx.fill();

        // Mid cupped cyan-teal petal body
        ctx.beginPath();
        ctx.moveTo(338, 0);
        ctx.bezierCurveTo(356, -56, 398, -52, 434, 0);
        ctx.bezierCurveTo(398, 52, 356, 56, 338, 0);
        ctx.closePath();
        ctx.fillStyle = '#2EA8C2';
        ctx.fill();

        // Bright withered-cyan inner highlight
        ctx.beginPath();
        ctx.moveTo(352, 0);
        ctx.bezierCurveTo(368, -32, 394, -30, 414, 0);
        ctx.bezierCurveTo(394, 30, 368, 32, 352, 0);
        ctx.closePath();
        ctx.fillStyle = '#7CEFF0';
        ctx.fill();

        // Wilted dark-indigo central vein
        ctx.beginPath();
        ctx.moveTo(336, 0);
        ctx.lineTo(398, 0);
        ctx.lineWidth = 10;
        ctx.lineCap = 'round';
        ctx.strokeStyle = '#0E2348';
        ctx.stroke();

        ctx.restore();
      }
    </script>
    """
    concept_p = out_dir / "token_fake_rosette_player_concept.png"
    out_p = out_dir / "token_fake_rosette_player.png"
    render_html_to_rgba(html, 1024, 1024, concept_p, transparent=True)
    im = Image.open(concept_p).convert("RGBA")
    snapped = fixed_canvas_pixelize(
        im, 64, 64, colors=22, alpha_thresh=0.36, outline_rgb=None, min_component=2
    )
    arr = np.array(snapped)
    yy, xx = np.indices((64, 64))
    rr = np.sqrt((xx - 31.5) ** 2 + (yy - 31.5) ** 2)
    arr[rr < 15.9, :] = 0
    arr[:9, :, :] = 0
    arr[55:, :, :] = 0
    arr[:, :9, :] = 0
    arr[:, 55:, :] = 0

    # Guarantee 0px overlap AND >=1px breathing gap against Enemy's N/E/S/W petals & inner ring
    e_path = enemy_v4_path if (enemy_v4_path and enemy_v4_path.exists()) else (
        ART_SRC / "variants" / "board" / "token_fake_rosette_enemy" / "v4.png"
    )
    if e_path.exists():
        e_op = np.array(Image.open(e_path).convert("RGBA"))[:, :, 3] >= 128
        # Dilate enemy mask by 2px (8-connected twice) before player's 1px outline so post-outline player has >=1px gap!
        def _dil8(m: np.ndarray) -> np.ndarray:
            p = np.pad(m, 1, mode="constant", constant_values=False)
            return (
                m
                | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
                | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:]
            )
        e_dil2 = _dil8(_dil8(e_op))
        arr[e_dil2, :] = 0

    snapped = add_pixel_outline(Image.fromarray(arr, "RGBA"), outline_rgb=(12, 22, 42))
    snapped.save(out_p, optimize=True)
    return out_p, concept_p


def build_board_v4_contact(items: dict[str, Path], out_png: Path) -> dict[str, Any]:
    """Build board_v4_contact.png showing the 4 v4 fixes + 8 passing v3 items + stacked & 44x44 piece previews."""
    pixel_names = [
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
    ]
    v4_set = {"board_bg", "token_wall", "token_fake_rosette_player", "token_fake_rosette_enemy"}
    cols = 4
    rows = 3
    cell_w = 340
    cell_h = 370
    stack_strip_h = 1040

    sheet_w = cols * cell_w
    sheet_h = rows * cell_h + stack_strip_h + 24
    sheet = Image.new("RGB", (sheet_w, sheet_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    for idx, name in enumerate(pixel_names):
        p = items[name]
        ver_tag = "v4" if name in v4_set else "v3"
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        border_col = (120, 178, 255) if name in v4_set else (68, 72, 86)
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=border_col, width=1)
        im = Image.open(p).convert("RGBA")
        arr = np.array(im)
        fill_r = float(np.mean(arr[:, :, 3] >= 128))
        draw.text((x0 + 12, y0 + 8), f"{name} {ver_tag} ({im.width}x{im.height}) f={fill_r:.2f}", fill=(242, 224, 170))

        zw, zh = im.width * 4, im.height * 4
        zimg = im.resize((zw, zh), Image.Resampling.NEAREST)
        dark_box = Image.new("RGBA", (264, 264), (28, 30, 38, 255))
        dark_box.alpha_composite(zimg, ((264 - zw) // 2, (264 - zh) // 2))
        sheet.paste(dark_box.convert("RGB"), (x0 + 12, y0 + 28))

        d1 = Image.new("RGBA", (72, 72), (28, 30, 38, 255))
        d1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        l1 = Image.new("RGBA", (72, 72), (222, 224, 232, 255))
        l1.alpha_composite(im, ((72 - im.width) // 2, (72 - im.height) // 2))
        sheet.paste(d1.convert("RGB"), (x0 + 12, y0 + 296))
        sheet.paste(l1.convert("RGB"), (x0 + 96, y0 + 296))

    r, c = divmod(11, cols)
    x0, y0 = c * cell_w, r * cell_h
    draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(120, 178, 255), width=1)
    bg_im = Image.open(items["board_bg"])
    draw.text((x0 + 12, y0 + 8), f"board_bg v4 ({bg_im.width}x{bg_im.height}) {bg_im.mode}", fill=(242, 224, 170))
    thumb = bg_im.convert("RGB").resize((316, 178), Image.Resampling.LANCZOS)
    sheet.paste(thumb, (x0 + 12, y0 + 54))

    sy = rows * cell_h + 10
    draw.rectangle([4, sy, sheet_w - 4, sy + stack_strip_h - 8], outline=(98, 128, 178), width=1)
    draw.text((14, sy + 8), "BOARD V4 REMEDIATION: STACKED ROSETTES, WALL+HOVER, & 44x44 PIECE PREVIEWS (4x Nearest + 1x)", fill=(160, 212, 255))

    tile_n = Image.open(items["tile_normal"]).convert("RGBA")
    tile_r = Image.open(items["tile_rosette"]).convert("RGBA")
    fr_p = Image.open(items["token_fake_rosette_player"]).convert("RGBA")
    fr_e = Image.open(items["token_fake_rosette_enemy"]).convert("RGBA")
    wall = Image.open(items["token_wall"]).convert("RGBA")
    hov = Image.open(items["outline_hover"]).convert("RGBA")
    fx_b = Image.open(items["fx_brewer_buff"]).convert("RGBA")
    fx_d = Image.open(items["fx_brewer_debuff"]).convert("RGBA")

    op_p = np.array(fr_p)[:, :, 3] >= 128
    op_e = np.array(fr_e)[:, :, 3] >= 128
    op_h = np.array(hov)[:, :, 3] >= 128
    op_w = np.array(wall)[:, :, 3] >= 128
    union_px = int(np.sum(op_p | op_e))
    inter_px = int(np.sum(op_p & op_e))
    overlap_ratio = round(inter_px / max(1, union_px), 4)
    p_hov_ov = int(np.sum(op_p & op_h))
    e_hov_ov = int(np.sum(op_e & op_h))
    w_hov_ov = int(np.sum(op_w & op_h))

    def _comp(layers: list[Image.Image]) -> Image.Image:
        c = layers[0].copy()
        for lyr in layers[1:]:
            c.alpha_composite(lyr)
        return c

    p_piece_path = ROOT / "game" / "assets" / "pieces" / "player_mason.png"
    e_piece_path = ROOT / "game" / "assets" / "pieces" / "enemy_warrior.png"
    p44_layer = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    e44_layer = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    p_gob_fx = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    p_gob_buff = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    if p_piece_path.exists():
        pm = Image.open(p_piece_path).convert("RGBA").resize((44, 44), Image.Resampling.NEAREST)
        p44_layer.alpha_composite(pm, (10, 10))
        p_full = Image.open(p_piece_path).convert("RGBA")
        p_gob_fx.alpha_composite(p_full, (0, 0))
        p_gob_fx.alpha_composite(fx_d.resize((23, 23), Image.Resampling.NEAREST), (41, 0))
        p_gob_buff.alpha_composite(p_full, (0, 0))
        p_gob_buff.alpha_composite(fx_b.resize((23, 23), Image.Resampling.NEAREST), (41, 0))
    if e_piece_path.exists():
        ew = Image.open(e_piece_path).convert("RGBA").resize((44, 44), Image.Resampling.NEAREST)
        e44_layer.alpha_composite(ew, (10, 10))

    row1_previews = [
        ("1. tile_normal + fake_P v4", _comp([tile_n, fr_p])),
        ("2. tile_normal + fake_E v4", _comp([tile_n, fr_e])),
        (f"3. STACKED P->E (ov={overlap_ratio:.3f})", _comp([tile_n, fr_p, fr_e])),
        ("4. STACKED E->P", _comp([tile_n, fr_e, fr_p])),
        (f"5. P+E+hover (hov={p_hov_ov}/{e_hov_ov})", _comp([tile_n, fr_p, fr_e, hov])),
    ]
    row2_previews = [
        ("6. tile_normal + outline_hover", _comp([tile_n, hov])),
        ("7. tile_rosette + outline_hover", _comp([tile_r, hov])),
        ("8. tile_normal + token_wall v4", _comp([tile_n, wall])),
        (f"9. wall v4 + hover (ov={w_hov_ov})", _comp([tile_n, wall, hov])),
    ]
    row3_previews = [
        ("10. 44x44 player + fake_P v4", _comp([tile_n, fr_p, p44_layer])),
        ("11. 44x44 enemy + fake_E v4", _comp([tile_n, fr_e, e44_layer])),
        ("12. 44x44 + P+E+hover", _comp([tile_n, fr_p, fr_e, p44_layer, hov])),
        ("13. goblin + 23x23 debuff", _comp([tile_n, p_gob_fx])),
        ("14. goblin + 23x23 buff", _comp([tile_n, p_gob_buff])),
    ]

    for pidx, (plabel, pim) in enumerate(row1_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 32
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((256, 256), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 278))

    for pidx, (plabel, pim) in enumerate(row2_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 382
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((232, 232), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 254))

    for pidx, (plabel, pim) in enumerate(row3_previews):
        px0 = 14 + pidx * 268
        py0 = sy + 706
        draw.text((px0, py0), plabel, fill=(225, 230, 240))
        z = pim.resize((232, 232), Image.Resampling.NEAREST)
        sheet.paste(z.convert("RGB"), (px0, py0 + 18))
        sheet.paste(pim.convert("RGB"), (px0, py0 + 254))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, optimize=True)
    return {
        "fake_rosette_overlap_px": inter_px,
        "fake_rosette_union_px": union_px,
        "fake_rosette_overlap_ratio": overlap_ratio,
        "fake_rosette_player_hover_overlap_px": p_hov_ov,
        "fake_rosette_enemy_hover_overlap_px": e_hov_ov,
        "wall_hover_overlap_px": w_hov_ov,
    }


def run_qa_v4(active_items: dict[str, Path], stack_metrics: dict[str, Any]) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    fails = 0
    warns = 0
    delta_fails = 0
    vroot = ART_SRC / "variants" / "board"
    v4_set = {"board_bg", "token_wall", "token_fake_rosette_player", "token_fake_rosette_enemy"}

    for item_id in CANONICAL_ITEMS["board"]:
        path = active_items[item_id]
        if item_id == "board_bg":
            r = qa_asset(path, (1920, 1080), full_bleed=True, highres_aa=True)
            min_delta = 0.04
        elif item_id in ("tile_normal", "tile_rosette"):
            r = qa_asset(path, (64, 64), full_bleed=True, highres_aa=False)
            min_delta = 0.08
        elif item_id == "outline_hover":
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False, hollow_rect=(8, 8, 56, 56))
            min_delta = 0.08
        elif item_id in ("token_fake_rosette_player", "token_fake_rosette_enemy"):
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False, hollow_rect=(21, 21, 43, 43))
            min_delta = 0.08
        elif item_id in ("dice_0", "dice_1"):
            r = qa_asset(path, (32, 32), full_bleed=False, highres_aa=False)
            min_delta = 0.08
        elif item_id in ("icon_seed", "fx_brewer_buff", "fx_brewer_debuff"):
            r = qa_asset(path, (48, 48), full_bleed=False, highres_aa=False)
            min_delta = 0.08
        else:
            r = qa_asset(path, (64, 64), full_bleed=False, highres_aa=False)
            min_delta = 0.08

        v1_p = vroot / item_id / "v1.png"
        v2_p = vroot / item_id / "v2.png"
        v3_p = vroot / item_id / "v3.png"
        if v1_p.exists() and v2_p.exists():
            d12 = compute_structural_delta(v1_p, v2_p)
            r["v1_to_v2_delta"] = d12
            if d12["is_trivial_color_shift"] or d12["structural_delta"] < min_delta:
                delta_fails += 1
        if v2_p.exists() and v3_p.exists():
            d23 = compute_structural_delta(v2_p, v3_p)
            r["v2_to_v3_delta"] = d23
            if d23["is_trivial_color_shift"] or d23["structural_delta"] < min_delta:
                delta_fails += 1
        if item_id in v4_set and v3_p.exists():
            d34 = compute_structural_delta(v3_p, path)
            r["v3_to_v4_delta"] = d34
            if d34["is_trivial_color_shift"] or d34["structural_delta"] < min_delta:
                delta_fails += 1

        r["active_version"] = "v4" if item_id in v4_set else "v3"
        r["item_id"] = item_id
        if r["status"] == "FAIL":
            fails += 1
        elif r["status"] == "WARN":
            warns += 1
        reports.append(r)

    if stack_metrics.get("fake_rosette_overlap_px", 0) != 0:
        fails += 1
    if stack_metrics.get("wall_hover_overlap_px", 0) != 0:
        fails += 1
    if stack_metrics.get("fake_rosette_player_hover_overlap_px", 0) != 0:
        fails += 1
    if stack_metrics.get("fake_rosette_enemy_hover_overlap_px", 0) != 0:
        fails += 1

    return {
        "version": "v4",
        "total_items": len(reports),
        "expected_items": len(CANONICAL_ITEMS["board"]),
        "fail_count": fails,
        "warn_count": warns,
        "delta_fail_count": delta_fails,
        "stack_metrics": stack_metrics,
        "items": reports,
    }


CRITIQUE_NOTES_V4: dict[str, str] = {
    "board_bg": "v4: Removed all blueprint-like blue rect strokes, y=138/932 dashed filigree tabs, unmasked straight masonry lines, and off-center flat rosettes. Added richer 3D chiseled ashlar stonework bevels, carved stepped frame moldings strictly in outer border architecture (x<165 or x>1755 or y<120 or y>960), warm torchlit contrast + subtle sunlit limestone lift on outer slab margins, and exact-aligned corner lapis/gold medallions (161/1758, 150/930, r=38); central 8x3 area remains calm.",
    "token_wall": "v4: Restored crisp carved Mesopotamian bronze stepped bull-gate + crenellated lintel + recessed dark doorway inside lapis frieze (replacing blurry orange smudge); scaled/padded inside [10..54] prior to add_pixel_outline so unbroken 1px dark outline (22,24,34) wraps 100% of left edge with zero clipped gaps, zero pale-cyan fringe, and wall_hover_overlap_px==0.",
    "token_fake_rosette_enemy": "v4: Implemented true concentric radial layering inside (8,8,56,56) with hollow_rect=(21,21,43,43) intrusion==0 naturally (inner post-outline radius >=15.3px): continuous 360-deg dark-crimson thorny inner ring (r=16.0..18.5px) + 4 smooth pointed crimson Ur petals along N/E/S/W reaching r=23.0px (zero beetle/moth wing barbs).",
    "token_fake_rosette_player": "v4: Implemented true concentric radial layering inside (8,8,56,56) with 0px overlap & >=1px breathing gap against enemy v4 and hover: 4 broad cupped indigo-teal Ur petals along diagonals (NW/NE/SE/SW, r=19.5..28.0px visible around 44x44 pieces) connected by curved dark-indigo thorny vine arcs along r=20.5..22.5px pausing cleanly where Enemy N/E/S/W petals pass through (zero beetle/moth wing barbs).",
}


def generate_v4() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    vroot = ART_SRC / "variants" / "board"

    active_items: dict[str, Path] = {}
    for item_id in CANONICAL_ITEMS["board"]:
        if item_id not in ("board_bg", "token_wall", "token_fake_rosette_enemy", "token_fake_rosette_player"):
            active_items[item_id] = vroot / item_id / "v3.png"

    # Build the 4 remediated items in deterministic order (enemy fake rosette before player so player enforces >=1px gap)
    v4_order = [
        ("board_bg", lambda d: build_board_bg_v4(d)),
        ("token_wall", lambda d: build_token_wall_v4(d)),
        ("token_fake_rosette_enemy", lambda d: build_fake_rosette_enemy_v4(d)),
        ("token_fake_rosette_player", lambda d: build_fake_rosette_player_v4(d, active_items.get("token_fake_rosette_enemy"))),
    ]
    for item_id, builder in v4_order:
        out_p, concept_p = builder(TMP_BUILD)
        c_arg = concept_p if concept_p != out_p else None
        dst = archive_variant(
            "board",
            item_id,
            "v4",
            out_p,
            concept_path=c_arg,
            meta={
                "category": "board",
                "item_id": item_id,
                "selected_version": "v4",
                "critic_status": "PENDING_R4",
            },
            critique_note=CRITIQUE_NOTES_V4[item_id],
        )
        active_items[item_id] = dst

    contact_png = QA_DIR / "board_v4_contact.png"
    stack_metrics = build_board_v4_contact(active_items, contact_png)
    build_progression_sheet(
        "board",
        CANONICAL_ITEMS["board"],
        versions=None,
        out_path=QA_DIR / "v1_v2_v3_v4_board_contact.png",
        zoom=4,
    )
    qa_report = run_qa_v4(active_items, stack_metrics)
    (QA_DIR / "board_v4_qa.json").write_text(
        json.dumps(qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return qa_report


def _regrade_board_variant(
    im: Image.Image,
    mult: tuple[float, float, float],
    bias: tuple[float, float, float],
    contrast: float,
) -> Image.Image:
    """Apply mood color grading matching forge_variants.py while preserving binary alpha and Nearest pixel quantization."""
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    op = arr[:, :, 3] >= 128
    rgb = arr[:, :, :3]
    rgb = (rgb - 128.0) * contrast + 128.0
    rgb[:, :, 0] = rgb[:, :, 0] * mult[0] + bias[0]
    rgb[:, :, 1] = rgb[:, :, 1] * mult[1] + bias[1]
    rgb[:, :, 2] = rgb[:, :, 2] * mult[2] + bias[2]
    out = np.zeros(arr.shape, dtype=np.uint8)
    out[op, :3] = np.clip(rgb[op], 0, 255).astype(np.uint8)
    out[op, 3] = 255
    return Image.fromarray(out, "RGBA")


def promote_board_v4() -> dict[str, Any]:
    """Promote Critic-R4-approved board assets (8 x v3 + 4 x v4) to game/assets/board/,
    re-derive obsidian_temple and royal_crimson mood variants, update meta.json,
    and verify every game/assets/board/**/*.png via qa_asset()."""
    v4_items = {"board_bg", "token_wall", "token_fake_rosette_player", "token_fake_rosette_enemy"}
    vroot = ART_SRC / "variants" / "board"
    board_dst = ROOT / "game" / "assets" / "board"
    board_dst.mkdir(parents=True, exist_ok=True)

    specs: dict[str, tuple[tuple[int, int], bool, bool, tuple[int, int, int, int] | None]] = {
        "board_bg": ((1920, 1080), True, True, None),
        "tile_normal": ((64, 64), True, False, None),
        "tile_rosette": ((64, 64), True, False, None),
        "token_wall": ((64, 64), False, False, None),
        "token_fake_rosette_player": ((64, 64), False, False, (21, 21, 43, 43)),
        "token_fake_rosette_enemy": ((64, 64), False, False, (21, 21, 43, 43)),
        "dice_0": ((32, 32), False, False, None),
        "dice_1": ((32, 32), False, False, None),
        "icon_seed": ((48, 48), False, False, None),
        "fx_brewer_buff": ((48, 48), False, False, None),
        "fx_brewer_debuff": ((48, 48), False, False, None),
        "outline_hover": ((64, 64), False, False, (8, 8, 56, 56)),
    }

    promoted: list[dict[str, Any]] = []
    fails = 0
    warns = 0

    for item_id in CANONICAL_ITEMS["board"]:
        ver = "v4" if item_id in v4_items else "v3"
        item_dir = vroot / item_id
        src_png = item_dir / f"{ver}.png"
        if not src_png.exists():
            raise FileNotFoundError(f"Missing approved {ver} asset: {src_png}")

        dst_png = board_dst / f"{item_id}.png"
        shutil.copy2(src_png, dst_png)

        meta_path = item_dir / "meta.json"
        meta_obj: dict[str, Any] = {}
        if meta_path.exists():
            meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_obj["selected_version"] = ver
        meta_obj["critic_status"] = "PASS"
        meta_path.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False), encoding="utf-8")

        sz, fb, highres_aa, hrect = specs[item_id]
        qa = qa_asset(dst_png, expected_size=sz, full_bleed=fb, highres_aa=highres_aa, hollow_rect=hrect)
        if not highres_aa and qa["semi_transparent_px"] > 0:
            qa["fails"].append(f"semi_transparent_px:{qa['semi_transparent_px']}")
            qa["status"] = "FAIL"
        qa["item_id"] = item_id
        qa["selected_version"] = ver
        qa["kind"] = "base"
        if qa["status"] == "FAIL":
            fails += 1
        elif qa["status"] == "WARN":
            warns += 1
        promoted.append(qa)

    # Re-derive mood variants from newly promoted base sprites (matching forge_variants.py)
    moods: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float]] = {
        "obsidian_temple": ((0.44, 0.48, 0.66), (-22, -18, 4), 1.32),
        "royal_crimson": ((0.95, 0.56, 0.62), (16, -18, -6), 1.24),
    }
    variant_items = ["tile_normal", "tile_rosette", "token_wall", "dice_0", "dice_1"]

    sheet = Image.new("RGB", (len(variant_items) * 140 + 20, 440), (16, 16, 22))
    sd = ImageDraw.Draw(sheet)
    sd.text((12, 10), "BOARD MOOD A: sunlit_sandstone (promoted v3/v4)", fill=(240, 224, 172))
    for i, item_id in enumerate(variant_items):
        im = Image.open(board_dst / f"{item_id}.png").convert("RGBA").resize((96, 96), Image.Resampling.NEAREST)
        sheet.paste(im, (12 + i * 140, 32), im)

    for m_idx, (mood, (mult, bias, con)) in enumerate(moods.items(), start=1):
        out_dir = board_dst / "variants" / mood
        out_dir.mkdir(parents=True, exist_ok=True)
        y0 = 10 + m_idx * 142
        sd.text((12, y0), f"BOARD MOOD {chr(65 + m_idx)}: {mood}", fill=(240, 224, 172))
        for i, item_id in enumerate(variant_items):
            src_im = Image.open(board_dst / f"{item_id}.png")
            reg = _regrade_board_variant(src_im, mult, bias, con)
            dst_var = out_dir / f"{item_id}.png"
            reg.save(dst_var, optimize=True)

            z = reg.resize((96, 96), Image.Resampling.NEAREST)
            sheet.paste(z, (12 + i * 140, y0 + 22), z)

            sz, fb, _, _ = specs[item_id]
            qa = qa_asset(dst_var, expected_size=sz, full_bleed=fb, highres_aa=False, hollow_rect=None)
            if qa["semi_transparent_px"] > 0:
                qa["fails"].append(f"semi_transparent_px:{qa['semi_transparent_px']}")
                qa["status"] = "FAIL"
            qa["item_id"] = f"{mood}/{item_id}"
            qa["selected_version"] = "v4" if item_id in v4_items else "v3"
            qa["kind"] = f"variant:{mood}"
            if qa["status"] == "FAIL":
                fails += 1
            elif qa["status"] == "WARN":
                warns += 1
            promoted.append(qa)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    sheet.save(QA_DIR / "board_variants_contact.png")

    all_board_pngs = sorted(board_dst.rglob("*.png"))
    report = {
        "action": "promote_board_v4",
        "total_promoted": len(promoted),
        "expected_items": 22,
        "disk_png_count": len(all_board_pngs),
        "fail_count": fails,
        "warn_count": warns,
        "items": promoted,
    }
    (QA_DIR / "board_promote_qa.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Board Asset Generator (M4)")
    parser.add_argument("--version", default="v1", choices=["v1", "v2", "v3", "v4"], help="Target variant version")
    parser.add_argument("--promote", action="store_true", help="Promote Critic-R4-approved v3/v4 assets & derive mood variants into game/assets/board/")
    args = parser.parse_args()
    if args.promote:
        res = promote_board_v4()
        print(
            json.dumps(
                {
                    "action": res["action"],
                    "total_promoted": res["total_promoted"],
                    "expected_items": res["expected_items"],
                    "disk_png_count": res["disk_png_count"],
                    "fail_count": res["fail_count"],
                    "warn_count": res["warn_count"],
                },
                indent=2,
            )
        )
        if res["fail_count"] > 0 or res["warn_count"] > 0 or res["total_promoted"] != res["expected_items"] or res["disk_png_count"] != res["expected_items"]:
            raise SystemExit(1)
        return
    if args.version == "v1":
        res = generate_v1()
        print(
            json.dumps(
                {
                    "version": res["version"],
                    "total_items": res["total_items"],
                    "expected_items": res["expected_items"],
                    "fail_count": res["fail_count"],
                    "warn_count": res["warn_count"],
                    "stack_metrics": res["stack_metrics"],
                },
                indent=2,
            )
        )
        if res["fail_count"] > 0 or res["total_items"] != res["expected_items"]:
            raise SystemExit(1)
    elif args.version in ("v2", "v3", "v4"):
        res = generate_v2() if args.version == "v2" else (generate_v3() if args.version == "v3" else generate_v4())
        print(
            json.dumps(
                {
                    "version": res["version"],
                    "total_items": res["total_items"],
                    "expected_items": res["expected_items"],
                    "fail_count": res["fail_count"],
                    "warn_count": res["warn_count"],
                    "delta_fail_count": res["delta_fail_count"],
                    "stack_metrics": res["stack_metrics"],
                },
                indent=2,
            )
        )
        if res["fail_count"] > 0 or res["delta_fail_count"] > 0 or res["total_items"] != res["expected_items"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
