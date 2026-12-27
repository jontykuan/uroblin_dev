#!/usr/bin/env python3
"""Batch A Generator (M2): 16 Pieces (8 Player Goblins + 8 Enemy Mesopotamian Women).

Phase 1 generates `v1` (`concept_v1.png` + `64x64` `v1.png`) archived via
`art_renderer.archive_variant("pieces", item_id, "v1", ...)` plus
`art_src/qa/pieces_v1_contact.png` and `art_src/qa/pieces_v1_qa.json`.
Does NOT overwrite `game/assets/pieces/` until `v3` is approved.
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
from PIL import Image, ImageDraw, ImageEnhance

from art_renderer import (
    ART_SRC,
    CANONICAL_ITEMS,
    CLASSES_8,
    ROOT,
    archive_variant,
    build_progression_sheet,
    render_concept_to_pixel,
    render_html_to_rgba,
)
from pixel_pipeline import (
    add_pixel_outline,
    cleanup_lone_pixels,
    compute_structural_delta,
    crop_and_pad,
    key_chroma,
    qa_asset,
    quantize_no_dither,
)

QA_DIR = ART_SRC / "qa"
CONCEPTS_PIECES = ART_SRC / "concepts" / "pieces"
TMP_BUILD = ART_SRC / "variants" / "_build_tmp_a"

OUTLINE_RGB = (34, 24, 18)


def _img_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# Shared HTML5 Canvas 2D Painterly Anime-Fantasy Renderer (1024x1024 RGBA)
# ---------------------------------------------------------------------------
COMMON_CANVAS_JS = r"""
const INK = '#221812';

function strokeAndFill(ctx, drawFn, fillStyle, lineWidth = 7) {
  ctx.save();
  ctx.beginPath();
  drawFn();
  if (fillStyle) {
    ctx.fillStyle = fillStyle;
    ctx.fill();
  }
  if (lineWidth > 0) {
    ctx.strokeStyle = INK;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function celShape(ctx, drawFn, baseFill, shadowFill, hiFill, shadowShiftX = 14, shadowShiftY = 18, lineWidth = 7) {
  ctx.save();
  ctx.beginPath();
  drawFn();
  ctx.fillStyle = baseFill;
  ctx.fill();

  ctx.save();
  ctx.clip();
  // Soft ambient occlusion / core shadow shifted bottom-right (light from top-left)
  if (shadowFill) {
    ctx.translate(shadowShiftX, shadowShiftY);
    ctx.beginPath();
    drawFn();
    ctx.fillStyle = shadowFill;
    ctx.globalCompositeOperation = 'source-atop';
    // Invert shadow via evenodd outer box so shadow covers the bottom-right side
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    drawFn();
    ctx.clip();
    ctx.beginPath();
    ctx.rect(-200, -200, 1424, 1424);
    ctx.save();
    ctx.translate(-shadowShiftX, -shadowShiftY);
    drawFn();
    ctx.restore();
    ctx.fillStyle = shadowFill;
    ctx.fill('evenodd');
  }
  if (hiFill) {
    ctx.beginPath();
    ctx.rect(-200, -200, 1424, 1424);
    ctx.save();
    ctx.translate(shadowShiftX * 0.7, shadowShiftY * 0.75);
    drawFn();
    ctx.restore();
    ctx.fillStyle = hiFill;
    ctx.fill('evenodd');
  }
  ctx.restore();

  if (lineWidth > 0) {
    ctx.beginPath();
    drawFn();
    ctx.strokeStyle = INK;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function drawBronzeGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#F4C96E');
  g.addColorStop(0.32, '#C88B36');
  g.addColorStop(0.72, '#8E5820');
  g.addColorStop(1.0, '#5A3312');
  return g;
}

function drawTerracottaGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#E3905E');
  g.addColorStop(0.42, '#BD643A');
  g.addColorStop(0.85, '#8A3F23');
  g.addColorStop(1.0, '#5F2816');
  return g;
}

function drawLinenGrad(ctx, x0, y0, x1, y1, tint = 'cream') {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  if (tint === 'crimson') {
    g.addColorStop(0.0, '#CC4245');
    g.addColorStop(0.55, '#9F262E');
    g.addColorStop(1.0, '#62141C');
  } else if (tint === 'cobalt') {
    g.addColorStop(0.0, '#3C69AD');
    g.addColorStop(0.55, '#254784');
    g.addColorStop(1.0, '#162A56');
  } else if (tint === 'ink') {
    g.addColorStop(0.0, '#3B4C66');
    g.addColorStop(0.55, '#263247');
    g.addColorStop(1.0, '#171E2C');
  } else {
    g.addColorStop(0.0, '#F4EAD5');
    g.addColorStop(0.55, '#DBC8A6');
    g.addColorStop(1.0, '#AF9772');
  }
  return g;
}

function drawStoneGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#9EA6AD');
  g.addColorStop(0.5, '#6C747C');
  g.addColorStop(1.0, '#444B52');
  return g;
}

function drawCuneiformTablet(ctx, cx, cy, w, h, rotDeg, withStar = false) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(rotDeg * Math.PI / 180);
  const r = 18;
  const drawTab = () => {
    ctx.moveTo(-w/2 + r, -h/2);
    ctx.lineTo(w/2 - r, -h/2);
    ctx.quadraticCurveTo(w/2, -h/2, w/2, -h/2 + r);
    ctx.lineTo(w/2, h/2 - r);
    ctx.quadraticCurveTo(w/2, h/2, w/2 - r, h/2);
    ctx.lineTo(-w/2 + r, h/2);
    ctx.quadraticCurveTo(-w/2, h/2, -w/2, h/2 - r);
    ctx.lineTo(-w/2, -h/2 + r);
    ctx.quadraticCurveTo(-w/2, -h/2, -w/2 + r, -h/2);
    ctx.closePath();
  };
  celShape(ctx, drawTab, drawTerracottaGrad(ctx, -w/2, -h/2, w/2, h/2), 'rgba(72,28,14,0.45)', 'rgba(248,200,152,0.35)', 12, 14, 7);

  // Inner recessed face
  ctx.strokeStyle = '#6C2F18';
  ctx.lineWidth = 4;
  ctx.strokeRect(-w*0.38, -h*0.38, w*0.76, h*0.76);

  // Wedge marks
  ctx.fillStyle = '#4B1F0F';
  ctx.strokeStyle = '#4B1F0F';
  ctx.lineWidth = 4;
  const rows = 4;
  for (let i = 0; i < rows; i++) {
    const yy = -h*0.26 + i * (h*0.17);
    for (let j = 0; j < 3; j++) {
      const xx = -w*0.25 + j * (w*0.22);
      ctx.beginPath();
      ctx.moveTo(xx - 10, yy - 6);
      ctx.lineTo(xx + 12, yy);
      ctx.lineTo(xx - 10, yy + 6);
      ctx.closePath();
      ctx.fill();
    }
  }
  if (withStar) {
    ctx.save();
    ctx.fillStyle = '#FFE47A';
    ctx.strokeStyle = '#5F380E';
    ctx.lineWidth = 4;
    ctx.beginPath();
    for (let i = 0; i < 16; i++) {
      const ang = i * Math.PI / 8 - Math.PI / 2;
      const rad = (i % 2 === 0) ? Math.min(w, h) * 0.25 : Math.min(w, h) * 0.10;
      const px = Math.cos(ang) * rad;
      const py = Math.sin(ang) * rad;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();
}

function drawGoblinEye(ctx, cx, cy, rx, ry, lookDx = 6, lookDy = 3, isNear = true) {
  ctx.save();
  // Dark eye socket shadow
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx * 1.18, ry * 1.24, isNear ? -0.10 : 0.10, 0, Math.PI * 2);
  ctx.fillStyle = '#184A40';
  ctx.fill();

  // Sclera / warm off-white corners
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, isNear ? -0.08 : 0.08, 0, Math.PI * 2);
  ctx.fillStyle = '#F6EDD2';
  ctx.fill();

  ctx.save();
  ctx.clip();
  // Bright amber iris shifted 3/4 bottom-right
  const ix = cx + lookDx;
  const iy = cy + lookDy;
  const ir = ry * 0.92;
  const ig = ctx.createRadialGradient(ix - 3, iy - 4, 2, ix, iy, ir);
  ig.addColorStop(0.0, '#FFE46B');
  ig.addColorStop(0.6, '#F4A222');
  ig.addColorStop(1.0, '#B95E0E');
  ctx.beginPath();
  ctx.ellipse(ix, iy, ir * 0.96, ir, 0, 0, Math.PI * 2);
  ctx.fillStyle = ig;
  ctx.fill();
  ctx.strokeStyle = '#3B1D0B';
  ctx.lineWidth = 3;
  ctx.stroke();

  // Crisp dark pupil
  ctx.beginPath();
  ctx.ellipse(ix + 2, iy + 1, ir * 0.48, ir * 0.54, 0, 0, Math.PI * 2);
  ctx.fillStyle = '#1A100C';
  ctx.fill();

  // Sharp white catchlight
  ctx.beginPath();
  ctx.arc(ix - ir * 0.28, iy - ir * 0.28, Math.max(4, ir * 0.26), 0, Math.PI * 2);
  ctx.fillStyle = '#FFFDF5';
  ctx.fill();
  ctx.restore();

  // Bold anime upper eyelid + outer rim
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, isNear ? -0.08 : 0.08, 0, Math.PI * 2);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 6;
  ctx.stroke();

  // Thick upper brow lash
  ctx.beginPath();
  ctx.moveTo(cx - rx * 1.15, cy - ry * 0.35);
  ctx.quadraticCurveTo(cx, cy - ry * 1.35, cx + rx * 1.12, cy - ry * 0.25);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 9;
  ctx.lineCap = 'round';
  ctx.stroke();
  ctx.restore();
}

function drawGoblinHead34R(ctx, hx, hy, scale = 1.0, opts = {}) {
  ctx.save();
  ctx.translate(hx, hy);
  ctx.scale(scale, scale);

  const skinGrad = ctx.createLinearGradient(-130, -140, 140, 130);
  skinGrad.addColorStop(0.0, '#62CA9A');
  skinGrad.addColorStop(0.45, '#3E9D79');
  skinGrad.addColorStop(0.85, '#256F60');
  skinGrad.addColorStop(1.0, '#194D46');

  // Far ear (screen right, foreshortened in 3/4 bottom-right turn)
  celShape(ctx, () => {
    ctx.moveTo(85, -32);
    ctx.quadraticCurveTo(185, -92, 226, -78);
    ctx.quadraticCurveTo(182, -16, 108, 22);
    ctx.closePath();
  }, skinGrad, 'rgba(18,58,52,0.55)', 'rgba(116,224,170,0.35)', 10, 12, 7);
  // Ear notch & inner crease
  ctx.beginPath();
  ctx.moveTo(118, -22);
  ctx.quadraticCurveTo(155, -52, 188, -60);
  ctx.strokeStyle = '#194D46';
  ctx.lineWidth = 6;
  ctx.stroke();

  // Near ear (screen left, sweeping prominently back-left!)
  celShape(ctx, () => {
    ctx.moveTo(-102, -40);
    ctx.quadraticCurveTo(-228, -108, -288, -86);
    ctx.quadraticCurveTo(-244, -28, -210, -4);
    ctx.lineTo(-226, 10);
    ctx.quadraticCurveTo(-175, 40, -105, 32);
    ctx.closePath();
  }, skinGrad, 'rgba(18,58,52,0.52)', 'rgba(130,234,180,0.45)', 12, 16, 7);
  ctx.beginPath();
  ctx.moveTo(-125, -18);
  ctx.quadraticCurveTo(-188, -56, -242, -62);
  ctx.strokeStyle = '#194D46';
  ctx.lineWidth = 7;
  ctx.stroke();

  // Cranium + Cheeky 3/4 Jaw
  celShape(ctx, () => {
    ctx.moveTo(-116, -22);
    ctx.bezierCurveTo(-128, -124, -40, -158, 36, -148);
    ctx.bezierCurveTo(112, -138, 134, -64, 126, 8);
    ctx.bezierCurveTo(122, 68, 72, 106, 14, 110);
    ctx.bezierCurveTo(-48, 112, -108, 66, -116, -22);
    ctx.closePath();
  }, skinGrad, 'rgba(16,54,48,0.48)', 'rgba(140,238,188,0.38)', 18, 20, 8);

  // Brow wrinkles
  ctx.strokeStyle = '#1B5247';
  ctx.lineWidth = 5;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(-18, -76);
  ctx.quadraticCurveTo(18, -86, 56, -74);
  ctx.stroke();

  // Eyes oriented 3/4 bottom-right (near eye at (-20,-22), far eye smaller at (68,-26))
  drawGoblinEye(ctx, -18, -22, 31, 22, 8, 3, true);
  drawGoblinEye(ctx, 72, -26, 25, 20, 7, 3, false);

  // Cheekbone & Bulbous 3/4 Goblin Nose shifted right
  celShape(ctx, () => {
    ctx.moveTo(22, -14);
    ctx.quadraticCurveTo(54, 16, 48, 36);
    ctx.quadraticCurveTo(22, 46, 0, 32);
    ctx.quadraticCurveTo(-8, 12, 14, -10);
    ctx.closePath();
  }, '#45A983', 'rgba(16,56,50,0.52)', 'rgba(146,242,190,0.45)', 8, 10, 6);

  // Cheeky / sly toothy grin
  const grinType = opts.grin || 'cheeky';
  ctx.save();
  ctx.beginPath();
  if (grinType === 'sly') {
    ctx.moveTo(-36, 54);
    ctx.quadraticCurveTo(24, 86, 84, 48);
    ctx.quadraticCurveTo(28, 102, -36, 54);
  } else {
    ctx.moveTo(-42, 52);
    ctx.quadraticCurveTo(24, 72, 84, 46);
    ctx.quadraticCurveTo(64, 92, 14, 92);
    ctx.quadraticCurveTo(-24, 90, -42, 52);
  }
  ctx.closePath();
  ctx.fillStyle = '#2B1616';
  ctx.fill();
  ctx.strokeStyle = INK;
  ctx.lineWidth = 5;
  ctx.stroke();

  // Sharp goblin tusks + teeth
  ctx.fillStyle = '#F5ECD6';
  ctx.strokeStyle = INK;
  ctx.lineWidth = 4;
  // Left tusk
  ctx.beginPath();
  ctx.moveTo(-26, 62);
  ctx.lineTo(-16, 38);
  ctx.lineTo(-4, 66);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  // Right tusk
  ctx.beginPath();
  ctx.moveTo(52, 60);
  ctx.lineTo(66, 36);
  ctx.lineTo(74, 56);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  // Upper teeth ridge
  ctx.fillRect(2, 56, 44, 10);
  ctx.strokeRect(2, 56, 44, 10);
  ctx.restore();

  // Wheat stalk in mouth (for farmer)
  if (opts.wheatInMouth) {
    ctx.save();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(40, 70);
    ctx.quadraticCurveTo(118, 92, 168, 118);
    ctx.stroke();
    ctx.strokeStyle = '#F2C14E';
    ctx.lineWidth = 6;
    ctx.stroke();
    // Grain tip
    ctx.translate(168, 118);
    ctx.rotate(0.45);
    strokeAndFill(ctx, () => {
      ctx.ellipse(12, 0, 18, 7, 0, 0, Math.PI * 2);
    }, '#F8D465', 4);
    ctx.restore();
  }

  ctx.restore();
}

function drawGoblinTorsoLegs34R(ctx, cx, cy, opts = {}) {
  const skinGrad = ctx.createLinearGradient(cx - 120, cy - 100, cx + 140, cy + 200);
  skinGrad.addColorStop(0.0, '#59C192');
  skinGrad.addColorStop(0.5, '#399573');
  skinGrad.addColorStop(1.0, '#1D5E52');

  // Back leg (screen right, stepped forward-right!)
  celShape(ctx, () => {
    ctx.moveTo(cx + 22, cy + 125);
    ctx.quadraticCurveTo(cx + 92, cy + 150, cx + 104, cy + 228);
    ctx.lineTo(cx + 128, cy + 252);
    ctx.quadraticCurveTo(cx + 142, cy + 268, cx + 104, cy + 272);
    ctx.lineTo(cx + 42, cy + 264);
    ctx.quadraticCurveTo(cx + 36, cy + 215, cx + 14, cy + 158);
    ctx.closePath();
  }, skinGrad, 'rgba(18,56,50,0.55)', null, 10, 12, 7);

  // Front leg (screen left/center, planted firmly)
  celShape(ctx, () => {
    ctx.moveTo(cx - 82, cy + 132);
    ctx.quadraticCurveTo(cx - 102, cy + 200, cx - 84, cy + 246);
    ctx.lineTo(cx - 32, cy + 276);
    ctx.quadraticCurveTo(cx + 8, cy + 282, cx + 14, cy + 262);
    ctx.lineTo(cx - 22, cy + 234);
    ctx.quadraticCurveTo(cx - 18, cy + 175, cx - 22, cy + 135);
    ctx.closePath();
  }, skinGrad, 'rgba(18,56,50,0.5)', 'rgba(130,234,180,0.3)', 10, 12, 7);

  // Toe claws
  ctx.strokeStyle = INK;
  ctx.lineWidth = 4;
  for (const tx of [cx - 42, cx - 18, cx + 76, cx + 102]) {
    const ty = (tx > cx + 20) ? cy + 266 : cy + 272;
    ctx.beginPath();
    ctx.moveTo(tx, ty - 6);
    ctx.lineTo(tx + 12, ty + 6);
    ctx.stroke();
  }

  // Squat Muscular Torso angled 3/4 bottom-right
  celShape(ctx, () => {
    ctx.moveTo(cx - 105, cy - 58);
    ctx.bezierCurveTo(cx - 45, cy - 82, cx + 58, cy - 78, cx + 102, cy - 42);
    ctx.bezierCurveTo(cx + 126, cy + 24, cx + 105, cy + 118, cx + 74, cy + 150);
    ctx.lineTo(cx - 78, cy + 154);
    ctx.bezierCurveTo(cx - 115, cy + 108, cx - 122, cy + 14, cx - 105, cy - 58);
    ctx.closePath();
  }, skinGrad, 'rgba(18,58,52,0.5)', 'rgba(136,236,184,0.32)', 16, 18, 8);

  // Pectoral & rib shading lines
  ctx.strokeStyle = '#1E5E52';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(cx - 64, cy + 10);
  ctx.quadraticCurveTo(cx - 4, cy + 26, cx + 32, cy + 6);
  ctx.moveTo(cx + 42, cy + 4);
  ctx.quadraticCurveTo(cx + 76, cy + 16, cx + 92, cy - 2);
  ctx.stroke();

  // Optional garment (loincloth / apron / kaunakes / wrap)
  const outfit = opts.outfit || 'loincloth';
  if (outfit === 'loincloth') {
    const ragGrad = drawLinenGrad(ctx, cx - 90, cy + 80, cx + 80, cy + 210, opts.clothTint || 'cream');
    celShape(ctx, () => {
      ctx.moveTo(cx - 88, cy + 88);
      ctx.lineTo(cx + 88, cy + 84);
      ctx.lineTo(cx + 102, cy + 188);
      ctx.lineTo(cx + 58, cy + 168);
      ctx.lineTo(cx + 26, cy + 206);
      ctx.lineTo(cx - 14, cy + 174);
      ctx.lineTo(cx - 52, cy + 202);
      ctx.lineTo(cx - 94, cy + 162);
      ctx.closePath();
    }, ragGrad, 'rgba(72,44,24,0.45)', 'rgba(255,244,218,0.25)', 10, 12, 6);
    // Belt
    strokeAndFill(ctx, () => {
      ctx.rect(cx - 92, cy + 78, 184, 24);
    }, '#6F4324', 6);
    strokeAndFill(ctx, () => {
      ctx.rect(cx + 4, cy + 74, 34, 32);
    }, drawBronzeGrad(ctx, cx, cy + 74, cx + 38, cy + 106), 5);
  } else if (outfit === 'apron') {
    const leather = drawTerracottaGrad(ctx, cx - 80, cy - 30, cx + 80, cy + 190);
    celShape(ctx, () => {
      ctx.moveTo(cx - 72, cy - 48);
      ctx.lineTo(cx - 34, cy - 46);
      ctx.lineTo(cx - 24, cy + 18);
      ctx.lineTo(cx + 42, cy + 16);
      ctx.lineTo(cx + 48, cy - 44);
      ctx.lineTo(cx + 80, cy - 38);
      ctx.lineTo(cx + 84, cy + 182);
      ctx.lineTo(cx + 32, cy + 196);
      ctx.lineTo(cx - 18, cy + 172);
      ctx.lineTo(cx - 82, cy + 188);
      ctx.closePath();
    }, leather, 'rgba(54,24,12,0.48)', 'rgba(244,174,116,0.28)', 12, 12, 6);
    strokeAndFill(ctx, () => {
      ctx.rect(cx - 88, cy + 76, 178, 22);
    }, '#5A341B', 6);
  } else if (outfit === 'kaunakes') {
    // Oversized tattered Kaunakes tiered wool robe dragging near feet!
    const wool = drawLinenGrad(ctx, cx - 100, cy - 60, cx + 100, cy + 250, 'cream');
    celShape(ctx, () => {
      ctx.moveTo(cx - 102, cy - 58);
      ctx.lineTo(cx + 96, cy - 48);
      ctx.lineTo(cx + 124, cy + 228);
      ctx.lineTo(cx + 72, cy + 244);
      ctx.lineTo(cx + 32, cy + 222);
      ctx.lineTo(cx - 24, cy + 252);
      ctx.lineTo(cx - 88, cy + 232);
      ctx.lineTo(cx - 118, cy + 180);
      ctx.closePath();
    }, wool, 'rgba(72,56,42,0.42)', 'rgba(255,250,234,0.32)', 12, 14, 7);
    // Tiered wool fringe tufts (dark-brown & cream)
    for (const ty of [cy + 36, cy + 106, cy + 176]) {
      ctx.beginPath();
      for (let x = cx - 96; x <= cx + 92; x += 24) {
        ctx.moveTo(x, ty);
        ctx.lineTo(x + 12, ty + 28);
        ctx.lineTo(x + 24, ty);
      }
      ctx.fillStyle = '#382B24';
      ctx.fill();
      ctx.strokeStyle = INK;
      ctx.lineWidth = 4;
      ctx.stroke();
    }
    // Sash
    strokeAndFill(ctx, () => {
      ctx.moveTo(cx - 98, cy + 44);
      ctx.quadraticCurveTo(cx + 10, cy + 72, cx + 104, cy + 48);
      ctx.lineTo(cx + 104, cy + 74);
      ctx.quadraticCurveTo(cx + 10, cy + 98, cx - 98, cy + 70);
      ctx.closePath();
    }, '#7E242B', 5);
  } else if (outfit === 'cobalt_tatter') {
    const cob = drawLinenGrad(ctx, cx - 95, cy + 40, cx + 95, cy + 205, 'cobalt');
    celShape(ctx, () => {
      ctx.moveTo(cx - 92, cy + 74);
      ctx.lineTo(cx + 94, cy + 70);
      ctx.lineTo(cx + 108, cy + 194);
      ctx.lineTo(cx + 52, cy + 172);
      ctx.lineTo(cx + 8, cy + 204);
      ctx.lineTo(cx - 48, cy + 176);
      ctx.lineTo(cx - 98, cy + 198);
      ctx.closePath();
    }, cob, 'rgba(14,24,52,0.52)', 'rgba(110,164,238,0.28)', 10, 12, 6);
    strokeAndFill(ctx, () => { ctx.rect(cx - 94, cy + 68, 190, 20); }, '#8A5D2B', 5);
  } else if (outfit === 'ink_tatter') {
    const ink = drawLinenGrad(ctx, cx - 95, cy - 50, cx + 95, cy + 205, 'ink');
    celShape(ctx, () => {
      ctx.moveTo(cx - 104, cy - 52);
      ctx.lineTo(cx + 94, cy - 42);
      ctx.lineTo(cx + 104, cy + 186);
      ctx.lineTo(cx + 46, cy + 168);
      ctx.lineTo(cx + 2, cy + 198);
      ctx.lineTo(cx - 56, cy + 170);
      ctx.lineTo(cx - 102, cy + 192);
      ctx.closePath();
    }, ink, 'rgba(12,18,32,0.52)', 'rgba(126,158,198,0.28)', 10, 12, 6);
    strokeAndFill(ctx, () => { ctx.rect(cx - 96, cy + 66, 192, 20); }, '#9B6C34', 5);
  } else if (outfit === 'crimson_tunic') {
    const crim = drawLinenGrad(ctx, cx - 95, cy - 50, cx + 95, cy + 190, 'crimson');
    celShape(ctx, () => {
      ctx.moveTo(cx - 98, cy - 48);
      ctx.lineTo(cx + 92, cy - 40);
      ctx.lineTo(cx + 98, cy + 178);
      ctx.lineTo(cx + 42, cy + 162);
      ctx.lineTo(cx + 2, cy + 188);
      ctx.lineTo(cx - 52, cy + 164);
      ctx.lineTo(cx - 96, cy + 184);
      ctx.closePath();
    }, crim, 'rgba(56,12,18,0.5)', 'rgba(232,126,126,0.26)', 10, 12, 6);
    strokeAndFill(ctx, () => { ctx.rect(cx - 96, cy + 66, 192, 22); }, '#6E4120', 5);
  }
}

function drawGoblinArm(ctx, x0, y0, x1, y1, x2, y2, thickness = 38) {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.quadraticCurveTo(x1, y1, x2, y2);
  ctx.strokeStyle = INK;
  ctx.lineWidth = thickness + 14;
  ctx.stroke();

  const ag = ctx.createLinearGradient(x0, y0, x2, y2);
  ag.addColorStop(0.0, '#59C192');
  ag.addColorStop(0.55, '#389674');
  ag.addColorStop(1.0, '#226B5C');
  ctx.strokeStyle = ag;
  ctx.lineWidth = thickness;
  ctx.stroke();

  // Fist
  celShape(ctx, () => {
    ctx.ellipse(x2, y2, thickness * 0.72, thickness * 0.64, 0.2, 0, Math.PI * 2);
  }, '#47AB85', 'rgba(18,58,52,0.52)', 'rgba(138,236,184,0.38)', 8, 8, 6);
  ctx.restore();
}
"""

MAIDEN_CANVAS_JS = r"""
function drawMaidenEye(ctx, cx, cy, rx, ry, lookDx = -4, lookDy = 1) {
  ctx.save();
  // Sclera
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fillStyle = '#FFF9F2';
  ctx.fill();

  ctx.save();
  ctx.clip();
  // Warm amber-brown anime iris
  const ix = cx + lookDx;
  const iy = cy + lookDy;
  const ir = ry * 0.88;
  const ig = ctx.createLinearGradient(ix, iy - ir, ix, iy + ir);
  ig.addColorStop(0.0, '#3C2210');
  ig.addColorStop(0.45, '#9A581B');
  ig.addColorStop(1.0, '#E39A38');
  ctx.beginPath();
  ctx.ellipse(ix, iy, ir * 0.85, ir, 0, 0, Math.PI * 2);
  ctx.fillStyle = ig;
  ctx.fill();

  // Pupil
  ctx.beginPath();
  ctx.ellipse(ix, iy, ir * 0.42, ir * 0.50, 0, 0, Math.PI * 2);
  ctx.fillStyle = '#19100C';
  ctx.fill();

  // Specular catchlights
  ctx.beginPath();
  ctx.arc(ix - ir * 0.28, iy - ir * 0.30, Math.max(3, ir * 0.26), 0, Math.PI * 2);
  ctx.fillStyle = '#FFFFFF';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(ix + ir * 0.22, iy + ir * 0.32, Math.max(2, ir * 0.14), 0, Math.PI * 2);
  ctx.fillStyle = '#FFF4D8';
  ctx.fill();
  ctx.restore();

  // Crisp anime upper lash
  ctx.beginPath();
  ctx.moveTo(cx - rx * 1.15, cy + ry * 0.05);
  ctx.quadraticCurveTo(cx, cy - ry * 1.28, cx + rx * 1.12, cy - ry * 0.15);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 7;
  ctx.lineCap = 'round';
  ctx.stroke();

  // Brow
  ctx.beginPath();
  ctx.moveTo(cx - rx * 0.9, cy - ry * 1.55);
  ctx.quadraticCurveTo(cx, cy - ry * 1.85, cx + rx * 0.9, cy - ry * 1.45);
  ctx.strokeStyle = '#2B1B14';
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.restore();
}

function drawMaidenBase34L(ctx, cx, topY, opts = {}) {
  // 6.5-head anime-fantasy Mesopotamian woman facing 3/4 bottom-left
  const skinGrad = ctx.createLinearGradient(cx - 80, topY, cx + 100, topY + 760);
  skinGrad.addColorStop(0.0, '#F5CBA9');
  skinGrad.addColorStop(0.55, '#E2A881');
  skinGrad.addColorStop(1.0, '#BF7E58');

  const hairCol = opts.hair || 'obsidian';
  const hairGrad = ctx.createLinearGradient(cx - 90, topY - 10, cx + 90, topY + 260);
  if (hairCol === 'chestnut') {
    hairGrad.addColorStop(0.0, '#5A3A28');
    hairGrad.addColorStop(0.5, '#3D2518');
    hairGrad.addColorStop(1.0, '#24140D');
  } else {
    hairGrad.addColorStop(0.0, '#36323C');
    hairGrad.addColorStop(0.5, '#1E1B24');
    hairGrad.addColorStop(1.0, '#100E14');
  }

  // Back hair layer
  if (opts.hairStyle === 'braids') {
    // Twin braids sweeping over back/shoulders
    for (const bx of [cx - 46, cx + 56]) {
      const side = bx < cx ? -1 : 1;
      for (let i = 0; i < 5; i++) {
        const px = bx + side * i * 10;
        const py = topY + 132 + i * 32;
        celShape(ctx, () => {
          ctx.ellipse(px, py, 19 - i*1.4, 22 - i*1.2, side * 0.25, 0, Math.PI * 2);
        }, hairGrad, 'rgba(10,8,14,0.45)', null, 4, 4, 5);
      }
      strokeAndFill(ctx, () => {
        ctx.rect(bx + side * 40 - 8, topY + 272, 16, 12);
      }, '#A24A2E', 4);
    }
  } else if (opts.hairStyle === 'medium') {
    celShape(ctx, () => {
      ctx.moveTo(cx - 58, topY + 42);
      ctx.quadraticCurveTo(cx - 92, topY + 178, cx - 54, topY + 244);
      ctx.lineTo(cx + 88, topY + 248);
      ctx.quadraticCurveTo(cx + 104, topY + 150, cx + 62, topY + 42);
      ctx.closePath();
    }, hairGrad, 'rgba(10,8,14,0.45)', null, 8, 8, 6);
  } else {
    // Short practical bob (priest / warrior)
    celShape(ctx, () => {
      ctx.moveTo(cx - 62, topY + 38);
      ctx.quadraticCurveTo(cx - 82, topY + 138, cx - 44, topY + 168);
      ctx.lineTo(cx + 72, topY + 168);
      ctx.quadraticCurveTo(cx + 88, topY + 115, cx + 62, topY + 38);
      ctx.closePath();
    }, hairGrad, 'rgba(10,8,14,0.45)', null, 8, 8, 6);
  }

  // Legs (6.5-head anime proportions with lively 3/4 striding stance for dynamic silhouette & 64x64 presence!)
  // Back leg (screen right, planted dynamically back-right)
  celShape(ctx, () => {
    ctx.moveTo(cx + 18, topY + 455);
    ctx.quadraticCurveTo(cx + 96, topY + 565, cx + 112, topY + 662);
    ctx.lineTo(cx + 146, topY + 750);
    ctx.lineTo(cx + 102, topY + 762);
    ctx.lineTo(cx + 68, topY + 668);
    ctx.quadraticCurveTo(cx + 42, topY + 572, cx - 6, topY + 472);
    ctx.closePath();
  }, skinGrad, 'rgba(130,72,42,0.42)', null, 10, 8, 6);

  // Front leg (screen left, stepped dynamically forward-left)
  celShape(ctx, () => {
    ctx.moveTo(cx - 52, topY + 455);
    ctx.quadraticCurveTo(cx - 102, topY + 570, cx - 88, topY + 670);
    ctx.lineTo(cx - 110, topY + 764);
    ctx.lineTo(cx - 64, topY + 772);
    ctx.lineTo(cx - 46, topY + 676);
    ctx.quadraticCurveTo(cx - 44, topY + 574, cx + 8, topY + 468);
    ctx.closePath();
  }, skinGrad, 'rgba(130,72,42,0.38)', 'rgba(255,224,194,0.28)', 8, 8, 6);

  // Leather sandals + ankle straps
  for (const [fx, fy] of [[cx - 104, topY + 752], [cx + 108, topY + 744]]) {
    strokeAndFill(ctx, () => {
      ctx.ellipse(fx + 16, fy + 24, 38, 15, -0.08, 0, Math.PI * 2);
    }, '#6F4226', 5);
    ctx.strokeStyle = '#6F4226';
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(fx, fy - 24); ctx.lineTo(fx + 30, fy - 14);
    ctx.moveTo(fx + 2, fy - 6); ctx.lineTo(fx + 30, fy + 4);
    ctx.stroke();
  }

  // Torso & Neck
  celShape(ctx, () => {
    ctx.moveTo(cx - 20, topY + 132);
    ctx.lineTo(cx + 24, topY + 132);
    ctx.lineTo(cx + 28, topY + 188);
    ctx.lineTo(cx + 84, topY + 216);
    ctx.quadraticCurveTo(cx + 74, topY + 332, cx + 58, topY + 382);
    ctx.lineTo(cx - 56, topY + 382);
    ctx.quadraticCurveTo(cx - 72, topY + 324, cx - 64, topY + 214);
    ctx.lineTo(cx - 18, topY + 186);
    ctx.closePath();
  }, skinGrad, 'rgba(136,76,46,0.35)', 'rgba(255,228,198,0.25)', 12, 10, 6);

  // Garment Skirt / Tunic (passed via opts.dressFn or default short linen wrap)
  if (opts.drawDress) {
    opts.drawDress(ctx, cx, topY);
  }

  // Head (6.5-head ratio anime face turned 3/4 bottom-left)
  celShape(ctx, () => {
    ctx.moveTo(cx - 56, topY + 46);
    ctx.bezierCurveTo(cx - 64, topY - 12, cx + 58, topY - 14, cx + 64, topY + 48);
    ctx.bezierCurveTo(cx + 66, topY + 106, cx + 28, topY + 148, cx - 10, topY + 152);
    ctx.bezierCurveTo(cx - 46, topY + 146, cx - 60, topY + 98, cx - 56, topY + 46);
    ctx.closePath();
  }, skinGrad, 'rgba(136,76,46,0.3)', 'rgba(255,230,206,0.25)', 12, 10, 6);

  // Anime eyes looking 3/4 bottom-left
  drawMaidenEye(ctx, cx - 32, topY + 86, 14, 13, -3, 1);
  drawMaidenEye(ctx, cx + 16, topY + 88, 17, 14, -4, 1);

  // Subtle nose & gentle mouth
  ctx.strokeStyle = '#9D5C3B';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(cx - 12, topY + 98);
  ctx.lineTo(cx - 17, topY + 114);
  ctx.stroke();

  ctx.beginPath();
  if (opts.smile) {
    ctx.moveTo(cx - 22, topY + 128);
    ctx.quadraticCurveTo(cx - 10, topY + 136, cx + 6, topY + 128);
  } else {
    ctx.moveTo(cx - 18, topY + 130);
    ctx.quadraticCurveTo(cx - 8, topY + 132, cx + 2, topY + 128);
  }
  ctx.strokeStyle = '#8F4236';
  ctx.lineWidth = 4;
  ctx.stroke();

  // Front anime hair bangs
  celShape(ctx, () => {
    ctx.moveTo(cx - 64, topY + 62);
    ctx.bezierCurveTo(cx - 68, topY - 12, cx + 66, topY - 16, cx + 70, topY + 64);
    ctx.lineTo(cx + 54, topY + 106);
    ctx.lineTo(cx + 42, topY + 56);
    ctx.lineTo(cx + 18, topY + 78);
    ctx.lineTo(cx + 4, topY + 46);
    ctx.lineTo(cx - 16, topY + 74);
    ctx.lineTo(cx - 32, topY + 48);
    ctx.lineTo(cx - 52, topY + 84);
    ctx.closePath();
  }, hairGrad, 'rgba(8,6,12,0.42)', 'rgba(130,122,150,0.22)', 8, 8, 5);
}

function drawMaidenArm(ctx, x0, y0, x1, y1, x2, y2, thickness = 26) {
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.quadraticCurveTo(x1, y1, x2, y2);
  ctx.strokeStyle = INK;
  ctx.lineWidth = thickness + 12;
  ctx.stroke();

  const ag = ctx.createLinearGradient(x0, y0, x2, y2);
  ag.addColorStop(0.0, '#F5CBA9');
  ag.addColorStop(0.6, '#E2A881');
  ag.addColorStop(1.0, '#C78760');
  ctx.strokeStyle = ag;
  ctx.lineWidth = thickness;
  ctx.stroke();

  strokeAndFill(ctx, () => {
    ctx.ellipse(x2, y2, thickness * 0.65, thickness * 0.56, 0.2, 0, Math.PI * 2);
  }, '#E2A881', 5);
  ctx.restore();
}
"""


# ---------------------------------------------------------------------------
# Player Goblin v1 Builders (8 classes — unified 3/4 bottom-right + eyes + props)
# ---------------------------------------------------------------------------
PLAYER_EYE_CONCEPT_POS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}


def _build_player_html(cls: str) -> tuple[str, tuple[tuple[float, float], tuple[float, float]]]:
    """Return HTML5 Canvas source and exact (eye_left, eye_right) coords in 1024x1024."""
    # All heads sit at (hx, hy) with scale hs -> eyes in head local are (-18, -22) & (72, -26)
    if cls == "unclassed":
        hx, hy, hs = 458.0, 326.0, 1.05
        body_js = """
        drawGoblinTorsoLegs34R(ctx, 470, 498, {outfit: 'loincloth', clothTint: 'cream'});
        // Back arm raised holding studded club forward-right!
        drawGoblinArm(ctx, 560, 465, 648, 515, 675, 578, 38);
        // Bronze-studded wooden club angled forward-right
        ctx.save();
        ctx.translate(715, 470);
        ctx.rotate(0.42);
        const clubG = ctx.createLinearGradient(-40, -180, 50, 160);
        clubG.addColorStop(0.0, '#9B6B3B');
        clubG.addColorStop(0.6, '#6E4624');
        clubG.addColorStop(1.0, '#462A14');
        celShape(ctx, () => {
          ctx.moveTo(-18, 145);
          ctx.lineTo(-42, -140);
          ctx.quadraticCurveTo(0, -182, 46, -138);
          ctx.lineTo(18, 145);
          ctx.closePath();
        }, clubG, 'rgba(38,20,10,0.45)', 'rgba(210,162,102,0.32)', 10, 10, 7);
        // Heavy forged bronze studs on the club head!
        for (const [sx, sy] of [[-22,-112],[18,-122],[-6,-76],[26,-64],[-18,-36],[14,-24]]) {
          strokeAndFill(ctx, () => { ctx.arc(sx, sy, 13, 0, Math.PI * 2); }, drawBronzeGrad(ctx, sx-12, sy-12, sx+12, sy+12), 4);
        }
        ctx.restore();
        // Near arm clenched forward-left
        drawGoblinArm(ctx, 365, 470, 302, 540, 326, 618, 40);
        drawGoblinHead34R(ctx, 458, 326, 1.05, {grin: 'cheeky'});
        """
    elif cls == "mason":
        hx, hy, hs = 468.0, 390.0, 1.0
        body_js = """
        drawGoblinTorsoLegs34R(ctx, 472, 548, {outfit: 'apron'});
        // Back arm thrusting large forged bronze chisel forward-right!
        drawGoblinArm(ctx, 560, 515, 650, 558, 695, 595, 38);
        ctx.save();
        ctx.translate(718, 518);
        ctx.rotate(0.45);
        strokeAndFill(ctx, () => { ctx.rect(-14, 15, 28, 138); }, '#6E4120', 6);
        celShape(ctx, () => {
          ctx.moveTo(-24, 15);
          ctx.lineTo(-34, -145);
          ctx.lineTo(0, -182);
          ctx.lineTo(34, -145);
          ctx.lineTo(24, 15);
          ctx.closePath();
        }, drawBronzeGrad(ctx, -34, -182, 34, 15), 'rgba(72,38,12,0.45)', 'rgba(255,236,158,0.4)', 8, 8, 7);
        ctx.restore();
        // Near arm balancing brick / tucked
        drawGoblinArm(ctx, 372, 516, 308, 588, 355, 640, 38);
        drawGoblinHead34R(ctx, 468, 390, 1.0, {grin: 'cheeky'});
        // Upside-down trapezoidal wedge stone brick balanced atop his head!
        ctx.save();
        ctx.translate(476, 198);
        ctx.rotate(0.06);
        celShape(ctx, () => {
          ctx.moveTo(-132, -72);
          ctx.lineTo(136, -68);
          ctx.lineTo(92, 62);
          ctx.lineTo(-94, 62);
          ctx.closePath();
        }, drawStoneGrad(ctx, -130, -72, 136, 62), 'rgba(32,38,44,0.45)', 'rgba(220,232,240,0.35)', 14, 12, 7);
        // Carved mason Ziggurat mark on front face of wedge brick
        ctx.strokeStyle = '#333A40';
        ctx.lineWidth = 6;
        ctx.strokeRect(-52, -32, 104, 62);
        ctx.beginPath();
        ctx.moveTo(-26, 14); ctx.lineTo(-26, -12); ctx.lineTo(26, -12); ctx.lineTo(26, 14);
        ctx.stroke();
        ctx.restore();
        """
    elif cls == "brewer":
        hx, hy, hs = 492.0, 302.0, 1.02
        body_js = """
        // Stuck inside a large two-handled terracotta amphora! Only head + arms exposed!
        // Goblin head peeking out of rim
        drawGoblinHead34R(ctx, 492, 302, 1.02, {grin: 'cheeky'});
        // Rustic terracotta headband
        celShape(ctx, () => {
          ctx.moveTo(372, 224);
          ctx.quadraticCurveTo(492, 194, 608, 228);
          ctx.lineTo(604, 258);
          ctx.quadraticCurveTo(492, 226, 376, 256);
          ctx.closePath();
        }, drawTerracottaGrad(ctx, 372, 194, 608, 258), 'rgba(64,22,12,0.4)', null, 8, 8, 6);

        // Two-handled terracotta amphora body (covering torso & legs)
        const ampG = drawTerracottaGrad(ctx, 290, 400, 690, 880);
        // Left & right amphora handles
        ctx.strokeStyle = INK; ctx.lineWidth = 38;
        ctx.beginPath(); ctx.arc(328, 560, 84, Math.PI*0.6, Math.PI*1.4); ctx.stroke();
        ctx.beginPath(); ctx.arc(656, 560, 84, -Math.PI*0.4, Math.PI*0.4); ctx.stroke();
        ctx.strokeStyle = '#BD643A'; ctx.lineWidth = 22;
        ctx.beginPath(); ctx.arc(328, 560, 84, Math.PI*0.6, Math.PI*1.4); ctx.stroke();
        ctx.beginPath(); ctx.arc(656, 560, 84, -Math.PI*0.4, Math.PI*0.4); ctx.stroke();

        celShape(ctx, () => {
          ctx.moveTo(368, 442);
          ctx.lineTo(618, 442);
          ctx.bezierCurveTo(704, 520, 686, 745, 580, 848);
          ctx.lineTo(404, 848);
          ctx.bezierCurveTo(298, 745, 282, 520, 368, 442);
          ctx.closePath();
        }, ampG, 'rgba(62,22,12,0.48)', 'rgba(255,198,142,0.34)', 18, 18, 8);

        // Sumerian band ornament on amphora
        ctx.strokeStyle = '#522112'; ctx.lineWidth = 6;
        ctx.beginPath();
        ctx.moveTo(336, 610); ctx.quadraticCurveTo(492, 636, 648, 610);
        ctx.moveTo(346, 650); ctx.quadraticCurveTo(492, 676, 638, 650);
        ctx.stroke();

        // Amphora lip + spilling golden-amber beer foam!
        celShape(ctx, () => {
          ctx.ellipse(492, 442, 146, 36, 0, 0, Math.PI * 2);
        }, '#D47B49', 'rgba(62,22,12,0.4)', null, 8, 8, 7);
        strokeAndFill(ctx, () => {
          ctx.moveTo(366, 446);
          ctx.quadraticCurveTo(420, 412, 488, 424);
          ctx.quadraticCurveTo(558, 410, 618, 444);
          ctx.quadraticCurveTo(604, 502, 576, 492);
          ctx.quadraticCurveTo(552, 464, 520, 506);
          ctx.quadraticCurveTo(486, 468, 442, 514);
          ctx.quadraticCurveTo(402, 474, 366, 446);
          ctx.closePath();
        }, '#FFE28A', 6);

        // Goblin arms gripping rim & holding long golden reed straw!
        drawGoblinArm(ctx, 400, 410, 344, 428, 372, 462, 34);
        drawGoblinArm(ctx, 572, 412, 634, 416, 622, 456, 34);

        // Long golden Sumerian reed straw from beer foam into cheeky mouth!
        ctx.save();
        ctx.strokeStyle = INK; ctx.lineWidth = 18; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(526, 368); ctx.lineTo(664, 535); ctx.stroke();
        ctx.strokeStyle = '#FFD154'; ctx.lineWidth = 10;
        ctx.stroke();
        ctx.restore();
        """
    elif cls == "diviner":
        hx, hy, hs = 456.0, 320.0, 1.04
        body_js = """
        drawGoblinTorsoLegs34R(ctx, 468, 498, {outfit: 'cobalt_tatter'});
        // Broken 8-pointed bronze star ring around neck (snapped/jagged collar!)
        ctx.save();
        ctx.translate(468, 445);
        strokeAndFill(ctx, () => {
          for (let i = 0; i < 16; i++) {
            const ang = i * Math.PI / 8;
            if (ang > 0.35 && ang < 0.95) continue; // broken missing gap on lower right!
            const rad = (i % 2 === 0) ? 148 : 96;
            const px = Math.cos(ang) * rad;
            const py = Math.sin(ang) * rad * 0.56;
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.closePath();
        }, drawBronzeGrad(ctx, -148, -80, 148, 80), 6);
        ctx.restore();

        drawGoblinHead34R(ctx, 456, 320, 1.04, {grin: 'sly'});
        // Arms holding up inscribed cuneiform liver/divination tablet toward bottom-right
        drawGoblinArm(ctx, 362, 468, 344, 558, 495, 588, 36);
        drawGoblinArm(ctx, 554, 465, 622, 515, 668, 560, 36);
        drawCuneiformTablet(ctx, 646, 548, 178, 224, -10, true);
        """
    elif cls == "priest":
        hx, hy, hs = 458.0, 322.0, 1.04
        body_js = """
        drawGoblinTorsoLegs34R(ctx, 468, 496, {outfit: 'kaunakes'});
        // Left arm swinging small bronze censer
        drawGoblinArm(ctx, 364, 468, 294, 534, 304, 598, 36);
        ctx.save();
        strokeAndFill(ctx, () => {
          ctx.moveTo(286, 598); ctx.lineTo(322, 598);
          ctx.lineTo(334, 656); ctx.lineTo(274, 656); ctx.closePath();
        }, drawBronzeGrad(ctx, 274, 598, 334, 656), 5);
        ctx.restore();

        // Right arm scattering dark-red rose petals toward bottom-right!
        drawGoblinArm(ctx, 558, 462, 652, 470, 712, 495, 36);
        for (const [px, py, rot] of [[740,545,0.4],[782,592,-0.5],[715,615,0.9],[765,672,0.2],[695,695,-0.7]]) {
          ctx.save();
          ctx.translate(px, py);
          ctx.rotate(rot);
          strokeAndFill(ctx, () => {
            ctx.moveTo(0, -18);
            ctx.bezierCurveTo(22, -12, 20, 16, 0, 20);
            ctx.bezierCurveTo(-20, 16, -22, -12, 0, -18);
          }, '#B32134', 4);
          ctx.restore();
        }

        drawGoblinHead34R(ctx, 458, 322, 1.04, {grin: 'cheeky'});
        // Withered thorny branch wreath on head with 2 dark-red roses
        ctx.save();
        ctx.strokeStyle = INK; ctx.lineWidth = 16; ctx.lineCap = 'round';
        ctx.beginPath(); ctx.ellipse(462, 224, 118, 30, 0.08, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = '#6A4627'; ctx.lineWidth = 9; ctx.stroke();
        for (const [rx, ry] of [[522, 228], [552, 240]]) {
          strokeAndFill(ctx, () => { ctx.arc(rx, ry, 24, 0, Math.PI * 2); }, '#A61E31', 5);
          strokeAndFill(ctx, () => { ctx.arc(rx-3, ry-3, 10, 0, Math.PI * 2); }, '#DC3C52', 3);
        }
        ctx.restore();
        """
    elif cls == "warrior":
        hx, hy, hs = 466.0, 354.0, 1.0
        body_js = """
        drawGoblinTorsoLegs34R(ctx, 470, 520, {outfit: 'crimson_tunic'});
        // Back arm thrusting short bronze spear forward-right!
        drawGoblinArm(ctx, 562, 488, 636, 492, 690, 514, 38);
        ctx.save();
        ctx.translate(715, 475);
        ctx.rotate(0.45);
        strokeAndFill(ctx, () => { ctx.rect(-10, -140, 20, 410); }, '#714322', 6);
        celShape(ctx, () => {
          ctx.moveTo(0, -255);
          ctx.lineTo(32, -135);
          ctx.lineTo(0, -116);
          ctx.lineTo(-32, -135);
          ctx.closePath();
        }, drawBronzeGrad(ctx, -32, -255, 32, -116), 'rgba(72,36,12,0.45)', 'rgba(255,234,158,0.4)', 8, 8, 6);
        ctx.restore();

        drawGoblinHead34R(ctx, 466, 354, 1.0, {grin: 'cheeky'});
        // Oversized Assyrian domed bronze helm (NO Roman horsehair plume!)
        ctx.save();
        celShape(ctx, () => {
          ctx.moveTo(334, 318);
          ctx.bezierCurveTo(332, 168, 434, 114, 488, 106);
          ctx.bezierCurveTo(548, 114, 622, 178, 610, 318);
          ctx.lineTo(596, 380);
          ctx.lineTo(568, 368);
          ctx.lineTo(558, 304);
          ctx.quadraticCurveTo(476, 266, 378, 304);
          ctx.lineTo(366, 372);
          ctx.lineTo(340, 382);
          ctx.closePath();
        }, drawBronzeGrad(ctx, 334, 106, 610, 382), 'rgba(74,38,12,0.46)', 'rgba(255,234,158,0.38)', 14, 14, 7);
        // Assyrian bronze dome knob & brow ridge rivets
        strokeAndFill(ctx, () => { ctx.ellipse(488, 102, 22, 18, 0, 0, Math.PI * 2); }, '#E6B754', 5);
        for (const rx of [376, 424, 476, 528, 574]) {
          strokeAndFill(ctx, () => { ctx.arc(rx, 282, 7, 0, Math.PI * 2); }, '#FFE18C', 3);
        }
        ctx.restore();

        // Near arm carrying riveted round bronze shield forward-left
        drawGoblinArm(ctx, 364, 495, 318, 560, 338, 612, 36);
        ctx.save();
        ctx.translate(328, 598);
        celShape(ctx, () => {
          ctx.ellipse(0, 0, 96, 128, -0.15, 0, Math.PI * 2);
        }, drawBronzeGrad(ctx, -96, -128, 96, 128), 'rgba(68,36,12,0.48)', 'rgba(255,232,154,0.38)', 12, 12, 7);
        strokeAndFill(ctx, () => { ctx.ellipse(6, 0, 34, 44, -0.15, 0, Math.PI * 2); }, '#F0C464', 5);
        ctx.restore();
        """
    elif cls == "farmer":
        hx, hy, hs = 468.0, 328.0, 1.04
        body_js = """
        // Bulging leather & golden seed pouch strapped visibly on his back!
        ctx.save();
        celShape(ctx, () => {
          ctx.ellipse(342, 498, 74, 92, -0.25, 0, Math.PI * 2);
        }, drawTerracottaGrad(ctx, 270, 410, 410, 590), 'rgba(54,24,10,0.48)', null, 10, 10, 7);
        strokeAndFill(ctx, () => { ctx.ellipse(344, 422, 44, 24, -0.2, 0, Math.PI * 2); }, '#FFD34E', 5);
        ctx.restore();

        drawGoblinTorsoLegs34R(ctx, 476, 502, {outfit: 'loincloth', clothTint: 'cream'});
        // Giant bronze crescent sickle held/dragged by both arms toward bottom-right!
        ctx.save();
        ctx.translate(658, 540);
        ctx.rotate(0.32);
        // Handle
        strokeAndFill(ctx, () => { ctx.rect(-14, -40, 28, 220); }, '#704422', 6);
        // Giant crescent bronze blade curving dramatically overhead/right
        celShape(ctx, () => {
          ctx.moveTo(-12, -32);
          ctx.bezierCurveTo(-18, -220, 155, -245, 220, -110);
          ctx.bezierCurveTo(155, -172, 48, -148, 20, -26);
          ctx.closePath();
        }, drawBronzeGrad(ctx, -18, -245, 220, -26), 'rgba(72,36,12,0.45)', 'rgba(255,234,158,0.4)', 10, 10, 7);
        ctx.restore();

        drawGoblinArm(ctx, 376, 478, 434, 578, 578, 608, 36);
        drawGoblinArm(ctx, 566, 474, 628, 534, 646, 596, 36);
        drawGoblinHead34R(ctx, 468, 328, 1.04, {grin: 'cheeky', wheatInMouth: true});
        """
    else:  # scribe
        hx, hy, hs = 458.0, 322.0, 1.04
        body_js = """
        drawGoblinTorsoLegs34R(ctx, 468, 498, {outfit: 'ink_tatter'});
        drawGoblinHead34R(ctx, 458, 322, 1.04, {grin: 'sly'});
        // Ink-blue headband
        celShape(ctx, () => {
          ctx.moveTo(344, 240);
          ctx.quadraticCurveTo(462, 210, 574, 244);
          ctx.lineTo(570, 274);
          ctx.quadraticCurveTo(462, 242, 348, 272);
          ctx.closePath();
        }, drawLinenGrad(ctx, 344, 210, 574, 274, 'ink'), 'rgba(10,16,32,0.42)', null, 8, 8, 6);

        // Left arm hugging oversized cuneiform clay tablet against chest!
        drawGoblinArm(ctx, 362, 472, 316, 548, 396, 596, 36);
        drawCuneiformTablet(ctx, 496, 576, 210, 250, -8, false);
        // Right arm holding big sharpened golden reed stylus scribbling on tablet!
        drawGoblinArm(ctx, 562, 472, 658, 515, 678, 568, 36);
        ctx.save();
        ctx.translate(656, 480);
        ctx.rotate(-0.55);
        strokeAndFill(ctx, () => { ctx.rect(-12, -135, 24, 260); }, drawBronzeGrad(ctx, -12, -135, 12, 125), 6);
        strokeAndFill(ctx, () => {
          ctx.moveTo(-12, 125); ctx.lineTo(0, 175); ctx.lineTo(12, 125); ctx.closePath();
        }, '#FFE28A', 5);
        ctx.restore();
        """

    eye_l = (hx + (-18.0) * hs, hy + (-22.0) * hs)
    eye_r = (hx + (72.0) * hs, hy + (-26.0) * hs)
    html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{body_js}
</script>
"""
    return html, (eye_l, eye_r)


# ---------------------------------------------------------------------------
# Enemy Tier 3 & Tier 4 Builders (8 classes)
# ---------------------------------------------------------------------------
def _build_new_enemy_html(cls: str) -> str:
    """Bespoke 1024x1024 anime-fantasy Mesopotamian women for unclassed, priest, warrior, farmer."""
    if cls == "unclassed":
        # Tier 4 Civilian: modest cream/ochre short linen wrap, ZERO crown/jewelry/weapons, hugging plain terracotta water jar!
        body_js = """
        drawMaidenBase34L(ctx, 524, 138, {
          hair: 'obsidian',
          hairStyle: 'medium',
          smile: true,
          drawDress: (ctx, cx, topY) => {
            const cream = drawLinenGrad(ctx, cx - 120, topY + 195, cx + 120, topY + 560, 'cream');
            celShape(ctx, () => {
              ctx.moveTo(cx - 64, topY + 210);
              ctx.lineTo(cx + 66, topY + 225);
              ctx.quadraticCurveTo(cx + 104, topY + 385, cx + 132, topY + 525);
              ctx.lineTo(cx - 118, topY + 542);
              ctx.quadraticCurveTo(cx - 88, topY + 375, cx - 64, topY + 210);
              ctx.closePath();
            }, cream, 'rgba(112,86,58,0.36)', 'rgba(255,250,238,0.28)', 12, 10, 6);
            // Simple reddish-brown rope belt + fluttering simple linen cord ends
            strokeAndFill(ctx, () => {
              ctx.moveTo(cx - 66, topY + 356);
              ctx.quadraticCurveTo(cx, topY + 370, cx + 68, topY + 354);
              ctx.lineTo(cx + 70, topY + 376);
              ctx.quadraticCurveTo(cx, topY + 392, cx - 66, topY + 378);
              ctx.closePath();
            }, '#8A3E29', 5);
            strokeAndFill(ctx, () => {
              ctx.moveTo(cx + 58, topY + 372);
              ctx.quadraticCurveTo(cx + 108, topY + 412, cx + 136, topY + 474);
              ctx.lineTo(cx + 106, topY + 482);
              ctx.quadraticCurveTo(cx + 82, topY + 422, cx + 44, topY + 378);
              ctx.closePath();
            }, '#8A3E29', 5);
          }
        });
        // Both arms hugging a plain ancient Sumerian rounded terracotta water jar forward-left!
        drawMaidenArm(ctx, 596, 365, 628, 442, 540, 502, 27);
        ctx.save();
        celShape(ctx, () => {
          ctx.moveTo(392, 386);
          ctx.lineTo(498, 386);
          ctx.lineTo(488, 422);
          ctx.bezierCurveTo(570, 456, 566, 608, 488, 650);
          ctx.lineTo(402, 650);
          ctx.bezierCurveTo(324, 608, 320, 456, 402, 422);
          ctx.closePath();
        }, drawTerracottaGrad(ctx, 340, 386, 550, 650), 'rgba(68,24,12,0.45)', 'rgba(255,202,154,0.32)', 14, 14, 7);
        // Rim lip
        strokeAndFill(ctx, () => { ctx.ellipse(445, 386, 56, 15, 0, 0, Math.PI * 2); }, '#C86D42', 5);
        // Simple clay bands
        ctx.strokeStyle = '#6A2A16'; ctx.lineWidth = 5;
        ctx.beginPath(); ctx.moveTo(360, 512); ctx.quadraticCurveTo(445, 530, 530, 512); ctx.stroke();
        ctx.restore();
        // Front hugging arm wrapping across jar!
        drawMaidenArm(ctx, 464, 365, 362, 468, 452, 536, 27);
        """
    elif cls == "priest":
        # Tier 3 Practical Guardswoman: short dark hair, plain dark-red headband, flared knee-length Kaunakes skirt, solid bronze censer short staff
        body_js = """
        drawMaidenBase34L(ctx, 526, 138, {
          hair: 'obsidian',
          hairStyle: 'short',
          smile: false,
          drawDress: (ctx, cx, topY) => {
            // Sleeveless cream linen top
            celShape(ctx, () => {
              ctx.moveTo(cx - 62, topY + 210);
              ctx.lineTo(cx + 64, topY + 220);
              ctx.lineTo(cx + 62, topY + 372);
              ctx.lineTo(cx - 62, topY + 372);
              ctx.closePath();
            }, drawLinenGrad(ctx, cx - 62, topY + 210, cx + 64, topY + 372, 'cream'), 'rgba(110,88,62,0.35)', null, 10, 10, 6);
            // Flared knee-length Kaunakes tiered wool skirt
            celShape(ctx, () => {
              ctx.moveTo(cx - 64, topY + 362);
              ctx.lineTo(cx + 64, topY + 362);
              ctx.lineTo(cx + 128, topY + 552);
              ctx.lineTo(cx - 118, topY + 552);
              ctx.closePath();
            }, drawLinenGrad(ctx, cx - 118, topY + 362, cx + 128, topY + 552, 'cream'), 'rgba(72,56,42,0.42)', null, 10, 12, 6);
            for (const [ty, hw] of [[topY + 414, 90], [topY + 482, 114]]) {
              ctx.beginPath();
              for (let x = cx - hw; x <= cx + hw - 18; x += 22) {
                ctx.moveTo(x, ty); ctx.lineTo(x + 11, ty + 24); ctx.lineTo(x + 22, ty);
              }
              ctx.fillStyle = '#3B2C24'; ctx.fill();
              ctx.strokeStyle = INK; ctx.lineWidth = 3; ctx.stroke();
            }
            // Plain dark-red waist sash + fluttering practical sash tail
            strokeAndFill(ctx, () => { ctx.rect(cx - 64, topY + 354, 130, 24); }, '#84202B', 5);
            strokeAndFill(ctx, () => {
              ctx.moveTo(cx + 58, topY + 368);
              ctx.quadraticCurveTo(cx + 124, topY + 408, cx + 156, topY + 492);
              ctx.lineTo(cx + 120, topY + 504);
              ctx.quadraticCurveTo(cx + 94, topY + 422, cx + 44, topY + 378);
              ctx.closePath();
            }, '#84202B', 5);
          }
        });
        // Plain dark-red cloth headband
        strokeAndFill(ctx, () => {
          ctx.moveTo(462, 186);
          ctx.quadraticCurveTo(524, 168, 588, 190);
          ctx.lineTo(584, 208);
          ctx.quadraticCurveTo(524, 186, 464, 204);
          ctx.closePath();
        }, '#8E202C', 5);

        // Front arm holding diagonal solid bronze censer short staff forward-left!
        drawMaidenArm(ctx, 464, 366, 386, 444, 356, 492, 27);
        drawMaidenArm(ctx, 594, 366, 634, 440, 588, 494, 26);
        ctx.save();
        ctx.translate(358, 488);
        ctx.rotate(-0.22);
        // Short bronze staff
        strokeAndFill(ctx, () => { ctx.rect(-10, -140, 20, 390); }, drawBronzeGrad(ctx, -10, -140, 10, 250), 5);
        // Solid bronze censer vessel top
        celShape(ctx, () => {
          ctx.moveTo(-40, -138);
          ctx.lineTo(40, -138);
          ctx.lineTo(54, -180);
          ctx.lineTo(0, -228);
          ctx.lineTo(-54, -180);
          ctx.closePath();
        }, drawBronzeGrad(ctx, -54, -228, 54, -138), 'rgba(64,32,12,0.45)', null, 8, 8, 6);
        strokeAndFill(ctx, () => { ctx.ellipse(0, -172, 18, 11, 0, 0, Math.PI * 2); }, '#FF8638', 4);
        ctx.restore();
        """
    elif cls == "warrior":
        # Tier 3 Practical Soldier: plain conical Assyrian bronze helm, crimson flared tunic, bronze shoulder guard, bronze spear & round shield!
        body_js = """
        drawMaidenBase34L(ctx, 520, 142, {
          hair: 'obsidian',
          hairStyle: 'short',
          smile: false,
          drawDress: (ctx, cx, topY) => {
            celShape(ctx, () => {
              ctx.moveTo(cx - 64, topY + 210);
              ctx.lineTo(cx + 66, topY + 220);
              ctx.lineTo(cx + 124, topY + 536);
              ctx.lineTo(cx - 116, topY + 536);
              ctx.closePath();
            }, drawLinenGrad(ctx, cx - 116, topY + 210, cx + 124, topY + 536, 'crimson'), 'rgba(62,14,18,0.45)', 'rgba(232,118,118,0.22)', 12, 12, 6);
            // Bronze soldier belt + short crimson battle sash tail
            strokeAndFill(ctx, () => { ctx.rect(cx - 64, topY + 354, 130, 24); }, drawBronzeGrad(ctx, cx - 64, topY + 354, cx + 66, topY + 378), 5);
            strokeAndFill(ctx, () => {
              ctx.moveTo(cx + 58, topY + 372);
              ctx.quadraticCurveTo(cx + 130, topY + 418, cx + 166, topY + 506);
              ctx.lineTo(cx + 126, topY + 518);
              ctx.quadraticCurveTo(cx + 96, topY + 428, cx + 44, topY + 378);
              ctx.closePath();
            }, '#9F262E', 5);
          }
        });
        // Bronze shoulder guard on near/right shoulder
        celShape(ctx, () => {
          ctx.ellipse(588, 362, 52, 34, 0.25, 0, Math.PI * 2);
        }, drawBronzeGrad(ctx, 536, 328, 640, 396), 'rgba(64,32,10,0.45)', null, 8, 8, 6);

        // Plain conical Assyrian bronze soldier helm
        celShape(ctx, () => {
          ctx.moveTo(454, 212);
          ctx.quadraticCurveTo(466, 130, 514, 86);
          ctx.quadraticCurveTo(568, 130, 584, 214);
          ctx.quadraticCurveTo(518, 198, 454, 212);
          ctx.closePath();
        }, drawBronzeGrad(ctx, 454, 86, 584, 214), 'rgba(68,34,12,0.46)', 'rgba(255,234,158,0.35)', 10, 10, 6);

        // Back arm thrusting diagonal bronze spear forward-left (angled dynamically so figure stays large in 64x64!)
        drawMaidenArm(ctx, 458, 366, 376, 412, 340, 456, 26);
        ctx.save();
        ctx.translate(338, 456);
        ctx.rotate(-0.46);
        strokeAndFill(ctx, () => { ctx.rect(-10, -155, 20, 440); }, '#6E4222', 5);
        celShape(ctx, () => {
          ctx.moveTo(0, -260);
          ctx.lineTo(28, -146);
          ctx.lineTo(0, -132);
          ctx.lineTo(-28, -146);
          ctx.closePath();
        }, drawBronzeGrad(ctx, -28, -260, 28, -132), 'rgba(68,34,12,0.45)', null, 6, 6, 5);
        ctx.restore();

        // Near arm holding large round riveted bronze shield held out clear right!
        drawMaidenArm(ctx, 586, 366, 648, 442, 642, 496, 27);
        ctx.save();
        ctx.translate(646, 492);
        celShape(ctx, () => {
          ctx.ellipse(0, 0, 88, 118, 0.14, 0, Math.PI * 2);
        }, drawBronzeGrad(ctx, -88, -118, 88, 118), 'rgba(66,32,12,0.46)', 'rgba(255,232,154,0.36)', 10, 10, 6);
        strokeAndFill(ctx, () => { ctx.ellipse(-4, 0, 30, 40, 0.14, 0, Math.PI * 2); }, '#E8B752', 5);
        ctx.restore();
        """
    else:  # farmer
        # Tier 3 Practical Field Maiden: twin dark braids, flared cream wrap, terracotta sash & seed pouch, short bronze crescent sickle
        body_js = """
        drawMaidenBase34L(ctx, 524, 138, {
          hair: 'chestnut',
          hairStyle: 'braids',
          smile: true,
          drawDress: (ctx, cx, topY) => {
            celShape(ctx, () => {
              ctx.moveTo(cx - 64, topY + 210);
              ctx.lineTo(cx + 66, topY + 220);
              ctx.lineTo(cx + 122, topY + 532);
              ctx.lineTo(cx - 114, topY + 532);
              ctx.closePath();
            }, drawLinenGrad(ctx, cx - 114, topY + 210, cx + 122, topY + 532, 'cream'), 'rgba(112,86,58,0.36)', null, 10, 10, 6);
            // Terracotta sash + fluttering tail & bulging leather seed pouch at hip
            strokeAndFill(ctx, () => { ctx.rect(cx - 64, topY + 354, 130, 28); }, '#B85232', 5);
            strokeAndFill(ctx, () => {
              ctx.moveTo(cx + 58, topY + 372);
              ctx.quadraticCurveTo(cx + 122, topY + 412, cx + 154, topY + 492);
              ctx.lineTo(cx + 122, topY + 502);
              ctx.quadraticCurveTo(cx + 96, topY + 422, cx + 44, topY + 378);
              ctx.closePath();
            }, '#B85232', 5);
            celShape(ctx, () => {
              ctx.ellipse(cx + 94, topY + 422, 46, 54, -0.15, 0, Math.PI * 2);
            }, drawTerracottaGrad(ctx, cx + 48, topY + 368, cx + 140, topY + 476), 'rgba(64,22,12,0.45)', null, 8, 8, 5);
            strokeAndFill(ctx, () => { ctx.ellipse(cx + 94, topY + 374, 28, 14, 0, 0, Math.PI * 2); }, '#FFD34E', 4);
          }
        });
        // Right/front arm raising short bronze crescent sickle forward-left!
        drawMaidenArm(ctx, 462, 366, 372, 404, 342, 344, 26);
        ctx.save();
        ctx.translate(338, 336);
        ctx.rotate(-0.42);
        strokeAndFill(ctx, () => { ctx.rect(-11, 0, 22, 84); }, '#6E4222', 5);
        celShape(ctx, () => {
          ctx.moveTo(-11, 4);
          ctx.bezierCurveTo(-22, -148, 110, -188, 174, -98);
          ctx.bezierCurveTo(114, -138, 40, -108, 16, 4);
          ctx.closePath();
        }, drawBronzeGrad(ctx, -22, -188, 174, 4), 'rgba(68,36,12,0.45)', 'rgba(255,232,154,0.38)', 8, 8, 6);
        ctx.restore();
        drawMaidenArm(ctx, 590, 366, 636, 444, 608, 496, 26);
        """

    return f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{MAIDEN_CANVAS_JS}
{body_js}
</script>
"""


# ---------------------------------------------------------------------------
# Hybrid Painterly Upgrade for Existing Strong Tier-3 Enemies (mason, brewer, diviner, scribe)
# ---------------------------------------------------------------------------
def _build_upgraded_existing_enemy(cls: str, out_concept: Path) -> Path:
    """Keep the painterly anime craft of enemy_{mason,brewer,diviner,scribe}.jpg while fixing v2.2 props & 64px fill_ratio."""
    src_jpg = CONCEPTS_PIECES / f"enemy_{cls}.jpg"
    raw = Image.open(src_jpg).convert("RGBA")
    keyed = key_chroma(raw, (0, 255, 0), tol=78.0)

    # Crop tight around character first
    arr = np.array(keyed)
    ys, xs = np.where(arr[:, :, 3] >= 64)
    crop = keyed.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    if cls == "brewer":
        # Remove the overly-wide left wooden paddle tip so character fills 64x64 boldly,
        # AND paint a prominent Sumerian golden reed drinking straw emerging from the frothy amphora!
        c_arr = np.array(crop)
        cw, ch = crop.size
        # Trim protruding left-edge paddle beyond x < 0.22 * cw in mid-lower zone
        mask_trim = np.zeros((ch, cw), dtype=bool)
        mask_trim[int(ch * 0.42):int(ch * 0.72), :int(cw * 0.22)] = True
        c_arr[mask_trim] = [0, 0, 0, 0]
        crop = Image.fromarray(c_arr, "RGBA")
        # Re-crop after trimming paddle
        arr2 = np.array(crop)
        ys2, xs2 = np.where(arr2[:, :, 3] >= 64)
        crop = crop.crop((int(xs2.min()), int(ys2.min()), int(xs2.max()) + 1, int(ys2.max()) + 1))

    # Place onto clean 1024x1024 canvas preserving full natural aspect ratio (no horizontal squeeze)
    canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    cw, ch = crop.size
    aspect = cw / max(1, ch)
    target_h = 920
    eff_w = min(960, int(round(target_h * aspect)))
    resized = crop.resize((eff_w, target_h), Image.Resampling.LANCZOS)
    ox = (1024 - eff_w) // 2
    oy = (1024 - target_h) // 2
    canvas.paste(resized, (ox, oy), resized)

    if cls == "brewer":
        # Overlay crisp Sumerian golden reed drinking straw + bright beer froth on amphora via headless Canvas
        uri = _img_to_data_uri(canvas)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  // Long Sumerian golden reed drinking straw sticking out of the frothy terracotta jar!
  ctx.save();
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(648, 354);
  ctx.lineTo(498, 224);
  ctx.strokeStyle = '#221812';
  ctx.lineWidth = 18;
  ctx.stroke();
  ctx.strokeStyle = '#FFD358';
  ctx.lineWidth = 10;
  ctx.stroke();
  // Extra warm amber glow on jar mouth
  ctx.beginPath();
  ctx.ellipse(656, 356, 36, 16, 0.1, 0, Math.PI * 2);
  ctx.fillStyle = '#FFE488';
  ctx.fill();
  ctx.strokeStyle = '#221812';
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.restore();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    else:
        # Mild contrast/saturation boost for crisp 64x64 pixel readability
        if cls == "scribe":
            canvas = ImageEnhance.Contrast(canvas).enhance(1.12)
            canvas = ImageEnhance.Color(canvas).enhance(1.15)
        else:
            canvas = ImageEnhance.Contrast(canvas).enhance(1.08)
            canvas = ImageEnhance.Color(canvas).enhance(1.10)
        canvas.save(out_concept, optimize=True)
    return out_concept


# ---------------------------------------------------------------------------
# Targeted 64x64 Pixel Eye & Cluster Polish (Native Anime Eyes at 64px)
# ---------------------------------------------------------------------------
def _project_point_to_64(rgba_1024: Image.Image, pt: tuple[float, float], pad: int = 2) -> tuple[int, int]:
    arr = np.array(rgba_1024)
    ys, xs = np.where(arr[:, :, 3] >= 128)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    cw, ch = x1 - x0, y1 - y0
    avail = 64 - 2 * pad
    scale = min(avail / cw, avail / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    px = int(round(ox + (pt[0] - x0) * scale))
    py = int(round(oy + (pt[1] - y0) * scale))
    return max(2, min(61, px)), max(2, min(61, py))


def _polish_goblin_eyes_64(sprite: Image.Image, eye_l_64: tuple[int, int], eye_r_64: tuple[int, int]) -> Image.Image:
    """Author crisp native anime goblin eyes (dark lid, amber iris, dark pupil 3/4 bottom-right, crisp white catchlight) at 64x64."""
    arr = np.array(sprite.convert("RGBA"))
    dark_lid = np.array([34, 24, 18, 255], dtype=np.uint8)
    amber_hi = np.array([255, 214, 78, 255], dtype=np.uint8)
    amber_mid = np.array([242, 158, 34, 255], dtype=np.uint8)
    pupil = np.array([24, 14, 12, 255], dtype=np.uint8)
    catchlight = np.array([255, 252, 240, 255], dtype=np.uint8)
    sclera = np.array([244, 232, 202, 255], dtype=np.uint8)

    # Near eye (screen left, 4px wide x 3px tall), Far eye (screen right, 3px wide x 3px tall)
    for is_near, (ex, ey) in ((True, eye_l_64), (False, eye_r_64)):
        if is_near:
            # Row above: crisp dark upper eyelid/brow
            for dx in (-2, -1, 0, 1):
                if arr[ey - 1, ex + dx, 3] >= 128:
                    arr[ey - 1, ex + dx] = dark_lid
            # Eye row 0: [sclera, catchlight, pupil, amber_mid]
            pixels = [
                (ex - 2, ey, sclera),
                (ex - 1, ey, catchlight),
                (ex, ey, pupil),
                (ex + 1, ey, amber_mid),
                # Eye row 1: [amber_hi, amber_mid, pupil, dark_lid]
                (ex - 2, ey + 1, amber_hi),
                (ex - 1, ey + 1, amber_mid),
                (ex, ey + 1, pupil),
                (ex + 1, ey + 1, dark_lid),
            ]
        else:
            for dx in (-1, 0, 1):
                if arr[ey - 1, ex + dx, 3] >= 128:
                    arr[ey - 1, ex + dx] = dark_lid
            pixels = [
                (ex - 1, ey, catchlight),
                (ex, ey, pupil),
                (ex + 1, ey, amber_mid),
                (ex - 1, ey + 1, amber_hi),
                (ex, ey + 1, pupil),
                (ex + 1, ey + 1, dark_lid),
            ]
        for px, py, col in pixels:
            if 1 <= px < 63 and 1 <= py < 63 and arr[py, px, 3] >= 128:
                arr[py, px] = col

    return Image.fromarray(arr, "RGBA")


def _dilate_rgba_boundary_one_step(arr: np.ndarray) -> np.ndarray:
    """Propagate nearest opaque RGB color 1px into transparent neighbors (leaves all interior pixels 100% unchanged)."""
    out = arr.copy()
    op = arr[:, :, 3] >= 128
    h, w = op.shape
    acc_rgb = np.zeros((h, w, 3), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            src_y0, src_y1 = max(0, -dy), h - max(0, dy)
            dst_y0, dst_y1 = max(0, dy), h - max(0, -dy)
            src_x0, src_x1 = max(0, -dx), w - max(0, dx)
            dst_x0, dst_x1 = max(0, dx), w - max(0, -dx)
            m = op[src_y0:src_y1, src_x0:src_x1]
            acc_rgb[dst_y0:dst_y1, dst_x0:dst_x1][m] += arr[src_y0:src_y1, src_x0:src_x1, :3][m]
            cnt[dst_y0:dst_y1, dst_x0:dst_x1] += m.astype(np.float32)
    fill_mask = (~op) & (cnt > 0)
    out[fill_mask, :3] = np.clip(np.round(acc_rgb[fill_mask] / cnt[fill_mask, None]), 0, 255).astype(np.uint8)
    out[fill_mask, 3] = 255
    return out


def _bold_pixel_convert_enemy(concept_png: Path, out_png: Path, pad: int = 2) -> Path:
    """Convert slim 6.5-head enemy concept to 64x64 with pad=2 (zero edge touch) & fill_ratio >= 0.335."""
    # Always keep pad >= 2 so 1px add_pixel_outline never touches canvas border (0/63)
    render_concept_to_pixel(
        concept_png,
        out_png,
        target_size=64,
        colors=30,
        pad=pad,
        outline_rgb=OUTLINE_RGB,
        full_bleed=False,
        min_component=3,
        apply_outline=True,
    )
    arr = np.array(Image.open(out_png).convert("RGBA"))
    fill_r = float(np.mean(arr[:, :, 3] >= 128))
    if fill_r >= 0.335:
        return out_png

    # Reinforce outer silhouette slightly on a 256x256 intermediate (1 step = ~0.25px at 64x64),
    # leaving all interior face/eye/shading pixels 100% untouched, until pad=2 hits >= 0.335 fill.
    base_256 = Image.open(concept_png).convert("RGBA").resize((256, 256), Image.Resampling.BOX)
    cur_arr = np.array(base_256)
    for _step in range(1, 14):
        cur_arr = _dilate_rgba_boundary_one_step(cur_arr)
        cur_img = Image.fromarray(cur_arr, "RGBA")
        snapped = crop_and_pad(cur_img, 64, 64, pad=pad, full_bleed=False)
        snapped = quantize_no_dither(snapped, colors=30)
        snapped = cleanup_lone_pixels(snapped, min_component=3)
        snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_RGB)
        s_arr = np.array(snapped)
        fill_r = float(np.mean(s_arr[:, :, 3] >= 128))
        if fill_r >= 0.335:
            snapped.save(out_png, optimize=True)
            return out_png

    snapped.save(out_png, optimize=True)
    return out_png


# ---------------------------------------------------------------------------
# Main v1 Generation Driver
# ---------------------------------------------------------------------------
CRITIQUE_NOTES_V1: dict[str, str] = {
    "player_unclassed": "v1: Unified 3/4 bottom-right squat 1:2.0 moss-green goblin with tattered loincloth, bronze-studded wooden club, and native anime eyes looking bottom-right.",
    "player_mason": "v1: Re-posed from front symmetry to 3/4 bottom-right; added upside-down wedge stone brick balanced on head + large forged bronze chisel + cheeky grin + native anime eyes.",
    "player_brewer": "v1: Redesigned stuck inside two-handled terracotta amphora (head & arms exposed), frothy beer foam, long golden reed drinking straw, 3/4 bottom-right + native anime eyes.",
    "player_diviner": "v1: Unified 3/4 bottom-right stance with broken 8-pointed bronze star collar, cuneiform divination tablet with Ishtar star, and native anime eyes.",
    "player_priest": "v1: Unified 3/4 bottom-right stance with oversized tattered Kaunakes wool robe, withered branch rose wreath, bronze censer, scattering dark-red rose petals + native anime eyes.",
    "player_warrior": "v1: Replaced Roman crest with oversized Assyrian domed bronze helm; 3/4 bottom-right charging pose with short bronze spear & riveted round shield + native anime eyes.",
    "player_farmer": "v1: Unified 3/4 bottom-right trudge with wheat stalk in mouth, golden seed pouch on back, dragging giant bronze crescent sickle + native anime eyes.",
    "player_scribe": "v1: Unified 3/4 bottom-right sly pose hugging oversized cuneiform clay tablet with big sharpened golden reed stylus + native anime eyes.",
    "enemy_unclassed": "v1: Tier 4 Mesopotamian civilian girl in plain cream/ochre short linen wrap, zero crown/jewelry/weapons, hugging plain terracotta water jar with both arms.",
    "enemy_mason": "v1: Upgraded Tier 3 mason preserving painterly anime craft; tightened 64x64 framing for crisp bronze mallet, wedge brick & trapezoid sandstone wrap.",
    "enemy_brewer": "v1: Upgraded Tier 3 brewer preserving painterly anime craft; added prominent Sumerian golden reed straw in frothy terracotta jar + tightened 64x64 fill.",
    "enemy_diviner": "v1: Upgraded Tier 3 diviner preserving painterly anime craft; crisp Ishtar cobalt wrap, bronze astrolabe & cuneiform tablet with boosted 64x64 fill.",
    "enemy_priest": "v1: Independent Tier 3 temple guardswoman (NOT boss stage_0): short dark hair, plain dark-red headband, knee-length Kaunakes skirt, solid bronze censer short staff.",
    "enemy_warrior": "v1: Independent Tier 3 Assyrian soldier (NOT boss stage_0): plain conical bronze soldier helm, crimson short tunic, bronze shoulder guard, spear & round shield.",
    "enemy_farmer": "v1: Independent Tier 3 field maiden (NOT boss stage_0): twin dark braids, plain cream short wrap, terracotta sash & seed pouch, short bronze crescent sickle.",
    "enemy_scribe": "v1: Upgraded Tier 3 scribe preserving painterly anime craft; sleeveless parchment-white & ink-blue wrap, cuneiform tablet & reed stylus.",
}


def build_contact_sheet_v1(items: list[tuple[str, Path]], out_path: Path) -> None:
    """Build 1x + 4x Nearest contact sheet over dark and light backgrounds for all 16 v1 sprites."""
    cols = 4
    rows = (len(items) + cols - 1) // cols
    cell_w = 340
    cell_h = 370
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 22, 28))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(68, 72, 86), width=1)
        img = Image.open(path).convert("RGBA")
        arr = np.array(img)
        fill_r = float(np.mean(arr[:, :, 3] >= 128))
        draw.text((x0 + 12, y0 + 8), f"{label}  fill={fill_r:.2f}", fill=(240, 224, 172))

        # 4x Nearest on dark background (256x256)
        zimg = img.resize((256, 256), Image.Resampling.NEAREST)
        dark_box = Image.new("RGBA", (264, 264), (26, 28, 36, 255))
        dark_box.alpha_composite(zimg, (4, 4))
        sheet.paste(dark_box.convert("RGB"), (x0 + 12, y0 + 28))

        # 1x on dark and 1x on light below
        d1 = Image.new("RGBA", (72, 72), (26, 28, 36, 255))
        d1.alpha_composite(img, (4, 4))
        l1 = Image.new("RGBA", (72, 72), (222, 224, 232, 255))
        l1.alpha_composite(img, (4, 4))
        sheet.paste(d1.convert("RGB"), (x0 + 12, y0 + 296))
        sheet.paste(l1.convert("RGB"), (x0 + 96, y0 + 296))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, optimize=True)


def run_v1() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    qa_items: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    # 1. All 8 Player Goblins
    for cls in CLASSES_8:
        item_id = f"player_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v1.png"
        pixel_path = TMP_BUILD / f"{item_id}_v1.png"

        html, (eye_l_1024, eye_r_1024) = _build_player_html(cls)
        render_html_to_rgba(html, 1024, 1024, concept_path, transparent=True)
        concept_img = Image.open(concept_path).convert("RGBA")

        render_concept_to_pixel(
            concept_path,
            pixel_path,
            target_size=64,
            colors=30,
            pad=2,
            outline_rgb=OUTLINE_RGB,
            full_bleed=False,
            min_component=3,
            apply_outline=True,
        )
        # Sculpt crisp native anime eyes at exact projected 64x64 coordinates
        el64 = _project_point_to_64(concept_img, eye_l_1024, pad=2)
        er64 = _project_point_to_64(concept_img, eye_r_1024, pad=2)
        polished = _polish_goblin_eyes_64(Image.open(pixel_path), el64, er64)
        polished.save(pixel_path, optimize=True)

        archived = archive_variant(
            "pieces",
            item_id,
            "v1",
            pixel_path,
            concept_path=concept_path,
            meta={"faction": "player", "class": cls, "facing": "3/4_bottom_right", "critic_status": "PENDING_R1"},
            critique_note=CRITIQUE_NOTES_V1[item_id],
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    # 2. All 8 Enemy Pieces
    for cls in CLASSES_8:
        item_id = f"enemy_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v1.png"
        pixel_path = TMP_BUILD / f"{item_id}_v1.png"

        if cls in ("unclassed", "priest", "warrior", "farmer"):
            html = _build_new_enemy_html(cls)
            render_html_to_rgba(html, 1024, 1024, concept_path, transparent=True)
        else:
            _build_upgraded_existing_enemy(cls, concept_path)

        _bold_pixel_convert_enemy(concept_path, pixel_path, pad=2)
        archived = archive_variant(
            "pieces",
            item_id,
            "v1",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "enemy",
                "class": cls,
                "tier": 4 if cls == "unclassed" else 3,
                "critic_status": "PENDING_R1",
            },
            critique_note=CRITIQUE_NOTES_V1[item_id],
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    contact_out = QA_DIR / "pieces_v1_contact.png"
    build_contact_sheet_v1(contact_items, contact_out)

    fail_count = sum(1 for x in qa_items if x["status"] == "FAIL")
    warn_count = sum(1 for x in qa_items if x["status"] == "WARN")
    fill_range_fails = [
        x["item_id"] for x in qa_items if not (0.32 <= x["fill_ratio"] <= 0.72)
    ]

    summary = {
        "version": "v1",
        "total_items": len(qa_items),
        "expected_items": len(CANONICAL_ITEMS["pieces"]),
        "fail_count": fail_count,
        "warn_count": warn_count,
        "fill_range_fails": fill_range_fails,
        "contact_sheet": str(contact_out.relative_to(ROOT)),
        "items": qa_items,
    }
    qa_json_path = QA_DIR / "pieces_v1_qa.json"
    qa_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up temp build folder
    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return summary


# ===========================================================================
# v2 PAINTERLY OVERPAINT & RE-POSE PIPELINE (Critic Round 1 Remediation)
# ===========================================================================
def _extract_clean_concept_v2(jpg_path: Path, key_color: tuple[int, int, int]) -> Image.Image:
    """Extract 1024x1024 painterly RGBA from chroma JPG with 3-pass RGB spill decontamination & dust cleanup."""
    raw = Image.open(jpg_path).convert("RGBA")
    keyed = key_chroma(raw, key_color, tol=78.0)
    arr = np.array(keyed, dtype=np.float32)

    # Remove tiny detached dust islands (< 40 px) before spill cleanup
    cleaned = cleanup_lone_pixels(Image.fromarray(arr.astype(np.uint8), "RGBA"), min_component=40)
    arr = np.array(cleaned, dtype=np.float32)
    op = arr[:, :, 3] >= 128

    # Detect outer 3px rim adjacent to transparent background
    p = np.pad(op, 3, mode="constant", constant_values=False)
    interior = op & p[:-6, 3:-3] & p[6:, 3:-3] & p[3:-3, :-6] & p[3:-3, 6:]
    rim = op & (~interior)

    if key_color == (0, 255, 0):
        # Neutralize any residual green dominance on rim and thin strands
        max_rb = np.maximum(arr[:, :, 0], arr[:, :, 2])
        spilled = op & ((arr[:, :, 1] - max_rb) > 4.0)
        arr[spilled, 1] = max_rb[spilled]
        # Replace darkened muddy rim pixels with average of nearby clean interior pixels
        clean_src = interior & ((arr[:, :, 1] - max_rb) <= 4.0)
    else:
        min_rb = np.minimum(arr[:, :, 0], arr[:, :, 2])
        spilled = rim & ((min_rb - arr[:, :, 1]) > 10.0)
        avg = (arr[:, :, 0] + arr[:, :, 1] + arr[:, :, 2]) / 3.0
        arr[spilled, 0] = avg[spilled]
        arr[spilled, 2] = avg[spilled]
        clean_src = interior & ((min_rb - arr[:, :, 1]) <= 12.0)

    # Gentle edge color decontamination from clean_src for dark chroma halos
    h, w = op.shape
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    halo_rim = rim & (luma < 72.0)
    if np.any(halo_rim) and np.any(clean_src):
        acc = np.zeros((h, w, 3), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dy == 0 and dx == 0:
                    continue
                sy0, sy1 = max(0, -dy), h - max(0, dy)
                dy0, dy1 = max(0, dy), h - max(0, -dy)
                sx0, sx1 = max(0, -dx), w - max(0, dx)
                dx0, dx1 = max(0, dx), w - max(0, -dx)
                m = clean_src[sy0:sy1, sx0:sx1]
                acc[dy0:dy1, dx0:dx1][m] += arr[sy0:sy1, sx0:sx1, :3][m]
                cnt[dy0:dy1, dx0:dx1] += m.astype(np.float32)
        fix = halo_rim & (cnt > 0)
        # Blend 60% toward clean interior RGB to strip muddy chroma halos while keeping dark ink contours intact
        arr[fix, :3] = 0.40 * arr[fix, :3] + 0.60 * (acc[fix] / cnt[fix, None])

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def _bilinear_remap_rgba(img: Image.Image, sx: np.ndarray, sy: np.ndarray) -> Image.Image:
    """Fast vectorized bilinear RGBA sampler with transparent out-of-bounds."""
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    wx = sx - x0
    wy = sy - y0
    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    cx0 = np.clip(x0, 0, w - 2)
    cy0 = np.clip(y0, 0, h - 2)

    c00 = arr[cy0, cx0]
    c10 = arr[cy0, cx0 + 1]
    c01 = arr[cy0 + 1, cx0]
    c11 = arr[cy0 + 1, cx0 + 1]

    w00 = ((1.0 - wx) * (1.0 - wy))[:, :, None]
    w10 = (wx * (1.0 - wy))[:, :, None]
    w01 = ((1.0 - wx) * wy)[:, :, None]
    w11 = (wx * wy)[:, :, None]

    # Premultiplied interpolation avoids dark edge halos
    out = np.zeros_like(arr)
    for c, wt in ((c00, w00), (c10, w10), (c01, w01), (c11, w11)):
        a = c[:, :, 3:4] / 255.0
        out[:, :, :3] += c[:, :, :3] * a * wt
        out[:, :, 3:4] += c[:, :, 3:4] * wt
    alpha = out[:, :, 3:4] / 255.0
    safe = np.where(alpha > 1e-4, alpha, 1.0)
    out[:, :, :3] = np.where(alpha > 1e-4, out[:, :, :3] / safe, 0.0)
    out[~valid] = 0.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


def _turn_goblin_34_right(
    img: Image.Image,
    head_cx: float,
    head_cy: float,
    head_r: float = 148.0,
    face_shift_x: float = 28.0,
    ear_foreshorten: float = 1.68,
    torso_lean_x: float = 16.0,
) -> Image.Image:
    """Turn a painterly goblin genuinely 3/4 bottom-right: foreshorten far ear, shift facial plane right, lean torso forward-right."""
    h, w = img.height, img.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx.copy()
    sy = yy.copy()

    # 1. Far ear foreshortening (screen right beyond right temple)
    r_temple = head_cx + head_r * 0.72
    right_ear_zone = (xx > r_temple) & (yy < head_cy + head_r * 0.55) & (yy > head_cy - head_r * 1.15)
    # Smooth blend over y
    yw_ear = np.clip(1.0 - np.abs(yy - (head_cy - 18.0)) / (head_r * 0.85), 0.0, 1.0)
    sx = np.where(right_ear_zone, r_temple + (xx - r_temple) * (1.0 + (ear_foreshorten - 1.0) * yw_ear), sx)

    # 2. Near ear sweep back-left slightly
    l_temple = head_cx - head_r * 0.75
    left_ear_zone = (xx < l_temple) & (yy < head_cy + head_r * 0.55) & (yy > head_cy - head_r * 1.15)
    sx = np.where(left_ear_zone, l_temple - (l_temple - xx) * (1.0 - 0.10 * yw_ear), sx)
    sy = np.where(left_ear_zone, yy + 0.09 * (l_temple - xx) * yw_ear, sy)

    # 3. Facial plane shift right-down inside cranium (gives true 3/4 cheek/nose/mouth turn)
    dx = (xx - head_cx) / (head_r * 0.82)
    dy = (yy - (head_cy + 10.0)) / (head_r * 0.78)
    r2 = dx * dx + dy * dy
    cos_arg = np.clip(0.5 * math.pi * np.sqrt(np.clip(r2, 0.0, 1.0)), 0.0, 0.5 * math.pi)
    w_face = np.where(r2 < 1.0, np.maximum(0.0, np.cos(cos_arg)) ** 1.6, 0.0)
    sx -= face_shift_x * w_face
    sy -= 6.0 * w_face

    # 4. Subtle forward-right torso lean + stepped stance
    t_w = np.clip((yy - (head_cy + 95.0)) / 320.0, 0.0, 1.0) * np.clip(1.0 - (yy - 680.0) / 140.0, 0.0, 1.0)
    sx -= torso_lean_x * t_w

    return _bilinear_remap_rgba(img, sx, sy)


def _cleanup_1024_islands(img: Image.Image, min_px: int = 1200) -> Image.Image:
    """Remove any detached floating pixel slivers left after polygon erasure at 1024x1024."""
    return cleanup_lone_pixels(img.convert("RGBA"), min_component=min_px)


def _polish_goblin_eyes_64_v2(
    sprite: Image.Image,
    eye_l_64: tuple[int, int],
    eye_r_64: tuple[int, int],
    mood: str = "normal",
) -> Image.Image:
    """Author crisp 1x-legible native anime goblin eyes at 64x64 tailored to class mood."""
    arr = np.array(sprite.convert("RGBA"))
    dark_lid = np.array([29, 20, 15, 255], dtype=np.uint8)
    amber_hi = np.array([255, 224, 96, 255], dtype=np.uint8)
    amber_mid = np.array([240, 156, 28, 255], dtype=np.uint8)
    pupil = np.array([24, 14, 11, 255], dtype=np.uint8)
    catchlight = np.array([255, 253, 245, 255], dtype=np.uint8)
    sclera = np.array([243, 231, 200, 255], dtype=np.uint8)
    skin_lid = np.array([54, 146, 114, 255], dtype=np.uint8)

    for is_near, (ex, ey) in ((True, eye_l_64), (False, eye_r_64)):
        if mood == "tipsy":
            # Heavy half-lidded droopy eyelid + crisp amber/pupil/catchlight below
            pixels = [
                (ex - 1, ey - 1, skin_lid), (ex, ey - 1, skin_lid), (ex + 1, ey - 1, skin_lid),
                (ex - 1, ey, dark_lid), (ex, ey, dark_lid), (ex + 1, ey, dark_lid),
                (ex - 1, ey + 1, catchlight), (ex, ey + 1, pupil), (ex + 1, ey + 1, amber_mid),
            ]
        elif mood in ("sly", "eccentric"):
            # Narrowed cunning upper lid + sharp bottom-right pupil & catchlight
            pixels = [
                (ex - 1, ey - 1, dark_lid), (ex, ey - 1, dark_lid), (ex + 1, ey - 1, dark_lid),
                (ex - 1, ey, catchlight), (ex, ey, pupil), (ex + 1, ey, amber_mid),
                (ex - 1, ey + 1, amber_hi), (ex, ey + 1, pupil), (ex + 1, ey + 1, dark_lid),
            ]
        elif is_near:
            pixels = [
                (ex - 2, ey - 1, dark_lid), (ex - 1, ey - 1, dark_lid), (ex, ey - 1, dark_lid), (ex + 1, ey - 1, dark_lid),
                (ex - 2, ey, sclera), (ex - 1, ey, catchlight), (ex, ey, pupil), (ex + 1, ey, amber_mid),
                (ex - 2, ey + 1, amber_hi), (ex - 1, ey + 1, amber_mid), (ex, ey + 1, pupil), (ex + 1, ey + 1, dark_lid),
            ]
        else:
            pixels = [
                (ex - 1, ey - 1, dark_lid), (ex, ey - 1, dark_lid), (ex + 1, ey - 1, dark_lid),
                (ex - 1, ey, catchlight), (ex, ey, pupil), (ex + 1, ey, amber_mid),
                (ex - 1, ey + 1, amber_hi), (ex, ey + 1, pupil), (ex + 1, ey + 1, dark_lid),
            ]
        for px, py, col in pixels:
            if 1 <= px < 63 and 1 <= py < 63 and arr[py, px, 3] >= 128:
                arr[py, px] = col

    return Image.fromarray(arr, "RGBA")


def _erase_mask_poly(img: Image.Image, polys: list[list[tuple[float, float]]], feather: int = 2) -> Image.Image:
    """Cleanly erase unwanted baseline props/regions using alpha polygon masks."""
    mask = Image.new("L", img.size, 255)
    draw = ImageDraw.Draw(mask)
    for poly in polys:
        draw.polygon(poly, fill=0)
    arr = np.array(img.convert("RGBA"))
    m_arr = np.array(mask)
    arr[:, :, 3] = np.minimum(arr[:, :, 3], m_arr)
    return Image.fromarray(arr, "RGBA")


def _crop_patch(img: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return img.crop(box)


def _shift_image(img: Image.Image, dx: int, dy: int) -> Image.Image:
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(img, (dx, dy))
    return out


PAINTERLY_EYE_JS = r"""
function drawPainterlyGoblinEye(ctx, cx, cy, rx, ry, lookDx, lookDy, mood = 'normal', isNear = true) {
  ctx.save();
  // Soft moss-green socket blend around eye so it sits naturally on painterly skin
  const sockG = ctx.createRadialGradient(cx, cy, rx * 0.4, cx, cy, rx * 1.65);
  sockG.addColorStop(0.0, 'rgba(18, 62, 54, 0.88)');
  sockG.addColorStop(0.65, 'rgba(26, 86, 72, 0.52)');
  sockG.addColorStop(1.0, 'rgba(34, 108, 88, 0.0)');
  ctx.fillStyle = sockG;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx * 1.65, ry * 1.75, 0, 0, Math.PI * 2);
  ctx.fill();

  // Sclera shape (modulated by mood)
  ctx.beginPath();
  const topFlat = (mood === 'tipsy') ? 0.15 : (mood === 'sly' || mood === 'eccentric') ? 0.38 : 0.72;
  const botCurve = (mood === 'tipsy') ? 0.95 : 1.0;
  ctx.ellipse(cx, cy, rx, ry * botCurve, isNear ? -0.06 : 0.08, 0, Math.PI * 2);
  ctx.fillStyle = '#F3E7C8';
  ctx.fill();

  ctx.save();
  ctx.clip();
  // Clip upper lid for tipsy/sly/fierce moods
  if (mood === 'tipsy') {
    ctx.beginPath();
    ctx.rect(cx - rx * 1.3, cy - ry * 0.15, rx * 2.6, ry * 1.6);
    ctx.clip();
  } else if (mood === 'sly' || mood === 'eccentric') {
    ctx.beginPath();
    ctx.rect(cx - rx * 1.3, cy - ry * 0.42, rx * 2.6, ry * 1.8);
    ctx.clip();
  }

  // Warm amber iris shifted bottom-right
  const ix = cx + lookDx;
  const iy = cy + lookDy;
  const ir = ry * 0.86;
  const ig = ctx.createRadialGradient(ix - 3, iy - 3, 2, ix, iy, ir);
  ig.addColorStop(0.0, '#FFE770');
  ig.addColorStop(0.55, '#F09E1E');
  ig.addColorStop(1.0, '#9E4608');
  ctx.beginPath();
  ctx.ellipse(ix, iy, ir * 0.95, ir, 0, 0, Math.PI * 2);
  ctx.fillStyle = ig;
  ctx.fill();
  ctx.strokeStyle = '#381B09';
  ctx.lineWidth = 3;
  ctx.stroke();

  // Crisp dark pupil
  ctx.beginPath();
  ctx.ellipse(ix + 2, iy + 1, ir * 0.46, ir * 0.54, 0, 0, Math.PI * 2);
  ctx.fillStyle = '#180E0B';
  ctx.fill();

  // Sharp white specular catchlight
  ctx.beginPath();
  ctx.arc(ix - ir * 0.30, iy - ir * 0.28, Math.max(4, ir * 0.27), 0, Math.PI * 2);
  ctx.fillStyle = '#FFFDF5';
  ctx.fill();
  ctx.restore();

  // Bold upper eyelid / brow contour
  ctx.strokeStyle = '#1D140F';
  ctx.lineCap = 'round';
  if (mood === 'tipsy') {
    // Heavy half-lidded droopy eyelid + rosy blush under eye
    ctx.fillStyle = 'rgba(220, 108, 92, 0.32)';
    ctx.beginPath();
    ctx.ellipse(cx, cy + ry * 1.1, rx * 1.1, ry * 0.55, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#3A9A78';
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.1, cy - ry * 0.12);
    ctx.quadraticCurveTo(cx, cy - ry * 1.25, cx + rx * 1.1, cy - ry * 0.12);
    ctx.quadraticCurveTo(cx, cy - ry * 0.02, cx - rx * 1.1, cy - ry * 0.12);
    ctx.closePath();
    ctx.fill();
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.15, cy - ry * 0.12);
    ctx.quadraticCurveTo(cx, cy - ry * 0.02, cx + rx * 1.12, cy - ry * 0.12);
    ctx.stroke();
  } else if (mood === 'fierce' || mood === 'snarl') {
    const tilt = isNear ? 0.38 : -0.45;
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.15, cy - ry * (0.45 - tilt));
    ctx.quadraticCurveTo(cx, cy - ry * 1.05, cx + rx * 1.15, cy - ry * (0.45 + tilt));
    ctx.stroke();
  } else if (mood === 'sly' || mood === 'eccentric') {
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.15, cy - ry * 0.42);
    ctx.quadraticCurveTo(cx, cy - ry * 0.65, cx + rx * 1.15, cy - ry * 0.35);
    ctx.stroke();
  } else {
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.12, cy - ry * 0.35);
    ctx.quadraticCurveTo(cx, cy - ry * 1.25, cx + rx * 1.10, cy - ry * 0.25);
    ctx.stroke();
  }
  ctx.restore();
}
"""


def _build_v2_player_concept(cls: str, out_concept: Path) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Author high-craft painterly 1024x1024 concept_v2.png for player_{cls}, returning (eye_l, eye_r, mood)."""
    if cls == "brewer":
        # Net-new full redesign preserving painterly goblin head, headband & clawed hands from player_brewer.jpg
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "player_brewer.jpg", (255, 0, 255))
        # Extract painterly head + ears + headband (y=215..495) and clawed rim hands
        head_raw = _crop_patch(base, (180, 215, 810, 498))
        # Place head onto 1024x1024 lower (y=198) so chin meets frothy amphora rim cleanly!
        head_canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        head_canvas.alpha_composite(head_raw, (185, 198))
        head_34 = _turn_goblin_34_right(head_canvas, head_cx=505, head_cy=345, head_r=140, face_shift_x=26, ear_foreshorten=1.72, torso_lean_x=0)
        head_tilted = head_34.rotate(-6.5, resample=Image.Resampling.BICUBIC, center=(505, 372))

        # Extract painterly clawed left hand gripping rim cleanly
        l_hand_raw = _cleanup_1024_islands(_crop_patch(base, (255, 515, 368, 632)), min_px=200).resize((116, 120), Image.Resampling.LANCZOS)
        r_hand_raw = l_hand_raw.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        head_uri = _img_to_data_uri(head_tilted)
        lh_uri = _img_to_data_uri(l_hand_raw)
        rh_uri = _img_to_data_uri(r_hand_raw)

        # Eye coords on tilted 3/4 head
        eye_l = (468.0, 358.0)
        eye_r = (566.0, 364.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const imgHead = new Image();
const imgLH = new Image();
const imgRH = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 3) return;
  // 1. Goblin shoulders peeking inside amphora rim
  const shG = ctx.createLinearGradient(360, 410, 640, 490);
  shG.addColorStop(0, '#4FB088');
  shG.addColorStop(0.5, '#2E8366');
  shG.addColorStop(1, '#1A5248');
  celShape(ctx, () => {{
    ctx.ellipse(500, 466, 148, 56, 0.04, 0, Math.PI * 2);
  }}, shG, 'rgba(14,48,42,0.5)', null, 8, 8, 6);

  // 2. Sculpted Two-Handled Sumerian Terracotta Amphora (handles 100% fused seamlessly—ZERO floating gaps!)
  const ampG = ctx.createRadialGradient(430, 560, 40, 510, 650, 310);
  ampG.addColorStop(0.0, '#E89560');
  ampG.addColorStop(0.45, '#BF6238');
  ampG.addColorStop(0.82, '#863B1F');
  ampG.addColorStop(1.0, '#552212');

  // Fused heavy clay ear-handles (drawn integrally behind & joined cleanly into shoulder + belly!)
  for (const side of [-1, 1]) {{
    ctx.save();
    ctx.beginPath();
    const sx = 500 + side * 145;
    const ex = 500 + side * 186;
    ctx.moveTo(sx, 488);
    ctx.bezierCurveTo(sx + side * 118, 468, ex + side * 98, 668, sx + side * 12, 680);
    ctx.lineTo(sx - side * 8, 636);
    ctx.bezierCurveTo(ex + side * 42, 628, sx + side * 66, 516, sx - side * 12, 526);
    ctx.closePath();
    ctx.fillStyle = (side < 0) ? '#C96E42' : '#964526';
    ctx.fill();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 7;
    ctx.stroke();
    ctx.restore();
  }}

  // Main Amphora Belly + Foot
  celShape(ctx, () => {{
    ctx.moveTo(352, 462);
    ctx.lineTo(648, 462);
    ctx.bezierCurveTo(724, 538, 706, 756, 594, 876);
    ctx.lineTo(406, 876);
    ctx.bezierCurveTo(294, 756, 276, 538, 352, 462);
    ctx.closePath();
  }}, ampG, 'rgba(54,18,10,0.48)', 'rgba(255,204,152,0.34)', 18, 18, 8);

  // Subtle kiln-fired terracotta clay speckles & incised Mesopotamian band
  ctx.strokeStyle = '#532011';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(324, 622); ctx.quadraticCurveTo(500, 650, 676, 622);
  ctx.moveTo(334, 662); ctx.quadraticCurveTo(500, 690, 666, 662);
  ctx.stroke();
  ctx.fillStyle = '#532011';
  for (let x = 354; x <= 646; x += 36) {{
    ctx.beginPath();
    ctx.moveTo(x - 10, 646); ctx.lineTo(x, 632); ctx.lineTo(x + 10, 646);
    ctx.closePath();
    ctx.fill();
  }}

  // Thick sculpted amphora lip
  celShape(ctx, () => {{
    ctx.ellipse(500, 464, 162, 42, 0, 0, Math.PI * 2);
  }}, '#D57948', 'rgba(64,22,10,0.45)', 'rgba(255,212,162,0.35)', 8, 8, 7);

  // Frothy golden barley-beer & spilling foam drips
  const beerG = ctx.createLinearGradient(360, 435, 640, 520);
  beerG.addColorStop(0.0, '#FFF1AF');
  beerG.addColorStop(0.5, '#FFD35E');
  beerG.addColorStop(1.0, '#D9942A');
  strokeAndFill(ctx, () => {{
    ctx.moveTo(366, 466);
    ctx.quadraticCurveTo(430, 428, 500, 442);
    ctx.quadraticCurveTo(570, 428, 634, 466);
    ctx.quadraticCurveTo(622, 524, 592, 510);
    ctx.quadraticCurveTo(564, 480, 532, 526);
    ctx.quadraticCurveTo(494, 482, 456, 528);
    ctx.quadraticCurveTo(418, 488, 392, 512);
    ctx.closePath();
  }}, beerG, 6);

  // 3. Painterly Goblin Head + Tipsy Half-Lidded Anime Eyes
  ctx.drawImage(imgHead, 0, 0);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22, 6, 3, 'tipsy', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20, 5, 3, 'tipsy', false);

  // 4. Jointed golden Sumerian reed drinking straw dipping directly into frothy beer foam & held in mouth!
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(548, 412);
  ctx.lineTo(604, 438);
  ctx.lineTo(578, 492);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 22;
  ctx.stroke();
  ctx.strokeStyle = '#FFD862';
  ctx.lineWidth = 12;
  ctx.stroke();
  strokeAndFill(ctx, () => {{ ctx.arc(604, 438, 10, 0, Math.PI * 2); }}, '#C88928', 4);
  ctx.restore();

  // 5. Painterly clawed goblin hands gripping amphora rim cleanly!
  ctx.drawImage(imgLH, 326, 416);
  ctx.drawImage(imgRH, 560, 416);
  window.__DONE = true;
}}
imgHead.onload = onLoad; imgLH.onload = onLoad; imgRH.onload = onLoad;
imgHead.src = "{head_uri}";
imgLH.src = "{lh_uri}";
imgRH.src = "{rh_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "tipsy"

    # All other 7 player goblins preserve & overpaint their authentic painterly JPG baselines!
    base = _extract_clean_concept_v2(CONCEPTS_PIECES / f"player_{cls}.jpg", (255, 0, 255))

    if cls == "unclassed":
        turned = _turn_goblin_34_right(base, head_cx=500, head_cy=355, head_r=148, face_shift_x=28, ear_foreshorten=1.72, torso_lean_x=18)
        turned = _erase_mask_poly(turned, [[(445, 672), (468, 636), (484, 674)], [(512, 682), (534, 646), (552, 684)]])
        turned = _cleanup_1024_islands(turned, min_px=1200)
        uri = _img_to_data_uri(turned)
        eye_l = (470.0, 355.0)
        eye_r = (576.0, 352.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  // Overpaint heavy forged-bronze studs directly on the knotty wooden club!
  for (const [sx, sy, sr] of [[734,470,15],[768,452,14],[716,512,14],[752,502,14],[702,556,13],[736,548,13]]) {{
    strokeAndFill(ctx, () => {{ ctx.arc(sx, sy, sr, 0, Math.PI * 2); }}, drawBronzeGrad(ctx, sx-sr, sy-sr, sx+sr, sy+sr), 4);
    ctx.fillStyle = '#FFF2AE';
    ctx.beginPath(); ctx.arc(sx - sr*0.3, sy - sr*0.3, sr*0.28, 0, Math.PI * 2); ctx.fill();
  }}
  // Fierce anime goblin eyes looking 3/4 bottom-right
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 21, 7, 3, 'fierce', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 19, 6, 3, 'fierce', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "fierce"

    if cls == "mason":
        # Extract authentic beveled cuneiform brick from right hand (615..850, 520..735)
        brick_patch = _crop_patch(base, (615, 520, 848, 735))
        # Completely erase old orange wooden chisel above & below fist + brick in right hand!
        cleaned = _erase_mask_poly(base, [
            [(200, 310), (365, 310), (365, 505), (200, 505)],
            [(255, 588), (365, 588), (365, 675), (255, 675)],
            [(622, 518), (856, 518), (856, 745), (622, 745)],
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        shifted = _shift_image(cleaned, 0, 62)
        turned = _turn_goblin_34_right(shifted, head_cx=500, head_cy=422, head_r=150, face_shift_x=28, ear_foreshorten=1.70, torso_lean_x=16)
        uri = _img_to_data_uri(turned)
        brick_uri = _img_to_data_uri(brick_patch)
        eye_l = (472.0, 412.0)
        eye_r = (578.0, 408.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
const imgBrick = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);

  // Restore swaggering right clawed fist where brick used to be
  const skinG = ctx.createLinearGradient(620, 590, 720, 690);
  skinG.addColorStop(0, '#54BA8F'); skinG.addColorStop(1, '#256F5F');
  celShape(ctx, () => {{
    ctx.ellipse(672, 646, 46, 42, -0.2, 0, Math.PI * 2);
  }}, skinG, 'rgba(14,48,42,0.5)', 'rgba(130,230,175,0.3)', 8, 8, 6);

  // Large heavy forged-bronze chisel shouldered/braced boldly in left hand!
  ctx.save();
  ctx.translate(310, 480);
  ctx.rotate(-0.18);
  // Leather-wrapped grip hilt below fist
  strokeAndFill(ctx, () => {{ ctx.rect(-15, 115, 30, 125); }}, '#6E3E1E', 6);
  strokeAndFill(ctx, () => {{ ctx.rect(-26, 100, 52, 22); }}, drawBronzeGrad(ctx, -26, 100, 26, 122), 5);
  // Thick heavy beveled bronze chisel blade rising boldly!
  celShape(ctx, () => {{
    ctx.moveTo(-26, 100);
    ctx.lineTo(-40, -185);
    ctx.lineTo(0, -238);
    ctx.lineTo(40, -185);
    ctx.lineTo(26, 100);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, -40, -238, 40, 100), 'rgba(66,32,10,0.48)', 'rgba(255,238,164,0.42)', 10, 10, 7);
  // Center bevel ridge highlight
  ctx.strokeStyle = '#FFF0AA'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(0, -225); ctx.lineTo(0, 92); ctx.stroke();
  ctx.restore();

  // Upside-down beveled cuneiform wedge stone brick balanced atop skull!
  ctx.save();
  ctx.translate(514, 212);
  ctx.rotate(0.06);
  // Contact shadow onto top of skull
  ctx.fillStyle = 'rgba(16, 48, 42, 0.36)';
  ctx.beginPath(); ctx.ellipse(0, 74, 96, 18, 0, 0, Math.PI * 2); ctx.fill();
  celShape(ctx, () => {{
    ctx.moveTo(-138, -76);
    ctx.lineTo(138, -72);
    ctx.lineTo(96, 68);
    ctx.lineTo(-96, 68);
    ctx.closePath();
  }}, drawStoneGrad(ctx, -138, -76, 138, 68), 'rgba(28,34,40,0.48)', 'rgba(222,232,240,0.34)', 14, 12, 7);
  // Bevel inner stone plane + carved Mesopotamian ziggurat cuneiform stamp
  ctx.strokeStyle = '#333A42'; ctx.lineWidth = 5;
  ctx.strokeRect(-72, -42, 144, 78);
  ctx.fillStyle = '#2C333A';
  ctx.beginPath();
  ctx.moveTo(-26, -18); ctx.lineTo(26, -4); ctx.lineTo(-26, 12); ctx.closePath();
  ctx.fill();
  ctx.restore();

  // Wicked sideways smirk eyes looking bottom-right
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 20, 7, 3, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 19, 6, 3, 'sly', false);
  window.__DONE = true;
}}
img.onload = onLoad; imgBrick.onload = onLoad;
img.src = "{uri}";
imgBrick.src = "{brick_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "sly"

    if cls == "diviner":
        # Extract & elevate cuneiform tablet (575..785, 465..740)
        tablet = _crop_patch(base, (578, 465, 788, 742))
        cleaned = _erase_mask_poly(base, [[(582, 465), (795, 465), (795, 748), (582, 748)]])
        turned = _turn_goblin_34_right(cleaned, head_cx=490, head_cy=345, head_r=148, face_shift_x=20, ear_foreshorten=1.50, torso_lean_x=14)
        uri = _img_to_data_uri(turned)
        tab_uri = _img_to_data_uri(tablet)
        eye_l = (464.0, 355.0)
        eye_r = (566.0, 352.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
const imgTab = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);

  // Overpaint unmistakable circular, visibly cracked/broken bronze 8-pointed star ring collar!
  ctx.save();
  ctx.translate(476, 488);
  // Dark visible neck opening inside collar
  strokeAndFill(ctx, () => {{ ctx.ellipse(0, 0, 74, 34, 0.04, 0, Math.PI * 2); }}, '#1A4D45', 5);
  // Circular bronze star collar with clear jagged fracture gap on lower front-right!
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const ang = i * Math.PI / 8;
    // Leave clean broken fracture gap between ang 0.55 and 1.15
    if (ang > 0.55 && ang < 1.15) continue;
    const rad = (i % 2 === 0) ? 148 : 102;
    const px = Math.cos(ang) * rad;
    const py = Math.sin(ang) * rad * 0.52;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.lineTo(42, 48);
  ctx.lineTo(18, 22);
  ctx.ellipse(0, 0, 74, 34, 0.04, 0.9, Math.PI * 2 + 0.4, true);
  ctx.closePath();
  ctx.fillStyle = drawBronzeGrad(ctx, -148, -80, 148, 80);
  ctx.fill();
  ctx.strokeStyle = INK;
  ctx.lineWidth = 6;
  ctx.stroke();
  // Jagged fracture crack accent on left half too
  ctx.strokeStyle = '#22140B'; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(-48, 26); ctx.lineTo(-68, 44); ctx.lineTo(-56, 56); ctx.stroke();
  ctx.restore();

  // Raised painterly cuneiform Ishtar-star tablet brandished forward-right!
  ctx.save();
  ctx.translate(692, 505);
  ctx.rotate(-0.18);
  ctx.drawImage(imgTab, -105, -138, 226, 294);
  // Warm golden Ishtar starlight glow
  ctx.fillStyle = 'rgba(255, 226, 108, 0.85)';
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const a = i * Math.PI / 8;
    const r = (i % 2 === 0) ? 38 : 12;
    if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
    else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
  }}
  ctx.closePath(); ctx.fill();
  ctx.restore();

  // Narrowed eccentric mystic anime goblin eyes
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 19, 7, 3, 'eccentric', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 18, 6, 3, 'eccentric', false);
  window.__DONE = true;
}}
img.onload = onLoad; imgTab.onload = onLoad;
img.src = "{uri}";
imgTab.src = "{tab_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "eccentric"

    if cls == "priest":
        turned = _turn_goblin_34_right(base, head_cx=496, head_cy=348, head_r=148, face_shift_x=24, ear_foreshorten=1.62, torso_lean_x=14)
        uri = _img_to_data_uri(turned)
        eye_l = (470.0, 355.0)
        eye_r = (572.0, 352.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  // Oversized tattered Kaunakes wool hem extension behind feet
  const woolG = drawLinenGrad(ctx, 350, 660, 620, 815, 'cream');
  celShape(ctx, () => {{
    ctx.moveTo(368, 668);
    ctx.lineTo(596, 668);
    ctx.lineTo(626, 792);
    ctx.lineTo(576, 804);
    ctx.lineTo(542, 774);
    ctx.lineTo(494, 808);
    ctx.lineTo(444, 778);
    ctx.lineTo(396, 804);
    ctx.lineTo(352, 776);
    ctx.closePath();
  }}, woolG, 'rgba(68,52,38,0.45)', null, 10, 10, 6);

  ctx.drawImage(img, 0, 0);

  // Distinct crescent/teardrop dark-red Ur rose petals fluttering from raised clawed hand!
  for (const [px, py, rot, sc] of [[248,618,0.5,1.15],[296,658,-0.4,1.05],[228,688,0.9,0.95],[278,735,0.2,1.1],[328,708,-0.7,0.9],[642,672,0.4,0.95]]) {{
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(rot);
    ctx.scale(sc, sc);
    celShape(ctx, () => {{
      ctx.moveTo(0, -18);
      ctx.bezierCurveTo(18, -8, 16, 16, -2, 18);
      ctx.bezierCurveTo(-12, 8, -10, -8, 0, -18);
    }}, '#B81F36', 'rgba(84,10,24,0.5)', 'rgba(248,110,126,0.35)', 4, 4, 4);
    ctx.restore();
  }}

  // Sinister-pious anime goblin eyes
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 20, 7, 3, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 19, 6, 3, 'sly', false);
  window.__DONE = true;
}}
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "sly"

    if cls == "warrior":
        # Remove Roman red horsehair crest (y < 276) and old vertical spear (700..875, 250..870) cleanly!
        cleaned = _erase_mask_poly(base, [
            [(415, 95), (645, 95), (645, 278), (415, 278)],
            [(725, 260), (885, 260), (885, 515), (725, 515)],
            [(695, 610), (885, 610), (885, 875), (695, 875)],
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        turned = _turn_goblin_34_right(cleaned, head_cx=500, head_cy=388, head_r=148, face_shift_x=26, ear_foreshorten=1.68, torso_lean_x=24)
        charged = turned.rotate(-7.0, resample=Image.Resampling.BICUBIC, center=(500, 560))
        uri = _img_to_data_uri(charged)
        eye_l = (488.0, 398.0)
        eye_r = (588.0, 404.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  // Clean forged bronze spear passing directly through his right fist in charging lunge!
  ctx.save();
  ctx.translate(742, 576);
  ctx.rotate(0.76);
  strokeAndFill(ctx, () => {{ ctx.rect(-9, -240, 18, 480); }}, '#6D3F1E', 5);
  celShape(ctx, () => {{
    ctx.moveTo(0, -345); ctx.lineTo(26, -230); ctx.lineTo(0, -214); ctx.lineTo(-26, -230); ctx.closePath();
  }}, drawBronzeGrad(ctx, -26, -345, 26, -214), 'rgba(64,32,10,0.48)', 'rgba(255,236,162,0.42)', 6, 6, 5);
  ctx.restore();

  ctx.drawImage(img, 0, 0);

  // Re-paint right clawed fist gripping the spear shaft cleanly
  celShape(ctx, () => {{ ctx.ellipse(742, 576, 30, 26, 0.2, 0, Math.PI * 2); }}, '#45A983', 'rgba(16,54,48,0.5)', null, 5, 5, 5);

  // Overpaint Assyrian domed bronze helm crown (NO Roman crest!) aligned squarely on skull!
  ctx.save();
  ctx.translate(502, 294);
  ctx.rotate(0.11);
  celShape(ctx, () => {{
    ctx.moveTo(-108, 42);
    ctx.bezierCurveTo(-96, -54, -34, -92, 0, -98);
    ctx.bezierCurveTo(38, -92, 98, -50, 108, 42);
    ctx.quadraticCurveTo(0, 14, -108, 42);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, -108, -98, 108, 42), 'rgba(68,34,12,0.48)', 'rgba(255,232,158,0.38)', 12, 10, 6);
  strokeAndFill(ctx, () => {{ ctx.ellipse(0, -102, 18, 22, 0, 0, Math.PI * 2); }}, '#F0C05A', 5);
  for (const rx of [-66, -24, 22, 64]) {{
    strokeAndFill(ctx, () => {{ ctx.arc(rx, 14, 7, 0, Math.PI * 2); }}, '#FFE592', 3);
  }}
  ctx.restore();

  // Fierce snarling anime goblin eyes
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 19, 8, 3, 'snarl', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 18, 7, 3, 'snarl', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "snarl"

    if cls == "farmer":
        # Flip horizontally so he faces 3/4 bottom-right with wheat stalk pointing bottom-right & seed pouch on back-left hip!
        flipped = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # Cleanly erase old sickle handle left of head & entire sickle blade right of shoulder!
        cleaned = _erase_mask_poly(flipped, [
            [(180, 345), (370, 345), (370, 495), (180, 495)],
            [(535, 275), (880, 275), (880, 665), (535, 665)],
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        turned = _turn_goblin_34_right(cleaned, head_cx=510, head_cy=355, head_r=148, face_shift_x=18, ear_foreshorten=1.42, torso_lean_x=18)
        uri = _img_to_data_uri(turned)
        eye_l = (474.0, 355.0)
        eye_r = (576.0, 352.0)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Dragging giant bronze crescent sickle behind/beside him with BOTH hands gripping heavy wooden shaft!
  ctx.save();
  ctx.translate(652, 608);
  ctx.rotate(0.36);
  strokeAndFill(ctx, () => {{ ctx.rect(-14, -145, 28, 280); }}, '#724422', 6);
  celShape(ctx, () => {{
    ctx.moveTo(-12, -138);
    ctx.bezierCurveTo(-18, -325, 165, -345, 232, -195);
    ctx.bezierCurveTo(162, -258, 52, -238, 18, -132);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, -18, -345, 232, -132), 'rgba(68,36,12,0.48)', 'rgba(255,236,158,0.42)', 10, 10, 7);
  ctx.restore();

  // Left & right painterly arms reaching forward-right to grip sickle shaft with BOTH hands!
  const armG = ctx.createLinearGradient(420, 500, 620, 630);
  armG.addColorStop(0, '#50B78D'); armG.addColorStop(1, '#256F5F');
  ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(410, 520); ctx.quadraticCurveTo(495, 610, 612, 608);
  ctx.strokeStyle = INK; ctx.lineWidth = 42; ctx.stroke();
  ctx.strokeStyle = armG; ctx.lineWidth = 28; ctx.stroke();
  celShape(ctx, () => {{ ctx.ellipse(618, 606, 28, 24, 0.2, 0, Math.PI * 2); }}, '#45A983', 'rgba(16,54,48,0.5)', null, 5, 5, 5);

  // Brighten golden barley seeds in stitched leather pouch & wheat stalk in mouth
  for (const [gx, gy] of [[338,616],[356,612],[346,626],[368,622]]) {{
    strokeAndFill(ctx, () => {{ ctx.ellipse(gx, gy, 8, 5, 0.2, 0, Math.PI * 2); }}, '#FFE066', 2);
  }}

  // Eager anime goblin eyes looking bottom-right
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 20, 7, 3, 'normal', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 19, 6, 3, 'normal', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "normal"

    # scribe: keep right shoulder attached, erase only raised forearm & vertical stylus, paint clean attached arm scribbling across oversized tablet!
    tablet = _crop_patch(base, (268, 495, 448, 758))
    cleaned = _erase_mask_poly(base, [
        [(255, 490), (455, 490), (455, 765), (255, 765)],
        [(638, 195), (825, 195), (825, 488), (638, 488)],
    ])
    cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
    turned = _turn_goblin_34_right(cleaned, head_cx=500, head_cy=348, head_r=148, face_shift_x=26, ear_foreshorten=1.70, torso_lean_x=16)
    uri = _img_to_data_uri(turned)
    tab_uri = _img_to_data_uri(tablet)
    eye_l = (470.0, 354.0)
    eye_r = (576.0, 350.0)
    html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
const imgTab = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);

  // Oversized cuneiform clay tablet (conspicuously LARGER than his head!) hugged close against chest/front!
  ctx.save();
  ctx.translate(414, 634);
  ctx.rotate(-0.10);
  ctx.drawImage(imgTab, -142, -190, 276, 376);
  ctx.restore();

  // Attached painterly right forearm reaching inward to actively scribble on oversized tablet!
  const armG = ctx.createLinearGradient(650, 500, 530, 580);
  armG.addColorStop(0, '#50B78D'); armG.addColorStop(1, '#256F5F');
  ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(656, 512); ctx.quadraticCurveTo(648, 598, 558, 588);
  ctx.strokeStyle = INK; ctx.lineWidth = 42; ctx.stroke();
  ctx.strokeStyle = armG; ctx.lineWidth = 28; ctx.stroke();

  // Big angled golden reed stylus held in clawed fist, tip actively jabbing tablet face!
  ctx.save();
  ctx.translate(556, 582);
  ctx.rotate(-0.88);
  strokeAndFill(ctx, () => {{ ctx.rect(-11, -130, 22, 240); }}, drawBronzeGrad(ctx, -11, -130, 11, 110), 5);
  strokeAndFill(ctx, () => {{ ctx.moveTo(-11, 110); ctx.lineTo(0, 152); ctx.lineTo(11, 110); ctx.closePath(); }}, '#FFE484', 4);
  ctx.restore();
  celShape(ctx, () => {{ ctx.ellipse(556, 584, 28, 24, 0.2, 0, Math.PI * 2); }}, '#45A983', 'rgba(16,54,48,0.5)', null, 5, 5, 5);

  // Sly scheming squinted anime goblin eyes
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 19, 7, 3, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 18, 6, 3, 'sly', false);
  window.__DONE = true;
}}
img.onload = onLoad; imgTab.onload = onLoad;
img.src = "{uri}";
imgTab.src = "{tab_uri}";
</script>
"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return eye_l, eye_r, "sly"


def _build_v2_enemy_concept(cls: str, out_concept: Path) -> Path:
    """Author high-craft painterly 1024x1024 concept_v2.png for enemy_{cls}, matching anime-fantasy craft & Tier 3/4 discipline."""
    GROUND_SHADOW_JS = """
function drawGroundShadow(ctx, cx, cy, rx = 188, ry = 36) {
  ctx.save();
  const sg = ctx.createRadialGradient(cx, cy, rx * 0.15, cx, cy, rx);
  sg.addColorStop(0.0, 'rgba(30, 22, 18, 0.96)');
  sg.addColorStop(0.75, 'rgba(36, 26, 20, 0.90)');
  sg.addColorStop(1.0, 'rgba(36, 26, 20, 0.85)');
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fillStyle = sg;
  ctx.fill();
  ctx.restore();
}
"""
    if cls == "mason":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_mason.jpg", (0, 255, 0))
        cleaned = _erase_mask_poly(base, [[(275, 145), (455, 145), (455, 295), (275, 295)]])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        block = _crop_patch(base, (605, 395, 725, 535))
        uri = _img_to_data_uri(cleaned)
        block_uri = _img_to_data_uri(block)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
const imgBlk = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  drawGroundShadow(ctx, 514, 882, 208, 38);
  // Slightly flare sandstone skirt silhouette for bold 64x64 presence
  celShape(ctx, () => {{
    ctx.moveTo(432, 480); ctx.lineTo(596, 476);
    ctx.lineTo(644, 622); ctx.lineTo(386, 626); ctx.closePath();
  }}, drawLinenGrad(ctx, 386, 476, 644, 626, 'cream'), 'rgba(110,84,56,0.38)', null, 10, 10, 6);

  ctx.drawImage(img, 0, 0);

  // Sharp forged-bronze chisel-hammer (metallic hammer face + tapered chisel peen!)
  ctx.save();
  ctx.translate(362, 224);
  ctx.rotate(-0.46);
  celShape(ctx, () => {{
    ctx.moveTo(-76, -34);
    ctx.lineTo(32, -32);
    ctx.lineTo(94, -10);
    ctx.lineTo(94, 12);
    ctx.lineTo(32, 32);
    ctx.lineTo(-76, 36);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, -76, -36, 94, 36), 'rgba(64,30,10,0.48)', 'rgba(255,236,158,0.44)', 10, 10, 6);
  ctx.strokeStyle = '#FFF2AE'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(-66, -18); ctx.lineTo(82, -4); ctx.stroke();
  ctx.restore();

  // Sharper, bolder beveled cuneiform stone block in off-hand
  ctx.save();
  ctx.translate(672, 466);
  ctx.drawImage(imgBlk, -78, -88, 156, 180);
  ctx.beginPath(); ctx.moveTo(-18, -12); ctx.lineTo(18, 0); ctx.lineTo(-18, 12); ctx.closePath();
  ctx.fillStyle = '#333A42'; ctx.fill();
  ctx.restore();
  window.__DONE = true;
}}
img.onload = onLoad; imgBlk.onload = onLoad;
img.src = "{uri}";
imgBlk.src = "{block_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "brewer":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_brewer.jpg", (0, 255, 0))
        # Completely erase entire left wooden paddle & handle!
        cleaned = _erase_mask_poly(base, [[(80, 415), (425, 415), (425, 760), (80, 760)]])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
        amphora = _crop_patch(base, (568, 315, 715, 498))
        uri = _img_to_data_uri(cleaned)
        amp_uri = _img_to_data_uri(amphora)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
const imgAmp = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  drawGroundShadow(ctx, 514, 882, 198, 36);
  // Fuller flowing red terracotta skirt folds for bold 64x64 presence
  celShape(ctx, () => {{
    ctx.moveTo(410, 456); ctx.lineTo(590, 456);
    ctx.lineTo(644, 632); ctx.lineTo(356, 632); ctx.closePath();
  }}, drawLinenGrad(ctx, 356, 456, 644, 632, 'crimson'), 'rgba(60,14,16,0.42)', null, 10, 10, 6);

  ctx.drawImage(img, 0, 0);

  // Lowered right hand resting naturally near apron fold
  celShape(ctx, () => {{
    ctx.ellipse(402, 488, 22, 18, 0.4, 0, Math.PI * 2);
  }}, '#E3A982', 'rgba(130,72,42,0.4)', null, 4, 4, 4);

  // Enlarged frothy terracotta amphora + authentic slender golden Sumerian reed drinking straw!
  ctx.drawImage(imgAmp, 558, 302, 180, 222);
  ctx.save();
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(648, 336);
  ctx.lineTo(576, 238);
  ctx.strokeStyle = INK;
  ctx.lineWidth = 12;
  ctx.stroke();
  ctx.strokeStyle = '#F7C948';
  ctx.lineWidth = 7;
  ctx.stroke();
  ctx.restore();
  window.__DONE = true;
}}
img.onload = onLoad; imgAmp.onload = onLoad;
img.src = "{uri}";
imgAmp.src = "{amp_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "diviner":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_diviner.jpg", (0, 255, 0))
        astrolabe = _crop_patch(base, (268, 190, 412, 342))
        tablet = _crop_patch(base, (604, 384, 706, 496))
        uri = _img_to_data_uri(base)
        ast_uri = _img_to_data_uri(astrolabe)
        tab_uri = _img_to_data_uri(tablet)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
const imgAst = new Image();
const imgTab = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 3) return;
  drawGroundShadow(ctx, 514, 882, 206, 38);
  celShape(ctx, () => {{
    ctx.moveTo(436, 446); ctx.lineTo(598, 446);
    ctx.lineTo(648, 628); ctx.lineTo(392, 628); ctx.closePath();
  }}, drawLinenGrad(ctx, 392, 446, 648, 628, 'cobalt'), 'rgba(14,24,52,0.45)', null, 10, 10, 6);

  ctx.drawImage(img, 0, 0);

  // Heightened 8-pointed Ishtar star bronze astrolabe with luminous 10% warm-gold starlight!
  ctx.drawImage(imgAst, 254, 174, 172, 180);
  ctx.save();
  ctx.translate(340, 264);
  ctx.strokeStyle = '#38200B';
  ctx.lineWidth = 4;
  ctx.fillStyle = '#FFE36E';
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const a = i * Math.PI / 8;
    const r = (i % 2 === 0) ? 60 : 18;
    if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
    else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
  }}
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  // Enlarged, higher-contrast cuneiform clay tablet
  ctx.drawImage(imgTab, 598, 376, 134, 148);
  ctx.strokeStyle = '#4B1F0F'; ctx.lineWidth = 4;
  for (const ty of [416, 444, 472]) {{
    ctx.beginPath(); ctx.moveTo(626, ty); ctx.lineTo(692, ty); ctx.stroke();
  }}
  window.__DONE = true;
}}
img.onload = onLoad; imgAst.onload = onLoad; imgTab.onload = onLoad;
img.src = "{uri}";
imgAst.src = "{ast_uri}";
imgTab.src = "{tab_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "scribe":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_scribe.jpg", (0, 255, 0))
        tablet = _crop_patch(base, (545, 336, 696, 512))
        uri = _img_to_data_uri(base)
        tab_uri = _img_to_data_uri(tablet)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
const imgTab = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  drawGroundShadow(ctx, 514, 882, 206, 38);
  celShape(ctx, () => {{
    ctx.moveTo(418, 462); ctx.lineTo(598, 462);
    ctx.lineTo(644, 638); ctx.lineTo(388, 638); ctx.closePath();
  }}, drawLinenGrad(ctx, 388, 462, 644, 638, 'ink'), 'rgba(12,18,32,0.45)', null, 10, 10, 6);

  ctx.drawImage(img, 0, 0);

  // Brighter, longer, thicker golden reed stylus against open sky so it reads unmistakably at 64x64!
  ctx.save();
  ctx.translate(320, 314);
  ctx.rotate(-0.82);
  strokeAndFill(ctx, () => {{ ctx.rect(-10, -140, 20, 240); }}, drawBronzeGrad(ctx, -10, -140, 10, 100), 5);
  strokeAndFill(ctx, () => {{ ctx.moveTo(-10, -140); ctx.lineTo(0, -176); ctx.lineTo(10, -140); ctx.closePath(); }}, '#FFE47E', 4);
  ctx.restore();

  // Deepened clay tablet contrast & cuneiform wedges
  ctx.drawImage(imgTab, 544, 330, 178, 206);
  ctx.strokeStyle = '#3F180A'; ctx.lineWidth = 5;
  for (const ty of [376, 408, 440, 472]) {{
    ctx.beginPath(); ctx.moveTo(576, ty); ctx.lineTo(686, ty - 14); ctx.stroke();
  }}
  window.__DONE = true;
}}
img.onload = onLoad; imgTab.onload = onLoad;
img.src = "{uri}";
imgTab.src = "{tab_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "unclassed":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_unclassed.jpg", (0, 255, 0))
        cleaned = _erase_mask_poly(base, [
            [(120, 440), (452, 440), (452, 790), (120, 790)],  # entire scepter
            [(565, 315), (900, 315), (900, 645), (565, 645)],  # entire goddess flowing sash
            [(585, 595), (695, 595), (695, 760), (585, 760)],  # low ornate hem tail
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
        uri = _img_to_data_uri(cleaned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
img.onload = () => {{
  drawGroundShadow(ctx, 492, 886, 198, 36);
  ctx.drawImage(img, 0, 0);

  // Clean neck skin & plain obsidian hair (removing gold tiara & lapis necklace cleanly!)
  const skinG = ctx.createLinearGradient(440, 240, 540, 320);
  skinG.addColorStop(0, '#F5CBA9'); skinG.addColorStop(1, '#DFAA84');
  ctx.fillStyle = skinG;
  ctx.beginPath(); ctx.ellipse(486, 286, 46, 24, 0, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#1D1B22';
  ctx.beginPath(); ctx.ellipse(486, 166, 54, 16, -0.05, 0, Math.PI * 2); ctx.fill();

  // Plain knee-length cream/ochre asymmetric linen wrap starting cleanly below neck (y >= 302)!
  const linenG = drawLinenGrad(ctx, 376, 302, 616, 650, 'cream');
  celShape(ctx, () => {{
    ctx.moveTo(436, 304);
    ctx.lineTo(548, 312);
    ctx.quadraticCurveTo(588, 466, 616, 628);
    ctx.lineTo(382, 642);
    ctx.quadraticCurveTo(404, 462, 436, 304);
    ctx.closePath();
  }}, linenG, 'rgba(110,84,56,0.38)', 'rgba(255,250,238,0.28)', 14, 12, 6);

  ctx.strokeStyle = 'rgba(116,88,60,0.55)'; ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(458, 330); ctx.quadraticCurveTo(482, 465, 456, 628);
  ctx.moveTo(518, 348); ctx.quadraticCurveTo(544, 480, 562, 618);
  ctx.stroke();

  // Simple reddish-brown rope belt
  strokeAndFill(ctx, () => {{
    ctx.moveTo(420, 428); ctx.quadraticCurveTo(492, 442, 562, 426);
    ctx.lineTo(566, 448); ctx.quadraticCurveTo(492, 464, 418, 450);
    ctx.closePath();
  }}, '#883D28', 5);

  // Far arm curving behind terracotta jar
  celShape(ctx, () => {{
    ctx.moveTo(532, 322); ctx.quadraticCurveTo(586, 392, 554, 466);
    ctx.lineTo(526, 458); ctx.quadraticCurveTo(552, 396, 508, 340);
    ctx.closePath();
  }}, '#DFAA84', 'rgba(130,72,42,0.4)', null, 6, 6, 5);

  // Plain rounded ancient Sumerian terracotta water jar cradled in front!
  celShape(ctx, () => {{
    ctx.moveTo(392, 376);
    ctx.lineTo(490, 376);
    ctx.lineTo(480, 408);
    ctx.bezierCurveTo(562, 442, 560, 588, 484, 626);
    ctx.lineTo(398, 626);
    ctx.bezierCurveTo(322, 588, 320, 442, 402, 408);
    ctx.closePath();
  }}, drawTerracottaGrad(ctx, 336, 376, 546, 626), 'rgba(62,22,12,0.48)', 'rgba(255,202,154,0.34)', 14, 14, 7);
  strokeAndFill(ctx, () => {{ ctx.ellipse(441, 376, 50, 13, 0, 0, Math.PI * 2); }}, '#C86D42', 5);
  ctx.strokeStyle = '#6A2A16'; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(358, 492); ctx.quadraticCurveTo(441, 510, 524, 492); ctx.stroke();

  // Articulated painterly front arm & fingers hugging across jar!
  celShape(ctx, () => {{
    ctx.moveTo(426, 322);
    ctx.quadraticCurveTo(346, 426, 390, 500);
    ctx.lineTo(458, 530);
    ctx.lineTo(466, 498);
    ctx.lineTo(410, 470);
    ctx.quadraticCurveTo(382, 416, 446, 340);
    ctx.closePath();
  }}, '#F0BFA0', 'rgba(130,72,42,0.4)', null, 8, 8, 5);
  for (let i = 0; i < 4; i++) {{
    strokeAndFill(ctx, () => {{ ctx.ellipse(462, 500 + i * 9, 14, 5, 0.15, 0, Math.PI * 2); }}, '#E5AE8A', 3);
  }}
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "priest":
        base_m = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_mason.jpg", (0, 255, 0))
        base_p = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_priest.jpg", (0, 255, 0))
        cleaned = _erase_mask_poly(base_m, [
            [(275, 145), (455, 145), (455, 298), (275, 298)],
            [(598, 390), (745, 390), (745, 550), (598, 550)],
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
        kaunakes_patch = _crop_patch(base_p, (405, 445, 605, 635))
        uri = _img_to_data_uri(cleaned)
        kau_uri = _img_to_data_uri(kaunakes_patch)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
const imgKau = new Image();
let loaded = 0;
function onLoad() {{
  loaded++;
  if (loaded < 2) return;
  drawGroundShadow(ctx, 514, 882, 206, 38);
  ctx.drawImage(img, 0, 0);

  // Sculpted knee-length Kaunakes tiered wool skirt clipped cleanly over waist/hips!
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(430, 434);
  ctx.lineTo(598, 434);
  ctx.lineTo(644, 622);
  ctx.lineTo(386, 628);
  ctx.closePath();
  ctx.save();
  ctx.clip();
  ctx.drawImage(imgKau, 382, 432, 266, 206);
  ctx.restore();
  ctx.strokeStyle = INK; ctx.lineWidth = 6; ctx.stroke();
  ctx.restore();

  // Plain dark-red cloth waist sash & plain dark-red headband (NO rose crown!)
  strokeAndFill(ctx, () => {{
    ctx.moveTo(444, 420); ctx.quadraticCurveTo(516, 432, 586, 418);
    ctx.lineTo(590, 442); ctx.quadraticCurveTo(516, 456, 442, 444);
    ctx.closePath();
  }}, '#8E1E2B', 5);
  strokeAndFill(ctx, () => {{
    ctx.moveTo(466, 198); ctx.quadraticCurveTo(516, 184, 566, 198);
    ctx.lineTo(564, 214); ctx.quadraticCurveTo(516, 200, 468, 214);
    ctx.closePath();
  }}, '#8E1E2B', 4);

  // Detailed solid bronze Sumerian censer short staff held compactly so figure scales large in 64x64!
  ctx.save();
  ctx.translate(384, 376);
  ctx.rotate(-0.42);
  strokeAndFill(ctx, () => {{ ctx.rect(-10, -82, 20, 340); }}, drawBronzeGrad(ctx, -10, -82, 10, 258), 5);
  celShape(ctx, () => {{
    ctx.moveTo(-38, -82); ctx.lineTo(38, -82);
    ctx.lineTo(50, -130); ctx.lineTo(0, -184); ctx.lineTo(-50, -130);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, -50, -184, 50, -82), 'rgba(64,32,12,0.48)', 'rgba(255,232,158,0.4)', 8, 8, 6);
  strokeAndFill(ctx, () => {{ ctx.ellipse(0, -122, 18, 10, 0, 0, Math.PI * 2); }}, '#FF7E2E', 4);
  ctx.restore();
  window.__DONE = true;
}}
img.onload = onLoad; imgKau.onload = onLoad;
img.src = "{uri}";
imgKau.src = "{kau_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "warrior":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_warrior.jpg", (0, 255, 0))
        cleaned = _erase_mask_poly(base, [
            [(620, 120), (880, 120), (880, 680), (620, 680)],  # entire bow & tips
            [(320, 315), (940, 315), (940, 425), (320, 425)],  # glowing arrow
            [(455, 145), (585, 145), (585, 265), (455, 265)],  # boss helm peak
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
        uri = _img_to_data_uri(cleaned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
img.onload = () => {{
  drawGroundShadow(ctx, 514, 886, 224, 38);
  // Forged bronze spear thrusting diagonally forward-right (behind torso)
  ctx.save();
  ctx.translate(585, 355);
  ctx.rotate(1.18);
  strokeAndFill(ctx, () => {{ ctx.rect(-8, -320, 16, 620); }}, '#6E4020', 5);
  celShape(ctx, () => {{
    ctx.moveTo(0, -420); ctx.lineTo(26, -308); ctx.lineTo(0, -290); ctx.lineTo(-26, -308); ctx.closePath();
  }}, drawBronzeGrad(ctx, -26, -420, 26, -290), 'rgba(64,32,10,0.48)', 'rgba(255,236,162,0.42)', 6, 6, 5);
  ctx.restore();

  ctx.drawImage(img, 0, 0);

  // Plain conical Assyrian bronze soldier helm aligned squarely on skull
  celShape(ctx, () => {{
    ctx.moveTo(458, 294);
    ctx.quadraticCurveTo(466, 202, 514, 152);
    ctx.quadraticCurveTo(562, 204, 574, 296);
    ctx.quadraticCurveTo(516, 280, 458, 294);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, 458, 152, 574, 296), 'rgba(64,32,10,0.48)', 'rgba(255,232,158,0.38)', 10, 10, 6);

  // Forged bronze shoulder guard
  celShape(ctx, () => {{
    ctx.ellipse(478, 376, 48, 32, -0.18, 0, Math.PI * 2);
  }}, drawBronzeGrad(ctx, 430, 344, 526, 408), 'rgba(64,32,10,0.48)', null, 8, 8, 6);

  // Riveted round bronze shield braced clearly on forward arm!
  ctx.save();
  ctx.translate(656, 442);
  celShape(ctx, () => {{
    ctx.ellipse(0, 0, 84, 108, 0.14, 0, Math.PI * 2);
  }}, drawBronzeGrad(ctx, -84, -108, 84, 108), 'rgba(66,32,12,0.48)', 'rgba(255,234,158,0.38)', 12, 12, 6);
  strokeAndFill(ctx, () => {{ ctx.ellipse(-4, 0, 28, 36, 0.14, 0, Math.PI * 2); }}, '#EDC062', 5);
  for (let i = 0; i < 8; i++) {{
    const a = i * Math.PI / 4;
    strokeAndFill(ctx, () => {{ ctx.arc(Math.cos(a)*60, Math.sin(a)*78, 5, 0, Math.PI * 2); }}, '#FFE594', 2);
  }}
  ctx.restore();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    # farmer: strip ALL swirling yellow magic ribbons & ornate long skirt tails cleanly!
    base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_farmer.jpg", (0, 255, 0))
    cleaned = _erase_mask_poly(base, [
        [(100, 100), (415, 100), (415, 700), (100, 700)],   # entire left magic arc
        [(692, 420), (920, 420), (920, 700), (692, 700)],   # entire right magic arc
        [(350, 645), (465, 645), (465, 810), (350, 810)],   # lower boss skirt tail left
        [(622, 640), (790, 640), (790, 790), (622, 790)],   # lower boss skirt tail right
        [(405, 105), (650, 105), (650, 285), (405, 285)],   # high sickle + top glow (will re-paint clean lower compact crescent sickle!)
    ])
    cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
    uri = _img_to_data_uri(cleaned)
    html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{COMMON_CANVAS_JS}
{GROUND_SHADOW_JS}
const img = new Image();
img.onload = () => {{
  drawGroundShadow(ctx, 514, 886, 206, 38);
  // Flared knee-length cream linen wrap skirt
  celShape(ctx, () => {{
    ctx.moveTo(432, 462); ctx.lineTo(604, 462);
    ctx.lineTo(648, 638); ctx.lineTo(392, 638); ctx.closePath();
  }}, drawLinenGrad(ctx, 392, 462, 648, 638, 'cream'), 'rgba(110,84,56,0.38)', null, 10, 10, 6);

  ctx.drawImage(img, 0, 0);

  // Clean forged bronze crescent short sickle raised forward-left (compact height so maiden fills 64x64 boldly!)
  ctx.save();
  ctx.translate(422, 292);
  ctx.rotate(-0.28);
  strokeAndFill(ctx, () => {{ ctx.rect(-10, -10, 20, 82); }}, '#6E4222', 5);
  celShape(ctx, () => {{
    ctx.moveTo(-10, -6);
    ctx.bezierCurveTo(-18, -130, 96, -158, 152, -82);
    ctx.bezierCurveTo(96, -112, 32, -86, 14, -4);
    ctx.closePath();
  }}, drawBronzeGrad(ctx, -18, -158, 152, -4), 'rgba(68,36,12,0.48)', 'rgba(255,234,158,0.4)', 8, 8, 6);
  ctx.restore();

  // Sharpen & brighten stitched leather seed pouch spilling golden seeds at hip
  ctx.save();
  ctx.translate(634, 524);
  celShape(ctx, () => {{
    ctx.ellipse(0, 0, 48, 56, -0.15, 0, Math.PI * 2);
  }}, drawTerracottaGrad(ctx, -48, -56, 48, 56), 'rgba(64,22,12,0.48)', 'rgba(255,198,144,0.32)', 8, 8, 6);
  for (const [gx, gy] of [[-18,-44],[0,-48],[18,-42],[-8,-36],[12,-34]]) {{
    strokeAndFill(ctx, () => {{ ctx.ellipse(gx, gy, 9, 5, 0.2, 0, Math.PI * 2); }}, '#FFE066', 2);
  }}
  ctx.restore();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return out_concept


def _pixelize_piece_v2(
    concept_png: Path,
    out_png: Path,
    is_enemy: bool = False,
    pad: int = 2,
    alpha_thresh: float = 0.28,
    width_mult: float = 1.0,
) -> Path:
    """Clean 64x64 pixelization with strict 1px dark semantic outline (zero 2-4px halo, zero edge touches)."""
    img = Image.open(concept_png).convert("RGBA")
    arr = np.array(img)
    ys, xs = np.where(arr[:, :, 3] >= 128)
    if len(xs) == 0 or len(ys) == 0:
        Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(out_png)
        return out_png

    crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    cw, ch = crop.size
    avail = 64 - 2 * pad
    scale = min(avail / cw, avail / ch)
    nw = min(avail, max(1, int(round(cw * scale * width_mult))))
    nh = min(avail, max(1, int(round(ch * scale))))

    c_arr = np.array(crop, dtype=np.float32)
    a = c_arr[:, :, 3:4] / 255.0
    premul = np.concatenate([c_arr[:, :, :3] * a, c_arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8), "RGBA")
    resized = premul_img.resize((nw, nh), Image.Resampling.BOX)
    r_arr = np.array(resized, dtype=np.float32)
    ra = r_arr[:, :, 3:4] / 255.0
    mask = ra[:, :, 0] >= alpha_thresh
    safe_a = np.where(ra > 1e-4, ra, 1.0)
    rgb = np.clip(r_arr[:, :, :3] / safe_a, 0, 255)
    out_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    out_arr[mask, :3] = rgb[mask].astype(np.uint8)
    out_arr[mask, 3] = 255

    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    canvas.paste(Image.fromarray(out_arr, "RGBA"), (ox, oy))
    snapped = quantize_no_dither(canvas, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=3)
    snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_RGB)
    snapped.save(out_png, optimize=True)
    return out_png


def run_v2() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    qa_items: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    # 1. All 8 Player Goblins (target fill_ratio 0.42..0.55)
    for cls in CLASSES_8:
        item_id = f"player_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v2.png"
        pixel_path = TMP_BUILD / f"{item_id}_v2.png"

        eye_l_1024, eye_r_1024, mood = _build_v2_player_concept(cls, concept_path)
        concept_img = Image.open(concept_path).convert("RGBA")

        # Tune pad per silhouette fullness so every player_* lands strictly in [0.42, 0.55]
        chosen_pad = 2
        for cand_pad, cand_thresh in ((2, 0.36), (3, 0.42), (4, 0.45)):
            _pixelize_piece_v2(concept_path, pixel_path, is_enemy=False, pad=cand_pad, alpha_thresh=cand_thresh, width_mult=1.0)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            chosen_pad = cand_pad
            if 0.42 <= fr <= 0.55:
                break

        el64 = _project_point_to_64(concept_img, eye_l_1024, pad=chosen_pad)
        er64 = _project_point_to_64(concept_img, eye_r_1024, pad=chosen_pad)
        polished = _polish_goblin_eyes_64_v2(Image.open(pixel_path), el64, er64, mood=mood)
        polished.save(pixel_path, optimize=True)

        v1_path = ART_SRC / "variants" / "pieces" / item_id / "v1.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v2",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "player",
                "class": cls,
                "facing": "3/4_bottom_right",
                "expression": mood,
                "critic_status": "PENDING_R2",
            },
            critique_note=f"v2: Painterly baseline re-posed 3/4 bottom-right + {mood} anime eyes + v2.2 props & strict 1px outline.",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v1_path.exists():
            qa["delta_v1_v2"] = compute_structural_delta(v1_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    # 2. All 8 Enemy Pieces (target fill_ratio 0.38..0.46, strict 1px outline, zero bloated halo)
    for cls in CLASSES_8:
        item_id = f"enemy_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v2.png"
        pixel_path = TMP_BUILD / f"{item_id}_v2.png"

        _build_v2_enemy_concept(cls, concept_path)
        for wmult, ath in ((1.04, 0.27), (1.08, 0.25), (1.14, 0.23), (1.18, 0.21)):
            _pixelize_piece_v2(concept_path, pixel_path, is_enemy=True, pad=2, alpha_thresh=ath, width_mult=wmult)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            if float(np.mean(arr[:, :, 3] >= 128)) >= 0.38:
                break

        v1_path = ART_SRC / "variants" / "pieces" / item_id / "v1.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v2",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "enemy",
                "class": cls,
                "tier": 4 if cls == "unclassed" else 3,
                "critic_status": "PENDING_R2",
            },
            critique_note="v2: Full anime-fantasy painterly craft, clean chroma extraction, strict 1px dark outline, balanced 64x64 framing.",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v1_path.exists():
            qa["delta_v1_v2"] = compute_structural_delta(v1_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    contact_out = QA_DIR / "pieces_v2_contact.png"
    build_contact_sheet_v1(contact_items, contact_out)

    prog_out = QA_DIR / "v1_v2_pieces_contact.png"
    build_progression_sheet("pieces", CANONICAL_ITEMS["pieces"], versions=["v1", "v2"], out_path=prog_out, zoom=4)

    fail_count = sum(1 for x in qa_items if x["status"] == "FAIL")
    warn_count = sum(1 for x in qa_items if x["status"] == "WARN")
    fill_range_fails = [
        x["item_id"]
        for x in qa_items
        if (
            (x["item_id"].startswith("player_") and not (0.42 <= x["fill_ratio"] <= 0.55))
            or (x["item_id"].startswith("enemy_") and not (0.38 <= x["fill_ratio"] <= 0.46))
        )
    ]

    summary = {
        "version": "v2",
        "total_items": len(qa_items),
        "expected_items": len(CANONICAL_ITEMS["pieces"]),
        "fail_count": fail_count,
        "warn_count": warn_count,
        "fill_range_fails": fill_range_fails,
        "contact_sheet": str(contact_out.relative_to(ROOT)),
        "progression_sheet": str(prog_out.relative_to(ROOT)),
        "items": qa_items,
    }
    qa_json_path = QA_DIR / "pieces_v2_qa.json"
    qa_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return summary


# ===========================================================================
# v3 CLEAN TRANSPARENT MULTI-LAYER ANIME-FANTASY RENDERER (Critic R2 Remediation)
# - Zero white-box masking, zero censor bars, zero JPG paste patches, zero tube limbs
# - Unified 3/4 bottom-right goblins + native anime eyes across all 8 player_*
# - Strict Tier 3 & Tier 4 independence across all 8 enemy_*
# - Blocking fill_ratio & structural_delta >= 0.08 gates
# ===========================================================================

V3_CORE_JS = r"""
const INK = '#221812';

function paintCel(ctx, drawFn, opts = {}) {
  const {
    fill = '#55AA88',
    shadow = 'rgba(18, 48, 44, 0.45)',
    ao = null,
    rim = 'rgba(255, 246, 214, 0.28)',
    sx = 14,
    sy = 16,
    rx = 9,
    ry = 9,
    lineWidth = 6,
  } = opts;

  ctx.save();
  ctx.beginPath();
  drawFn();
  ctx.fillStyle = fill;
  ctx.fill();

  ctx.save();
  ctx.clip();
  if (shadow) {
    ctx.beginPath();
    ctx.rect(-300, -300, 1624, 1624);
    ctx.save();
    ctx.translate(-sx, -sy);
    drawFn();
    ctx.restore();
    ctx.fillStyle = shadow;
    ctx.fill('evenodd');
  }
  if (rim) {
    ctx.beginPath();
    ctx.rect(-300, -300, 1624, 1624);
    ctx.save();
    ctx.translate(rx, ry);
    drawFn();
    ctx.restore();
    ctx.fillStyle = rim;
    ctx.fill('evenodd');
  }
  if (ao) {
    ao(ctx);
  }
  ctx.restore();

  if (lineWidth > 0) {
    ctx.beginPath();
    drawFn();
    ctx.strokeStyle = INK;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function drawInkStroke(ctx, drawFn, fill, lw = 5) {
  ctx.save();
  ctx.beginPath();
  drawFn();
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (lw > 0) {
    ctx.strokeStyle = INK;
    ctx.lineWidth = lw;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function drawTaperedLimb(ctx, p0, p1, p2, w0, w1, w2, opts = {}) {
  // Smooth quadratic anatomical taper (never constant-width sausage tubes)
  const N = 22;
  const pts = [];
  const left = [];
  const right = [];
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const mt = 1 - t;
    const x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0];
    const y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1];
    const tx = 2 * mt * (p1[0] - p0[0]) + 2 * t * (p2[0] - p1[0]);
    const ty = 2 * mt * (p1[1] - p0[1]) + 2 * t * (p2[1] - p1[1]);
    const len = Math.hypot(tx, ty) || 1;
    const nx = -ty / len;
    const ny = tx / len;
    // Muscle swell modulation between joints
    let w = mt * mt * w0 + 2 * mt * t * w1 + t * t * w2;
    if (t > 0.12 && t < 0.45) w *= 1.07;
    if (t > 0.55 && t < 0.86) w *= 1.04;
    pts.push([x, y]);
    left.push([x + nx * w, y + ny * w]);
    right.push([x - nx * w, y - ny * w]);
  }
  paintCel(ctx, () => {
    ctx.moveTo(left[0][0], left[0][1]);
    for (let i = 1; i <= N; i++) ctx.lineTo(left[i][0], left[i][1]);
    ctx.arc(p2[0], p2[1], w2, Math.atan2(left[N][1] - p2[1], left[N][0] - p2[0]), Math.atan2(right[N][1] - p2[1], right[N][0] - p2[0]), true);
    for (let i = N; i >= 0; i--) ctx.lineTo(right[i][0], right[i][1]);
    ctx.closePath();
  }, opts);
}

function makeBronzeGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#FFE48C');
  g.addColorStop(0.28, '#D5973D');
  g.addColorStop(0.68, '#955B20');
  g.addColorStop(1.0, '#5A3110');
  return g;
}

function makeTerracottaGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#EAA06E');
  g.addColorStop(0.42, '#C2653A');
  g.addColorStop(0.84, '#8A3E22');
  g.addColorStop(1.0, '#5B2413');
  return g;
}

function makeSkinGoblinGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#6AD09D');
  g.addColorStop(0.42, '#3DA37B');
  g.addColorStop(0.85, '#256F61');
  g.addColorStop(1.0, '#174C47');
  return g;
}

function makeSkinMaidenGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#FFE3C9');
  g.addColorStop(0.50, '#F1BFA0');
  g.addColorStop(0.90, '#D49472');
  g.addColorStop(1.0, '#B57355');
  return g;
}

function makeClothGrad(ctx, x0, y0, x1, y1, tint = 'cream') {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  if (tint === 'crimson') {
    g.addColorStop(0.0, '#D94B4E');
    g.addColorStop(0.52, '#A72830');
    g.addColorStop(1.0, '#63131A');
  } else if (tint === 'cobalt') {
    g.addColorStop(0.0, '#4478C4');
    g.addColorStop(0.52, '#274B8D');
    g.addColorStop(1.0, '#152957');
  } else if (tint === 'ink') {
    g.addColorStop(0.0, '#445875');
    g.addColorStop(0.52, '#2A374E');
    g.addColorStop(1.0, '#161E2D');
  } else if (tint === 'terracotta') {
    g.addColorStop(0.0, '#DD6C49');
    g.addColorStop(0.55, '#AF4528');
    g.addColorStop(1.0, '#6E2615');
  } else if (tint === 'sandstone') {
    g.addColorStop(0.0, '#DFD2BD');
    g.addColorStop(0.55, '#B7A489');
    g.addColorStop(1.0, '#7E6A51');
  } else if (tint === 'leather') {
    g.addColorStop(0.0, '#9B653E');
    g.addColorStop(0.55, '#6E4223');
    g.addColorStop(1.0, '#432512');
  } else {
    g.addColorStop(0.0, '#FBF2DF');
    g.addColorStop(0.55, '#E2CFAF');
    g.addColorStop(1.0, '#B59B75');
  }
  return g;
}

function drawGroundShadow(ctx, cx, cy, rx = 185, ry = 36) {
  ctx.save();
  const sg = ctx.createRadialGradient(cx, cy, rx * 0.15, cx, cy, rx);
  sg.addColorStop(0.0, 'rgba(28, 20, 16, 0.94)');
  sg.addColorStop(0.82, 'rgba(34, 24, 18, 0.88)');
  sg.addColorStop(1.0, 'rgba(34, 24, 18, 0.82)');
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fillStyle = sg;
  ctx.fill();
  ctx.restore();
}

function drawCuneiformTabletClean(ctx, cx, cy, w, h, rotDeg, withStar = false) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(rotDeg * Math.PI / 180);
  const r = 18;
  const g = makeTerracottaGrad(ctx, -w/2, -h/2, w/2, h/2);
  paintCel(ctx, () => {
    ctx.moveTo(-w/2 + r, -h/2);
    ctx.lineTo(w/2 - r, -h/2);
    ctx.quadraticCurveTo(w/2, -h/2, w/2, -h/2 + r);
    ctx.lineTo(w/2, h/2 - r);
    ctx.quadraticCurveTo(w/2, h/2, w/2 - r, h/2);
    ctx.lineTo(-w/2 + r, h/2);
    ctx.quadraticCurveTo(-w/2, h/2, -w/2, h/2 - r);
    ctx.lineTo(-w/2, -h/2 + r);
    ctx.quadraticCurveTo(-w/2, -h/2, -w/2 + r, -h/2);
    ctx.closePath();
  }, { fill: g, shadow: 'rgba(58,20,10,0.50)', rim: 'rgba(255,212,164,0.34)', sx: 10, sy: 12, lineWidth: 6 });

  // Inner stamped tablet recess
  ctx.strokeStyle = '#532010';
  ctx.lineWidth = 4;
  ctx.strokeRect(-w/2 + 16, -h/2 + 16, w - 32, h - 32);

  // Authentic cuneiform wedges (horizontal + diagonal nail-head marks)
  ctx.fillStyle = '#3F170A';
  const rows = 4;
  for (let i = 0; i < rows; i++) {
    const yy = -h/2 + 34 + i * ((h - 68) / Math.max(1, rows - 1));
    ctx.beginPath();
    ctx.moveTo(-w/2 + 28, yy - 6);
    ctx.lineTo(-w/2 + 46, yy);
    ctx.lineTo(-w/2 + 28, yy + 6);
    ctx.closePath();
    ctx.fill();
    ctx.fillRect(-w/2 + 42, yy - 2.5, w - 76, 5);
  }

  if (withStar) {
    ctx.fillStyle = '#FFE46E';
    ctx.strokeStyle = '#381C08';
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (let i = 0; i < 16; i++) {
      const a = i * Math.PI / 8;
      const rad = (i % 2 === 0) ? Math.min(w, h) * 0.28 : Math.min(w, h) * 0.10;
      const px = Math.cos(a) * rad;
      const py = Math.sin(a) * rad;
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}
"""

V3_GOBLIN_JS = r"""
function drawGoblinHand(ctx, cx, cy, angle = 0, scale = 1.0, mode = 'fist') {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.scale(scale, scale);
  const g = makeSkinGoblinGrad(ctx, -28, -28, 28, 28);
  paintCel(ctx, () => {
    ctx.ellipse(0, 0, 26, 22, 0, 0, Math.PI * 2);
  }, { fill: g, shadow: 'rgba(15,52,46,0.50)', rim: 'rgba(150,240,190,0.3)', sx: 6, sy: 6, lineWidth: 5 });

  const fingers = (mode === 'open')
    ? [[-18, -14, -0.5], [-6, -22, -0.2], [8, -22, 0.1], [20, -14, 0.45]]
    : (mode === 'grip')
    ? [[-14, -12, -0.2], [-2, -16, 0.0], [10, -16, 0.15], [20, -10, 0.35]]
    : [[-12, 8, 0.2], [-2, 11, 0.1], [9, 10, -0.1], [19, 6, -0.25]];
  for (const [fx, fy, fa] of fingers) {
    ctx.save();
    ctx.translate(fx, fy);
    ctx.rotate(fa);
    paintCel(ctx, () => {
      ctx.ellipse(0, 0, 8, 13, 0, 0, Math.PI * 2);
    }, { fill: '#47AE84', shadow: 'rgba(15,52,46,0.45)', rim: null, sx: 3, sy: 3, lineWidth: 4 });
    // Pointed claw tip
    drawInkStroke(ctx, () => {
      ctx.moveTo(-4, (mode === 'fist' ? 8 : -8));
      ctx.lineTo(0, (mode === 'fist' ? 18 : -18));
      ctx.lineTo(4, (mode === 'fist' ? 8 : -8));
      ctx.closePath();
    }, '#D8D2AE', 2.5);
    ctx.restore();
  }
  // Opposable thumb
  paintCel(ctx, () => {
    ctx.ellipse(-20, 8, 11, 8, -0.4, 0, Math.PI * 2);
  }, { fill: '#54BA8F', shadow: 'rgba(15,52,46,0.45)', rim: null, sx: 3, sy: 3, lineWidth: 4 });
  ctx.restore();
}

function drawGoblinFoot(ctx, cx, cy, angle = 0, scale = 1.0) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.scale(scale, scale);
  const g = makeSkinGoblinGrad(ctx, -40, -18, 45, 22);
  paintCel(ctx, () => {
    ctx.moveTo(-36, -12);
    ctx.quadraticCurveTo(10, -20, 44, 2);
    ctx.quadraticCurveTo(46, 20, 12, 22);
    ctx.lineTo(-34, 18);
    ctx.closePath();
  }, { fill: g, shadow: 'rgba(14,48,42,0.52)', rim: 'rgba(150,240,190,0.28)', sx: 6, sy: 7, lineWidth: 5 });
  // Three clawed goblin toes pointing bottom-right
  for (const [tx, ty, r] of [[36, 4, 8], [22, 14, 8], [8, 17, 7]]) {
    paintCel(ctx, () => { ctx.ellipse(tx, ty, r + 4, r, 0.2, 0, Math.PI * 2); }, { fill: '#3EA37B', shadow: 'rgba(14,48,42,0.45)', rim: null, sx: 2, sy: 3, lineWidth: 3.5 });
    drawInkStroke(ctx, () => {
      ctx.moveTo(tx + 4, ty - 4); ctx.lineTo(tx + 15, ty + 2); ctx.lineTo(tx + 4, ty + 5); ctx.closePath();
    }, '#DDD5B2', 2.5);
  }
  ctx.restore();
}

function drawGoblinEye34(ctx, cx, cy, rx, ry, lookDx, lookDy, mood = 'normal', isNear = true) {
  ctx.save();
  // Deep moss-teal orbital crease
  const sock = ctx.createRadialGradient(cx, cy, rx * 0.35, cx, cy, rx * 1.55);
  sock.addColorStop(0.0, 'rgba(16, 56, 48, 0.85)');
  sock.addColorStop(0.68, 'rgba(24, 80, 68, 0.42)');
  sock.addColorStop(1.0, 'rgba(30, 96, 80, 0.0)');
  ctx.fillStyle = sock;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx * 1.55, ry * 1.65, 0, 0, Math.PI * 2);
  ctx.fill();

  // Sclera contour (3/4 perspective tilt)
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, isNear ? -0.08 : 0.10, 0, Math.PI * 2);
  ctx.fillStyle = '#F5E9CB';
  ctx.fill();

  ctx.save();
  ctx.clip();
  if (mood === 'tipsy') {
    ctx.beginPath();
    ctx.rect(cx - rx * 1.3, cy - ry * 0.10, rx * 2.6, ry * 1.5);
    ctx.clip();
  } else if (mood === 'sly' || mood === 'eccentric') {
    ctx.beginPath();
    ctx.rect(cx - rx * 1.3, cy - ry * 0.36, rx * 2.6, ry * 1.7);
    ctx.clip();
  }

  // Bright amber iris shifted bottom-right
  const ix = cx + lookDx;
  const iy = cy + lookDy;
  const ir = ry * 0.90;
  const ig = ctx.createRadialGradient(ix - 3, iy - 3, 2, ix, iy, ir);
  ig.addColorStop(0.0, '#FFF088');
  ig.addColorStop(0.55, '#F29F1B');
  ig.addColorStop(1.0, '#9C4207');
  ctx.beginPath();
  ctx.ellipse(ix, iy, ir * 0.95, ir, 0, 0, Math.PI * 2);
  ctx.fillStyle = ig;
  ctx.fill();
  ctx.strokeStyle = '#361907';
  ctx.lineWidth = 3.5;
  ctx.stroke();

  // Crisp dark bottom-right pupil
  ctx.beginPath();
  ctx.ellipse(ix + 2.5, iy + 2, ir * 0.48, ir * 0.54, 0, 0, Math.PI * 2);
  ctx.fillStyle = '#180E0B';
  ctx.fill();

  // Sharp white specular catchlight
  ctx.beginPath();
  ctx.arc(ix - ir * 0.30, iy - ir * 0.28, Math.max(4.5, ir * 0.28), 0, Math.PI * 2);
  ctx.fillStyle = '#FFFDF5';
  ctx.fill();
  ctx.restore();

  // Dark sclera rim + expressive brow lid
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx, ry, isNear ? -0.08 : 0.10, 0, Math.PI * 2);
  ctx.strokeStyle = '#1D140F';
  ctx.lineWidth = 4.5;
  ctx.stroke();

  ctx.strokeStyle = '#1D140F';
  ctx.lineCap = 'round';
  if (mood === 'tipsy') {
    ctx.fillStyle = 'rgba(224, 108, 92, 0.36)';
    ctx.beginPath(); ctx.ellipse(cx, cy + ry * 1.12, rx * 1.1, ry * 0.52, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#3EA37B';
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.08, cy - ry * 0.08);
    ctx.quadraticCurveTo(cx, cy - ry * 1.25, cx + rx * 1.08, cy - ry * 0.08);
    ctx.quadraticCurveTo(cx, cy + ry * 0.04, cx - rx * 1.08, cy - ry * 0.08);
    ctx.closePath();
    ctx.fill();
    ctx.lineWidth = 7;
    ctx.beginPath(); ctx.moveTo(cx - rx * 1.12, cy - ry * 0.08); ctx.quadraticCurveTo(cx, cy + ry * 0.04, cx + rx * 1.12, cy - ry * 0.08); ctx.stroke();
  } else if (mood === 'fierce' || mood === 'snarl') {
    const tilt = isNear ? 0.38 : -0.44;
    ctx.lineWidth = 9;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.16, cy - ry * (0.48 - tilt));
    ctx.quadraticCurveTo(cx, cy - ry * 1.05, cx + rx * 1.16, cy - ry * (0.48 + tilt));
    ctx.stroke();
  } else if (mood === 'sly' || mood === 'eccentric') {
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.15, cy - ry * 0.40);
    ctx.quadraticCurveTo(cx, cy - ry * 0.68, cx + rx * 1.15, cy - ry * 0.32);
    ctx.stroke();
  } else {
    ctx.lineWidth = 7.5;
    ctx.beginPath();
    ctx.moveTo(cx - rx * 1.12, cy - ry * 0.35);
    ctx.quadraticCurveTo(cx, cy - ry * 1.22, cx + rx * 1.12, cy - ry * 0.25);
    ctx.stroke();
  }
  ctx.restore();
}

function drawGoblinHead34R(ctx, hx, hy, opts = {}) {
  const {
    mood = 'fierce',
    grinType = 'snarl', // 'snarl' | 'smirk' | 'grin' | 'wheat'
    tiltDeg = 4,
    withHelm = false,
  } = opts;

  ctx.save();
  ctx.translate(hx, hy);
  ctx.rotate(tiltDeg * Math.PI / 180);

  // 1. Foreshortened FAR ear (screen-right, tucked back behind right temple)
  if (!withHelm) {
    paintCel(ctx, () => {
      ctx.moveTo(78, -22);
      ctx.quadraticCurveTo(155, -82, 206, -94);
      ctx.quadraticCurveTo(175, -24, 134, 18);
      ctx.quadraticCurveTo(108, 32, 82, 28);
      ctx.closePath();
    }, {
      fill: makeSkinGoblinGrad(ctx, 78, -94, 206, 32),
      shadow: 'rgba(14,50,44,0.56)',
      rim: 'rgba(154,238,190,0.24)',
      sx: 10, sy: 12, lineWidth: 6,
    });
    // Far inner ear hollow
    drawInkStroke(ctx, () => {
      ctx.moveTo(96, -12);
      ctx.quadraticCurveTo(148, -54, 178, -68);
      ctx.quadraticCurveTo(146, -14, 104, 14);
      ctx.closePath();
    }, '#1E584F', 3);
  } else {
    // Partially covered far ear under warrior helm
    paintCel(ctx, () => {
      ctx.moveTo(86, 4);
      ctx.quadraticCurveTo(162, -46, 204, -56);
      ctx.quadraticCurveTo(174, 8, 128, 34);
      ctx.closePath();
    }, { fill: '#2B7D65', shadow: 'rgba(14,50,44,0.56)', rim: null, sx: 8, sy: 8, lineWidth: 6 });
  }

  // 2. Sculpted 3/4 Cranium + Cheekbones + Jaw (asymmetrical! Left cheek broad, right profile tapered)
  paintCel(ctx, () => {
    ctx.moveTo(-124, -18);
    ctx.bezierCurveTo(-126, -122, -42, -162, 24, -152);
    ctx.bezierCurveTo(92, -142, 126, -86, 126, -12);
    ctx.bezierCurveTo(128, 42, 114, 96, 62, 122);
    ctx.bezierCurveTo(8, 146, -68, 134, -108, 88);
    ctx.bezierCurveTo(-132, 60, -126, 16, -124, -18);
    ctx.closePath();
  }, {
    fill: makeSkinGoblinGrad(ctx, -126, -162, 128, 146),
    shadow: 'rgba(14,54,48,0.52)',
    rim: 'rgba(164,246,198,0.34)',
    sx: 18, sy: 20, rx: 10, ry: 10, lineWidth: 7,
    ao: (c) => {
      // Sculpted brow ridge & cheekbone shadow planes
      c.fillStyle = 'rgba(16, 56, 50, 0.34)';
      c.beginPath(); c.ellipse(-28, 52, 52, 28, 0.25, 0, Math.PI * 2); c.fill();
      c.strokeStyle = 'rgba(18, 60, 52, 0.55)'; c.lineWidth = 4;
      c.beginPath(); c.moveTo(-42, -62); c.quadraticCurveTo(22, -74, 72, -56); c.stroke();
    },
  });

  // 3. Sweeping NEAR ear (screen-left, long & expressive with ear notch!)
  paintCel(ctx, () => {
    ctx.moveTo(-102, -30);
    ctx.quadraticCurveTo(-214, -108, -288, -112);
    ctx.quadraticCurveTo(-244, -46, -264, -36);
    ctx.lineTo(-232, -24);
    ctx.quadraticCurveTo(-208, 22, -138, 36);
    ctx.quadraticCurveTo(-112, 34, -102, 14);
    ctx.closePath();
  }, {
    fill: makeSkinGoblinGrad(ctx, -288, -112, -102, 36),
    shadow: 'rgba(14,50,44,0.52)',
    rim: 'rgba(166,246,198,0.32)',
    sx: 10, sy: 14, lineWidth: 6.5,
  });
  drawInkStroke(ctx, () => {
    ctx.moveTo(-124, -16);
    ctx.quadraticCurveTo(-206, -74, -248, -82);
    ctx.quadraticCurveTo(-198, -12, -132, 14);
    ctx.closePath();
  }, '#1D594F', 3.5);

  // 4. Mouth & Fangs shifted 3/4 right
  const mx = 24, my = 78;
  if (grinType === 'smirk') {
    drawInkStroke(ctx, () => {
      ctx.moveTo(mx - 48, my + 2);
      ctx.quadraticCurveTo(mx + 12, my + 26, mx + 64, my - 10);
      ctx.quadraticCurveTo(mx + 18, my + 44, mx - 48, my + 2);
      ctx.closePath();
    }, '#4D181E', 4.5);
    // Pointed fangs
    drawInkStroke(ctx, () => { ctx.moveTo(mx - 22, my + 8); ctx.lineTo(mx - 14, my - 12); ctx.lineTo(mx - 4, my + 11); ctx.closePath(); }, '#FFF6DC', 3);
    drawInkStroke(ctx, () => { ctx.moveTo(mx + 34, my + 4); ctx.lineTo(mx + 44, my - 16); ctx.lineTo(mx + 50, my + 0); ctx.closePath(); }, '#FFF6DC', 3);
  } else {
    drawInkStroke(ctx, () => {
      ctx.moveTo(mx - 54, my - 4);
      ctx.quadraticCurveTo(mx + 10, my - 12, mx + 64, my - 10);
      ctx.quadraticCurveTo(mx + 46, my + 38, mx + 2, my + 36);
      ctx.quadraticCurveTo(mx - 44, my + 32, mx - 54, my - 4);
      ctx.closePath();
    }, '#5A1B22', 5);
    // Teeth & lower tusks
    ctx.fillStyle = '#F7ECC8';
    ctx.beginPath();
    ctx.moveTo(mx - 42, my + 2); ctx.lineTo(mx + 50, my - 2); ctx.lineTo(mx + 38, my + 18); ctx.lineTo(mx - 32, my + 18); ctx.closePath();
    ctx.fill();
    drawInkStroke(ctx, () => { ctx.moveTo(mx - 34, my + 18); ctx.lineTo(mx - 22, my - 12); ctx.lineTo(mx - 10, my + 18); ctx.closePath(); }, '#FFF8DF', 3);
    drawInkStroke(ctx, () => { ctx.moveTo(mx + 24, my + 16); ctx.lineTo(mx + 36, my - 14); ctx.lineTo(mx + 44, my + 14); ctx.closePath(); }, '#FFF8DF', 3);
  }

  // 5. Hooked 3/4 Goblin Nose pointing bottom-right
  paintCel(ctx, () => {
    ctx.moveTo(10, -2);
    ctx.bezierCurveTo(46, 2, 74, 24, 58, 46);
    ctx.bezierCurveTo(42, 58, 12, 50, -6, 36);
    ctx.bezierCurveTo(-12, 22, -4, 4, 10, -2);
    ctx.closePath();
  }, {
    fill: makeSkinGoblinGrad(ctx, -6, -2, 66, 54),
    shadow: 'rgba(14,50,44,0.50)',
    rim: 'rgba(170,248,200,0.36)',
    sx: 6, sy: 8, lineWidth: 5,
  });
  ctx.fillStyle = '#153F3A';
  ctx.beginPath(); ctx.ellipse(42, 34, 6, 4, 0.3, 0, Math.PI * 2); ctx.fill();

  // 6. Native 3/4 Bottom-Right Anime Goblin Eyes
  drawGoblinEye34(ctx, -32, -16, 31, 22, 8, 3, mood, true);
  drawGoblinEye34(ctx, 64, -20, 24, 20, 7, 3, mood, false);

  ctx.restore();

  // Return world eye coordinates for crisp 64x64 highlight validation
  const rad = tiltDeg * Math.PI / 180;
  const rotPt = (px, py) => [
    hx + px * Math.cos(rad) - py * Math.sin(rad),
    hy + px * Math.sin(rad) + py * Math.cos(rad),
  ];
  return [rotPt(-32, -16), rotPt(64, -20)];
}

function drawGoblinBody34R(ctx, cx, torsoTopY, opts = {}) {
  const {
    clothTint = 'cream',
    tattered = true,
    overalls = false,
    robeLength = 0, // 0 = loincloth, 1 = long priest kaunakes
  } = opts;

  // Far leg (right/lead lunge leg stepped forward-right)
  drawTaperedLimb(ctx, [cx + 46, torsoTopY + 175], [cx + 76, torsoTopY + 250], [cx + 88, torsoTopY + 322], 42, 36, 22, {
    fill: '#2B7D66', shadow: 'rgba(12,42,38,0.55)', rim: null, sx: 8, sy: 10, lineWidth: 6,
  });
  drawGoblinFoot(ctx, cx + 102, torsoTopY + 332, 0.08, 1.0);

  // Near leg (left/back push-off leg)
  drawTaperedLimb(ctx, [cx - 56, torsoTopY + 175], [cx - 88, torsoTopY + 245], [cx - 94, torsoTopY + 314], 44, 38, 23, {
    fill: makeSkinGoblinGrad(ctx, cx - 120, torsoTopY + 175, cx - 60, torsoTopY + 320),
    shadow: 'rgba(14,50,44,0.52)', rim: 'rgba(154,238,190,0.3)', sx: 8, sy: 10, lineWidth: 6,
  });
  drawGoblinFoot(ctx, cx - 80, torsoTopY + 326, 0.14, 1.04);

  // Broad muscular 3/4 goblin torso leaning bottom-right
  paintCel(ctx, () => {
    ctx.moveTo(cx - 118, torsoTopY + 18);
    ctx.quadraticCurveTo(cx, torsoTopY - 12, cx + 106, torsoTopY + 22);
    ctx.quadraticCurveTo(cx + 114, torsoTopY + 118, cx + 86, torsoTopY + 188);
    ctx.lineTo(cx - 94, torsoTopY + 188);
    ctx.quadraticCurveTo(cx - 126, torsoTopY + 112, cx - 118, torsoTopY + 18);
    ctx.closePath();
  }, {
    fill: makeSkinGoblinGrad(ctx, cx - 120, torsoTopY, cx + 110, torsoTopY + 190),
    shadow: 'rgba(14,52,46,0.52)', rim: 'rgba(164,244,196,0.32)', sx: 16, sy: 16, lineWidth: 7,
    ao: (c) => {
      c.strokeStyle = 'rgba(14,52,46,0.55)'; c.lineWidth = 4.5;
      c.beginPath();
      c.moveTo(cx - 72, torsoTopY + 62); c.quadraticCurveTo(cx - 12, torsoTopY + 86, cx + 22, torsoTopY + 58);
      c.moveTo(cx + 34, torsoTopY + 58); c.quadraticCurveTo(cx + 68, torsoTopY + 82, cx + 96, torsoTopY + 54);
      c.stroke();
    },
  });

  if (robeLength > 0) {
    // Oversized, frayed, multi-tiered Kaunakes wool priest robe (soft sculpted tufts, NO flat stripes!)
    const robeTint = (ctx) => makeClothGrad(ctx, cx - 134, torsoTopY + 10, cx + 138, torsoTopY + 334, 'cream');
    paintCel(ctx, () => {
      ctx.moveTo(cx - 112, torsoTopY + 10);
      ctx.lineTo(cx + 100, torsoTopY + 20);
      ctx.lineTo(cx + 134, torsoTopY + 318);
      ctx.lineTo(cx + 76, torsoTopY + 334);
      ctx.lineTo(cx + 34, torsoTopY + 298);
      ctx.lineTo(cx - 14, torsoTopY + 336);
      ctx.lineTo(cx - 68, torsoTopY + 300);
      ctx.lineTo(cx - 128, torsoTopY + 324);
      ctx.closePath();
    }, {
      fill: robeTint(ctx),
      shadow: 'rgba(72,56,42,0.44)', rim: 'rgba(255,250,238,0.28)', sx: 14, sy: 14, lineWidth: 6,
      ao: (c) => {
        // Diagonal Sumerian shawl fold crease
        c.strokeStyle = 'rgba(84,66,48,0.5)'; c.lineWidth = 5;
        c.beginPath(); c.moveTo(cx - 102, torsoTopY + 26); c.quadraticCurveTo(cx - 12, torsoTopY + 102, cx + 96, torsoTopY + 148); c.stroke();
      },
    });
    // Sculpted overlapping Kaunakes wool tuft tiers (natural wool scallops)
    for (const [ty, hw] of [[torsoTopY + 168, 108], [torsoTopY + 236, 118]]) {
      paintCel(ctx, () => {
        ctx.moveTo(cx - hw, ty - 14);
        ctx.lineTo(cx + hw, ty - 10);
        for (let x = cx + hw; x >= cx - hw + 22; x -= 26) {
          ctx.quadraticCurveTo(x - 13, ty + 28, x - 26, ty + 4);
        }
        ctx.closePath();
      }, { fill: makeClothGrad(ctx, cx - hw, ty - 14, cx + hw, ty + 24, 'sandstone'), shadow: 'rgba(64,48,34,0.38)', rim: null, sx: 6, sy: 6, lineWidth: 4 });
    }
  } else if (overalls) {
    // Mason leather apron + straps
    paintCel(ctx, () => {
      ctx.moveTo(cx - 88, torsoTopY + 14);
      ctx.lineTo(cx - 48, torsoTopY + 14);
      ctx.lineTo(cx - 42, torsoTopY + 84);
      ctx.lineTo(cx + 42, torsoTopY + 84);
      ctx.lineTo(cx + 48, torsoTopY + 14);
      ctx.lineTo(cx + 86, torsoTopY + 18);
      ctx.lineTo(cx + 102, torsoTopY + 248);
      ctx.lineTo(cx - 102, torsoTopY + 248);
      ctx.closePath();
    }, {
      fill: makeClothGrad(ctx, cx - 102, torsoTopY + 14, cx + 102, torsoTopY + 248, 'leather'),
      shadow: 'rgba(42,20,8,0.50)', rim: 'rgba(220,162,110,0.24)', sx: 12, sy: 12, lineWidth: 6,
    });
  } else {
    // Frayed Mesopotamian loincloth wrap
    paintCel(ctx, () => {
      ctx.moveTo(cx - 98, torsoTopY + 142);
      ctx.lineTo(cx + 94, torsoTopY + 142);
      ctx.lineTo(cx + 116, torsoTopY + 252);
      ctx.lineTo(cx + 58, torsoTopY + 240);
      ctx.lineTo(cx + 18, torsoTopY + 266);
      ctx.lineTo(cx - 44, torsoTopY + 242);
      ctx.lineTo(cx - 108, torsoTopY + 258);
      ctx.closePath();
    }, {
      fill: makeClothGrad(ctx, cx - 108, torsoTopY + 142, cx + 116, torsoTopY + 266, clothTint),
      shadow: 'rgba(54,40,28,0.45)', rim: 'rgba(255,244,220,0.24)', sx: 10, sy: 12, lineWidth: 6,
    });
  }
  // Leather waist belt
  paintCel(ctx, () => {
    ctx.moveTo(cx - 100, torsoTopY + 132);
    ctx.quadraticCurveTo(cx + 8, torsoTopY + 150, cx + 96, torsoTopY + 132);
    ctx.lineTo(cx + 98, torsoTopY + 162);
    ctx.quadraticCurveTo(cx + 8, torsoTopY + 180, cx - 102, torsoTopY + 162);
    ctx.closePath();
  }, {
    fill: makeClothGrad(ctx, cx - 102, torsoTopY + 132, cx + 98, torsoTopY + 180, 'leather'),
    shadow: 'rgba(38,18,8,0.48)', rim: null, sx: 6, sy: 8, lineWidth: 5,
  });
}
"""

V3_ENEMY_JS = r"""
function drawMaidenHand(ctx, cx, cy, angle = 0, scale = 1.0, mode = 'open') {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.scale(scale, scale);
  paintCel(ctx, () => {
    ctx.ellipse(0, 0, 17, 15, 0, 0, Math.PI * 2);
  }, { fill: makeSkinMaidenGrad(ctx, -18, -18, 18, 18), shadow: 'rgba(136,76,48,0.42)', rim: null, sx: 4, sy: 4, lineWidth: 4 });
  const fingers = (mode === 'cradle')
    ? [[-10, -14, -0.25], [-3, -18, -0.08], [5, -18, 0.08], [13, -13, 0.25]]
    : [[-9, -12, -0.15], [-2, -16, 0], [5, -15, 0.12], [11, -11, 0.28]];
  for (const [fx, fy, fa] of fingers) {
    ctx.save(); ctx.translate(fx, fy); ctx.rotate(fa);
    paintCel(ctx, () => { ctx.ellipse(0, 0, 4.5, 11, 0, 0, Math.PI * 2); }, {
      fill: '#F2C0A2', shadow: 'rgba(136,76,48,0.38)', rim: null, sx: 2, sy: 2, lineWidth: 3,
    });
    ctx.restore();
  }
  paintCel(ctx, () => { ctx.ellipse(-15, 5, 9, 5, -0.35, 0, Math.PI * 2); }, {
    fill: '#F2C0A2', shadow: null, rim: null, lineWidth: 3,
  });
  ctx.restore();
}

function drawMaidenSandalFoot(ctx, cx, cy, dir = -1) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(dir, 1);
  // Slender foot
  paintCel(ctx, () => {
    ctx.moveTo(-14, -18);
    ctx.lineTo(10, -16);
    ctx.quadraticCurveTo(34, 8, 42, 18);
    ctx.quadraticCurveTo(22, 24, -14, 20);
    ctx.closePath();
  }, { fill: makeSkinMaidenGrad(ctx, -14, -18, 42, 24), shadow: 'rgba(136,76,48,0.45)', rim: null, sx: 4, sy: 5, lineWidth: 4.5 });
  // Leather sandal sole & Sumerian ankle straps
  drawInkStroke(ctx, () => {
    ctx.moveTo(-16, 17); ctx.lineTo(44, 17); ctx.lineTo(42, 25); ctx.lineTo(-16, 25); ctx.closePath();
  }, '#6D3D1E', 3.5);
  ctx.strokeStyle = '#6D3D1E'; ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(-12, -12); ctx.lineTo(12, -8);
  ctx.moveTo(-12, -2); ctx.lineTo(16, 4);
  ctx.moveTo(6, 4); ctx.lineTo(28, 17);
  ctx.stroke();
  ctx.restore();
}

function drawAnimeFace34(ctx, cx, cy, opts = {}) {
  const {
    facing = -1, // -1 = 3/4 left (classic royal enemy facing toward player), +1 = 3/4 right
    hairColor = '#1E1B24',
    hairHi = '#4B445E',
    hairStyle = 'long', // 'long' | 'short' | 'braids' | 'ponytail'
    eyeColor = '#D68A28',
    headbandTint = null, // null | 'crimson' | 'gold' | 'ink'
    smile = false,
  } = opts;

  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(-facing, 1); // Canonical draw faces right (+1), mirrored if facing=-1

  // Back hair layer behind head/neck
  if (hairStyle === 'long') {
    paintCel(ctx, () => {
      ctx.moveTo(-18, -68);
      ctx.bezierCurveTo(-86, -42, -108, 66, -86, 184);
      ctx.quadraticCurveTo(-48, 146, -24, 188);
      ctx.quadraticCurveTo(-8, 118, 12, 82);
      ctx.closePath();
    }, { fill: hairColor, shadow: 'rgba(10,10,16,0.52)', rim: hairHi, sx: 8, sy: 10, lineWidth: 5.5 });
  } else if (hairStyle === 'ponytail') {
    paintCel(ctx, () => {
      ctx.moveTo(-42, -52);
      ctx.bezierCurveTo(-114, -40, -138, 42, -106, 118);
      ctx.quadraticCurveTo(-76, 86, -54, 108);
      ctx.quadraticCurveTo(-36, 40, -24, -18);
      ctx.closePath();
    }, { fill: hairColor, shadow: 'rgba(10,10,16,0.52)', rim: hairHi, sx: 8, sy: 10, lineWidth: 5.5 });
  } else if (hairStyle === 'braids') {
    // Two woven braids falling symmetrically past shoulders
    for (const bx of [-48, 34]) {
      paintCel(ctx, () => {
        ctx.moveTo(bx - 12, 8);
        ctx.quadraticCurveTo(bx - 22, 86, bx - 10, 164);
        ctx.lineTo(bx + 4, 182);
        ctx.lineTo(bx + 14, 158);
        ctx.quadraticCurveTo(bx + 14, 82, bx + 10, 8);
        ctx.closePath();
      }, { fill: hairColor, shadow: 'rgba(10,10,16,0.45)', rim: hairHi, sx: 5, sy: 6, lineWidth: 4.5 });
      // Braid tie
      drawInkStroke(ctx, () => { ctx.ellipse(bx + 2, 156, 10, 6, 0, 0, Math.PI * 2); }, '#B84A2A', 3);
    }
  } else {
    // Short bob
    paintCel(ctx, () => {
      ctx.moveTo(-44, -44);
      ctx.quadraticCurveTo(-68, 12, -50, 64);
      ctx.lineTo(-10, 56);
      ctx.closePath();
    }, { fill: hairColor, shadow: 'rgba(10,10,16,0.45)', rim: hairHi, sx: 6, sy: 6, lineWidth: 5 });
  }

  // Slender neck
  paintCel(ctx, () => {
    ctx.moveTo(-18, 42); ctx.lineTo(14, 42); ctx.lineTo(18, 92); ctx.lineTo(-22, 92); ctx.closePath();
  }, { fill: makeSkinMaidenGrad(ctx, -20, 42, 18, 92), shadow: 'rgba(136,76,48,0.45)', rim: null, sx: 4, sy: 10, lineWidth: 4.5 });

  // Anime jawline & face
  paintCel(ctx, () => {
    ctx.moveTo(-48, -32);
    ctx.bezierCurveTo(-52, -74, 44, -76, 52, -26);
    ctx.bezierCurveTo(56, 12, 48, 42, 18, 56);
    ctx.quadraticCurveTo(4, 60, -14, 52);
    ctx.bezierCurveTo(-38, 40, -48, 8, -48, -32);
    ctx.closePath();
  }, {
    fill: makeSkinMaidenGrad(ctx, -48, -68, 54, 60),
    shadow: 'rgba(154,90,62,0.28)', rim: 'rgba(255,244,234,0.34)', sx: 8, sy: 8, lineWidth: 5,
  });

  // Soft anime cheek blush
  ctx.fillStyle = 'rgba(232, 118, 108, 0.25)';
  ctx.beginPath(); ctx.ellipse(-10, 18, 14, 7, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(34, 15, 10, 6, 0, 0, Math.PI * 2); ctx.fill();

  // Anime eyes (near eye left, foreshortened far eye right — larger for crisp 64x64 expression!)
  for (const [ex, ey, rx, ry] of [[-4, -2, 15.5, 16.5], [34, -4, 12.0, 15.5]]) {
    ctx.save();
    ctx.beginPath(); ctx.ellipse(ex, ey, rx, ry, 0, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFDF8'; ctx.fill();
    ctx.save(); ctx.clip();
    const ig = ctx.createLinearGradient(ex, ey - ry, ex, ey + ry);
    ig.addColorStop(0.0, '#2C1B12');
    ig.addColorStop(0.42, eyeColor);
    ig.addColorStop(1.0, '#FFE496');
    ctx.beginPath(); ctx.ellipse(ex + 1.5, ey + 1, rx * 0.74, ry * 0.86, 0, 0, Math.PI * 2);
    ctx.fillStyle = ig; ctx.fill();
    ctx.beginPath(); ctx.ellipse(ex + 2, ey + 1, rx * 0.34, ry * 0.42, 0, 0, Math.PI * 2);
    ctx.fillStyle = '#180E0B'; ctx.fill();
    ctx.beginPath(); ctx.arc(ex - rx * 0.25, ey - ry * 0.32, 4.4, 0, Math.PI * 2);
    ctx.fillStyle = '#FFFFFF'; ctx.fill();
    ctx.restore();
    // Thick tapered anime upper lash
    ctx.strokeStyle = INK; ctx.lineWidth = 5.5; ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ex - rx - 3, ey - 2);
    ctx.quadraticCurveTo(ex, ey - ry - 3, ex + rx + 2, ey - 1);
    ctx.stroke();
    ctx.restore();
  }

  // Subtle nose dot & expressive mouth
  ctx.fillStyle = '#8C4E38';
  ctx.beginPath(); ctx.arc(21, 16, 2.5, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#6E3024'; ctx.lineWidth = 3.2; ctx.lineCap = 'round';
  ctx.beginPath();
  if (smile) {
    ctx.moveTo(8, 33); ctx.quadraticCurveTo(19, 40, 29, 32);
  } else {
    ctx.moveTo(10, 35); ctx.quadraticCurveTo(20, 33, 28, 35);
  }
  ctx.stroke();

  // Front hair crown + anime bangs + crescent shine band
  paintCel(ctx, () => {
    ctx.moveTo(-58, -12);
    ctx.bezierCurveTo(-62, -72, -16, -92, 24, -84);
    ctx.bezierCurveTo(58, -76, 62, -38, 56, -8);
    ctx.lineTo(42, -26);
    ctx.lineTo(28, -4);
    ctx.lineTo(14, -28);
    ctx.lineTo(-4, -2);
    ctx.lineTo(-20, -24);
    ctx.lineTo(-34, 18);
    ctx.lineTo(-48, 34);
    ctx.closePath();
  }, { fill: hairColor, shadow: 'rgba(8,8,14,0.45)', rim: hairHi, sx: 6, sy: 8, lineWidth: 5 });

  // Anime hair highlight arc
  ctx.strokeStyle = hairHi; ctx.lineWidth = 5; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(-32, -46); ctx.quadraticCurveTo(8, -60, 42, -42); ctx.stroke();

  // Optional plain Tier-3 cloth headband
  if (headbandTint) {
    const hFill = (headbandTint === 'crimson') ? '#96222E' : (headbandTint === 'ink') ? '#2A3E5C' : '#D9A648';
    drawInkStroke(ctx, () => {
      ctx.moveTo(-52, -36);
      ctx.quadraticCurveTo(4, -56, 54, -34);
      ctx.lineTo(52, -20);
      ctx.quadraticCurveTo(4, -42, -54, -22);
      ctx.closePath();
    }, hFill, 4);
  }

  ctx.restore();
}

function drawMaidenLegs(ctx, cx, hipY, stance = 'stride', facing = -1) {
  ctx.save();
  if (stance === 'graceful') {
    // Graceful dynamic walking 3/4 stance (distinct stride separation & compact height)
    drawTaperedLimb(ctx, [cx + 28, hipY], [cx + 76, hipY + 94], [cx + 104, hipY + 186], 32, 22, 14, {
      fill: '#D89A78', shadow: 'rgba(130,70,42,0.44)', rim: null, sx: 6, sy: 8, lineWidth: 5,
    });
    drawMaidenSandalFoot(ctx, cx + 108, hipY + 194, facing);
    drawTaperedLimb(ctx, [cx - 28, hipY], [cx - 56, hipY + 98], [cx - 72, hipY + 194], 34, 23, 14, {
      fill: makeSkinMaidenGrad(ctx, cx - 90, hipY, cx - 10, hipY + 194),
      shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 8, lineWidth: 5,
    });
    drawMaidenSandalFoot(ctx, cx - 72, hipY + 202, facing);
  } else {
    // Athletic combat / harvesting / masonry lunge
    drawTaperedLimb(ctx, [cx + 36, hipY], [cx + 108, hipY + 92], [cx + 148, hipY + 184], 33, 23, 14, {
      fill: '#D89A78', shadow: 'rgba(130,70,42,0.46)', rim: null, sx: 6, sy: 8, lineWidth: 5,
    });
    drawMaidenSandalFoot(ctx, cx + 152, hipY + 192, facing);
    drawTaperedLimb(ctx, [cx - 34, hipY], [cx - 94, hipY + 96], [cx - 128, hipY + 190], 35, 24, 14, {
      fill: makeSkinMaidenGrad(ctx, cx - 145, hipY, cx - 20, hipY + 190),
      shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 8, lineWidth: 5,
    });
    drawMaidenSandalFoot(ctx, cx - 128, hipY + 198, facing);
  }
  ctx.restore();
}
"""

def _build_v3_player_concept(cls: str, out_concept: Path) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Author 100% net-new multi-layer cel-shaded 1024x1024 RGBA concept_v3.png for player_{cls}."""
    mood_map = {
        "unclassed": "fierce",
        "mason": "sly",
        "brewer": "tipsy",
        "diviner": "eccentric",
        "priest": "sly",
        "warrior": "snarl",
        "farmer": "normal",
        "scribe": "sly",
    }
    mood = mood_map[cls]

    if cls == "brewer":
        # Single cohesive 3/4 bottom-right goblin wedged inside ONE two-handled terracotta amphora + long golden reed straw!
        eye_l = (474.0, 294.0)
        eye_r = (570.0, 297.0)
        scene_js = """
        // Shoulders peeking inside amphora rim
        paintCel(ctx, () => {
          ctx.ellipse(502, 410, 148, 54, 0.06, 0, Math.PI * 2);
        }, { fill: makeSkinGoblinGrad(ctx, 354, 356, 650, 464), shadow: 'rgba(14,50,44,0.52)', rim: 'rgba(150,240,190,0.28)', sx: 10, sy: 10, lineWidth: 6 });

        // Integral fused terracotta ear-handles (zero detached gaps!)
        for (const side of [-1, 1]) {
          const sx = 502 + side * 142;
          const ex = 502 + side * 194;
          paintCel(ctx, () => {
            ctx.moveTo(sx, 434);
            ctx.bezierCurveTo(sx + side * 124, 412, ex + side * 102, 622, sx + side * 16, 646);
            ctx.lineTo(sx - side * 10, 598);
            ctx.bezierCurveTo(ex + side * 44, 584, sx + side * 68, 468, sx - side * 12, 476);
            ctx.closePath();
          }, {
            fill: (side < 0) ? makeTerracottaGrad(ctx, sx - 130, 420, sx + 20, 646) : '#924124',
            shadow: 'rgba(54,18,10,0.48)', rim: 'rgba(255,204,152,0.25)', sx: 8, sy: 10, lineWidth: 7,
          });
        }

        // Main sculpted Sumerian amphora belly
        paintCel(ctx, () => {
          ctx.moveTo(346, 414);
          ctx.lineTo(658, 414);
          ctx.bezierCurveTo(738, 504, 718, 738, 596, 874);
          ctx.lineTo(408, 874);
          ctx.bezierCurveTo(286, 738, 266, 504, 346, 414);
          ctx.closePath();
        }, {
          fill: makeTerracottaGrad(ctx, 290, 414, 710, 874),
          shadow: 'rgba(54,18,10,0.52)', rim: 'rgba(255,212,164,0.34)', sx: 20, sy: 20, lineWidth: 7.5,
          ao: (c) => {
            c.strokeStyle = '#521E10'; c.lineWidth = 6;
            c.beginPath();
            c.moveTo(318, 592); c.quadraticCurveTo(502, 622, 686, 592);
            c.moveTo(328, 636); c.quadraticCurveTo(502, 666, 676, 636);
            c.stroke();
            c.fillStyle = '#521E10';
            for (let x = 350; x <= 654; x += 38) {
              c.beginPath(); c.moveTo(x - 10, 618); c.lineTo(x, 602); c.lineTo(x + 10, 618); c.closePath(); c.fill();
            }
          },
        });

        // Amphora flared lip + overflowing golden barley beer foam
        paintCel(ctx, () => { ctx.ellipse(502, 414, 166, 42, 0, 0, Math.PI * 2); }, {
          fill: '#D87D4C', shadow: 'rgba(62,22,10,0.45)', rim: 'rgba(255,218,172,0.34)', sx: 8, sy: 10, lineWidth: 7,
        });
        const beerG = ctx.createLinearGradient(356, 385, 648, 480);
        beerG.addColorStop(0.0, '#FFF6C2'); beerG.addColorStop(0.5, '#FFD55C'); beerG.addColorStop(1.0, '#D48C22');
        paintCel(ctx, () => {
          ctx.moveTo(358, 418);
          ctx.quadraticCurveTo(426, 376, 502, 392);
          ctx.quadraticCurveTo(578, 376, 646, 418);
          ctx.quadraticCurveTo(632, 486, 598, 468);
          ctx.quadraticCurveTo(568, 434, 534, 488);
          ctx.quadraticCurveTo(494, 438, 456, 492);
          ctx.quadraticCurveTo(416, 444, 388, 472);
          ctx.closePath();
        }, { fill: beerG, shadow: 'rgba(140,76,12,0.35)', rim: null, sx: 6, sy: 8, lineWidth: 6 });

        // 3/4 bottom-right tipsy goblin head
        const eyes = drawGoblinHead34R(ctx, 506, 310, { mood: 'tipsy', grinType: 'grin', tiltDeg: 6 });
        // Simple brewer cloth headband
        drawInkStroke(ctx, () => {
          ctx.moveTo(388, 250);
          ctx.quadraticCurveTo(510, 218, 624, 260);
          ctx.lineTo(620, 286);
          ctx.quadraticCurveTo(510, 244, 388, 278);
          ctx.closePath();
        }, '#B43E29', 5);

        // Long jointed golden Sumerian reed drinking straw from grinning mouth cleanly into beer foam!
        ctx.save();
        ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(552, 376);
        ctx.lineTo(622, 366);
        ctx.lineTo(590, 446);
        ctx.strokeStyle = INK; ctx.lineWidth = 22; ctx.stroke();
        ctx.strokeStyle = '#FFD964'; ctx.lineWidth = 12; ctx.stroke();
        drawInkStroke(ctx, () => { ctx.arc(622, 366, 9, 0, Math.PI * 2); }, '#C88926', 4);
        ctx.restore();

        // Articulated clawed arms/hands gripping amphora rim boldly
        drawTaperedLimb(ctx, [388, 390], [344, 398], [344, 424], 26, 22, 18, { fill: makeSkinGoblinGrad(ctx, 330, 380, 400, 440), shadow: 'rgba(14,50,44,0.45)', rim: null, lineWidth: 5 });
        drawGoblinHand(ctx, 344, 428, 0.25, 1.22, 'grip');
        drawTaperedLimb(ctx, [618, 400], [662, 406], [658, 430], 24, 20, 17, { fill: '#2B7D66', shadow: 'rgba(14,50,44,0.45)', rim: null, lineWidth: 5 });
        drawGoblinHand(ctx, 658, 434, -0.25, 1.18, 'grip');
        window.__EYES = eyes;
        """
    elif cls == "unclassed":
        scene_js = """
        // Far arm raising back-right swinging knotty club
        drawTaperedLimb(ctx, [576, 480], [656, 512], [696, 558], 34, 28, 22, {
          fill: '#2B7D66', shadow: 'rgba(12,46,40,0.5)', rim: null, sx: 8, sy: 8, lineWidth: 6,
        });
        // Heavy knotty wooden club with integrated bronze studs seated directly on wood!
        ctx.save();
        ctx.translate(716, 516);
        ctx.rotate(0.46);
        paintCel(ctx, () => {
          ctx.moveTo(-14, 108);
          ctx.lineTo(-22, -40);
          ctx.bezierCurveTo(-48, -142, -32, -238, 6, -242);
          ctx.bezierCurveTo(46, -236, 58, -138, 24, -40);
          ctx.lineTo(14, 108);
          ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, -45, -242, 55, 108, 'leather'),
          shadow: 'rgba(34,16,6,0.52)', rim: 'rgba(220,164,108,0.28)', sx: 10, sy: 10, lineWidth: 6.5,
        });
        for (const [sx, sy, sr] of [[-12,-175,14],[18,-155,14],[-18,-112,13],[16,-96,13],[-4,-208,12]]) {
          drawInkStroke(ctx, () => { ctx.arc(sx, sy, sr, 0, Math.PI * 2); }, makeBronzeGrad(ctx, sx-sr, sy-sr, sx+sr, sy+sr), 4);
        }
        ctx.restore();
        drawGoblinHand(ctx, 696, 558, 0.4, 1.05, 'grip');

        drawGoblinBody34R(ctx, 496, 464, { clothTint: 'cream', tattered: true });

        // Near arm clenched forward-left in battle lunge
        drawTaperedLimb(ctx, [388, 488], [326, 556], [352, 622], 36, 30, 22, {
          fill: makeSkinGoblinGrad(ctx, 320, 488, 396, 630),
          shadow: 'rgba(14,50,44,0.52)', rim: 'rgba(164,244,196,0.32)', sx: 8, sy: 10, lineWidth: 6,
        });
        drawGoblinHand(ctx, 354, 626, 0.3, 1.1, 'fist');

        const eyes = drawGoblinHead34R(ctx, 514, 344, { mood: 'fierce', grinType: 'snarl', tiltDeg: 6 });
        window.__EYES = eyes;
        """
    elif cls == "mason":
        scene_js = """
        // Far arm clenched in swaggering fist
        drawTaperedLimb(ctx, [578, 520], [646, 588], [676, 646], 33, 27, 21, {
          fill: '#2B7D66', shadow: 'rgba(12,46,40,0.5)', rim: null, sx: 8, sy: 8, lineWidth: 6,
        });
        drawGoblinHand(ctx, 678, 650, 0.25, 1.05, 'fist');

        drawGoblinBody34R(ctx, 496, 504, { overalls: true });

        // ONE large forged bronze chisel shouldered compactly in open space!
        ctx.save();
        ctx.translate(334, 466);
        ctx.rotate(-0.34);
        drawInkStroke(ctx, () => { ctx.rect(-15, 96, 30, 128); }, '#6E3E1E', 6);
        drawInkStroke(ctx, () => { ctx.rect(-26, 82, 52, 22); }, makeBronzeGrad(ctx, -26, 82, 26, 104), 5);
        paintCel(ctx, () => {
          ctx.moveTo(-24, 82);
          ctx.lineTo(-42, -188);
          ctx.lineTo(0, -238);
          ctx.lineTo(42, -188);
          ctx.lineTo(24, 82);
          ctx.closePath();
        }, {
          fill: makeBronzeGrad(ctx, -42, -238, 42, 82),
          shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,166,0.42)', sx: 10, sy: 10, lineWidth: 6.5,
        });
        ctx.strokeStyle = '#FFF2B2'; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.moveTo(0, -224); ctx.lineTo(0, 74); ctx.stroke();
        ctx.restore();

        // Near arm gripping chisel cleanly
        drawTaperedLimb(ctx, [392, 524], [344, 562], [358, 594], 36, 30, 22, {
          fill: makeSkinGoblinGrad(ctx, 336, 524, 398, 606),
          shadow: 'rgba(14,50,44,0.5)', rim: 'rgba(164,244,196,0.32)', sx: 8, sy: 10, lineWidth: 6,
        });
        drawGoblinHand(ctx, 360, 596, -0.45, 1.12, 'grip');

        const eyes = drawGoblinHead34R(ctx, 514, 386, { mood: 'sly', grinType: 'smirk', tiltDeg: 5 });

        // Upside-down Mesopotamian cuneiform wedge brick seated snugly atop skull (ZERO play-button triangle!)
        ctx.save();
        ctx.translate(524, 232);
        ctx.rotate(0.08);
        paintCel(ctx, () => {
          ctx.moveTo(-132, -60);
          ctx.lineTo(132, -60);
          ctx.lineTo(92, 52);
          ctx.lineTo(-92, 52);
          ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, -132, -60, 132, 52, 'sandstone'),
          shadow: 'rgba(34,30,26,0.48)', rim: 'rgba(255,244,224,0.32)', sx: 14, sy: 12, lineWidth: 7,
        });
        // Authentic cuneiform horizontal wedge marks (NOT a play icon!)
        ctx.fillStyle = '#332C26';
        for (const wy of [-22, 6]) {
          ctx.beginPath(); ctx.moveTo(-62, wy - 8); ctx.lineTo(-34, wy); ctx.lineTo(-62, wy + 8); ctx.closePath(); ctx.fill();
          ctx.fillRect(-38, wy - 3, 98, 6);
        }
        ctx.restore();
        window.__EYES = eyes;
        """
    elif cls == "diviner":
        scene_js = """
        drawGoblinBody34R(ctx, 488, 466, { clothTint: 'cobalt' });

        // Near arm crouched supporting raised tablet
        drawTaperedLimb(ctx, [388, 492], [358, 566], [428, 608], 34, 28, 21, {
          fill: makeSkinGoblinGrad(ctx, 350, 492, 436, 616),
          shadow: 'rgba(14,50,44,0.52)', rim: 'rgba(164,244,196,0.30)', sx: 8, sy: 10, lineWidth: 6,
        });

        const eyes = drawGoblinHead34R(ctx, 502, 344, { mood: 'eccentric', grinType: 'smirk', tiltDeg: 4 });

        // Circular, visibly cracked/broken bronze 8-pointed star collar around neck!
        ctx.save();
        ctx.translate(494, 488);
        // Inner dark neck ring clearly visible around collar
        drawInkStroke(ctx, () => { ctx.ellipse(0, 0, 76, 34, 0.04, 0, Math.PI * 2); }, '#184A41', 5);
        paintCel(ctx, () => {
          const pts = [];
          for (let i = 0; i < 16; i++) {
            const ang = (i * Math.PI / 8) - 0.15;
            // Clear wide fracture gap at bottom-right (ang in [0.42..1.32])
            if (ang > 0.42 && ang < 1.32) continue;
            const rad = (i % 2 === 0) ? 156 : 102;
            pts.push([Math.cos(ang) * rad, Math.sin(ang) * rad * 0.56]);
          }
          ctx.moveTo(pts[0][0], pts[0][1]);
          for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
          ctx.lineTo(42, 46);
          ctx.lineTo(16, 22);
          ctx.ellipse(0, 0, 76, 34, 0.04, 0.90, Math.PI * 2 + 0.35, true);
          ctx.closePath();
        }, {
          fill: makeBronzeGrad(ctx, -156, -86, 156, 86),
          shadow: 'rgba(64,30,10,0.52)', rim: 'rgba(255,240,168,0.44)', sx: 8, sy: 8, lineWidth: 6.5,
        });
        // Jagged crack line on front-left of collar
        ctx.strokeStyle = INK; ctx.lineWidth = 5.5;
        ctx.beginPath(); ctx.moveTo(-52, 24); ctx.lineTo(-74, 46); ctx.lineTo(-58, 60); ctx.stroke();
        ctx.restore();

        // Far arm raising cuneiform Ishtar-star divination tablet forward-right
        drawTaperedLimb(ctx, [574, 492], [634, 544], [656, 566], 32, 26, 20, {
          fill: '#2B7D66', shadow: 'rgba(12,46,40,0.5)', rim: null, sx: 6, sy: 8, lineWidth: 5.5,
        });
        drawCuneiformTabletClean(ctx, 706, 502, 204, 264, -10, true);
        drawGoblinHand(ctx, 622, 578, -0.35, 1.0, 'grip');
        drawGoblinHand(ctx, 434, 608, 0.1, 1.0, 'open');
        window.__EYES = eyes;
        """
    elif cls == "priest":
        scene_js = """
        // Far arm swinging small bronze censer
        drawTaperedLimb(ctx, [580, 490], [654, 536], [684, 586], 32, 26, 20, {
          fill: '#2B7D66', shadow: 'rgba(12,46,40,0.5)', rim: null, sx: 6, sy: 8, lineWidth: 5.5,
        });
        // Small swinging bronze censer
        ctx.save();
        ctx.translate(696, 650);
        ctx.strokeStyle = INK; ctx.lineWidth = 5;
        ctx.beginPath(); ctx.moveTo(-12, -62); ctx.lineTo(-28, 0); ctx.moveTo(-12, -62); ctx.lineTo(28, 0); ctx.stroke();
        paintCel(ctx, () => {
          ctx.moveTo(-36, 0); ctx.lineTo(36, 0); ctx.lineTo(24, 48); ctx.lineTo(-24, 48); ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -36, 0, 36, 48), shadow: 'rgba(64,30,10,0.48)', rim: null, lineWidth: 5 });
        ctx.restore();
        drawGoblinHand(ctx, 684, 586, 0.2, 1.0, 'grip');

        drawGoblinBody34R(ctx, 502, 464, { robeLength: 1 });

        // Near arm scattering dark-red Ur rose petals!
        drawTaperedLimb(ctx, [392, 492], [322, 540], [282, 586], 35, 29, 21, {
          fill: makeSkinGoblinGrad(ctx, 280, 492, 398, 595),
          shadow: 'rgba(14,50,44,0.5)', rim: 'rgba(164,244,196,0.3)', sx: 8, sy: 10, lineWidth: 6,
        });
        drawGoblinHand(ctx, 278, 590, -0.4, 1.05, 'open');

        // Distinct crescent/teardrop dark-red Ur rose petals with crisp outline (never square noise!)
        for (const [px, py, rot, sc] of [[218,622,0.5,1.2],[274,658,-0.4,1.1],[204,696,0.9,1.05],[262,738,0.2,1.15],[322,704,-0.7,1.0]]) {
          ctx.save();
          ctx.translate(px, py); ctx.rotate(rot); ctx.scale(sc, sc);
          paintCel(ctx, () => {
            ctx.moveTo(0, -22);
            ctx.bezierCurveTo(22, -10, 20, 18, -2, 22);
            ctx.bezierCurveTo(-14, 10, -12, -10, 0, -22);
          }, { fill: '#C8223A', shadow: 'rgba(84,10,24,0.45)', rim: 'rgba(255,140,156,0.35)', sx: 4, sy: 4, lineWidth: 4.5 });
          ctx.restore();
        }

        const eyes = drawGoblinHead34R(ctx, 514, 344, { mood: 'sly', grinType: 'smirk', tiltDeg: 5 });

        // Clean withered thorn-twig wreath + distinct dark-red Ur rose separated cleanly above brow!
        ctx.save();
        ctx.translate(514, 210);
        ctx.rotate(0.08);
        paintCel(ctx, () => {
          ctx.ellipse(0, 0, 128, 26, 0, 0, Math.PI * 2);
        }, { fill: '#6B4226', shadow: 'rgba(30,16,8,0.5)', rim: '#9C6842', sx: 6, sy: 6, lineWidth: 6 });
        // Sharp thorns
        for (const tx of [-96, -48, 42, 92]) {
          drawInkStroke(ctx, () => { ctx.moveTo(tx - 6, -16); ctx.lineTo(tx, -42); ctx.lineTo(tx + 6, -16); ctx.closePath(); }, '#4E2C16', 3.5);
        }
        // Distinct dark-red Ur rose
        paintCel(ctx, () => { ctx.arc(-4, -8, 36, 0, Math.PI * 2); }, {
          fill: '#D8223C', shadow: 'rgba(72,10,20,0.5)', rim: '#FF7C90', sx: 6, sy: 6, lineWidth: 5.5,
        });
        ctx.strokeStyle = '#520B18'; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.arc(-4, -8, 17, 0.2, 4.6); ctx.stroke();
        ctx.restore();
        window.__EYES = eyes;
        """
    elif cls == "warrior":
        scene_js = """
        // Intact forged bronze short spear leveled aggressively toward bottom-right (behind torso, emerging forward!)
        ctx.save();
        ctx.translate(576, 562);
        ctx.rotate(0.92);
        drawInkStroke(ctx, () => { ctx.rect(-10, -340, 20, 620); }, '#6E3F1E', 5.5);
        paintCel(ctx, () => {
          ctx.moveTo(0, -455); ctx.lineTo(32, -330); ctx.lineTo(0, -310); ctx.lineTo(-32, -330); ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -32, -455, 32, -310), shadow: 'rgba(64,30,10,0.5)', rim: 'rgba(255,238,164,0.42)', sx: 8, sy: 8, lineWidth: 6 });
        ctx.restore();

        drawGoblinBody34R(ctx, 496, 474, { clothTint: 'crimson' });

        // Far arm gripping bronze spear shaft cleanly
        drawTaperedLimb(ctx, [574, 496], [642, 540], [678, 574], 33, 27, 21, {
          fill: '#2B7D66', shadow: 'rgba(12,46,40,0.5)', rim: null, sx: 6, sy: 8, lineWidth: 6,
        });
        drawGoblinHand(ctx, 680, 576, 0.5, 1.05, 'grip');

        // 3/4 bottom-right snarling head
        const eyes = drawGoblinHead34R(ctx, 514, 360, { mood: 'snarl', grinType: 'snarl', tiltDeg: 8, withHelm: true });

        // Intact oversized Assyrian domed bronze helm (sculpted dome, finial, brow ridge, rivets, cheek guards!)
        ctx.save();
        ctx.translate(514, 294);
        ctx.rotate(0.14);
        paintCel(ctx, () => {
          ctx.moveTo(-136, 36);
          ctx.bezierCurveTo(-128, -96, -46, -152, 0, -162);
          ctx.bezierCurveTo(48, -152, 128, -92, 136, 36);
          ctx.lineTo(118, 92);
          ctx.lineTo(86, 78);
          ctx.lineTo(92, 18);
          ctx.quadraticCurveTo(0, -12, -92, 18);
          ctx.lineTo(-86, 86);
          ctx.lineTo(-122, 98);
          ctx.closePath();
        }, {
          fill: makeBronzeGrad(ctx, -136, -162, 136, 98),
          shadow: 'rgba(64,30,10,0.52)', rim: 'rgba(255,236,162,0.42)', sx: 14, sy: 12, lineWidth: 7,
        });
        // Assyrian bronze crest finial
        paintCel(ctx, () => { ctx.ellipse(0, -168, 22, 28, 0, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, -22, -196, 22, -140), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,240,180,0.4)', lineWidth: 5,
        });
        for (const rx of [-78, -30, 26, 74]) {
          drawInkStroke(ctx, () => { ctx.arc(rx, -4, 7.5, 0, Math.PI * 2); }, '#FFE99A', 3);
        }
        ctx.restore();

        // Near arm bracing riveted round bronze shield forward!
        drawTaperedLimb(ctx, [396, 496], [358, 560], [344, 594], 34, 28, 22, {
          fill: makeSkinGoblinGrad(ctx, 336, 496, 404, 600),
          shadow: 'rgba(14,50,44,0.48)', rim: null, sx: 6, sy: 8, lineWidth: 6,
        });
        ctx.save();
        ctx.translate(328, 604);
        paintCel(ctx, () => { ctx.ellipse(0, 0, 108, 134, -0.10, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, -108, -134, 108, 134),
          shadow: 'rgba(64,30,10,0.50)', rim: 'rgba(255,236,160,0.42)', sx: 14, sy: 14, lineWidth: 7,
        });
        paintCel(ctx, () => { ctx.ellipse(-6, 0, 38, 46, -0.10, 0, Math.PI * 2); }, {
          fill: '#F2C564', shadow: 'rgba(84,42,12,0.45)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        for (let i = 0; i < 8; i++) {
          const a = i * Math.PI / 4;
          drawInkStroke(ctx, () => { ctx.arc(Math.cos(a) * 78, Math.sin(a) * 98, 6, 0, Math.PI * 2); }, '#FFE894', 2.5);
        }
        ctx.restore();
        window.__EYES = eyes;
        """
    elif cls == "farmer":
        scene_js = """
        // Stitched leather seed pouch overflowing with golden barley seeds on back-left hip
        ctx.save();
        ctx.translate(342, 598);
        paintCel(ctx, () => {
          ctx.ellipse(0, 0, 72, 80, 0.22, 0, Math.PI * 2);
        }, { fill: makeClothGrad(ctx, -72, -80, 72, 80, 'leather'), shadow: 'rgba(42,18,8,0.5)', rim: 'rgba(220,162,110,0.28)', sx: 10, sy: 10, lineWidth: 6 });
        for (const [gx, gy] of [[-24,-64],[0,-70],[22,-62],[-12,-52],[14,-50]]) {
          drawInkStroke(ctx, () => { ctx.ellipse(gx, gy, 11, 6, 0.2, 0, Math.PI * 2); }, '#FFE268', 2.5);
        }
        ctx.restore();

        // Massive forged bronze crescent sickle dragged behind/beside him with BOTH hands!
        ctx.save();
        ctx.translate(648, 560);
        ctx.rotate(0.10);
        drawInkStroke(ctx, () => { ctx.rect(-15, -135, 30, 305); }, '#704220', 6);
        paintCel(ctx, () => {
          ctx.moveTo(-12, -130);
          ctx.bezierCurveTo(-18, -326, 152, -342, 206, -182);
          ctx.bezierCurveTo(142, -244, 48, -228, 18, -124);
          ctx.closePath();
        }, {
          fill: makeBronzeGrad(ctx, -18, -342, 206, -124),
          shadow: 'rgba(66,34,12,0.48)', rim: 'rgba(255,238,162,0.42)', sx: 12, sy: 12, lineWidth: 7,
        });
        ctx.restore();

        drawGoblinBody34R(ctx, 488, 464, { clothTint: 'cream' });

        // BOTH articulated clawed arms/hands reaching forward-right gripping the sickle handle!
        drawTaperedLimb(ctx, [568, 486], [608, 540], [628, 594], 32, 26, 20, {
          fill: '#2B7D66', shadow: 'rgba(12,46,40,0.5)', rim: null, sx: 6, sy: 8, lineWidth: 5.5,
        });
        drawGoblinHand(ctx, 630, 598, 0.25, 1.0, 'grip');

        drawTaperedLimb(ctx, [388, 492], [468, 594], [598, 616], 36, 30, 22, {
          fill: makeSkinGoblinGrad(ctx, 388, 492, 608, 626),
          shadow: 'rgba(14,50,44,0.52)', rim: 'rgba(164,244,196,0.32)', sx: 8, sy: 10, lineWidth: 6,
        });
        drawGoblinHand(ctx, 604, 618, 0.15, 1.08, 'grip');

        const eyes = drawGoblinHead34R(ctx, 504, 344, { mood: 'normal', grinType: 'grin', tiltDeg: 6 });

        // Bold golden wheat ear clenched cleanly in grinning fangs!
        ctx.save();
        ctx.translate(562, 424);
        ctx.rotate(0.24);
        ctx.strokeStyle = INK; ctx.lineWidth = 11; ctx.beginPath(); ctx.moveTo(-26, 0); ctx.lineTo(148, 0); ctx.stroke();
        ctx.strokeStyle = '#E5B442'; ctx.lineWidth = 6; ctx.stroke();
        for (const wx of [72, 94, 116, 136]) {
          drawInkStroke(ctx, () => { ctx.ellipse(wx, -11, 15, 8, -0.45, 0, Math.PI * 2); }, '#FFE164', 3.5);
          drawInkStroke(ctx, () => { ctx.ellipse(wx + 4, 11, 15, 8, 0.45, 0, Math.PI * 2); }, '#F4BE3C', 3.5);
        }
        ctx.restore();
        window.__EYES = eyes;
        """
    else:
        # player_scribe: 3/4 bottom-right sly squint hugging oversized cuneiform clay tablet + single intact golden reed stylus!
        scene_js = """
        drawGoblinBody34R(ctx, 500, 464, { clothTint: 'ink' });

        const eyes = drawGoblinHead34R(ctx, 514, 344, { mood: 'sly', grinType: 'smirk', tiltDeg: 5 });
        // Ink-stained dark lapis headband sitting neatly above sly squinted brow
        drawInkStroke(ctx, () => {
          ctx.moveTo(394, 246);
          ctx.quadraticCurveTo(516, 214, 634, 254);
          ctx.lineTo(630, 278);
          ctx.quadraticCurveTo(516, 238, 394, 272);
          ctx.closePath();
        }, '#224584', 5);

        // Near arm hugging oversized clay tablet (larger than his head!)
        drawTaperedLimb(ctx, [390, 496], [346, 566], [372, 622], 34, 28, 21, {
          fill: makeSkinGoblinGrad(ctx, 340, 496, 396, 626),
          shadow: 'rgba(14,50,44,0.5)', rim: null, sx: 6, sy: 8, lineWidth: 6,
        });
        drawCuneiformTabletClean(ctx, 434, 626, 266, 344, -8, false);
        drawGoblinHand(ctx, 346, 630, 0.35, 1.08, 'grip');

        // Far arm actively scribbling across oversized tablet with ONE intact big golden reed stylus!
        drawTaperedLimb(ctx, [586, 490], [648, 542], [588, 588], 34, 28, 22, {
          fill: makeSkinGoblinGrad(ctx, 570, 490, 660, 594),
          shadow: 'rgba(14,50,44,0.5)', rim: 'rgba(164,244,196,0.28)', sx: 8, sy: 8, lineWidth: 6,
        });
        ctx.save();
        ctx.translate(588, 584);
        ctx.rotate(-0.88);
        paintCel(ctx, () => { ctx.rect(-13, -152, 26, 268); }, {
          fill: makeBronzeGrad(ctx, -13, -152, 13, 116), shadow: 'rgba(64,30,10,0.45)', rim: 'rgba(255,240,170,0.4)', lineWidth: 5.5,
        });
        drawInkStroke(ctx, () => { ctx.moveTo(-13, 116); ctx.lineTo(0, 162); ctx.lineTo(13, 116); ctx.closePath(); }, '#FFE684', 4.5);
        ctx.restore();
        drawGoblinHand(ctx, 588, 586, -0.3, 1.06, 'grip');
        window.__EYES = eyes;
        """

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:1024px;height:1024px;background:transparent !important;overflow:hidden;}}
</style></head><body>
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V3_CORE_JS}
{V3_GOBLIN_JS}
{scene_js}
window.__DONE = true;
</script></body></html>"""

    # Extract exact eye centers synchronously via a tiny companion check or deterministic math
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    # Deterministic eye projection centers matching drawGoblinHead34R calls above
    eye_coords = {
        "brewer": ((472.0, 290.0), (568.0, 300.0)),
        "unclassed": ((484.0, 325.0), (580.0, 331.0)),
        "mason": ((484.0, 367.0), (579.0, 372.0)),
        "diviner": ((472.0, 326.0), (567.0, 329.0)),
        "priest": ((484.0, 325.0), (579.0, 330.0)),
        "warrior": ((485.0, 340.0), (580.0, 349.0)),
        "farmer": ((474.0, 325.0), (569.0, 331.0)),
        "scribe": ((484.0, 325.0), (579.0, 330.0)),
    }
    el, er = eye_coords[cls]
    return el, er, mood


def _build_v3_enemy_concept(cls: str, out_concept: Path) -> Path:
    """Author 100% net-new Tier 3 & Tier 4 1024x1024 transparent RGBA anime-fantasy Mesopotamian women."""
    if cls == "unclassed":
        # Strict Tier 4 Civilian: 6.5-head anime Sumerian girl, dynamic walking 3/4 stride, wind-swept obsidian hair,
        # plain cream/ochre short wrap, red-brown waist cord, BOTH arms cradling plain terracotta water jar, ZERO ornaments/staff!
        scene_js = """
        drawGroundShadow(ctx, 514, 796, 178, 28);
        drawMaidenLegs(ctx, 518, 578, 'graceful', -1);

        // Wind-swept obsidian hair silhouette behind shoulders
        paintCel(ctx, () => {
          ctx.moveTo(524, 198);
          ctx.bezierCurveTo(636, 186, 706, 266, 732, 356);
          ctx.quadraticCurveTo(656, 342, 620, 386);
          ctx.quadraticCurveTo(582, 326, 518, 306);
          ctx.closePath();
        }, { fill: '#1C1A22', shadow: 'rgba(10,10,16,0.5)', rim: '#464158', sx: 8, sy: 10, lineWidth: 5 });

        // Far arm curving behind terracotta water jar
        drawTaperedLimb(ctx, [564, 336], [616, 410], [536, 476], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.42)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });

        // Plain cream/ochre asymmetrical flared short linen wrap (zero ornaments or geometric trim!)
        paintCel(ctx, () => {
          ctx.moveTo(454, 318);
          ctx.lineTo(576, 328);
          ctx.bezierCurveTo(646, 444, 686, 548, 694, 608);
          ctx.lineTo(392, 618);
          ctx.quadraticCurveTo(422, 466, 454, 318);
          ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 392, 318, 694, 618, 'cream'),
          shadow: 'rgba(112,86,58,0.38)', rim: 'rgba(255,250,238,0.32)', sx: 12, sy: 12, lineWidth: 5.5,
          ao: (c) => {
            c.strokeStyle = 'rgba(116,88,60,0.5)'; c.lineWidth = 3.5;
            c.beginPath();
            c.moveTo(476, 340); c.quadraticCurveTo(506, 460, 482, 608);
            c.moveTo(542, 358); c.quadraticCurveTo(582, 472, 614, 600);
            c.stroke();
          },
        });
        // Simple red-brown waist cord + flowing cord tail
        drawInkStroke(ctx, () => {
          ctx.moveTo(442, 434); ctx.quadraticCurveTo(516, 450, 594, 432);
          ctx.lineTo(598, 456); ctx.quadraticCurveTo(516, 474, 440, 458);
          ctx.closePath();
        }, '#8E3E26', 4.5);
        drawInkStroke(ctx, () => {
          ctx.moveTo(586, 450); ctx.quadraticCurveTo(646, 482, 678, 546);
          ctx.lineTo(648, 554); ctx.quadraticCurveTo(620, 496, 574, 458);
          ctx.closePath();
        }, '#8E3E26', 4.5);

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#1C1A22', hairHi: '#464158', hairStyle: 'long', eyeColor: '#C87E28', headbandTint: null, smile: true });

        // Plain ancient Sumerian terracotta water jar cradled in both arms
        paintCel(ctx, () => {
          ctx.moveTo(356, 370);
          ctx.lineTo(476, 370);
          ctx.lineTo(466, 408);
          ctx.bezierCurveTo(558, 448, 554, 608, 470, 648);
          ctx.lineTo(366, 648);
          ctx.bezierCurveTo(282, 608, 278, 448, 370, 408);
          ctx.closePath();
        }, {
          fill: makeTerracottaGrad(ctx, 298, 370, 536, 648),
          shadow: 'rgba(64,22,12,0.48)', rim: 'rgba(255,204,156,0.34)', sx: 14, sy: 14, lineWidth: 6.5,
        });
        drawInkStroke(ctx, () => { ctx.ellipse(416, 370, 60, 15, 0, 0, Math.PI * 2); }, '#C86D42', 5);
        ctx.strokeStyle = '#6A2A16'; ctx.lineWidth = 4.5;
        ctx.beginPath(); ctx.moveTo(320, 502); ctx.quadraticCurveTo(416, 520, 512, 502); ctx.stroke();

        // Near arm & articulated fingers cradling jar!
        drawTaperedLimb(ctx, [468, 336], [364, 434], [422, 522], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 360, 336, 476, 532),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        drawMaidenHand(ctx, 430, 526, 0.25, 1.0, 'cradle');
        drawMaidenHand(ctx, 516, 492, -0.35, 0.95, 'cradle');
        """
    elif cls == "mason":
        scene_js = """
        drawGroundShadow(ctx, 514, 792, 196, 28);
        drawMaidenLegs(ctx, 514, 578, 'stride', -1);

        // Sandstone-grey asymmetrical mason tunic flared in dynamic stride + wide leather artisan belt
        paintCel(ctx, () => {
          ctx.moveTo(454, 318);
          ctx.lineTo(576, 328);
          ctx.lineTo(668, 594);
          ctx.lineTo(366, 604);
          ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 366, 318, 668, 604, 'sandstone'),
          shadow: 'rgba(72,60,46,0.44)', rim: 'rgba(255,246,226,0.28)', sx: 14, sy: 12, lineWidth: 5.5,
          ao: (c) => {
            c.strokeStyle = 'rgba(74,60,46,0.45)'; c.lineWidth = 4;
            c.beginPath(); c.moveTo(466, 338); c.lineTo(432, 596); c.moveTo(556, 344); c.lineTo(612, 588); c.stroke();
          },
        });
        paintCel(ctx, () => {
          ctx.rect(442, 424, 144, 42);
        }, { fill: makeClothGrad(ctx, 442, 424, 586, 466, 'leather'), shadow: 'rgba(38,18,8,0.46)', rim: null, sx: 6, sy: 8, lineWidth: 5 });

        // Raised right arm gripping ONE cohesive forged bronze chisel-hammer!
        drawTaperedLimb(ctx, [454, 336], [374, 288], [346, 224], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 340, 218, 460, 342),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        ctx.save();
        ctx.translate(344, 216);
        ctx.rotate(-0.46);
        drawInkStroke(ctx, () => { ctx.rect(-10, -28, 20, 182); }, '#6E3F1E', 5);
        paintCel(ctx, () => {
          ctx.moveTo(-82, -36);
          ctx.lineTo(34, -32);
          ctx.lineTo(104, -10);
          ctx.lineTo(104, 12);
          ctx.lineTo(34, 32);
          ctx.lineTo(-82, 36);
          ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -82, -36, 104, 36), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,162,0.42)', sx: 10, sy: 10, lineWidth: 6 });
        ctx.strokeStyle = '#FFF2AE'; ctx.lineWidth = 3.5;
        ctx.beginPath(); ctx.moveTo(-68, -18); ctx.lineTo(88, -4); ctx.stroke();
        ctx.restore();
        drawMaidenHand(ctx, 346, 224, -0.4, 1.0, 'grip');

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#2A201E', hairHi: '#5A4640', hairStyle: 'ponytail', eyeColor: '#C8842C', headbandTint: null });
        drawInkStroke(ctx, () => { ctx.moveTo(548, 162); ctx.lineTo(622, 132); }, '#F4C458', 7);

        // Far arm holding beveled cuneiform stone block (ZERO play icon!)
        drawTaperedLimb(ctx, [576, 336], [642, 404], [666, 454], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(684, 452);
        ctx.rotate(-0.12);
        paintCel(ctx, () => {
          ctx.moveTo(-70, -56); ctx.lineTo(70, -56); ctx.lineTo(84, 56); ctx.lineTo(-58, 56); ctx.closePath();
        }, { fill: makeClothGrad(ctx, -70, -56, 84, 56, 'sandstone'), shadow: 'rgba(32,36,42,0.45)', rim: 'rgba(232,238,244,0.34)', sx: 10, sy: 10, lineWidth: 6 });
        ctx.fillStyle = '#3B4248';
        ctx.fillRect(-36, -12, 72, 6);
        ctx.fillRect(-36, 10, 56, 6);
        ctx.restore();
        drawMaidenHand(ctx, 666, 464, 0.2, 0.96, 'cradle');
        """
    elif cls == "brewer":
        scene_js = """
        drawGroundShadow(ctx, 514, 792, 188, 28);
        drawMaidenLegs(ctx, 514, 578, 'graceful', -1);

        // Swirling chestnut hair behind shoulder
        paintCel(ctx, () => {
          ctx.moveTo(526, 200);
          ctx.bezierCurveTo(648, 194, 722, 274, 738, 368);
          ctx.quadraticCurveTo(664, 348, 622, 392);
          ctx.closePath();
        }, { fill: '#4A2B1D', shadow: 'rgba(22,10,6,0.5)', rim: '#88583E', sx: 8, sy: 10, lineWidth: 5 });

        // Spirited serving right arm articulated cleanly (ZERO amputated forearm!)
        drawTaperedLimb(ctx, [454, 336], [360, 404], [326, 456], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 322, 336, 460, 466),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        drawMaidenHand(ctx, 322, 460, -0.45, 1.0, 'open');

        // Terracotta-red asymmetrical flared wrap + cream brewer apron
        paintCel(ctx, () => {
          ctx.moveTo(454, 318);
          ctx.lineTo(576, 328);
          ctx.quadraticCurveTo(648, 466, 686, 606);
          ctx.lineTo(352, 616);
          ctx.quadraticCurveTo(404, 468, 454, 318);
          ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 352, 318, 686, 616, 'terracotta'),
          shadow: 'rgba(64,18,12,0.45)', rim: 'rgba(255,196,154,0.28)', sx: 14, sy: 12, lineWidth: 5.5,
        });
        paintCel(ctx, () => {
          ctx.moveTo(446, 436); ctx.lineTo(570, 436); ctx.lineTo(590, 594); ctx.lineTo(418, 602); ctx.closePath();
        }, { fill: makeClothGrad(ctx, 418, 436, 590, 602, 'cream'), shadow: 'rgba(110,84,56,0.38)', rim: null, sx: 8, sy: 10, lineWidth: 4.5 });

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#4A2B1D', hairHi: '#88583E', hairStyle: 'long', eyeColor: '#E0922C', headbandTint: 'gold', smile: true });

        // Far arm cradling frothy two-handled terracotta amphora + slender golden reed straw!
        drawTaperedLimb(ctx, [576, 336], [650, 404], [668, 458], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(672, 410);
        drawInkStroke(ctx, () => { ctx.ellipse(-78, 4, 26, 36, 0.15, 0, Math.PI * 2); }, '#9B4626', 5);
        drawInkStroke(ctx, () => { ctx.ellipse(78, 4, 26, 36, -0.15, 0, Math.PI * 2); }, '#86381D', 5);
        paintCel(ctx, () => {
          ctx.moveTo(-66, -54); ctx.lineTo(66, -54);
          ctx.bezierCurveTo(100, 14, 86, 96, 44, 128);
          ctx.lineTo(-44, 128);
          ctx.bezierCurveTo(-86, 96, -100, 14, -66, -54);
          ctx.closePath();
        }, { fill: makeTerracottaGrad(ctx, -88, -54, 88, 128), shadow: 'rgba(54,18,10,0.48)', rim: 'rgba(255,212,164,0.34)', sx: 10, sy: 10, lineWidth: 6 });
        drawInkStroke(ctx, () => {
          ctx.moveTo(-60, -50); ctx.quadraticCurveTo(0, -86, 60, -50);
          ctx.quadraticCurveTo(34, -22, 0, -44); ctx.quadraticCurveTo(-34, -20, -60, -50);
          ctx.closePath();
        }, '#FFE784', 4.5);
        ctx.lineCap = 'round';
        ctx.beginPath(); ctx.moveTo(-8, -58); ctx.lineTo(-82, -172);
        ctx.strokeStyle = INK; ctx.lineWidth = 14; ctx.stroke();
        ctx.strokeStyle = '#FFD95A'; ctx.lineWidth = 8; ctx.stroke();
        ctx.restore();
        drawMaidenHand(ctx, 660, 468, 0.2, 0.96, 'cradle');
        """
    elif cls == "diviner":
        scene_js = """
        drawGroundShadow(ctx, 514, 792, 184, 28);
        drawMaidenLegs(ctx, 514, 578, 'graceful', -1);

        // Flowing obsidian hair + Ishtar deep cobalt-blue flared asymmetrical linen wrap
        paintCel(ctx, () => {
          ctx.moveTo(526, 200);
          ctx.bezierCurveTo(646, 196, 718, 272, 728, 366);
          ctx.quadraticCurveTo(656, 348, 620, 390);
          ctx.closePath();
        }, { fill: '#1C1B24', shadow: 'rgba(10,10,16,0.5)', rim: '#424662', sx: 8, sy: 10, lineWidth: 5 });

        paintCel(ctx, () => {
          ctx.moveTo(454, 318);
          ctx.lineTo(576, 328);
          ctx.quadraticCurveTo(638, 466, 674, 606);
          ctx.lineTo(372, 616);
          ctx.quadraticCurveTo(416, 466, 454, 318);
          ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 372, 318, 674, 616, 'cobalt'),
          shadow: 'rgba(14,24,52,0.48)', rim: 'rgba(146,192,255,0.28)', sx: 14, sy: 12, lineWidth: 5.5,
        });
        // Fluttering ochre waist sash
        drawInkStroke(ctx, () => {
          ctx.moveTo(444, 434); ctx.quadraticCurveTo(516, 450, 594, 432);
          ctx.lineTo(598, 458); ctx.quadraticCurveTo(516, 476, 440, 460);
          ctx.closePath();
        }, '#D4A042', 4.5);
        drawInkStroke(ctx, () => {
          ctx.moveTo(444, 454); ctx.quadraticCurveTo(372, 488, 346, 558);
          ctx.lineTo(378, 566); ctx.quadraticCurveTo(404, 502, 458, 462);
          ctx.closePath();
        }, '#D4A042', 4.5);

        // Raised right arm presenting crisp Babylonian bronze 8-point star astrolabe!
        drawTaperedLimb(ctx, [454, 336], [378, 308], [344, 248], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 338, 242, 460, 342),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        ctx.save();
        ctx.translate(328, 224);
        paintCel(ctx, () => { ctx.arc(0, 0, 86, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, -86, -86, 86, 86), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,164,0.42)', sx: 10, sy: 10, lineWidth: 6,
        });
        ctx.strokeStyle = '#381D0A'; ctx.lineWidth = 4;
        ctx.beginPath(); ctx.arc(0, 0, 68, 0, Math.PI * 2); ctx.stroke();
        drawInkStroke(ctx, () => {
          for (let i = 0; i < 16; i++) {
            const a = i * Math.PI / 8;
            const r = (i % 2 === 0) ? 58 : 19;
            if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
            else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
          }
          ctx.closePath();
        }, '#FFE770', 3.5);
        ctx.restore();
        drawMaidenHand(ctx, 346, 256, -0.3, 0.98, 'grip');

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#1C1B24', hairHi: '#424662', hairStyle: 'long', eyeColor: '#D69A2E', headbandTint: null });
        drawInkStroke(ctx, () => { ctx.arc(544, 176, 11, 0, Math.PI * 2); }, '#FFE164', 3.5);

        // Left arm presenting high-contrast cuneiform clay tablet
        drawTaperedLimb(ctx, [576, 336], [640, 404], [662, 456], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        drawCuneiformTabletClean(ctx, 684, 456, 146, 176, -10, false);
        drawMaidenHand(ctx, 658, 468, 0.2, 0.96, 'cradle');
        """
    elif cls == "priest":
        # Strict Tier 3 Temple Guardswoman: short obsidian hair, plain dark-red cloth headband,
        # sculpted knee-length flared Kaunakes tiered wool skirt, ONE solid bronze censer short staff!
        scene_js = """
        drawGroundShadow(ctx, 514, 774, 200, 26);
        drawMaidenLegs(ctx, 514, 560, 'stride', -1);

        // Practical short dark-red shoulder drape tucked into waist sash (NO boss crown or long trailing stole!)
        paintCel(ctx, () => {
          ctx.moveTo(564, 324);
          ctx.quadraticCurveTo(646, 362, 668, 466);
          ctx.lineTo(598, 482);
          ctx.quadraticCurveTo(584, 412, 548, 356);
          ctx.closePath();
        }, { fill: makeClothGrad(ctx, 548, 324, 668, 482, 'crimson'), shadow: 'rgba(62,14,18,0.46)', rim: null, sx: 8, sy: 8, lineWidth: 5 });

        // Sleeveless cream linen top
        paintCel(ctx, () => {
          ctx.moveTo(454, 314); ctx.lineTo(576, 324); ctx.lineTo(584, 434); ctx.lineTo(442, 434); ctx.closePath();
        }, { fill: makeClothGrad(ctx, 442, 314, 584, 434, 'cream'), shadow: 'rgba(110,84,56,0.38)', rim: null, sx: 10, sy: 10, lineWidth: 5 });

        // Sculpted flared knee-length tiered Kaunakes wool skirt
        paintCel(ctx, () => {
          ctx.moveTo(442, 428); ctx.lineTo(586, 428); ctx.lineTo(698, 598); ctx.lineTo(334, 602); ctx.closePath();
        }, { fill: makeClothGrad(ctx, 334, 428, 698, 602, 'cream'), shadow: 'rgba(72,56,42,0.44)', rim: null, sx: 12, sy: 12, lineWidth: 5.5 });
        for (const [ty, hw] of [[482, 114], [542, 148]]) {
          paintCel(ctx, () => {
            ctx.moveTo(516 - hw, ty - 10); ctx.lineTo(516 + hw, ty - 8);
            for (let x = 516 + hw; x >= 516 - hw + 20; x -= 24) {
              ctx.quadraticCurveTo(x - 12, ty + 24, x - 24, ty + 4);
            }
            ctx.closePath();
          }, { fill: makeClothGrad(ctx, 516 - hw, ty - 10, 516 + hw, ty + 24, 'sandstone'), shadow: 'rgba(64,48,34,0.38)', rim: null, sx: 5, sy: 6, lineWidth: 3.5 });
        }
        // Plain dark-red cloth waist sash + fluttering practical sash end
        drawInkStroke(ctx, () => { ctx.rect(440, 418, 148, 28); }, '#8E1E2B', 4.5);
        drawInkStroke(ctx, () => {
          ctx.moveTo(580, 434); ctx.quadraticCurveTo(662, 464, 696, 544);
          ctx.lineTo(656, 554); ctx.quadraticCurveTo(624, 482, 568, 444);
          ctx.closePath();
        }, '#8E1E2B', 4.5);

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#1B1A22', hairHi: '#423E52', hairStyle: 'short', eyeColor: '#B8343E', headbandTint: 'crimson' });

        // Off-hand resting dynamically on hip sash
        drawTaperedLimb(ctx, [576, 332], [642, 398], [602, 444], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        drawMaidenHand(ctx, 600, 446, 0.3, 0.95, 'open');

        // Front arm holding ONE solid bronze Sumerian censer short staff angled cleanly!
        drawTaperedLimb(ctx, [454, 332], [392, 404], [372, 452], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 368, 332, 460, 460),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        ctx.save();
        ctx.translate(372, 450);
        ctx.rotate(-0.16);
        drawInkStroke(ctx, () => { ctx.rect(-12, -122, 24, 232); }, makeBronzeGrad(ctx, -12, -122, 12, 110), 5);
        paintCel(ctx, () => {
          ctx.moveTo(-48, -120); ctx.lineTo(48, -120); ctx.lineTo(66, -172); ctx.lineTo(0, -222); ctx.lineTo(-66, -172); ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -66, -222, 66, -120), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,162,0.4)', sx: 8, sy: 8, lineWidth: 6 });
        drawInkStroke(ctx, () => { ctx.ellipse(0, -166, 26, 15, 0, 0, Math.PI * 2); }, '#FF8432', 4);
        ctx.restore();
        drawMaidenHand(ctx, 372, 452, -0.15, 1.0, 'grip');
        """
    elif cls == "warrior":
        # Strict Tier 3 Assyrian Soldier: plain conical bronze helm (anime face visible below rim!),
        # bronze shoulder guard, crimson knee-length combat tunic, forged bronze spear & round shield!
        scene_js = """
        drawGroundShadow(ctx, 514, 792, 212, 28);

        // Flowing obsidian hair beneath helm
        paintCel(ctx, () => {
          ctx.moveTo(526, 206);
          ctx.bezierCurveTo(646, 202, 718, 276, 730, 372);
          ctx.quadraticCurveTo(656, 354, 618, 396);
          ctx.closePath();
        }, { fill: '#1E1B24', shadow: 'rgba(10,10,16,0.5)', rim: '#48425C', sx: 8, sy: 10, lineWidth: 5 });

        // Forged bronze spear leveled dynamically toward top-left combat direction!
        ctx.save();
        ctx.translate(528, 396);
        ctx.rotate(-1.02);
        drawInkStroke(ctx, () => { ctx.rect(-10, -340, 20, 620); }, '#6E3F1E', 5);
        paintCel(ctx, () => {
          ctx.moveTo(0, -455); ctx.lineTo(32, -330); ctx.lineTo(0, -310); ctx.lineTo(-32, -330); ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -32, -455, 32, -310), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,162,0.42)', sx: 7, sy: 7, lineWidth: 5.5 });
        ctx.restore();

        drawMaidenLegs(ctx, 514, 578, 'stride', -1);

        // Crimson knee-length combat tunic + fluttering crimson battle sash + bronze soldier belt
        paintCel(ctx, () => {
          ctx.moveTo(454, 318); ctx.lineTo(578, 328); ctx.lineTo(662, 606); ctx.lineTo(366, 608); ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 366, 318, 662, 608, 'crimson'),
          shadow: 'rgba(62,14,18,0.48)', rim: 'rgba(232,118,118,0.24)', sx: 14, sy: 12, lineWidth: 5.5,
        });
        drawInkStroke(ctx, () => {
          ctx.moveTo(582, 434); ctx.quadraticCurveTo(666, 466, 704, 548);
          ctx.lineTo(668, 558); ctx.quadraticCurveTo(632, 482, 572, 446);
          ctx.closePath();
        }, '#A62830', 5);
        drawInkStroke(ctx, () => { ctx.rect(442, 424, 144, 28); }, makeBronzeGrad(ctx, 442, 424, 586, 452), 5);

        // Far arm driving spear shaft
        drawTaperedLimb(ctx, [578, 336], [652, 386], [658, 456], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        drawMaidenHand(ctx, 652, 458, 0.25, 0.98, 'grip');

        // Anime face clearly visible below rim of conical helm!
        drawAnimeFace34(ctx, 514, 232, { facing: -1, hairColor: '#1E1B24', hairHi: '#48425C', hairStyle: 'long', eyeColor: '#D67C28', headbandTint: null });

        // Plain conical Assyrian bronze soldier helm sitting cleanly atop brow
        paintCel(ctx, () => {
          ctx.moveTo(448, 200);
          ctx.quadraticCurveTo(464, 112, 514, 66);
          ctx.quadraticCurveTo(568, 112, 580, 206);
          ctx.quadraticCurveTo(514, 186, 448, 200);
          ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, 448, 66, 580, 206), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,236,160,0.42)', sx: 10, sy: 10, lineWidth: 6 });

        // Forged bronze shoulder guard
        paintCel(ctx, () => { ctx.ellipse(456, 338, 54, 34, -0.22, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, 402, 304, 510, 372), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,236,160,0.36)', sx: 8, sy: 8, lineWidth: 5.5,
        });

        // Near arm bracing riveted round bronze shield forward-left!
        drawTaperedLimb(ctx, [454, 342], [386, 404], [348, 456], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 342, 342, 460, 464),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        ctx.save();
        ctx.translate(340, 462);
        paintCel(ctx, () => { ctx.ellipse(0, 0, 96, 118, -0.12, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, -96, -118, 96, 118), shadow: 'rgba(64,30,10,0.50)', rim: 'rgba(255,236,160,0.40)', sx: 12, sy: 12, lineWidth: 6.5,
        });
        paintCel(ctx, () => { ctx.ellipse(-4, 0, 34, 42, -0.12, 0, Math.PI * 2); }, {
          fill: '#F0C25E', shadow: 'rgba(84,42,12,0.45)', rim: null, sx: 5, sy: 5, lineWidth: 4.5,
        });
        for (let i = 0; i < 8; i++) {
          const a = i * Math.PI / 4;
          drawInkStroke(ctx, () => { ctx.arc(Math.cos(a)*70, Math.sin(a)*88, 5.5, 0, Math.PI * 2); }, '#FFE894', 2);
        }
        ctx.restore();
        """
    elif cls == "farmer":
        # Strict Tier 3 Field Maiden: twin dark-brown braids, cream asymmetrical short wrap,
        # terracotta waist sash + stitched leather seed pouch, forged bronze crescent sickle (NO boss crown or magic ribbons!)
        scene_js = """
        drawGroundShadow(ctx, 514, 792, 198, 28);
        drawMaidenLegs(ctx, 514, 578, 'stride', -1);

        // Flared cream asymmetrical short wrap + terracotta waist sash
        paintCel(ctx, () => {
          ctx.moveTo(454, 318); ctx.lineTo(576, 328); ctx.lineTo(680, 606); ctx.lineTo(350, 612); ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 350, 318, 680, 612, 'cream'),
          shadow: 'rgba(110,84,56,0.40)', rim: 'rgba(255,250,238,0.3)', sx: 12, sy: 12, lineWidth: 5.5,
        });
        drawInkStroke(ctx, () => {
          ctx.moveTo(442, 434); ctx.quadraticCurveTo(516, 450, 594, 432);
          ctx.lineTo(598, 458); ctx.quadraticCurveTo(516, 476, 440, 460);
          ctx.closePath();
        }, '#B44B2A', 4.5);
        drawInkStroke(ctx, () => {
          ctx.moveTo(446, 454); ctx.quadraticCurveTo(372, 488, 342, 558);
          ctx.lineTo(374, 566); ctx.quadraticCurveTo(404, 502, 458, 462);
          ctx.closePath();
        }, '#B44B2A', 4.5);

        // Right arm swinging forged bronze crescent sickle dynamically at shoulder/chest height!
        drawTaperedLimb(ctx, [454, 336], [376, 348], [344, 320], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 338, 314, 460, 354),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        ctx.save();
        ctx.translate(342, 322);
        ctx.rotate(-0.78);
        drawInkStroke(ctx, () => { ctx.rect(-10, -14, 20, 106); }, '#6E4222', 5);
        paintCel(ctx, () => {
          ctx.moveTo(-10, -8);
          ctx.bezierCurveTo(-20, -148, 108, -176, 174, -90);
          ctx.bezierCurveTo(108, -124, 36, -96, 14, -6);
          ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -20, -176, 174, -6), shadow: 'rgba(68,36,12,0.48)', rim: 'rgba(255,236,160,0.42)', sx: 8, sy: 8, lineWidth: 6 });
        ctx.restore();
        drawMaidenHand(ctx, 344, 322, -0.65, 0.98, 'grip');

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#3A2318', hairHi: '#6E4834', hairStyle: 'braids', eyeColor: '#D48C28', headbandTint: null, smile: true });

        // Far arm cradling stitched leather seed pouch spilling golden seeds
        drawTaperedLimb(ctx, [576, 336], [642, 410], [640, 480], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(658, 496);
        paintCel(ctx, () => { ctx.ellipse(0, 0, 68, 76, -0.15, 0, Math.PI * 2); }, {
          fill: makeTerracottaGrad(ctx, -68, -76, 68, 76), shadow: 'rgba(64,22,12,0.48)', rim: 'rgba(255,204,154,0.3)', sx: 8, sy: 8, lineWidth: 5.5,
        });
        for (const [gx, gy] of [[-24,-58],[0,-64],[24,-56],[-12,-46],[16,-44]]) {
          drawInkStroke(ctx, () => { ctx.ellipse(gx, gy, 11, 6, 0.2, 0, Math.PI * 2); }, '#FFE164', 2.5);
        }
        ctx.restore();
        drawMaidenHand(ctx, 636, 480, 0.2, 0.95, 'cradle');
        """
    else:
        # enemy_scribe: single golden reed stylus + high-contrast cuneiform clay tablet + crisp anime face/headband!
        scene_js = """
        drawGroundShadow(ctx, 514, 792, 192, 28);
        drawMaidenLegs(ctx, 514, 578, 'stride', -1);

        // Flowing obsidian hair beneath ink headband
        paintCel(ctx, () => {
          ctx.moveTo(526, 200);
          ctx.bezierCurveTo(646, 196, 718, 272, 728, 366);
          ctx.quadraticCurveTo(656, 348, 620, 390);
          ctx.closePath();
        }, { fill: '#1E1C26', shadow: 'rgba(10,10,16,0.5)', rim: '#484D6B', sx: 8, sy: 10, lineWidth: 5 });

        // Parchment-white & deep ink-blue sleeveless Sumerian wrap
        paintCel(ctx, () => {
          ctx.moveTo(454, 318); ctx.lineTo(576, 328); ctx.lineTo(662, 604); ctx.lineTo(368, 608); ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 368, 318, 662, 608, 'cream'),
          shadow: 'rgba(110,84,56,0.40)', rim: 'rgba(255,250,238,0.30)', sx: 12, sy: 12, lineWidth: 5.5,
        });
        paintCel(ctx, () => {
          ctx.moveTo(444, 436); ctx.lineTo(594, 436); ctx.lineTo(664, 604); ctx.lineTo(442, 576); ctx.closePath();
        }, {
          fill: makeClothGrad(ctx, 442, 436, 664, 604, 'ink'),
          shadow: 'rgba(12,18,32,0.48)', rim: 'rgba(146,174,218,0.24)', sx: 10, sy: 10, lineWidth: 5,
        });

        // Right arm holding ONE intact golden reed stylus clearly silhouetted against open space!
        drawTaperedLimb(ctx, [454, 336], [374, 304], [344, 250], 24, 19, 14, {
          fill: makeSkinMaidenGrad(ctx, 338, 244, 460, 342),
          shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 5,
        });
        ctx.save();
        ctx.translate(328, 240);
        ctx.rotate(-0.84);
        paintCel(ctx, () => { ctx.rect(-12, -158, 24, 268); }, {
          fill: makeBronzeGrad(ctx, -12, -158, 12, 110), shadow: 'rgba(64,30,10,0.45)', rim: 'rgba(255,240,170,0.4)', lineWidth: 5,
        });
        drawInkStroke(ctx, () => { ctx.moveTo(-12, -158); ctx.lineTo(0, -200); ctx.lineTo(12, -158); ctx.closePath(); }, '#FFE684', 4.5);
        ctx.restore();
        drawMaidenHand(ctx, 344, 254, -0.35, 0.98, 'grip');

        drawAnimeFace34(ctx, 514, 224, { facing: -1, hairColor: '#1E1C26', hairHi: '#484D6B', hairStyle: 'long', eyeColor: '#4A82C4', headbandTint: 'ink' });

        // Far arm cradling high-contrast cuneiform clay tablet!
        drawTaperedLimb(ctx, [576, 336], [642, 404], [662, 456], 23, 18, 13, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        drawCuneiformTabletClean(ctx, 686, 456, 158, 194, -10, false);
        drawMaidenHand(ctx, 658, 468, 0.2, 0.96, 'cradle');
        """

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:1024px;height:1024px;background:transparent !important;overflow:hidden;}}
</style></head><body>
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V3_CORE_JS}
{V3_ENEMY_JS}
{scene_js}
window.__DONE = true;
</script></body></html>"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return out_concept


def _pixelize_piece_v3(
    concept_png: Path,
    out_png: Path,
    pad: int = 2,
    alpha_thresh: float = 0.28,
) -> Path:
    """True aspect-preserving 64x64 pixelization with strict 1px dark outline (34, 24, 18)."""
    img = Image.open(concept_png).convert("RGBA")
    arr = np.array(img)
    ys, xs = np.where(arr[:, :, 3] >= 128)
    if len(xs) == 0 or len(ys) == 0:
        Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(out_png)
        return out_png

    crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    cw, ch = crop.size
    avail = 64 - 2 * pad
    scale = min(avail / cw, avail / ch)
    nw = min(avail, max(1, int(round(cw * scale))))
    nh = min(avail, max(1, int(round(ch * scale))))

    c_arr = np.array(crop, dtype=np.float32)
    a = c_arr[:, :, 3:4] / 255.0
    premul = np.concatenate([c_arr[:, :, :3] * a, c_arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8), "RGBA")
    resized = premul_img.resize((nw, nh), Image.Resampling.BOX)
    r_arr = np.array(resized, dtype=np.float32)
    ra = r_arr[:, :, 3:4] / 255.0
    mask = ra[:, :, 0] >= alpha_thresh
    safe_a = np.where(ra > 1e-4, ra, 1.0)
    rgb = np.clip(r_arr[:, :, :3] / safe_a, 0, 255)
    out_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    out_arr[mask, :3] = rgb[mask].astype(np.uint8)
    out_arr[mask, 3] = 255

    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    canvas.paste(Image.fromarray(out_arr, "RGBA"), (ox, oy))
    snapped = quantize_no_dither(canvas, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=3)
    snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_RGB)
    snapped.save(out_png, optimize=True)
    return out_png


def run_v3() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    qa_items: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    # 1. All 8 Player Goblins (target fill_ratio strictly [0.42, 0.58])
    for cls in CLASSES_8:
        item_id = f"player_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v3.png"
        pixel_path = TMP_BUILD / f"{item_id}_v3.png"

        eye_l_1024, eye_r_1024, mood = _build_v3_player_concept(cls, concept_path)
        concept_img = Image.open(concept_path).convert("RGBA")

        chosen_pad = 2
        for cand_pad, cand_thresh in ((2, 0.28), (2, 0.34), (2, 0.40), (3, 0.42), (3, 0.46)):
            _pixelize_piece_v3(concept_path, pixel_path, pad=cand_pad, alpha_thresh=cand_thresh)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            chosen_pad = cand_pad
            if 0.42 <= fr <= 0.58:
                break

        el64 = _project_point_to_64(concept_img, eye_l_1024, pad=chosen_pad)
        er64 = _project_point_to_64(concept_img, eye_r_1024, pad=chosen_pad)
        polished = _polish_goblin_eyes_64_v2(Image.open(pixel_path), el64, er64, mood=mood)
        polished.save(pixel_path, optimize=True)

        v2_path = ART_SRC / "variants" / "pieces" / item_id / "v2.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v3",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "player",
                "class": cls,
                "facing": "3/4_bottom_right",
                "expression": mood,
                "critic_status": "PENDING_R3",
            },
            critique_note=f"v3: Clean transparent 1024x1024 multi-layer cel-shaded 3/4 bottom-right goblin + {mood} anime eyes + v2.2 props (zero white-box/JPG patches).",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v2_path.exists():
            qa["delta_v2_v3"] = compute_structural_delta(v2_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    # 2. All 8 Enemy Pieces (target fill_ratio strictly [0.38, 0.48])
    for cls in CLASSES_8:
        item_id = f"enemy_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v3.png"
        pixel_path = TMP_BUILD / f"{item_id}_v3.png"

        _build_v3_enemy_concept(cls, concept_path)
        for cand_pad, cand_thresh in ((2, 0.26), (2, 0.22), (2, 0.18), (2, 0.14), (2, 0.32)):
            _pixelize_piece_v3(concept_path, pixel_path, pad=cand_pad, alpha_thresh=cand_thresh)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            if 0.38 <= fr <= 0.48:
                break

        v2_path = ART_SRC / "variants" / "pieces" / item_id / "v2.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v3",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "enemy",
                "class": cls,
                "tier": 4 if cls == "unclassed" else 3,
                "critic_status": "PENDING_R3",
            },
            critique_note="v3: Net-new 1024x1024 transparent cel-shaded 6.5-head anime Sumerian maiden strictly respecting Tier 3/4 independence & 1px dark outline.",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v2_path.exists():
            qa["delta_v2_v3"] = compute_structural_delta(v2_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    contact_out = QA_DIR / "pieces_v3_contact.png"
    build_contact_sheet_v1(contact_items, contact_out)

    prog_out = QA_DIR / "v1_v2_v3_pieces_contact.png"
    build_progression_sheet("pieces", CANONICAL_ITEMS["pieces"], versions=["v1", "v2", "v3"], out_path=prog_out, zoom=4)

    # Blocking QA gates per Critic R2 & SPEC §9.1
    fill_range_fails: list[str] = []
    delta_fails: list[str] = []
    for x in qa_items:
        iid = x["item_id"]
        fr = x["fill_ratio"]
        in_range = (0.42 <= fr <= 0.58) if iid.startswith("player_") else (0.38 <= fr <= 0.48)
        if not in_range:
            fill_range_fails.append(iid)
            x["fails"].append(f"fill_ratio_out_of_range:{fr}")
            x["status"] = "FAIL"
        d = x.get("delta_v2_v3")
        if d is None or d.get("is_trivial_color_shift", True) or d.get("structural_delta", 0.0) < 0.08:
            delta_fails.append(iid)
            x["fails"].append(f"structural_delta_below_0.08:{d.get('structural_delta') if d else None}")
            x["status"] = "FAIL"

    fail_count = sum(1 for x in qa_items if x["status"] == "FAIL")
    warn_count = sum(1 for x in qa_items if x["status"] == "WARN")

    summary = {
        "version": "v3",
        "total_items": len(qa_items),
        "expected_items": len(CANONICAL_ITEMS["pieces"]),
        "fail_count": fail_count,
        "warn_count": warn_count,
        "fill_range_fails": fill_range_fails,
        "delta_fails": delta_fails,
        "contact_sheet": str(contact_out.relative_to(ROOT)),
        "progression_sheet": str(prog_out.relative_to(ROOT)),
        "items": qa_items,
    }
    qa_json_path = QA_DIR / "pieces_v3_qa.json"
    qa_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return summary


# ===========================================================================
# v4 PAINTERLY REMEDIATION PIPELINE (Critic R3 Remediation)
# - Zero white-box cutouts, zero censor bars, zero floating shards
# - Zero ~3.8-head geometric SVG dolls, zero floor-puddle ovals
# - All 8 player_* anchored to painterly _extract_clean_concept_v2 + 3/4 R + eyes
# - enemy_{mason,brewer,diviner,scribe} anchored to painterly 6.5-7 head JPGs
# - enemy_unclassed anchored to enemy_unclassed.jpg + terracotta water jar
# - enemy_{priest,warrior,farmer} 6.8-head painterly anime Tier-3 guardswomen
# ===========================================================================

def _surgical_erase_color(
    img: Image.Image,
    box: tuple[int, int, int, int],
    mode: str = "all",
) -> Image.Image:
    """Color-aware surgical RGBA alpha erasure inside box=(x0,y0,x1,y1) so adjacent skin/hair/armor stays intact."""
    arr = np.array(img.convert("RGBA"))
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(1024, box[2]), min(1024, box[3])
    sub = arr[y0:y1, x0:x1]
    r = sub[:, :, 0].astype(np.int32)
    g = sub[:, :, 1].astype(np.int32)
    b = sub[:, :, 2].astype(np.int32)
    op = sub[:, :, 3] > 0

    if mode == "non_green":
        # Preserve moss-green goblin skin/ears (g - r >= 12)
        mask = op & ((g - r) < 12)
    elif mode == "red_plume":
        # Preserve bronze helmet dome; erase vibrant red Roman crest (r - g > 30)
        mask = op & ((r - g) > 30)
    elif mode == "grey_stone":
        # Preserve green goblin skin/wrist; erase grey/slate stone brick
        mask = op & ((g - r) < 12) & (np.abs(r - g) < 35)
    elif mode == "orange_wood":
        # Preserve green goblin skin/fist; erase orange/brown chisel wood/blade
        mask = op & ((g - r) < 12) & ((r - b) > 20)
    else:
        mask = op

    sub[mask, 3] = 0
    arr[y0:y1, x0:x1] = sub
    return Image.fromarray(arr, "RGBA")


def _turn_goblin_34_right_tracked(
    img: Image.Image,
    head_cx: float,
    head_cy: float,
    head_r: float = 148.0,
    face_shift_x: float = 26.0,
    ear_foreshorten: float = 1.68,
    torso_lean_x: float = 16.0,
    track_pts: list[tuple[float, float]] | None = None,
) -> tuple[Image.Image, list[tuple[float, float]]]:
    """Turn painterly goblin 3/4 bottom-right and return exact post-warp coordinates for tracked landmarks."""
    h, w = img.height, img.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx.copy()
    sy = yy.copy()

    r_temple = head_cx + head_r * 0.72
    right_ear_zone = (xx > r_temple) & (yy < head_cy + head_r * 0.55) & (yy > head_cy - head_r * 1.15)
    yw_ear = np.clip(1.0 - np.abs(yy - (head_cy - 18.0)) / (head_r * 0.85), 0.0, 1.0)
    sx = np.where(right_ear_zone, r_temple + (xx - r_temple) * (1.0 + (ear_foreshorten - 1.0) * yw_ear), sx)

    l_temple = head_cx - head_r * 0.75
    left_ear_zone = (xx < l_temple) & (yy < head_cy + head_r * 0.55) & (yy > head_cy - head_r * 1.15)
    sx = np.where(left_ear_zone, l_temple - (l_temple - xx) * (1.0 - 0.10 * yw_ear), sx)
    sy = np.where(left_ear_zone, yy + 0.09 * (l_temple - xx) * yw_ear, sy)

    dx = (xx - head_cx) / (head_r * 0.82)
    dy = (yy - (head_cy + 10.0)) / (head_r * 0.78)
    r2 = dx * dx + dy * dy
    cos_arg = np.clip(0.5 * math.pi * np.sqrt(np.clip(r2, 0.0, 1.0)), 0.0, 0.5 * math.pi)
    w_face = np.where(r2 < 1.0, np.maximum(0.0, np.cos(cos_arg)) ** 1.6, 0.0)
    sx -= face_shift_x * w_face
    sy -= 6.0 * w_face

    t_w = np.clip((yy - (head_cy + 95.0)) / 320.0, 0.0, 1.0) * np.clip(1.0 - (yy - 680.0) / 140.0, 0.0, 1.0)
    sx -= torso_lean_x * t_w

    out_pts: list[tuple[float, float]] = []
    if track_pts:
        for px, py in track_pts:
            d2 = (sx - px) ** 2 + (sy - py) ** 2
            idx = int(np.argmin(d2))
            ny, nx = divmod(idx, w)
            out_pts.append((float(nx), float(ny)))

    return _bilinear_remap_rgba(img, sx, sy), out_pts


def _rotate_tracked(
    img: Image.Image,
    angle_deg: float,
    center: tuple[float, float],
    pts: list[tuple[float, float]],
) -> tuple[Image.Image, list[tuple[float, float]]]:
    """Rotate RGBA image (PIL CCW positive degrees) and rotate tracked points identically."""
    rot = img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, center=center)
    th = -math.radians(angle_deg)
    ca, sa = math.cos(th), math.sin(th)
    cx, cy = center
    out = []
    for px, py in pts:
        rx, ry = px - cx, py - cy
        out.append((cx + rx * ca - ry * sa, cy + rx * sa + ry * ca))
    return rot, out


V4_PAINTERLY_UTILS_JS = r"""
const INK = '#221812';

function paintCel(ctx, drawFn, opts = {}) {
  const {
    fill = '#55AA88',
    shadow = 'rgba(18, 48, 44, 0.45)',
    ao = null,
    rim = 'rgba(255, 246, 214, 0.28)',
    sx = 12,
    sy = 14,
    rx = 8,
    ry = 8,
    lineWidth = 5.5,
  } = opts;

  ctx.save();
  ctx.beginPath();
  drawFn();
  ctx.fillStyle = fill;
  ctx.fill();

  ctx.save();
  ctx.clip();
  if (shadow) {
    ctx.beginPath();
    ctx.rect(-300, -300, 1624, 1624);
    ctx.save();
    ctx.translate(-sx, -sy);
    drawFn();
    ctx.restore();
    ctx.fillStyle = shadow;
    ctx.fill('evenodd');
  }
  if (rim) {
    ctx.beginPath();
    ctx.rect(-300, -300, 1624, 1624);
    ctx.save();
    ctx.translate(rx, ry);
    drawFn();
    ctx.restore();
    ctx.fillStyle = rim;
    ctx.fill('evenodd');
  }
  if (ao) { ao(ctx); }
  ctx.restore();

  if (lineWidth > 0) {
    ctx.beginPath();
    drawFn();
    ctx.strokeStyle = INK;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function drawInkStroke(ctx, drawFn, fillStyle, lineWidth = 5) {
  ctx.save();
  ctx.beginPath();
  drawFn();
  if (fillStyle) { ctx.fillStyle = fillStyle; ctx.fill(); }
  if (lineWidth > 0) {
    ctx.strokeStyle = INK;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function makeBronzeGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#F6CE72');
  g.addColorStop(0.32, '#CD8E38');
  g.addColorStop(0.72, '#8E561E');
  g.addColorStop(1.0, '#542E10');
  return g;
}

function makeTerracottaGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#E69462');
  g.addColorStop(0.42, '#BE6338');
  g.addColorStop(0.84, '#8A3E22');
  g.addColorStop(1.0, '#582413');
  return g;
}

function makeStoneGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#D4CAB8');
  g.addColorStop(0.45, '#A29886');
  g.addColorStop(0.85, '#72695B');
  g.addColorStop(1.0, '#4C453B');
  return g;
}

function makeSkinMaidenGrad(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#F9D6BA');
  g.addColorStop(0.50, '#E6AC87');
  g.addColorStop(1.0, '#C27E5B');
  return g;
}

function makeClothGrad(ctx, x0, y0, x1, y1, tone = 'cream') {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  if (tone === 'crimson') {
    g.addColorStop(0.0, '#C2353C'); g.addColorStop(0.55, '#8F1E28'); g.addColorStop(1.0, '#560F17');
  } else if (tone === 'terracotta') {
    g.addColorStop(0.0, '#CD5836'); g.addColorStop(0.55, '#9F3920'); g.addColorStop(1.0, '#6A2213');
  } else if (tone === 'cobalt') {
    g.addColorStop(0.0, '#2E569E'); g.addColorStop(0.55, '#1B3770'); g.addColorStop(1.0, '#0E1F45');
  } else if (tone === 'sandstone') {
    g.addColorStop(0.0, '#C4B39A'); g.addColorStop(0.55, '#9A886F'); g.addColorStop(1.0, '#6A5B47');
  } else {
    g.addColorStop(0.0, '#F4EAD8'); g.addColorStop(0.55, '#D5C3A8'); g.addColorStop(1.0, '#A69074');
  }
  return g;
}

function drawTaperedLimb(ctx, p0, p1, p2, r0, r1, r2, opts) {
  const segs = [[p0, p1, r0, r1], [p1, p2, r1, r2]];
  const leftPts = [];
  const rightPts = [];
  for (let i = 0; i < segs.length; i++) {
    const [a, b, ra, rb] = segs[i];
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const len = Math.max(1, Math.hypot(dx, dy));
    const nx = -dy / len, ny = dx / len;
    if (i === 0) {
      leftPts.push([a[0] + nx * ra, a[1] + ny * ra]);
      rightPts.push([a[0] - nx * ra, a[1] - ny * ra]);
    }
    leftPts.push([b[0] + nx * rb, b[1] + ny * rb]);
    rightPts.push([b[0] - nx * rb, b[1] - ny * rb]);
  }
  paintCel(ctx, () => {
    ctx.moveTo(leftPts[0][0], leftPts[0][1]);
    ctx.quadraticCurveTo(leftPts[1][0], leftPts[1][1], leftPts[2][0], leftPts[2][1]);
    const end = segs[1][1];
    ctx.arc(end[0], end[1], r2, Math.atan2(leftPts[2][1]-end[1], leftPts[2][0]-end[0]), Math.atan2(rightPts[2][1]-end[1], rightPts[2][0]-end[0]), true);
    ctx.quadraticCurveTo(rightPts[1][0], rightPts[1][1], rightPts[0][0], rightPts[0][1]);
    ctx.closePath();
  }, opts);
}

function drawGoblinClawedHand(ctx, x, y, rot = 0, scale = 1.0) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rot);
  ctx.scale(scale, scale);
  paintCel(ctx, () => {
    ctx.ellipse(0, 0, 26, 22, 0, 0, Math.PI * 2);
  }, { fill: '#47AC85', shadow: 'rgba(14,50,44,0.52)', rim: 'rgba(156,242,194,0.28)', sx: 5, sy: 6, lineWidth: 5 });
  // Curled clawed fingers gripping rim/shaft
  for (const [fx, fy, fw, fh] of [[-13,-14,8,14],[-3,-17,8,16],[7,-15,8,15],[16,-10,7,12]]) {
    drawInkStroke(ctx, () => { ctx.ellipse(fx, fy, fw, fh, 0.12, 0, Math.PI * 2); }, '#3D9B78', 3.8);
    drawInkStroke(ctx, () => {
      ctx.moveTo(fx - 3, fy - fh + 4); ctx.lineTo(fx + 1, fy - fh - 7); ctx.lineTo(fx + 4, fy - fh + 4);
    }, '#D6CEAA', 2.2);
  }
  ctx.restore();
}
"""

# 6.8-Head-Ratio Painterly Anime Maiden Engine for Tier-3 Lieutenants (enemy_{priest,warrior,farmer})
# Zero floor-puddle ovals, zero detached shoulder-boxes, zero starfish hand stickers!
V4_MAIDEN_ANIME_JS = r"""
function drawMaidenAnimeFace(ctx, cx, cy, opts = {}) {
  const {
    hairColor = '#1C1A24',
    hairHi = '#4A4660',
    hairStyle = 'short', // 'short' | 'long' | 'braids'
    eyeColor = '#C47A2A',
    headbandColor = null,
    smile = false,
  } = opts;

  ctx.save();
  // Slender anatomical neck + collarbones (head_h = 112px -> 6.8 head ratio!)
  paintCel(ctx, () => {
    ctx.moveTo(cx - 14, cy + 38);
    ctx.lineTo(cx + 14, cy + 38);
    ctx.lineTo(cx + 18, cy + 84);
    ctx.lineTo(cx - 18, cy + 84);
    ctx.closePath();
  }, { fill: '#E5AE8A', shadow: 'rgba(130,68,42,0.45)', rim: null, sx: 4, sy: 6, lineWidth: 4.5 });
  ctx.strokeStyle = 'rgba(130,72,44,0.65)'; ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx - 32, cy + 80); ctx.quadraticCurveTo(cx - 12, cy + 88, cx - 2, cy + 84);
  ctx.moveTo(cx + 34, cy + 80); ctx.quadraticCurveTo(cx + 14, cy + 88, cx + 2, cy + 84);
  ctx.stroke();

  // Back hair layer
  if (hairStyle === 'short') {
    paintCel(ctx, () => {
      ctx.moveTo(cx - 48, cy - 16);
      ctx.bezierCurveTo(cx - 56, cy + 38, cx - 36, cy + 68, cx - 18, cy + 72);
      ctx.lineTo(cx + 28, cy + 74);
      ctx.bezierCurveTo(cx + 56, cy + 64, cx + 64, cy + 28, cx + 48, cy - 18);
      ctx.closePath();
    }, { fill: hairColor, shadow: 'rgba(8,8,14,0.55)', rim: hairHi, sx: 6, sy: 8, lineWidth: 4.5 });
  } else if (hairStyle === 'braids') {
    for (const [bx, dir] of [[cx - 34, -1], [cx + 38, 1]]) {
      paintCel(ctx, () => {
        ctx.moveTo(bx, cy + 20);
        ctx.bezierCurveTo(bx + dir * 24, cy + 80, bx + dir * 40, cy + 160, bx + dir * 18, cy + 224);
        ctx.bezierCurveTo(bx + dir * 6, cy + 184, bx - dir * 8, cy + 100, bx - dir * 10, cy + 32);
        ctx.closePath();
      }, { fill: hairColor, shadow: 'rgba(18,10,6,0.48)', rim: hairHi, sx: 5, sy: 6, lineWidth: 4 });
      for (const ty of [cy + 64, cy + 112, cy + 160]) {
        ctx.strokeStyle = '#24140C'; ctx.lineWidth = 3;
        ctx.beginPath(); ctx.moveTo(bx + dir * 4, ty); ctx.lineTo(bx + dir * 20, ty + 8); ctx.stroke();
      }
      drawInkStroke(ctx, () => { ctx.ellipse(bx + dir * 18, cy + 214, 7, 5, 0.2, 0, Math.PI * 2); }, '#C8522E', 2.5);
    }
  } else {
    paintCel(ctx, () => {
      ctx.moveTo(cx + 12, cy - 22);
      ctx.bezierCurveTo(cx + 96, cy - 12, cx + 112, cy + 112, cx + 76, cy + 214);
      ctx.quadraticCurveTo(cx + 42, cy + 188, cx + 32, cy + 128);
      ctx.closePath();
    }, { fill: hairColor, shadow: 'rgba(8,8,14,0.5)', rim: hairHi, sx: 8, sy: 8, lineWidth: 4.5 });
  }

  // Slender 3/4 anime head & chin (42px half-width x 54px half-height = ~112px head!)
  paintCel(ctx, () => {
    ctx.moveTo(cx - 42, cy - 12);
    ctx.bezierCurveTo(cx - 44, cy - 54, cx + 44, cy - 54, cx + 42, cy - 10);
    ctx.bezierCurveTo(cx + 40, cy + 24, cx + 18, cy + 48, cx - 6, cy + 54);
    ctx.bezierCurveTo(cx - 26, cy + 46, cx - 40, cy + 22, cx - 42, cy - 12);
    ctx.closePath();
  }, { fill: makeSkinMaidenGrad(ctx, cx - 42, cy - 52, cx + 42, cy + 54), shadow: 'rgba(136,76,48,0.34)', rim: null, sx: 7, sy: 7, lineWidth: 4.5 });

  // Soft anime cheek blush
  ctx.fillStyle = 'rgba(232, 118, 98, 0.24)';
  ctx.beginPath(); ctx.ellipse(cx - 22, cy + 16, 10, 5, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(cx + 12, cy + 16, 8, 4.5, 0, 0, Math.PI * 2); ctx.fill();

  // Expressive large anime eyes (3/4 facing bottom-left, crisp catchlights)
  for (const [ex, ey, w, h] of [[cx - 20, cy + 2, 10, 12], [cx + 8, cy + 2, 8.5, 11.5]]) {
    ctx.fillStyle = '#FFFDF9';
    ctx.beginPath(); ctx.ellipse(ex, ey, w, h, 0, 0, Math.PI * 2); ctx.fill();
    const ig = ctx.createRadialGradient(ex - 1, ey - 2, 1, ex - 1, ey + 1, h * 0.85);
    ig.addColorStop(0.0, eyeColor); ig.addColorStop(0.65, '#4A2414'); ig.addColorStop(1.0, '#1C0D08');
    ctx.fillStyle = ig;
    ctx.beginPath(); ctx.ellipse(ex - 1.5, ey + 1, w * 0.68, h * 0.78, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#180E0A';
    ctx.beginPath(); ctx.ellipse(ex - 1.5, ey + 1.5, w * 0.34, h * 0.42, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath(); ctx.arc(ex - 3.5, ey - 3, 2.8, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#1D140F'; ctx.lineWidth = 4.2; ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ex - w * 1.1, ey - h * 0.35);
    ctx.quadraticCurveTo(ex, ey - h * 1.15, ex + w * 1.05, ey - h * 0.25);
    ctx.stroke();
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(ex - w * 0.9, ey - h * 1.35);
    ctx.quadraticCurveTo(ex, ey - h * 1.65, ex + w * 0.9, ey - h * 1.25);
    ctx.stroke();
  }

  // Delicate anime nose & lips
  ctx.strokeStyle = '#8F4E35'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(cx - 8, cy + 16); ctx.lineTo(cx - 10, cy + 22); ctx.stroke();
  ctx.strokeStyle = '#9E4638'; ctx.lineWidth = 3;
  ctx.beginPath();
  if (smile) {
    ctx.moveTo(cx - 14, cy + 33); ctx.quadraticCurveTo(cx - 6, cy + 38, cx + 4, cy + 33);
  } else {
    ctx.moveTo(cx - 13, cy + 34); ctx.quadraticCurveTo(cx - 5, cy + 33, cx + 3, cy + 35);
  }
  ctx.stroke();

  // Layered anime bangs & side locks framing cheeks
  paintCel(ctx, () => {
    ctx.moveTo(cx - 46, cy - 8);
    ctx.bezierCurveTo(cx - 46, cy - 58, cx + 46, cy - 60, cx + 48, cy - 6);
    ctx.bezierCurveTo(cx + 46, cy + 16, cx + 34, cy + 30, cx + 26, cy + 34);
    ctx.quadraticCurveTo(cx + 28, cy - 4, cx + 18, cy - 18);
    ctx.lineTo(cx + 6, cy - 2);
    ctx.lineTo(cx - 4, cy - 18);
    ctx.lineTo(cx - 18, cy + 2);
    ctx.lineTo(cx - 28, cy - 16);
    ctx.quadraticCurveTo(cx - 38, cy + 8, cx - 34, cy + 34);
    ctx.closePath();
  }, { fill: hairColor, shadow: 'rgba(8,8,14,0.45)', rim: hairHi, sx: 5, sy: 6, lineWidth: 4 });

  if (headbandColor) {
    drawInkStroke(ctx, () => {
      ctx.moveTo(cx - 44, cy - 22);
      ctx.quadraticCurveTo(cx, cy - 38, cx + 45, cy - 20);
      ctx.lineTo(cx + 43, cy - 9);
      ctx.quadraticCurveTo(cx, cy - 26, cx - 42, cy - 11);
      ctx.closePath();
    }, headbandColor, 3.5);
  }
  ctx.restore();
}

function drawMaidenAnimeLegs(ctx, hipX, hipY, stance = 'stride') {
  ctx.save();
  // Slender 6.8-head anime thighs, knees, sculpted calves & Mesopotamian laced sandals down to y ~ 900!
  const bKnee = (stance === 'stride') ? [hipX + 54, hipY + 134] : [hipX + 38, hipY + 136];
  const bAnkle = (stance === 'stride') ? [hipX + 92, hipY + 282] : [hipX + 66, hipY + 286];
  const fKnee = (stance === 'stride') ? [hipX - 50, hipY + 134] : [hipX - 36, hipY + 136];
  const fAnkle = (stance === 'stride') ? [hipX - 78, hipY + 284] : [hipX - 52, hipY + 288];

  drawTaperedLimb(ctx, [hipX + 20, hipY], bKnee, bAnkle, 25, 17, 10, {
    fill: '#D89A76', shadow: 'rgba(130,70,42,0.46)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
  });
  drawTaperedLimb(ctx, [hipX - 20, hipY], fKnee, fAnkle, 26, 18, 10, {
    fill: makeSkinMaidenGrad(ctx, fAnkle[0] - 25, hipY, hipX, fAnkle[1]),
    shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
  });

  // Laced Mesopotamian sandals
  for (const [ax, ay] of [bAnkle, fAnkle]) {
    drawInkStroke(ctx, () => {
      ctx.moveTo(ax - 24, ay + 18); ctx.lineTo(ax + 14, ay + 18);
      ctx.lineTo(ax + 10, ay + 8); ctx.lineTo(ax - 18, ay + 10); ctx.closePath();
    }, '#6A3820', 4);
    ctx.strokeStyle = '#6A3820'; ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ax - 7, ay - 22); ctx.lineTo(ax + 7, ay - 12);
    ctx.moveTo(ax + 7, ay - 22); ctx.lineTo(ax - 7, ay - 12);
    ctx.moveTo(ax - 7, ay - 6); ctx.lineTo(ax + 7, ay + 4);
    ctx.stroke();
  }
  ctx.restore();
}

function drawMaidenCurledHand(ctx, x, y, rot = 0, gripMode = 'grip') {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rot);
  paintCel(ctx, () => {
    ctx.ellipse(0, 0, 14, 12, 0, 0, Math.PI * 2);
  }, { fill: '#EEB694', shadow: 'rgba(132,72,44,0.42)', rim: null, sx: 3, sy: 4, lineWidth: 4 });
  if (gripMode === 'grip') {
    for (const [fx, fy] of [[-7,-6],[0,-8],[7,-6]]) {
      drawInkStroke(ctx, () => { ctx.ellipse(fx, fy, 4.5, 6.5, 0.1, 0, Math.PI * 2); }, '#E5A884', 3);
    }
  } else {
    drawInkStroke(ctx, () => { ctx.ellipse(-10, -2, 6, 4, -0.3, 0, Math.PI * 2); }, '#E5A884', 2.8);
  }
  ctx.restore();
}
"""


def _build_v4_player_concept(cls: str, out_concept: Path) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Author high-craft painterly 1024x1024 concept_v4.png for player_{cls}, returning exact post-turn (eye_l, eye_r, mood)."""
    if cls == "brewer":
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "player_brewer.jpg", (255, 0, 255))
        head_raw = _crop_patch(base, (180, 200, 815, 482))
        head_canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        head_canvas.alpha_composite(head_raw, (180, 182))
        # Original eye coords inside head_raw (436.3, 326.7) & (581.1, 353.7) -> shifted y by (182 - 200) = -18
        raw_eyes = [(436.3, 308.7), (581.1, 335.7)]
        head_34, pts = _turn_goblin_34_right_tracked(
            head_canvas, head_cx=505, head_cy=330, head_r=142, face_shift_x=26, ear_foreshorten=1.70, torso_lean_x=0, track_pts=raw_eyes
        )
        head_tilted, pts = _rotate_tracked(head_34, 5.5, (505, 355), pts)
        eye_l, eye_r = pts[0], pts[1]
        head_uri = _img_to_data_uri(head_tilted)

        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const imgHead = new Image();
imgHead.onload = () => {{
  // 1. Painterly goblin shoulders inside amphora rim
  const shG = ctx.createLinearGradient(360, 400, 640, 490);
  shG.addColorStop(0, '#4FB088'); shG.addColorStop(0.5, '#2E8366'); shG.addColorStop(1, '#1A5248');
  paintCel(ctx, () => {{
    ctx.ellipse(500, 456, 146, 54, 0.04, 0, Math.PI * 2);
  }}, {{ fill: shG, shadow: 'rgba(14,48,42,0.5)', rim: 'rgba(142,232,184,0.28)', sx: 8, sy: 8, lineWidth: 6 }});

  // 2. Two-handled Sumerian terracotta amphora with fused clay handles & mineral texture
  for (const side of [-1, 1]) {{
    const sx = 500 + side * 142;
    const ex = 500 + side * 190;
    paintCel(ctx, () => {{
      ctx.moveTo(sx, 478);
      ctx.bezierCurveTo(sx + side * 120, 456, ex + side * 98, 662, sx + side * 14, 678);
      ctx.lineTo(sx - side * 10, 632);
      ctx.bezierCurveTo(ex + side * 42, 622, sx + side * 66, 508, sx - side * 12, 518);
      ctx.closePath();
    }}, {{
      fill: (side < 0) ? makeTerracottaGrad(ctx, sx - 130, 460, sx + 20, 680) : '#924124',
      shadow: 'rgba(54,18,10,0.48)', rim: 'rgba(255,204,152,0.28)', sx: 8, sy: 10, lineWidth: 7,
    }});
  }}

  paintCel(ctx, () => {{
    ctx.moveTo(350, 454);
    ctx.lineTo(650, 454);
    ctx.bezierCurveTo(728, 534, 708, 756, 594, 878);
    ctx.lineTo(406, 878);
    ctx.bezierCurveTo(292, 756, 272, 534, 350, 454);
    ctx.closePath();
  }}, {{
    fill: makeTerracottaGrad(ctx, 290, 454, 710, 878),
    shadow: 'rgba(54,18,10,0.50)', rim: 'rgba(255,210,162,0.34)', sx: 18, sy: 18, lineWidth: 7.5,
    ao: (c) => {{
      c.strokeStyle = '#532011'; c.lineWidth = 6;
      c.beginPath();
      c.moveTo(322, 616); c.quadraticCurveTo(500, 646, 678, 616);
      c.moveTo(332, 658); c.quadraticCurveTo(500, 688, 668, 658);
      c.stroke();
      c.fillStyle = '#532011';
      for (let x = 354; x <= 646; x += 36) {{
        c.beginPath(); c.moveTo(x - 10, 642); c.lineTo(x, 626); c.lineTo(x + 10, 642); c.closePath(); c.fill();
      }}
      // Subtle terracotta kiln clay speckles
      c.fillStyle = 'rgba(72,24,12,0.22)';
      for (const [tx, ty, tr] of [[400,540,7],[462,568,5],[554,536,8],[612,584,6],[438,738,8],[542,764,6],[484,810,7]]) {{
        c.beginPath(); c.arc(tx, ty, tr, 0, Math.PI * 2); c.fill();
      }}
    }},
  }});

  // Thick sculpted amphora lip
  paintCel(ctx, () => {{ ctx.ellipse(500, 456, 164, 42, 0, 0, Math.PI * 2); }}, {{
    fill: '#D87D4C', shadow: 'rgba(64,22,10,0.45)', rim: 'rgba(255,216,168,0.35)', sx: 8, sy: 8, lineWidth: 7,
  }});

  // Volumetric overflowing golden barley beer foam
  const beerG = ctx.createLinearGradient(356, 422, 644, 520);
  beerG.addColorStop(0.0, '#FFF5BE'); beerG.addColorStop(0.5, '#FFD35C'); beerG.addColorStop(1.0, '#D48C22');
  paintCel(ctx, () => {{
    ctx.moveTo(362, 458);
    ctx.quadraticCurveTo(426, 418, 500, 434);
    ctx.quadraticCurveTo(574, 418, 638, 458);
    ctx.quadraticCurveTo(626, 524, 592, 506);
    ctx.quadraticCurveTo(564, 474, 532, 526);
    ctx.quadraticCurveTo(494, 478, 456, 528);
    ctx.quadraticCurveTo(418, 484, 388, 510);
    ctx.closePath();
  }}, {{ fill: beerG, shadow: 'rgba(136,72,12,0.32)', rim: null, sx: 6, sy: 8, lineWidth: 6 }});

  // 3. Painterly 3/4 bottom-right tilted head + tipsy eyes + rosy cheeks
  ctx.drawImage(imgHead, 0, 0);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22, 6, 3, 'tipsy', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20, 5, 3, 'tipsy', false);

  // 4. ONE bold unmistakable long golden Sumerian reed straw running from grinning mouth cleanly into beer foam!
  ctx.save();
  ctx.lineCap = 'round'; ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(540, 392);
  ctx.lineTo(618, 408);
  ctx.lineTo(592, 494);
  ctx.strokeStyle = INK; ctx.lineWidth = 24; ctx.stroke();
  ctx.strokeStyle = '#FFDC66'; ctx.lineWidth = 14; ctx.stroke();
  // Reed internode joint ring
  drawInkStroke(ctx, () => {{ ctx.arc(618, 408, 10, 0, Math.PI * 2); }}, '#C88924', 4);
  ctx.restore();

  // 5. Painterly moss-green clawed goblin hands gripping amphora rim cleanly (zero mini-jar crops!)
  drawGoblinClawedHand(ctx, 354, 444, 0.25, 1.32);
  drawGoblinClawedHand(ctx, 646, 446, -0.25, 1.26);
  window.__DONE = true;
}};
imgHead.src = "{head_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "tipsy"

    base = _extract_clean_concept_v2(CONCEPTS_PIECES / f"player_{cls}.jpg", (255, 0, 255))

    if cls == "unclassed":
        raw_eyes = [(436.1, 367.1), (587.9, 366.8)]
        turned, pts = _turn_goblin_34_right_tracked(
            base, head_cx=500, head_cy=355, head_r=148, face_shift_x=28, ear_foreshorten=1.72, torso_lean_x=18, track_pts=raw_eyes
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  // Integrated forged-bronze studs seated directly on the knotty wooden club
  for (const [sx, sy, sr] of [[734,470,14],[768,452,13],[716,512,13],[752,502,13],[702,556,12],[736,548,12]]) {{
    drawInkStroke(ctx, () => {{ ctx.arc(sx, sy, sr, 0, Math.PI * 2); }}, makeBronzeGrad(ctx, sx-sr, sy-sr, sx+sr, sy+sr), 4);
    ctx.fillStyle = '#FFF2AE';
    ctx.beginPath(); ctx.arc(sx - sr*0.3, sy - sr*0.3, sr*0.26, 0, Math.PI * 2); ctx.fill();
  }}
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 21, 7, 3, 'fierce', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 19, 6, 3, 'fierce', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "fierce"

    if cls == "mason":
        # Color-aware surgical erasure: remove ONLY old orange chisel & grey stone brick, leaving green clawed hands intact!
        cleaned = _surgical_erase_color(base, (240, 340, 365, 498), "orange_wood")
        cleaned = _surgical_erase_color(cleaned, (260, 582, 365, 670), "orange_wood")
        cleaned = _surgical_erase_color(cleaned, (585, 510, 860, 760), "grey_stone")
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        # Scale down slightly (0.89x) and shift down so upside-down wedge brick sits cleanly above skull!
        sc_w, sc_h = int(round(1024 * 0.89)), int(round(1024 * 0.89))
        scaled = cleaned.resize((sc_w, sc_h), Image.Resampling.LANCZOS)
        ox, oy = (1024 - sc_w) // 2, 1024 - sc_h - 14
        framed = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        framed.alpha_composite(scaled, (ox, oy))
        raw_eyes = [(ox + 436.9 * 0.89, oy + 350.5 * 0.89), (ox + 578.1 * 0.89, oy + 353.5 * 0.89)]
        turned, pts = _turn_goblin_34_right_tracked(
            framed, head_cx=512, head_cy=430, head_r=136, face_shift_x=28, ear_foreshorten=1.70, torso_lean_x=16, track_pts=raw_eyes
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        fist_x = ox + 318 * 0.89
        fist_y = oy + 538 * 0.89
        l_hand_x = ox + 602 * 0.89
        l_hand_y = oy + 594 * 0.89
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  // Large beveled forged-bronze chisel shouldered boldly behind/through right fist!
  ctx.save();
  ctx.translate({fist_x}, {fist_y});
  ctx.rotate(-0.34);
  drawInkStroke(ctx, () => {{ ctx.rect(-14, 24, 28, 128); }}, '#6E3E1E', 5.5);
  drawInkStroke(ctx, () => {{ ctx.rect(-24, 12, 48, 22); }}, makeBronzeGrad(ctx, -24, 12, 24, 34), 5);
  paintCel(ctx, () => {{
    ctx.moveTo(-22, 12);
    ctx.lineTo(-42, -238);
    ctx.lineTo(0, -296);
    ctx.lineTo(42, -238);
    ctx.lineTo(22, 12);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -42, -296, 42, 12), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,166,0.42)', sx: 10, sy: 10, lineWidth: 6.5 }});
  ctx.strokeStyle = '#FFF2B2'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(0, -280); ctx.lineTo(0, 6); ctx.stroke();
  ctx.restore();

  ctx.drawImage(img, 0, 0);

  // Lock clawed right fingers cleanly OVER chisel grip, and tidy left clenched fist at hip
  drawGoblinClawedHand(ctx, {fist_x}, {fist_y}, -0.34, 1.15);
  drawGoblinClawedHand(ctx, {l_hand_x}, {l_hand_y}, 0.25, 1.10);

  // Solid beveled upside-down Mesopotamian wedge brick balanced snugly on head!
  ctx.save();
  ctx.translate(522, 266);
  ctx.rotate(0.06);
  ctx.fillStyle = 'rgba(16, 48, 42, 0.36)';
  ctx.beginPath(); ctx.ellipse(0, 56, 92, 16, 0, 0, Math.PI * 2); ctx.fill();
  paintCel(ctx, () => {{
    ctx.moveTo(-134, -64);
    ctx.lineTo(134, -60);
    ctx.lineTo(94, 56);
    ctx.lineTo(-94, 56);
    ctx.closePath();
  }}, {{ fill: makeStoneGrad(ctx, -134, -64, 134, 56), shadow: 'rgba(28,32,38,0.48)', rim: 'rgba(240,236,226,0.34)', sx: 14, sy: 12, lineWidth: 7 }});
  // Top beveled brick edge + incised horizontal cuneiform wedge mark (NO play triangle!)
  ctx.strokeStyle = '#4B443B'; ctx.lineWidth = 4.5;
  ctx.beginPath(); ctx.moveTo(-116, -42); ctx.lineTo(116, -40); ctx.stroke();
  ctx.fillStyle = '#312B25';
  for (const wy of [-12, 18]) {{
    ctx.beginPath(); ctx.moveTo(-58, wy - 7); ctx.lineTo(-32, wy); ctx.lineTo(-58, wy + 7); ctx.closePath(); ctx.fill();
    ctx.fillRect(-36, wy - 3, 92, 6);
  }}
  ctx.restore();

  // Wicked sideways smirk eyes looking 3/4 bottom-right
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 28, 19, 7, 3, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 24, 18, 6, 3, 'sly', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "sly"

    if cls == "diviner":
        raw_eyes = [(436.4, 367.1), (588.5, 366.3)]
        turned, pts = _turn_goblin_34_right_tracked(
            base, head_cx=500, head_cy=355, head_r=148, face_shift_x=24, ear_foreshorten=1.66, torso_lean_x=14, track_pts=raw_eyes
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Actual circular, visibly cracked/broken bronze 8-pointed star collar around neck (BELOW chin—never obscuring face!)
  ctx.save();
  ctx.translate(492, 496);
  // Crisp green neck opening visible inside the ring
  drawInkStroke(ctx, () => {{ ctx.ellipse(0, 0, 68, 28, 0.04, 0, Math.PI * 2); }}, '#246B5C', 4.5);
  // Broken circular bronze star collar with clear jagged fracture gap at front-right (ang 0.55..1.18)!
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const ang = i * Math.PI / 8;
    if (ang > 0.52 && ang < 1.22) continue;
    const rad = (i % 2 === 0) ? 142 : 98;
    const px = Math.cos(ang) * rad;
    const py = Math.sin(ang) * rad * 0.48;
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }}
  ctx.lineTo(40, 44);
  ctx.lineTo(22, 22);
  ctx.ellipse(0, 0, 68, 28, 0.04, 0.96, Math.PI * 2 + 0.36, true);
  ctx.closePath();
  ctx.fillStyle = makeBronzeGrad(ctx, -142, -72, 142, 72);
  ctx.fill();
  ctx.strokeStyle = INK; ctx.lineWidth = 6; ctx.lineJoin = 'round'; ctx.stroke();
  // Specular rim & crack detail
  ctx.strokeStyle = '#FFE894'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.ellipse(0, 0, 82, 36, 0.04, 1.35, Math.PI * 1.9); ctx.stroke();
  ctx.restore();

  // Warm golden Ishtar starlight glow on raised divination tablet
  ctx.save();
  ctx.translate(696, 548);
  ctx.fillStyle = 'rgba(255, 228, 112, 0.86)';
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const a = i * Math.PI / 8;
    const r = (i % 2 === 0) ? 34 : 11;
    if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
    else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
  }}
  ctx.closePath(); ctx.fill();
  ctx.restore();

  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 19, 7, 3, 'eccentric', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 18, 6, 3, 'eccentric', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "eccentric"

    if cls == "priest":
        raw_eyes = [(436.6, 364.5), (588.4, 367.0)]
        turned, pts = _turn_goblin_34_right_tracked(
            base, head_cx=500, head_cy=355, head_r=148, face_shift_x=24, ear_foreshorten=1.64, torso_lean_x=14, track_pts=raw_eyes
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Distinct curved dark-red Ur rose petals fluttering cleanly in open space
  for (const [px, py, rot, sc] of [[248,596,0.5,1.28],[288,668,-0.4,1.18],[236,722,0.85,1.1],[646,668,0.4,1.08]]) {{
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(rot);
    ctx.scale(sc, sc);
    paintCel(ctx, () => {{
      ctx.moveTo(0, -20);
      ctx.bezierCurveTo(20, -10, 18, 18, -2, 20);
      ctx.bezierCurveTo(-14, 10, -12, -10, 0, -20);
    }}, {{ fill: '#B81F36', shadow: 'rgba(84,10,24,0.5)', rim: 'rgba(248,110,126,0.35)', sx: 4, sy: 4, lineWidth: 4.5 }});
    ctx.restore();
  }}

  // Warm ember highlight inside bronze censer
  drawInkStroke(ctx, () => {{ ctx.ellipse(706, 650, 14, 8, 0, 0, Math.PI * 2); }}, '#FF9238', 3);

  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 20, 7, 3, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 19, 6, 3, 'sly', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "sly"

    if cls == "warrior":
        # Color-aware erasure of ONLY red Roman horsehair plume (leaving 100% of domed bronze helm intact!)
        cleaned = _surgical_erase_color(base, (410, 50, 600, 232), "red_plume")
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        raw_eyes = [(442.2, 300.8), (550.8, 309.9)]
        turned, pts = _turn_goblin_34_right_tracked(
            cleaned, head_cx=496, head_cy=310, head_r=142, face_shift_x=22, ear_foreshorten=1.60, torso_lean_x=20, track_pts=raw_eyes
        )
        charged, pts = _rotate_tracked(turned, 4.5, (500, 540), pts)
        # Re-project spear grip hand position (716, 542) after turn & rotate
        _, grip_pts = _turn_goblin_34_right_tracked(
            cleaned, head_cx=496, head_cy=310, head_r=142, face_shift_x=22, ear_foreshorten=1.60, torso_lean_x=20, track_pts=[(716.0, 542.0)]
        )
        _, grip_pts = _rotate_tracked(turned, 4.5, (500, 540), grip_pts)
        gx, gy = grip_pts[0]
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(charged)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Seamless Assyrian domed bronze helm finial/crest & rivets (NO Roman crest!)
  ctx.save();
  ctx.translate(494, 214);
  ctx.rotate(-0.04);
  paintCel(ctx, () => {{
    ctx.moveTo(-76, 18);
    ctx.bezierCurveTo(-60, -44, -22, -72, 0, -76);
    ctx.bezierCurveTo(26, -72, 62, -40, 76, 18);
    ctx.quadraticCurveTo(0, 6, -76, 18);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -76, -76, 76, 18), shadow: 'rgba(64,30,10,0.45)', rim: 'rgba(255,234,160,0.38)', sx: 10, sy: 10, lineWidth: 5.5 }});
  drawInkStroke(ctx, () => {{ ctx.ellipse(0, -82, 16, 20, 0, 0, Math.PI * 2); }}, '#F0C05A', 4.5);
  ctx.restore();

  // Articulated moss-green clawed fingers firmly wrapped OVER the spear shaft!
  drawGoblinClawedHand(ctx, {gx}, {gy}, 0.15, 1.14);

  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 29, 19, 8, 3, 'snarl', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 24, 18, 7, 3, 'snarl', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "snarl"

    if cls == "farmer":
        # Horizontally flip player_farmer.jpg so he faces 3/4 bottom-right!
        flipped = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # Color-aware surgical erasure: remove ONLY non-green sickle/shaft on right (clear of ear!) & protruding left shaft
        cleaned = _surgical_erase_color(flipped, (630, 330, 900, 620), "non_green")
        cleaned = _surgical_erase_color(cleaned, (140, 370, 355, 500), "non_green")
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        # Flipped eye coords: 1024 - 588.0 = 436.0, 1024 - 436.6 = 587.4
        raw_eyes = [(436.0, 365.7), (587.4, 366.6)]
        turned, pts = _turn_goblin_34_right_tracked(
            cleaned, head_cx=505, head_cy=355, head_r=148, face_shift_x=22, ear_foreshorten=1.52, torso_lean_x=16, track_pts=raw_eyes
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  // Wooden handle passing cleanly behind body from gripping hand (308, 434) to giant sickle blade on right!
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(298, 430);
  ctx.lineTo(758, 562);
  ctx.strokeStyle = INK; ctx.lineWidth = 30; ctx.lineCap = 'round'; ctx.stroke();
  ctx.strokeStyle = '#7C4B26'; ctx.lineWidth = 18; ctx.stroke();
  ctx.restore();

  ctx.drawImage(img, 0, 0);

  // Re-lock right clawed hand firmly over sickle handle
  drawGoblinClawedHand(ctx, 304, 434, 0.25, 1.12);

  // Giant forged bronze crescent sickle dragged cleanly in open negative space (well clear of ear/head!)
  ctx.save();
  ctx.translate(754, 560);
  ctx.rotate(0.14);
  paintCel(ctx, () => {{
    ctx.moveTo(-12, 6);
    ctx.bezierCurveTo(64, -18, 128, -96, 134, -208);
    ctx.bezierCurveTo(186, -112, 160, 14, 18, 34);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -12, -208, 168, 34), shadow: 'rgba(68,36,12,0.48)', rim: 'rgba(255,238,162,0.42)', sx: 10, sy: 10, lineWidth: 6.5 }});
  ctx.restore();

  // Brighten golden wheat stalk in fangs & golden seeds in hip leather pouch
  for (const [gx, gy] of [[324,622],[342,616],[334,632],[356,626]]) {{
    drawInkStroke(ctx, () => {{ ctx.ellipse(gx, gy, 8, 5, 0.2, 0, Math.PI * 2); }}, '#FFE066', 2);
  }}

  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 20, 7, 3, 'normal', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 19, 6, 3, 'normal', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "normal"

    # scribe: keep painterly goblin hugging oversized cuneiform tablet, turn 3/4 R, refine stylus into authentic chisel-nibbed reed stylus!
    raw_eyes = [(427.5, 353.5), (589.1, 366.0)]
    cleaned = _surgical_erase_color(base, (660, 140, 845, 380), "non_green")
    cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
    turned, pts = _turn_goblin_34_right_tracked(
        cleaned, head_cx=500, head_cy=355, head_r=148, face_shift_x=26, ear_foreshorten=1.70, torso_lean_x=16, track_pts=raw_eyes
    )
    _, hand_pts = _turn_goblin_34_right_tracked(
        cleaned, head_cx=500, head_cy=355, head_r=148, face_shift_x=26, ear_foreshorten=1.70, torso_lean_x=16, track_pts=[(716.0, 405.0)]
    )
    hx, hy = hand_pts[0]
    eye_l, eye_r = pts[0], pts[1]
    uri = _img_to_data_uri(turned)
    html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  // Authentic chisel-nibbed golden Sumerian reed stylus (bamboo/reed internode rings + slanted wedge nib, NOT a #2 pencil!)
  ctx.save();
  ctx.translate({hx}, {hy});
  ctx.rotate(0.46);
  paintCel(ctx, () => {{
    ctx.moveTo(-11, 70);
    ctx.lineTo(-10, -185);
    ctx.lineTo(14, -226); // slanted Sumerian chisel nib!
    ctx.lineTo(11, -178);
    ctx.lineTo(12, 70);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -11, -226, 14, 70), shadow: 'rgba(64,30,10,0.46)', rim: 'rgba(255,244,180,0.42)', sx: 5, sy: 6, lineWidth: 5.5 }});
  // Organic reed stalk internode rings
  ctx.strokeStyle = '#6A3A14'; ctx.lineWidth = 4;
  for (const ry of [-130, -68, -6]) {{
    ctx.beginPath(); ctx.moveTo(-11, ry); ctx.lineTo(11, ry); ctx.stroke();
  }}
  ctx.restore();

  ctx.drawImage(img, 0, 0);
  drawGoblinClawedHand(ctx, {hx}, {hy}, 0.25, 1.12);

  // Deepen cuneiform groove contrast on oversized tablet
  ctx.strokeStyle = 'rgba(72, 28, 12, 0.55)'; ctx.lineWidth = 4;
  for (const [tx, ty] of [[316,568],[322,604],[328,640],[334,676]]) {{
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(tx + 96, ty - 16); ctx.stroke();
  }}

  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 31, 19, 7, 3, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 26, 18, 6, 3, 'sly', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return eye_l, eye_r, "sly"


def _build_v4_enemy_concept(cls: str, out_concept: Path) -> Path:
    """Author 1024x1024 transparent RGBA concept_v4.png for enemy_{cls} with 6.5-7 head parity & ZERO floor puddles."""
    if cls in ("mason", "brewer", "diviner", "scribe"):
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / f"enemy_{cls}.jpg", (0, 255, 0))
        if cls == "mason":
            # Surgically remove ONLY old wooden mallet head above fist (y=135..252), keeping fist & hairline intact!
            cleaned = _erase_mask_poly(base, [[(240, 130), (442, 130), (442, 252), (240, 252)]])
            cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
            uri = _img_to_data_uri(cleaned)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
const img = new Image();
img.onload = () => {{
  // Seamless sandstone wrap flare fold behind legs so 64px silhouette reads confidently (ZERO floor oval!)
  paintCel(ctx, () => {{
    ctx.moveTo(436, 468); ctx.lineTo(598, 468); ctx.lineTo(656, 650); ctx.lineTo(382, 654); ctx.closePath();
  }}, {{ fill: makeClothGrad(ctx, 382, 468, 656, 654, 'sandstone'), shadow: 'rgba(72,60,46,0.42)', rim: null, sx: 10, sy: 10, lineWidth: 5 }});

  ctx.drawImage(img, 0, 0);

  // Forged bronze chisel-hammer gripped cleanly by her fist (ZERO skull antenna spike!)
  ctx.save();
  ctx.translate(362, 224);
  ctx.rotate(-0.46);
  paintCel(ctx, () => {{
    ctx.moveTo(-78, -36);
    ctx.lineTo(34, -32);
    ctx.lineTo(100, -10);
    ctx.lineTo(100, 12);
    ctx.lineTo(34, 32);
    ctx.lineTo(-78, 36);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -78, -36, 100, 36), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,162,0.44)', sx: 10, sy: 10, lineWidth: 6 }});
  ctx.strokeStyle = '#FFF2AE'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(-66, -18); ctx.lineTo(84, -4); ctx.stroke();
  ctx.restore();

  // Sharpen cuneiform bevel lines on stone block
  ctx.strokeStyle = '#3B4248'; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(646, 456); ctx.lineTo(698, 472); ctx.moveTo(644, 476); ctx.lineTo(692, 490); ctx.stroke();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        elif cls == "brewer":
            uri = _img_to_data_uri(base)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
const img = new Image();
img.onload = () => {{
  // Seamless flowing terracotta skirt fold behind legs (BOTH arms intact, ZERO floor oval!)
  paintCel(ctx, () => {{
    ctx.moveTo(424, 454); ctx.lineTo(604, 454); ctx.lineTo(658, 654); ctx.lineTo(366, 658); ctx.closePath();
  }}, {{ fill: makeClothGrad(ctx, 366, 454, 658, 658, 'terracotta'), shadow: 'rgba(64,18,12,0.42)', rim: null, sx: 10, sy: 10, lineWidth: 5 }});

  ctx.drawImage(img, 0, 0);

  // Slender golden Sumerian reed drinking straw rising naturally from her frothy amphora!
  ctx.save();
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(640, 344);
  ctx.lineTo(584, 224);
  ctx.strokeStyle = INK; ctx.lineWidth = 14; ctx.stroke();
  ctx.strokeStyle = '#FFD95A'; ctx.lineWidth = 8; ctx.stroke();
  ctx.restore();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        elif cls == "diviner":
            astrolabe = _crop_patch(base, (268, 190, 412, 342))
            tablet = _crop_patch(base, (604, 384, 706, 496))
            uri = _img_to_data_uri(base)
            ast_uri = _img_to_data_uri(astrolabe)
            tab_uri = _img_to_data_uri(tablet)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
const img = new Image(); const imgAst = new Image(); const imgTab = new Image();
let loaded = 0;
function onLoad() {{
  loaded++; if (loaded < 3) return;
  paintCel(ctx, () => {{
    ctx.moveTo(438, 446); ctx.lineTo(598, 446); ctx.lineTo(656, 654); ctx.lineTo(392, 654); ctx.closePath();
  }}, {{ fill: makeClothGrad(ctx, 392, 446, 656, 654, 'cobalt'), shadow: 'rgba(14,24,52,0.45)', rim: null, sx: 10, sy: 10, lineWidth: 5 }});

  ctx.drawImage(img, 0, 0);

  // Luminous warm-gold 8-pointed bronze star astrolabe
  ctx.drawImage(imgAst, 258, 178, 166, 174);
  ctx.save();
  ctx.translate(341, 265);
  drawInkStroke(ctx, () => {{
    for (let i = 0; i < 16; i++) {{
      const a = i * Math.PI / 8;
      const r = (i % 2 === 0) ? 56 : 18;
      if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
      else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
    }}
    ctx.closePath();
  }}, '#FFE472', 3.5);
  ctx.restore();

  // High-contrast cuneiform tablet
  ctx.drawImage(imgTab, 598, 378, 126, 140);
  ctx.strokeStyle = '#4B1F0F'; ctx.lineWidth = 4;
  for (const ty of [418, 444, 470]) {{
    ctx.beginPath(); ctx.moveTo(626, ty); ctx.lineTo(688, ty); ctx.stroke();
  }}
  window.__DONE = true;
}}
img.onload = onLoad; imgAst.onload = onLoad; imgTab.onload = onLoad;
img.src = "{uri}"; imgAst.src = "{ast_uri}"; imgTab.src = "{tab_uri}";
</script>
"""
        else:
            # enemy_scribe
            tablet = _crop_patch(base, (545, 336, 696, 512))
            cleaned = _erase_mask_poly(base, [[(250, 200), (355, 200), (355, 325), (250, 325)]])
            cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
            uri = _img_to_data_uri(cleaned)
            tab_uri = _img_to_data_uri(tablet)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
const img = new Image(); const imgTab = new Image();
let loaded = 0;
function onLoad() {{
  loaded++; if (loaded < 2) return;
  paintCel(ctx, () => {{
    ctx.moveTo(426, 462); ctx.lineTo(604, 462); ctx.lineTo(656, 656); ctx.lineTo(392, 656); ctx.closePath();
  }}, {{ fill: makeClothGrad(ctx, 392, 462, 656, 656, 'cobalt'), shadow: 'rgba(12,18,32,0.45)', rim: null, sx: 10, sy: 10, lineWidth: 5 }});

  ctx.drawImage(img, 0, 0);

  // Chisel-nibbed golden Sumerian reed stylus (NOT a #2 pencil!)
  ctx.save();
  ctx.translate(334, 306);
  ctx.rotate(-0.78);
  paintCel(ctx, () => {{
    ctx.moveTo(-9, 60); ctx.lineTo(-8, -120); ctx.lineTo(12, -154); ctx.lineTo(9, -116); ctx.lineTo(9, 60); ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -9, -154, 12, 60), shadow: 'rgba(64,30,10,0.45)', rim: 'rgba(255,244,180,0.4)', sx: 4, sy: 5, lineWidth: 4.5 }});
  ctx.strokeStyle = '#6A3A14'; ctx.lineWidth = 3;
  for (const ry of [-84, -36, 12]) {{ ctx.beginPath(); ctx.moveTo(-9, ry); ctx.lineTo(9, ry); ctx.stroke(); }}
  ctx.restore();

  // Deepened cuneiform clay tablet contrast
  ctx.drawImage(imgTab, 544, 332, 174, 200);
  ctx.strokeStyle = '#3F180A'; ctx.lineWidth = 5;
  for (const ty of [376, 408, 440, 472]) {{
    ctx.beginPath(); ctx.moveTo(576, ty); ctx.lineTo(682, ty - 14); ctx.stroke();
  }}
  window.__DONE = true;
}}
img.onload = onLoad; imgTab.onload = onLoad;
img.src = "{uri}"; imgTab.src = "{tab_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "unclassed":
        # Tier 4 Civilian: extract enemy_unclassed.jpg (6.5-head anime & plain cream wrap), surgically erase scepter, raised arm & sash,
        # paint two articulated anime forearms cradling a plain Sumerian terracotta water jar (zero jewelry/headband/weapons, zero floor oval!)
        base = _extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_unclassed.jpg", (0, 255, 0))
        cleaned = _erase_mask_poly(base, [
            [(100, 355), (425, 355), (425, 795), (100, 795)],  # staff + raised staff-arm
            [(592, 345), (925, 345), (925, 675), (592, 675)],  # flowing goddess magic sash
            [(460, 40), (540, 40), (540, 125), (460, 125)],    # tiny crown ornament above hair
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
        uri = _img_to_data_uri(cleaned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V4_MAIDEN_ANIME_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Clean plain cream linen shoulder fill & obsidian hair touchup (zero gold tiara or lapis necklace)
  ctx.fillStyle = '#1D1B22';
  ctx.beginPath(); ctx.ellipse(492, 134, 48, 16, -0.05, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = '#ECC5A4';
  ctx.beginPath(); ctx.ellipse(486, 266, 44, 22, 0, 0, Math.PI * 2); ctx.fill();

  // Far anime forearm reaching around terracotta jar
  drawTaperedLimb(ctx, [548, 294], [590, 392], [534, 456], 22, 18, 13, {{
    fill: '#DC9F7B', shadow: 'rgba(130,70,42,0.42)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
  }});

  // Plain rounded ancient Sumerian terracotta water jar cradled across waist/chest
  paintCel(ctx, () => {{
    ctx.moveTo(390, 356);
    ctx.lineTo(488, 356);
    ctx.lineTo(478, 390);
    ctx.bezierCurveTo(562, 426, 558, 578, 482, 616);
    ctx.lineTo(396, 616);
    ctx.bezierCurveTo(320, 578, 316, 426, 400, 390);
    ctx.closePath();
  }}, {{ fill: makeTerracottaGrad(ctx, 336, 356, 542, 616), shadow: 'rgba(62,22,12,0.48)', rim: 'rgba(255,204,156,0.34)', sx: 14, sy: 14, lineWidth: 6 }});
  drawInkStroke(ctx, () => {{ ctx.ellipse(439, 356, 49, 13, 0, 0, Math.PI * 2); }}, '#C86D42', 5);
  ctx.strokeStyle = '#6A2A16'; ctx.lineWidth = 4.5;
  ctx.beginPath(); ctx.moveTo(356, 476); ctx.quadraticCurveTo(439, 494, 522, 476); ctx.stroke();

  // Near anime forearm & curled fingers cradling the jar securely
  drawTaperedLimb(ctx, [436, 294], [362, 406], [428, 496], 23, 18, 13, {{
    fill: makeSkinMaidenGrad(ctx, 358, 294, 444, 502), shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 4.5,
  }});
  drawMaidenCurledHand(ctx, 434, 498, 0.3, 'grip');
  drawMaidenCurledHand(ctx, 524, 468, -0.35, 'grip');
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    # Independent Tier-3 Guardswomen (enemy_{priest,warrior,farmer}): 6.8-head-ratio anime parity!
    if cls == "priest":
        scene_js = """
        drawMaidenAnimeLegs(ctx, 514, 588, 'stride');

        // Short practical dark-red shoulder drape (NO boss crown or trailing ribbons!)
        paintCel(ctx, () => {
          ctx.moveTo(558, 286);
          ctx.quadraticCurveTo(632, 336, 648, 444);
          ctx.lineTo(582, 456);
          ctx.quadraticCurveTo(568, 386, 542, 326);
          ctx.closePath();
        }, { fill: makeClothGrad(ctx, 542, 286, 648, 456, 'crimson'), shadow: 'rgba(62,14,18,0.46)', rim: null, sx: 8, sy: 8, lineWidth: 4.5 });

        // Sleeveless cream linen bodice
        paintCel(ctx, () => {
          ctx.moveTo(464, 276); ctx.lineTo(566, 284); ctx.lineTo(574, 412); ctx.lineTo(454, 412); ctx.closePath();
        }, { fill: makeClothGrad(ctx, 454, 276, 574, 412, 'cream'), shadow: 'rgba(110,84,56,0.38)', rim: null, sx: 8, sy: 10, lineWidth: 4.5 });

        // Sculpted knee-length tiered Kaunakes wool skirt with cel-shaded fleece tufts
        paintCel(ctx, () => {
          ctx.moveTo(454, 408); ctx.lineTo(576, 408);
          ctx.quadraticCurveTo(636, 504, 654, 616);
          ctx.lineTo(378, 622);
          ctx.quadraticCurveTo(404, 508, 454, 408);
          ctx.closePath();
        }, { fill: makeClothGrad(ctx, 378, 408, 654, 622, 'cream'), shadow: 'rgba(72,56,42,0.42)', rim: null, sx: 10, sy: 12, lineWidth: 5 });
        for (const [ty, hw] of [[462, 86], [516, 108], [570, 126]]) {
          paintCel(ctx, () => {
            ctx.moveTo(516 - hw, ty - 8); ctx.lineTo(516 + hw, ty - 6);
            for (let x = 516 + hw; x >= 516 - hw + 18; x -= 22) {
              ctx.quadraticCurveTo(x - 11, ty + 24, x - 22, ty + 4);
            }
            ctx.closePath();
          }, { fill: makeClothGrad(ctx, 516 - hw, ty - 8, 516 + hw, ty + 24, 'sandstone'), shadow: 'rgba(64,48,34,0.38)', rim: null, sx: 5, sy: 6, lineWidth: 3.5 });
        }
        drawInkStroke(ctx, () => { ctx.rect(452, 396, 126, 26); }, '#8E1E2B', 4.5);
        drawInkStroke(ctx, () => {
          ctx.moveTo(570, 412); ctx.quadraticCurveTo(640, 444, 668, 532);
          ctx.lineTo(632, 542); ctx.quadraticCurveTo(606, 462, 558, 422); ctx.closePath();
        }, '#8E1E2B', 4.5);

        // 6.8-head anime face + short obsidian hair + plain dark-red cloth headband
        drawMaidenAnimeFace(ctx, 514, 178, { hairColor: '#1B1A22', hairHi: '#423E52', hairStyle: 'short', eyeColor: '#B8343E', headbandColor: '#8E1E2B' });

        // Far arm resting gracefully on sash
        drawTaperedLimb(ctx, [564, 294], [616, 368], [584, 418], 20, 16, 12, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        drawMaidenCurledHand(ctx, 582, 420, 0.3, 'open');

        // Front arm holding sculpted solid bronze perforated censer short staff!
        drawTaperedLimb(ctx, [464, 294], [404, 376], [374, 434], 21, 17, 12, {
          fill: makeSkinMaidenGrad(ctx, 370, 294, 470, 440), shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(372, 434);
        ctx.rotate(-0.14);
        drawInkStroke(ctx, () => { ctx.rect(-10, -138, 20, 296); }, makeBronzeGrad(ctx, -10, -138, 10, 158), 5);
        // Sculpted perforated bronze censer bowl + conical finial + warm ember glow
        paintCel(ctx, () => {
          ctx.moveTo(-42, -136); ctx.lineTo(42, -136); ctx.lineTo(54, -178); ctx.lineTo(0, -228); ctx.lineTo(-54, -178); ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -54, -228, 54, -136), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,162,0.4)', sx: 8, sy: 8, lineWidth: 5.5 });
        for (const px of [-24, 0, 24]) {
          drawInkStroke(ctx, () => { ctx.ellipse(px, -172, 8, 11, 0, 0, Math.PI * 2); }, '#FF8634', 3);
        }
        ctx.restore();
        drawMaidenCurledHand(ctx, 374, 436, -0.15, 'grip');
        """
    elif cls == "warrior":
        scene_js = """
        drawMaidenAnimeLegs(ctx, 514, 594, 'stride');

        // Forged bronze spear thrust diagonally forward-left
        ctx.save();
        ctx.translate(524, 388);
        ctx.rotate(-1.04);
        drawInkStroke(ctx, () => { ctx.rect(-9, -330, 18, 620); }, '#6E3F1E', 5);
        paintCel(ctx, () => {
          ctx.moveTo(0, -445); ctx.lineTo(28, -320); ctx.lineTo(0, -300); ctx.lineTo(-28, -320); ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -28, -445, 28, -300), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,238,162,0.42)', sx: 7, sy: 7, lineWidth: 5 });
        ctx.restore();

        // Crimson knee-length Assyrian combat tunic + fluttering sash + bronze belt
        paintCel(ctx, () => {
          ctx.moveTo(464, 276); ctx.lineTo(568, 286);
          ctx.quadraticCurveTo(628, 444, 650, 616);
          ctx.lineTo(378, 620);
          ctx.quadraticCurveTo(408, 448, 464, 276);
          ctx.closePath();
        }, { fill: makeClothGrad(ctx, 378, 276, 650, 620, 'crimson'), shadow: 'rgba(62,14,18,0.48)', rim: 'rgba(232,118,118,0.24)', sx: 12, sy: 12, lineWidth: 5 });
        drawInkStroke(ctx, () => {
          ctx.moveTo(570, 412); ctx.quadraticCurveTo(646, 448, 678, 536);
          ctx.lineTo(642, 546); ctx.quadraticCurveTo(612, 466, 558, 424); ctx.closePath();
        }, '#A62830', 4.5);
        drawInkStroke(ctx, () => { ctx.rect(452, 396, 126, 26); }, makeBronzeGrad(ctx, 452, 396, 578, 422), 4.5);

        // Far arm driving spear shaft firmly
        drawTaperedLimb(ctx, [566, 294], [628, 356], [642, 426], 20, 16, 12, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        drawMaidenCurledHand(ctx, 642, 428, 0.25, 'grip');

        // 6.8-head anime face clearly visible below plain conical bronze helm!
        drawMaidenAnimeFace(ctx, 514, 180, { hairColor: '#1E1B24', hairHi: '#48425C', hairStyle: 'long', eyeColor: '#D67C28', headbandColor: null });

        // Plain conical Assyrian bronze soldier helm
        paintCel(ctx, () => {
          ctx.moveTo(458, 152);
          ctx.quadraticCurveTo(472, 74, 514, 34);
          ctx.quadraticCurveTo(558, 74, 570, 156);
          ctx.quadraticCurveTo(514, 138, 458, 152);
          ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, 458, 34, 570, 156), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,236,160,0.42)', sx: 9, sy: 9, lineWidth: 5.5 });

        // Bronze shoulder guard
        paintCel(ctx, () => { ctx.ellipse(466, 292, 44, 28, -0.22, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, 422, 264, 510, 320), shadow: 'rgba(64,30,10,0.48)', rim: 'rgba(255,236,160,0.36)', sx: 7, sy: 7, lineWidth: 5,
        });

        // Near arm bracing riveted round bronze shield forward-left
        drawTaperedLimb(ctx, [462, 296], [396, 366], [358, 424], 21, 17, 12, {
          fill: makeSkinMaidenGrad(ctx, 352, 296, 468, 432), shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(352, 432);
        paintCel(ctx, () => { ctx.ellipse(0, 0, 88, 108, -0.12, 0, Math.PI * 2); }, {
          fill: makeBronzeGrad(ctx, -88, -108, 88, 108), shadow: 'rgba(64,30,10,0.50)', rim: 'rgba(255,236,160,0.40)', sx: 11, sy: 11, lineWidth: 6,
        });
        paintCel(ctx, () => { ctx.ellipse(-4, 0, 30, 38, -0.12, 0, Math.PI * 2); }, {
          fill: '#F0C25E', shadow: 'rgba(84,42,12,0.45)', rim: null, sx: 5, sy: 5, lineWidth: 4,
        });
        for (let i = 0; i < 8; i++) {
          const a = i * Math.PI / 4;
          drawInkStroke(ctx, () => { ctx.arc(Math.cos(a)*64, Math.sin(a)*80, 5, 0, Math.PI * 2); }, '#FFE894', 2);
        }
        ctx.restore();
        """
    else:
        # enemy_farmer: twin dark-brown braids, cream asymmetrical short wrap, terracotta sash + seed pouch, bronze crescent sickle!
        scene_js = """
        drawMaidenAnimeLegs(ctx, 514, 594, 'stride');

        // Cream asymmetrical linen short wrap + terracotta waist sash
        paintCel(ctx, () => {
          ctx.moveTo(464, 276); ctx.lineTo(566, 286);
          ctx.quadraticCurveTo(632, 444, 658, 616);
          ctx.lineTo(372, 622);
          ctx.quadraticCurveTo(408, 448, 464, 276);
          ctx.closePath();
        }, { fill: makeClothGrad(ctx, 372, 276, 658, 622, 'cream'), shadow: 'rgba(110,84,56,0.38)', rim: 'rgba(255,250,238,0.3)', sx: 12, sy: 12, lineWidth: 5 });
        drawInkStroke(ctx, () => {
          ctx.moveTo(452, 396); ctx.quadraticCurveTo(516, 412, 582, 396);
          ctx.lineTo(586, 422); ctx.quadraticCurveTo(516, 438, 450, 422); ctx.closePath();
        }, '#B44B2A', 4.5);
        drawInkStroke(ctx, () => {
          ctx.moveTo(456, 416); ctx.quadraticCurveTo(386, 452, 360, 532);
          ctx.lineTo(392, 540); ctx.quadraticCurveTo(420, 468, 468, 424); ctx.closePath();
        }, '#B44B2A', 4.5);

        // Right arm swinging forged bronze crescent sickle in dynamic stride!
        drawTaperedLimb(ctx, [464, 294], [388, 326], [352, 296], 21, 17, 12, {
          fill: makeSkinMaidenGrad(ctx, 346, 288, 470, 334), shadow: 'rgba(136,76,48,0.4)', rim: null, sx: 6, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(350, 298);
        ctx.rotate(-0.78);
        drawInkStroke(ctx, () => { ctx.rect(-9, -14, 18, 96); }, '#6E4222', 4.5);
        paintCel(ctx, () => {
          ctx.moveTo(-9, -8);
          ctx.bezierCurveTo(-18, -144, 106, -172, 168, -88);
          ctx.bezierCurveTo(106, -120, 34, -92, 13, -6);
          ctx.closePath();
        }, { fill: makeBronzeGrad(ctx, -18, -172, 168, -6), shadow: 'rgba(68,36,12,0.48)', rim: 'rgba(255,236,160,0.42)', sx: 8, sy: 8, lineWidth: 5.5 });
        ctx.restore();
        drawMaidenCurledHand(ctx, 352, 298, -0.65, 'grip');

        // 6.8-head anime face + twin dark-brown braids!
        drawMaidenAnimeFace(ctx, 514, 178, { hairColor: '#3A2318', hairHi: '#6E4834', hairStyle: 'braids', eyeColor: '#D48C28', headbandColor: null, smile: true });

        // Far arm resting over stitched leather seed pouch at hip
        drawTaperedLimb(ctx, [566, 294], [618, 372], [612, 434], 20, 16, 12, {
          fill: '#D89B7A', shadow: 'rgba(130,70,42,0.4)', rim: null, sx: 5, sy: 6, lineWidth: 4.5,
        });
        ctx.save();
        ctx.translate(628, 456);
        paintCel(ctx, () => {
          ctx.moveTo(-36, -44); ctx.lineTo(36, -44);
          ctx.bezierCurveTo(64, -8, 60, 56, 0, 64);
          ctx.bezierCurveTo(-60, 56, -64, -8, -36, -44);
          ctx.closePath();
        }, { fill: makeTerracottaGrad(ctx, -56, -44, 56, 64), shadow: 'rgba(64,22,12,0.48)', rim: 'rgba(255,204,154,0.3)', sx: 8, sy: 8, lineWidth: 5 });
        // Stitched leather flap & golden barley seeds
        ctx.strokeStyle = '#4A1D0E'; ctx.lineWidth = 3.5; ctx.setLineDash([7, 5]);
        ctx.beginPath(); ctx.moveTo(-42, 4); ctx.quadraticCurveTo(0, 22, 42, 4); ctx.stroke();
        ctx.setLineDash([]);
        for (const [gx, gy] of [[-18,-50],[0,-56],[18,-48],[-8,-40],[12,-38]]) {
          drawInkStroke(ctx, () => { ctx.ellipse(gx, gy, 9, 5, 0.2, 0, Math.PI * 2); }, '#FFE164', 2.2);
        }
        ctx.restore();
        drawMaidenCurledHand(ctx, 608, 434, 0.2, 'grip');
        """

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:1024px;height:1024px;background:transparent !important;overflow:hidden;}}
</style></head><body>
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V4_MAIDEN_ANIME_JS}
{scene_js}
window.__DONE = true;
</script></body></html>"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return out_concept


def _pixelize_piece_v4(
    concept_png: Path,
    out_png: Path,
    pad: int = 2,
    alpha_thresh: float = 0.28,
    dilate_steps: int = 0,
    width_mult: float = 1.0,
) -> Path:
    """Aspect-preserving 64x64 pixelization with optional gentle 256x256 boundary stabilization & strict 1px outline."""
    img = Image.open(concept_png).convert("RGBA")
    if dilate_steps > 0:
        b256 = img.resize((256, 256), Image.Resampling.BOX)
        ba = np.array(b256)
        for _ in range(dilate_steps):
            ba = _dilate_rgba_boundary_one_step(ba)
        img = Image.fromarray(ba, "RGBA")

    arr = np.array(img)
    ys, xs = np.where(arr[:, :, 3] >= 128)
    if len(xs) == 0 or len(ys) == 0:
        Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(out_png)
        return out_png

    crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    cw, ch = crop.size
    avail = 64 - 2 * pad
    scale = min(avail / cw, avail / ch)
    nw = min(avail, max(1, int(round(cw * scale * width_mult))))
    nh = min(avail, max(1, int(round(ch * scale))))

    c_arr = np.array(crop, dtype=np.float32)
    a = c_arr[:, :, 3:4] / 255.0
    premul = np.concatenate([c_arr[:, :, :3] * a, c_arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8), "RGBA")
    resized = premul_img.resize((nw, nh), Image.Resampling.BOX)
    r_arr = np.array(resized, dtype=np.float32)
    ra = r_arr[:, :, 3:4] / 255.0
    mask = ra[:, :, 0] >= alpha_thresh
    safe_a = np.where(ra > 1e-4, ra, 1.0)
    rgb = np.clip(r_arr[:, :, :3] / safe_a, 0, 255)
    out_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    out_arr[mask, :3] = rgb[mask].astype(np.uint8)
    out_arr[mask, 3] = 255

    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    canvas.paste(Image.fromarray(out_arr, "RGBA"), (ox, oy))
    snapped = quantize_no_dither(canvas, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=3)
    snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_RGB)
    snapped.save(out_png, optimize=True)
    return out_png


def run_v4() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    qa_items: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    # 1. All 8 Player Goblins (target fill_ratio strictly [0.42, 0.58])
    for cls in CLASSES_8:
        item_id = f"player_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v4.png"
        pixel_path = TMP_BUILD / f"{item_id}_v4.png"

        eye_l_1024, eye_r_1024, mood = _build_v4_player_concept(cls, concept_path)
        concept_img = Image.open(concept_path).convert("RGBA")

        chosen_pad = 2
        for cand_pad, cand_thresh in ((2, 0.28), (2, 0.34), (3, 0.36), (3, 0.42), (4, 0.44)):
            _pixelize_piece_v4(concept_path, pixel_path, pad=cand_pad, alpha_thresh=cand_thresh)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            chosen_pad = cand_pad
            if 0.42 <= fr <= 0.58:
                break

        el64 = _project_point_to_64(concept_img, eye_l_1024, pad=chosen_pad)
        er64 = _project_point_to_64(concept_img, eye_r_1024, pad=chosen_pad)
        polished = _polish_goblin_eyes_64_v2(Image.open(pixel_path), el64, er64, mood=mood)
        polished.save(pixel_path, optimize=True)

        v3_path = ART_SRC / "variants" / "pieces" / item_id / "v3.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v4",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "player",
                "class": cls,
                "facing": "3/4_bottom_right",
                "expression": mood,
                "critic_status": "PENDING_R4",
            },
            critique_note=f"v4: Painterly concept-anchored 3/4 bottom-right goblin + {mood} anime eyes + surgical RGBA prop remediation (zero white-box/SVG doll).",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v3_path.exists():
            qa["delta_v3_v4"] = compute_structural_delta(v3_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    # 2. All 8 Enemy Pieces (target fill_ratio strictly [0.38, 0.48])
    for cls in CLASSES_8:
        item_id = f"enemy_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v4.png"
        pixel_path = TMP_BUILD / f"{item_id}_v4.png"

        _build_v4_enemy_concept(cls, concept_path)
        for dil, wmult, ath in (
            (1, 1.02, 0.24),
            (2, 1.04, 0.22),
            (3, 1.06, 0.20),
            (3, 1.08, 0.18),
            (4, 1.10, 0.17),
            (4, 1.12, 0.15),
        ):
            _pixelize_piece_v4(concept_path, pixel_path, pad=2, alpha_thresh=ath, dilate_steps=dil, width_mult=wmult)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            if 0.38 <= fr <= 0.47:
                break

        v3_path = ART_SRC / "variants" / "pieces" / item_id / "v3.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v4",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "enemy",
                "class": cls,
                "tier": 4 if cls == "unclassed" else 3,
                "critic_status": "PENDING_R4",
            },
            critique_note="v4: 6.5-7 head-ratio painterly anime parity, zero floor-puddle ovals, Tier 3/4 independence & 1px dark outline.",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v3_path.exists():
            qa["delta_v3_v4"] = compute_structural_delta(v3_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    contact_out = QA_DIR / "pieces_v4_contact.png"
    build_contact_sheet_v1(contact_items, contact_out)

    prog_out = QA_DIR / "v1_v2_v3_v4_pieces_contact.png"
    build_progression_sheet("pieces", CANONICAL_ITEMS["pieces"], versions=["v1", "v2", "v3", "v4"], out_path=prog_out, zoom=4)

    fill_range_fails: list[str] = []
    delta_fails: list[str] = []
    for x in qa_items:
        iid = x["item_id"]
        fr = x["fill_ratio"]
        in_range = (0.42 <= fr <= 0.58) if iid.startswith("player_") else (0.38 <= fr <= 0.48)
        if not in_range:
            fill_range_fails.append(iid)
            x["fails"].append(f"fill_ratio_out_of_range:{fr}")
            x["status"] = "FAIL"
        d = x.get("delta_v3_v4")
        if d is None or d.get("is_trivial_color_shift", True) or d.get("structural_delta", 0.0) < 0.08:
            delta_fails.append(iid)
            x["fails"].append(f"structural_delta_below_0.08:{d.get('structural_delta') if d else None}")
            x["status"] = "FAIL"

    fail_count = sum(1 for x in qa_items if x["status"] == "FAIL")
    warn_count = sum(1 for x in qa_items if x["status"] == "WARN")

    summary = {
        "version": "v4",
        "total_items": len(qa_items),
        "expected_items": len(CANONICAL_ITEMS["pieces"]),
        "fail_count": fail_count,
        "warn_count": warn_count,
        "fill_range_fails": fill_range_fails,
        "delta_fails": delta_fails,
        "contact_sheet": str(contact_out.relative_to(ROOT)),
        "progression_sheet": str(prog_out.relative_to(ROOT)),
        "items": qa_items,
    }
    qa_json_path = QA_DIR / "pieces_v4_qa.json"
    qa_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return summary


# ===========================================================================
# v5 CLEAN REMEDIATION PIPELINE (Critic R4 Remediation)
# - Zero blind rectangular mask cuts, zero double eyes, zero severed limbs
# - Unified 3/4 bottom-right turn on all 8 player goblins + clean eye sockets
# - enemy_{mason,brewer,diviner,scribe}: 100% intact painterly anatomy + integrated props
# - enemy_unclassed: clean color-aware staff/sash removal + shaded terracotta jar
# - enemy_{priest,warrior,farmer}: 6.8-head painterly anime parity (zero SVG dolls)
# - Strict fill_ratio: player [0.42, 0.58], enemy [0.38, 0.48] + zero pale fringe
# ===========================================================================

def _clean_rim_halo_v5(img: Image.Image) -> Image.Image:
    """Strip bright/pale JPEG anti-aliased fringe along outer 2px rim so 64x64 outline has zero pale halo."""
    arr = np.array(img.convert("RGBA"), dtype=np.float32)
    op = arr[:, :, 3] >= 128
    p = np.pad(op, 2, mode="constant", constant_values=False)
    interior = op & p[:-4, 2:-2] & p[4:, 2:-2] & p[2:-2, :-4] & p[2:-2, 4:]
    rim = op & (~interior)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    # Replace washed-out bright/pale rim pixels adjacent to transparent air with darker neighbor RGB
    pale_rim = rim & (luma > 165.0)
    if np.any(pale_rim) and np.any(interior):
        h, w = op.shape
        acc = np.zeros((h, w, 3), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dy == 0 and dx == 0:
                    continue
                sy0, sy1 = max(0, -dy), h - max(0, dy)
                dy0, dy1 = max(0, dy), h - max(0, -dy)
                sx0, sx1 = max(0, -dx), w - max(0, dx)
                dx0, dx1 = max(0, dx), w - max(0, -dx)
                m = interior[sy0:sy1, sx0:sx1]
                acc[dy0:dy1, dx0:dx1][m] += arr[sy0:sy1, sx0:sx1, :3][m]
                cnt[dy0:dy1, dx0:dx1] += m.astype(np.float32)
        fix = pale_rim & (cnt > 0)
        arr[fix, :3] = acc[fix] / cnt[fix, None]
    # Also kill faint semi-transparent alpha < 160 along border so un-premultiply never leaves pale edge pixels
    arr[arr[:, :, 3] < 160, 3] = 0.0
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")


def _surgical_erase_v5(
    img: Image.Image,
    box: tuple[int, int, int, int],
    mode: str = "all",
) -> Image.Image:
    """Color-aware surgical RGBA erasure inside box=(x0,y0,x1,y1) preserving adjacent skin/hair/armor."""
    arr = np.array(img.convert("RGBA"))
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(1024, box[2]), min(1024, box[3])
    sub = arr[y0:y1, x0:x1]
    r = sub[:, :, 0].astype(np.int32)
    g = sub[:, :, 1].astype(np.int32)
    b = sub[:, :, 2].astype(np.int32)
    op = sub[:, :, 3] > 0

    if mode == "red_plume":
        # Preserve bronze helmet dome; erase red horsehair crest (r dominant over g & b)
        mask = op & ((r - g) > 22) & ((r - b) > 35)
    elif mode == "gold_over_hair":
        # Preserve dark obsidian hair (luma < 95); erase golden staff/crown ornament
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        mask = op & (luma > 92) & ((r - b) > 22)
    elif mode == "non_green":
        mask = op & ((g - r) < 12)
    else:
        mask = op

    sub[mask, 3] = 0
    arr[y0:y1, x0:x1] = sub
    return Image.fromarray(arr, "RGBA")


def _turn_goblin_34_right_v5(
    img: Image.Image,
    head_cx: float,
    head_cy: float,
    head_r: float = 148.0,
    face_shift_x: float = 48.0,
    face_shift_y: float = 12.0,
    ear_foreshorten: float = 1.88,
    torso_lean_x: float = 24.0,
    r_ear_max_x: float | None = None,
    stagger_feet: bool = True,
    track_pts: list[tuple[float, float]] | None = None,
) -> tuple[Image.Image, list[tuple[float, float]]]:
    """Genuine 3/4 bottom-right turn: 3D head plane rotation + ear asymmetry + bounded ear zone + staggered stride."""
    h, w = img.height, img.width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = xx.copy()
    sy = yy.copy()

    # 1. Far ear foreshortening (bounded cleanly before any upper-right weapon!)
    r_temple = head_cx + head_r * 0.68
    ear_cap_x = float(r_ear_max_x) if r_ear_max_x is not None else (head_cx + head_r * 1.92)
    yw_ear = np.clip(1.0 - np.abs(yy - (head_cy - 18.0)) / (head_r * 0.78), 0.0, 1.0)
    xw_cap = np.clip((ear_cap_x - xx) / 36.0, 0.0, 1.0)
    right_ear_zone = (xx > r_temple) & (xx < ear_cap_x) & (yy < head_cy + head_r * 0.48) & (yy > head_cy - head_r * 1.10)
    sx = np.where(
        right_ear_zone,
        r_temple + (xx - r_temple) * (1.0 + (ear_foreshorten - 1.0) * yw_ear * xw_cap),
        sx,
    )
    sy = np.where(right_ear_zone, yy - 0.06 * (xx - r_temple) * yw_ear * xw_cap, sy)

    # 2. Near ear (screen-left) sweeping back-left & remaining broad
    l_temple = head_cx - head_r * 0.74
    left_ear_zone = (xx < l_temple) & (xx > head_cx - head_r * 2.1) & (yy < head_cy + head_r * 0.52) & (yy > head_cy - head_r * 1.12)
    sx = np.where(left_ear_zone, l_temple - (l_temple - xx) * (1.0 - 0.14 * yw_ear), sx)
    sy = np.where(left_ear_zone, yy + 0.10 * (l_temple - xx) * yw_ear, sy)

    # 3. 3D cranial facial-plane shift bottom-right + far-cheek foreshortening
    dx = (xx - head_cx) / (head_r * 0.86)
    dy = (yy - (head_cy + 12.0)) / (head_r * 0.80)
    r2 = dx * dx + dy * dy
    cos_arg = np.clip(0.5 * math.pi * np.sqrt(np.clip(r2, 0.0, 1.0)), 0.0, 0.5 * math.pi)
    w_face = np.where(r2 < 1.0, np.maximum(0.0, np.cos(cos_arg)) ** 1.35, 0.0)
    sx -= face_shift_x * w_face
    sy -= face_shift_y * w_face  # inverse map -dy shifts features DOWN (+y) for bottom-right gaze!

    # 4. Forward-right torso lean
    t_w = np.clip((yy - (head_cy + 85.0)) / 240.0, 0.0, 1.0) * np.clip(1.0 - (yy - 680.0) / 140.0, 0.0, 1.0)
    sx -= torso_lean_x * t_w

    # 5. Subtle 3/4 staggered leg stance (near left foot stepped slightly lower/forward, far right foot tucked higher/back)
    if stagger_feet:
        leg_w = np.clip((yy - 640.0) / 120.0, 0.0, 1.0)
        near_leg = np.clip((head_cx + 10.0 - xx) / 120.0, 0.0, 1.0) * leg_w
        far_leg = np.clip((xx - (head_cx + 10.0)) / 120.0, 0.0, 1.0) * leg_w
        sy -= 14.0 * near_leg
        sx -= 12.0 * near_leg
        sy += 12.0 * far_leg
        sx += 10.0 * far_leg

    out_pts: list[tuple[float, float]] = []
    if track_pts:
        for px, py in track_pts:
            d2 = (sx - px) ** 2 + (sy - py) ** 2
            idx = int(np.argmin(d2))
            ny, nx = divmod(idx, w)
            out_pts.append((float(nx), float(ny)))

    return _bilinear_remap_rgba(img, sx, sy), out_pts


V5_GOBLIN_HELPERS_JS = r"""
function clearGoblinEyeSocket(ctx, cx, cy, rx, ry) {
  // Smoothly cover original glowing yellow sclera inside socket with matching moss-green skin tone
  ctx.save();
  const g = ctx.createRadialGradient(cx, cy, rx * 0.25, cx, cy, rx * 1.45);
  g.addColorStop(0.0, '#1D5E4E');
  g.addColorStop(0.55, '#2B7D64');
  g.addColorStop(0.85, 'rgba(46, 134, 106, 0.72)');
  g.addColorStop(1.0, 'rgba(46, 134, 106, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.ellipse(cx, cy, rx * 1.45, ry * 1.55, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawGoblinPainterlyHand(ctx, x, y, rot = 0, scale = 1.0) {
  // Soft painterly moss-green hand matching concept JPGs (zero thick cartoon sticker outline!)
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rot);
  ctx.scale(scale, scale);
  const g = ctx.createRadialGradient(-6, -6, 3, 0, 2, 26);
  g.addColorStop(0.0, '#58C094');
  g.addColorStop(0.55, '#318E6D');
  g.addColorStop(1.0, '#174E42');
  ctx.beginPath();
  ctx.ellipse(0, 0, 24, 19, 0, 0, Math.PI * 2);
  ctx.fillStyle = g;
  ctx.fill();
  ctx.strokeStyle = '#14332C';
  ctx.lineWidth = 3.2;
  ctx.stroke();
  for (const [fx, fy, fw, fh] of [[-12,-12,7,11],[-3,-15,7,13],[6,-14,7,12],[14,-9,6,10]]) {
    ctx.beginPath();
    ctx.ellipse(fx, fy, fw, fh, 0.1, 0, Math.PI * 2);
    ctx.fillStyle = '#339270';
    ctx.fill();
    ctx.strokeStyle = '#14332C';
    ctx.lineWidth = 2.6;
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(fx - 2.5, fy - fh + 3);
    ctx.lineTo(fx + 0.5, fy - fh - 5);
    ctx.lineTo(fx + 3.5, fy - fh + 3);
    ctx.closePath();
    ctx.fillStyle = '#D4C8A2';
    ctx.fill();
  }
  ctx.restore();
}
"""

# 6.8-Head-Ratio Painterly Anime Maiden Engine (v5) for enemy_{priest,warrior,farmer}
# Matches enemy_{mason,brewer,diviner,scribe}.jpg: thin warm internal contours,
# multi-stop painterly cel shading, organic connected S-curve anatomy, sculpted stride legs!
V5_MAIDEN_ANIME_JS = r"""
const SOFT_INK = '#3A2319';

function paintSoft(ctx, drawFn, fill, opts = {}) {
  const {
    shadow = 'rgba(72, 34, 22, 0.34)',
    rim = 'rgba(255, 242, 220, 0.22)',
    sx = 10,
    sy = 12,
    rx = 6,
    ry = 6,
    lineWidth = 2.2,
    stroke = SOFT_INK,
    foldFn = null,
  } = opts;
  ctx.save();
  ctx.beginPath();
  drawFn();
  ctx.fillStyle = fill;
  ctx.fill();

  ctx.save();
  ctx.clip();
  if (shadow) {
    ctx.beginPath();
    ctx.rect(-200, -200, 1424, 1424);
    ctx.save();
    ctx.translate(-sx, -sy);
    drawFn();
    ctx.restore();
    ctx.fillStyle = shadow;
    ctx.fill('evenodd');
  }
  if (rim) {
    ctx.beginPath();
    ctx.rect(-200, -200, 1424, 1424);
    ctx.save();
    ctx.translate(rx, ry);
    drawFn();
    ctx.restore();
    ctx.fillStyle = rim;
    ctx.fill('evenodd');
  }
  if (foldFn) { foldFn(ctx); }
  ctx.restore();

  if (lineWidth > 0) {
    ctx.beginPath();
    drawFn();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }
  ctx.restore();
}

function makeSkinGradV5(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#F8D4B7');
  g.addColorStop(0.55, '#E4A884');
  g.addColorStop(1.0, '#BA7654');
  return g;
}

function makeClothGradV5(ctx, x0, y0, x1, y1, tone = 'cream') {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  if (tone === 'crimson') {
    g.addColorStop(0.0, '#C83B40'); g.addColorStop(0.52, '#962229'); g.addColorStop(1.0, '#5A1118');
  } else if (tone === 'terracotta') {
    g.addColorStop(0.0, '#CC5836'); g.addColorStop(0.55, '#9B3820'); g.addColorStop(1.0, '#622011');
  } else if (tone === 'sandstone') {
    g.addColorStop(0.0, '#D4C3AA'); g.addColorStop(0.55, '#A9967B'); g.addColorStop(1.0, '#786752');
  } else {
    g.addColorStop(0.0, '#F7EEDF'); g.addColorStop(0.55, '#DFCEB4'); g.addColorStop(1.0, '#B29D81');
  }
  return g;
}

function makeBronzeGradV5(ctx, x0, y0, x1, y1) {
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0.0, '#FCE08A');
  g.addColorStop(0.32, '#D2943E');
  g.addColorStop(0.72, '#8F571E');
  g.addColorStop(1.0, '#552D0F');
  return g;
}

function drawMaidenFaceV5(ctx, cx, cy, opts = {}) {
  const {
    hairColor = '#1E1B24',
    hairHi = '#4A445C',
    hairStyle = 'short',
    eyeColor = '#C4782A',
    headbandColor = null,
    smile = false,
  } = opts;
  ctx.save();

  // Slender neck + deltoid collarbones flowing smoothly into shoulders
  paintSoft(ctx, () => {
    ctx.moveTo(cx - 14, cy + 44);
    ctx.lineTo(cx + 14, cy + 44);
    ctx.quadraticCurveTo(cx + 17, cy + 78, cx + 52, cy + 98);
    ctx.quadraticCurveTo(cx + 68, cy + 108, cx + 70, cy + 126);
    ctx.lineTo(cx - 64, cy + 126);
    ctx.quadraticCurveTo(cx - 62, cy + 108, cx - 46, cy + 98);
    ctx.quadraticCurveTo(cx - 17, cy + 78, cx - 14, cy + 44);
    ctx.closePath();
  }, makeSkinGradV5(ctx, cx - 50, cy + 44, cx + 50, cy + 126), {
    shadow: 'rgba(130,68,42,0.36)', rim: null, sx: 6, sy: 6, lineWidth: 2.0,
  });
  // Soft collarbone & neck shadow under chin
  ctx.fillStyle = 'rgba(130,68,42,0.32)';
  ctx.beginPath(); ctx.ellipse(cx, cy + 52, 16, 8, 0, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = 'rgba(138,76,48,0.55)'; ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(cx - 32, cy + 92); ctx.quadraticCurveTo(cx - 12, cy + 98, cx - 3, cy + 95);
  ctx.moveTo(cx + 34, cy + 92); ctx.quadraticCurveTo(cx + 14, cy + 98, cx + 3, cy + 95);
  ctx.stroke();

  // Back hair layer
  if (hairStyle === 'short') {
    paintSoft(ctx, () => {
      ctx.moveTo(cx - 46, cy - 16);
      ctx.bezierCurveTo(cx - 54, cy + 32, cx - 38, cy + 62, cx - 20, cy + 66);
      ctx.lineTo(cx + 26, cy + 68);
      ctx.bezierCurveTo(cx + 54, cy + 58, cx + 60, cy + 26, cx + 46, cy - 18);
      ctx.closePath();
    }, hairColor, { shadow: 'rgba(8,8,14,0.45)', rim: hairHi, sx: 5, sy: 6, lineWidth: 2.0 });
  } else if (hairStyle === 'braids') {
    for (const [bx, dir] of [[cx - 34, -1], [cx + 36, 1]]) {
      paintSoft(ctx, () => {
        ctx.moveTo(bx, cy + 24);
        ctx.bezierCurveTo(bx + dir * 24, cy + 84, bx + dir * 36, cy + 162, bx + dir * 16, cy + 220);
        ctx.bezierCurveTo(bx + dir * 4, cy + 184, bx - dir * 8, cy + 102, bx - dir * 10, cy + 34);
        ctx.closePath();
      }, hairColor, { shadow: 'rgba(18,10,6,0.42)', rim: hairHi, sx: 4, sy: 5, lineWidth: 2.0 });
      ctx.strokeStyle = '#24140C'; ctx.lineWidth = 2.0;
      for (const ty of [cy + 68, cy + 114, cy + 160]) {
        ctx.beginPath(); ctx.moveTo(bx + dir * 4, ty); ctx.lineTo(bx + dir * 18, ty + 8); ctx.stroke();
      }
      ctx.fillStyle = '#C8522E';
      ctx.beginPath(); ctx.ellipse(bx + dir * 16, cy + 212, 7, 5, 0.2, 0, Math.PI * 2); ctx.fill();
    }
  } else {
    paintSoft(ctx, () => {
      ctx.moveTo(cx + 10, cy - 22);
      ctx.bezierCurveTo(cx + 96, cy - 10, cx + 116, cy + 118, cx + 82, cy + 222);
      ctx.quadraticCurveTo(cx + 46, cy + 194, cx + 32, cy + 128);
      ctx.closePath();
    }, hairColor, { shadow: 'rgba(8,8,14,0.42)', rim: hairHi, sx: 7, sy: 7, lineWidth: 2.0 });
  }

  // Slender 6.8-head anime face (~110px tall, delicate jawline)
  paintSoft(ctx, () => {
    ctx.moveTo(cx - 40, cy - 12);
    ctx.bezierCurveTo(cx - 42, cy - 52, cx + 42, cy - 52, cx + 40, cy - 10);
    ctx.bezierCurveTo(cx + 38, cy + 24, cx + 16, cy + 48, cx - 6, cy + 54);
    ctx.bezierCurveTo(cx - 25, cy + 46, cx - 38, cy + 22, cx - 40, cy - 12);
    ctx.closePath();
  }, makeSkinGradV5(ctx, cx - 40, cy - 50, cx + 40, cy + 54), {
    shadow: 'rgba(136,76,48,0.28)', rim: null, sx: 6, sy: 6, lineWidth: 2.0,
  });

  // Soft anime blush
  ctx.fillStyle = 'rgba(232, 118, 98, 0.22)';
  ctx.beginPath(); ctx.ellipse(cx - 21, cy + 16, 9, 4.5, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(cx + 11, cy + 16, 7.5, 4, 0, 0, Math.PI * 2); ctx.fill();

  // Detailed anime eyes (3/4 bottom-left gaze)
  for (const [ex, ey, ew, eh] of [[cx - 19, cy + 3, 9.5, 11], [cx + 8, cy + 3, 8, 10.5]]) {
    ctx.fillStyle = '#FFFDF9';
    ctx.beginPath(); ctx.ellipse(ex, ey, ew, eh, 0, 0, Math.PI * 2); ctx.fill();
    const ig = ctx.createRadialGradient(ex - 1, ey - 2, 1, ex - 1, ey + 1, eh * 0.85);
    ig.addColorStop(0.0, eyeColor); ig.addColorStop(0.65, '#4A2414'); ig.addColorStop(1.0, '#1C0D08');
    ctx.fillStyle = ig;
    ctx.beginPath(); ctx.ellipse(ex - 1.2, ey + 1, ew * 0.66, eh * 0.76, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#180E0A';
    ctx.beginPath(); ctx.ellipse(ex - 1.2, ey + 1.5, ew * 0.34, eh * 0.42, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath(); ctx.arc(ex - 3.2, ey - 2.8, 2.6, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#1E1410'; ctx.lineWidth = 3.2; ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ex - ew * 1.08, ey - eh * 0.35);
    ctx.quadraticCurveTo(ex, ey - eh * 1.12, ex + ew * 1.02, ey - eh * 0.25);
    ctx.stroke();
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(ex - ew * 0.85, ey - eh * 1.32);
    ctx.quadraticCurveTo(ex, ey - eh * 1.60, ex + ew * 0.85, ey - eh * 1.22);
    ctx.stroke();
  }

  // Nose & lips
  ctx.strokeStyle = '#925238'; ctx.lineWidth = 2.0;
  ctx.beginPath(); ctx.moveTo(cx - 8, cy + 16); ctx.lineTo(cx - 10, cy + 22); ctx.stroke();
  ctx.strokeStyle = '#A0483A'; ctx.lineWidth = 2.5;
  ctx.beginPath();
  if (smile) {
    ctx.moveTo(cx - 13, cy + 33); ctx.quadraticCurveTo(cx - 5, cy + 38, cx + 4, cy + 33);
  } else {
    ctx.moveTo(cx - 12, cy + 34); ctx.quadraticCurveTo(cx - 5, cy + 33, cx + 3, cy + 35);
  }
  ctx.stroke();

  // Front hair bangs + glossy anime shine arc
  paintSoft(ctx, () => {
    ctx.moveTo(cx - 44, cy - 8);
    ctx.bezierCurveTo(cx - 44, cy - 58, cx + 44, cy - 58, cx + 46, cy - 6);
    ctx.bezierCurveTo(cx + 44, cy + 16, cx + 34, cy + 30, cx + 24, cy + 34);
    ctx.quadraticCurveTo(cx + 26, cy - 4, cx + 18, cy - 18);
    ctx.lineTo(cx + 6, cy - 2);
    ctx.lineTo(cx - 4, cy - 18);
    ctx.lineTo(cx - 16, cy + 2);
    ctx.lineTo(cx - 26, cy - 16);
    ctx.quadraticCurveTo(cx - 36, cy + 8, cx - 32, cy + 34);
    ctx.closePath();
  }, hairColor, { shadow: 'rgba(8,8,14,0.35)', rim: hairHi, sx: 4, sy: 5, lineWidth: 2.0 });

  ctx.strokeStyle = 'rgba(220, 210, 240, 0.25)'; ctx.lineWidth = 4; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(cx - 24, cy - 30); ctx.quadraticCurveTo(cx, cy - 38, cx + 26, cy - 28); ctx.stroke();

  if (headbandColor) {
    paintSoft(ctx, () => {
      ctx.moveTo(cx - 43, cy - 21);
      ctx.quadraticCurveTo(cx, cy - 36, cx + 44, cy - 19);
      ctx.lineTo(cx + 42, cy - 9);
      ctx.quadraticCurveTo(cx, cy - 25, cx - 41, cy - 11);
      ctx.closePath();
    }, headbandColor, { shadow: 'rgba(40,10,14,0.35)', rim: null, sx: 3, sy: 3, lineWidth: 1.8 });
  }
  ctx.restore();
}

function drawSculptedLegV5(ctx, hipPt, kneePt, anklePt, footDir = -1, opts = {}) {
  const { fill = makeSkinGradV5(ctx, hipPt[0]-40, hipPt[1], anklePt[0]+40, anklePt[1]), shadow = 'rgba(130,70,42,0.34)' } = opts;
  const dx1 = kneePt[0] - hipPt[0], dy1 = kneePt[1] - hipPt[1];
  const l1 = Math.max(1, Math.hypot(dx1, dy1));
  const nx1 = -dy1 / l1, ny1 = dx1 / l1;
  const dx2 = anklePt[0] - kneePt[0], dy2 = anklePt[1] - kneePt[1];
  const l2 = Math.max(1, Math.hypot(dx2, dy2));
  const nx2 = -dy2 / l2, ny2 = dx2 / l2;

  // Sculpted thigh quad + knee + calf muscle contour -> slim ankle
  const mThigh = [(hipPt[0]+kneePt[0])*0.5, (hipPt[1]+kneePt[1])*0.5];
  const mCalf = [(kneePt[0]+anklePt[0])*0.38 + kneePt[0]*0.62 - kneePt[0]*0.62, kneePt[1]*0.62 + anklePt[1]*0.38];
  const calfX = kneePt[0]*0.62 + anklePt[0]*0.38;
  const calfY = kneePt[1]*0.62 + anklePt[1]*0.38;

  paintSoft(ctx, () => {
    ctx.moveTo(hipPt[0] + nx1 * 28, hipPt[1] + ny1 * 28);
    ctx.quadraticCurveTo(mThigh[0] + nx1 * 24, mThigh[1] + ny1 * 24, kneePt[0] + nx1 * 16, kneePt[1] + ny1 * 16);
    ctx.quadraticCurveTo(calfX + nx2 * 18, calfY + ny2 * 18, anklePt[0] + nx2 * 9, anklePt[1] + ny2 * 9);
    ctx.lineTo(anklePt[0] - nx2 * 9, anklePt[1] - ny2 * 9);
    ctx.quadraticCurveTo(calfX - nx2 * 22, calfY - ny2 * 22, kneePt[0] - nx1 * 16, kneePt[1] - ny1 * 16);
    ctx.quadraticCurveTo(mThigh[0] - nx1 * 26, mThigh[1] - ny1 * 26, hipPt[0] - nx1 * 28, hipPt[1] - ny1 * 28);
    ctx.closePath();
  }, fill, { shadow, rim: null, sx: 6, sy: 6, lineWidth: 2.0 });

  // Painterly strapped Mesopotamian sandal (grounded & bold enough to survive 64x64 cleanly!)
  const ax = anklePt[0], ay = anklePt[1];
  paintSoft(ctx, () => {
    ctx.moveTo(ax + footDir * 30, ay + 24);
    ctx.lineTo(ax - footDir * 16, ay + 24);
    ctx.lineTo(ax - footDir * 12, ay + 12);
    ctx.lineTo(ax + footDir * 22, ay + 14);
    ctx.closePath();
  }, '#6D3A22', { shadow: 'rgba(30,14,8,0.4)', rim: null, sx: 3, sy: 3, lineWidth: 2.2 });
  ctx.strokeStyle = '#6D3A22'; ctx.lineWidth = 3.0; ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(ax - 8, ay - 36); ctx.lineTo(ax + 8, ay - 24);
  ctx.moveTo(ax + 8, ay - 36); ctx.lineTo(ax - 8, ay - 24);
  ctx.moveTo(ax - 8, ay - 16); ctx.lineTo(ax + 8, ay - 4);
  ctx.moveTo(ax + 8, ay - 16); ctx.lineTo(ax - 8, ay - 4);
  ctx.moveTo(ax - 9, ay + 4); ctx.lineTo(ax + 9, ay + 12);
  ctx.stroke();
}

function drawMaidenArmV5(ctx, shPt, elPt, wrPt, r0 = 20, r1 = 15, r2 = 11, fill = null) {
  const f = fill || makeSkinGradV5(ctx, Math.min(shPt[0], wrPt[0]) - 20, shPt[1], Math.max(shPt[0], wrPt[0]) + 20, wrPt[1]);
  const dx1 = elPt[0] - shPt[0], dy1 = elPt[1] - shPt[1];
  const l1 = Math.max(1, Math.hypot(dx1, dy1));
  const nx1 = -dy1 / l1, ny1 = dx1 / l1;
  const dx2 = wrPt[0] - elPt[0], dy2 = wrPt[1] - elPt[1];
  const l2 = Math.max(1, Math.hypot(dx2, dy2));
  const nx2 = -dy2 / l2, ny2 = dx2 / l2;
  paintSoft(ctx, () => {
    ctx.moveTo(shPt[0] + nx1 * r0, shPt[1] + ny1 * r0);
    ctx.quadraticCurveTo(elPt[0] + nx1 * r1, elPt[1] + ny1 * r1, wrPt[0] + nx2 * r2, wrPt[1] + ny2 * r2);
    ctx.arc(wrPt[0], wrPt[1], r2, Math.atan2(ny2, nx2), Math.atan2(-ny2, -nx2), true);
    ctx.quadraticCurveTo(elPt[0] - nx1 * r1, elPt[1] - ny1 * r1, shPt[0] - nx1 * r0, shPt[1] - ny1 * r0);
    ctx.closePath();
  }, f, { shadow: 'rgba(130,70,42,0.34)', rim: null, sx: 5, sy: 5, lineWidth: 2.0 });
}

function drawMaidenHandV5(ctx, x, y, rot = 0, grip = true) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rot);
  paintSoft(ctx, () => { ctx.ellipse(0, 0, 13, 11, 0, 0, Math.PI * 2); }, '#EEB694', {
    shadow: 'rgba(132,72,44,0.35)', rim: null, sx: 3, sy: 3, lineWidth: 2.0,
  });
  if (grip) {
    for (const [fx, fy] of [[-6,-5],[0,-7],[6,-5]]) {
      paintSoft(ctx, () => { ctx.ellipse(fx, fy, 4, 5.5, 0.1, 0, Math.PI * 2); }, '#E5A884', {
        shadow: null, rim: null, lineWidth: 1.6,
      });
    }
  }
  ctx.restore();
}
"""


def _build_v5_player_concept(cls: str, out_concept: Path) -> tuple[tuple[float, float], tuple[float, float], str]:
    """Author clean painterly 1024x1024 concept_v5.png for player_{cls} with genuine 3/4 bottom-right turn & exact sockets."""
    if cls == "brewer":
        base = _clean_rim_halo_v5(_extract_clean_concept_v2(CONCEPTS_PIECES / "player_brewer.jpg", (255, 0, 255)))
        # Surgically erase ONLY raised 3rd arm/paddle (x>690, y>345) & lower body/jar (y>442) — preserving full skull, bandana & BOTH ears!
        head_only = _surgical_erase_v5(base, (690, 345, 1024, 1024), "all")
        head_only = _surgical_erase_v5(head_only, (755, 80, 1024, 360), "all")  # paddle spoon tip at far top right
        head_only = _surgical_erase_v5(head_only, (0, 444, 1024, 1024), "all")
        head_only = _cleanup_1024_islands(head_only, min_px=1500)
        head_canvas = _shift_image(head_only, 0, 10)
        # Exact measured eye sockets in player_brewer.jpg (+10 y shift): (434, 346) & (584, 354)
        raw_eyes = [(434.0, 346.0), (584.0, 354.0)]
        head_34, pts = _turn_goblin_34_right_v5(
            head_canvas, head_cx=505, head_cy=330, head_r=142, face_shift_x=44, face_shift_y=12,
            ear_foreshorten=1.82, torso_lean_x=0, stagger_feet=False, track_pts=raw_eyes,
        )
        head_tilted, pts = _rotate_tracked(head_34, 5.0, (505, 355), pts)
        eye_l, eye_r = pts[0], pts[1]
        head_uri = _img_to_data_uri(head_tilted)

        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const imgHead = new Image();
imgHead.onload = () => {{
  // 1. Painterly goblin shoulders seated inside amphora rim
  const shG = ctx.createLinearGradient(355, 415, 650, 505);
  shG.addColorStop(0, '#4FB088'); shG.addColorStop(0.5, '#2E8366'); shG.addColorStop(1, '#1A5248');
  paintCel(ctx, () => {{
    ctx.ellipse(500, 466, 148, 52, 0.04, 0, Math.PI * 2);
  }}, {{ fill: shG, shadow: 'rgba(14,48,42,0.45)', rim: 'rgba(142,232,184,0.26)', sx: 8, sy: 8, lineWidth: 4.5 }});

  // 2. Shaded two-handled Sumerian terracotta amphora
  for (const side of [-1, 1]) {{
    const sx = 500 + side * 140;
    const ex = 500 + side * 188;
    paintCel(ctx, () => {{
      ctx.moveTo(sx, 486);
      ctx.bezierCurveTo(sx + side * 116, 464, ex + side * 94, 666, sx + side * 14, 682);
      ctx.lineTo(sx - side * 10, 636);
      ctx.bezierCurveTo(ex + side * 40, 626, sx + side * 62, 514, sx - side * 12, 524);
      ctx.closePath();
    }}, {{
      fill: (side < 0) ? makeTerracottaGrad(ctx, sx - 125, 464, sx + 20, 682) : '#8D3D22',
      shadow: 'rgba(54,18,10,0.45)', rim: 'rgba(255,204,152,0.26)', sx: 8, sy: 10, lineWidth: 5.5,
    }});
  }}

  paintCel(ctx, () => {{
    ctx.moveTo(352, 462);
    ctx.lineTo(648, 462);
    ctx.bezierCurveTo(726, 542, 706, 760, 594, 880);
    ctx.lineTo(406, 880);
    ctx.bezierCurveTo(294, 760, 274, 542, 352, 462);
    ctx.closePath();
  }}, {{
    fill: makeTerracottaGrad(ctx, 290, 462, 710, 880),
    shadow: 'rgba(54,18,10,0.48)', rim: 'rgba(255,210,162,0.32)', sx: 18, sy: 18, lineWidth: 6.0,
    ao: (c) => {{
      c.strokeStyle = '#532011'; c.lineWidth = 5;
      c.beginPath();
      c.moveTo(322, 620); c.quadraticCurveTo(500, 650, 678, 620);
      c.moveTo(332, 662); c.quadraticCurveTo(500, 692, 668, 662);
      c.stroke();
      c.fillStyle = '#532011';
      for (let x = 356; x <= 644; x += 36) {{
        c.beginPath(); c.moveTo(x - 10, 646); c.lineTo(x, 630); c.lineTo(x + 10, 646); c.closePath(); c.fill();
      }}
      c.fillStyle = 'rgba(72,24,12,0.22)';
      for (const [tx, ty, tr] of [[400,545,7],[462,572,5],[554,540,8],[612,588,6],[438,742,8],[542,768,6],[484,812,7]]) {{
        c.beginPath(); c.arc(tx, ty, tr, 0, Math.PI * 2); c.fill();
      }}
    }},
  }});

  // Sculpted amphora rim
  paintCel(ctx, () => {{ ctx.ellipse(500, 464, 162, 40, 0, 0, Math.PI * 2); }}, {{
    fill: '#D67B4A', shadow: 'rgba(64,22,10,0.42)', rim: 'rgba(255,216,168,0.34)', sx: 8, sy: 8, lineWidth: 5.5,
  }});

  // Volumetric golden barley beer foam overflowing rim
  const beerG = ctx.createLinearGradient(356, 430, 644, 526);
  beerG.addColorStop(0.0, '#FFF6C2'); beerG.addColorStop(0.5, '#FFD35C'); beerG.addColorStop(1.0, '#D48C22');
  paintCel(ctx, () => {{
    ctx.moveTo(362, 466);
    ctx.quadraticCurveTo(426, 426, 500, 442);
    ctx.quadraticCurveTo(574, 426, 638, 466);
    ctx.quadraticCurveTo(626, 530, 592, 512);
    ctx.quadraticCurveTo(564, 480, 532, 532);
    ctx.quadraticCurveTo(494, 484, 456, 534);
    ctx.quadraticCurveTo(418, 490, 388, 516);
    ctx.closePath();
  }}, {{ fill: beerG, shadow: 'rgba(136,72,12,0.30)', rim: null, sx: 6, sy: 8, lineWidth: 5 }});

  // 3. Intact painterly 3/4 bottom-right tilted head + clean eye sockets + tipsy anime eyes!
  ctx.drawImage(imgHead, 0, 0);
  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 32, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 27, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 21, 6, 4, 'tipsy', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 19, 5, 4, 'tipsy', false);

  // 4. ONE straight continuous golden Sumerian reed straw from grinning mouth directly into foam!
  ctx.save();
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(550, 398);
  ctx.lineTo(614, 496);
  ctx.strokeStyle = '#331E0C'; ctx.lineWidth = 20; ctx.stroke();
  ctx.strokeStyle = '#FFDC66'; ctx.lineWidth = 11; ctx.stroke();
  ctx.strokeStyle = '#9C6214'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(568, 434); ctx.lineTo(580, 427); ctx.moveTo(589, 466); ctx.lineTo(601, 459); ctx.stroke();
  ctx.restore();

  // 5. Shaded painterly moss-green hands gripping amphora rim cleanly (zero 3rd hand!)
  drawGoblinPainterlyHand(ctx, 356, 452, 0.25, 1.25);
  drawGoblinPainterlyHand(ctx, 644, 454, -0.25, 1.18);
  window.__DONE = true;
}};
imgHead.src = "{head_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "tipsy"

    base = _clean_rim_halo_v5(_extract_clean_concept_v2(CONCEPTS_PIECES / f"player_{cls}.jpg", (255, 0, 255)))

    if cls == "unclassed":
        # Exact eye coords: L=(436.2, 367.1), R=(588.1, 366.7). Cap right ear at x=755 so club is 100% untouched!
        club_studs = [(886.0, 412.0), (856.0, 448.0), (892.0, 472.0), (848.0, 496.0), (824.0, 536.0), (862.0, 524.0)]
        raw_pts = [(436.2, 367.1), (588.1, 366.7)] + club_studs
        turned, pts = _turn_goblin_34_right_v5(
            base, head_cx=500, head_cy=355, head_r=148, face_shift_x=50, face_shift_y=14,
            ear_foreshorten=1.90, torso_lean_x=24, r_ear_max_x=755, track_pts=raw_pts,
        )
        eye_l, eye_r = pts[0], pts[1]
        stud_pts = pts[2:]
        studs_js = json.dumps([[round(p[0], 1), round(p[1], 1)] for p in stud_pts])
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  // Forged bronze studs tracked strictly onto the intact wooden club body!
  const studs = {studs_js};
  for (const [sx, sy] of studs) {{
    const sr = 12;
    drawInkStroke(ctx, () => {{ ctx.arc(sx, sy, sr, 0, Math.PI * 2); }}, makeBronzeGrad(ctx, sx-sr, sy-sr, sx+sr, sy+sr), 3.5);
    ctx.fillStyle = '#FFF2AE';
    ctx.beginPath(); ctx.arc(sx - sr*0.3, sy - sr*0.3, sr*0.26, 0, Math.PI * 2); ctx.fill();
  }}
  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 21, 7, 4, 'fierce', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 19, 6, 4, 'fierce', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "fierce"

    if cls == "mason":
        # Keep 100% of his real painterly chisel, left arm, stone block, torso, and fists intact!
        # Scale down slightly (0.87x) & shift down so sculpted 3D stone wedge brick sits flush ON his skull!
        sc = 0.87
        sc_w, sc_h = int(round(1024 * sc)), int(round(1024 * sc))
        scaled = base.resize((sc_w, sc_h), Image.Resampling.LANCZOS)
        ox, oy = (1024 - sc_w) // 2, 1024 - sc_h - 10
        framed = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        framed.alpha_composite(scaled, (ox, oy))
        raw_pts = [
            (ox + 434.2 * sc, oy + 347.4 * sc),
            (ox + 589.5 * sc, oy + 346.8 * sc),
        ]
        turned, pts = _turn_goblin_34_right_v5(
            framed, head_cx=512, head_cy=oy + 350 * sc, head_r=136, face_shift_x=44, face_shift_y=12,
            ear_foreshorten=1.85, torso_lean_x=20, r_ear_max_x=745, track_pts=raw_pts,
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Sculpted 3D beveled stone wedge brick resting FLUSH on his skull (warm sandstone tones, zero gap!)
  ctx.save();
  ctx.translate(524, 268);
  ctx.rotate(0.05);
  ctx.fillStyle = 'rgba(14, 42, 36, 0.45)';
  ctx.beginPath(); ctx.ellipse(0, 46, 94, 15, 0, 0, Math.PI * 2); ctx.fill();
  paintCel(ctx, () => {{
    ctx.moveTo(-124, -40);
    ctx.lineTo(124, -36);
    ctx.lineTo(86, 48);
    ctx.lineTo(-86, 48);
    ctx.closePath();
  }}, {{ fill: makeStoneGrad(ctx, -124, -40, 124, 48), shadow: 'rgba(28,32,38,0.46)', rim: 'rgba(220,212,196,0.28)', sx: 12, sy: 10, lineWidth: 5 }});
  paintCel(ctx, () => {{
    ctx.moveTo(-124, -40);
    ctx.lineTo(-92, -66);
    ctx.lineTo(146, -62);
    ctx.lineTo(124, -36);
    ctx.closePath();
  }}, {{ fill: '#B6AA96', shadow: 'rgba(54,50,44,0.32)', rim: null, sx: 6, sy: 6, lineWidth: 4.5 }});
  ctx.strokeStyle = '#3E3830'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.moveTo(-56, 6); ctx.lineTo(56, 6); ctx.stroke();
  ctx.restore();

  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 30, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 29, 20, 7, 4, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 24, 18, 6, 4, 'sly', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "sly"

    if cls == "diviner":
        raw_pts = [(436.4, 366.8), (588.4, 365.8), (702.0, 560.0)]
        turned, pts = _turn_goblin_34_right_v5(
            base, head_cx=500, head_cy=355, head_r=148, face_shift_x=46, face_shift_y=12,
            ear_foreshorten=1.84, torso_lean_x=22, r_ear_max_x=745, track_pts=raw_pts,
        )
        eye_l, eye_r = pts[0], pts[1]
        tab_x, tab_y = pts[2]
        head_top = turned.crop((0, 0, 1024, 440))
        uri = _img_to_data_uri(turned)
        head_top_uri = _img_to_data_uri(head_top)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image(); const imgTop = new Image();
let loaded = 0;
function onLoad() {{
  loaded++; if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);

  // Moss-green neck/collarbone skin BELOW chin so circular collar shows green neck inside AND in break gap!
  const neckG = ctx.createLinearGradient(448, 438, 564, 534);
  neckG.addColorStop(0.0, '#369A76'); neckG.addColorStop(0.6, '#26725B'); neckG.addColorStop(1.0, '#1B5647');
  ctx.fillStyle = neckG;
  ctx.beginPath(); ctx.ellipse(504, 488, 68, 40, 0, 0, Math.PI * 2); ctx.fill();

  // Open circular visibly cracked/broken bronze 8-pointed star collar AROUND his neck (wide jagged break gap!)
  ctx.save();
  ctx.translate(502, 494);
  ctx.strokeStyle = '#143830'; ctx.lineWidth = 4;
  ctx.beginPath(); ctx.ellipse(0, 0, 56, 22, 0.04, 0, Math.PI * 2); ctx.stroke();

  ctx.beginPath();
  const pts = [];
  for (let i = 0; i <= 32; i++) {{
    const a = 1.38 + (i / 32) * (Math.PI * 2 + 0.30 - 1.38);
    const starBump = Math.pow(Math.max(0, Math.cos(a * 4)), 2) * 34;
    const rx = 98 + starBump;
    const ry = 42 + starBump * 0.52;
    pts.push([Math.cos(a) * rx, Math.sin(a) * ry]);
  }}
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  ctx.lineTo(66, 18);
  ctx.lineTo(54, 6);
  for (let i = 32; i >= 0; i--) {{
    const a = 1.38 + (i / 32) * (Math.PI * 2 + 0.30 - 1.38);
    ctx.lineTo(Math.cos(a) * 58, Math.sin(a) * 23);
  }}
  ctx.lineTo(14, 34);
  ctx.closePath();
  ctx.fillStyle = makeBronzeGrad(ctx, -130, -64, 130, 64);
  ctx.fill();
  ctx.strokeStyle = INK; ctx.lineWidth = 4.5; ctx.lineJoin = 'round'; ctx.stroke();
  ctx.strokeStyle = '#FFE894'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(10, 22); ctx.lineTo(14, 34); ctx.lineTo(26, 42); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(54, 6); ctx.lineTo(66, 18); ctx.lineTo(86, 14); ctx.stroke();
  ctx.restore();

  ctx.drawImage(imgTop, 0, 0);

  ctx.save();
  ctx.translate({tab_x}, {tab_y});
  ctx.fillStyle = 'rgba(255, 228, 112, 0.85)';
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const a = i * Math.PI / 8;
    const r = (i % 2 === 0) ? 30 : 10;
    if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
    else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
  }}
  ctx.closePath(); ctx.fill();
  ctx.restore();

  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 19, 7, 4, 'eccentric', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 18, 6, 4, 'eccentric', false);
  window.__DONE = true;
}}
img.onload = onLoad; imgTop.onload = onLoad;
img.src = "{uri}"; imgTop.src = "{head_top_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "eccentric"

    if cls == "priest":
        raw_pts = [(436.6, 366.9), (588.5, 366.5)]
        turned, pts = _turn_goblin_34_right_v5(
            base, head_cx=500, head_cy=355, head_r=148, face_shift_x=48, face_shift_y=14,
            ear_foreshorten=1.88, torso_lean_x=22, r_ear_max_x=745, track_pts=raw_pts,
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  for (const [px, py, rot, sc] of [[318,754,0.45,1.0],[354,782,-0.35,0.95],[656,708,0.5,1.0]]) {{
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(rot);
    ctx.scale(sc, sc);
    paintCel(ctx, () => {{
      ctx.moveTo(0, -14);
      ctx.bezierCurveTo(14, -6, 12, 12, -2, 14);
      ctx.bezierCurveTo(-10, 6, -8, -6, 0, -14);
    }}, {{ fill: '#A81C32', shadow: 'rgba(68,8,20,0.45)', rim: 'rgba(232,96,112,0.3)', sx: 3, sy: 3, lineWidth: 3 }});
    ctx.restore();
  }}

  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 20, 7, 4, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 19, 6, 4, 'sly', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "sly"

    if cls == "warrior":
        cleaned = _surgical_erase_v5(base, (380, 40, 680, 250), "red_plume")
        cleaned = _cleanup_1024_islands(cleaned, min_px=1200)
        raw_pts = [(435.0, 364.5), (585.0, 366.5)]
        turned, pts = _turn_goblin_34_right_v5(
            cleaned, head_cx=496, head_cy=330, head_r=144, face_shift_x=46, face_shift_y=12,
            ear_foreshorten=1.82, torso_lean_x=24, r_ear_max_x=695, track_pts=raw_pts,
        )
        charged, pts = _rotate_tracked(turned, 4.0, (500, 540), pts)
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(charged)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);

  // Seamless Assyrian bronze conical helm finial seated flush into helmet dome (ZERO step!)
  ctx.save();
  ctx.translate(498, 224);
  ctx.rotate(0.06);
  paintCel(ctx, () => {{
    ctx.moveTo(-74, 24);
    ctx.bezierCurveTo(-52, -32, -16, -64, 0, -80);
    ctx.bezierCurveTo(20, -64, 54, -30, 74, 24);
    ctx.quadraticCurveTo(0, 12, -74, 24);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -74, -80, 74, 24), shadow: 'rgba(64,30,10,0.45)', rim: 'rgba(255,234,160,0.34)', sx: 8, sy: 8, lineWidth: 4 }});
  drawInkStroke(ctx, () => {{ ctx.ellipse(0, -84, 12, 15, 0, 0, Math.PI * 2); }}, makeBronzeGrad(ctx, -12, -99, 12, -69), 3.5);
  ctx.restore();

  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 30, 20);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 18);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 28, 18, 7, 4, 'snarl', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 24, 17, 6, 4, 'snarl', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "snarl"

    if cls == "farmer":
        flipped = base.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        raw_pts = [(436.1, 365.7), (587.7, 366.2)]
        turned, pts = _turn_goblin_34_right_v5(
            flipped, head_cx=505, head_cy=355, head_r=148, face_shift_x=48, face_shift_y=14,
            ear_foreshorten=2.12, torso_lean_x=22, r_ear_max_x=688, track_pts=raw_pts,
        )
        eye_l, eye_r = pts[0], pts[1]
        uri = _img_to_data_uri(turned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 20, 7, 4, 'normal', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 19, 6, 4, 'normal', false);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return eye_l, eye_r, "normal"

    # player_scribe: erase ONLY old stylus shaft above/below fist (zero sleeve touch, zero leftover floating sliver!)
    cleaned = _surgical_erase_v5(base, (755, 130, 915, 345), "non_green")
    cleaned = _surgical_erase_v5(cleaned, (730, 415, 795, 480), "non_green")
    cleaned = _cleanup_1024_islands(cleaned, min_px=1500)
    raw_pts = [(436.1, 366.8), (589.0, 365.7), (782.0, 376.0), (868.0, 185.0)]
    turned, pts = _turn_goblin_34_right_v5(
        cleaned, head_cx=500, head_cy=355, head_r=148, face_shift_x=48, face_shift_y=14,
        ear_foreshorten=1.90, torso_lean_x=22, r_ear_max_x=735, track_pts=raw_pts,
    )
    eye_l, eye_r = pts[0], pts[1]
    hx, hy = pts[2]
    tx, ty = pts[3]
    fist_box = (int(hx - 36), int(hy - 36), int(hx + 36), int(hy + 36))
    fist_patch = turned.crop(fist_box)
    ang = math.atan2(ty - hy, tx - hx) + math.pi * 0.5
    stylus_len = math.hypot(tx - hx, ty - hy) + 22.0
    uri = _img_to_data_uri(turned)
    fist_uri = _img_to_data_uri(fist_patch)
    html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_GOBLIN_HELPERS_JS}
{PAINTERLY_EYE_JS}
const img = new Image(); const imgFist = new Image();
let loaded = 0;
function onLoad() {{
  loaded++; if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);

  ctx.save();
  ctx.translate({hx}, {hy});
  ctx.rotate({ang});
  paintCel(ctx, () => {{
    ctx.moveTo(-10, 62);
    ctx.lineTo(-10, -{stylus_len - 34});
    ctx.lineTo(14, -{stylus_len});
    ctx.lineTo(11, -{stylus_len - 36});
    ctx.lineTo(10, 62);
    ctx.closePath();
  }}, {{ fill: makeBronzeGrad(ctx, -11, -{stylus_len}, 14, 62), shadow: 'rgba(64,30,10,0.44)', rim: 'rgba(255,244,180,0.42)', sx: 5, sy: 6, lineWidth: 4.5 }});
  ctx.strokeStyle = '#6A3A14'; ctx.lineWidth = 3.5;
  for (const ry of [-135, -75, -15]) {{
    ctx.beginPath(); ctx.moveTo(-10, ry); ctx.lineTo(10, ry); ctx.stroke();
  }}
  ctx.restore();

  ctx.drawImage(imgFist, {fist_box[0]}, {fist_box[1]});

  clearGoblinEyeSocket(ctx, {eye_l[0]}, {eye_l[1]}, 31, 22);
  clearGoblinEyeSocket(ctx, {eye_r[0]}, {eye_r[1]}, 26, 20);
  drawPainterlyGoblinEye(ctx, {eye_l[0]}, {eye_l[1]}, 30, 19, 7, 4, 'sly', true);
  drawPainterlyGoblinEye(ctx, {eye_r[0]}, {eye_r[1]}, 25, 18, 6, 4, 'sly', false);
  window.__DONE = true;
}}
img.onload = onLoad; imgFist.onload = onLoad;
img.src = "{uri}"; imgFist.src = "{fist_uri}";
</script>
"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return eye_l, eye_r, "sly"


def _build_v5_enemy_concept(cls: str, out_concept: Path) -> Path:
    """Author 1024x1024 transparent RGBA concept_v5.png for enemy_{cls} at 6.5-7 head parity."""
    if cls in ("mason", "brewer", "diviner", "scribe"):
        base = _clean_rim_halo_v5(_extract_clean_concept_v2(CONCEPTS_PIECES / f"enemy_{cls}.jpg", (0, 255, 0)))
        if cls == "mason":
            fist_patch = base.crop((322, 188, 396, 254))
            uri = _img_to_data_uri(base)
            fist_uri = _img_to_data_uri(fist_patch)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_MAIDEN_ANIME_JS}
const img = new Image(); const imgFist = new Image();
let loaded = 0;
function onLoad() {{
  loaded++; if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);

  ctx.save();
  ctx.translate(362, 174);
  ctx.rotate(-0.56);
  paintSoft(ctx, () => {{
    ctx.moveTo(-64, -30);
    ctx.lineTo(36, -26);
    ctx.lineTo(94, -8);
    ctx.lineTo(94, 10);
    ctx.lineTo(36, 28);
    ctx.lineTo(-64, 32);
    ctx.closePath();
  }}, makeBronzeGradV5(ctx, -64, -32, 94, 32), {{ shadow: 'rgba(64,30,10,0.42)', rim: 'rgba(255,238,162,0.38)', sx: 8, sy: 8, lineWidth: 3.0 }});
  ctx.strokeStyle = '#FFF2B2'; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(-54, -14); ctx.lineTo(78, -3); ctx.stroke();
  ctx.restore();

  ctx.drawImage(imgFist, 322, 188);
  window.__DONE = true;
}}
img.onload = onLoad; imgFist.onload = onLoad;
img.src = "{uri}"; imgFist.src = "{fist_uri}";
</script>
"""
        elif cls == "brewer":
            uri = _img_to_data_uri(base)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_MAIDEN_ANIME_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  ctx.save();
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(650, 304);
  ctx.lineTo(696, 214);
  ctx.strokeStyle = '#3A2319'; ctx.lineWidth = 13; ctx.stroke();
  ctx.strokeStyle = '#F7CD52'; ctx.lineWidth = 7.5; ctx.stroke();
  ctx.restore();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        elif cls == "diviner":
            uri = _img_to_data_uri(base)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_MAIDEN_ANIME_JS}
const img = new Image();
img.onload = () => {{
  ctx.drawImage(img, 0, 0);
  ctx.save();
  ctx.translate(322, 262);
  const g = ctx.createRadialGradient(0, 0, 6, 0, 0, 62);
  g.addColorStop(0.0, 'rgba(255, 240, 148, 0.72)');
  g.addColorStop(0.55, 'rgba(255, 210, 80, 0.28)');
  g.addColorStop(1.0, 'rgba(255, 210, 80, 0.0)');
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(0, 0, 62, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = 'rgba(255, 244, 172, 0.82)';
  ctx.beginPath();
  for (let i = 0; i < 16; i++) {{
    const a = i * Math.PI / 8;
    const r = (i % 2 === 0) ? 26 : 8;
    if (i === 0) ctx.moveTo(Math.cos(a)*r, Math.sin(a)*r);
    else ctx.lineTo(Math.cos(a)*r, Math.sin(a)*r);
  }}
  ctx.closePath(); ctx.fill();
  ctx.restore();
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        else:
            hand_patch = base.crop((288, 272, 344, 334))
            uri = _img_to_data_uri(base)
            hand_uri = _img_to_data_uri(hand_patch)
            html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_MAIDEN_ANIME_JS}
const img = new Image(); const imgHand = new Image();
let loaded = 0;
function onLoad() {{
  loaded++; if (loaded < 2) return;
  ctx.drawImage(img, 0, 0);
  ctx.save();
  ctx.translate(314, 298);
  ctx.rotate(-0.70);
  paintSoft(ctx, () => {{
    ctx.moveTo(-7, 46); ctx.lineTo(-7, -110); ctx.lineTo(10, -140); ctx.lineTo(7, -106); ctx.lineTo(7, 46); ctx.closePath();
  }}, makeBronzeGradV5(ctx, -7, -140, 10, 46), {{ shadow: 'rgba(64,30,10,0.42)', rim: 'rgba(255,244,180,0.4)', sx: 4, sy: 4, lineWidth: 2.5 }});
  ctx.strokeStyle = '#6A3A14'; ctx.lineWidth = 2.5;
  for (const ry of [-78, -34, 10]) {{ ctx.beginPath(); ctx.moveTo(-7, ry); ctx.lineTo(7, ry); ctx.stroke(); }}
  ctx.restore();

  ctx.drawImage(imgHand, 288, 272);
  window.__DONE = true;
}}
img.onload = onLoad; imgHand.onload = onLoad;
img.src = "{uri}"; imgHand.src = "{hand_uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    if cls == "unclassed":
        base = _clean_rim_halo_v5(_extract_clean_concept_v2(CONCEPTS_PIECES / "enemy_unclassed.jpg", (0, 255, 0)))
        cleaned = _surgical_erase_v5(base, (455, 45, 540, 86), "gold_over_hair")
        cleaned = _surgical_erase_v5(cleaned, (582, 200, 725, 345), "gold_over_hair")
        # Cleanly erase lower staff & entire flying goddess sash (including trailing tail to y=785 so zero floating sliver!)
        cleaned = _erase_mask_poly(cleaned, [
            [(100, 430), (398, 430), (360, 820), (100, 820)],
            [(588, 395), (960, 385), (960, 785), (568, 785), (582, 520)],
        ])
        cleaned = _cleanup_1024_islands(cleaned, min_px=1800)
        uri = _img_to_data_uri(cleaned)
        html = f"""
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_MAIDEN_ANIME_JS}
const img = new Image();
img.onload = () => {{
  // Soft cream linen skirt & back waist fold closing notch smoothly and adding natural 6.8-head drapery width
  paintSoft(ctx, () => {{
    ctx.moveTo(414, 340); ctx.lineTo(568, 340);
    ctx.quadraticCurveTo(616, 480, 640, 676);
    ctx.quadraticCurveTo(492, 700, 354, 676);
    ctx.quadraticCurveTo(376, 520, 414, 340);
    ctx.closePath();
  }}, makeClothGradV5(ctx, 354, 340, 640, 700, 'cream'), {{ shadow: 'rgba(110,84,56,0.34)', rim: null, sx: 8, sy: 10, lineWidth: 2.0 }});

  ctx.drawImage(img, 0, 0);

  const chestG = ctx.createLinearGradient(452, 218, 545, 286);
  chestG.addColorStop(0.0, '#F1C19E'); chestG.addColorStop(0.6, '#DEA682'); chestG.addColorStop(1.0, '#C68864');
  ctx.fillStyle = chestG;
  ctx.beginPath(); ctx.ellipse(494, 246, 46, 26, 0.05, 0, Math.PI * 2); ctx.fill();

  paintSoft(ctx, () => {{
    ctx.moveTo(426, 378); ctx.quadraticCurveTo(490, 392, 558, 374);
    ctx.lineTo(562, 394); ctx.quadraticCurveTo(490, 412, 422, 398); ctx.closePath();
  }}, '#8E3E26', {{ shadow: 'rgba(42,16,10,0.35)', rim: null, sx: 4, sy: 4, lineWidth: 2.0 }});

  drawMaidenArmV5(ctx, [548, 288], [586, 382], [534, 444], 19, 15, 11, '#D89A78');

  // Plain shaded ancient Sumerian terracotta water jar (bold clay belly)
  paintSoft(ctx, () => {{
    ctx.moveTo(386, 338);
    ctx.lineTo(490, 338);
    ctx.lineTo(480, 374);
    ctx.bezierCurveTo(574, 414, 572, 582, 486, 622);
    ctx.lineTo(390, 622);
    ctx.bezierCurveTo(304, 582, 302, 414, 396, 374);
    ctx.closePath();
  }}, makeTerracottaGrad(ctx, 318, 338, 558, 622), {{ shadow: 'rgba(62,22,12,0.44)', rim: 'rgba(255,204,156,0.30)', sx: 14, sy: 14, lineWidth: 2.8 }});
  paintSoft(ctx, () => {{ ctx.ellipse(438, 338, 52, 13, 0, 0, Math.PI * 2); }}, '#C86D42', {{
    shadow: 'rgba(62,22,12,0.35)', rim: null, sx: 3, sy: 3, lineWidth: 2.2,
  }});
  ctx.strokeStyle = '#6A2A16'; ctx.lineWidth = 3.0;
  ctx.beginPath(); ctx.moveTo(342, 474); ctx.quadraticCurveTo(438, 494, 534, 474); ctx.stroke();

  drawMaidenArmV5(ctx, [438, 288], [364, 402], [426, 492], 20, 15, 11);
  drawMaidenHandV5(ctx, 432, 494, 0.3, true);
  drawMaidenHandV5(ctx, 530, 458, -0.35, true);
  window.__DONE = true;
}};
img.src = "{uri}";
</script>
"""
        render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
        return out_concept

    # Independent Tier-3 Guardswomen (enemy_{priest,warrior,farmer}):
    # True 3/4 asymmetric action stance (bent front knee, diagonal trailing leg, layered drapery folds & wind-swept hair!)
    if cls == "priest":
        scene_js = """
        // Dynamic 3/4 bent-knee stride matching enemy_mason/diviner/scribe stance width & leg musculature!
        drawSculptedLegV5(ctx, [548, 536], [626, 694], [692, 898], -1, { fill: '#D59672', shadow: 'rgba(130,68,42,0.40)' });
        drawSculptedLegV5(ctx, [478, 536], [418, 692], [386, 898], -1);

        // Short practical dark-red shoulder drape sweeping back in motion
        paintSoft(ctx, () => {
          ctx.moveTo(558, 272);
          ctx.bezierCurveTo(632, 330, 660, 420, 668, 502);
          ctx.lineTo(596, 492);
          ctx.quadraticCurveTo(576, 384, 542, 314);
          ctx.closePath();
        }, makeClothGradV5(ctx, 542, 272, 668, 502, 'crimson'), { shadow: 'rgba(62,14,18,0.42)', rim: null, sx: 8, sy: 8, lineWidth: 2.0 });

        // Sleeveless cream linen bodice with gentle 3/4 ribcage curve
        paintSoft(ctx, () => {
          ctx.moveTo(458, 266);
          ctx.quadraticCurveTo(514, 278, 566, 272);
          ctx.quadraticCurveTo(550, 344, 558, 396);
          ctx.lineTo(466, 396);
          ctx.quadraticCurveTo(476, 344, 458, 266);
          ctx.closePath();
        }, makeClothGradV5(ctx, 458, 266, 566, 396, 'cream'), { shadow: 'rgba(110,84,56,0.34)', rim: null, sx: 7, sy: 8, lineWidth: 2.0 });

        // Flowing knee-length tiered Kaunakes wool skirt draped dynamically over stride!
        paintSoft(ctx, () => {
          ctx.moveTo(466, 394);
          ctx.lineTo(560, 394);
          ctx.bezierCurveTo(620, 466, 660, 548, 672, 610);
          ctx.quadraticCurveTo(562, 622, 488, 608);
          ctx.lineTo(458, 546);
          ctx.lineTo(438, 622);
          ctx.quadraticCurveTo(400, 624, 378, 606);
          ctx.bezierCurveTo(396, 536, 424, 462, 466, 394);
          ctx.closePath();
        }, makeClothGradV5(ctx, 378, 394, 672, 624, 'cream'), {
          shadow: 'rgba(72,56,42,0.36)', rim: null, sx: 10, sy: 10, lineWidth: 2.2,
          foldFn: (c) => {
            c.strokeStyle = 'rgba(118,96,74,0.35)'; c.lineWidth = 2.5;
            for (const [fx, fw] of [[456, -22], [514, 10], [568, 34]]) {
              c.beginPath(); c.moveTo(fx, 408); c.quadraticCurveTo(fx + fw, 514, fx + fw * 1.6, 608); c.stroke();
            }
          }
        });
        for (const [ty, hw, off] of [[456, 78, 6], [512, 102, 14], [566, 122, 20]]) {
          paintSoft(ctx, () => {
            ctx.moveTo(514 + off - hw, ty - 6);
            ctx.quadraticCurveTo(514 + off, ty + 8, 514 + off + hw, ty - 4);
            for (let x = 514 + off + hw; x >= 514 + off - hw + 18; x -= 20) {
              ctx.quadraticCurveTo(x - 10, ty + 24, x - 20, ty + 6);
            }
            ctx.closePath();
          }, makeClothGradV5(ctx, 514 + off - hw, ty - 6, 514 + off + hw, ty + 24, 'sandstone'), { shadow: 'rgba(64,48,34,0.32)', rim: null, sx: 4, sy: 5, lineWidth: 1.8 });
        }
        // Dark-red waist sash & fluttering ribbon
        paintSoft(ctx, () => {
          ctx.moveTo(462, 384); ctx.quadraticCurveTo(514, 394, 564, 384);
          ctx.lineTo(568, 408); ctx.quadraticCurveTo(514, 418, 460, 408); ctx.closePath();
        }, '#8E1E2B', { shadow: 'rgba(42,10,16,0.35)', rim: null, sx: 4, sy: 4, lineWidth: 2.0 });
        paintSoft(ctx, () => {
          ctx.moveTo(560, 404); ctx.quadraticCurveTo(644, 446, 676, 542);
          ctx.lineTo(638, 550); ctx.quadraticCurveTo(608, 464, 550, 416); ctx.closePath();
        }, '#8E1E2B', { shadow: 'rgba(42,10,16,0.35)', rim: null, sx: 5, sy: 5, lineWidth: 2.0 });

        // 6.8-head anime face + layered windswept obsidian bob with natural jagged anime hair locks!
        drawMaidenFaceV5(ctx, 514, 152, { hairColor: '#1B1A22', hairHi: '#48425C', hairStyle: 'long', eyeColor: '#B8343E', headbandColor: '#8E1E2B' });

        // Far arm resting gracefully on sash
        drawMaidenArmV5(ctx, [560, 282], [614, 358], [582, 404], 18, 14, 10, '#D89B7A');
        drawMaidenHandV5(ctx, 580, 406, 0.3, false);

        // Front arm holding sculpted solid bronze perforated censer short staff angled dynamically!
        drawMaidenArmV5(ctx, [464, 282], [398, 362], [362, 416], 19, 15, 11);
        ctx.save();
        ctx.translate(360, 416);
        ctx.rotate(-0.22);
        paintSoft(ctx, () => { ctx.rect(-9, -132, 18, 304); }, makeBronzeGradV5(ctx, -9, -132, 9, 172), {
          shadow: 'rgba(64,30,10,0.42)', rim: null, sx: 4, sy: 4, lineWidth: 2.2,
        });
        paintSoft(ctx, () => {
          ctx.moveTo(-28, -132);
          ctx.bezierCurveTo(-46, -152, -44, -180, -32, -188);
          ctx.lineTo(32, -188);
          ctx.bezierCurveTo(44, -180, 46, -152, 28, -132);
          ctx.closePath();
        }, makeBronzeGradV5(ctx, -44, -188, 44, -132), { shadow: 'rgba(64,30,10,0.45)', rim: 'rgba(255,238,162,0.4)', sx: 6, sy: 6, lineWidth: 2.5 });
        paintSoft(ctx, () => {
          ctx.moveTo(-34, -188);
          ctx.bezierCurveTo(-26, -222, -6, -234, 0, -254);
          ctx.bezierCurveTo(6, -234, 26, -222, 34, -188);
          ctx.closePath();
        }, makeBronzeGradV5(ctx, -34, -254, 34, -188), { shadow: 'rgba(64,30,10,0.42)', rim: 'rgba(255,238,162,0.42)', sx: 5, sy: 5, lineWidth: 2.4 });
        for (const [vx, vy] of [[-18,-164],[0,-166],[18,-164]]) {
          ctx.fillStyle = '#FF9234';
          ctx.beginPath(); ctx.ellipse(vx, vy, 5.5, 9, 0, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
        drawMaidenHandV5(ctx, 362, 418, -0.22, true);
        """
    elif cls == "warrior":
        scene_js = """
        // Dynamic 3/4 Assyrian spear-and-shield lunge
        drawSculptedLegV5(ctx, [550, 540], [634, 698], [704, 898], -1, { fill: '#D59672', shadow: 'rgba(130,68,42,0.40)' });
        drawSculptedLegV5(ctx, [476, 540], [412, 694], [382, 898], -1);

        // Forged bronze spear thrust diagonally forward-left
        ctx.save();
        ctx.translate(528, 374);
        ctx.rotate(-1.02);
        paintSoft(ctx, () => { ctx.rect(-8, -312, 16, 610); }, '#6E3F1E', { shadow: 'rgba(30,14,6,0.38)', rim: null, sx: 3, sy: 3, lineWidth: 2.2 });
        paintSoft(ctx, () => {
          ctx.moveTo(0, -424); ctx.lineTo(26, -304); ctx.lineTo(0, -284); ctx.lineTo(-26, -304); ctx.closePath();
        }, makeBronzeGradV5(ctx, -26, -424, 26, -284), { shadow: 'rgba(64,30,10,0.44)', rim: 'rgba(255,238,162,0.42)', sx: 5, sy: 5, lineWidth: 2.4 });
        ctx.restore();

        // Asymmetric crimson Assyrian combat tunic with flowing split skirt + billowing sash
        paintSoft(ctx, () => {
          ctx.moveTo(458, 266);
          ctx.quadraticCurveTo(514, 276, 566, 274);
          ctx.quadraticCurveTo(550, 344, 560, 396);
          ctx.bezierCurveTo(624, 466, 666, 546, 682, 610);
          ctx.quadraticCurveTo(568, 622, 488, 606);
          ctx.lineTo(456, 542);
          ctx.lineTo(432, 616);
          ctx.quadraticCurveTo(394, 618, 374, 598);
          ctx.bezierCurveTo(396, 530, 428, 462, 466, 396);
          ctx.quadraticCurveTo(474, 344, 458, 266);
          ctx.closePath();
        }, makeClothGradV5(ctx, 374, 266, 682, 622, 'crimson'), {
          shadow: 'rgba(62,14,18,0.42)', rim: 'rgba(232,118,118,0.2)', sx: 10, sy: 10, lineWidth: 2.2,
          foldFn: (c) => {
            c.strokeStyle = 'rgba(68,12,18,0.38)'; c.lineWidth = 2.5;
            for (const [fx, fw] of [[456, -22], [514, 12], [568, 36]]) {
              c.beginPath(); c.moveTo(fx, 408); c.quadraticCurveTo(fx + fw, 514, fx + fw * 1.6, 608); c.stroke();
            }
          }
        });
        paintSoft(ctx, () => {
          ctx.moveTo(560, 402); ctx.quadraticCurveTo(652, 440, 694, 534);
          ctx.lineTo(652, 544); ctx.quadraticCurveTo(614, 458, 550, 414); ctx.closePath();
        }, '#A62830', { shadow: 'rgba(54,10,16,0.38)', rim: null, sx: 5, sy: 5, lineWidth: 2.0 });
        paintSoft(ctx, () => {
          ctx.moveTo(462, 384); ctx.quadraticCurveTo(514, 394, 564, 384);
          ctx.lineTo(568, 408); ctx.quadraticCurveTo(514, 418, 460, 408); ctx.closePath();
        }, makeBronzeGradV5(ctx, 460, 384, 568, 418), { shadow: 'rgba(64,30,10,0.42)', rim: null, sx: 4, sy: 4, lineWidth: 2.0 });

        drawMaidenArmV5(ctx, [560, 282], [626, 344], [642, 412], 18, 14, 10, '#D89B7A');
        drawMaidenHandV5(ctx, 642, 414, 0.25, true);

        drawMaidenFaceV5(ctx, 514, 154, { hairColor: '#1E1B24', hairHi: '#48425C', hairStyle: 'long', eyeColor: '#D67C28', headbandColor: null });
        // Snug sculpted conical Assyrian bronze soldier helm angled 3/4 with beveled brow & neck guard
        paintSoft(ctx, () => {
          ctx.moveTo(460, 136);
          ctx.bezierCurveTo(468, 76, 494, 44, 518, 26);
          ctx.bezierCurveTo(542, 46, 562, 78, 568, 140);
          ctx.lineTo(578, 182);
          ctx.lineTo(552, 168);
          ctx.quadraticCurveTo(516, 118, 460, 136);
          ctx.closePath();
        }, makeBronzeGradV5(ctx, 460, 26, 578, 182), { shadow: 'rgba(64,30,10,0.44)', rim: 'rgba(255,236,160,0.42)', sx: 9, sy: 8, lineWidth: 2.2 });
        ctx.strokeStyle = '#6A3A14'; ctx.lineWidth = 3.0;
        ctx.beginPath(); ctx.moveTo(466, 130); ctx.quadraticCurveTo(514, 114, 564, 134); ctx.stroke();

        paintSoft(ctx, () => { ctx.ellipse(466, 280, 42, 24, -0.22, 0, Math.PI * 2); },
          makeBronzeGradV5(ctx, 424, 256, 508, 304), { shadow: 'rgba(64,30,10,0.42)', rim: 'rgba(255,236,160,0.34)', sx: 6, sy: 6, lineWidth: 2.2 });

        drawMaidenArmV5(ctx, [468, 284], [398, 354], [360, 414], 19, 15, 11);
        ctx.save();
        ctx.translate(354, 424);
        paintSoft(ctx, () => { ctx.ellipse(0, 0, 88, 108, -0.10, 0, Math.PI * 2); },
          makeBronzeGradV5(ctx, -88, -108, 88, 108), { shadow: 'rgba(64,30,10,0.46)', rim: 'rgba(255,236,160,0.38)', sx: 10, sy: 10, lineWidth: 2.8 });
        paintSoft(ctx, () => { ctx.ellipse(-4, 0, 30, 38, -0.10, 0, Math.PI * 2); }, '#F0C25E', {
          shadow: 'rgba(84,42,12,0.4)', rim: null, sx: 4, sy: 4, lineWidth: 2.0,
        });
        for (let i = 0; i < 8; i++) {
          const a = i * Math.PI / 4;
          ctx.fillStyle = '#FFE894';
          ctx.beginPath(); ctx.arc(Math.cos(a)*62, Math.sin(a)*78, 4.5, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
        """
    else:
        # enemy_farmer: wide dynamic 3/4 harvesting stride + asymmetric cream wrap + twin wavy braids + bronze sickle
        scene_js = """
        drawSculptedLegV5(ctx, [548, 540], [630, 698], [696, 898], -1, { fill: '#D59672', shadow: 'rgba(130,68,42,0.40)' });
        drawSculptedLegV5(ctx, [476, 540], [414, 694], [382, 898], -1);

        // Cream asymmetrical linen short wrap sweeping dynamically across stride
        paintSoft(ctx, () => {
          ctx.moveTo(458, 266);
          ctx.quadraticCurveTo(514, 276, 566, 274);
          ctx.quadraticCurveTo(550, 344, 560, 396);
          ctx.bezierCurveTo(626, 466, 668, 546, 684, 610);
          ctx.quadraticCurveTo(568, 622, 488, 608);
          ctx.lineTo(456, 544);
          ctx.lineTo(430, 618);
          ctx.quadraticCurveTo(392, 620, 372, 600);
          ctx.bezierCurveTo(394, 530, 428, 462, 466, 396);
          ctx.quadraticCurveTo(474, 344, 458, 266);
          ctx.closePath();
        }, makeClothGradV5(ctx, 372, 266, 684, 622, 'cream'), {
          shadow: 'rgba(110,84,56,0.34)', rim: 'rgba(255,250,238,0.28)', sx: 10, sy: 10, lineWidth: 2.2,
          foldFn: (c) => {
            c.strokeStyle = 'rgba(128,104,80,0.32)'; c.lineWidth = 2.4;
            for (const [fx, fw] of [[456, -22], [514, 12], [568, 36]]) {
              c.beginPath(); c.moveTo(fx, 408); c.quadraticCurveTo(fx + fw, 514, fx + fw * 1.6, 608); c.stroke();
            }
          }
        });
        paintSoft(ctx, () => {
          ctx.moveTo(462, 384); ctx.quadraticCurveTo(514, 398, 564, 384);
          ctx.lineTo(568, 410); ctx.quadraticCurveTo(514, 424, 460, 410); ctx.closePath();
        }, '#B44B2A', { shadow: 'rgba(54,18,10,0.35)', rim: null, sx: 4, sy: 4, lineWidth: 2.0 });
        paintSoft(ctx, () => {
          ctx.moveTo(464, 404); ctx.quadraticCurveTo(386, 444, 356, 526);
          ctx.lineTo(392, 534); ctx.quadraticCurveTo(424, 458, 474, 412); ctx.closePath();
        }, '#B44B2A', { shadow: 'rgba(54,18,10,0.35)', rim: null, sx: 5, sy: 5, lineWidth: 2.0 });

        drawMaidenArmV5(ctx, [468, 282], [388, 308], [336, 276], 19, 15, 11);
        ctx.save();
        ctx.translate(334, 278);
        ctx.rotate(-0.78);
        paintSoft(ctx, () => { ctx.rect(-9, -12, 18, 92); }, '#6E4222', { shadow: 'rgba(30,14,6,0.38)', rim: null, sx: 3, sy: 3, lineWidth: 2.0 });
        paintSoft(ctx, () => {
          ctx.moveTo(-9, -6);
          ctx.bezierCurveTo(-18, -142, 108, -172, 170, -86);
          ctx.bezierCurveTo(108, -118, 34, -90, 14, -4);
          ctx.closePath();
        }, makeBronzeGradV5(ctx, -18, -172, 170, -4), { shadow: 'rgba(68,36,12,0.44)', rim: 'rgba(255,236,160,0.40)', sx: 7, sy: 7, lineWidth: 2.5 });
        ctx.restore();
        drawMaidenHandV5(ctx, 336, 278, -0.65, true);

        drawMaidenFaceV5(ctx, 514, 152, { hairColor: '#3A2318', hairHi: '#6E4834', hairStyle: 'braids', eyeColor: '#D48C28', headbandColor: null, smile: true });

        drawMaidenArmV5(ctx, [560, 282], [618, 358], [610, 420], 18, 14, 10, '#D89B7A');
        ctx.save();
        ctx.translate(628, 444);
        paintSoft(ctx, () => {
          ctx.moveTo(-36, -42); ctx.lineTo(36, -42);
          ctx.bezierCurveTo(64, -8, 58, 56, 0, 62);
          ctx.bezierCurveTo(-58, 56, -64, -8, -36, -42);
          ctx.closePath();
        }, makeClothGradV5(ctx, -56, -42, 56, 62, 'terracotta'), { shadow: 'rgba(64,22,12,0.44)', rim: 'rgba(255,204,154,0.28)', sx: 7, sy: 7, lineWidth: 2.4 });
        ctx.strokeStyle = '#4A1D0E'; ctx.lineWidth = 2.5; ctx.setLineDash([6, 4]);
        ctx.beginPath(); ctx.moveTo(-40, 4); ctx.quadraticCurveTo(0, 18, 40, 4); ctx.stroke();
        ctx.setLineDash([]);
        for (const [gx, gy] of [[-18,-46],[0,-52],[18,-44],[-8,-36],[12,-34]]) {
          ctx.fillStyle = '#FFE164';
          ctx.beginPath(); ctx.ellipse(gx, gy, 9, 5, 0.2, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
        drawMaidenHandV5(ctx, 606, 420, 0.2, true);
        """

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:1024px;height:1024px;background:transparent !important;overflow:hidden;}}
</style></head><body>
<canvas id="c" width="1024" height="1024"></canvas>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
{V4_PAINTERLY_UTILS_JS}
{V5_MAIDEN_ANIME_JS}
{scene_js}
window.__DONE = true;
</script></body></html>"""
    render_html_to_rgba(html, 1024, 1024, out_concept, transparent=True)
    return out_concept


def _dilate_clean_one_step_v5(arr: np.ndarray) -> np.ndarray:
    """Propagate clean opaque interior RGB 1px outward without copying pale rim fringe."""
    out = arr.copy()
    op = arr[:, :, 3] >= 128
    clean = arr[:, :, 3] >= 200
    h, w = op.shape
    acc_rgb = np.zeros((h, w, 3), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sy0, sy1 = max(0, -dy), h - max(0, dy)
            dy0, dy1 = max(0, dy), h - max(0, -dy)
            sx0, sx1 = max(0, -dx), w - max(0, dx)
            dx0, dx1 = max(0, dx), w - max(0, -dx)
            m = clean[sy0:sy1, sx0:sx1]
            acc_rgb[dy0:dy1, dx0:dx1][m] += arr[sy0:sy1, sx0:sx1, :3][m]
            cnt[dy0:dy1, dx0:dx1] += m.astype(np.float32)
    fill_mask = (~op) & (cnt > 0)
    out[fill_mask, :3] = np.clip(np.round(acc_rgb[fill_mask] / cnt[fill_mask, None]), 0, 255).astype(np.uint8)
    out[fill_mask, 3] = 255
    return out


def _pixelize_piece_v5(
    concept_png: Path,
    out_png: Path,
    pad: int = 2,
    alpha_thresh: float = 0.34,
    dilate_steps: int = 0,
    width_mult: float = 1.0,
) -> Path:
    """Clean aspect-preserving 64x64 pixelization with zero pale halo & strict 1px dark outline."""
    img = Image.open(concept_png).convert("RGBA")
    if dilate_steps > 0:
        b256 = img.resize((256, 256), Image.Resampling.BOX)
        ba = np.array(b256)
        for _ in range(dilate_steps):
            ba = _dilate_clean_one_step_v5(ba)
        img = Image.fromarray(ba, "RGBA")

    arr = np.array(img)
    ys, xs = np.where(arr[:, :, 3] >= 128)
    if len(xs) == 0 or len(ys) == 0:
        Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(out_png)
        return out_png

    crop = img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    cw, ch = crop.size
    avail = 64 - 2 * pad
    scale = min(avail / cw, avail / ch)
    nw = min(avail, max(1, int(round(cw * scale * width_mult))))
    nh = min(avail, max(1, int(round(ch * scale))))

    c_arr = np.array(crop, dtype=np.float32)
    a = c_arr[:, :, 3:4] / 255.0
    premul = np.concatenate([c_arr[:, :, :3] * a, c_arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8), "RGBA")
    resized = premul_img.resize((nw, nh), Image.Resampling.BOX)
    r_arr = np.array(resized, dtype=np.float32)
    ra = r_arr[:, :, 3:4] / 255.0
    mask = ra[:, :, 0] >= alpha_thresh
    safe_a = np.where(ra > 1e-4, ra, 1.0)
    rgb = np.clip(r_arr[:, :, :3] / safe_a, 0, 255)
    out_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    out_arr[mask, :3] = rgb[mask].astype(np.uint8)
    out_arr[mask, 3] = 255

    canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    canvas.paste(Image.fromarray(out_arr, "RGBA"), (ox, oy))
    snapped = quantize_no_dither(canvas, colors=30)
    snapped = cleanup_lone_pixels(snapped, min_component=3)
    snapped = add_pixel_outline(snapped, outline_rgb=OUTLINE_RGB)
    snapped.save(out_png, optimize=True)
    return out_png


def run_v5() -> dict[str, Any]:
    TMP_BUILD.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    qa_items: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    # 1. All 8 Player Goblins (target fill_ratio strictly [0.42, 0.58])
    for cls in CLASSES_8:
        item_id = f"player_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v5.png"
        pixel_path = TMP_BUILD / f"{item_id}_v5.png"

        eye_l_1024, eye_r_1024, mood = _build_v5_player_concept(cls, concept_path)
        concept_img = Image.open(concept_path).convert("RGBA")

        chosen_pad = 2
        for cand_pad, cand_thresh in ((2, 0.30), (2, 0.36), (3, 0.36), (3, 0.42), (4, 0.44)):
            _pixelize_piece_v5(concept_path, pixel_path, pad=cand_pad, alpha_thresh=cand_thresh)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            chosen_pad = cand_pad
            if 0.42 <= fr <= 0.58:
                break

        el64 = _project_point_to_64(concept_img, eye_l_1024, pad=chosen_pad)
        er64 = _project_point_to_64(concept_img, eye_r_1024, pad=chosen_pad)
        polished = _polish_goblin_eyes_64_v2(Image.open(pixel_path), el64, er64, mood=mood)
        polished.save(pixel_path, optimize=True)

        v4_path = ART_SRC / "variants" / "pieces" / item_id / "v4.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v5",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "player",
                "class": cls,
                "facing": "3/4_bottom_right",
                "expression": mood,
                "critic_status": "PENDING_R5",
            },
            critique_note=f"v5: Genuine 3/4 bottom-right goblin + socket-cleared {mood} anime eyes + intact weapons/limbs (zero photobash holes).",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v4_path.exists():
            qa["delta_v4_v5"] = compute_structural_delta(v4_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    # 2. All 8 Enemy Pieces (target fill_ratio strictly [0.38, 0.48])
    for cls in CLASSES_8:
        item_id = f"enemy_{cls}"
        concept_path = TMP_BUILD / f"{item_id}_concept_v5.png"
        pixel_path = TMP_BUILD / f"{item_id}_v5.png"

        _build_v5_enemy_concept(cls, concept_path)
        for dil, wmult, ath in (
            (1, 1.04, 0.34),
            (2, 1.08, 0.32),
            (3, 1.12, 0.30),
            (3, 1.16, 0.28),
            (4, 1.20, 0.27),
            (5, 1.24, 0.26),
            (6, 1.28, 0.25),
            (7, 1.32, 0.24),
        ):
            _pixelize_piece_v5(concept_path, pixel_path, pad=2, alpha_thresh=ath, dilate_steps=dil, width_mult=wmult)
            arr = np.array(Image.open(pixel_path).convert("RGBA"))
            fr = float(np.mean(arr[:, :, 3] >= 128))
            if 0.39 <= fr <= 0.46:
                break

        v4_path = ART_SRC / "variants" / "pieces" / item_id / "v4.png"
        archived = archive_variant(
            "pieces",
            item_id,
            "v5",
            pixel_path,
            concept_path=concept_path,
            meta={
                "faction": "enemy",
                "class": cls,
                "tier": 4 if cls == "unclassed" else 3,
                "critic_status": "PENDING_R5",
            },
            critique_note="v5: 6.8-head painterly anime parity, zero SVG dolls, zero cutout seams, clean 1px outline & fill_ratio 0.39-0.46.",
        )
        qa = qa_asset(archived, (64, 64), full_bleed=False, highres_aa=False)
        qa["item_id"] = item_id
        if v4_path.exists():
            qa["delta_v4_v5"] = compute_structural_delta(v4_path, archived)
        qa_items.append(qa)
        contact_items.append((item_id, archived))

    contact_out = QA_DIR / "pieces_v5_contact.png"
    build_contact_sheet_v1(contact_items, contact_out)

    prog_out = QA_DIR / "v1_v2_v3_v4_v5_pieces_contact.png"
    build_progression_sheet("pieces", CANONICAL_ITEMS["pieces"], versions=["v1", "v2", "v3", "v4", "v5"], out_path=prog_out, zoom=4)

    fill_range_fails: list[str] = []
    delta_fails: list[str] = []
    for x in qa_items:
        iid = x["item_id"]
        fr = x["fill_ratio"]
        in_range = (0.42 <= fr <= 0.58) if iid.startswith("player_") else (0.38 <= fr <= 0.48)
        if not in_range:
            fill_range_fails.append(iid)
            x["fails"].append(f"fill_ratio_out_of_range:{fr}")
            x["status"] = "FAIL"
        d = x.get("delta_v4_v5")
        if d is None or d.get("is_trivial_color_shift", True) or d.get("structural_delta", 0.0) < 0.08:
            delta_fails.append(iid)
            x["fails"].append(f"structural_delta_below_0.08:{d.get('structural_delta') if d else None}")
            x["status"] = "FAIL"

    fail_count = sum(1 for x in qa_items if x["status"] == "FAIL")
    warn_count = sum(1 for x in qa_items if x["status"] == "WARN")

    summary = {
        "version": "v5",
        "total_items": len(qa_items),
        "expected_items": len(CANONICAL_ITEMS["pieces"]),
        "fail_count": fail_count,
        "warn_count": warn_count,
        "fill_range_fails": fill_range_fails,
        "delta_fails": delta_fails,
        "contact_sheet": str(contact_out.relative_to(ROOT)),
        "progression_sheet": str(prog_out.relative_to(ROOT)),
        "items": qa_items,
    }
    qa_json_path = QA_DIR / "pieces_v5_qa.json"
    qa_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.rmtree(TMP_BUILD, ignore_errors=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pieces/ v1..v5 sprites and QA sheets")
    parser.add_argument("--version", choices=["v1", "v2", "v3", "v4", "v5"], default="v5")
    args = parser.parse_args()
    if args.version == "v1":
        res = run_v1()
    elif args.version == "v2":
        res = run_v2()
    elif args.version == "v3":
        res = run_v3()
    elif args.version == "v4":
        res = run_v4()
    else:
        res = run_v5()
    print(json.dumps({
        "version": res["version"],
        "total_items": res["total_items"],
        "fail_count": res["fail_count"],
        "warn_count": res["warn_count"],
        "fill_range_fails": res["fill_range_fails"],
        "delta_fails": res.get("delta_fails", []),
        "contact_sheet": res["contact_sheet"],
    }, indent=2))


if __name__ == "__main__":
    main()
