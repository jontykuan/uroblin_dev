#!/usr/bin/env python3
"""Deterministic pixel-art post-processing, optional AetherForgeAI remove-bg, and QA contact sheet tool."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ART_SRC = ROOT / "art_src"
GAME_ASSETS = ROOT / "game" / "assets"
LEDGER_PATH = ART_SRC / "ledger.jsonl"


def load_env(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not env_path.exists():
        return env
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def append_ledger(record: dict[str, Any]) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    record.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def aether_remove_bg(input_path: Path, raw_out: Path, env: dict[str, str]) -> Path:
    """Call AetherForgeAI POST /public/v1/image-tune/remove-background and poll job."""
    api_key = os.environ.get("AETHERFORGE_API_KEY") or env.get("AETHERFORGE_API_KEY", "")
    base = (os.environ.get("AETHERFORGE_API_BASE") or env.get("AETHERFORGE_API_BASE") or "https://api.aetherforgeai.com/public/v1").rstrip("/")
    if not api_key:
        raise RuntimeError("AETHERFORGE_API_KEY not configured")

    boundary = f"----UroblinBoundary{int(time.time() * 1000)}"
    img_bytes = input_path.read_bytes()
    mime = "image/png" if input_path.suffix.lower() == ".png" else "image/jpeg"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{input_path.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + img_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{base}/image-tune/remove-background",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "uroblin-pixel-pipeline/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    job_id = payload.get("job_id") or payload.get("data", {}).get("job_id") or payload.get("id")
    if not job_id:
        raise RuntimeError(f"Unexpected remove-background response: {payload}")

    poll_url = f"{base}/job/{job_id}"
    result_url = None
    status = "Pending"
    for _ in range(60):
        time.sleep(2.0)
        preq = urllib.request.Request(
            poll_url,
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "uroblin-pixel-pipeline/1.0"},
        )
        with urllib.request.urlopen(preq, timeout=30) as presp:
            pdata = json.loads(presp.read().decode("utf-8"))
        status = pdata.get("status") or pdata.get("data", {}).get("status") or "Unknown"
        if status.lower() in ("succeed", "succeeded", "completed", "done"):
            result_url = (
                pdata.get("image_url")
                or pdata.get("url")
                or (pdata.get("images") or [None])[0]
                or pdata.get("data", {}).get("image_url")
                or (pdata.get("data", {}).get("images") or [None])[0]
            )
            break
        if status.lower() in ("failed", "error"):
            append_ledger({"out": str(raw_out), "task_id": job_id, "route": "aetherforge_rmbg", "status": status})
            raise RuntimeError(f"AetherForge job {job_id} failed: {pdata}")

    if not result_url:
        raise RuntimeError(f"AetherForge job {job_id} did not return image URL (status={status})")

    raw_out.parent.mkdir(parents=True, exist_ok=True)
    dreq = urllib.request.Request(result_url, headers={"User-Agent": "uroblin-pixel-pipeline/1.0"})
    with urllib.request.urlopen(dreq, timeout=60) as dresp:
        raw_out.write_bytes(dresp.read())

    append_ledger({"out": str(raw_out), "task_id": job_id, "route": "aetherforge_rmbg", "status": status})
    return raw_out


def key_chroma(img: Image.Image, key_color: tuple[int, int, int], tol: float = 75.0) -> Image.Image:
    """Chroma-key flood-fill from image borders + spill cleanup."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w, _ = arr.shape
    kr, kg, kb = key_color

    dist = np.sqrt((arr[:, :, 0] - kr) ** 2 + (arr[:, :, 1] - kg) ** 2 + (arr[:, :, 2] - kb) ** 2)
    # Also detect strong chroma dominance (magenta or green)
    if key_color == (255, 0, 255):
        dom = ((arr[:, :, 0] > 140) & (arr[:, :, 2] > 140) & (arr[:, :, 1] < 110) & ((arr[:, :, 0] - arr[:, :, 1]) > 60) & ((arr[:, :, 2] - arr[:, :, 1]) > 60))
    elif key_color == (0, 255, 0):
        dom = ((arr[:, :, 1] > 140) & (arr[:, :, 0] < 120) & (arr[:, :, 2] < 120) & ((arr[:, :, 1] - np.maximum(arr[:, :, 0], arr[:, :, 2])) > 55))
    else:
        dom = np.zeros((h, w), dtype=bool)

    candidate = (dist < tol) | dom
    bg = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if candidate[0, x]:
            bg[0, x] = True
            q.append((0, x))
        if candidate[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if candidate[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            q.append((y, 0))
        if candidate[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and candidate[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))

    # Also key interior enclosed pure chroma holes (e.g. between bow/spear and body)
    if key_color == (255, 0, 255):
        interior = (dist < 58.0) | ((arr[:, :, 0] > 175) & (arr[:, :, 2] > 175) & (arr[:, :, 1] < 85))
    elif key_color == (0, 255, 0):
        interior = (dist < 58.0) | ((arr[:, :, 1] > 175) & (arr[:, :, 0] < 85) & (arr[:, :, 2] < 85))
    else:
        interior = np.zeros((h, w), dtype=bool)
    bg = bg | interior

    out = arr.copy()
    out[bg, 3] = 0.0
    # Despill 3-px rim adjacent to background + neutral channel clamp for green/magenta spill
    for _ in range(3):
        padded = np.pad(bg, 1, mode="constant", constant_values=True)
        near_bg = (~bg) & (padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:])
        if key_color == (0, 255, 0):
            spill_kill = near_bg & (dist < tol * 1.95)
            out[spill_kill, 3] = 0.0
            bg = bg | spill_kill
        elif key_color == (255, 0, 255):
            spill_kill = near_bg & (dist < tol * 1.95)
            out[spill_kill, 3] = 0.0
            bg = bg | spill_kill

    # Neutralize residual chroma-key tint on surviving opaque/edge pixels (e.g. hair strands, bowstrings, veils)
    alive = out[:, :, 3] > 0
    if key_color == (0, 255, 0):
        max_rb = np.maximum(out[:, :, 0], out[:, :, 2])
        g_excess = out[:, :, 1] - max_rb
        spilled = alive & (g_excess > 6.0)
        out[spilled, 1] = max_rb[spilled]
    elif key_color == (255, 0, 255):
        # Clamp magenta excess on surviving edge pixels
        min_rb = np.minimum(out[:, :, 0], out[:, :, 2])
        m_excess = min_rb - out[:, :, 1]
        padded_bg = np.pad(bg, 2, mode="constant", constant_values=True)
        edge_band = alive & (
            padded_bg[:-4, 2:-2] | padded_bg[4:, 2:-2] | padded_bg[2:-2, :-4] | padded_bg[2:-2, 4:]
        )
        spilled = edge_band & (m_excess > 18.0)
        avg = (out[:, :, 0] + out[:, :, 1] + out[:, :, 2]) / 3.0
        out[spilled, 0] = avg[spilled]
        out[spilled, 2] = avg[spilled]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGBA")


def key_border_flood(img: Image.Image, tol: float = 42.0, hollow_center: bool = False) -> Image.Image:
    """Flood-fill background matching corner color(s); optionally hollow dark center (for outline_hover)."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w, _ = arr.shape
    corners = np.array([arr[2, 2, :3], arr[2, w - 3, :3], arr[h - 3, 2, :3], arr[h - 3, w - 3, :3]])
    bg_ref = np.median(corners, axis=0)
    dist = np.sqrt(np.sum((arr[:, :, :3] - bg_ref) ** 2, axis=2))
    candidate = dist < tol

    bg = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if candidate[0, x]:
            bg[0, x] = True
            q.append((0, x))
        if candidate[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if candidate[y, 0] and not bg[y, 0]:
            bg[y, 0] = True
            q.append((y, 0))
        if candidate[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True
            q.append((y, w - 1))

    if hollow_center and candidate[h // 2, w // 2]:
        bg[h // 2, w // 2] = True
        q.append((h // 2, w // 2))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and candidate[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))

    out = arr.copy()
    out[bg, 3] = 0.0
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def crop_and_pad(rgba: Image.Image, target_w: int, target_h: int, pad: int = 2, full_bleed: bool = False) -> Image.Image:
    """Crop opaque bbox, scale with area/box filter to preserve thin lines, then snap alpha & palette."""
    if full_bleed:
        return rgba.resize((target_w, target_h), Image.Resampling.BOX)

    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha >= 128)
    if len(xs) == 0 or len(ys) == 0:
        return Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    crop = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    cw, ch = crop.size
    avail_w = max(1, target_w - 2 * pad)
    avail_h = max(1, target_h - 2 * pad)
    scale = min(avail_w / cw, avail_h / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    # Premultiplied area downscale avoids dark/colored fringe halos
    c_arr = np.array(crop, dtype=np.float32)
    a = c_arr[:, :, 3:4] / 255.0
    premul = np.concatenate([c_arr[:, :, :3] * a, c_arr[:, :, 3:4]], axis=2)
    premul_img = Image.fromarray(np.clip(premul, 0, 255).astype(np.uint8), "RGBA")
    resized = premul_img.resize((nw, nh), Image.Resampling.BOX)
    r_arr = np.array(resized, dtype=np.float32)
    ra = r_arr[:, :, 3:4] / 255.0
    mask = ra[:, :, 0] >= 0.45
    rgb = np.zeros_like(r_arr[:, :, :3])
    safe_a = np.where(ra > 1e-4, ra, 1.0)
    rgb = np.clip(r_arr[:, :, :3] / safe_a, 0, 255)
    out_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    out_arr[mask, :3] = rgb[mask].astype(np.uint8)
    out_arr[mask, 3] = 255

    canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas.paste(Image.fromarray(out_arr, "RGBA"), (ox, oy))
    return canvas


def quantize_no_dither(rgba: Image.Image, colors: int = 24) -> Image.Image:
    """Quantize opaque pixels to a tight crisp palette without dithering."""
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    opaque = alpha >= 128
    if not np.any(opaque):
        return rgba

    rgb_img = Image.fromarray(arr[:, :, :3], "RGB")
    q = rgb_img.quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGB")
    q_arr = np.array(q)
    out = np.zeros_like(arr)
    out[opaque, :3] = q_arr[opaque]
    out[opaque, 3] = 255
    return Image.fromarray(out, "RGBA")


def cleanup_lone_pixels(rgba: Image.Image, min_component: int = 3) -> Image.Image:
    """Remove isolated tiny opaque components smaller than min_component pixels."""
    arr = np.array(rgba)
    op = arr[:, :, 3] >= 128
    h, w = op.shape
    visited = np.zeros((h, w), dtype=bool)
    for y in range(h):
        for x in range(w):
            if not op[y, x] or visited[y, x]:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and op[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(comp) < min_component:
                for cy, cx in comp:
                    arr[cy, cx] = [0, 0, 0, 0]
    return Image.fromarray(arr, "RGBA")


def add_pixel_outline(rgba: Image.Image, outline_rgb: tuple[int, int, int] = (34, 24, 18)) -> Image.Image:
    """Add a 1px dark outline around opaque pixels without expanding canvas size."""
    arr = np.array(rgba)
    op = arr[:, :, 3] >= 128
    p = np.pad(op, 1, mode="constant", constant_values=False)
    adj = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    ring = (~op) & adj
    out = arr.copy()
    out[ring, 0] = outline_rgb[0]
    out[ring, 1] = outline_rgb[1]
    out[ring, 2] = outline_rgb[2]
    out[ring, 3] = 255
    return Image.fromarray(out, "RGBA")


def boost_color(rgba: Image.Image, sat: float = 1.0, contrast: float = 1.0, tint: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Image.Image:
    """Adjust saturation, contrast, and RGB channel multipliers on opaque pixels only."""
    arr = np.array(rgba, dtype=np.float32)
    op = arr[:, :, 3] >= 128
    rgb = arr[:, :, :3]
    if contrast != 1.0:
        rgb = (rgb - 128.0) * contrast + 128.0
    if sat != 1.0:
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[:, :, None]
        rgb = luma + (rgb - luma) * sat
    rgb[:, :, 0] *= tint[0]
    rgb[:, :, 1] *= tint[1]
    rgb[:, :, 2] *= tint[2]
    out = arr.copy()
    out[op, :3] = np.clip(rgb[op], 0, 255)
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def make_symmetric_hover_frame(size: int = 48) -> Image.Image:
    """Generate a crisp symmetric Mesopotamian stepped golden hover frame with hollow center."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    px = img.load()
    dark = (46, 30, 12, 255)
    gold_mid = (222, 174, 52, 255)
    gold_hi = (255, 232, 126, 255)
    gold_lo = (168, 118, 28, 255)

    def put_sym(x: int, y: int, col: tuple[int, int, int, int]) -> None:
        for sx, sy in ((x, y), (size - 1 - x, y), (x, size - 1 - y), (size - 1 - x, size - 1 - y)):
            px[sx, sy] = col

    for i in range(2, size // 2):
        put_sym(i, 1, dark)
        put_sym(1, i, dark)
        put_sym(i, 2, gold_hi)
        put_sym(2, i, gold_hi)
        put_sym(i, 3, gold_mid)
        put_sym(3, i, gold_mid)
        put_sym(i, 4, dark)
        put_sym(4, i, dark)

    for cx, cy, col in (
        (1, 1, dark), (2, 1, dark), (1, 2, dark),
        (2, 2, gold_hi), (3, 2, gold_hi), (2, 3, gold_hi),
        (3, 3, gold_mid), (4, 3, gold_mid), (3, 4, gold_mid),
        (4, 4, gold_lo), (5, 4, gold_lo), (4, 5, gold_lo),
        (5, 5, gold_hi), (6, 5, dark), (5, 6, dark), (6, 6, dark),
    ):
        put_sym(cx, cy, col)
    return img


def qa_asset(
    path: Path,
    expected_size: tuple[int, int],
    full_bleed: bool,
    key_color: tuple[int, int, int] | None = None,
    highres_aa: bool = False,
    hollow_rect: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    raw_img = Image.open(path)
    raw_mode = raw_img.mode
    img = raw_img.convert("RGBA")
    arr = np.array(img)
    w, h = img.size
    warns: list[str] = []
    fails: list[str] = []

    if raw_mode == "P":
        fails.append("indexed_palette_mode:P")
    elif full_bleed:
        if raw_mode not in ("RGBA", "RGB"):
            fails.append(f"invalid_color_mode:{raw_mode}")
    else:
        if raw_mode != "RGBA":
            fails.append(f"invalid_color_mode:{raw_mode}")

    if (w, h) != expected_size:
        fails.append(f"size_mismatch:{w}x{h}!=expected_{expected_size[0]}x{expected_size[1]}")

    alpha = arr[:, :, 3]
    semi = int(np.sum((alpha > 0) & (alpha < 255)))
    if not full_bleed and not highres_aa and semi > 0:
        warns.append(f"semi_transparent_px:{semi}")

    op = alpha >= 128
    fill_ratio = float(np.mean(op))
    if fill_ratio < 0.05:
        fails.append(f"nearly_empty:{fill_ratio:.3f}")
    if not full_bleed and fill_ratio > 0.96:
        warns.append(f"keying_suspect_fill:{fill_ratio:.3f}")

    if not full_bleed and hollow_rect is None and not highres_aa and np.any(op):
        border_op = int(np.sum(op[0, :]) + np.sum(op[-1, :]) + np.sum(op[:, 0]) + np.sum(op[:, -1]))
        if border_op > 0:
            warns.append(f"touches_canvas_edge:{border_op}px")

    hollow_intrusion: int | None = None
    if hollow_rect is not None:
        x0, y0, x1, y1 = hollow_rect
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(w, x1), min(h, y1)
        if cx0 >= cx1 or cy0 >= cy1:
            fails.append(f"invalid_hollow_rect:{hollow_rect}")
        else:
            hollow_intrusion = int(np.sum(alpha[cy0:cy1, cx0:cx1] > 0))
            if hollow_intrusion > 0:
                fails.append(f"hollow_rect_intrusion:{hollow_intrusion}px")

    spill_mask = (alpha >= 32) if highres_aa else op
    if key_color is not None and np.any(spill_mask):
        kr, kg, kb = key_color
        rgb = arr[:, :, :3].astype(np.float32)
        dist = np.sqrt((rgb[:, :, 0] - kr) ** 2 + (rgb[:, :, 1] - kg) ** 2 + (rgb[:, :, 2] - kb) ** 2)
        spill = int(np.sum(spill_mask & (dist < 60.0)))
        if spill > 0:
            warns.append(f"key_ring_spill:{spill}px")

    status = "FAIL" if fails else ("WARN" if warns else "PASS")
    try:
        rel_file = str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        rel_file = str(path)

    res: dict[str, Any] = {
        "file": rel_file,
        "mode": raw_mode,
        "size": f"{w}x{h}",
        "fill_ratio": round(fill_ratio, 3),
        "semi_transparent_px": semi,
        "status": status,
        "warns": warns,
        "fails": fails,
    }
    if hollow_intrusion is not None:
        res["hollow_rect_intrusion"] = hollow_intrusion
    return res


def _norm_fg_luma(luma: np.ndarray, alpha: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(luma, dtype=np.float32)
    if not np.any(fg_mask):
        return out
    vals = luma[fg_mask]
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    norm = np.clip((luma - mu) / max(sd, 0.04) * 0.25 + 0.5, 0.0, 1.0)
    out[fg_mask] = norm[fg_mask] * alpha[fg_mask]
    return out


def _sobel_mag(img2d: np.ndarray) -> np.ndarray:
    p = np.pad(img2d, 1, mode="edge")
    gx = (-p[:-2, :-2] + p[:-2, 2:] - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]) * 0.25
    gy = (-p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]) * 0.25
    return np.sqrt(gx * gx + gy * gy)


def compute_structural_delta(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Foreground-normalized structural diff (luminance-normalized MAD + Sobel gradient MAD + alpha union diff)."""
    img_a = Image.open(path_a).convert("RGBA")
    img_b = Image.open(path_b).convert("RGBA")
    size_changed = img_a.size != img_b.size
    if size_changed:
        resample = Image.Resampling.NEAREST if max(img_a.size) <= 128 else Image.Resampling.BILINEAR
        img_b = img_b.resize(img_a.size, resample)

    a = np.array(img_a, dtype=np.float32) / 255.0
    b = np.array(img_b, dtype=np.float32) / 255.0
    a_alpha = a[:, :, 3]
    b_alpha = b[:, :, 3]
    fg_a = a_alpha > 0.02
    fg_b = b_alpha > 0.02
    fg_union = fg_a | fg_b

    if not np.any(fg_union):
        return {
            "path_a": str(path_a),
            "path_b": str(path_b),
            "size_changed": size_changed,
            "structural_delta": 0.0,
            "luma_norm_mad": 0.0,
            "sobel_grad_mad": 0.0,
            "alpha_union_mad": 0.0,
            "fg_iou": 1.0,
            "raw_rgb_mad": 0.0,
            "is_trivial_color_shift": True,
            "passes_highres": False,
            "passes_pixel": False,
        }

    fg_inter = fg_a & fg_b
    fg_iou = float(np.sum(fg_inter) / max(1, int(np.sum(fg_union))))

    luma_a = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    luma_b = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    ln_a = _norm_fg_luma(luma_a, a_alpha, fg_a)
    ln_b = _norm_fg_luma(luma_b, b_alpha, fg_b)

    grad_a = _sobel_mag(ln_a)
    grad_b = _sobel_mag(ln_b)

    luma_norm_mad = float(np.mean(np.abs(ln_a - ln_b)[fg_union]))
    sobel_grad_mad = float(np.mean(np.abs(grad_a - grad_b)[fg_union]))
    alpha_union_mad = float(np.mean(np.abs(a_alpha - b_alpha)[fg_union]))
    raw_rgb_mad = float(np.mean(np.abs(a[:, :, :3] - b[:, :, :3])[fg_union]))

    structural_delta = float(0.45 * luma_norm_mad + 0.35 * sobel_grad_mad + 0.20 * alpha_union_mad)
    is_trivial_color_shift = bool(
        (alpha_union_mad < 0.01 and luma_norm_mad < 0.025 and sobel_grad_mad < 0.025)
        or (structural_delta < 0.025 and raw_rgb_mad >= 0.015)
    )

    return {
        "path_a": str(path_a),
        "path_b": str(path_b),
        "size_changed": size_changed,
        "structural_delta": round(structural_delta, 5),
        "luma_norm_mad": round(luma_norm_mad, 5),
        "sobel_grad_mad": round(sobel_grad_mad, 5),
        "alpha_union_mad": round(alpha_union_mad, 5),
        "fg_iou": round(fg_iou, 5),
        "raw_rgb_mad": round(raw_rgb_mad, 5),
        "is_trivial_color_shift": is_trivial_color_shift,
        "passes_highres": bool(structural_delta >= 0.04 and not is_trivial_color_shift),
        "passes_pixel": bool(structural_delta >= 0.08 and not is_trivial_color_shift),
    }


def build_contact_sheet(items: list[tuple[str, Path]], out_path: Path, zoom: int = 4) -> None:
    """Create 1x + 4x Nearest contact sheet over dark and light backgrounds."""
    if not items:
        return
    cols = 4
    rows = (len(items) + cols - 1) // cols
    cell_w = 280
    cell_h = 310
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 30))
    draw = ImageDraw.Draw(sheet)

    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w, r * cell_h
        draw.rectangle([x0 + 4, y0 + 4, x0 + cell_w - 4, y0 + cell_h - 4], outline=(70, 72, 84), width=1)
        draw.text((x0 + 10, y0 + 8), label, fill=(230, 230, 240))

        img = Image.open(path).convert("RGBA")
        # Dark preview (4x nearest, capped to 192x192)
        zw = min(192, img.width * zoom)
        zh = min(192, img.height * zoom)
        scale = min(zw / img.width, zh / img.height)
        pw, ph = max(1, int(img.width * scale)), max(1, int(img.height * scale))
        zimg = img.resize((pw, ph), Image.Resampling.NEAREST)

        dark_box = Image.new("RGBA", (pw + 8, ph + 8), (28, 28, 36, 255))
        dark_box.alpha_composite(zimg, (4, 4))
        sheet.paste(dark_box.convert("RGB"), (x0 + 10, y0 + 30))

        # 1x on light background
        lx = x0 + 10
        ly = y0 + 38 + ph + 8
        if ly + img.height + 8 < y0 + cell_h:
            light_box = Image.new("RGBA", (min(120, img.width + 8), min(72, img.height + 8)), (220, 222, 230, 255))
            thumb = img.resize((min(112, img.width), min(64, img.height)), Image.Resampling.NEAREST)
            light_box.alpha_composite(thumb, (4, 4))
            sheet.paste(light_box.convert("RGB"), (lx, ly))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def process_board(use_aether_rmbg: bool = False, pixel_size: int = 48) -> list[dict[str, Any]]:
    env = load_env(ROOT / ".env")
    src_dir = ART_SRC / "concepts" / "board"
    out_dir = GAME_ASSETS / "board"
    out_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = [
        {"name": "board_bg", "size": (1920, 1080), "full_bleed": True, "pixel": False},
        {"name": "tile_normal", "size": (pixel_size, pixel_size), "full_bleed": True, "pixel": True, "colors": 24, "inset_pct": 0.035},
        {"name": "tile_rosette", "size": (pixel_size, pixel_size), "full_bleed": True, "pixel": True, "colors": 32, "inset_pct": 0.035, "sat": 1.12, "contrast": 1.08},
        {"name": "token_wall", "size": (pixel_size, pixel_size), "full_bleed": False, "pixel": True, "colors": 24, "pad": 2, "tol": 42.0, "outline": True},
        {"name": "token_fake_rosette_player", "size": (pixel_size, pixel_size), "full_bleed": False, "pixel": True, "colors": 24, "pad": 2, "tol": 42.0, "sat": 1.45, "contrast": 1.18, "tint": (0.85, 1.15, 1.25), "outline": True},
        {"name": "token_fake_rosette_enemy", "size": (pixel_size, pixel_size), "full_bleed": False, "pixel": True, "colors": 24, "pad": 2, "tol": 42.0, "sat": 1.45, "contrast": 1.22, "tint": (1.28, 0.85, 0.85), "outline": True},
        {"name": "dice_0", "size": (32, 32), "full_bleed": False, "pixel": True, "colors": 20, "pad": 2, "tol": 42.0, "outline": True},
        {"name": "dice_1", "size": (32, 32), "full_bleed": False, "pixel": True, "colors": 20, "pad": 2, "tol": 42.0, "outline": True},
        {"name": "icon_seed", "size": (48, 48), "full_bleed": False, "pixel": True, "colors": 24, "pad": 2, "tol": 42.0, "sat": 1.25, "contrast": 1.28, "outline": True},
        {"name": "fx_brewer_buff", "size": (48, 48), "full_bleed": False, "pixel": True, "colors": 24, "pad": 2, "tol": 48.0, "sat": 1.35, "contrast": 1.28, "outline": True},
        {"name": "fx_brewer_debuff", "size": (48, 48), "full_bleed": False, "pixel": True, "colors": 24, "pad": 2, "tol": 48.0, "sat": 1.25, "contrast": 1.22, "outline": True, "min_comp": 12},
        {"name": "outline_hover", "size": (pixel_size, pixel_size), "full_bleed": False, "pixel": True, "procedural_hover": True},
    ]

    qa_results: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    for sp in specs:
        name = sp["name"]
        out_path = out_dir / f"{name}.png"
        if sp.get("procedural_hover"):
            tw, th = sp["size"]
            snapped = make_symmetric_hover_frame(tw)
            snapped.save(out_path)
            contact_items.append((f"{name} ({tw}x{th})", out_path))
            hollow = (8, 8, tw - 8, th - 8) if tw >= 48 else None
            qa_results.append(qa_asset(out_path, sp["size"], full_bleed=False, hollow_rect=hollow))
            continue

        src = None
        for ext in (".png", ".jpeg", ".jpg"):
            cand = src_dir / f"{name}{ext}"
            if cand.exists():
                src = cand
                break
        if src is None:
            qa_results.append({"file": f"game/assets/board/{name}.png", "status": "FAIL", "fails": ["missing_concept"]})
            continue

        if not sp["pixel"]:
            img = Image.open(src).convert("RGBA").resize(sp["size"], Image.Resampling.LANCZOS)
            img.save(out_path)
        else:
            work_src = src
            if use_aether_rmbg and not sp["full_bleed"]:
                raw_export = ART_SRC / "raw_exports" / f"{name}_rmbg.png"
                if not raw_export.exists():
                    work_src = aether_remove_bg(src, raw_export, env)
                else:
                    work_src = raw_export
                rgba = Image.open(work_src).convert("RGBA")
            elif sp["full_bleed"]:
                rgba = Image.open(work_src).convert("RGBA")
                inset = sp.get("inset_pct", 0.0)
                if inset > 0.0:
                    w0, h0 = rgba.size
                    dx, dy = int(w0 * inset), int(h0 * inset)
                    rgba = rgba.crop((dx, dy, w0 - dx, h0 - dy))
            else:
                rgba = key_border_flood(Image.open(work_src), tol=sp.get("tol", 42.0), hollow_center=sp.get("hollow", False))

            tw, th = sp["size"]
            snapped = crop_and_pad(rgba, tw, th, pad=sp.get("pad", 2), full_bleed=sp["full_bleed"])
            if sp.get("sat", 1.0) != 1.0 or sp.get("contrast", 1.0) != 1.0 or sp.get("tint", (1.0, 1.0, 1.0)) != (1.0, 1.0, 1.0):
                snapped = boost_color(snapped, sat=sp.get("sat", 1.0), contrast=sp.get("contrast", 1.0), tint=sp.get("tint", (1.0, 1.0, 1.0)))
            snapped = quantize_no_dither(snapped, colors=sp.get("colors", 24))
            if not sp["full_bleed"]:
                snapped = cleanup_lone_pixels(snapped, min_component=sp.get("min_comp", 4))
                if sp.get("outline"):
                    snapped = add_pixel_outline(snapped)
            snapped.save(out_path)
            contact_items.append((f"{name} ({tw}x{th})", out_path))

        qa_results.append(
            qa_asset(
                out_path,
                sp["size"],
                full_bleed=sp["full_bleed"],
                highres_aa=(not sp["pixel"]),
            )
        )

    build_contact_sheet(contact_items, ART_SRC / "qa" / f"board_{pixel_size}px_contact.png")
    (ART_SRC / "qa" / f"board_{pixel_size}px_qa.json").write_text(json.dumps(qa_results, indent=2, ensure_ascii=False), encoding="utf-8")
    return qa_results


def process_pieces(pixel_size: int = 48) -> list[dict[str, Any]]:
    src_dir = ART_SRC / "concepts" / "pieces"
    out_dir = GAME_ASSETS / "pieces"
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = ["unclassed", "mason", "brewer", "diviner", "priest", "warrior", "farmer", "scribe"]
    qa_results: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []

    for faction in ("player", "enemy"):
        for cls in classes:
            name = f"{faction}_{cls}"
            src = None
            for ext in (".png", ".jpeg", ".jpg"):
                cand = src_dir / f"{name}{ext}"
                if cand.exists():
                    src = cand
                    break
            if src is None:
                continue

            img = Image.open(src).convert("RGBA")
            # Detect key color from corners
            arr = np.array(img, dtype=np.float32)
            corners = np.array([arr[4, 4, :3], arr[4, -5, :3], arr[-5, 4, :3], arr[-5, -5, :3]])
            med = np.median(corners, axis=0)
            if med[0] > 180 and med[2] > 180 and med[1] < 90:
                kcol: tuple[int, int, int] | None = (255, 0, 255)
                keyed = key_chroma(img, kcol)
            elif med[1] > 180 and med[0] < 90 and med[2] < 90:
                kcol = (0, 255, 0)
                keyed = key_chroma(img, kcol)
            elif arr[4, 4, 3] < 20:
                kcol = None
                keyed = img
            else:
                kcol = None
                keyed = key_border_flood(img, tol=42.0)

            snapped = crop_and_pad(keyed, pixel_size, pixel_size, pad=2, full_bleed=False)
            snapped = quantize_no_dither(snapped, colors=32)
            snapped = cleanup_lone_pixels(snapped, min_component=4)
            snapped = add_pixel_outline(snapped)
            out_path = out_dir / f"{name}.png"
            snapped.save(out_path)
            contact_items.append((f"{name} ({pixel_size}x{pixel_size})", out_path))
            qa_results.append(qa_asset(out_path, (pixel_size, pixel_size), full_bleed=False, key_color=kcol))

    build_contact_sheet(contact_items, ART_SRC / "qa" / f"pieces_{pixel_size}px_contact.png")
    (ART_SRC / "qa" / f"pieces_{pixel_size}px_qa.json").write_text(json.dumps(qa_results, indent=2, ensure_ascii=False), encoding="utf-8")
    return qa_results


def standardize_portrait_rgba(
    img: Image.Image,
    target_size: tuple[int, int] = (800, 1080),
    bottom_margin: int = 24,
    side_margin: int = 24,
    top_margin: int = 24,
    despill_edge: bool = True,
    protect_boxes: list[tuple[int, int, int, int]] | None = None,
) -> Image.Image:
    """Standardize transparent portrait onto target_size (32-bit RGBA) with premultiplied LANCZOS resize."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    arr[arr[:, :, 3] <= 0.0, :3] = 0.0
    ys, xs = np.where(arr[:, :, 3] >= 16.0)
    target_w, target_h = target_size
    if len(xs) == 0 or len(ys) == 0:
        return Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))

    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop_arr = arr[y0:y1, x0:x1]
    cw, ch = x1 - x0, y1 - y0
    avail_w = max(1, target_w - 2 * side_margin)
    avail_h = max(1, target_h - top_margin - bottom_margin)
    scale = min(avail_w / cw, avail_h / ch)
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    # Premultiplied alpha LANCZOS resize in float32 prevents (0,255,0) edge bleed & dark quantization banding
    a = crop_arr[:, :, 3] / 255.0
    premul_r = Image.fromarray(crop_arr[:, :, 0] * a, mode="F").resize((nw, nh), Image.Resampling.LANCZOS)
    premul_g = Image.fromarray(crop_arr[:, :, 1] * a, mode="F").resize((nw, nh), Image.Resampling.LANCZOS)
    premul_b = Image.fromarray(crop_arr[:, :, 2] * a, mode="F").resize((nw, nh), Image.Resampling.LANCZOS)
    alpha_r = Image.fromarray(a, mode="F").resize((nw, nh), Image.Resampling.LANCZOS)

    ra = np.clip(np.array(alpha_r, dtype=np.float32), 0.0, 1.0)
    pr = np.clip(np.array(premul_r, dtype=np.float32), 0.0, 255.0)
    pg = np.clip(np.array(premul_g, dtype=np.float32), 0.0, 255.0)
    pb = np.clip(np.array(premul_b, dtype=np.float32), 0.0, 255.0)

    out_a = np.round(ra * 255.0).astype(np.uint8)
    alive = out_a > 0
    safe_ra = np.where(alive, np.maximum(ra, 1.0 / 255.0), 1.0)
    out_rgb = np.zeros((nh, nw, 3), dtype=np.float32)
    out_rgb[:, :, 0] = np.where(alive, np.clip(pr / safe_ra, 0.0, 255.0), 0.0)
    out_rgb[:, :, 1] = np.where(alive, np.clip(pg / safe_ra, 0.0, 255.0), 0.0)
    out_rgb[:, :, 2] = np.where(alive, np.clip(pb / safe_ra, 0.0, 255.0), 0.0)

    if despill_edge:
        prot = np.zeros((nh, nw), dtype=bool)
        if protect_boxes:
            sx = nw / float(cw)
            sy = nh / float(ch)
            for bx0, by0, bx1, by1 in protect_boxes:
                px0 = max(0, int(np.floor((bx0 - x0) * sx)))
                py0 = max(0, int(np.floor((by0 - y0) * sy)))
                px1 = min(nw, int(np.ceil((bx1 - x0) * sx)))
                py1 = min(nh, int(np.ceil((by1 - y0) * sy)))
                if px0 < px1 and py0 < py1:
                    prot[py0:py1, px0:px1] = True

        max_rb = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 2])
        edge_fringe = alive & (~prot) & (out_a < 255) & (out_rgb[:, :, 1] > max_rb + 10.0)
        interior_spill = alive & (~prot) & (out_rgb[:, :, 1] > max_rb + 18.0) & (out_rgb[:, :, 1] > 72.0)
        clamp_mask = edge_fringe | interior_spill
        out_rgb[clamp_mask, 1] = max_rb[clamp_mask] + 6.0

    out_rgb[~alive] = 0.0
    resized_arr = np.concatenate([np.round(out_rgb).astype(np.uint8), out_a[:, :, None]], axis=2)
    resized = Image.fromarray(resized_arr, "RGBA")

    canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    ox = (target_w - nw) // 2
    oy = target_h - bottom_margin - nh
    canvas.paste(resized, (ox, oy))
    return canvas


def process_portraits() -> list[dict[str, Any]]:
    src_dir = ART_SRC / "concepts" / "portraits"
    qa_results: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Path]] = []
    if not src_dir.exists():
        return qa_results

    for src in sorted(src_dir.iterdir()):
        if src.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        stem = src.stem  # e.g. mason_stage_0 or goblin_squad
        if stem == "goblin_squad":
            boss_id = "goblin_squad"
            stage_name = "goblin_squad"
            target_size = (960, 1080)
            out_path = GAME_ASSETS / "portraits" / "goblin_squad.png"
            label = "goblin_squad"
        elif "_stage_" in stem:
            boss_id, stage_num = stem.split("_stage_", 1)
            stage_name = f"stage_{stage_num}"
            target_size = (800, 1080)
            out_path = GAME_ASSETS / "portraits" / boss_id / f"{stage_name}.png"
            label = f"{boss_id}/{stage_name}"
        else:
            boss_id, stage_name = stem, "stage_0"
            target_size = (800, 1080)
            out_path = GAME_ASSETS / "portraits" / boss_id / f"{stage_name}.png"
            label = f"{boss_id}/{stage_name}"

        img = Image.open(src).convert("RGBA")
        arr = np.array(img, dtype=np.float32)
        corners = np.array([arr[4, 4, :3], arr[4, -5, :3], arr[-5, 4, :3], arr[-5, -5, :3]])
        med = np.median(corners, axis=0)
        if med[0] > 180 and med[2] > 180 and med[1] < 90:
            kcol: tuple[int, int, int] | None = (255, 0, 255)
            keyed = key_chroma(img, kcol, tol=72.0)
        elif med[1] > 180 and med[0] < 90 and med[2] < 90:
            kcol = (0, 255, 0)
            keyed = key_chroma(img, kcol, tol=72.0)
        elif arr[4, 4, 3] < 20:
            kcol = None
            keyed = img
        else:
            kcol = None
            keyed = key_border_flood(img, tol=42.0)

        canvas = standardize_portrait_rgba(
            keyed,
            target_size=target_size,
            bottom_margin=24,
            despill_edge=(kcol == (0, 255, 0)),
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, optimize=True)
        contact_items.append((label, out_path))
        qa_results.append(qa_asset(out_path, target_size, full_bleed=False, key_color=kcol, highres_aa=True))

    build_contact_sheet(contact_items, ART_SRC / "qa" / "portraits_contact.png", zoom=1)
    (ART_SRC / "qa" / "portraits_qa.json").write_text(json.dumps(qa_results, indent=2, ensure_ascii=False), encoding="utf-8")
    return qa_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", choices=["board", "pieces", "portraits", "all"])
    parser.add_argument("--size", type=int, default=64, choices=[48, 64])
    parser.add_argument("--aether-rmbg", action="store_true")
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.target in ("board", "all"):
        out["board"] = process_board(use_aether_rmbg=args.aether_rmbg, pixel_size=args.size)
    if args.target in ("pieces", "all"):
        out["pieces"] = process_pieces(pixel_size=args.size)
    if args.target in ("portraits", "all"):
        out["portraits"] = process_portraits()
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
