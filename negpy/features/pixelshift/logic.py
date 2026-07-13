"""Pixel-shift burst combine.

Reconstructs a full-resolution image from a burst of sub-pixel-shifted RAW
captures (e.g. a Fuji X-T5 IBIS pixel-shift burst) by registering every frame
and drizzling its *real* CFA photosite samples onto the native grid — no
per-frame demosaic. That is the entire point of pixel shift: across the
sub-pixel-shifted burst, every native pixel position ends up with a genuine
measurement rather than an interpolated one.

Two capture shapes:
  - white burst    — one broadband burst; every photosite is lit each frame, so
                     each frame's R/G/B sites all carry real colour samples
                     (`combine_white_stack`).
  - tricolor burst — three narrowband (LED) bursts; each burst only lights its
                     own CFA positions, so each burst reconstructs one channel
                     plane, and the three planes are cross-registered (each
                     burst only registers to its own frame 0, so the three
                     drift relative to each other) and stacked
                     (`combine_tricolor_stack`).

Registration is measured on demosaiced luma via phase correlation — raw-plane
correlation is unreliable under CFA modulation — but only the plane *values*
come from the raw photosite samples, never from demosaic interpolation.

Scope: this path targets Fujifilm pixel-shift bursts and has only been tested
against the X-T5 (X-Trans 6x6, 20-frame PIXEL SHIFT MULTI SHOT). The math is
CFA-pattern-generic (`_cfa_color_index` reads the pattern from the file), but
other bodies' bursts are unverified.
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np
import rawpy

from negpy.features.pixelshift.models import PixelShiftConfig

_PATH_SEP = ";"


def split_paths(value: str) -> List[str]:
    """Semicolon-joined path list -> list of non-empty paths."""
    return [p for p in value.split(_PATH_SEP) if p]


def join_paths(paths: Sequence[str]) -> str:
    return _PATH_SEP.join(paths)


# ── RAW access ────────────────────────────────────────────────────────────────


def _read_cfa(path: str) -> Tuple[np.ndarray, dict]:
    with rawpy.imread(path) as raw:
        pattern = raw.raw_pattern
        assert pattern is not None, f"{path}: no CFA pattern (not a mosaiced sensor)"
        meta = {
            "black_level": float(raw.black_level_per_channel[0]),
            "white_level": float(raw.white_level),
            "color_desc": raw.color_desc.decode(),
            "raw_pattern": pattern.tolist(),
        }
        cfa = raw.raw_image_visible.copy().astype(np.uint16)
    return cfa, meta


def _read_cfa_and_luma(path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    """From a single file open, return (raw CFA uint16, demosaiced full-res luma,
    meta). The CFA carries the real per-photosite samples used for
    reconstruction; the luma is only for sub-pixel registration."""
    with rawpy.imread(path) as raw:
        cfa = raw.raw_image_visible.copy().astype(np.uint16)
        pattern = raw.raw_pattern
        assert pattern is not None, f"{path}: no CFA pattern (not a mosaiced sensor)"
        meta = {
            "black_level": float(raw.black_level_per_channel[0]),
            "white_level": float(raw.white_level),
            "color_desc": raw.color_desc.decode(),
            "raw_pattern": pattern.tolist(),
        }
        rgb = raw.postprocess(
            half_size=False,
            no_auto_bright=True,
            output_bps=16,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.raw,
            no_auto_scale=True,
        )
    return cfa, rgb.astype(np.float32).mean(axis=2), meta


def _read_linear_luma(path: str) -> np.ndarray:
    """Full-resolution demosaiced luma with no white balance/auto brightness, for
    a registration reference (used once, ahead of the burst loop)."""
    with rawpy.imread(path) as raw:
        rgb = raw.postprocess(
            half_size=False,
            no_auto_bright=True,
            output_bps=16,
            user_wb=[1.0, 1.0, 1.0, 1.0],
            gamma=(1, 1),
            output_color=rawpy.ColorSpace.raw,
            no_auto_scale=True,
        )
    return rgb.astype(np.float32).mean(axis=2)


# ── Registration ─────────────────────────────────────────────────────────────


def _phase_shift(ref_F: np.ndarray, img: np.ndarray) -> Tuple[float, float]:
    """Sub-pixel shift (dy, dx) of *img* relative to the reference whose FFT is
    *ref_F*, via phase correlation with parabolic peak interpolation."""
    G = np.fft.fft2(img)
    R = ref_F * np.conj(G)
    R /= np.abs(R) + 1e-9
    cc = np.abs(np.fft.ifft2(R))
    py, px = np.unravel_index(int(np.argmax(cc)), cc.shape)

    def parabolic(a, i, n):
        im, ip = (i - 1) % n, (i + 1) % n
        denom = a[im] - 2 * a[i] + a[ip]
        return 0.0 if denom == 0 else 0.5 * (a[im] - a[ip]) / denom

    ny, nx = cc.shape
    dy = py + parabolic(cc[:, px], py, ny)
    dx = px + parabolic(cc[py, :], px, nx)
    if dy > ny / 2:
        dy -= ny
    if dx > nx / 2:
        dx -= nx
    return dy, dx


def _prep_ref(luma: np.ndarray, crop: int = 1024) -> Tuple[np.ndarray, tuple]:
    """FFT of a centre crop of *luma*, for repeated phase-correlation against it."""
    h, w = luma.shape
    cy, cx = h // 2, w // 2
    s = min(crop, h // 2, w // 2)
    sl = (slice(cy - s, cy + s), slice(cx - s, cx + s))
    c = luma[sl].astype(np.float32)
    c = c - c.mean()
    return np.fft.fft2(c), sl


def _shift_vs_ref(ref_F: np.ndarray, sl: tuple, luma: np.ndarray) -> Tuple[float, float]:
    """Sub-pixel shift (dy, dx) of *luma* relative to the reference FFT *ref_F*."""
    c = luma[sl].astype(np.float32)
    c = c - c.mean()
    return _phase_shift(ref_F, c)


def _fourier_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a 2-D float image by (dy, dx) via a Fourier phase ramp."""
    ny, nx = img.shape
    ky = np.fft.fftfreq(ny).reshape(-1, 1)
    kx = np.fft.fftfreq(nx).reshape(1, -1)
    ramp = np.exp(-2j * np.pi * (ky * dy + kx * dx))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * ramp)).astype(np.float32)


def _register_plane_to(ref: np.ndarray, plane: np.ndarray, crop: int = 512) -> np.ndarray:
    """Sub-pixel align *plane* onto *ref* (same shape) and return the shifted plane.

    Used to cross-register the R/G/B colour planes of a tricolor pixel-shift
    combine, which each came from a separately registered burst and so drift
    relative to one another (the rig settles between the R, G and B bursts).
    Correlating the *combined planes* (not frame-0 luma) is essential: a
    red-lit and a blue-lit frame are different dye layers and too dissimilar to
    correlate, but the assembled planes share scene edges and register cleanly.
    """
    h, w = ref.shape
    cy, cx = h // 2, w // 2
    s = min(crop, h // 2, w // 2)
    sl = (slice(cy - s, cy + s), slice(cx - s, cx + s))
    a = ref[sl].astype(np.float32)
    a = a - a.mean()
    b = plane[sl].astype(np.float32)
    b = b - b.mean()
    dy, dx = _phase_shift(np.fft.fft2(a), b)
    if dy == 0.0 and dx == 0.0:
        return plane
    return _fourier_shift(plane, dy, dx)


# ── CFA colour map + hole fill ───────────────────────────────────────────────


def _cfa_color_index(meta: dict, h: int, w: int) -> np.ndarray:
    """Per-photosite colour index map (0=R,1=G,2=B) tiled over the CFA period."""
    pat = np.array(meta["raw_pattern"])
    desc = meta["color_desc"]
    ph, pw = pat.shape
    ch_of = {"R": 0, "G": 1, "B": 2}
    tile = np.array([[ch_of[desc[pat[r, c]]] for c in range(pw)] for r in range(ph)])
    return np.tile(tile, (h // ph + 1, w // pw + 1))[:h, :w]


def _fill_holes_plane(plane: np.ndarray, filled: np.ndarray, max_iter: int = 32) -> None:
    """In-place hole fill of a single 2-D plane by iterative 4-neighbour averaging."""
    holes = ~filled
    for _ in range(max_iter):
        if not holes.any():
            break
        s = np.zeros_like(plane)
        n = np.zeros_like(plane)
        for sh in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rolled = np.roll(plane, sh, axis=(0, 1))
            rmask = np.roll(~holes, sh, axis=(0, 1))
            s += np.where(rmask, rolled, 0.0)
            n += rmask
        fillable = holes & (n > 0)
        plane[fillable] = s[fillable] / n[fillable]
        holes &= ~fillable


def _fill_holes(rgb: np.ndarray, filled: np.ndarray, max_iter: int = 32) -> None:
    for ch in range(3):
        _fill_holes_plane(rgb[..., ch], filled[..., ch], max_iter)


def _scale_to_uint16(plane: np.ndarray, black_level: float, white_level: float) -> np.ndarray:
    """Rescale a black-subtracted raw-ADU plane/stack into NegPy's normal decode
    domain: 16-bit, `output_color=raw`, `gamma=(1,1)` — i.e. the same convention
    as `ImageProcessor._decode_sensor_rgb`'s `output_bps=16` scaling."""
    span = max(white_level - black_level, 1.0)
    scaled = plane.astype(np.float32) * (65535.0 / span)
    return np.clip(scaled, 0, 65535).astype(np.uint16)


# ── Drizzle core (pure — no RAW I/O, so it's directly unit-testable) ────────


def drizzle_white(
    frames: Iterable[Tuple[np.ndarray, Tuple[float, float]]],
    color_index: np.ndarray,
    black_level: float,
) -> np.ndarray:
    """Drizzle every frame's real CFA samples onto the native grid, all three
    channels at once (white-light burst: every photosite is lit each frame).

    `frames` yields (cfa, (dy, dx)) pairs — the shift is relative to frame 0
    (frame 0 is (0, 0)), in the convention `frame_i(p) ~= frame_0(p + shift)`.
    Taking an iterable (not a list) keeps only one full-res CFA resident at a
    time — a 20-frame X-T5 burst held as a list would be ~1.6 GB on its own.
    `color_index` is the per-photosite colour map (0=R, 1=G, 2=B) from
    `_cfa_color_index`.

    Returns a filled H x W x 3 float32 stack (raw ADU units, black-subtracted).
    """
    h, w = color_index.shape
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()
    cidx_map = color_index.ravel()

    a1 = np.zeros((h * w, 3), np.float64)
    c1 = np.zeros((h * w, 3), np.float64)

    for cfa, (dy, dx) in frames:
        vals = (cfa.astype(np.float64).ravel() - black_level).clip(0)
        oy = np.rint(rr + dy).astype(np.int64)
        ox = np.rint(cc + dx).astype(np.int64)
        ok = (oy >= 0) & (oy < h) & (ox >= 0) & (ox < w)
        flat = oy[ok] * w + ox[ok]
        ci = cidx_map[ok]
        np.add.at(a1, (flat, ci), vals[ok])
        np.add.at(c1, (flat, ci), 1.0)

    stack = np.divide(a1, c1, out=np.zeros_like(a1), where=c1 > 0).reshape(h, w, 3)
    _fill_holes(stack, (c1 > 0).reshape(h, w, 3))
    return stack.astype(np.float32)


def drizzle_channel(
    frames: Iterable[Tuple[np.ndarray, Tuple[float, float]]],
    channel_mask: np.ndarray,
    black_level: float,
) -> np.ndarray:
    """Drizzle every frame's real CFA samples of one channel onto the native grid
    (narrowband burst: only that channel's photosites carry signal).

    `channel_mask` is a boolean H x W map of the target channel's CFA positions
    (`_cfa_color_index(...) == ch_idx`). Same frame/shift convention (and same
    one-frame-resident memory rationale) as `drizzle_white`.

    Returns a filled H x W float32 plane (raw ADU units, black-subtracted).
    """
    h, w = channel_mask.shape
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    rr = rr.ravel()
    cc = cc.ravel()
    smask = channel_mask.ravel()

    a1 = np.zeros(h * w, np.float64)
    c1 = np.zeros(h * w, np.float64)

    for cfa, (dy, dx) in frames:
        vals = (cfa.astype(np.float64).ravel() - black_level).clip(0)
        oy = np.rint(rr + dy).astype(np.int64)
        ox = np.rint(cc + dx).astype(np.int64)
        ok = smask & (oy >= 0) & (oy < h) & (ox >= 0) & (ox < w)
        flat = oy[ok] * w + ox[ok]
        np.add.at(a1, flat, vals[ok])
        np.add.at(c1, flat, 1.0)

    plane = np.divide(a1, c1, out=np.zeros_like(a1), where=c1 > 0).reshape(h, w)
    _fill_holes_plane(plane, (c1 > 0).reshape(h, w))
    return plane.astype(np.float32)


# ── Combine: white-light burst (RAW I/O + registration around drizzle_white) ─


def _iter_registered_frames(
    paths: Sequence[str], cfa0: np.ndarray, ref_F: np.ndarray, sl: tuple
) -> Iterator[Tuple[np.ndarray, Tuple[float, float]]]:
    """Yield (cfa, shift-vs-frame-0) for each burst frame, reading and
    registering lazily so only one frame is resident at a time."""
    yield cfa0, (0.0, 0.0)
    for path in paths[1:]:
        cfa, luma, _ = _read_cfa_and_luma(path)
        yield cfa, _shift_vs_ref(ref_F, sl, luma)


def _combine_white_native(paths: Sequence[str]) -> Tuple[np.ndarray, dict]:
    cfa0, luma0, meta0 = _read_cfa_and_luma(paths[0])
    h, w = cfa0.shape
    color_index = _cfa_color_index(meta0, h, w)
    ref_F, sl = _prep_ref(luma0)
    del luma0
    stack = drizzle_white(_iter_registered_frames(paths, cfa0, ref_F, sl), color_index, meta0["black_level"])
    return stack, meta0


def combine_white_stack(paths: Sequence[str]) -> Tuple[np.ndarray, dict]:
    """Combine a white-light pixel-shift burst into full-resolution linear RGB.

    Args:
      paths — burst frame paths in capture order, frame 0 first.

    Returns (rgb uint16 H x W x 3, meta) where meta is compatible with the
    `output_color=raw, gamma=(1,1), output_bps=16` convention used everywhere
    else in NegPy's decode path (`black_level=0`, `white_level=65535`).
    """
    if len(paths) < 2:
        raise ValueError(f"pixel-shift burst needs >=2 frames, got {len(paths)}")
    rgb, meta0 = _combine_white_native(paths)
    out = _scale_to_uint16(rgb, meta0["black_level"], meta0["white_level"])
    meta = {"black_level": 0.0, "white_level": 65535.0, "n_frames": len(paths)}
    return out, meta


# ── Combine: one narrowband channel burst (RAW I/O + registration around drizzle_channel) ─


def _combine_channel_plane(paths: Sequence[str], channel: str) -> Tuple[np.ndarray, dict]:
    ch_idx = {"R": 0, "G": 1, "B": 2}[channel.upper()[0]]

    cfa0, meta0 = _read_cfa(paths[0])
    h, w = cfa0.shape
    channel_mask = _cfa_color_index(meta0, h, w) == ch_idx

    # Registration reference: frame 0's demosaiced full-res luma. Full-res
    # registration roughly halves the sub-pixel error versus a half-res measure.
    luma0 = _read_linear_luma(paths[0])
    ref_F, sl = _prep_ref(luma0)
    del luma0

    plane = drizzle_channel(_iter_registered_frames(paths, cfa0, ref_F, sl), channel_mask, meta0["black_level"])
    return plane, meta0


def combine_tricolor_stack(r_paths: Sequence[str], g_paths: Sequence[str], b_paths: Sequence[str]) -> Tuple[np.ndarray, dict]:
    """Combine three narrowband pixel-shift bursts (one per LED colour) into a
    single full-resolution linear RGB image.

    Each burst reconstructs its own channel plane via `_combine_channel_plane`;
    the three planes are then cross-registered (each burst only registered to
    its own frame 0, so they drift relative to one another) and stacked.
    """
    for name, srcs in (("red", r_paths), ("green", g_paths), ("blue", b_paths)):
        if len(srcs) < 2:
            raise ValueError(f"pixel-shift tricolor needs >=2 frames per channel; {name} has {len(srcs)}")

    r_plane, m0 = _combine_channel_plane(r_paths, "R")
    g_plane, mg = _combine_channel_plane(g_paths, "G")
    b_plane, mb = _combine_channel_plane(b_paths, "B")

    g_plane = _register_plane_to(r_plane, g_plane)
    b_plane = _register_plane_to(r_plane, b_plane)

    h = min(r_plane.shape[0], g_plane.shape[0], b_plane.shape[0])
    w = min(r_plane.shape[1], g_plane.shape[1], b_plane.shape[1])

    r16 = _scale_to_uint16(r_plane[:h, :w], m0["black_level"], m0["white_level"])
    g16 = _scale_to_uint16(g_plane[:h, :w], mg["black_level"], mg["white_level"])
    b16 = _scale_to_uint16(b_plane[:h, :w], mb["black_level"], mb["white_level"])
    rgb = np.stack([r16, g16, b16], axis=-1)

    meta = {
        "black_level": 0.0,
        "white_level": 65535.0,
        "n_frames": [len(r_paths), len(g_paths), len(b_paths)],
    }
    return rgb, meta


# ── Burst grouping (asset discovery) ────────────────────────────────────────


def group_bursts(paths: Sequence[str], burst_size: int) -> List[List[str]]:
    """Chunk consecutive (filename-sorted) files into fixed-size bursts, for the
    white-light pixel-shift mode. A short trailing chunk (< burst_size) is
    dropped -- it can't be combined."""
    bursts = []
    for i in range(0, len(paths), burst_size):
        chunk = list(paths[i : i + burst_size])
        if len(chunk) == burst_size:
            bursts.append(chunk)
    return bursts


def group_channel_bursts(items: Sequence[Tuple[str, int]], burst_size: int) -> List[Dict[str, List[str]]]:
    """Group classified (path, channel) pairs -- sorted by filename, capture
    order -- into tricolor bursts for the rgb pixel-shift mode.

    Consecutive files sharing a dominant channel form one run (one burst); three
    consecutive runs of `burst_size` each, covering all of R/G/B, form one
    tricolor asset. A run that doesn't match `burst_size`, or a triple that
    doesn't cover all three channels, is dropped -- it can't be combined.
    """
    runs: List[Tuple[int, List[str]]] = []
    for path, ch in items:
        if runs and runs[-1][0] == ch:
            runs[-1][1].append(path)
        else:
            runs.append((ch, [path]))

    assets = []
    i = 0
    while i + 3 <= len(runs):
        triple = runs[i : i + 3]
        if all(len(paths) == burst_size for _, paths in triple) and {c for c, _ in triple} == {0, 1, 2}:
            by_channel = {c: paths for c, paths in triple}
            assets.append({"red": by_channel[0], "green": by_channel[1], "blue": by_channel[2]})
            i += 3
        else:
            i += 1
    return assets


# ── Identity token (source_hash contribution) ───────────────────────────────


def _paths_signature(paths: Sequence[str]) -> str:
    parts = []
    for p in paths:
        try:
            parts.append(f"{p}:{os.path.getmtime(p)}")
        except OSError:
            return ""
    return "|".join(parts)


def pixelshift_token(config: PixelShiftConfig) -> str:
    """Identity of the active burst, folded into the render source hash. Empty
    when inactive or a referenced file is missing (mirrors `rgbscan_token`)."""
    if not config.active:
        return ""
    burst = split_paths(config.burst_paths)
    if not burst:
        return ""
    sig = _paths_signature(burst)
    if not sig:
        return ""
    token = f"|ps:{config.mode}:{sig}"
    if config.mode == "rgb":
        green = split_paths(config.green_paths)
        blue = split_paths(config.blue_paths)
        if not green or not blue:
            return ""
        gsig = _paths_signature(green)
        bsig = _paths_signature(blue)
        if not gsig or not bsig:
            return ""
        token += f":g{gsig}:b{bsig}"
    return token
