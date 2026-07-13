from dataclasses import replace

import numpy as np
import pytest

from negpy.domain.models import WorkspaceConfig
from negpy.features.pixelshift.logic import (
    _cfa_color_index,
    _fill_holes_plane,
    _phase_shift,
    _register_plane_to,
    _scale_to_uint16,
    drizzle_channel,
    drizzle_white,
    group_bursts,
    group_channel_bursts,
    join_paths,
    pixelshift_token,
    split_paths,
)
from negpy.features.pixelshift.models import PixelShiftConfig


def test_split_join_paths_roundtrip():
    paths = ["/a/one.raf", "/a/two.raf", "/a/three.raf"]
    joined = join_paths(paths)
    assert split_paths(joined) == paths


def test_split_paths_drops_empties():
    assert split_paths("") == []
    assert split_paths(";;") == []


def test_scale_to_uint16_maps_full_span_to_max():
    plane = np.array([0.0, 500.0, 1000.0], dtype=np.float32)
    out = _scale_to_uint16(plane, black_level=0.0, white_level=1000.0)
    assert out.dtype == np.uint16
    assert out[0] == 0
    assert out[-1] == 65535
    assert 32000 < out[1] < 33500


def test_scale_to_uint16_clips_above_span():
    plane = np.array([2000.0], dtype=np.float32)
    out = _scale_to_uint16(plane, black_level=0.0, white_level=1000.0)
    assert out[0] == 65535


def _texture(h=64, w=64, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.random((h, w), dtype=np.float32)
    return base


def test_phase_shift_recovers_integer_translation():
    # _phase_shift's convention (matching the combine loop): img(p) ~= ref(p + shift).
    # np.roll(ref, 3, axis=0) sets shifted[p] = ref[p - 3], i.e. shift = -3.
    ref = _texture()
    shifted = np.roll(ref, shift=(3, -2), axis=(0, 1))
    ref_c = ref - ref.mean()
    ref_F = np.fft.fft2(ref_c)
    dy, dx = _phase_shift(ref_F, shifted - shifted.mean())
    assert abs(dy - (-3.0)) < 0.2
    assert abs(dx - 2.0) < 0.2


def test_register_plane_to_aligns_shifted_plane():
    ref = _texture()
    shifted = np.roll(ref, shift=(2, 1), axis=(0, 1)).astype(np.float32)
    aligned = _register_plane_to(ref, shifted)
    sl = (slice(8, -8), slice(8, -8))
    err_aligned = np.abs(aligned[sl] - ref[sl]).mean()
    err_raw = np.abs(shifted[sl] - ref[sl]).mean()
    assert err_aligned < err_raw * 0.5


def test_fill_holes_plane_fills_interior_gap():
    plane = np.ones((10, 10), dtype=np.float32) * 5.0
    filled = np.ones((10, 10), dtype=bool)
    plane[5, 5] = 0.0
    filled[5, 5] = False
    _fill_holes_plane(plane, filled)
    assert plane[5, 5] == pytest.approx(5.0)


def test_cfa_color_index_bayer_rggb():
    meta = {"raw_pattern": [[0, 1], [3, 2]], "color_desc": "RGBG"}
    idx = _cfa_color_index(meta, 4, 4)
    assert idx.shape == (4, 4)
    assert idx[0, 0] == 0  # R
    assert idx[0, 1] == 1  # G
    assert idx[1, 0] == 1  # G2 -> green index
    assert idx[1, 1] == 2  # B


def _rggb_meta():
    return {"raw_pattern": [[0, 1], [3, 2]], "color_desc": "RGBG"}


def test_drizzle_white_recovers_constant_scene():
    """Round-trip the core reconstruction on synthetic CFA data (no rawpy/real
    RAW needed): four sub-pixel-shifted frames sampling a known scene through
    the RGGB CFA must recombine to the original per-channel values."""
    meta = _rggb_meta()
    h, w = 12, 12
    color_index = _cfa_color_index(meta, h, w)
    scene = np.zeros((h, w, 3), dtype=np.float64)
    scene[..., 0] = 100.0
    scene[..., 1] = 150.0
    scene[..., 2] = 200.0
    rr0, cc0 = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    def cfa_for_shift(dy, dx):
        shifted = np.roll(scene, shift=(-dy, -dx), axis=(0, 1))
        return shifted[rr0, cc0, color_index]

    shifts = [(0, 0), (1, 0), (0, 1), (1, 1)]
    cfas = [cfa_for_shift(dy, dx) for dy, dx in shifts]

    out = drizzle_white(zip(cfas, shifts), color_index, black_level=0.0)
    sl = (slice(2, -2), slice(2, -2))
    assert out[sl][..., 0] == pytest.approx(100.0, abs=1e-6)
    assert out[sl][..., 1] == pytest.approx(150.0, abs=1e-6)
    assert out[sl][..., 2] == pytest.approx(200.0, abs=1e-6)


def test_drizzle_white_recovers_spatial_pattern():
    """Non-constant scene: catches sign/indexing bugs a constant scene can't
    (e.g. a flipped shift sign would still average to the right constant but
    would scatter a gradient onto the wrong positions)."""
    meta = _rggb_meta()
    h, w = 16, 16
    color_index = _cfa_color_index(meta, h, w)
    rr0, cc0 = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    scene = np.stack([rr0.astype(np.float64) * 10, cc0.astype(np.float64) * 10, (rr0 + cc0).astype(np.float64)], axis=-1)

    def cfa_for_shift(dy, dx):
        shifted = np.roll(scene, shift=(-dy, -dx), axis=(0, 1))
        return shifted[rr0, cc0, color_index]

    shifts = [(0, 0), (1, 0), (0, 1), (1, 1)]
    cfas = [cfa_for_shift(dy, dx) for dy, dx in shifts]

    out = drizzle_white(zip(cfas, shifts), color_index, black_level=0.0)
    sl = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(out[sl], scene[sl], atol=1e-6)


def test_drizzle_channel_recovers_masked_plane():
    """Narrowband burst path: only the target channel's CFA positions should be
    used; the reconstructed plane must match the true (shifted) samples there."""
    meta = _rggb_meta()
    h, w = 12, 12
    color_index = _cfa_color_index(meta, h, w)
    r_mask = color_index == 0
    rr0, cc0 = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    plane = (rr0 * 10 + cc0).astype(np.float64)

    def cfa_for_shift(dy, dx):
        return np.roll(plane, shift=(-dy, -dx), axis=(0, 1))

    shifts = [(0, 0), (1, 0), (0, 1), (1, 1)]
    cfas = [cfa_for_shift(dy, dx) for dy, dx in shifts]

    out = drizzle_channel(zip(cfas, shifts), r_mask, black_level=0.0)
    sl = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(out[sl], plane[sl], atol=1e-6)


def test_drizzle_white_subtracts_black_level():
    meta = _rggb_meta()
    h, w = 8, 8
    color_index = _cfa_color_index(meta, h, w)
    cfa = np.full((h, w), 300.0)
    out = drizzle_white([(cfa, (0.0, 0.0))], color_index, black_level=200.0)
    assert out.max() == pytest.approx(100.0)


def test_group_bursts_chunks_and_drops_short_trailer():
    paths = [f"f{i}" for i in range(23)]
    bursts = group_bursts(paths, burst_size=10)
    assert len(bursts) == 2
    assert bursts[0] == paths[0:10]
    assert bursts[1] == paths[10:20]


def test_group_channel_bursts_groups_three_runs():
    # Capture order: 4 red frames, 4 green frames, 4 blue frames.
    items = [(f"r{i}", 0) for i in range(4)] + [(f"g{i}", 1) for i in range(4)] + [(f"b{i}", 2) for i in range(4)]
    assets = group_channel_bursts(items, burst_size=4)
    assert len(assets) == 1
    assert assets[0]["red"] == [f"r{i}" for i in range(4)]
    assert assets[0]["green"] == [f"g{i}" for i in range(4)]
    assert assets[0]["blue"] == [f"b{i}" for i in range(4)]


def test_group_channel_bursts_rejects_wrong_run_length():
    items = [(f"r{i}", 0) for i in range(3)] + [(f"g{i}", 1) for i in range(4)] + [(f"b{i}", 2) for i in range(4)]
    assert group_channel_bursts(items, burst_size=4) == []


def test_group_channel_bursts_rejects_duplicate_channel_run():
    # Two red runs in a row (no green) can't form a valid RGB triple.
    items = [(f"r{i}", 0) for i in range(4)] + [(f"r{i}5", 0) for i in range(4)] + [(f"b{i}", 2) for i in range(4)]
    assert group_channel_bursts(items, burst_size=4) == []


def test_pixelshift_token_empty_when_inactive():
    assert pixelshift_token(PixelShiftConfig()) == ""


def test_pixelshift_token_empty_without_paths():
    assert pixelshift_token(PixelShiftConfig(active=True)) == ""


def test_pixelshift_token_white_changes_with_files(tmp_path):
    a = tmp_path / "a.raf"
    b = tmp_path / "b.raf"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    cfg = PixelShiftConfig(active=True, mode="white", burst_paths=join_paths([str(a), str(b)]))
    tok = pixelshift_token(cfg)
    assert tok.startswith("|ps:white:")
    assert str(a) in tok and str(b) in tok


def test_pixelshift_token_rgb_requires_green_and_blue(tmp_path):
    a = tmp_path / "a.raf"
    a.write_bytes(b"a")
    cfg = PixelShiftConfig(active=True, mode="rgb", burst_paths=join_paths([str(a)]))
    assert pixelshift_token(cfg) == ""  # green/blue missing


def test_pixelshift_token_differs_by_mtime(tmp_path):
    a = tmp_path / "a.raf"
    a.write_bytes(b"a")
    cfg = PixelShiftConfig(active=True, burst_paths=join_paths([str(a)]))
    tok1 = pixelshift_token(cfg)
    import os
    import time

    time.sleep(0.01)
    os.utime(a, None)
    tok2 = pixelshift_token(cfg)
    assert tok1 != tok2


def test_config_roundtrip_preserves_pixelshift():
    cfg = WorkspaceConfig()
    cfg = replace(cfg, pixelshift=PixelShiftConfig(active=True, mode="rgb", burst_paths="/a;/b", green_paths="/g", blue_paths="/b2"))
    restored = WorkspaceConfig.from_flat_dict(cfg.to_dict())
    assert restored.pixelshift == cfg.pixelshift


def test_resolve_asset_pixelshift_injects_from_asset():
    from negpy.desktop.session import resolve_asset_pixelshift

    stale = replace(WorkspaceConfig(), pixelshift=PixelShiftConfig(active=True, burst_paths="/old"))
    asset = {"path": "/r", "burst_paths": ["/b1", "/b2"]}
    out = resolve_asset_pixelshift(stale, asset)
    assert out.pixelshift == PixelShiftConfig(active=True, mode="white", burst_paths="/b1;/b2")


def test_resolve_asset_pixelshift_rgb_mode():
    from negpy.desktop.session import resolve_asset_pixelshift

    asset = {"burst_paths": ["/b1"], "green_paths": ["/g1", "/g2"], "blue_paths": ["/u1", "/u2"]}
    out = resolve_asset_pixelshift(WorkspaceConfig(), asset)
    assert out.pixelshift.mode == "rgb"
    assert out.pixelshift.green_paths == "/g1;/g2"
    assert out.pixelshift.blue_paths == "/u1;/u2"


def test_resolve_asset_pixelshift_resets_when_not_burst():
    from negpy.desktop.session import resolve_asset_pixelshift

    leaked = replace(WorkspaceConfig(), pixelshift=PixelShiftConfig(active=True, burst_paths="/a"))
    out = resolve_asset_pixelshift(leaked, {"path": "/r"})
    assert out.pixelshift == PixelShiftConfig()


def test_attach_restored_pixelshift_rebuilds_asset(tmp_path):
    from negpy.desktop.workers.render import AssetDiscoveryWorker

    r = tmp_path / "DSC1.raf"
    b1 = tmp_path / "DSC2.raf"
    for f in (r, b1):
        f.write_bytes(b"x")
    assets = [{"name": "DSC1.raf", "path": str(r), "hash": "h"}]
    bursts = {str(r): {"burst_paths": [str(b1)], "green_paths": [], "blue_paths": []}}
    out = AssetDiscoveryWorker()._attach_restored_pixelshift(assets, bursts)
    assert out[0]["burst_paths"] == [str(b1)]
    assert out[0]["name"].endswith("(Pixel Shift)")


def test_restore_applies_both_triplets_and_bursts(tmp_path):
    """A session holding an RGB-scan triplet AND a pixel-shift burst must restore
    both groupings — an either/or restore silently degrades the other kind."""
    from unittest.mock import MagicMock

    from negpy.desktop.workers.render import AssetDiscoveryTask, AssetDiscoveryWorker

    paths = {}
    for name in ("trip_r", "trip_g", "trip_b", "ps_0", "ps_1"):
        f = tmp_path / f"{name}.raf"
        f.write_bytes(b"x")
        paths[name] = str(f)

    worker = AssetDiscoveryWorker()
    worker.progress = MagicMock()
    worker.finished = MagicMock()
    task = AssetDiscoveryTask(
        paths=list(paths.values()),
        supported_extensions=(".raf",),
        restore_triplets={paths["trip_r"]: [paths["trip_g"], paths["trip_b"], True]},
        restore_pixelshift={paths["ps_0"]: {"burst_paths": [paths["ps_1"]], "green_paths": [], "blue_paths": []}},
    )
    worker.process(task)
    assets = worker.finished.emit.call_args[0][0]
    by_path = {a["path"]: a for a in assets}
    assert by_path[paths["trip_r"]]["green_path"] == paths["trip_g"]
    assert by_path[paths["ps_0"]]["burst_paths"] == [paths["ps_1"]]
