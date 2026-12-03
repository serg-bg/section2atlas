"""s01 on synthetic folders: the manifest, the padding and the blank-z path."""
import json
import sys

import numpy as np
import pytest
import tifffile

from section2atlas import config as cfg
from section2atlas.core import io as cio
from section2atlas.stages import s01_normalize as s01
from synth import make_folder, write_csv, write_tiff

BLANK = [  # an unregistered brain: no z, no angles, one mirrored
    ("B_s01.tif", 1, "", "", "", "", "no", ""),
    ("B_s02.tif", 2, "", "", "", "", "yes", ""),
]


def run_s01(folder, runs, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", runs)
    monkeypatch.setattr(sys, "argv", ["s01", str(folder)])
    s01.main()
    out = cfg.stage_dir(folder.name, "s01")
    return json.loads((out / "manifest.json").read_text(encoding="utf-8")), out


def test_manifest_and_arrays(tmp_path, monkeypatch):
    folder = make_folder(tmp_path, px_um=20.0, shape=(40, 50), blob=True)
    mf, out = run_s01(folder, tmp_path / "runs", monkeypatch)
    assert mf["brain"] == "A" and mf["age"] == "P14" and mf["n_channels"] == 2
    assert mf["block"] == 1 and mf["work_um"] == 20.0 and mf["plane_given"]
    assert (mf["rotX_deg"], mf["rotY_deg"]) == (-10.0, 1.0)
    assert [s["z_screen_mm"] for s in mf["sections"]] == [5.0, 5.6, 6.1]
    assert mf["abba_z_margin_mm"] == pytest.approx(1.0575)
    assert [s["z_mm"] for s in mf["sections"]] == pytest.approx([6.0575, 6.6575, 7.1575])
    assert [s["mirrored"] for s in mf["sections"]] == [False, True, False]
    assert [s["order"] for s in mf["sections"]] == [1, 2, 3]
    assert mf["sections"][1]["label"] == "A_s02"
    with np.load(out / "sections.npz") as z:
        imgs, masks = z["imgs"], z["masks"]
    assert imgs.shape == (3, 40, 50) and masks.shape == (3, 40, 50)
    assert all(m.any() for m in masks)
    # the mirrored section is the left-right flip of its own file
    raw = tifffile.imread(folder / "A_s02.tif")
    assert np.array_equal(imgs[1], raw[0, :, ::-1].astype(np.float32))
    both = cio.read_channels(folder / "A_s02.tif", (0, 1), mirrored=True)
    assert np.array_equal(both[0], raw[0, :, ::-1])
    assert np.array_equal(both[1], raw[1, :, ::-1])
    assert (mf["dapi_channel"], mf["signal_channel"]) == (1, 2)
    assert (out / "QC_s01_ingest.png").exists()
    # the signal side is reported for every section, never acted on
    for s in mf["sections"]:
        assert s["signal_side"] in ("ok", "undecided", "unexpected")
        assert 0.0 <= s["signal_side_share"] <= 1.0
    assert "signal_side_note" in mf and mf["n_signal_side_unexpected"] >= 0


def test_dapi_and_signal_are_the_channels_the_csv_names(tmp_path, monkeypatch):
    """A file laid out (signal, something else, DAPI): s01 registers on the
    third channel and looks for the signal in the first."""
    monkeypatch.setattr(cfg, "SIGNAL_IMAGE_SIDE", "right")
    folder = tmp_path / "A"
    folder.mkdir()
    yy, xx = np.mgrid[:40, :50]
    dapi = np.where((yy - 20) ** 2 + (xx - 25) ** 2 < 13 ** 2, 3000, 100)
    signal = np.full((40, 50), 100)
    signal[15:25, 30:40] = 1000                    # label right of the midline
    other = np.random.default_rng(0).integers(0, 4000, (40, 50))
    raw = np.stack([signal, other, dapi]).astype(np.uint16)
    tifffile.imwrite(folder / "A_s01.tif", raw, imagej=True,
                     resolution=(1 / 20.0, 1 / 20.0),
                     metadata={"unit": "micron", "axes": "CYX"})
    write_csv(folder, [("A_s01.tif", 1, "5.0", "abba", "-10", "1", "no", "")],
              channels={"dapi_channel": "3", "signal_channel": "1"})
    mf, out = run_s01(folder, tmp_path / "runs", monkeypatch)
    assert (mf["dapi_channel"], mf["signal_channel"]) == (3, 1)
    assert mf["n_channels"] == 2
    with np.load(out / "sections.npz") as z:
        assert np.array_equal(z["imgs"][0], raw[2].astype(np.float32))
    assert mf["sections"][0]["signal_side"] == "ok"
    assert mf["sections"][0]["signal_side_share"] == 1.0
    # s05 reads the native pixels through the same call, off the manifest
    d, t = cio.read_dapi_signal(folder / "A_s01.tif", mf, mirrored=True)
    assert np.array_equal(d, raw[2, :, ::-1]) and np.array_equal(t, raw[0, :, ::-1])


def test_signal_side_verdicts(monkeypatch):
    monkeypatch.setattr(cfg, "SIGNAL_IMAGE_SIDE", "right")
    mask = np.zeros((40, 60), bool)
    mask[5:35, 10:50] = True                       # bounding box centre x = 30
    signal = np.full((40, 60), 100.0, np.float32)
    signal[10:30, 35:45] = 1000.0                  # bright block on the right
    s = s01.signal_side(signal, mask)
    assert s["signal_side"] == "ok"
    assert s["signal_side_share"] > 0.9 and s["signal_side_top"] == 1.0
    s = s01.signal_side(signal[:, ::-1], mask[:, ::-1])   # the same, mirrored
    assert s["signal_side"] == "unexpected" and s["signal_side_share"] < 0.1
    both = signal.copy()
    both[10:30, 15:25] = 1000.0                    # bilateral: no side evidence
    s = s01.signal_side(both, mask)
    assert s["signal_side"] == "undecided"
    assert s["signal_side_share"] == 0.5 and s["signal_side_top"] == 0.5
    flat = np.full((40, 60), 100.0, np.float32)    # nothing above the median
    s = s01.signal_side(flat, mask)
    assert s["signal_side"] == "undecided" and s["signal_side_share"] is None


def test_frames_of_different_sizes_are_padded(tmp_path, monkeypatch):
    folder = make_folder(tmp_path, px_um=20.0, shape=(40, 50), blob=True)
    write_tiff(folder / "A_s03.tif", px_um=20.0, shape=(30, 70), blob=True)
    mf, out = run_s01(folder, tmp_path / "runs", monkeypatch)
    assert mf["work_shape"] == [40, 70]
    assert mf["sections"][2]["work_shape"] == [30, 70]
    with np.load(out / "sections.npz") as z:
        imgs = z["imgs"]
    assert imgs.shape == (3, 40, 70)
    assert not imgs[2, 30:].any() and not imgs[0, :, 50:].any()


def test_blank_z_runs_and_records_none(tmp_path, monkeypatch):
    folder = make_folder(tmp_path, "B", BLANK, px_um=20.0, shape=(40, 50),
                         blob=True)
    mf, _ = run_s01(folder, tmp_path / "runs", monkeypatch)
    assert mf["rotX_deg"] is None and not mf["plane_given"]
    assert [s["z_mm"] for s in mf["sections"]] == [None, None]
    assert [s["z_screen_mm"] for s in mf["sections"]] == [None, None]
    with pytest.raises(RuntimeError, match="run `section2atlas stage s02t B`"):
        cio.load_tilt("B")


def test_load_tilt_prefers_s02t_then_the_csv(tmp_path, monkeypatch):
    folder = make_folder(tmp_path, px_um=20.0, shape=(40, 50), blob=True)
    runs = tmp_path / "runs"
    run_s01(folder, runs, monkeypatch)
    t = cio.load_tilt("A")
    assert t["tilt_from"].startswith("sections.csv")
    assert (t["rotationX_deg"], t["rotationY_deg"]) == (-10.0, 1.0)
    assert t["rotationX_rad"] == pytest.approx(np.radians(-10.0))
    s02t = cfg.stage_dir("A", "s02t")
    s02t.mkdir(parents=True)
    (s02t / "tilt.json").write_text(json.dumps(dict(
        rotX_deg=3.0, rotY_deg=4.0, rotX_rad=0.05, rotY_rad=0.07)), encoding="utf-8")
    assert cio.load_tilt("A")["tilt_from"] == "blind s02t tilt search"


def test_s02_number_format_handles_none():
    from section2atlas.stages.s02_pose_search import _num
    assert _num(5.25, "7.2f") == "   5.25"
    assert _num(None, "7.2f") == "    n/a"
    assert _num(-0.3, "+7.2f") == "  -0.30"
    assert _num(None, "+7.2f") == "    n/a"
