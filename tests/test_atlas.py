"""Atlas fetch and check on a tiny fake BrainGlobe tarball."""
import pathlib
import sys
import tarfile

import numpy as np
import pytest
import tifffile

from section2atlas import atlas
from section2atlas import config as cfg

SHAPE = (2, 3, 4)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A tarball laid out like BrainGlobe's, with a decoy member, and the
    digests of its volumes patched in as if they were the validated ones."""
    rng = np.random.default_rng(0)
    vols = {"reference": rng.integers(0, 60000, SHAPE).astype(np.uint16),
            "annotation": rng.integers(0, 2000, SHAPE).astype(np.uint32)}
    folder = tmp_path / "demba_allen_seg_dev_mouse_p14_25um_v1.0"
    folder.mkdir()
    for kind, arr in vols.items():
        tifffile.imwrite(folder / f"{kind}.tiff", arr, photometric="minisblack")
    tifffile.imwrite(folder / "mri.tiff", vols["reference"] * 0,
                     photometric="minisblack")
    tarball = tmp_path / "fake.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(folder, arcname=folder.name)
    monkeypatch.setattr(atlas, "SHAPE", SHAPE)
    monkeypatch.setattr(atlas, "DIGESTS", {
        ("p14", kind): atlas.digest(arr) for kind, arr in vols.items()})
    return vols, tarball, folder


def test_fetch_from_tarball_keeps_only_the_two_volumes(fake, tmp_path):
    vols, tarball, _ = fake
    cache = tmp_path / "cache"
    log = []
    atlas.fetch("P14", cache=cache, source=tarball, log=log.append)
    for kind, arr in vols.items():
        got = np.load(cache / f"p14_{kind}.npy")
        assert got.dtype == arr.dtype and np.array_equal(got, arr)
    assert sorted(p.name for p in cache.iterdir()) == [
        "p14_annotation.npy", "p14_reference.npy"]
    assert atlas.check("P14", cache) == []
    assert "ok" in log[-1]
    # a second fetch verifies and stops
    atlas.fetch("P14", cache=cache, source=tarball, log=log.append)
    assert "already" in log[-1]


def test_fetch_from_extracted_folder(fake, tmp_path):
    vols, _, folder = fake
    cache = tmp_path / "cache"
    atlas.fetch("P14", cache=cache, source=folder, log=lambda s: None)
    assert np.array_equal(np.load(cache / "p14_annotation.npy"),
                          vols["annotation"])


def test_check_reports_missing_and_corrupt(fake, tmp_path):
    _, tarball, _ = fake
    cache = tmp_path / "cache"
    assert [p.split(" ")[1] for p in atlas.check("P14", cache)] == [
        "missing", "missing"]
    atlas.fetch("P14", cache=cache, source=tarball, log=lambda s: None)
    a = np.load(cache / "p14_reference.npy")
    a[0, 0, 0] += 1
    np.save(cache / "p14_reference.npy", a)
    problems = atlas.check("P14", cache)
    assert len(problems) == 1 and "digest" in problems[0]


def test_fetch_rejects_wrong_volumes_and_keeps_nothing(fake, tmp_path,
                                                       monkeypatch):
    _, tarball, _ = fake
    monkeypatch.setitem(atlas.DIGESTS, ("p14", "reference"), "0" * 64)
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="nothing was kept"):
        atlas.fetch("P14", cache=cache, source=tarball, log=lambda s: None)
    assert list(cache.iterdir()) == []


def test_convert_needs_both_volumes(tmp_path):
    folder = tmp_path / "x_v1.0"
    folder.mkdir()
    tifffile.imwrite(folder / "reference.tiff", np.zeros(SHAPE, np.uint16),
                     photometric="minisblack")
    tarball = tmp_path / "half.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(folder, arcname=folder.name)
    with pytest.raises(RuntimeError, match="annotation"):
        atlas.convert(tarball, {k: tmp_path / f"{k}.npy" for k in atlas.KINDS},
                      log=lambda s: None)


@pytest.mark.parametrize("platform, env, tail", [
    ("linux", {"XDG_CACHE_HOME": "/x"}, pathlib.Path("/x")),
    ("linux", {}, pathlib.Path.home() / ".cache"),
    ("darwin", {}, pathlib.Path.home() / "Library" / "Caches"),
    ("win32", {"LOCALAPPDATA": "/l"}, pathlib.Path("/l")),
])
def test_user_cache_dir(monkeypatch, platform, env, tail):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert cfg.user_cache_dir() == tail
