"""assemble() on a synthetic .work tree: the visible files, the reader-facing
readout projection and the per-section join."""
import csv
import json

import pytest

from section2atlas import config as cfg
from section2atlas import outputs

# s05's table for one frame: every column the projection maps, plus the ones
# it must drop (n_px, sums, bright_n, sig).  The AV sliver has blank contras.
# Every number in it is made up.
S05_READOUT = (
    "frame,qc,region_id,acronym,name,hemi,label_value,n_px,area_mm2,"
    "dapi_sum,dapi_mean,dapi_bright_n,dapi_bright_frac,dapi_sig,"
    "dapi_mean_minus_contra,dapi_bright_frac_minus_contra,"
    "signal_sum,signal_mean,signal_bright_n,signal_bright_frac,signal_sig,"
    "signal_mean_minus_contra,signal_bright_frac_minus_contra\n"
    "0,pass,733,VPM,Ventral posteromedial nucleus of the thalamus,L,236,100000,"
    "0.1,15000000.0,150.0,100,0.001,50000.0,1.0,-0.001,"
    "12000000.0,120.0,5000,0.05,1000000.0,10.0,0.04\n"
    "0,pass,733,VPM,Ventral posteromedial nucleus of the thalamus,R,236,120000,"
    "0.12,17880000.0,149.0,240,0.002,60000.0,-1.0,0.001,"
    "13200000.0,110.0,1200,0.01,200000.0,-10.0,-0.04\n"
    "0,pass,255,AV,Anteroventral nucleus of thalamus,L,86,80,0.00008,"
    "11000.0,140.0,0,0.0,0.0,,,9000.0,112.5,0,0.0,0.0,,\n"
    "0,pass,1,TMv,Tuberomammillary nucleus ventral part,R,1,500,0.0005,"
    "70000.0,140.0,0,0.0,0.0,,,56000.0,112.0,0,0.0,0.0,,\n")

# the same regions as the output tables show them: one row per section and
# region, the hemispheres side by side, section numbers, the output column
# names.
# AV reaches only the left side, TMv only the right: the other side and the
# differences stay blank.
OUT_HEADER = ("section_number,qc,region_id,acronym,name,label_image_value,"
              "area_mm2_L,area_mm2_R,"
              "red_mean_intensity_L,red_mean_intensity_R,"
              "red_mean_intensity_L_minus_R,"
              "red_labeled_area_fraction_L,red_labeled_area_fraction_R,"
              "red_labeled_area_fraction_L_minus_R,"
              "dapi_mean_intensity_L,dapi_mean_intensity_R,"
              "dapi_mean_intensity_L_minus_R,"
              "dapi_labeled_area_fraction_L,dapi_labeled_area_fraction_R,"
              "dapi_labeled_area_fraction_L_minus_R")
OUT_ROWS = (
    "1,pass,733,VPM,Ventral posteromedial nucleus of the thalamus,236,"
    "0.1,0.12,120.0,110.0,10.0,0.05,0.01,0.04,"
    "150.0,149.0,1.0,0.001,0.002,-0.001",
    "1,pass,255,AV,Anteroventral nucleus of thalamus,86,0.00008,,112.5,,,"
    "0.0,,,140.0,,,0.0,,",
    "1,pass,1,TMv,Tuberomammillary nucleus ventral part,1,,0.0005,,112.0,,,"
    "0.0,,,140.0,,,0.0,")


def write_work(brain, frames, mirror="ok"):
    """Minimal stage files for `frames` under runs/<brain>/.work/."""
    def put(stage, name, obj):
        d = cfg.stage_dir(brain, stage)
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps(obj), encoding="utf-8")
    put("s01", "manifest.json", dict(sections=[
        dict(frame=f, order=f + 1, file=f"{brain}_s{f + 1:02d}.tif",
             mirrored=(f == 1), area_mm2=20.0 + f, notes="tear" if f == 0 else "",
             z_screen_mm=None if f == 2 else 4.0 + 0.5 * f,
             signal_side="undecided" if f == 1 else "ok",
             signal_side_share=0.55 if f == 1 else 0.9)
        for f in frames]))
    put("s02", "pose.json", dict(sections=[
        dict(frame=f, z_mm=5.0 + 0.5 * f, theta_deg=-3.0 + f) for f in frames]))
    put("s04", "qc.json", dict(sections=[
        dict(frame=f, verdict="review" if f == 1 else "pass",
             reasons=["DP z-override 2.9 mm > 2.0", "tissue 44% of atlas plane < 70%"]
             if f == 1 else []) for f in frames]))
    put("s05", "readout.json", dict(frames=[
        dict(frame=f, labeled_frac=0.98) for f in frames]))
    put("s06", "mirror_check.json", dict(sections=[
        dict(frame=f, l_share=0.9, verdict=mirror) for f in frames]))
    (cfg.stage_dir(brain, "s05") / "readout.csv").write_text(
        S05_READOUT, encoding="utf-8")
    labels = cfg.stage_dir(brain, "s05") / "labels"
    labels.mkdir()
    for f in frames:
        (labels / f"{brain}_s{f + 1:02d}.tif").write_bytes(b"II*\x00" + bytes([f]))
    (labels / "legend.csv").write_text("value,region_id,acronym,name\n", encoding="utf-8")
    for stage, png in (("s01", "QC_s01_ingest.png"), ("s02t", "QC_s02t_tilt.png"),
                       ("s05", "QC_s05_readout.png")):
        d = cfg.stage_dir(brain, stage)
        d.mkdir(parents=True, exist_ok=True)
        (d / png).write_bytes(b"\x89PNG" + stage.encode())


def test_assemble_writes_the_visible_level(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    write_work("A", [0, 1, 2])
    outputs.assemble("A")
    run = cfg.run_dir("A")
    assert sorted(p.name for p in run.iterdir()) == [
        ".work", "labels", "qc", "readout.csv", "section_qc.csv"]
    assert (run / "readout.csv").read_text(encoding="utf-8") == (
        OUT_HEADER + "\n" + "\n".join(OUT_ROWS) + "\n")
    assert [c for c, _, _ in outputs.READOUT_COLS] == OUT_HEADER.split(",")
    assert sorted(p.name for p in (run / "labels").iterdir()) == [
        "A_s01.tif", "A_s02.tif", "A_s03.tif", "legend.csv"]
    assert (run / "labels" / "A_s02.tif").read_bytes() == b"II*\x00\x01"
    outputs.assemble("A")                        # a second assemble replaces
    assert (run / "labels" / "A_s02.tif").read_bytes() == b"II*\x00\x01"
    assert sorted(p.name for p in (run / "qc").iterdir()) == [
        "s01_ingest.png", "s02t_tilt.png", "s05_readout.png"]
    assert (run / "qc" / "s02t_tilt.png").read_bytes() == b"\x89PNGs02t"
    with open(run / "section_qc.csv", newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == list(outputs.SECTION_COLS)
        rows = list(rdr)
    assert [r["section_number"] for r in rows] == ["1", "2", "3"]
    assert rows[0]["notes"] == "tear" and rows[0]["qc_reasons"] == ""
    assert rows[2]["z_screen_mm"] == ""
    assert rows[1] == dict(
        section_number="2", file="A_s02.tif", mirrored="yes", z_mm="5.5",
        z_screen_mm="4.5", theta_deg="-2.0", area_mm2="21.0", qc="review",
        qc_reasons="DP z-override 2.9 mm > 2.0; tissue 44% of atlas plane < 70%",
        red_side="undecided", red_side_share="0.55",
        mirror="ok", red_l_share="0.9", labeled_frac="0.98", notes="")


def test_a_column_missing_from_the_s05_table_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    write_work("D", [0])
    (cfg.stage_dir("D", "s05") / "readout.csv").write_text(
        "frame,qc\n0,pass\n", encoding="utf-8")
    with pytest.raises(KeyError):
        outputs.readout_rows("D")


def test_undecidable_brain_rows_say_undecided(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    write_work("B", [0, 1], mirror="undecided")
    assert {r["mirror"] for r in outputs.section_rows("B")} == {"undecided"}


def test_batch_tables_stack_the_finished_animals(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    write_work("A", [0, 1])
    write_work("B", [0])
    outputs.assemble("A")
    outputs.assemble("B")
    outputs.batch_tables(["A", "B"])
    with open(cfg.RUNS / "sections_all.csv", newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        assert rdr.fieldnames == ["animal", *outputs.SECTION_COLS]
        rows = list(rdr)
    assert [(r["animal"], r["section_number"]) for r in rows] == [
        ("A", "1"), ("A", "2"), ("B", "1")]
    assert (cfg.RUNS / "readout_all.csv").read_text(encoding="utf-8") == (
        "animal," + OUT_HEADER + "\n"
        + "".join(f"{b},{row}\n" for b in "AB" for row in OUT_ROWS))
    outputs.batch_tables([])
    assert (cfg.RUNS / "readout_all.csv").read_text(encoding="utf-8") == ""


def test_a_frame_missing_from_a_stage_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    write_work("C", [0, 1])
    p = cfg.stage_dir("C", "s04") / "qc.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["sections"] = d["sections"][:1]
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(KeyError):
        outputs.section_rows("C")
