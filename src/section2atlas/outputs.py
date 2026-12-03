"""What a person reads after `section2atlas run`: the files at runs/<brain>/,
put together from the stages' files under .work/ once the chain has run.
Nothing here computes; it copies and joins, and gives the two tables their
reader-facing column names.
"""
import csv
import json
import os
import shutil

from section2atlas import config as cfg

# readout.csv: one row per section and atlas region, the two hemispheres side
# by side.  (the output column, the s05 column it copies, the hemisphere row
# it comes from; None = the same on both rows).  The frame becomes the
# section's own number, `order` in sections.csv.  The signal channel
# (sections.csv says which one it is in the file) is named red here.  s05's
# `_minus_contra` on the L row is L minus R.  Everything else s05 measures
# (pixel counts, sums, bright counts, sig) stays in .work/s05/readout.csv.
READOUT_COLS = (
    ("section_number", "frame", None),
    ("qc", "qc", None),
    ("region_id", "region_id", None),
    ("acronym", "acronym", None),
    ("name", "name", None),
    ("label_image_value", "label_value", None),
    ("area_mm2_L", "area_mm2", "L"),
    ("area_mm2_R", "area_mm2", "R"),
    ("red_mean_intensity_L", "signal_mean", "L"),
    ("red_mean_intensity_R", "signal_mean", "R"),
    ("red_mean_intensity_L_minus_R", "signal_mean_minus_contra", "L"),
    ("red_labeled_area_fraction_L", "signal_bright_frac", "L"),
    ("red_labeled_area_fraction_R", "signal_bright_frac", "R"),
    ("red_labeled_area_fraction_L_minus_R", "signal_bright_frac_minus_contra", "L"),
    ("dapi_mean_intensity_L", "dapi_mean", "L"),
    ("dapi_mean_intensity_R", "dapi_mean", "R"),
    ("dapi_mean_intensity_L_minus_R", "dapi_mean_minus_contra", "L"),
    ("dapi_labeled_area_fraction_L", "dapi_bright_frac", "L"),
    ("dapi_labeled_area_fraction_R", "dapi_bright_frac", "R"),
    ("dapi_labeled_area_fraction_L_minus_R", "dapi_bright_frac_minus_contra", "L"),
)

SECTION_COLS = ("section_number", "file", "mirrored", "z_mm", "z_screen_mm",
                "theta_deg", "area_mm2", "qc", "qc_reasons", "red_side",
                "red_side_share", "mirror", "red_l_share", "labeled_frac",
                "notes")


def _manifest(brain):
    return json.loads((cfg.stage_dir(brain, "s01") / "manifest.json")
                      .read_text(encoding="utf-8"))


def _by_frame(brain, stage, name, key):
    d = json.loads((cfg.stage_dir(brain, stage) / name).read_text(encoding="utf-8"))
    return {r["frame"]: r for r in d[key]}


def readout_rows(brain):
    """One dict per section and region (READOUT_COLS): the s05 rows of its
    two hemispheres joined side by side, the frame replaced by the section's
    number.  A side the region does not reach leaves its columns blank.  A
    column the s05 table lacks raises."""
    number = {s["frame"]: s["order"] for s in _manifest(brain)["sections"]}
    sides = {}                              # (frame, region_id) -> {hemi: row}
    with open(cfg.stage_dir(brain, "s05") / "readout.csv", newline="",
              encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sides.setdefault((r["frame"], r["region_id"]), {})[r["hemi"]] = r
    rows = []
    for (frame, _), by_hemi in sides.items():
        first = next(iter(by_hemi.values()))
        row = {}
        for col, src, hemi in READOUT_COLS:
            if hemi is None:
                row[col] = number[int(frame)] if src == "frame" else first[src]
            else:
                row[col] = by_hemi[hemi][src] if hemi in by_hemi else ""
        rows.append(row)
    return rows


def section_rows(brain):
    """One dict per section (SECTION_COLS), joined by frame across the s01,
    s02, s04, s05 and s06 files.  A frame missing from any of them raises."""
    mf = _manifest(brain)
    pose = _by_frame(brain, "s02", "pose.json", "sections")
    qc = _by_frame(brain, "s04", "qc.json", "sections")
    readout = _by_frame(brain, "s05", "readout.json", "frames")
    mirror = _by_frame(brain, "s06", "mirror_check.json", "sections")
    rows = []
    for s in mf["sections"]:
        f = s["frame"]
        rows.append(dict(
            section_number=s["order"], file=s["file"],
            mirrored="yes" if s["mirrored"] else "no",
            z_mm=round(pose[f]["z_mm"], 3), z_screen_mm=s["z_screen_mm"],
            theta_deg=pose[f]["theta_deg"],
            area_mm2=s["area_mm2"],
            qc=qc[f]["verdict"], qc_reasons="; ".join(qc[f]["reasons"]),
            red_side=s["signal_side"], red_side_share=s["signal_side_share"],
            mirror=mirror[f]["verdict"], red_l_share=mirror[f]["l_share"],
            labeled_frac=readout[f]["labeled_frac"], notes=s["notes"]))
    return rows


def link_or_copy(src, dst):
    """A hard link where the file system gives one (the label TIFFs are
    hundreds of MB each), else a copy."""
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def assemble(brain):
    """Write readout.csv, section_qc.csv, labels/ and qc/ at runs/<brain>/."""
    run = cfg.run_dir(brain)
    with open(run / "readout.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, [col for col, _, _ in READOUT_COLS])
        w.writeheader()
        w.writerows(readout_rows(brain))
    with open(run / "section_qc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SECTION_COLS)
        w.writeheader()
        w.writerows(section_rows(brain))
    labels = run / "labels"
    labels.mkdir(exist_ok=True)
    for p in sorted((cfg.stage_dir(brain, "s05") / "labels").iterdir()):
        link_or_copy(p, labels / p.name)
    qc = run / "qc"
    qc.mkdir(exist_ok=True)
    for p in sorted((run / cfg.WORK).glob("s*/QC_*.png")):
        shutil.copyfile(p, qc / p.name[len("QC_"):])


def batch_tables(brains):
    """readout_all.csv and sections_all.csv at RUNS/: the finished animals'
    readout.csv and section_qc.csv stacked, an `animal` column first."""
    for name, src in (("readout_all.csv", "readout.csv"),
                      ("sections_all.csv", "section_qc.csv")):
        with open(cfg.RUNS / name, "w", newline="", encoding="utf-8") as out:
            w = None
            for brain in brains:
                with open(cfg.run_dir(brain) / src, newline="",
                          encoding="utf-8") as f:
                    rdr = csv.DictReader(f)
                    if w is None:
                        w = csv.DictWriter(out, ["animal", *rdr.fieldnames])
                        w.writeheader()
                    for r in rdr:
                        w.writerow(dict(animal=brain, **r))
