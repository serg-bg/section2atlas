"""An animal folder as docs/DATA_FOLDER.md describes it: one TIFF per section
and a sections.csv that lists them.

`check` returns every way a folder deviates from that page, split into
problems (the pipeline refuses to run) and notes (worth reading, not
blocking).  `load` returns the sections of a folder that has no problems, in
cutting order, with the brain-level values every stage needs.
"""
import csv
import math
import pathlib

COLUMNS = ("file", "animal", "age", "order", "z_mm", "z_frame", "rotX_deg",
           "rotY_deg", "mirrored", "notes")
# Optional columns: which channel of the TIFFs is DAPI and which the signal,
# numbered from 1 as Fiji numbers them, the same on every row.  A blank
# dapi_channel is 1; a blank signal_channel is the other channel of a
# two-channel file, and a file with more channels has to name it.
CHANNEL_COLUMNS = ("dapi_channel", "signal_channel")
AGES = ("P7", "P14", "P21")
TIFF_SUFFIXES = (".tif", ".tiff")
N_CHANNELS = 2                    # the channels read from each file: DAPI, signal
# ImageJ 'unit' strings -> micrometres per unit
IJ_UNITS = {"micron": 1.0, "microns": 1.0, "um": 1.0, "µm": 1.0,
            "\\u00b5m": 1.0, "mm": 1000.0}
OME_UNITS = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1000.0}


def _ome_pixel_size(xml):
    import tifffile
    img = tifffile.xml2dict(xml)["OME"]["Image"]
    px = (img[0] if isinstance(img, list) else img)["Pixels"]
    if "PhysicalSizeX" not in px:
        return None
    unit = OME_UNITS.get(px.get("PhysicalSizeXUnit", "µm"))
    if unit is None:
        raise ValueError(f"OME PhysicalSizeXUnit {px.get('PhysicalSizeXUnit')!r}"
                         " is not a length unit this tool knows")
    return float(px["PhysicalSizeX"]) * unit


def _pixel_size_um(tf):
    """Pixel size in um from the ImageJ unit + XResolution (Fiji exports), the
    OME PhysicalSizeX (QuPath exports) or the TIFF ResolutionUnit, in that
    order.  None when no usable size is stored."""
    page = tf.pages[0]
    ij = tf.imagej_metadata or {}
    unit_um = IJ_UNITS.get(str(ij.get("unit", "")).lower())
    if unit_um is None and tf.is_ome:
        return _ome_pixel_size(tf.ome_metadata)
    xr, yr = page.tags.get("XResolution"), page.tags.get("YResolution")
    if xr is None or yr is None:
        return None
    if unit_um is None:
        ru = page.tags.get("ResolutionUnit")
        unit_um = {2: 25400.0, 3: 10000.0}.get(int(ru.value)) if ru else None
        if unit_um is None:
            return None
    (nx, dx), (ny, dy) = xr.value, yr.value
    px, py = dx / nx * unit_um, dy / ny * unit_um
    if not math.isclose(px, py, rel_tol=1e-6):
        raise ValueError(f"non-square pixels: {px} x {py} um")
    return px


def tiff_info(path):
    """Channels, image shape, dtype and pixel size of one section TIFF, from
    metadata only.  Channels may be the first axis (CYX, as Fiji and QuPath
    write them) or interleaved samples (YXS)."""
    import tifffile
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        kept = [(ax, n) for ax, n in zip(s.axes, s.shape) if n > 1 or ax in "YX"]
        axes = "".join(ax for ax, _ in kept)
        shape = tuple(n for _, n in kept)
        if axes == "YX":
            n_ch, hw = 1, shape
        elif axes == "CYX":
            n_ch, hw = shape[0], shape[1:]
        elif axes in ("YXS", "YXC"):
            n_ch, hw = shape[2], shape[:2]
        else:
            raise ValueError(f"unsupported layout: axes {s.axes}, shape {s.shape}")
        return dict(axes=axes, shape=shape, n_channels=n_ch, shape_yx=hw,
                    dtype=str(s.dtype), px_um=_pixel_size_um(tf),
                    levels=len(s.levels))


def _float(s):
    s = s.strip()
    return None if s == "" else float(s)


def _channel(s):
    """A channel number as the CSV holds it: a whole number from 1, None
    when blank."""
    s = s.strip()
    if s == "":
        return None
    n = int(s)
    if n < 1:
        raise ValueError(s)
    return n


def inspect(folder):
    """(data, problems, notes) for one animal folder.  `data` is None when
    the CSV itself cannot be used; otherwise it is the dict `load` returns,
    even when problems were found."""
    folder = pathlib.Path(folder)
    problems, notes = [], []
    if not folder.is_dir():
        return None, [f"{folder} is not a folder"], notes
    csv_path = folder / "sections.csv"
    if not csv_path.exists():
        msg = "no sections.csv in the folder"
        xlsx = sorted(p.name for p in folder.iterdir()
                      if p.suffix.lower() in (".xlsx", ".xls")
                      and not p.name.startswith("~$"))
        if xlsx:
            msg += (f"; found {', '.join(xlsx)}: in Excel use File > Save As, "
                    f"type 'CSV UTF-8 (Comma delimited)', name it sections.csv")
        return None, [msg], notes

    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rdr = csv.DictReader(f)
        header = [h.strip() for h in (rdr.fieldnames or [])]
        raw = [(i + 2, {(k or "").strip(): (v or "") for k, v in r.items()})
               for i, r in enumerate(rdr)]
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        return None, [f"sections.csv lacks the column(s) {', '.join(missing)}; "
                      f"start from docs/sections_template.csv"], notes
    extra = [h for h in header if h and h not in COLUMNS + CHANNEL_COLUMNS]
    # a channel column typed another way would be ignored and channel 1 read
    # as DAPI with nothing said, so it stops the run
    typo = [h for h in extra
            if any(w in h.lower() for w in ("dapi", "signal", "chan"))]
    if typo:
        problems.append(f"sections.csv has the column(s) {', '.join(typo)}: the "
                        f"channel columns are spelled {' and '.join(CHANNEL_COLUMNS)}")
    extra = [h for h in extra if h not in typo]
    if extra:
        notes.append(f"sections.csv has extra columns, ignored: {', '.join(extra)}")
    rows = [(ln, r) for ln, r in raw if any(r.get(c, "").strip() for c in COLUMNS)]
    if len(rows) < len(raw):
        notes.append(f"{len(raw) - len(rows)} empty lines in sections.csv ignored")
    if not rows:
        return None, ["sections.csv has no rows"], notes

    tiffs = {p.name: p for p in folder.iterdir()
             if p.suffix.lower() in TIFF_SUFFIXES}
    secs = []
    ages, tilts, files = set(), set(), {}
    typed = {col: set() for col in CHANNEL_COLUMNS}   # values seen, None = blank
    for ln, r in rows:
        s = dict(line=ln, file=r["file"].strip(), notes=r["notes"].strip())
        if not s["file"]:
            problems.append(f"line {ln}: file is blank")
        elif s["file"] in files:
            problems.append(f"line {ln}: {s['file']} is listed twice "
                            f"(also line {files[s['file']]})")
        else:
            files[s["file"]] = ln
            if s["file"] not in tiffs:
                hint = next((f"{s['file']}{x}" for x in TIFF_SUFFIXES
                             if f"{s['file']}{x}" in tiffs), None)
                problems.append(f"line {ln}: no file named {s['file']} in the "
                                f"folder" + (f" (did you mean {hint}?)" if hint
                                             else ""))
        if r["animal"].strip() != folder.name:
            problems.append(f"line {ln}: animal is {r['animal'].strip()!r}, "
                            f"the folder is {folder.name!r}")
        age = r["age"].strip()
        if age not in AGES:
            problems.append(f"line {ln}: age {age!r} is not one of {', '.join(AGES)}")
        ages.add(age)
        try:
            s["order"] = int(r["order"].strip())
        except ValueError:
            problems.append(f"line {ln}: order {r['order']!r} is not a whole number")
            s["order"] = None
        try:
            s["z_mm"] = _float(r["z_mm"])
        except ValueError:
            problems.append(f"line {ln}: z_mm {r['z_mm']!r} is not a number")
            s["z_mm"] = None
        zf = r["z_frame"].strip().lower()
        if s["z_mm"] is not None and zf != "abba":
            problems.append(f"line {ln}: z_frame must be 'abba' when z_mm is "
                            f"filled (got {r['z_frame'].strip()!r})")
        if s["z_mm"] is None and zf:
            notes.append(f"line {ln}: z_frame is {zf!r} but z_mm is blank")
        try:
            tilt = (_float(r["rotX_deg"]), _float(r["rotY_deg"]))
        except ValueError:
            problems.append(f"line {ln}: rotX_deg/rotY_deg "
                            f"{r['rotX_deg']!r}/{r['rotY_deg']!r} are not numbers")
            tilt = (None, None)
        if (tilt[0] is None) != (tilt[1] is None):
            problems.append(f"line {ln}: rotX_deg and rotY_deg must both be "
                            f"filled or both blank")
        elif tilt[0] is None and s["z_mm"] is not None:
            problems.append(f"line {ln}: z_mm is filled but rotX_deg/rotY_deg "
                            f"are blank; the atlas position needs the two angles")
        elif tilt[0] is not None:
            tilts.add(tilt)
        m = r["mirrored"].strip().lower()
        if m not in ("yes", "no", ""):
            problems.append(f"line {ln}: mirrored must be yes, no or blank "
                            f"(got {r['mirrored'].strip()!r})")
        s["mirrored"] = {"yes": True, "no": False}.get(m)
        for col in CHANNEL_COLUMNS:
            try:
                typed[col].add(_channel(r.get(col, "")))
            except ValueError:
                problems.append(f"line {ln}: {col} {r[col].strip()!r} is not a "
                                f"channel number (1, 2, 3, ...)")
        secs.append(s)

    if len(ages) > 1:
        problems.append(f"age differs between rows: {', '.join(sorted(ages))}")
    for col in CHANNEL_COLUMNS:
        if len(typed[col]) > 1:
            problems.append(f"{col} differs between rows: "
                            + ", ".join("blank" if v is None else str(v)
                                        for v in sorted(typed[col],
                                                        key=lambda v: v or 0))
                            + "; one animal has one channel order")
    # None from here on = not settled; a problem says why
    dapi = signal = None
    if all(len(v) == 1 for v in typed.values()):
        dapi = next(iter(typed["dapi_channel"])) or 1
        signal = next(iter(typed["signal_channel"]))
    if len(tilts) > 1:
        problems.append("rotX_deg/rotY_deg differ between rows: "
                        + ", ".join(f"({x:g}, {y:g})" for x, y in sorted(tilts))
                        + "; one brain has one tilt")
    orders = [s["order"] for s in secs if s["order"] is not None]
    if len(orders) == len(secs) and sorted(orders) != list(range(1, len(secs) + 1)):
        problems.append(f"order must run 1..{len(secs)} with each number once "
                        f"(got {sorted(orders)})")
    unlisted = sorted(set(tiffs) - set(files))
    if unlisted:
        problems.append(f"{len(unlisted)} TIFF(s) in the folder are not in "
                        f"sections.csv: {', '.join(unlisted)}")
    secs.sort(key=lambda s: (s["order"] is None, s["order"], s["line"]))
    zs = [s["z_mm"] for s in secs]
    for a, b in zip(secs, secs[1:]):
        if a["z_mm"] is not None and b["z_mm"] is not None and b["z_mm"] < a["z_mm"]:
            problems.append(f"z_mm goes down from order {a['order']} ({a['z_mm']}) "
                            f"to order {b['order']} ({b['z_mm']}); a typo?")
    n_blank = sum(s["mirrored"] is None for s in secs)
    if n_blank:
        notes.append(f"mirrored is blank on {n_blank} of {len(secs)} rows: "
                     f"those sections are taken as not mirrored")
    spaced = [n for n in files if " " in n]
    if spaced:
        notes.append(f"{len(spaced)} file names contain spaces; the spec asks "
                     f"for none")
    n_z = sum(z is not None for z in zs)
    if 0 < n_z < len(zs):
        notes.append(f"z_mm is filled on {n_z} of {len(zs)} rows: the atlas "
                     f"plane can only be taken from the CSV when every row has "
                     f"one, so it will be searched")

    px_seen, n_ch_seen = {}, set()
    for s in secs:
        p = tiffs.get(s["file"])
        s["path"] = str(p) if p else None
        s["shape_yx"] = None
        if p is None:
            continue
        try:
            info = tiff_info(p)
        except Exception as e:  # noqa: BLE001  (every failure is one problem)
            problems.append(f"{p.name}: cannot read as a TIFF ({e})")
            continue
        s["shape_yx"] = list(info["shape_yx"])
        n_ch_seen.add(info["n_channels"])
        if info["n_channels"] < N_CHANNELS:
            problems.append(f"{p.name}: {info['n_channels']} channel(s), the "
                            f"spec asks for at least {N_CHANNELS} (DAPI, signal)")
        for col, n in zip(CHANNEL_COLUMNS, (dapi, signal)):
            if n is not None and n > info["n_channels"]:
                problems.append(f"{p.name}: {col} is {n}, the file has "
                                f"{info['n_channels']} channel(s)")
        if info["dtype"] != "uint16":
            problems.append(f"{p.name}: pixels are {info['dtype']}, not 16-bit")
        if info["px_um"] is None:
            problems.append(f"{p.name}: no pixel size stored in the file")
        else:
            px_seen.setdefault(round(info["px_um"], 6), []).append(
                (p.name, info["px_um"]))
    if len(px_seen) > 1:
        problems.append("pixel size differs between files: "
                        + "; ".join(f"{k} um ({len(v)} files)"
                                    for k, v in sorted(px_seen.items())))
    if dapi is not None and signal is None:
        if n_ch_seen == {N_CHANNELS} and dapi <= N_CHANNELS:
            signal = 3 - dapi                   # the other channel of the two
        elif max(n_ch_seen, default=0) > N_CHANNELS:
            problems.append(f"signal_channel is blank and the TIFFs have "
                            f"{max(n_ch_seen)} channels: say which one is the "
                            f"signal")
    if dapi is not None and dapi == signal:
        problems.append(f"dapi_channel and signal_channel are both {dapi}; "
                        f"they are two different channels")
    if None not in (dapi, signal) and max(n_ch_seen, default=0) > N_CHANNELS:
        notes.append(f"the TIFFs have {max(n_ch_seen)} channels: only channel "
                     f"{dapi} (DAPI) and channel {signal} (signal) are read")

    data = dict(brain=folder.name, folder=str(folder),
                age=next(iter(ages)) if len(ages) == 1 else None,
                rotX_deg=next(iter(tilts))[0] if len(tilts) == 1 else None,
                rotY_deg=next(iter(tilts))[1] if len(tilts) == 1 else None,
                px_um=(next(iter(px_seen.values()))[0][1]
                       if len(px_seen) == 1 else None),
                n_channels=N_CHANNELS, dapi_channel=dapi,
                signal_channel=signal, sections=secs)
    return data, problems, notes


def check(folder):
    """(problems, notes) for one animal folder; no problems means `load` works."""
    _, problems, notes = inspect(folder)
    return problems, notes


def load(folder):
    """The folder's sections in cutting order plus the brain-level values, or
    a ValueError listing every problem `check` would print."""
    data, problems, notes = inspect(folder)
    if problems:
        raise ValueError(f"{folder} does not match docs/DATA_FOLDER.md:\n  "
                         + "\n  ".join(problems))
    for n in notes:
        print(f"  note: {n}", flush=True)
    return data


def plane_given(data):
    """True when every section has a z and the brain has its tilt, so the
    atlas plane can be taken from the CSV instead of searched."""
    return (data["rotX_deg"] is not None
            and all(s["z_mm"] is not None for s in data["sections"]))
