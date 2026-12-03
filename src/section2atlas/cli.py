"""The `section2atlas` command.

Every stage keeps its own argparse interface; `section2atlas stage <name>
...` hands the remaining arguments to it unchanged.  Stages are imported
lazily on purpose: each one sets its BLAS thread environment at import time,
before numpy loads, and that must keep happening first.
"""
import argparse
import contextlib
import datetime
import importlib
import importlib.metadata
import os
import pathlib
import platform
import subprocess
import sys
import time

STAGE_AGES = ("P7", "P14", "P21")     # mirrors config.ATLASES, which is lazy

STAGES = {
    "s01": ("section2atlas.stages.s01_normalize", "ingest one animal folder"),
    "s02t": ("section2atlas.stages.s02t_tilt_search", "blind search of the cutting tilt"),
    "s02": ("section2atlas.stages.s02_pose_search", "atlas plane and in-plane rotation per section"),
    "s03": ("section2atlas.stages.s03_refine", "elastix refinement"),
    "s04": ("section2atlas.stages.s04_qc", "QC gate"),
    "s05": ("section2atlas.stages.s05_readout", "fluorescence per atlas region"),
    "s06": ("section2atlas.stages.s06_mirror_check", "mirror-mounted section check"),
}

PLANE_CHOICES = ("auto", "given", "search")


def cmd_stage(a):
    module_name = STAGES[a.name][0]
    sys.argv = [f"section2atlas stage {a.name}", *a.args]
    importlib.import_module(module_name).main()


def cmd_atlas(a):
    from section2atlas import atlas
    from section2atlas import config as cfg

    ages = a.age or list(cfg.ATLASES)
    if a.atlas_cmd == "check":
        ok = True
        for age in ages:
            problems = atlas.check(age)
            ok = ok and not problems
            print(f"  {'ok' if not problems else 'FAIL':<4} atlas {age:<4} "
                  + (str(cfg.ATLAS_CACHE) if not problems else "; ".join(problems)))
        return 0 if ok else 1
    if a.source is not None and len(ages) != 1:
        raise SystemExit("--source converts one atlas: pass --age with it")
    print(f"atlas cache: {cfg.ATLAS_CACHE}")
    for age in ages:
        atlas.fetch(age, force=a.force, source=a.source)
    return 0


def inspect_folder(folder):
    """The check report for one animal folder as lines, with the folder's
    data and its number of problems."""
    from section2atlas import folder as fo

    data, problems, notes = fo.inspect(folder)
    lines = [f"  note  {n}" for n in notes] + [f"  FAIL  {p}" for p in problems]
    if data is not None and data["age"] is not None:
        n = len(data["sections"])
        n_z = sum(s["z_mm"] is not None for s in data["sections"])
        tilt = (f"tilt ({data['rotX_deg']:+g}, {data['rotY_deg']:+g}) deg"
                if data["rotX_deg"] is not None else "no tilt")
        px = (f"{data['px_um']:.4f} um/px" if data["px_um"] is not None
              else "pixel size unknown")
        ch = (f"DAPI = channel {data['dapi_channel']}, signal = channel "
              f"{data['signal_channel']}"
              if None not in (data["dapi_channel"], data["signal_channel"])
              else "channels not settled")
        lines.append(f"  {n} sections, age {data['age']}, {px}, {ch}; z on "
                     f"{n_z}/{n} rows, {tilt}: the atlas plane will be "
                     + ("taken from the CSV" if fo.plane_given(data) else "searched"))
    k = len(problems)
    lines.append(f"{folder}: " + ("ok" if not k else f"{k} problem{'s' if k != 1 else ''}"))
    return data, lines, k


def cmd_check(a):
    data, lines, k = inspect_folder(a.folder)
    print("\n".join(lines))
    return 0 if k == 0 else 1


class Tee:
    """sys.stdout while an animal runs: everything printed also lands in its
    run.log.  Anything else asked of it is answered by the real stream."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextlib.contextmanager
def logging_to(path):
    """Route sys.stdout through a Tee into `path` for the block; the real
    stdout is back afterwards whatever happened inside."""
    with open(path, "w", encoding="utf-8") as log:
        real, sys.stdout = sys.stdout, Tee(sys.stdout, log)
        try:
            yield log
        finally:
            sys.stdout = real


def log_header(folder, plane, what="animal folder"):
    """First lines of run.log: what produced the run, on what, when."""
    from section2atlas import config as cfg

    try:
        commit = subprocess.run(
            ["git", "-C", str(cfg.PIPE), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown (not a git checkout)"
    return "\n".join([
        f"section2atlas {importlib.metadata.version('section2atlas')}, commit {commit}",
        f"date: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"{what}: {folder}",
        f"plane: {plane}",
        f"runs: {cfg.RUNS}",
        f"host: {platform.system()} {platform.machine()}, "
        f"Python {platform.python_version()}",
    ])


def run_stage(name, args):
    """One stage in its own process, exactly as `section2atlas stage` runs
    it.  Its output (stdout and stderr, unbuffered) is copied line by line
    to sys.stdout, so the run log sees it too.  Returns the exit code."""
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "section2atlas.cli", "stage", name, *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    return proc.wait()


def run_folder(folder, plane):
    """check, then every stage in order, then the files a person reads.
    Everything printed also goes to runs/<brain>/run.log.  The plane comes
    from the CSV when every row has z and the brain has its tilt (plane
    'auto' or 'given'), else the tilt and the planes are searched.  Raises
    SystemExit on the first failure, with the stage named."""
    from section2atlas import config as cfg
    from section2atlas import folder as fo
    from section2atlas import outputs

    folder = pathlib.Path(folder).resolve()
    data, lines, k = inspect_folder(folder)
    if k:
        print("\n".join(lines))
        raise SystemExit(f"{folder}: fix the problems above first")
    brain = data["brain"]
    run = cfg.run_dir(brain)
    run.mkdir(parents=True, exist_ok=True)
    with logging_to(run / "run.log") as log:
        try:
            print(log_header(folder, plane))
            print("\n".join(lines))
            given = fo.plane_given(data)
            if plane == "given" and not given:
                raise SystemExit(f"{brain}: --plane given needs z_mm on every row "
                                 f"and rotX_deg/rotY_deg; this CSV does not have them")
            given = given and plane != "search"
            tilt = cfg.stage_dir(brain, "s02t") / "tilt.json"
            if given and tilt.exists():
                raise SystemExit(f"{brain}: {tilt} "
                                 f"is a searched tilt and would override the CSV's; "
                                 f"delete it or use --runs for a fresh folder")
            if plane == "search" and data["rotX_deg"] is not None:
                print(f"  --plane search: the CSV's angles and z are kept for "
                      f"comparison only", flush=True)
            stages = ([("s01", [str(folder)])]
                      + ([] if given else [("s02t", [brain])])
                      + [("s02", [brain, "--plane", "given" if given else "search"])]
                      + [(name, [brain]) for name in ("s03", "s04", "s05", "s06")])
            print(f"\n{brain}: {len(stages)} stages, plane "
                  f"{'from the CSV' if given else 'searched'}, results in {run}",
                  flush=True)
            for name, args in stages:
                t0 = time.time()
                print(f"\n==== {brain} {name} ({STAGES[name][1]})", flush=True)
                rc = run_stage(name, args)
                print(f"==== {brain} {name}: "
                      f"{'done' if rc == 0 else f'FAILED (exit {rc})'} "
                      f"in {time.time() - t0:.0f} s", flush=True)
                if rc:
                    raise SystemExit(f"{brain}: {name} failed; its output is above "
                                     f"and the stages before it are in "
                                     f"{run / cfg.WORK}")
            outputs.assemble(brain)
            print(f"\n{brain}: done. In {run}: readout.csv (the table), "
                  f"section_qc.csv (one row per section), labels/ (the atlas "
                  f"regions on your pixels), qc/ (the images), run.log (this "
                  f"output)", flush=True)
        except SystemExit as e:
            log.write(f"\n{e}\n")
            raise


def cmd_run(a):
    if os.environ.get("S2A_RUNS") is None:      # README: runs/ next to the animal
        os.environ["S2A_RUNS"] = str(a.folder.resolve().parent / "runs")
    run_folder(a.folder, a.plane)
    return 0


def cmd_batch(a):
    """Every animal folder in turn, then the stacked tables.  Everything
    printed also goes to RUNS/batch.log (each animal's run.log too)."""
    data_dir = a.folder.resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"{data_dir} is not a folder")
    if os.environ.get("S2A_RUNS") is None:
        os.environ["S2A_RUNS"] = str(data_dir / "runs")
    from section2atlas import config as cfg
    from section2atlas import outputs

    folders = sorted(p for p in data_dir.iterdir()
                     if p.is_dir() and (p / "sections.csv").exists())
    if not folders:
        raise SystemExit(f"{data_dir}: no subfolder with a sections.csv")
    cfg.RUNS.mkdir(parents=True, exist_ok=True)
    with logging_to(cfg.RUNS / "batch.log"):
        print(log_header(data_dir, a.plane, what="data folder"))
        print(f"batch: {len(folders)} animal folders, results in {cfg.RUNS}")
        results = []
        for f in folders:
            try:
                run_folder(f, a.plane)
                results.append((f.name, "ok"))
            except SystemExit as e:
                print(f"!! {e}", flush=True)
                results.append((f.name, f"FAILED: {e}"))
        done = [name for name, s in results if s == "ok"]
        failed = [name for name, s in results if s != "ok"]
        outputs.batch_tables(done)
        print("\nbatch summary:")
        for name, status in results:
            print(f"  {name:<30} {status}")
        print(f"  readout_all.csv and sections_all.csv hold the {len(done)} "
              f"animal(s) that finished"
              + (f"; NOT in them: {', '.join(failed)}" if failed else ""),
              flush=True)
    return 0 if not failed else 1


def cmd_doctor(a):
    from section2atlas import config as cfg

    ok = True

    def row(status, label, detail=""):
        nonlocal ok
        if status == "FAIL":
            ok = False
        print(f"  {status:<4} {label:<22} {detail}")

    print(f"section2atlas doctor on {platform.system()} {platform.machine()}, "
          f"Python {platform.python_version()} ({sys.executable})")
    v = sys.version_info
    row("ok" if (3, 10) <= v[:2] < (3, 12) else "FAIL", "python",
        f"{v.major}.{v.minor} (itk-elastix needs 3.10 or 3.11)")
    for mod in ("numpy", "scipy", "tifffile", "imagecodecs", "matplotlib"):
        try:
            m = importlib.import_module(mod)
            row("ok", mod, getattr(m, "__version__", ""))
        except ImportError as e:
            row("FAIL", mod, f"import failed: {e}")
    try:
        import itk
        itk.ElastixRegistrationMethod  # noqa: B018  (attribute lookup proves elastix is wrapped)
        from importlib.metadata import version
        row("ok", "itk-elastix", f"{version('itk-elastix')} (ITK {itk.Version.GetITKVersion()})")
    except (ImportError, AttributeError) as e:
        row("FAIL", "itk-elastix", f"{type(e).__name__}: {e}")
    row("ok", "cpu count", str(os.cpu_count()))
    cache = cfg.ATLAS_CACHE
    for age, tag in cfg.ATLASES.items():
        missing = [k for k in ("reference", "annotation")
                   if not (cache / f"{tag}_{k}.npy").exists()]
        row("ok" if not missing else "FAIL", f"atlas {age}",
            str(cache) if not missing
            else f"missing in {cache}: run `section2atlas atlas fetch`")
    row("ok" if cfg.STRUCTURES.exists() else "FAIL", "structure names",
        str(cfg.STRUCTURES))
    row("ok", "runs directory", str(cfg.RUNS))
    print("all checks passed" if ok else "some checks FAILED (see above)")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="section2atlas",
        description="Register coronal mouse brain sections to the DeMBA atlas "
                    "and read out fluorescence per region.")
    ap.add_argument("--runs", type=pathlib.Path, metavar="DIR",
                    help="where runs/<brain>/ outputs go (default: $S2A_RUNS; "
                         "else ./runs for `stage`, and runs/ next to the data "
                         "for `run` and `batch`)")
    ap.add_argument("--atlas-cache", type=pathlib.Path, metavar="DIR",
                    help="folder holding the atlas .npy files (default: the "
                         "user cache folder, or $S2A_ATLAS_CACHE)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check Python, the libraries and the atlas cache"
                   ).set_defaults(func=cmd_doctor)
    c = sub.add_parser("check", help="check an animal folder against "
                       "docs/DATA_FOLDER.md; changes nothing")
    c.add_argument("folder", type=pathlib.Path)
    c.set_defaults(func=cmd_check)
    s = sub.add_parser("stage", help="run one pipeline stage on one brain")
    s.add_argument("name", choices=list(STAGES),
                   help="; ".join(f"{k}: {v[1]}" for k, v in STAGES.items()))
    s.add_argument("args", nargs=argparse.REMAINDER,
                   help="arguments for the stage: the animal folder for s01, "
                        "the brain name after, e.g. <brain> --plane given")
    s.set_defaults(func=cmd_stage)
    at = sub.add_parser("atlas", help="download or verify the DeMBA atlases")
    atsub = at.add_subparsers(dest="atlas_cmd", required=True)
    f = atsub.add_parser("fetch", help="download the atlases into the cache "
                         "(about 1.2 GB; skips ages already verified)")
    f.add_argument("--age", action="append", choices=list(STAGE_AGES),
                   help="one age (repeatable); default: all three")
    f.add_argument("--force", action="store_true",
                   help="fetch even if the cache already verifies")
    f.add_argument("--source", type=pathlib.Path,
                   help="convert this BrainGlobe tarball or extracted folder "
                        "instead of downloading (one --age)")
    f.set_defaults(func=cmd_atlas)
    c = atsub.add_parser("check", help="verify the cached atlases against "
                         "the digests the pipeline was validated with")
    c.add_argument("--age", action="append", choices=list(STAGE_AGES))
    c.set_defaults(func=cmd_atlas)
    r = sub.add_parser("run", help="check, register and measure one animal folder")
    r.add_argument("folder", type=pathlib.Path)
    r.add_argument("--plane", choices=PLANE_CHOICES, default="auto",
                   help="auto: from the CSV when it has z and the angles on "
                        "every row, else searched; given/search force one")
    r.set_defaults(func=cmd_run)
    b = sub.add_parser("batch", help="run every animal folder inside a data folder")
    b.add_argument("folder", type=pathlib.Path)
    b.add_argument("--plane", choices=PLANE_CHOICES, default="auto")
    b.set_defaults(func=cmd_batch)
    a = ap.parse_args(argv)
    # config reads these at import, and every command imports it lazily
    if a.runs is not None:
        os.environ["S2A_RUNS"] = str(a.runs.resolve())
    if a.atlas_cache is not None:
        os.environ["S2A_ATLAS_CACHE"] = str(a.atlas_cache.resolve())
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
