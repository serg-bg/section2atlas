"""The package imports without path hacks and the command reaches each stage."""
import importlib
import subprocess
import sys

import pytest

from section2atlas import cli
from synth import make_folder

MODULES = ["section2atlas.config", "section2atlas.abba_reslice",
           "section2atlas.core.io", "section2atlas.core.canvas",
           "section2atlas.core.geometry", "section2atlas.core.scoring",
           "section2atlas.core.elastix_recipe"] + [m for m, _ in cli.STAGES.values()]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    assert importlib.import_module(name)


def test_help_exits_zero():
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0


@pytest.mark.parametrize("stage", list(cli.STAGES))
def test_stage_help_reaches_the_stage_parser(stage, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["stage", stage, "--help"])
    assert e.value.code == 0
    assert ("folder" if stage == "s01" else "brain") in capsys.readouterr().out


def test_check_reports_and_exits_nonzero(tmp_path, capsys):
    folder = make_folder(tmp_path)
    assert cli.main(["check", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "3 sections, age P14" in out and "taken from the CSV" in out
    assert "DAPI = channel 1, signal = channel 2" in out
    (folder / "A_s03.tif").unlink()
    assert cli.main(["check", str(folder)]) == 1
    assert "no file named A_s03.tif" in capsys.readouterr().out


@pytest.fixture
def stub_assemble(monkeypatch):
    from section2atlas import outputs
    monkeypatch.setattr(outputs, "assemble", lambda brain: None)


def test_run_picks_the_plane_and_orders_the_stages(tmp_path, monkeypatch, stub_assemble):
    from section2atlas import config as cfg
    calls = []
    monkeypatch.setattr(cli, "run_stage", lambda n, a: calls.append((n, a)) or 0)
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    folder = make_folder(tmp_path)
    assert cli.main(["run", str(folder)]) == 0
    assert [c[0] for c in calls] == ["s01", "s02", "s03", "s04", "s05", "s06"]
    log = (tmp_path / "runs" / "A" / "run.log").read_text(encoding="utf-8")
    assert log.startswith("section2atlas ") and "plane: auto" in log
    assert "==== A s01" in log and "A: 6 stages" in log
    assert calls[0][1] == [str(folder)] and calls[1][1] == ["A", "--plane", "given"]
    calls.clear()
    assert cli.main(["run", str(folder), "--plane", "search"]) == 0
    assert [c[0] for c in calls] == ["s01", "s02t", "s02", "s03", "s04", "s05", "s06"]
    assert calls[2][1] == ["A", "--plane", "search"]


def test_run_refuses_bad_folders_and_stale_tilts(tmp_path, monkeypatch, stub_assemble):
    from section2atlas import config as cfg
    monkeypatch.setattr(cli, "run_stage", lambda n, a: 0)
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    with pytest.raises(SystemExit, match="fix the problems above"):
        cli.main(["run", str(tmp_path)])
    rows = [("C_s01.tif", 1, "", "", "", "", "no", "")]
    partial = make_folder(tmp_path, "C", rows)
    with pytest.raises(SystemExit, match="--plane given needs z_mm"):
        cli.main(["run", str(partial), "--plane", "given"])
    folder = make_folder(tmp_path)
    cfg.stage_dir("A", "s02t").mkdir(parents=True)
    (cfg.stage_dir("A", "s02t") / "tilt.json").write_text("{}")
    with pytest.raises(SystemExit, match="searched tilt"):
        cli.main(["run", str(folder)])
    assert "searched tilt" in (tmp_path / "runs" / "A" / "run.log").read_text(encoding="utf-8")


def test_run_stops_at_the_failing_stage(tmp_path, monkeypatch, stub_assemble):
    from section2atlas import config as cfg
    monkeypatch.setattr(cli, "run_stage", lambda n, a: 2 if n == "s03" else 0)
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    folder = make_folder(tmp_path)
    with pytest.raises(SystemExit, match="A: s03 failed"):
        cli.main(["run", str(folder)])
    assert "A: s03 failed" in (tmp_path / "runs" / "A" / "run.log").read_text(encoding="utf-8")


def test_batch_continues_past_a_bad_folder(tmp_path, monkeypatch, capsys):
    from section2atlas import config as cfg
    from section2atlas import outputs

    def fake_assemble(brain):
        run = cfg.run_dir(brain)
        (run / "readout.csv").write_text("section_number,qc\n1,pass\n", encoding="utf-8")
        (run / "section_qc.csv").write_text("section_number,file\n1,A_s01.tif\n", encoding="utf-8")

    monkeypatch.setattr(outputs, "assemble", fake_assemble)
    monkeypatch.setattr(cli, "run_stage", lambda n, a: 0)
    monkeypatch.setattr(cfg, "RUNS", tmp_path / "runs")
    data = tmp_path / "data"
    data.mkdir()
    make_folder(data, "A")
    bad = make_folder(data, "B")
    (bad / "B_s01.tif").unlink()
    (data / "notes").mkdir()                       # no sections.csv: skipped
    assert cli.main(["batch", str(data)]) == 1
    out = capsys.readouterr().out
    assert "A                              ok" in out
    assert "B                              FAILED" in out
    assert "NOT in them: B" in out
    log = (cfg.RUNS / "batch.log").read_text(encoding="utf-8")
    assert log.startswith("section2atlas ") and "data folder:" in log
    assert "==== A s01" in log and "B                              FAILED" in log
    assert (cfg.RUNS / "readout_all.csv").read_text(encoding="utf-8") == (
        "animal,section_number,qc\nA,1,pass\n")
    assert (cfg.RUNS / "sections_all.csv").read_text(encoding="utf-8") == (
        "animal,section_number,file\nA,1,A_s01.tif\n")
    with pytest.raises(SystemExit, match="no subfolder with a sections.csv"):
        cli.main(["batch", str(data / "notes")])
    with pytest.raises(SystemExit, match="is not a folder"):
        cli.main(["batch", str(tmp_path / "nowhere")])


def test_run_stage_copies_the_child_output(capsys):
    assert cli.run_stage("s01", ["--help"]) == 0
    assert "folder" in capsys.readouterr().out


def test_runs_and_atlas_cache_flags_reach_config(tmp_path):
    """Through a subprocess: config reads the environment at import."""
    out = subprocess.run(
        [sys.executable, "-m", "section2atlas.cli", "--runs", str(tmp_path / "r"),
         "--atlas-cache", str(tmp_path / "a"), "doctor"],
        capture_output=True, text=True).stdout
    assert str(tmp_path / "r") in out
    assert str(tmp_path / "a") in out
