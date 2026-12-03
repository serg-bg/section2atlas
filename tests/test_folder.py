"""The animal-folder checker against small synthetic folders."""
import numpy as np
import pytest
import tifffile

from section2atlas import folder as fo

from synth import write_csv, write_tiff

PX_UM = 0.5
ROWS = [  # file, order, z_mm, z_frame, rotX, rotY, mirrored, notes
    ("A_s01.tif", 1, "5.0", "abba", "-10", "1", "no", ""),
    ("A_s02.tif", 2, "5.6", "abba", "-10", "1", "yes", "flipped"),
    ("A_s03.tif", 3, "6.1", "abba", "-10", "1", "", ""),
]


@pytest.fixture
def good(tmp_path):
    folder = tmp_path / "A"
    folder.mkdir()
    for r in ROWS:
        write_tiff(folder / r[0])
    write_csv(folder, ROWS)
    return folder


def test_good_folder_has_no_problems(good):
    data, problems, notes = fo.inspect(good)
    assert problems == []
    assert notes == ["mirrored is blank on 1 of 3 rows: those sections are "
                     "taken as not mirrored"]
    assert data["brain"] == "A" and data["age"] == "P14"
    assert (data["rotX_deg"], data["rotY_deg"]) == (-10.0, 1.0)
    assert data["px_um"] == pytest.approx(PX_UM)
    assert [s["order"] for s in data["sections"]] == [1, 2, 3]
    assert [s["mirrored"] for s in data["sections"]] == [False, True, None]
    assert data["sections"][1]["notes"] == "flipped"
    assert fo.plane_given(data)
    assert fo.load(good)["sections"][0]["path"] == str(good / "A_s01.tif")


def test_bom_and_crlf_are_fine(good):
    write_csv(good, ROWS, bom=True)
    assert fo.check(good)[0] == []


def test_tiff_info_reads_fiji_metadata(good):
    info = fo.tiff_info(good / "A_s01.tif")
    assert info["axes"] == "CYX" and info["n_channels"] == 2
    assert info["shape_yx"] == (8, 10) and info["dtype"] == "uint16"
    assert info["px_um"] == pytest.approx(PX_UM)


def test_missing_csv_points_at_an_xlsx(tmp_path):
    folder = tmp_path / "A"
    folder.mkdir()
    (folder / "CSV UTF-8.xlsx").write_bytes(b"PK")
    problems, _ = fo.check(folder)
    assert len(problems) == 1
    assert "no sections.csv" in problems[0] and "CSV UTF-8.xlsx" in problems[0]
    assert "Save As" in problems[0]


def test_missing_column_is_fatal(good):
    write_csv(good, ROWS, header=[c for c in fo.COLUMNS if c != "z_frame"])
    problems, _ = fo.check(good)
    assert problems == ["sections.csv lacks the column(s) z_frame; start from "
                        "docs/sections_template.csv"]


def test_file_name_without_extension_gets_a_hint(good):
    rows = [("A_s01",) + ROWS[0][1:]] + ROWS[1:]
    write_csv(good, rows)
    problems, _ = fo.check(good)
    assert any("did you mean A_s01.tif?" in p for p in problems)
    assert any("not in sections.csv: A_s01.tif" in p for p in problems)


def test_row_rules(good):
    rows = [
        ("A_s01.tif", 1, "5.0", "", "-10", "1", "no", ""),       # z_frame blank
        ("A_s02.tif", 2, "4.9", "abba", "-10", "2", "maybe", ""),  # z down, tilt, mirrored
        ("A_s03.tif", 2, "", "abba", "", "", "", ""),            # order twice
    ]
    write_csv(good, rows, age="P9")
    data, problems, notes = fo.inspect(good)
    text = "\n".join(problems)
    assert "z_frame must be 'abba'" in text
    assert "z_mm goes down from order 1 (5.0) to order 2 (4.9)" in text
    assert "mirrored must be yes, no or blank" in text
    assert "age 'P9'" in text
    assert "order must run 1..3" in text
    assert "rotX_deg/rotY_deg differ between rows" in text
    assert any("z_frame is 'abba' but z_mm is blank" in n for n in notes)
    assert not fo.plane_given(data)
    with pytest.raises(ValueError, match="does not match docs/DATA_FOLDER.md"):
        fo.load(good)


def test_z_without_tilt_is_a_problem(good):
    rows = [(r[0], r[1], r[2], r[3], "", "", r[6], r[7]) for r in ROWS]
    write_csv(good, rows)
    problems, _ = fo.check(good)
    assert all("z_mm is filled but rotX_deg/rotY_deg are blank" in p
               for p in problems) and len(problems) == 3


def test_partial_z_is_a_note_not_a_problem(good):
    rows = ROWS[:2] + [("A_s03.tif", 3, "", "", "", "", "no", "not registered")]
    write_csv(good, rows)
    data, problems, notes = fo.inspect(good)
    assert problems == []
    assert any("z_mm is filled on 2 of 3 rows" in n for n in notes)
    assert not fo.plane_given(data)


def test_wrong_animal_and_spaces(tmp_path):
    folder = tmp_path / "B"
    folder.mkdir()
    rows = [("B s01.tif",) + ROWS[0][1:]]
    write_tiff(folder / "B s01.tif")
    write_csv(folder, rows, animal="A")
    data, problems, notes = fo.inspect(folder)
    assert problems == ["line 2: animal is 'A', the folder is 'B'"]
    assert any("file names contain spaces" in n for n in notes)


def test_tiff_rules(good):
    write_tiff(good / "A_s01.tif", n_channels=1)
    write_tiff(good / "A_s02.tif", dtype=np.uint8)
    write_tiff(good / "A_s03.tif", px_um=None)
    problems, _ = fo.check(good)
    text = "\n".join(problems)
    assert "A_s01.tif: 1 channel(s), the spec asks for at least 2" in text
    assert "A_s02.tif: pixels are uint8, not 16-bit" in text
    assert "A_s03.tif: no pixel size stored in the file" in text


def test_channels_default_to_dapi_1_signal_2(good):
    data, problems, _ = fo.inspect(good)          # a CSV without the columns
    assert problems == []
    assert (data["dapi_channel"], data["signal_channel"]) == (1, 2)


def test_dapi_last_of_two_channels_needs_only_dapi_channel(good):
    write_csv(good, ROWS, channels={"dapi_channel": "2"})
    data, problems, notes = fo.inspect(good)
    assert problems == []
    assert (data["dapi_channel"], data["signal_channel"]) == (2, 1)
    assert not any("extra columns" in n for n in notes)


def test_three_channel_files_name_both_channels(good):
    for r in ROWS:
        write_tiff(good / r[0], n_channels=3)
    write_csv(good, ROWS, channels={"dapi_channel": "3", "signal_channel": "1"})
    data, problems, notes = fo.inspect(good)
    assert problems == []
    assert (data["dapi_channel"], data["signal_channel"]) == (3, 1)
    assert ("the TIFFs have 3 channels: only channel 3 (DAPI) and channel 1 "
            "(signal) are read") in notes
    # the signal of a three-channel file is never guessed
    write_csv(good, ROWS, channels={"dapi_channel": "3"})
    data, problems, _ = fo.inspect(good)
    assert problems == ["signal_channel is blank and the TIFFs have 3 "
                        "channels: say which one is the signal"]
    assert data["signal_channel"] is None


def test_channel_rules(good):
    def problems(**channels):
        write_csv(good, ROWS, channels=channels)
        return fo.check(good)[0]

    assert problems(dapi_channel="3") == [
        f"A_s0{k}.tif: dapi_channel is 3, the file has 2 channel(s)"
        for k in (1, 2, 3)]
    assert problems(dapi_channel="2", signal_channel="2") == [
        "dapi_channel and signal_channel are both 2; they are two different "
        "channels"]
    assert problems(dapi_channel=["2", "", "2"]) == [
        "dapi_channel differs between rows: blank, 2; one animal has one "
        "channel order"]
    assert problems(signal_channel=["0", "x", "1.5"]) == [
        "line 2: signal_channel '0' is not a channel number (1, 2, 3, ...)",
        "line 3: signal_channel 'x' is not a channel number (1, 2, 3, ...)",
        "line 4: signal_channel '1.5' is not a channel number (1, 2, 3, ...)"]


@pytest.mark.parametrize("name", ["DAPI_channel", "Dapi Channel", "dapi_chanel",
                                  "DAPI", "signal"])
def test_misspelled_channel_column_is_a_problem(good, name):
    """Ignored, it would leave DAPI on channel 1 with nothing said."""
    write_csv(good, ROWS, channels={name: "2", "plate": "7"})
    problems, notes = fo.check(good)
    assert problems == [f"sections.csv has the column(s) {name}: the channel "
                        f"columns are spelled dapi_channel and signal_channel"]
    assert "sections.csv has extra columns, ignored: plate" in notes


def test_pixel_size_must_agree(good):
    write_tiff(good / "A_s03.tif", px_um=1.0)
    problems, _ = fo.check(good)
    assert len(problems) == 1 and "pixel size differs between files" in problems[0]


def test_ome_pixel_size(tmp_path):
    p = tmp_path / "o.ome.tif"
    arr = np.zeros((2, 4, 6), np.uint16)
    tifffile.imwrite(p, arr, metadata={"axes": "CYX", "PhysicalSizeX": 0.65,
                                       "PhysicalSizeXUnit": "µm",
                                       "PhysicalSizeY": 0.65,
                                       "PhysicalSizeYUnit": "µm"})
    info = fo.tiff_info(p)
    assert info["n_channels"] == 2 and info["px_um"] == pytest.approx(0.65)
