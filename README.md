# section2atlas

section2atlas registers coronal brain sections from P7, P14, and P21 mice to
the DeMBA developmental mouse brain atlas. It then measures fluorescence in
every atlas region, with the left and right hemispheres kept apart. You give
it the sections and, if you have it, the atlas position you found in ABBA. It
gives you a table.

## What you need

- A data folder laid out as
  [What to put in the data folder](docs/DATA_FOLDER.md) describes. Send that
  page to whoever exports the sections.
- A computer with Linux, Windows, or macOS 15 or later on Apple Silicon.
- [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs
  Python 3.11 and every library the tool needs.
- About 1.5 GB of disk for the three DeMBA atlases, one for each age.

The atlases are not in this repository.
`section2atlas atlas fetch` downloads them once from BrainGlobe's atlas store
at gin.g-node.org and checks them against the digests the pipeline was
validated with. A run without them stops and tells you to run that command.
The atlases go to your user cache folder, and `section2atlas doctor` prints
where. To keep them somewhere else, set `S2A_ATLAS_CACHE` or put
`--atlas-cache <folder>` before the command.

## Install

    git clone https://github.com/serg-bg/section2atlas.git
    cd section2atlas
    uv sync
    uv run section2atlas doctor

`doctor` checks the Python version, the libraries, and the atlas cache, and
marks each check `ok` or `FAIL`.

## Run

    uv run section2atlas atlas fetch              # once per computer
    uv run section2atlas check <animal folder>    # checks the folder and the CSV, changes nothing
    uv run section2atlas run <animal folder>      # registers and measures one animal
    uv run section2atlas batch <data folder>      # every animal folder inside it

`run` writes to a `runs/` folder next to the animal folder. `batch` writes to
a `runs/` folder inside the data folder and also leaves three files there.
`batch.log` holds everything the batch printed. `readout_all.csv` and
`sections_all.csv` stack the tables of every animal that finished, with an
`animal` column first.

To write the results somewhere else, put `--runs <folder>` before the command.
To ignore the atlas position in the CSV and let the tool search for it, add
`--plane search` to `run` or `batch`. To run one stage at a time, see
`uv run section2atlas stage --help`.

## What you get

`runs/<animal>/` holds:

| File | Content |
| --- | --- |
| `readout.csv` | One row per section and atlas region, left and right side by side. |
| `section_qc.csv` | One row per section: atlas position, QC verdict with its reasons, signal side, mirror verdict. |
| `labels/` | One 16-bit TIFF per section, the same size and orientation as your file, with the atlas region of every pixel as a number. The same number means the same region in every animal. `legend.csv` next to the TIFFs lists every number, and the table's `label_image_value` column holds the same number. 0 is outside. Open one over your section in Fiji or QuPath. |
| `qc/` | One image per stage. Look at them before you trust the numbers. |
| `run.log` | Everything the run printed, starting with the version that produced it. |
| `.work/` | The tool's working files. You can delete them once the run is done. |

`readout.csv` gives, for each hemisphere, the region's area, the mean
intensity, and the fraction of the region's area that is labeled. Then it
gives left minus right for the last two. The `red_` columns hold the signal
channel, and the `dapi_` columns hold DAPI as a control. Drop the rows whose
`qc` is `review`. [What the columns mean](docs/COLUMNS.md) explains every
column of both tables, how the tool computes it, and when a cell is blank.

## How it works

For each animal folder, the pipeline:

1. Reads each section, flips the ones marked mirrored, finds the tissue, and
   scales it to the atlas from the pixel size in the file.
2. Takes the atlas plane from the CSV. When the CSV has none, it searches for
   the cutting angles and the plane instead.
3. Finds each section's in-plane rotation and shift.
4. Refines the fit with elastix, an affine warp followed by a B-spline warp.
5. Flags sections whose registration looks unreliable.
6. Carries the atlas labels onto the original pixels and sums the
   fluorescence per region. The tool never resamples the pixels it measures.
7. Looks for mirror-mounted sections by the side the signal lands on.

The signal-side checks expect signal in one hemisphere only, the left one
(`LABELING_SIDE` in `src/section2atlas/config.py`). They report and never
flip a section.

## Run the tests

    uv run pytest

The suite has 86 tests. They use synthetic data and need neither the atlases
nor a network connection.

## Third-party data

`src/section2atlas/data/allen_structures.json` holds the region ids,
acronyms, names, and structure paths of the Allen adult mouse brain structure
graph 1. It comes from the Allen Institute's API at
`https://api.brain-map.org/api/v2/structure_graph_download/1.json`, fetched
on 2026-08-11. Its use is subject to the Allen Institute's terms of use.

## License

section2atlas is free software under the GNU General Public License, version 3.
See [LICENSE](LICENSE).
