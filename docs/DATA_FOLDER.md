# What to put in the data folder

One folder per animal. In it, one TIFF per section and a `sections.csv` that
lists them.

    P14_brain5/
        sections.csv
        P14_brain5_s01.tif
        P14_brain5_s02.tif

Name the folder with the animal's ID. No spaces in folder
or file names. If ABBA saved a state file for this brain, drop it in the
folder too.

## The TIFFs

- DAPI and the signal channel, in the same channel order in every file. If
  DAPI is not channel 1, write its number in the `dapi_channel` column. Do not
  reorder the channels. A file can hold more channels, and the pipeline
  reads only those two.
- Full resolution, 16-bit, untouched pixels. No downsampling, no brightness
  or contrast changes. The pipeline sums raw pixel values, so edited pixels
  give wrong numbers.
- Pixel size in µm saved in the file. QuPath and Fiji do this by default.
  Check one file with **Image > Properties** in Fiji.
- The whole section in the frame, dorsal side up, within about 45 degrees.
  If a section was mounted upside down, rotate the image 180 degrees before
  you export.
- If a section is mirrored, with left and right swapped, export it as it is
  and write `yes` in the `mirrored` column. A rotation can't fix that. The
  pipeline flips it.

## sections.csv

One row per TIFF. Start from `sections_template.csv`. Its three rows hold
example values: replace them with yours. In Excel, save as
"CSV UTF-8" and name the file `sections.csv`. An `.xlsx` file is not a CSV.

| Column | What to put |
| --- | --- |
| `file` | The TIFF's file name, exactly, including `.tif`. |
| `animal` | The folder name. |
| `age` | `P7`, `P14`, or `P21`. |
| `order` | `1` for the most anterior section, `2` for the next, and so on. |
| `z_mm` | The `Z: xx.xxx mm` number ABBA shows on the slice, from your registration. Blank if you never registered it. |
| `z_frame` | The word `abba`, whenever `z_mm` is filled. |
| `rotX_deg`, `rotY_deg` | The brain's two slicing angles from ABBA, in degrees. Same numbers on every row of the animal. |
| `mirrored` | `yes` or `no`. Blank if you don't know. |
| `dapi_channel` | Optional. The number of the DAPI channel, as Fiji counts the channels: `1`, `2`, or `3`. Blank means `1`. Same number on every row. |
| `signal_channel` | Optional. The number of the signal channel. Leave it blank when the files have two channels. Fill it in when the files have more. |
| `notes` | Optional. Tears, missing pieces, anything odd. |

ABBA keeps two z numbers for each slice, about 1 mm apart: the one on screen
and the one in its saved state file. Write the one on screen; the pipeline adds
the difference itself. `z_frame` = `abba` records that choice so nobody mixes
them up later.

With `z_mm` and the two angles, the pipeline uses your atlas position
directly. Without them it searches for the plane itself, and in testing
that landed 0.6 to 1.3 mm off. Fill them in whenever you registered the
brain.

## Before you send it

1. Same number of TIFFs as rows in the CSV.
2. Sorted by `order`, `z_mm` goes up. A value that goes down is a typo.
3. `rotX_deg` and `rotY_deg` are the same on every row.
