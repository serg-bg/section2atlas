# What the columns mean

`section2atlas run` writes two tables into `runs/<animal>/`. This page says
what each column holds, how the tool computes it, and when a cell is blank.

## readout.csv

One row per section and atlas region, with the left and right hemispheres
side by side. Drop the rows whose `qc` says `review` before you analyse
anything. Their registration failed a check and their numbers are not
trustworthy.

| Column | What it holds |
| --- | --- |
| `section_number` | The `order` you typed in sections.csv. 1 is the most anterior section. |
| `qc` | `pass` or `review`. |
| `region_id`, `acronym`, `name` | The Allen atlas region. |
| `label_image_value` | The number this region has in the label TIFF in `labels/`. The same number in every animal. |
| `area_mm2_L`, `area_mm2_R` | How much of the section lies inside this region on each side, in mm². The pixel count times the pixel size. |
| `red_mean_intensity_L`, `red_mean_intensity_R` | The average red value of every pixel inside the region on that side, in the camera's raw units. |
| `red_mean_intensity_L_minus_R` | Left minus right. |
| `red_labeled_area_fraction_L`, `red_labeled_area_fraction_R` | The share of the region's pixels on that side that are clearly brighter than plain tissue, from 0 to 1. |
| `red_labeled_area_fraction_L_minus_R` | Left minus right. |
| `dapi_mean_intensity_L` to `dapi_labeled_area_fraction_L_minus_R` | The same six columns measured on the DAPI channel. |

### How to read the red columns

**The mean intensity is mostly not label.** The camera adds a fixed offset
to every pixel before it counts any light, and the tissue's own faint glow
adds a little more. With example values of 100 for the offset and 10 for the
glow, an unlabeled region reads about 110, and only what sits above that is
label. Two means that look close, such as 118 and 112, then differ fourfold
in label: 8 against 2 once you take the 110 away.

**The labeled area fraction says how much of the region is covered, not how
bright it is.** Once per section and channel, the tool draws a line at the
typical tissue value plus five times the normal pixel-to-pixel noise. A
pixel above that line counts as labeled. 0.80 means 80 percent of the
region's area is covered by label. Noise alone puts a few pixels above the
line, so a region without label reads slightly above 0.

**Left minus right removes the background when the signal is one-sided.** In
a sample with signal in one hemisphere only, the other hemisphere is the same
tissue on the same slide with the same exposure, without label. Subtracting
it removes the camera offset and the tissue glow and leaves the label
itself. Positive means more on the left. Use the mean intensity difference
for diffuse label, which lifts every pixel of a region a little without
crossing the line. Use the area fraction difference for sparse bright label:
a few very bright pixels that barely move the mean.

**DAPI is the control.** It carries no label, so its two `_L_minus_R` columns
should sit near zero. Where they are tens of units away, something other
than biology differs between the two sides: bleed-through from the signal
channel, torn tissue, or an atlas boundary that landed differently on the
two sides. Doubt the red difference in that region.

### A worked example

The numbers in this example are example values, not a measurement. They
show one region of one section from a sample with signal in the left
hemisphere only:

| | left | right | left minus right |
| --- | --- | --- | --- |
| mean intensity | 140.0 | 110.0 | 30.0 |
| labeled area fraction | 0.60 | 0.02 | 0.58 |

The right side reads only the camera offset and the tissue glow, the 110
from above. The left side has the same background with label on top. The
label makes the region 30 units brighter on the left, and it covers an extra
58 percent of the region's area.

### Blank cells

The columns of one side are blank when the region does not reach that side
in that section. The `_L_minus_R` columns are also blank when either side
has fewer than 100 pixels. A sliver that small is an atlas boundary clipping
the tissue, not a measurement.

## section_qc.csv

One row per section.

| Column | What it holds |
| --- | --- |
| `section_number` | The `order` you typed in sections.csv. |
| `file` | The section's TIFF. |
| `mirrored` | What your sections.csv said. The tool flipped the section when this is `yes`. |
| `z_mm` | The atlas position the tool used, in mm. Your on-screen ABBA value plus ABBA's margin. |
| `z_screen_mm` | The value you typed. |
| `theta_deg` | The in-plane rotation the tool applied, in degrees. |
| `area_mm2` | The tissue area of the section. |
| `qc`, `qc_reasons` | `pass` or `review`, and why. |
| `red_side` | Whether the red signal sits on the expected side of the image before registration, the right side after the flip. `ok`, `undecided`, or `unexpected`. |
| `red_side_share` | The share of the red signal above the tissue median that lies on that expected side. |
| `mirror` | Whether the red signal lands in the labeled hemisphere of the atlas after registration. `ok`, `undecided`, or `mirror_suspect`. |
| `red_l_share` | The share of the red signal above the section's median that lies in the left hemisphere after registration. |
| `labeled_frac` | The share of the tissue pixels that received an atlas region. |
| `notes` | Your notes column. |

`red_side` and `mirror` only report. Nothing is flipped. A section marked
`unexpected` or `mirror_suspect` was probably mounted mirror-imaged. Check it,
and if so set `mirrored` to `yes` in sections.csv and run again.
