"""All paths and pipeline constants. No other file hardcodes a path.

Paths come from the environment (S2A_RUNS, S2A_ATLAS_CACHE, S2A_PROJECT) or
from OS conventions; nothing here is specific to one machine.
"""
import os
import pathlib
import sys

PIPE = pathlib.Path(__file__).resolve().parent
# S2A_RUNS redirects every stage's outputs (and inputs) to another runs
# directory -- used to keep given-plane runs apart from the blind ones
RUNS = (pathlib.Path(os.environ["S2A_RUNS"]) if os.environ.get("S2A_RUNS")
        else pathlib.Path.cwd() / "runs")
# inside runs/<brain>/ the stages keep their files under one hidden folder;
# the level above it is for what a person reads
WORK = ".work"


def run_dir(brain):
    """runs/<brain>/: what a person reads after a run."""
    return RUNS / brain


def stage_dir(brain, stage):
    """runs/<brain>/.work/<stage>: the folder a stage reads from and writes to."""
    return run_dir(brain) / WORK / stage

# ------------------------------------------------------------ validation data
# S2A_PROJECT names a folder that holds reference ABBA registrations under
# abba_reference/precomp/.  The pipeline never needs it: only the validation
# bolt-ons read the references under it.
PROJECT = (pathlib.Path(os.environ["S2A_PROJECT"])
           if os.environ.get("S2A_PROJECT") else None)



def user_cache_dir():
    """The OS's per-user cache folder: %LOCALAPPDATA% on Windows,
    ~/Library/Caches on macOS, $XDG_CACHE_HOME or ~/.cache elsewhere."""
    home = pathlib.Path.home()
    if sys.platform == "win32":
        return pathlib.Path(os.environ.get("LOCALAPPDATA")
                            or home / "AppData" / "Local")
    if sys.platform == "darwin":
        return home / "Library" / "Caches"
    return pathlib.Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache")


# DeMBA atlas volumes, 25 um, as .npy; `section2atlas atlas fetch` fills it
ATLAS_CACHE = pathlib.Path(os.environ.get("S2A_ATLAS_CACHE")
                           or user_cache_dir() / "section2atlas")
ATLASES = {"P7": "p7", "P14": "p14", "P21": "p21"}     # age -> file tag
ATLAS_UM = 25.0

# Region id -> acronym/name: the Allen adult mouse structure graph 1, shipped
# with the package.  BrainGlobe's own structures.json lacks 17 of the ids the
# DeMBA annotation volumes use; this table resolves every id in them.
STRUCTURES = PIPE / "data" / "allen_structures.json"

# Ground truth used ONLY for validation (never by the pipeline): the human's
# final ABBA registration compiled per brain.  One npz per section inside a
# per-brain directory -- the path embeds the brain, so references can
# structurally never cross brains -- and every npz carries its own src_um
# (full-res pixel size differs per brain).
VALIDATION_PRECOMP_ROOT = (PROJECT / "abba_reference" / "precomp"
                           if PROJECT else None)
# The baseline brain: its blind strict-6/all-12 medians (168/238 um) are the
# regression anchor; s03 emits those legacy summary keys only for this brain.
VALIDATION_BRAIN = "P14_brain2"
# ------------------------------------------------------------------- image model
# The two channels every stage reads, in this order (cio.read_dapi_signal);
# the names are the readout's column prefixes.  Which channels of the TIFF
# they are comes from sections.csv (dapi_channel, signal_channel; folder.py
# has the defaults) and is taken on faith: s01 records that in the manifest.
CHANNEL_NAMES = ("dapi", "signal")
WORK_UM = 20.0                    # target working resolution; actual value is the
                                  # source pixel size x an integer block factor and
                                  # is recorded in each run's manifest

# Verified geometry shared with the ABBA reproduction experiments: the atlas is
# resliced onto this canvas, and elastix runs on it.
CANVAS_HW = (458, 655)
CANVAS_UM = 20.0

# ------------------------------------------------------------------- pose search
THETA_WINDOW_DEG = 45.0           # input contract: sections arrive within +-45 deg
THETA_STEP_DEG = 5.0              # measured safe grid step
# MI resolves theta only when its rotation profile at the chosen plane has
# contrast (1 - min/max over the window).  Below this the argmax is noise and
# the pose takes theta 0, the input contract's dorsal-up prior.  Measured:
# P7_brain1 complete sections 0.39-0.58, its five brainstem pieces
# 0.077-0.113 (two of them picked the window edge, 45 deg from the human's
# pose); P14_brain2 complete sections 0.47-0.54, partial sections
# 0.107 (frame 7) and 0.178-0.226.
THETA_CONTRAST_MIN = 0.15
Z_STEP_MM = 0.1                   # plane grid; MI is flat over ~+-0.7 mm anyway
Z_MIN_MM, Z_MAX_MM = 0.5, 13.8    # the DeMBA volume spans 0-14.1 mm
Z_GAP_MIN_MM = 0.15               # monotonic assignment: consecutive sections must
                                  # be at least this far apart (smallest true gap
                                  # in the validation brains is 0.23 mm)
MI_BINS = 64

# --------------------------------------------------------------------- refinement
AFFINE_ITERS = 2000               # widens the basin to +-10 deg at ~14 s/section
# Partial sections (pose footprint < QC_AREA_RATIO_MIN of the atlas plane) are
# registered with a FIXED-image mask: the pose footprint dilated this many
# canvas px (cross-shaped dilation, so 480 um along the axes at 20 um/px).
# Without it Mattes MI rewards covering atlas tissue the piece does not have
# and the affine inflates the piece 1.7-2.9x (P7_brain1 rows 11-15).
# Measured there: 16 px left one piece failing (Dice vs human 0.55), 32 px
# re-inflated row 11 to 1.57x; any mask hurts a complete section (row 1 Dice
# vs human 0.99 -> 0.85), hence the condition.
REFINE_MASK_PX = 24

# ------------------------------------------------------------------- tilt search
# Blind per-brain (rotX, rotY) grid on the s02 objective.  Design measured on
# the validation brains (tilt diagnostics, 2026-08-12): the objective
# resolves rotY to ~2 deg and has a broad argmax on rotX; end-to-end
# error tolerates +-10 deg of tilt (160-324 um vs the 152 um baseline), so
# 5-deg coarse + 2-deg refine is precision to spare.  Range covers the largest
# observed ABBA tilts (~14 deg, varying by brain) with headroom.
TILT_RANGE_DEG = 25.0             # coarse grid spans +- this, both axes
TILT_COARSE_STEP_DEG = 5.0
TILT_REFINE_BOX_DEG = 4.0         # refine box spans +- this around the argmax
TILT_REFINE_STEP_DEG = 2.0

# ----------------------------------------------------------------------- QC gate
# flag = ver_flag  or  field_check < QC_FIELD_MIN
#        or  (any consistency anomaly  AND  weak self-evidence)
# anomalies: monotonic DP overrode the section's own z by > QC_DP_GAP_MM |
#            theta clamped at the +-45 window edge | verifier prefers an
#            out-of-window theta (margin > 0)
# weak evidence: tissue area < QC_AREA_RATIO_MIN of the chosen atlas plane.
# Thresholds sit in measured gaps on P14_brain2: dp-gap 1.6 (worst
# healthy) vs 3.1 mm (best failure); area ratio 0.59 vs 0.82.  MI and NCC are
# recorded but gate nothing -- both rank a fine section (frame 11) below the
# true failures.
QC_DP_GAP_MM = 2.0
QC_AREA_RATIO_MIN = 0.70
QC_FIELD_MIN = 0.99
# hard flag: registered footprint / pose footprint (s03 `growth`).
# P7_brain1: complete sections 1.08-1.25 (this brain is smaller than the
# atlas and the human stretches them 1.05-1.26 too), masked partial pieces
# up to 1.31;
# unmasked pieces 1.70-2.87, ragged-mask sections of the earlier ingest 1.46
# and 1.77.  The gap is thin: 1.31 vs 1.46.
QC_GROWTH_MAX = 1.4
QC_FAIL_UM = 1000.0               # validation bolt-on only: err >= this = failure

# --------------------------------------------------------- mirror check (s06)
# Flag-only detector for mirror-mounted sections (L/R-swapped
# registrations).  Anchor: LABELING_SIDE, the atlas hemisphere expected to
# carry the signal channel.  The check needs one-sided signal, and s06
# supports only "L".  A brain where MOST sections flag means the anchor is
# wrong for that brain -- s06 warns loudly rather than deciding.  Thresholds
# sit in the measured gap on P14_brain1: normal sections 0.76-0.94 L-share,
# flipped 0.09-0.29.
LABELING_SIDE = "L"
MIRROR_L_OK = 0.65        # signal L-share >= this -> section ok
MIRROR_L_BAD = 0.35       # <= this -> mirror suspect (review queue)
MIRROR_MIN_LAT = 0.10     # mean |L-share - 0.5| a channel needs to carry
                          # side evidence at all (else brain undecidable)

# ---------------------------------------------------- signal side check (s01)
# Before registration: which side of the IMAGE the signal is on, after the
# CSV's mirrored flip.  The canvas keeps the image's left-right sense and the
# atlas ML axis increases with canvas x (s05 asserts it; 'asr', index 0 =
# RIGHT), so atlas Left = image right: with LABELING_SIDE "L" the signal is
# expected on the right of the image.  Two measures per section, each the
# expected-side share: of the signal above its tissue median, and of
# the brightest SIDE_TOP_FRAC of the tissue pixels.  P7_brain1, every
# row with the signal on the expected side: signal 0.59-0.93 except 0.43 on
# one row, top pixels 0.68-1.00 except ~0.50 on two rows.  ok = both >= 0.5
# and one >= SIDE_OK; unexpected = both <= 0.5 and one <= SIDE_BAD; the rest
# undecided.  Report-only: nothing is flipped.
SIGNAL_IMAGE_SIDE = "right" if LABELING_SIDE == "L" else "left"
SIDE_OK = 0.65
SIDE_BAD = 0.35
SIDE_TOP_FRAC = 0.005

# --------------------------------------------------------------- readout (s05)
# "Bright" (labeled) pixel = value > tissue median + READOUT_BRIGHT_K * MAD,
# computed per section per channel over that section's tissue pixels.  Robust
# against the autofluorescence baseline; the per-section thresholds are
# recorded in readout.json so cross-section drift stays visible.
READOUT_BRIGHT_K = 5.0
# The contralateral difference (a region-half's mean and bright_frac minus
# the same region's other hemisphere in the same section) is left blank when
# either side has fewer pixels than this: a sliver where an atlas boundary
# clips the tissue is a registration artefact, not a measurement.
READOUT_MIN_PX = 100
