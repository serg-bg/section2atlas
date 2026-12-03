"""
abba_reslice.py -- pure numpy/scipy reimplementation of ABBA's oblique atlas slicing.

Reproduces the output of ABBA's "Export Atlas to ImageJ" command
(BIOP/ijp-imagetoatlas) from a BrainGlobe DeMBA volume, the two per-series
slicing angles, and the per-section slicing-axis position.

VALIDATION (mode='abba', one frozen convention + one frozen origin vector,
no per-brain or per-section fitting), against 17 ABBA-exported atlas stacks,
272 sections, DeMBA P7 and P14 25 um:
    mean NCC 0.99935 | mean MAD 0.17 / 255 | mean foreground Dice 0.99876
    97.76 % of all pixels reproduced BIT-EXACTLY
Primary target P14_brain2 (12 sections):
    mean NCC 0.99953 | mean MAD 0.15 | Dice 0.99895 | 97.70 % exact
RESIDUAL: BOUNDED, NOT DIAGNOSED.  ~2.2 % of pixels differ; median |diff| on
those is 4/255, overall p99 |diff| = 4, p99.9 = 22.  Ruled OUT as causes:
  - rounding tie-breaking      (half-up and half-to-even give identical output)
  - proximity to ties          (mismatch 2.37 % near a tie vs 2.29 % far from one)
  - interpolation order        (order 0/1/3 all tested)
  - intensity rescaling        (no consistent gain/offset)
  - per-section geometric drift(per-section origin nudges move < 0.5 voxel and
                                buy < 0.001 NCC, so one shared origin is right)
Consistent WITH residual sub-voxel origin/arithmetic differences inside the NN
snap: a 0.019-voxel error in w[2] alone was shown to mis-snap 5 of 272 sections
to the neighbouring 25 um plane, and correcting it moved 97.17 % -> 97.76 %
exact.  Closing the last ~2 % would require matching imglib2's exact
floating-point positioning, which was not attempted.

-------------------------------------------------------------------------------
THE CONVENTION  (each element verified empirically -- see ablation table below)
-------------------------------------------------------------------------------
Atlas array   : BrainGlobe 'asr', numpy axes (AP, DV, ML) = (564, 320, 456) @ 25 um.
                axis0 anterior->posterior, axis1 superior->inferior, axis2 right->left.
ABBA physical : X = ML, Y = DV(SI), Z = AP.  Slicing axis = Z = AP.

1. RASTER.  ABBA pads the atlas bounding box by BOX_MARGIN = 15 % about its
   centre, rasterises at slicingResolution = 25 um with an integer TRUNCATION,
   then re-rasterises at the 20 um export pitch with a second truncation:
       nPix  = int(extent * 1.15 / 0.025)      -> X 524, Y 367, Z 648
       s_mm  = nPix * 0.025                    -> X 13.100, Y 9.175, Z 16.200
       n_out = int(s_mm / 0.020)               -> X 655,  Y 458
   Y hinges on an IEEE-754 artifact: 9.2/0.025 == 367.99999999999994 -> 367.
   Rounding instead of truncating gives 460 and is wrong.
   Export origin px = -s_mm/2 -> (-6.550000000000001, -4.5875) mm, which matches
   the exported TIFF's own 3d-affine (-6.550000000000002, -4.5875) to float
   precision.  Refs: ReslicedAtlas.java:30,171-187,199-201;
   MultiSlicePositioner.java:227-238; SliceToImagePlus.java:233-234.

2. ROTATION IS A SHEAR, NOT A TILT.  ReslicedAtlas.java:386-388 stashes the Z
   column of the slicing transform, :437 applies the rotation, :441-443 writes
   the Z column back unchanged.  Only the in-plane X and Y axes rotate; the
   slice-stepping direction remains the original AP axis, so consecutive
   sections are parallel-projected, not tilted.  `slicing_matrix` is therefore
   NOT orthonormal -- never orthogonalize it.

3. ROTATION ORDER = R_y @ R_x, i.e. X IS APPLIED FIRST.  Matches the code
   (`quaternionMultiply(qy, qx, qXY)`, ReslicedAtlas.java:424) and CONTRADICTS
   the adjacent comment "Rotate first along Y then along X" (:400).

4. SIGNS.  Both angles use the right-hand rule about the *unrotated* slicing
   X (= +ML) and Y (= +DV) axes, with +z_mm towards posterior.  All five sign
   degrees of freedom came out +1.

5. ORIGIN.  A single 3-vector w in atlas voxels, shared by every brain and both
   atlases (it depends only on the atlas shape, identical for DeMBA P7/P14/P21
   at 25 um).  It is NOT a constant offset in voxel space -- it enters through
   the rotation, which is why a naively "shared" O fails across brains:
       vox = shape/2 + M @ ( [0.8*u, 0.8*v, z_mm/0.025] + w )
   w = (-261.871, -183.480, -323.500).  Fitted jointly over 17 brains; the
   linear-model fit had rms residual 0.081 voxel (2.0 um), max 0.47 voxel.
   w[2] is then pinned exactly: the AP index is constant over a plane, so each
   section only reveals which integer 25 um plane ABBA used; intersecting the
   implied intervals over all 272 sections gives w[2] in
   [-323.5062, -323.4965), width 0.0097 voxel (0.24 um).  -(nPixZ-1)/2 = -323.5
   lies inside it, so the AP slicing index is simply z_mm/0.025 with no offset.
   Interpretation: w/0.8 = (327.34, 229.35) px ~ the exported TIFF's own
   xorigin/yorigin (327.5, 229.375); 323.5 * 0.025 = 8.0875 mm = res*(nPixZ-1)/2.
   Hence DeMBA AP mm = z_mm - 1.0375, reproducing the independently measured
   ABBA-vs-DeMBA frame offset of +1.0414 +/- 0.0082 mm.

6. RESAMPLING IS NEAREST-NEIGHBOUR TWICE.  The atlas is first resampled onto
   the rotated 25 um slicing grid with interpolate=false
   (ReslicedAtlas.java:235; SourceResampler signature confirmed in
   bigdataviewer-playground), then onto the 20 um export grid with the
   command's `interpolate` checkbox, which was left unchecked.  Reproducing
   both NN steps is worth a lot: MAD 1.27 -> 0.15, exact pixels 0 -> 97.7 %.
   Independent corroboration: the mean constant-value run length along a row is
   1.355 px in ABBA's export and 1.355 px for two-step NN->NN, vs 1.145 px for
   single-step linear.

-------------------------------------------------------------------------------
ABLATIONS on P14_brain2 (change ONE choice, refit nothing):
    REFERENCE (shear, R_y@R_x)              NCC 0.99747   MAD  1.27
    tilt instead of shear                   NCC 0.73866   MAD 18.14
    rotation order R_x@R_y                  NCC 0.99533   MAD  1.80
    rotX sign flipped                       NCC 0.78067   MAD 16.35
    rotY sign flipped                       NCC 0.94013   MAD  6.19
    no rotation at all                      NCC 0.87923   MAD 10.30
(rotation order is only weakly separated here because rotY = -2 deg; on
 P7_brain2, rotY = +11 deg, it separates decisively: 0.9963 vs 0.9627.)
-------------------------------------------------------------------------------
"""
import numpy as np
from scipy.ndimage import map_coordinates

BOX_MARGIN = 0.15                 # ReslicedAtlas.java:30
ATLAS_RES_MM = 0.025              # DeMBA 25 um == ABBA's slicingResolution here
# Export-frame origin, in atlas voxels. See note 5 in the module docstring.
# w[2] = -(nPixZ-1)/2 = -323.5 EXACTLY: the AP slicing-plane index is just z_mm/0.025.
# It is pinned to [-323.5062, -323.4965) by requiring all 272 sections to snap to the
# plane ABBA actually used; -323.5 sits inside that interval.
W_ORIGIN = np.array([-261.871, -183.480, -323.500])
_PERM = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], float)   # (ML,DV,AP)->(AP,DV,ML)


def derive_raster(vol_shape=(564, 320, 456), atlas_res_mm=ATLAS_RES_MM, px_size_mm=0.020):
    """ABBA's export raster. Integer TRUNCATION at both stages is load-bearing."""
    nAP, nDV, nML = vol_shape
    ext = {'X': nML * atlas_res_mm, 'Y': nDV * atlas_res_mm, 'Z': nAP * atlas_res_mm}
    out = {}
    for k in 'XYZ':
        nPix = int(ext[k] * (1.0 + BOX_MARGIN) / atlas_res_mm)
        s = nPix * atlas_res_mm
        out[k] = dict(extent=ext[k], nPix=nPix, s_mm=s,
                      n_out=int(s / px_size_mm), roi_p=-s / 2.0)
    return out


def slicing_grid_centre(vol_shape=(564, 320, 456), atlas_res_mm=ATLAS_RES_MM):
    """((nPixX-1)/2, (nPixY-1)/2, (nPixZ-1)/2) -- ReslicedAtlas.java:374-376,445."""
    r = derive_raster(vol_shape, atlas_res_mm)
    return np.array([(r[k]['nPix'] - 1) / 2.0 for k in 'XYZ'])


def _axis_rot(axis, theta):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def slicing_matrix(rot_x_rad, rot_y_rad):
    """3x3 mapping export-frame displacements -> atlas-voxel displacements (AP, DV, ML).

    Columns are the numpy-space directions of the export X, Y and slicing-Z axes.
    The Z column is deliberately left UNROTATED (ReslicedAtlas.java:441-443).
    The result is NOT orthonormal -- that is the point.
    """
    nx, ny, nz = np.eye(3)                                    # physical X=ML, Y=DV, Z=AP
    R = _axis_rot(ny, rot_y_rad) @ _axis_rot(nx, rot_x_rad)   # X applied first
    return _PERM @ np.column_stack([R @ nx, R @ ny, nz])


def slice_atlas(volume, rot_x_rad, rot_y_rad, z_mm, out_shape=(458, 655), out_px_um=20.0,
                atlas_res_um=25.0, mode='abba', w=W_ORIGIN, cval=0.0):
    """Render the ABBA atlas plane for one section.

    volume    : (AP, DV, ML) BrainGlobe 'asr' atlas array (e.g. DeMBA reference.tiff).
    rot_x_rad,
    rot_y_rad : the two series-level ABBA slicing angles, radians.
    z_mm      : that section's ABBA slicingAxisPosition, mm -- the state-file
                value, not the canvas label (see abba_z_margin_mm).
    out_shape : (rows, cols). (458, 655) is ABBA's default for a 25 um DeMBA atlas
                -- see derive_raster().
    mode      : 'abba'    exact two-step NN@25um -> NN@20um. Bit-reproduces ABBA
                          (97 % of pixels). Use to regenerate/verify ABBA exports.
                'linear'  single-step trilinear. Smoother, no NN staircase; better
                          if you want a clean resample rather than byte-fidelity.
                'nearest' single-step NN.

    Returns (rows, cols) float64, background `cval`.
    """
    volume = np.asarray(volume)
    res = atlas_res_um / 1000.0
    M = slicing_matrix(rot_x_rad, rot_y_rad)
    c_vox = np.asarray(volume.shape, float) / 2.0
    H, Wd = out_shape
    s = (out_px_um / 1000.0) / res                       # export pitch in atlas voxels (0.8)
    w = np.asarray(w, float)

    # displacement of this export pixel from the slicing-grid centre, in slicing voxels
    p = np.empty((3, H, Wd), np.float64)
    p[0] = np.arange(Wd, dtype=np.float64)[None, :] * s + w[0]
    p[1] = np.arange(H, dtype=np.float64)[:, None] * s + w[1]
    p[2] = z_mm / res + w[2]

    if mode == 'abba':
        # NN onto the 25 um slicing grid. The snap must happen on the grid INDEX
        # (p + p_c), whose x/z components are half-integers, not on p itself --
        # rounding p directly shifts every tie boundary by half a voxel.
        p_c = slicing_grid_centre(volume.shape, res)[:, None, None]
        p = np.rint(p + p_c) - p_c
    coords = c_vox[:, None, None] + np.einsum('ab,bhw->ahw', M, p)
    order = 0 if mode in ('abba', 'nearest') else 1
    return map_coordinates(volume, coords, order=order, mode='constant', cval=cval)


def slice_atlas_stack(volume, rot_x_rad, rot_y_rad, z_mm_list, **kw):
    """Render a whole series -> (n, rows, cols)."""
    return np.stack([slice_atlas(volume, rot_x_rad, rot_y_rad, z, **kw) for z in z_mm_list])


def abba_z_to_demba_ap_mm(z_mm, vol_shape=(564, 320, 456), atlas_res_mm=ATLAS_RES_MM):
    """ABBA slicingAxisPosition -> DeMBA anterior-posterior mm (plane centre).

    Note this is only the AP coordinate at the centre of the plane; because the
    rotation shears the in-plane axes, AP varies across the plane.
    """
    return z_mm + vol_shape[0] * atlas_res_mm / 2.0 + W_ORIGIN[2] * atlas_res_mm


def abba_z_margin_mm(vol_shape=(564, 320, 456), atlas_res_mm=ATLAS_RES_MM):
    """What ABBA subtracts from a slice's slicingAxisPosition before drawing its
    "Z: xx.xxx mm" canvas label: BOX_MARGIN times half the slicing-axis extent.

    ABBA reslices the atlas inside a box BOX_MARGIN larger than the atlas and
    measures slicingAxisPosition -- the value in its state file and in the
    3d-affine of its exports, and what slice_atlas() takes -- from that box.
    Only the canvas label and the methods text subtract the margin
    (ReslicedAtlas.java:174 `zMarginOffset = dZ * BOX_MARGIN`;
    BdvMultislicePositionerView.java:2406; ABBA 0.11.0).  So
        slicingAxisPosition = on-screen Z + abba_z_margin_mm()
    For DeMBA at 25 um: 0.15 * 14.1 mm / 2 = 1.0575 mm.  The on-screen Z is the
    atlas's own AP coordinate to within one voxel (abba_z_to_demba_ap_mm).
    """
    return BOX_MARGIN * vol_shape[0] * atlas_res_mm / 2.0


if __name__ == "__main__":
    r = derive_raster()
    for k in 'XYZ':
        print(k, r[k])
    print("slicing grid centre p_c =", slicing_grid_centre())
    print("AP(mm) = z_mm", f"{abba_z_to_demba_ap_mm(0.0):+.4f}")
    print("on-screen Z = slicingAxisPosition -", f"{abba_z_margin_mm():.4f}", "mm")
