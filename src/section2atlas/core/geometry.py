"""Small geometric helpers shared by the stages."""
import numpy as np
from scipy import ndimage as ndi


def mask_stats(mask, px_um):
    """Centroid (x, y in px), area (mm^2), equivalent diameter (mm)."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("empty tissue mask")
    area_mm2 = xs.size * (px_um / 1000.0) ** 2
    return dict(centroid_px=(float(xs.mean()), float(ys.mean())),
                area_mm2=float(area_mm2),
                equiv_diam_mm=float(2.0 * np.sqrt(area_mm2 / np.pi)),
                mask_frac=float(xs.size / mask.size))


def crop_norm(img, centre_xy, side_px, out=96):
    """A square crop of side `side_px` centred on `centre_xy`, resampled to
    out x out with bilinear interpolation.  Out-of-bounds reads are 0, so crops
    near the image edge are padded rather than shifted -- scale and centring stay
    honest, which is what makes crops from different images comparable."""
    cx, cy = centre_xy
    u = (np.arange(out) + 0.5) / out - 0.5          # [-0.5, 0.5)
    xs = cx + u * side_px
    ys = cy + u * side_px
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    return ndi.map_coordinates(np.asarray(img, np.float32), [gy, gx],
                               order=1, mode="constant", cval=0.0)


def rotations(crop, thetas_deg):
    """The crop rotated about its centre at each angle, stacked."""
    return np.stack([ndi.rotate(crop, th, reshape=False, order=1,
                                mode="constant", cval=0.0)
                     for th in thetas_deg])
