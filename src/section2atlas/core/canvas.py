"""The atlas canvas and the transforms between it and a section's working image.

Single source of truth: s02 scores with these, s03 registers with these, s05
reads out with these.  Every image transform has a POINT version implemented
from the same formula, so coordinates can be pushed through the pipeline's
geometry without resampling an image -- and the two can never drift apart,
because `render` is implemented by sampling at `canvas_to_frame_pts`.

Conventions
-----------
* Canvas: cfg.CANVAS_HW pixels at cfg.CANVAS_UM um/px.  (x, y) = (col, row).
* A section "view" is the working image drawn on the canvas with its tissue
  centroid at the canvas centre, rotated by theta about that centre, scaled
  physically, then translated by t_px (canvas px).
* Rendering pull-samples: view[v] = image( F(v - t) ) with
      F(p) = centre_sec + s * A(theta) @ (p - canvas_centre),
      A = [[cos, sin], [-sin, cos]],  s = CANVAS_UM / work_um.
"""
import numpy as np
from scipy import ndimage as ndi

from section2atlas import config as cfg

H, W = cfg.CANVAS_HW
CX0, CY0 = (W - 1) / 2.0, (H - 1) / 2.0
_cc, _rr = np.meshgrid(np.arange(W, dtype=np.float64),
                       np.arange(H, dtype=np.float64))
CC, RR = _cc.ravel(), _rr.ravel()
Q = 4                     # translation-search resolution: 4 canvas px = 80 um


def canvas_to_frame_pts(vx, vy, centre_xy, work_um, theta_deg, t_px=(0.0, 0.0)):
    """Canvas coordinates -> section working-image coordinates (the F above)."""
    s = cfg.CANVAS_UM / work_um
    th = np.deg2rad(theta_deg)
    ct, st = np.cos(th), np.sin(th)
    dx = np.asarray(vx, np.float64) - t_px[0] - CX0
    dy = np.asarray(vy, np.float64) - t_px[1] - CY0
    return (centre_xy[0] + s * (ct * dx + st * dy),
            centre_xy[1] + s * (-st * dx + ct * dy))


def render(arr, centre_xy, work_um, theta_deg, t_px=(0.0, 0.0), is_mask=False):
    """The section (or its mask) on the canvas."""
    xs, ys = canvas_to_frame_pts(CC, RR, centre_xy, work_um, theta_deg, t_px)
    v = ndi.map_coordinates(np.asarray(arr, np.float32), [ys, xs], order=1,
                            mode="constant", cval=0.0).reshape(H, W)
    return v > 0.5 if is_mask else v


def centre_shift(plane):
    """Integer (dy, dx) that puts the plane's tissue centroid at the canvas
    centre, or None for a near-empty plane."""
    m = plane > 0
    if m.sum() < 100:
        return None
    ys, xs = np.nonzero(m)
    return int(round(CY0 - ys.mean())), int(round(CX0 - xs.mean()))


def shift_img(a, dy, dx):
    """Content moved by (+dy, +dx), zero-filled: out[v] = a[v - (dx, dy)]."""
    out = np.zeros_like(a)
    sy0, sy1 = max(0, -dy), min(H, H - dy)
    sx0, sx1 = max(0, -dx), min(W, W - dx)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] = a[sy0:sy1, sx0:sx1]
    return out


def quarter(m):
    hh, ww = m.shape[0] // Q, m.shape[1] // Q
    return m[:hh * Q, :ww * Q].reshape(hh, Q, ww, Q).mean(axis=(1, 3))
