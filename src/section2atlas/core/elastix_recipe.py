"""ABBA's elastix recipe, reproduced in pure Python.

Copied verbatim from the verified experiment code (2026-08-03) so the
pipeline repo is self-contained.  The recipe reproduced ABBA's own automatic
registration to ~43 um median; do not edit casually.

ABBA ships no elastix .txt files; RegistrationParameters.toString() reflects over
public Java fields and emits the file at runtime. Values recovered from
  ijl-utilities-wrappers   RegistrationParameters.java:319-382 (emitter)
                           RegParamAffine_Fast / RegParamBSpline_Default
  bigdataviewer-biop-tools Elastix2DAffineRegisterCommand.java:84-117
                           Elastix2DSplineRegister.java:300-330
  ijp-imagetoatlas         RegisterSlicesElastixAffineCommand.java:20-21 (40 um)
                           RegisterSlicesElastixSplineCommand.java:23-24 (20 um)

DELIBERATE DEVIATIONS, recorded so nothing differs silently:
  * WriteResultImage true    ABBA sets false; we need the resampled output.
                             Does not affect the optimisation.
  * pyramid rescaled         ABBA runs the AFFINE at 40 um and the SPLINE at 20 um.
                             We keep one 20 um canvas and double the affine's
                             pyramid factors, so its finest level is still 40 um.
                             Identical effective resolutions, no coordinate juggling.
  * masks                    ABBA computes a fixed mask but never forwards it to
                             elastix; register() forwards one when the caller
                             passes `fixed_mask` (s03 does so for partial
                             sections only, see its docstring).  A moving mask
                             is not offered: elastix aborts with "too many
                             samples map outside moving image buffer" when the
                             tissue covers little of the canvas.
  * RandomSparseMask         under a fixed mask the samples are drawn inside the
                             mask (elastix's sampler for that case).  The
                             default Random sampler rejects samples outside the
                             mask and is then NOT reproducible even with
                             RandomSeed: three identical runs differed by up to
                             2.4 px in the field (2026-10-24, P7 n1 frame 12).
                             RandomSparseMask reproduces bit-exactly.  Unmasked
                             runs keep the Random sampler, so their results are
                             unchanged.
  * no intensity normalisation, matching ABBA (its Enhance Contrast calls sit in a
    display-only `if (showResultIJ1)` branch).
"""
import tempfile

import numpy as np
import itk

CANVAS_UM = 20.0


def _sched(n_res, first):
    out = []
    for s in range(n_res):
        f = max(1, int(first) >> s)
        out += [str(f), str(f)]
    return out


def abba_affine_map(canvas_um=CANVAS_UM, affine_finest_um=40.0, n_res=6, iters=100):
    first = int(round(2 ** (n_res - 1) * affine_finest_um / canvas_um))
    return {
        "FixedInternalImagePixelType": ["float"],
        "MovingInternalImagePixelType": ["float"],
        "FixedImageDimension": ["2"], "MovingImageDimension": ["2"],
        "UseDirectionCosines": ["true"],
        "Registration": ["MultiResolutionRegistration"],
        "Interpolator": ["BSplineInterpolator"],
        "ResampleInterpolator": ["FinalBSplineInterpolator"],
        "Resampler": ["DefaultResampler"],
        "FixedImagePyramid": ["FixedSmoothingImagePyramid"],
        "MovingImagePyramid": ["MovingRecursiveImagePyramid"],
        "Optimizer": ["AdaptiveStochasticGradientDescent"],
        "Transform": ["AffineTransform"],
        "Metric": ["AdvancedMattesMutualInformation"],
        "AutomaticScalesEstimation": ["false"],
        "AutomaticTransformInitialization": ["true"],
        "AutomaticTransformInitializationMethod": ["CenterOfGravity"],
        "HowToCombineTransforms": ["Compose"],
        "NumberOfHistogramBins": ["32"], "ErodeMask": ["false"],
        "NumberOfResolutions": [str(n_res)],
        "ImagePyramidSchedule": _sched(n_res, first),
        "MaximumNumberOfIterations": [str(iters)],
        "NumberOfSpatialSamples": ["2048"], "NewSamplesEveryIteration": ["true"],
        "ImageSampler": ["Random"],
        "BSplineInterpolationOrder": ["1"], "FinalBSplineInterpolationOrder": ["3"],
        "DefaultPixelValue": ["0.0"], "WriteResultImage": ["true"],
        "ResultImagePixelType": ["float"], "ResultImageFormat": ["tif"],
        "CompressResultImage": ["false"],
    }


def abba_bspline_map(canvas_cols=655, n_ctrl_x=10, n_res=8, iters=100):
    """FinalGridSpacingInVoxels = int(width_px / n_ctrl_points_x)
    -- Elastix2DSplineRegister.java:147-152."""
    return {
        "FixedInternalImagePixelType": ["float"],
        "MovingInternalImagePixelType": ["float"],
        "FixedImageDimension": ["2"], "MovingImageDimension": ["2"],
        "UseDirectionCosines": ["true"],
        "Registration": ["MultiResolutionRegistration"],
        "Interpolator": ["BSplineInterpolator"],
        "ResampleInterpolator": ["FinalBSplineInterpolator"],
        "Resampler": ["DefaultResampler"],
        "FixedImagePyramid": ["FixedSmoothingImagePyramid"],
        "MovingImagePyramid": ["MovingSmoothingImagePyramid"],
        "Optimizer": ["AdaptiveStochasticGradientDescent"],
        "Transform": ["BSplineTransform"],
        "Metric": ["AdvancedMattesMutualInformation"],
        "AutomaticScalesEstimation": ["true"],
        "AutomaticTransformInitialization": ["false"],
        "AutomaticTransformInitializationMethod": ["CenterOfGravity"],
        "HowToCombineTransforms": ["Compose"],
        "NumberOfHistogramBins": ["128"], "ErodeMask": ["false"],
        "NumberOfResolutions": [str(n_res)],
        "MaximumNumberOfIterations": [str(iters)],
        "NumberOfSpatialSamples": ["4096"], "NewSamplesEveryIteration": ["true"],
        "ImageSampler": ["Random"],
        "BSplineInterpolationOrder": ["1"], "FinalBSplineInterpolationOrder": ["3"],
        "DefaultPixelValue": ["0.0"], "WriteResultImage": ["true"],
        "ResultImagePixelType": ["float"], "ResultImageFormat": ["tif"],
        "CompressResultImage": ["false"],
        "FinalGridSpacingInVoxels": [str(int(canvas_cols / n_ctrl_x))],
    }


def _img(a):
    return itk.image_view_from_array(np.ascontiguousarray(np.asarray(a, np.float32)))


def register(fixed, moving, maps, seed=None, log=False, fixed_mask=None):
    """Returns (result_array, transform_parameter_object). Raises on failure --
    never silently returns the unregistered moving image, because a quiet identity
    result is indistinguishable downstream from a successful registration.
    `fixed_mask` (bool array like `fixed`) restricts the metric samples to that
    region of the fixed image, drawn with the RandomSparseMask sampler (see
    the module docstring); None runs exactly as before."""
    po = itk.ParameterObject.New()
    for m in maps:
        m = dict(m)
        if seed is not None:
            m["RandomSeed"] = [str(int(seed))]
        if fixed_mask is not None:
            m["ImageSampler"] = ["RandomSparseMask"]
        po.AddParameterMap(m)
    kw = {}
    if fixed_mask is not None:
        kw["fixed_mask"] = itk.image_view_from_array(
            np.ascontiguousarray(np.asarray(fixed_mask, np.uint8)))
    res, tp = itk.elastix_registration_method(
        _img(fixed), _img(moving), parameter_object=po, log_to_console=log, **kw)
    return np.asarray(res), tp


def apply_transform(image, tp, log=False):
    return np.asarray(itk.transformix_filter(
        _img(image), transform_parameter_object=tp, log_to_console=log))


def deformation_field(tp, like, log=False):
    """(H, W, 2) displacement T(x)-x in FIXED-image pixels, T: fixed -> moving.
    Index order of the last axis is (x, y) = (col, row), ITK convention."""
    # transformix also writes deformationField.tif to its output directory
    # (the cwd by default).  A temp dir per call keeps parallel workers from
    # writing one file at once and keeps the field out of the caller's cwd.
    with tempfile.TemporaryDirectory() as d:
        f = itk.TransformixFilter.New(_img(like))
        f.SetTransformParameterObject(tp)
        f.ComputeDeformationFieldOn()
        f.SetOutputDirectory(d)
        f.SetLogToConsole(log)
        f.Update()
        return np.asarray(f.GetOutputDeformationField())
