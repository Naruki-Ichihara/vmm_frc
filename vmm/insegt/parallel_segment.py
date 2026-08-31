"""
Parallel per-slice InSegt fiber segmentation.

The trained InSegt model is independent of the slice it is applied to, so the
volume can be segmented slice-by-slice in parallel. This module provides the
worker side of a ``ProcessPoolExecutor``: a lightweight, Qt-free entry point
that reconstructs the trained model once per worker process and segments one
slice per call.

Each worker process loads its own copy of the km_dict DLL (via ``vmm.insegt``),
so there is no shared mutable state or DLL re-entrancy concern across workers.
"""

import os

import numpy as np
import cv2 as cv
from scipy.ndimage import distance_transform_edt
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import regionprops

import vmm.insegt.models.utils as insegt_utils
from vmm.insegt.fiber_model import FiberSegmentationModel

# Per-worker globals, populated by ``init_worker``.
_MODEL = None
_LABELS = None
_SETTINGS = None


def default_workers() -> int:
    """Reasonable default worker count: leave one core for the UI."""
    return max(1, (os.cpu_count() or 2) - 1)


def init_worker(model_state: dict, labels: np.ndarray, settings: dict) -> None:
    """Initializer run once per worker process.

    Args:
        model_state: Serialized model from ``FiberSegmentationModel.get_state``.
        labels: 2D annotation label array (at the processing scale).
        settings: Dict with ``process_scale``, ``min_diameter``, ``max_diameter``.
    """
    global _MODEL, _LABELS, _SETTINGS
    _MODEL = FiberSegmentationModel.from_state(model_state)
    _LABELS = labels
    _SETTINGS = settings


def segment_slice(task: tuple) -> tuple:
    """Segment a single slice and detect fiber centers.

    Mirrors the sequential per-slice pipeline in the GUI's ``runInSegt``.

    Args:
        task: ``(i, z, slice_image, poly_mask_slice)`` where ``slice_image`` is
            the ROI-cropped slice (original scale) and ``poly_mask_slice`` is an
            optional 2D boolean mask (full ROI scale) or ``None``.

    Returns:
        ``(i, z, seg_slice, result)`` where ``seg_slice`` is the upscaled
        multi-class segmentation (uint8, masked) and ``result`` is either
        ``None`` or a dict with ``centers``, ``diameters``, ``labels``.
    """
    i, z, slice_image, poly_mask_slice = task

    process_scale = _SETTINGS['process_scale']
    min_d = _SETTINGS['min_diameter']
    max_d = _SETTINGS['max_diameter']

    orig_shape = slice_image.shape

    # Downscale for faster processing
    if process_scale != 1.0:
        slice_small = cv.resize(
            slice_image, None, fx=process_scale, fy=process_scale,
            interpolation=cv.INTER_AREA
        )
    else:
        slice_small = slice_image

    # InSegt segmentation at reduced scale (model state is sequential per process)
    segmentation_small = _MODEL.segment_image(slice_small, _LABELS)

    # Upscale segmentation back to original size
    if process_scale != 1.0:
        segmentation = cv.resize(
            segmentation_small.astype(np.uint8),
            (orig_shape[1], orig_shape[0]),
            interpolation=cv.INTER_NEAREST
        )
    else:
        segmentation = segmentation_small.astype(np.uint8)

    # Multi-class segmentation (1=fiber, 2=matrix, 3=void), masked to polygon
    seg_slice = segmentation.copy()
    if poly_mask_slice is not None:
        seg_slice[~poly_mask_slice] = 0

    # Fiber is class 1
    binary = seg_slice == 1
    if not np.any(binary):
        return i, z, seg_slice, None

    # Distance transform and watershed
    distance = distance_transform_edt(binary)
    min_distance = int(min_d / 2)
    coords = peak_local_max(
        distance,
        min_distance=max(min_distance, 3),
        labels=binary,
        exclude_border=False
    )
    if len(coords) == 0:
        return i, z, seg_slice, None

    markers = np.zeros_like(binary, dtype=np.int32)
    for j, (yy, xx) in enumerate(coords):
        markers[yy, xx] = j + 1

    labels_ws = watershed(-distance, markers, mask=binary)
    props = regionprops(labels_ws)

    centers = []
    diameters = []
    valid_labels_list = []
    for prop in props:
        diameter = 2 * np.sqrt(prop.area / np.pi)
        if min_d < diameter < max_d:
            yc, xc = prop.centroid
            centers.append([xc, yc])
            diameters.append(diameter)
            valid_labels_list.append(prop.label)

    if len(centers) == 0:
        return i, z, seg_slice, None

    filtered_labels = np.zeros_like(labels_ws)
    for new_label, old_label in enumerate(valid_labels_list, start=1):
        filtered_labels[labels_ws == old_label] = new_label

    result = {
        'centers': np.array(centers),
        'diameters': np.array(diameters),
        'labels': filtered_labels,
    }
    return i, z, seg_slice, result
