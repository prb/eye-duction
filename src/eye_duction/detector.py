"""Hybrid MediaPipe + pixel-level eye, pupil, iris, and canthus detector."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import mediapipe as mp
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from eye_duction.geometry import (
    DEFAULT_STRAIGHT_AHEAD_RATIO,
    Calibration,
    DuctionMeasurement,
    EyeGeometry,
    FaceOnShot,
    HeadPose,
    Point2D,
    SidewaysMeasurement,
    compute_duction_measurement,
    compute_sideways_measurement,
    extract_head_pose_euler,
)

register_heif_opener()

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_CACHE_MODEL_PATH = Path.home() / ".cache" / "eye-duction" / "face_landmarker.task"

# MediaPipe FaceLandmarker anatomical right-eye and left-eye indices
_MP_RIGHT_LATERAL_CANTHUS = 33
_MP_RIGHT_MEDIAL_CANTHUS = 133
_MP_LEFT_LATERAL_CANTHUS = 263
_MP_LEFT_MEDIAL_CANTHUS = 362
_MP_RIGHT_IRIS_CENTER = 468
_MP_RIGHT_IRIS_RING = (469, 470, 471, 472)
_MP_LEFT_IRIS_CENTER = 473
_MP_LEFT_IRIS_RING = (474, 475, 476, 477)


MeasurementMode = Literal["axial", "sideways"]
MeasuredEye = Literal["right", "left"]

_SIDEWAYS_MIN_VALID_RAYS = 3
# Upper bound on iris radius / eye width. A steep head turn foreshortens the eye width but not
# the iris, so this must sit well above the ~0.22 typical of a moderate turn.
_OBLIQUE_IRIS_MAX_RATIO = 0.36
# One-sided lower floor on oblique iris radius relative to MediaPipe's own-eye iris estimate.
# Guards against undersized fits without ever clamping valid steep-yaw fits downward (#28, #25).
_OBLIQUE_IRIS_MP_FLOOR_RATIO = 0.95
# Small symmetric tilt fan (degrees) around the coarse canthus axis. Taking the median gap
# across these tilts damps MediaPipe's ~1-4 deg canthus-angle jitter at lid-crease boundaries.
_SIDEWAYS_AXIS_FAN_DEG: tuple[float, ...] = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
# A ray that dips (by this share of the limbus-to-peak rise) and brightens again has crossed
# either a vessel on the sclera or the lid crease. Past the crease the tissue is warmer than the
# sclera peak, measured by skin projection (0 = medial sclera, 1 = skin).
_CREASE_REBOUND = 0.05
_CREASE_MIN_DIP = 0.10
_CREASE_WARMING = 0.40
# Past the sclera, brightness must drop by a quarter of its limbus-to-peak rise. The absolute
# floor only guards against noise: a dim, thin wedge may rise by just ~0.11 in total, so a larger
# floor rejects real sclera that meets skin of similar brightness (#48).
_VALLEY2_MIN_DROP = 0.03
_VALLEY2_MIN_DROP_OF_RISE = 0.25
_SIDEWAYS_MIN_RAY_SPAN_PX = 2.0
_SIDEWAYS_MIN_EYE_WIDTH_PX = 80.0
_SIDEWAYS_WRONG_WAY_YAW_DEG = -15.0
# Low enough that a usable shot doesn't need a straining head turn.
DEFAULT_SIDEWAYS_MIN_YAW_DEG = 20.0
# The score rises with head turn, so shots steeper than this are hard to compare between days.
SIDEWAYS_STEEP_YAW_DEG = 40.0
DEFAULT_SIDEWAYS_MAX_PITCH_DEG = 15.0


class DetectionError(RuntimeError):
    """Raised when the eye or its key landmarks cannot be reliably detected."""


class PoseSkippedError(DetectionError):
    """Raised when a photo fails sideways head-pose gating (recorded as status='skipped')."""

    def __init__(
        self,
        reason: str,
        *,
        head_pose: HeadPose | None,
        eye_width_px: float,
        full_face: bool,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.head_pose = head_pose
        self.eye_width_px = eye_width_px
        self.full_face = full_face


@dataclass(frozen=True)
class EquatorRaySpan:
    """Single horizontal equator ray measured outward from the lateral limbus (ROI coords)."""

    y_offset_px: float
    start_s_px: float
    end_s_px: float
    valid: bool


@dataclass(frozen=True)
class SidewaysDetectionDetails:
    """Sideways-gaze conjunctiva measurement and per-ray geometry for overlay rendering."""

    measurement: SidewaysMeasurement
    ray_spans: tuple[EquatorRaySpan, ...]
    axis_u: tuple[float, float]  # lateral -> medial unit vector
    axis_n: tuple[float, float]  # downward perpendicular unit vector


@dataclass(frozen=True)
class EyeDetectionResult:
    """Full detection output including refined geometry, metrics, and diagnostic info.

    In ``axial`` mode, ``measurement`` is populated and ``sideways`` is ``None``.
    In ``sideways`` mode, ``sideways`` is populated and ``measurement`` is ``None``.
    """

    geometry: EyeGeometry
    measurement: DuctionMeasurement | None
    pupil_refined: bool
    iris_refined: bool
    lateral_canthus_refined: bool
    medial_canthus_refined: bool
    full_face: bool
    head_pose: HeadPose | None
    lateral_sclera_area_ratio: float
    roi_bounds: tuple[int, int, int, int]  # (x0, y0, x1, y1) in original image coords
    fissure_mask_roi: NDArray[np.uint8] | None
    sideways: SidewaysDetectionDetails | None = None
    eye: MeasuredEye = "right"


def resolve_model_path(explicit_path: Path | None = None, *, allow_download: bool = True) -> Path:
    """Locate face_landmarker.task locally, or download it into the user cache."""
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Face landmarker model not found: {explicit_path}")
        return explicit_path

    local_candidates = (
        Path("models/face_landmarker.task"),
        Path(__file__).resolve().parents[2] / "models" / "face_landmarker.task",
        DEFAULT_CACHE_MODEL_PATH,
    )
    for candidate in local_candidates:
        if candidate.is_file():
            return candidate

    if not allow_download:
        raise FileNotFoundError(
            "Could not find face_landmarker.task in ./models or ~/.cache/eye-duction."
        )

    DEFAULT_CACHE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, DEFAULT_CACHE_MODEL_PATH)
    return DEFAULT_CACHE_MODEL_PATH


def load_image_rgb(path: Path, *, mirrored: bool = False) -> NDArray[np.uint8]:
    """Load an image file (PNG/JPEG/HEIC/etc.), apply EXIF orientation, return RGB uint8 array."""
    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb_img = oriented.convert("RGB")
        rgb: NDArray[np.uint8] = np.asarray(rgb_img, dtype=np.uint8)
    if mirrored:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
    return rgb


def _as_u8(arr: object) -> NDArray[np.uint8]:
    """Narrow an OpenCV MatLike array to a strict uint8 NDArray."""
    return np.asarray(arr, dtype=np.uint8)


def _as_f32(arr: object) -> NDArray[np.float32]:
    """Narrow an OpenCV MatLike array to a strict float32 NDArray."""
    return np.asarray(arr, dtype=np.float32)


def _inpaint_specular_highlights(
    roi_bgr: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Suppress bright corneal catchlights and return `(inpainted_bgr, spec_mask)`."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    bright_low_sat = ((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)
    local_peaks = (tophat > 65).astype(np.uint8) * 255

    spec_mask = _as_u8(cv2.bitwise_or(bright_low_sat, local_peaks))
    spec_mask = _as_u8(cv2.dilate(spec_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))))
    return _as_u8(cv2.inpaint(roi_bgr, spec_mask, 5, cv2.INPAINT_TELEA)), spec_mask


def _refine_pupil(
    gray_clean: NDArray[np.uint8],
    mp_lat_roi: Point2D,
    mp_med_roi: Point2D,
    mp_iris_roi: Point2D,
    mp_eye_width: float,
    *,
    spec_mask: NDArray[np.uint8] | None = None,
    mp_iris_radius: float | None = None,
) -> tuple[Point2D, float] | None:
    """Locate the dark pupil inside the eye opening (handles circular & foreshortened gaze).

    When ``mp_iris_radius`` is given, a pupil centered outside the MediaPipe iris circle is
    rejected, so a lash or eyelid shadow elsewhere in the eye cannot be taken for the pupil.
    """
    rh, rw = gray_clean.shape[:2]
    eye_cy = 0.5 * (mp_lat_roi.y + mp_med_roi.y)
    cy = 0.5 * (eye_cy + mp_iris_roi.y)
    px0 = max(0, int(min(mp_lat_roi.x, mp_med_roi.x) - mp_eye_width * 0.02))
    px1 = min(rw, int(max(mp_lat_roi.x, mp_med_roi.x) + mp_eye_width * 0.02))
    py0 = max(0, int(cy - mp_eye_width * 0.22))
    py1 = min(rh, int(cy + mp_eye_width * 0.22))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return None

    blurred = cv2.GaussianBlur(gray_clean, (5, 5), 1.0)
    patch = blurred[py0:py1, px0:px1]
    ph, pw = patch.shape[:2]
    spec_patch = (spec_mask[py0:py1, px0:px1] > 0) if spec_mask is not None else None
    min_val = float(np.percentile(patch, 1.5))

    open_k = max(3, round(mp_eye_width * 0.025) | 1)
    close_k = max(3, round(mp_eye_width * 0.035) | 1)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))

    best: tuple[Point2D, float] | None = None
    best_score = -1.0

    for delta in (10, 18, 26, 36, 48):
        thresh = _as_u8((patch <= min_val + delta).astype(np.uint8))
        thresh = _as_u8(cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel))
        thresh = _as_u8(cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel))
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh)

        for lbl in range(1, num_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            left = int(stats[lbl, cv2.CC_STAT_LEFT])
            top = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            r_est = math.sqrt(area / math.pi)
            if r_est < mp_eye_width * 0.03 or r_est > mp_eye_width * 0.14:
                continue
            cx_c = float(centroids[lbl, 0])
            cy_c = float(centroids[lbl, 1])
            dist = math.hypot((px0 + cx_c) - mp_iris_roi.x, (py0 + cy_c) - mp_iris_roi.y)
            if mp_iris_radius is not None and dist > mp_iris_radius:
                continue
            near_iris = dist <= mp_eye_width * 0.15

            # Only relax horizontal/circularity limits when the candidate sits near the
            # MediaPipe iris center AND an inpainted specular catchlight lies immediately
            # above its upper edge (outside the blob's own mask); this prevents dark
            # eyelid/lash shadows containing a corneal reflection from passing.
            catchlight_clipped = False
            if near_iris and spec_patch is not None:
                uy0 = max(0, top - 4)
                uy1 = min(ph, top + 1)
                ux0 = max(0, left - 2)
                ux1 = min(pw, left + int(bw) + 2)
                if uy1 > uy0 and ux1 > ux0:
                    above_spec = spec_patch[uy0:uy1, ux0:ux1]
                    outside_blob = labels[uy0:uy1, ux0:ux1] != lbl
                    catchlight_clipped = bool(np.any(above_spec & outside_blob))

            # Reject flat horizontal lid-shadow streaks; allow vertically elongated ellipses
            # caused by horizontal foreshortening at extreme lateral gaze.
            max_w_over_h = 1.85 if catchlight_clipped else 1.45
            if bw > bh * max_w_over_h:
                continue
            aspect = min(bw, bh) / max(bw, bh)
            if aspect < 0.40:
                continue
            if top <= 1:
                continue

            comp_mask = (labels == lbl).astype(np.uint8)
            contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            perim = float(cv2.arcLength(contours[0], True))
            if perim <= 0.0:
                continue
            circularity = (4.0 * math.pi * area) / (perim * perim)
            min_circ = 0.30 if catchlight_clipped else 0.45
            if circularity < min_circ:
                continue

            ring_k = max(9, round(r_est * 1.8) | 1)
            dilated = cv2.dilate(
                comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k))
            )
            ring = (dilated > 0) & (comp_mask == 0)
            if not np.any(ring):
                continue
            mean_in = float(patch[labels == lbl].mean())
            mean_out = float(patch[ring].mean())
            contrast = mean_out - mean_in
            used_relaxed = catchlight_clipped and (bw > bh * 1.45 or circularity < 0.45)
            min_contrast = 18.0 if used_relaxed else 12.0
            if contrast < min_contrast:
                continue

            score = (
                circularity * contrast * (255.0 - mean_in) / (1.0 + dist / (mp_eye_width * 0.45))
            )
            if score > best_score:
                best_score = score
                best = (Point2D(px0 + cx_c, py0 + cy_c), r_est)

    return best


def _refine_iris(
    red_clean: NDArray[np.uint8],
    pupil_center: Point2D,
    pupil_radius: float,
    mp_eye_width: float,
) -> tuple[Point2D, float] | None:
    """Locate the iris limbus via a Daugman-style radial gradient on the red channel.

    Medial and lateral arcs are scored independently so that when the lateral limbus is
    partially or fully buried under the lateral canthus (score near 0), the clear medial
    iris-to-sclera edge still anchors the iris horizontal radius accurately.
    """
    rh, rw = red_clean.shape[:2]
    red_f = _as_f32(cv2.GaussianBlur(red_clean.astype(np.float32), (3, 3), 0.8))

    medial_angles = np.deg2rad(np.linspace(-28.0, 28.0, 29))
    lateral_angles = np.deg2rad(np.linspace(152.0, 208.0, 29))
    cos_m, sin_m = np.cos(medial_angles), np.sin(medial_angles)
    cos_l, sin_l = np.cos(lateral_angles), np.sin(lateral_angles)

    r_min = max(int(pupil_radius * 1.4), int(mp_eye_width * 0.13))
    r_max = int(mp_eye_width * 0.215)
    if r_max <= r_min + 2:
        return None
    radii = np.arange(max(3, r_min - 2), r_max + 3, 1.0, dtype=np.float64)

    best: tuple[Point2D, float] | None = None
    best_val = 4.0

    search_delta = max(2, round(mp_eye_width * 0.015))
    for dy in range(-search_delta, search_delta + 1):
        for dx in range(-search_delta, search_delta + 1):
            icx = pupil_center.x + dx
            icy = pupil_center.y + dy

            xm = np.clip(
                np.round(icx + radii[:, None] * cos_m[None, :]).astype(np.int32), 0, rw - 1
            )
            ym = np.clip(
                np.round(icy + radii[:, None] * sin_m[None, :]).astype(np.int32), 0, rh - 1
            )
            ring_m = np.median(red_f[ym, xm], axis=1)

            xl = np.clip(
                np.round(icx + radii[:, None] * cos_l[None, :]).astype(np.int32), 0, rw - 1
            )
            yl = np.clip(
                np.round(icy + radii[:, None] * sin_l[None, :]).astype(np.int32), 0, rh - 1
            )
            ring_l = np.median(red_f[yl, xl], axis=1)

            for k in range(2, len(radii) - 2):
                r_cand = float(radii[k])
                if r_cand < r_min or r_cand > r_max:
                    continue
                grad_m = float(ring_m[k + 1 : k + 3].mean() - ring_m[k - 2 : k].mean())
                grad_l = float(ring_l[k + 1 : k + 3].mean() - ring_l[k - 2 : k].mean())
                if grad_m <= 6.0:
                    continue
                val = grad_m + 0.8 * max(0.0, grad_l)
                if val > best_val:
                    best_val = val
                    best = (Point2D(icx, icy), r_cand)

    return best


def _refine_fissure_and_canthi(
    roi_clean: NDArray[np.uint8],
    mp_lat_roi: Point2D,
    mp_med_roi: Point2D,
    pupil_roi: Point2D,
    iris_roi: Point2D,
    iris_radius: float,
    mp_eye_width: float,
    *,
    full_face: bool,
) -> tuple[Point2D, Point2D, bool, bool, NDArray[np.uint8] | None, float]:
    """Segment the palpebral fissure in CIELAB space and refine lateral & medial canthi."""
    rh, rw = roi_clean.shape[:2]
    lab = cv2.cvtColor(roi_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    skin_start_y = min(rh - 1, int(rh * 0.78))
    skin_l = l_ch[skin_start_y:, :]
    skin_a = a_ch[skin_start_y:, :]
    skin_b = b_ch[skin_start_y:, :]
    med_l = float(np.median(skin_l))
    med_a = float(np.median(skin_a))
    std_a = max(float(np.std(skin_a)), 2.5)
    med_b = float(np.median(skin_b))
    std_b = max(float(np.std(skin_b)), 2.5)

    min_sclera_l = max(55.0, med_l * 0.50)
    is_sclera = (b_ch < med_b - 2.2 * std_b) & (l_ch > min_sclera_l)
    is_caruncle = (
        (a_ch > med_a + 2.5 * std_a) & (b_ch < med_b + 0.5 * std_b) & (l_ch > med_l * 0.42)
    )

    yy, xx = np.ogrid[:rh, :rw]
    dist_sq = (xx - iris_roi.x) ** 2 + (yy - iris_roi.y) ** 2
    is_iris = (dist_sq <= (iris_radius * 0.98) ** 2) & (b_ch < med_b - 1.2 * std_b)

    raw_fissure = (is_sclera | is_caruncle | is_iris).astype(np.uint8)

    ex0 = max(0, int(min(mp_lat_roi.x, mp_med_roi.x) - mp_eye_width * 0.08))
    ex1 = min(rw, int(max(mp_lat_roi.x, mp_med_roi.x) + mp_eye_width * 0.08))
    ey0 = max(0, int(iris_roi.y - iris_radius * 1.35))
    ey1 = min(rh, int(iris_roi.y + iris_radius * 1.25))
    box = np.zeros((rh, rw), dtype=np.uint8)
    box[ey0:ey1, ex0:ex1] = 1
    raw_fissure = _as_u8(cv2.bitwise_and(raw_fissure, box))

    morph_size = max(3, round(mp_eye_width * 0.028) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    fissure = cv2.morphologyEx(raw_fissure, cv2.MORPH_OPEN, kernel)
    fissure = cv2.morphologyEx(fissure, cv2.MORPH_CLOSE, kernel)

    _, labels, _, _ = cv2.connectedComponentsWithStats(fissure)
    px_i = int(np.clip(round(pupil_roi.x), 0, rw - 1))
    py_i = int(np.clip(round(pupil_roi.y), 0, rh - 1))
    pupil_label = int(labels[py_i, px_i])
    if pupil_label == 0:
        return mp_lat_roi, mp_med_roi, False, False, None, 0.0

    fissure_mask: NDArray[np.uint8] = (labels == pupil_label).astype(np.uint8)
    col_heights = fissure_mask.sum(axis=0)
    min_col_height = max(3, round(iris_radius * 0.1))
    valid_cols = np.where(col_heights >= min_col_height)[0]
    if valid_cols.size < 2:
        return mp_lat_roi, mp_med_roi, False, False, fissure_mask, 0.0

    lat_x = int(valid_cols.min())
    med_x = int(valid_cols.max())
    lat_ys = np.where(fissure_mask[:, lat_x : min(rw, lat_x + 4)] > 0)[0]
    med_ys = np.where(fissure_mask[:, max(0, med_x - 3) : med_x + 1] > 0)[0]
    cand_lat = Point2D(float(lat_x), float(np.median(lat_ys)))
    cand_med = Point2D(float(med_x), float(np.median(med_ys)))

    # On full-face shots MediaPipe canthi are already accurate; keep refinement tight so dim
    # corner shadows cannot pull them inward. On cropped close-ups allow larger correction.
    max_shift = mp_eye_width * (0.08 if full_face else 0.20)
    lat_ok = math.hypot(cand_lat.x - mp_lat_roi.x, cand_lat.y - mp_lat_roi.y) <= max_shift
    med_ok = math.hypot(cand_med.x - mp_med_roi.x, cand_med.y - mp_med_roi.y) <= max_shift

    final_lat = cand_lat if lat_ok else mp_lat_roi
    final_med = cand_med if med_ok else mp_med_roi

    if math.hypot(final_med.x - final_lat.x, final_med.y - final_lat.y) < mp_eye_width * 0.7:
        return mp_lat_roi, mp_med_roi, False, False, fissure_mask, 0.0

    outside_iris = dist_sq > (iris_radius * 1.02) ** 2
    lateral_sclera_pixels = int(
        np.count_nonzero((fissure_mask > 0) & outside_iris & (xx < iris_roi.x))
    )
    iris_area = math.pi * iris_radius * iris_radius
    lateral_sclera_area_ratio = lateral_sclera_pixels / iris_area if iris_area > 0.0 else 0.0

    return final_lat, final_med, lat_ok, med_ok, fissure_mask, lateral_sclera_area_ratio


# Inner-corner search (#52). Distances are fractions of the MediaPipe eye width.
_CANTHUS_PX_PER_EYE_WIDTH = 160
_CANTHUS_WEDGE_LENGTH = 0.06
_CANTHUS_WEDGE_HALF_ANGLE_DEG = 16.0
_CANTHUS_WEDGE_TILTS_DEG = (0.0, 10.0, 20.0, 30.0)
# The strongest wedge can sit inside the red tissue, short of the corner, so take the one
# nearest the nose among those at least this share as strong.
_CANTHUS_KEEP_SHARE = 0.55
_CANTHUS_MIN_CONTRAST = 0.08


def _canthus_wedge_kernels(
    tilt_deg: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Averaging kernels for the wedge, the skin above and below it, and the skin nasal to it."""
    length = _CANTHUS_WEDGE_LENGTH * _CANTHUS_PX_PER_EYE_WIDTH
    half = math.ceil(length) + 1
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    dist = np.hypot(xx, yy)
    # 0 degrees points at the iris (image left for a right eye); positive is up.
    angle = np.degrees(np.arctan2(-yy, -xx))
    rel = np.abs((angle - tilt_deg + 180.0) % 360.0 - 180.0)
    inside = (rel <= _CANTHUS_WEDGE_HALF_ANGLE_DEG) & (dist <= length) & (dist >= 0.5)
    outside = (rel >= _CANTHUS_WEDGE_HALF_ANGLE_DEG + 12.0) & (dist <= length) & (dist >= 1.5)
    masks = (inside, outside & (rel < 100.0), outside & (rel >= 100.0))
    wedge, flanks, nasal = (_as_f32(m.astype(np.float32) / np.count_nonzero(m)) for m in masks)
    return wedge, flanks, nasal


def _find_medial_canthus(
    rgb: NDArray[np.uint8], mp_lat: Point2D, mp_med: Point2D
) -> Point2D | None:
    """Locate the inner corner of a right eye as the tip of a red wedge surrounded by skin.

    Redness is ``log(G / R)``, which mostly cancels shading. Returns ``None`` when no wedge
    stands out near the MediaPipe landmark.
    """
    eye_width = math.hypot(mp_med.x - mp_lat.x, mp_med.y - mp_lat.y)
    if eye_width < 8.0:
        return None
    h, w = rgb.shape[:2]
    if not (0.0 <= mp_med.x < w and 0.0 <= mp_med.y < h):
        return None
    x0, x1 = max(0, int(mp_med.x - 0.6 * eye_width)), min(w, int(mp_med.x + 0.35 * eye_width))
    y0, y1 = max(0, int(mp_med.y - 0.45 * eye_width)), min(h, int(mp_med.y + 0.45 * eye_width))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None

    n = _CANTHUS_PX_PER_EYE_WIDTH
    scale = n / eye_width
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    roi = cv2.resize(rgb[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=interp)
    roi_f = roi.astype(np.float32) + 4.0
    redness = cv2.GaussianBlur(np.log(roi_f[:, :, 1] / roi_f[:, :, 0]), (0, 0), 1.2)

    contrast = np.full(redness.shape, -np.inf, dtype=np.float32)
    for tilt in _CANTHUS_WEDGE_TILTS_DEG:
        wedge, flanks, nasal = (
            cv2.filter2D(redness, -1, k, borderType=cv2.BORDER_REPLICATE)
            for k in _canthus_wedge_kernels(tilt)
        )
        contrast = np.maximum(contrast, np.minimum(flanks, nasal) - wedge)

    mx, my = (mp_med.x - x0) * scale, (mp_med.y - y0) * scale
    top, left = max(0, int(my - 0.13 * n)), max(0, int(mx - 0.10 * n))
    window = _as_f32(contrast[top : int(my + 0.08 * n), left : int(mx + 0.17 * n)])
    if window.size == 0:
        return None
    best = float(window.max())
    if best < _CANTHUS_MIN_CONTRAST:
        return None
    is_peak = window >= cv2.dilate(window, np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(is_peak & (window >= _CANTHUS_KEEP_SHARE * best))
    k = int(np.argmax(xs))
    return Point2D(x0 + (left + float(xs[k])) / scale, y0 + (top + float(ys[k])) / scale)


def _oblique_iris_radius_bounds(
    pupil_r: float,
    mp_eye_width: float,
    mp_iris_radius: float | None = None,
) -> tuple[int, int] | None:
    """Return valid integer ``(r_min, r_max)`` search bounds for oblique iris fitting."""
    r_min = max(int(pupil_r * 1.9), int(mp_eye_width * 0.17))
    r_max = int(mp_eye_width * _OBLIQUE_IRIS_MAX_RATIO)
    if r_max <= r_min + 2:
        return None
    if mp_iris_radius is not None and math.isfinite(mp_iris_radius) and mp_iris_radius > 0.0:
        floor_r = round(mp_iris_radius * _OBLIQUE_IRIS_MP_FLOOR_RATIO)
        r_min = max(r_min, min(r_max - 3, floor_r))
    return r_min, r_max


def _refine_iris_oblique(
    red_clean: NDArray[np.uint8],
    pupil_roi: Point2D,
    pupil_r: float,
    mp_eye_width: float,
    *,
    mp_iris_radius: float | None = None,
) -> tuple[Point2D, float] | None:
    """Fit iris circle for oblique sideways-gaze views (radius up to 0.36 * mp_eye_width).

    Combines the always-visible medial arc (-35..+45 deg) with lower (55..125 deg) and
    lateral (150..215 deg) arcs so foreshortened eye width never truncates the face-on iris
    and buried lateral limbi do not pull the fitted circle off-center. When ``mp_iris_radius``
    is provided, enforces a one-sided lower floor (``0.95 * mp_iris_radius``) to prevent
    undersized fits without shrinking valid steep-yaw fits downward.
    """
    rh, rw = red_clean.shape[:2]
    red_f = _as_f32(cv2.GaussianBlur(red_clean.astype(np.float32), (3, 3), 0.8))

    m_ang = np.deg2rad(np.linspace(-35.0, 45.0, 40))
    l_ang = np.deg2rad(np.linspace(150.0, 215.0, 32))
    b_ang = np.deg2rad(np.linspace(55.0, 125.0, 32))
    cos_m, sin_m = np.cos(m_ang), np.sin(m_ang)
    cos_l, sin_l = np.cos(l_ang), np.sin(l_ang)
    cos_b, sin_b = np.cos(b_ang), np.sin(b_ang)

    bounds = _oblique_iris_radius_bounds(pupil_r, mp_eye_width, mp_iris_radius=mp_iris_radius)
    if bounds is None:
        return None
    r_min, r_max = bounds

    # Pad by 2 px on each side for the 4-point radial gradient stencil; the loop below only
    # scores candidate radii within [r_min, r_max].
    radii = np.arange(max(3, r_min - 2), r_max + 3, 1.0)
    delta = max(4, round(mp_eye_width * 0.045))

    best_score = -1e9
    best_result: tuple[Point2D, float] | None = None

    for dy in range(-delta, delta + 1):
        for dx in range(-delta, delta + 1):
            icx = pupil_roi.x + dx
            icy = pupil_roi.y + dy

            xm = np.clip(np.round(icx + radii[:, None] * cos_m[None, :]).astype(int), 0, rw - 1)
            ym = np.clip(np.round(icy + radii[:, None] * sin_m[None, :]).astype(int), 0, rh - 1)
            rm = np.median(red_f[ym, xm], axis=1)

            xl = np.clip(np.round(icx + radii[:, None] * cos_l[None, :]).astype(int), 0, rw - 1)
            yl = np.clip(np.round(icy + radii[:, None] * sin_l[None, :]).astype(int), 0, rh - 1)
            rl = np.median(red_f[yl, xl], axis=1)

            xb = np.clip(np.round(icx + radii[:, None] * cos_b[None, :]).astype(int), 0, rw - 1)
            yb = np.clip(np.round(icy + radii[:, None] * sin_b[None, :]).astype(int), 0, rh - 1)
            rb = np.median(red_f[yb, xb], axis=1)

            for k in range(2, len(radii) - 2):
                rc = float(radii[k])
                if rc < r_min or rc > r_max:
                    continue
                gm = float(rm[k + 1 : k + 3].mean() - rm[k - 2 : k].mean())
                if gm <= 10.0:
                    continue
                gl = float(rl[k + 1 : k + 3].mean() - rl[k - 2 : k].mean())
                gb = float(rb[k + 1 : k + 3].mean() - rb[k - 2 : k].mean())
                penalty = 0.6 * math.hypot(dx, dy)
                score = gm + 0.65 * max(0.0, gl) + 0.45 * max(0.0, gb) - penalty
                if score > best_score:
                    best_score = score
                    best_result = (Point2D(icx, icy), rc)

    return best_result


# Smallest iris-to-sclera step, in green levels, accepted as the nasal iris edge.
_NASAL_EDGE_MIN_CONTRAST = 15.0


def _find_nasal_iris_edge(
    rgb: NDArray[np.uint8], mp_iris: Point2D, mp_iris_radius: float
) -> float | None:
    """Return the x position of a right eye's nose-side iris edge in a face-on photo.

    Looks for the steepest dark-to-bright step towards the nose, then takes the point halfway
    between the two levels. Fitting no circle keeps this usable in far gaze, where the iris
    looks like a narrow ellipse. Returns ``None`` when there is no clear step.
    """
    h, w = rgb.shape[:2]
    r = mp_iris_radius
    if r < 4.0:
        return None
    # Rows just below the iris center avoid most window reflections and the upper lid.
    y0, y1 = max(0, int(mp_iris.y - 0.1 * r)), min(h, int(mp_iris.y + 0.5 * r) + 1)
    x0, x1 = max(0, int(mp_iris.x)), min(w, int(mp_iris.x + 1.7 * r))
    half = max(2, round(0.12 * r))
    first = int(0.35 * r)
    if y1 <= y0 or x1 - x0 <= first + 2 * half:
        return None
    green = cv2.GaussianBlur(rgb[y0:y1, x0:x1, 1].astype(np.float32), (0, 0), max(0.6, 0.02 * r))
    profile = np.median(green, axis=0)

    step = np.full(profile.shape, -np.inf)
    step[half:-half] = profile[2 * half :] - profile[: -2 * half]
    k = first + int(np.argmax(step[first:]))
    dark = float(np.median(profile[max(0, k - 3 * half) : max(1, k - half)]))
    bright = float(profile[k : k + 2 * half + 1].max())
    if bright - dark < _NASAL_EDGE_MIN_CONTRAST:
        return None

    level = 0.5 * (dark + bright)
    while k > 0 and profile[k] > level:
        k -= 1
    while k < len(profile) - 1 and profile[k] < level:
        k += 1
    if k == 0 or profile[k] < level:
        return None
    rise = float(profile[k] - profile[k - 1])
    if rise <= 0.0:
        return float(x0 + k)
    return x0 + k - (float(profile[k]) - level) / rise


def _measure_two_valley_conjunctiva_single(
    b_raw: NDArray[np.float32],
    g_raw: NDArray[np.float32],
    r_raw: NDArray[np.float32],
    mp_lat_roi: Point2D,
    mp_med_roi: Point2D,
    iris_roi: Point2D,
    iris_radius: float,
    *,
    straight_gap_over_2r: float | None = None,
) -> SidewaysDetectionDetails:
    """Evaluate the 9-ray Two-Valley conjunctiva sweep along a single lateral->medial axis."""
    rh, rw = b_raw.shape[:2]

    dx = mp_med_roi.x - mp_lat_roi.x
    dy = mp_med_roi.y - mp_lat_roi.y
    ew = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / ew, dy / ew
    nx, ny = -uy, ux
    if ny < 0.0:
        nx, ny = -nx, -ny

    # 1. Sample the always-visible medial sclera patch as our in-frame white-balance reference.
    ic_to_med = (mp_med_roi.x - iris_roi.x) * ux + (mp_med_roi.y - iris_roi.y) * uy
    ms_end = min(1.80 * iris_radius, max(1.20 * iris_radius, ic_to_med - 0.25 * iris_radius))
    ms_s = np.arange(1.12 * iris_radius, max(1.15 * iris_radius, ms_end), 1.0)
    ms_r_chunks: list[NDArray[np.float32]] = []
    ms_g_chunks: list[NDArray[np.float32]] = []
    ms_b_chunks: list[NDArray[np.float32]] = []
    for ms_y_off in np.linspace(-0.05 * iris_radius, 0.20 * iris_radius, 5):
        xs = np.clip(np.round(iris_roi.x + ms_y_off * nx + ms_s * ux).astype(int), 0, rw - 1)
        ys = np.clip(np.round(iris_roi.y + ms_y_off * ny + ms_s * uy).astype(int), 0, rh - 1)
        ms_r_chunks.append(r_raw[ys, xs])
        ms_g_chunks.append(g_raw[ys, xs])
        ms_b_chunks.append(b_raw[ys, xs])

    ms_r_all = np.concatenate(ms_r_chunks)
    ms_g_all = np.concatenate(ms_g_chunks)
    ms_b_all = np.concatenate(ms_b_chunks)
    ms_lum = 0.299 * ms_r_all + 0.587 * ms_g_all + 0.114 * ms_b_all
    bright_mask = ms_lum >= np.median(ms_lum)
    ms_r = max(15.0, float(np.median(ms_r_all[bright_mask])))
    ms_g = max(15.0, float(np.median(ms_g_all[bright_mask])))
    ms_b = max(15.0, float(np.median(ms_b_all[bright_mask])))

    # 2. White-balanced, exposure-normalized reflectance (medial sclera = (1, 1, 1)).
    r_n = r_raw / ms_r
    g_n = g_raw / ms_g
    b_n = b_raw / ms_b

    w_n = np.minimum(np.minimum(r_n, g_n), b_n)
    rg_diff = r_n - g_n
    rb_diff = r_n - b_n

    skin_y0 = min(rh - 1, int(rh * 0.80))
    skin_rg = float(np.median(rg_diff[skin_y0:, :]))
    skin_rb = float(np.median(rb_diff[skin_y0:, :]))
    skin_norm2 = max(0.01, skin_rg * skin_rg + skin_rb * skin_rb)

    ic_to_lat = (iris_roi.x - mp_lat_roi.x) * ux + (iris_roi.y - mp_lat_roi.y) * uy
    max_s = min(2.5 * iris_radius, max(1.65 * iris_radius, ic_to_lat + 0.55 * iris_radius))
    s_grid = np.arange(0.80 * iris_radius, max_s, 0.5)
    y_offsets = np.linspace(-0.04 * iris_radius, 0.19 * iris_radius, 9)

    ray_spans: list[EquatorRaySpan] = []
    for y_off_f in y_offsets:
        y_off = float(y_off_f)
        bx = iris_roi.x + y_off * nx
        by = iris_roi.y + y_off * ny
        xs = np.clip(np.round(bx - s_grid * ux).astype(int), 0, rw - 1)
        ys = np.clip(np.round(by - s_grid * uy).astype(int), 0, rh - 1)

        w_prof = w_n[ys, xs]
        rg_prof = rg_diff[ys, xs]
        rb_prof = rb_diff[ys, xs]
        t_skin = (rg_prof * skin_rg + rb_prof * skin_rb) / skin_norm2

        r_edge = math.sqrt(max(0.0, iris_radius * iris_radius - y_off * y_off))

        # Valley 1: dark lateral limbus trough at/inside r_edge (never out in the canthus crease)
        v1_mask = (s_grid >= r_edge - 0.16 * iris_radius) & (s_grid <= r_edge + 0.02 * iris_radius)
        if not np.any(v1_mask):
            ray_spans.append(EquatorRaySpan(y_off, 0.0, 0.0, False))
            continue
        v1_indices = np.where(v1_mask)[0]
        v1_idx = int(v1_indices[int(np.argmin(w_prof[v1_indices]))])
        w_v1 = float(w_prof[v1_idx])

        cool_enough = (t_skin <= 0.62) & (rb_prof <= 0.65 * max(0.08, skin_rb))

        # Sclera must rise immediately outside the lateral limbus (prevents jumping lid crease)
        max_start_s = r_edge + max(2.5, 0.09 * iris_radius)
        start_idx: int | None = None
        for idx in range(v1_idx + 1, len(s_grid)):
            if float(s_grid[idx]) > max_start_s:
                break
            if float(w_prof[idx]) >= w_v1 + 0.065 and bool(cool_enough[idx]):
                start_idx = idx
                break

        if start_idx is None:
            ray_spans.append(EquatorRaySpan(y_off, 0.0, 0.0, False))
            continue

        # Walk across the sclera hill until exiting cool sclera or plunging into Valley 2
        peak_w = float(w_prof[start_idx])
        peak_idx = start_idx
        last_cool_idx = start_idx
        cool_miss = 0
        exit_idx = len(s_grid) - 1
        trough_idx = start_idx
        hit_crease = False

        for idx in range(start_idx, len(s_grid)):
            wv = float(w_prof[idx])
            if bool(cool_enough[idx]):
                cool_miss = 0
                if wv < float(w_prof[trough_idx]):
                    trough_idx = idx
                trough_w = float(w_prof[trough_idx])
                if trough_idx > peak_idx and wv >= trough_w + _CREASE_REBOUND:
                    # Rising again after a dip: a vessel on the sclera, or skin past the crease?
                    dip = (peak_w - trough_w) / max(1e-6, peak_w - w_v1)
                    warming = float(t_skin[idx] - t_skin[peak_idx])
                    if dip >= _CREASE_MIN_DIP and warming >= _CREASE_WARMING:
                        last_cool_idx = exit_idx = trough_idx
                        hit_crease = True
                        break
                if wv > peak_w:
                    peak_w = wv
                    peak_idx = trough_idx = idx
                if wv >= w_v1 + 0.35 * (peak_w - w_v1):
                    last_cool_idx = idx
                else:
                    exit_idx = idx
                    break
            else:
                cool_miss += 1
                if cool_miss >= 4:
                    exit_idx = idx
                    break

        # Valley 2 check: real sclera drops into a dark canthus trough rather than climbing skin
        look_end = min(
            len(s_grid),
            max(exit_idx + 1, last_cool_idx + max(10, int(0.30 * iris_radius / 0.5))),
        )
        min_after_peak = float(np.min(w_prof[peak_idx:look_end]))
        rise = peak_w - w_v1
        min_drop = max(_VALLEY2_MIN_DROP, _VALLEY2_MIN_DROP_OF_RISE * rise)
        if not hit_crease and (peak_w - min_after_peak) < min_drop:
            ray_spans.append(EquatorRaySpan(y_off, 0.0, 0.0, False))
            continue

        half_rise = w_v1 + 0.5 * rise
        s_start = float(s_grid[start_idx])
        for k in range(v1_idx, start_idx + 1):
            if float(w_prof[k]) >= half_rise:
                s_start = float(s_grid[k])
                break
        s_start = max(s_start, r_edge - 1.0)
        s_end = float(s_grid[last_cool_idx])
        span = max(0.0, s_end - s_start)
        ray_spans.append(
            EquatorRaySpan(
                y_offset_px=y_off,
                start_s_px=s_start,
                end_s_px=s_end,
                valid=span >= _SIDEWAYS_MIN_RAY_SPAN_PX,
            )
        )

    all_widths = [max(0.0, r.end_s_px - r.start_s_px) if r.valid else 0.0 for r in ray_spans]
    valid_rays = sum(1 for r in ray_spans if r.valid)
    gap_px = float(np.percentile(all_widths, 75)) if valid_rays >= _SIDEWAYS_MIN_VALID_RAYS else 0.0

    measurement = compute_sideways_measurement(
        gap_px=gap_px,
        iris_radius_px=iris_radius,
        valid_rays=valid_rays,
        total_rays=len(ray_spans),
        straight_gap_over_2r=straight_gap_over_2r,
    )
    return SidewaysDetectionDetails(
        measurement=measurement,
        ray_spans=tuple(ray_spans),
        axis_u=(ux, uy),
        axis_n=(nx, ny),
    )


def _measure_two_valley_conjunctiva(
    roi_clean_bgr: NDArray[np.uint8],
    mp_lat_roi: Point2D,
    mp_med_roi: Point2D,
    iris_roi: Point2D,
    iris_radius: float,
    *,
    straight_gap_over_2r: float | None = None,
    axis_fan_deg: tuple[float, ...] = _SIDEWAYS_AXIS_FAN_DEG,
) -> SidewaysDetectionDetails:
    """Measure visible lateral conjunctiva via exposure- and WB-invariant Two-Valley topology.

    Uses the always-visible medial sclera as an in-frame white-balance and reflectance card
    (`R_n = R / ms_R`, `G_n = G / ms_G`, `B_n = B / ms_B`), then sweeps 9 parallel rays along
    the iris equator band (`[-0.04r, +0.19r]`) checking for a bright, cool sclera hill bounded
    by Valley 1 (lateral limbus) and Valley 2 (dark lateral canthus crease). Evaluates the
    sweep across a small symmetric tilt fan around the coarse canthus axis and selects the
    median ``gap_px`` candidate (preferring the angle closest to ``0`` on ties) so small
    MediaPipe canthus-angle jitter does not flip rays across the lid crease.
    """
    if not axis_fan_deg:
        raise ValueError("axis_fan_deg must contain at least one angle")

    b_raw = _as_f32(cv2.GaussianBlur(roi_clean_bgr[:, :, 0].astype(np.float32), (3, 3), 0.7))
    g_raw = _as_f32(cv2.GaussianBlur(roi_clean_bgr[:, :, 1].astype(np.float32), (3, 3), 0.7))
    r_raw = _as_f32(cv2.GaussianBlur(roi_clean_bgr[:, :, 2].astype(np.float32), (3, 3), 0.7))

    dx = mp_med_roi.x - mp_lat_roi.x
    dy = mp_med_roi.y - mp_lat_roi.y
    half_ew = 0.5 * max(1.0, math.hypot(dx, dy))
    base_ang = math.atan2(dy, dx)
    mx = 0.5 * (mp_lat_roi.x + mp_med_roi.x)
    my = 0.5 * (mp_lat_roi.y + mp_med_roi.y)

    candidates: list[tuple[float, SidewaysDetectionDetails]] = []
    for deg in axis_fan_deg:
        if deg == 0.0:
            lat_rot = mp_lat_roi
            med_rot = mp_med_roi
        else:
            ang = base_ang + math.radians(deg)
            ca, sa = math.cos(ang), math.sin(ang)
            lat_rot = Point2D(mx - half_ew * ca, my - half_ew * sa)
            med_rot = Point2D(mx + half_ew * ca, my + half_ew * sa)
        details = _measure_two_valley_conjunctiva_single(
            b_raw,
            g_raw,
            r_raw,
            lat_rot,
            med_rot,
            iris_roi,
            iris_radius,
            straight_gap_over_2r=straight_gap_over_2r,
        )
        candidates.append((deg, details))

    # Odd-length fans (default 7) yield the exact median; even-length fans take the upper median.
    median_gap = sorted(d.measurement.gap_px for _, d in candidates)[len(candidates) // 2]
    # Prefer the angle closest to 0 deg on ties (breaking +/-deg ties toward -deg; detect_rgb
    # flips eye="left" into the right-eye frame before calling this, so left/right mirror
    # symmetry holds identically while direct mirrored calls agree on gap_px/score).
    _, chosen = min(
        (c for c in candidates if c[1].measurement.gap_px == median_gap),
        key=lambda c: (abs(c[0]), c[0]),
    )
    return chosen


class RightEyeDetector:
    """Detect right-eye landmarks and compute abduction metrics."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        straight_ahead_ratio: float = DEFAULT_STRAIGHT_AHEAD_RATIO,
        calibration: Calibration | None = None,
        allow_download: bool = True,
    ) -> None:
        self.model_path = resolve_model_path(model_path, allow_download=allow_download)
        self.calibration = (
            calibration
            if calibration is not None
            else Calibration(straight_ahead_ratio=straight_ahead_ratio)
        )
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.1,
            min_face_presence_confidence=0.1,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self._landmarker.close()

    def __enter__(self) -> RightEyeDetector:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _detect_coarse_landmarks(
        self, rgb: NDArray[np.uint8], *, eye: MeasuredEye = "right"
    ) -> tuple[Point2D, Point2D, Point2D, float, bool, HeadPose | None]:
        """Run MediaPipe FaceLandmarker with padding fallback for tightly cropped selfies.

        Returns the subject's ``eye`` landmarks (lateral canthus, medial canthus, iris center,
        mean iris radius) in ``rgb`` image coordinates, plus the full-face flag and the head
        pose, all as seen in ``rgb`` itself (no mirroring).
        """
        if eye == "left":
            lat_idx, med_idx, other_lat_idx = (
                _MP_LEFT_LATERAL_CANTHUS,
                _MP_LEFT_MEDIAL_CANTHUS,
                _MP_RIGHT_LATERAL_CANTHUS,
            )
            iris_idx, ring_idx = _MP_LEFT_IRIS_CENTER, _MP_LEFT_IRIS_RING
        else:
            lat_idx, med_idx, other_lat_idx = (
                _MP_RIGHT_LATERAL_CANTHUS,
                _MP_RIGHT_MEDIAL_CANTHUS,
                _MP_LEFT_LATERAL_CANTHUS,
            )
            iris_idx, ring_idx = _MP_RIGHT_IRIS_CENTER, _MP_RIGHT_IRIS_RING
        needed = max(lat_idx, med_idx, other_lat_idx, iris_idx, *ring_idx)
        h, w = rgb.shape[:2]
        # Padding fallbacks for tight single-eye close-ups extend the canvas where the rest of
        # the face would be: image right for a right-eye close-up, then image left for a
        # left-eye close-up. The order does not depend on `eye`, so both eyes of one photo
        # always come from the same detection (and right-eye results keep their history).
        attempts: tuple[tuple[int, int, int, int], ...] = (
            (0, 0, 0, 0),
            (0, 0, 0, w // 2),
            (h // 4, h // 4, w // 4, w // 2),
            (0, 0, w // 2, 0),
            (h // 4, h // 4, w // 2, w // 4),
        )

        for top, bottom, left, right in attempts:
            if top == bottom == left == right == 0:
                candidate = np.ascontiguousarray(rgb)
            else:
                candidate = np.ascontiguousarray(
                    cv2.copyMakeBorder(
                        rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(128, 128, 128)
                    )
                )
            ch, cw = candidate.shape[:2]
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=candidate)
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                continue

            pts = result.face_landmarks[0]
            if len(pts) <= needed:
                continue

            lat = Point2D(
                x=float(pts[lat_idx].x) * cw - left,
                y=float(pts[lat_idx].y) * ch - top,
            )
            med = Point2D(
                x=float(pts[med_idx].x) * cw - left,
                y=float(pts[med_idx].y) * ch - top,
            )
            other_lat_x = float(pts[other_lat_idx].x) * cw - left
            full_face = (0.05 * w < lat.x < 0.95 * w) and (0.05 * w < other_lat_x < 0.95 * w)

            iris_c = Point2D(
                x=float(pts[iris_idx].x) * cw - left,
                y=float(pts[iris_idx].y) * ch - top,
            )
            radii = [
                math.hypot(
                    (float(pts[idx].x) * cw - left) - iris_c.x,
                    (float(pts[idx].y) * ch - top) - iris_c.y,
                )
                for idx in ring_idx
            ]

            head_pose: HeadPose | None = None
            if result.facial_transformation_matrixes:
                mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
                try:
                    head_pose = extract_head_pose_euler(mat.tolist())
                except ValueError:
                    head_pose = None

            return lat, med, iris_c, float(np.mean(radii)), full_face, head_pose

        raise DetectionError("No face landmarks detected in image")

    def detect_rgb(
        self,
        rgb: NDArray[np.uint8],
        *,
        calibration: Calibration | None = None,
        mode: MeasurementMode = "axial",
        eye: MeasuredEye = "right",
        min_yaw_deg: float | None = None,
        max_pitch_deg: float | None = None,
    ) -> EyeDetectionResult:
        """Analyze an RGB image array and return refined eye geometry and duction score.

        Face landmarks and head pose always come from a single MediaPipe pass over the input
        image as given, so both eyes of the same photo share one detection. When
        ``eye="left"``, the subject's left-eye landmarks are mirrored into a horizontally
        flipped copy of the image, the single right-eye refinement pipeline runs there, and all
        reported coordinates and overlay axes are transformed back to the input image.
        """
        if eye not in ("right", "left"):
            raise ValueError(f"Unsupported eye: {eye!r} (expected 'right' or 'left')")
        flip_for_left = eye == "left"
        work_rgb = _as_u8(np.ascontiguousarray(rgb[:, ::-1, :])) if flip_for_left else rgb
        h, w = work_rgb.shape[:2]
        mp_lat, mp_med, mp_iris, mp_iris_r, full_face, head_pose = self._detect_coarse_landmarks(
            rgb, eye=eye
        )
        # MediaPipe extrapolates a full face mesh, so on a single-eye close-up the other eye's
        # landmarks land outside the photo. Refuse to measure an eye that is not in frame.
        if not all(0.0 <= p.x < w and 0.0 <= p.y < h for p in (mp_lat, mp_med, mp_iris)):
            raise DetectionError(f"The {eye} eye is not inside the image")
        work_pose = head_pose
        if flip_for_left:
            # Column c of the input is column (w - 1) - c of work_rgb; the same mapping is
            # inverted below when results are transformed back to the input image.
            max_x = float(w - 1)
            mp_lat = Point2D(max_x - mp_lat.x, mp_lat.y)
            mp_med = Point2D(max_x - mp_med.x, mp_med.y)
            mp_iris = Point2D(max_x - mp_iris.x, mp_iris.y)
            # Pose as seen in the mirrored work image, so the right-eye gates apply unchanged.
            work_pose = (
                HeadPose(
                    yaw_deg=-head_pose.yaw_deg,
                    pitch_deg=head_pose.pitch_deg,
                    roll_deg=-head_pose.roll_deg,
                )
                if head_pose is not None
                else None
            )
        mp_eye_width = math.hypot(mp_med.x - mp_lat.x, mp_med.y - mp_lat.y)
        if mp_eye_width < 15.0:
            raise DetectionError(f"Detected eye width too small ({mp_eye_width:.1f} px)")
        if mode == "sideways":
            # Check head pose BEFORE eye width so wrong-way photos (where the tested eye is
            # foreshortened on the far side of the face) report the real pose cause.
            if work_pose is not None and head_pose is not None:
                if work_pose.yaw_deg <= _SIDEWAYS_WRONG_WAY_YAW_DEG:
                    raise PoseSkippedError(
                        f"head turned the wrong way (yaw {head_pose.yaw_deg:+.1f} deg)",
                        head_pose=head_pose,
                        eye_width_px=mp_eye_width,
                        full_face=full_face,
                    )
                if (
                    min_yaw_deg is not None
                    and min_yaw_deg > 0.0
                    and work_pose.yaw_deg < min_yaw_deg
                ):
                    msg = (
                        f"head not turned enough (yaw {head_pose.yaw_deg:+.1f} deg; "
                        f"need <= -{min_yaw_deg:g} deg)"
                        if flip_for_left
                        else f"head not turned enough (yaw {head_pose.yaw_deg:+.1f} deg "
                        f"< {min_yaw_deg:g} deg)"
                    )
                    raise PoseSkippedError(
                        msg,
                        head_pose=head_pose,
                        eye_width_px=mp_eye_width,
                        full_face=full_face,
                    )
                if (
                    max_pitch_deg is not None
                    and max_pitch_deg > 0.0
                    and abs(head_pose.pitch_deg) > max_pitch_deg
                ):
                    raise PoseSkippedError(
                        f"head pitched (pitch {head_pose.pitch_deg:+.1f} deg; "
                        f"limit +/-{max_pitch_deg:g} deg)",
                        head_pose=head_pose,
                        eye_width_px=mp_eye_width,
                        full_face=full_face,
                    )
            elif (min_yaw_deg is not None and min_yaw_deg > 0.0) or (
                max_pitch_deg is not None and max_pitch_deg > 0.0
            ):
                raise PoseSkippedError(
                    "head pose unavailable for sideways pose check",
                    head_pose=None,
                    eye_width_px=mp_eye_width,
                    full_face=full_face,
                )
            if mp_eye_width < _SIDEWAYS_MIN_EYE_WIDTH_PX:
                raise DetectionError(
                    f"Detected eye width too small for sideways mode ({mp_eye_width:.1f} px "
                    f"< {_SIDEWAYS_MIN_EYE_WIDTH_PX:.0f} px)"
                )

        cx = (mp_lat.x + mp_med.x) / 2.0
        cy = (mp_lat.y + mp_med.y) / 2.0
        x0 = max(0, int(cx - mp_eye_width * 0.8))
        x1 = min(w, int(cx + mp_eye_width * 0.8))
        y0 = max(0, int(cy - mp_eye_width * 0.6))
        y1 = min(h, int(cy + mp_eye_width * 0.6))

        roi_bgr = _as_u8(cv2.cvtColor(work_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
        roi_clean, spec_mask = _inpaint_specular_highlights(roi_bgr)
        gray_clean = _as_u8(cv2.cvtColor(roi_clean, cv2.COLOR_BGR2GRAY))
        red_clean = roi_clean[:, :, 2]

        mp_lat_roi = Point2D(mp_lat.x - x0, mp_lat.y - y0)
        mp_med_roi = Point2D(mp_med.x - x0, mp_med.y - y0)
        mp_iris_roi = Point2D(mp_iris.x - x0, mp_iris.y - y0)

        pupil_res = _refine_pupil(
            gray_clean,
            mp_lat_roi,
            mp_med_roi,
            mp_iris_roi,
            mp_eye_width,
            spec_mask=spec_mask,
            mp_iris_radius=mp_iris_r,
        )
        if pupil_res is not None:
            pupil_roi, pupil_r = pupil_res
            pupil_refined = True
        else:
            if mode == "sideways":
                raise DetectionError("Sideways mode requires a refined pupil detection")
            pupil_roi = mp_iris_roi
            pupil_r = mp_iris_r * 0.3
            pupil_refined = False

        if mode == "sideways":
            iris_res = _refine_iris_oblique(
                red_clean, pupil_roi, pupil_r, mp_eye_width, mp_iris_radius=mp_iris_r
            )
            if iris_res is None:
                raise DetectionError("Sideways mode could not fit oblique iris boundary")
            iris_roi, iris_r = iris_res
            iris_refined = True
        else:
            iris_res = _refine_iris(red_clean, pupil_roi, pupil_r, mp_eye_width)
            if iris_res is not None:
                iris_roi, iris_r = iris_res
                iris_refined = True
            else:
                iris_roi = pupil_roi
                iris_r = mp_iris_r
                iris_refined = False

        active_cal = calibration if calibration is not None else self.calibration
        sideways_details: SidewaysDetectionDetails | None = None

        if mode == "sideways":
            lat_roi = mp_lat_roi
            med_roi = mp_med_roi
            lat_refined = False
            med_refined = False
            fissure_mask: NDArray[np.uint8] | None = None
            lateral_sclera_area_ratio = 0.0
            sideways_details = _measure_two_valley_conjunctiva(
                roi_clean_bgr=roi_clean,
                mp_lat_roi=mp_lat_roi,
                mp_med_roi=mp_med_roi,
                iris_roi=iris_roi,
                iris_radius=iris_r,
                straight_gap_over_2r=active_cal.straight_gap_over_2r,
            )
        else:
            (
                lat_roi,
                med_roi,
                lat_refined,
                med_refined,
                fissure_mask,
                lateral_sclera_area_ratio,
            ) = _refine_fissure_and_canthi(
                roi_clean=roi_clean,
                mp_lat_roi=mp_lat_roi,
                mp_med_roi=mp_med_roi,
                pupil_roi=pupil_roi,
                iris_roi=iris_roi,
                iris_radius=iris_r,
                mp_eye_width=mp_eye_width,
                full_face=full_face,
            )

        geometry = EyeGeometry(
            lateral_canthus=Point2D(lat_roi.x + x0, lat_roi.y + y0),
            medial_canthus=Point2D(med_roi.x + x0, med_roi.y + y0),
            pupil_center=Point2D(pupil_roi.x + x0, pupil_roi.y + y0),
            pupil_radius=pupil_r,
            iris_center=Point2D(iris_roi.x + x0, iris_roi.y + y0),
            iris_radius=iris_r,
        )

        measurement: DuctionMeasurement | None = (
            None
            if sideways_details is not None
            else compute_duction_measurement(geometry, calibration=active_cal)
        )

        out_roi_bounds = (x0, y0, x1, y1)
        out_fissure = fissure_mask
        out_sideways = sideways_details
        if flip_for_left:
            max_x = float(w - 1)
            geometry = EyeGeometry(
                lateral_canthus=Point2D(
                    max_x - geometry.lateral_canthus.x, geometry.lateral_canthus.y
                ),
                medial_canthus=Point2D(
                    max_x - geometry.medial_canthus.x, geometry.medial_canthus.y
                ),
                pupil_center=Point2D(max_x - geometry.pupil_center.x, geometry.pupil_center.y),
                pupil_radius=geometry.pupil_radius,
                iris_center=Point2D(max_x - geometry.iris_center.x, geometry.iris_center.y),
                iris_radius=geometry.iris_radius,
            )
            out_roi_bounds = (w - x1, y0, w - x0, y1)
            if out_fissure is not None:
                out_fissure = _as_u8(np.ascontiguousarray(out_fissure[:, ::-1]))
            if out_sideways is not None:
                ux, uy = out_sideways.axis_u
                nx, ny = out_sideways.axis_n
                out_sideways = SidewaysDetectionDetails(
                    measurement=out_sideways.measurement,
                    ray_spans=out_sideways.ray_spans,
                    axis_u=(-ux, uy),
                    axis_n=(-nx, ny),
                )

        return EyeDetectionResult(
            geometry=geometry,
            measurement=measurement,
            pupil_refined=pupil_refined,
            iris_refined=iris_refined,
            lateral_canthus_refined=lat_refined,
            medial_canthus_refined=med_refined,
            full_face=full_face,
            head_pose=head_pose,
            lateral_sclera_area_ratio=lateral_sclera_area_ratio,
            roi_bounds=out_roi_bounds,
            fissure_mask_roi=out_fissure,
            sideways=out_sideways,
            eye=eye,
        )

    def measure_face_on(self, rgb: NDArray[np.uint8]) -> FaceOnShot:
        """Locate both inner corners and nose-side iris edges in a face-on photo.

        An iris edge is ``None`` when it cannot be found, for example when the eye is turned
        towards the nose. A missing inner corner or head pose raises ``DetectionError``,
        because the photo then has no usable scale.
        """
        max_x = float(rgb.shape[1] - 1)
        mirrored = _as_u8(np.ascontiguousarray(rgb[:, ::-1, :]))

        def flip(p: Point2D) -> Point2D:
            return Point2D(max_x - p.x, p.y)

        canthi: list[Point2D] = []
        outer: list[Point2D] = []
        edges: list[Point2D | None] = []
        widths: list[float] = []
        pose: HeadPose | None = None
        for eye in ("right", "left"):
            lat, med, iris, iris_r, _full, pose = self._detect_coarse_landmarks(rgb, eye=eye)
            own = rgb if eye == "right" else mirrored
            if eye == "left":
                lat, med, iris = flip(lat), flip(med), flip(iris)
            outer.append(lat if eye == "right" else flip(lat))
            canthus = _find_medial_canthus(own, lat, med)
            if canthus is None:
                raise DetectionError(f"Could not find the inner corner of the {eye} eye")
            nasal_x = _find_nasal_iris_edge(own, iris, iris_r)
            # The edge search covers rows from 0.1 radius above the iris center to 0.5 below.
            edge = None if nasal_x is None else Point2D(nasal_x, iris.y + 0.2 * iris_r)
            widths.append(2.0 * iris_r)
            if eye == "left":
                canthus, edge = flip(canthus), None if edge is None else flip(edge)
            canthi.append(canthus)
            edges.append(edge)
        if pose is None:
            raise DetectionError("Head pose unavailable for a face-on measurement")
        return FaceOnShot(
            right_canthus=canthi[0],
            left_canthus=canthi[1],
            right_iris_edge=edges[0],
            left_iris_edge=edges[1],
            iris_width_px=float(np.mean(widths)),
            outer_width_px=math.hypot(outer[1].x - outer[0].x, outer[1].y - outer[0].y),
            head_pose=pose,
        )

    def detect_file(
        self,
        path: Path,
        *,
        mirrored: bool = False,
        calibration: Calibration | None = None,
        mode: MeasurementMode = "axial",
        eye: MeasuredEye = "right",
        min_yaw_deg: float | None = None,
        max_pitch_deg: float | None = None,
    ) -> EyeDetectionResult:
        """Load an image file and analyze the requested eye."""
        rgb = load_image_rgb(path, mirrored=mirrored)
        return self.detect_rgb(
            rgb,
            calibration=calibration,
            mode=mode,
            eye=eye,
            min_yaw_deg=min_yaw_deg,
            max_pitch_deg=max_pitch_deg,
        )


def calibrate_from_references(
    detector: RightEyeDetector,
    *,
    straight_path: Path | None = None,
    other_eye_path: Path | None = None,
    mirrored: bool = False,
    mode: MeasurementMode = "axial",
    eye: MeasuredEye = "right",
) -> Calibration:
    """Derive subject-specific calibration anchors from STRAIGHT and/or OTHER_EYE photos.

    - straight_path: full-face or single-eye straight-ahead image. When both eyes are visible,
      averages both eyes to cancel minor head yaw. In ``sideways`` mode, also measures the
      straight-ahead lateral conjunctiva ratio ``gap / (2r)`` used as the 4.0 anchor.
    - other_eye_path: photo of the opposite (healthy) eye fully abducted to its lateral canthus
      (left eye when ``eye="right"``, right eye when ``eye="left"``); measured in its own
      anatomical frame to establish the score = 0.0 reference in ``axial`` mode. Ignored in
      ``sideways`` mode, which does not use it. If the opposite eye is not abducted in the
      photo (its pupil position is not in ``[0, straight_ahead_ratio)``, e.g. a shared
      ``OTHER_EYE`` taken for the right eye but used with ``eye="left"``), the 0.0 anchor is
      left unset rather than producing an invalid calibration.

    The opposite eye is measured directly (``eye=`` the other eye) on the same image, so both
    eyes of a reference photo come from one landmark detection and the ``STRAIGHT`` anchors do
    not depend on ``eye``.
    """
    opposite: MeasuredEye = "left" if eye == "right" else "right"
    straight_pupil = DEFAULT_STRAIGHT_AHEAD_RATIO
    straight_sclera: float | None = None
    buried_pupil: float | None = None
    straight_gap_over_2r: float | None = None

    if straight_path is not None:
        primary_res = detector.detect_file(straight_path, mirrored=mirrored, eye=eye)
        if primary_res.measurement is not None:
            pupil_vals = [primary_res.measurement.pupil_rel_pos]
            sclera_vals = [primary_res.measurement.lateral_sclera_ratio]
            if primary_res.full_face:
                opp_res = detector.detect_file(straight_path, mirrored=mirrored, eye=opposite)
                if opp_res.measurement is not None:
                    pupil_vals.append(opp_res.measurement.pupil_rel_pos)
                    sclera_vals.append(opp_res.measurement.lateral_sclera_ratio)
            straight_pupil = float(np.mean(pupil_vals))
            straight_sclera = float(np.mean(sclera_vals))

        if mode == "sideways":
            sw_primary = detector.detect_file(
                straight_path, mirrored=mirrored, mode="sideways", eye=eye
            )
            gap_vals: list[float] = []
            if (
                sw_primary.sideways is not None
                and sw_primary.sideways.measurement.gap_over_2r > 0.0
            ):
                gap_vals.append(sw_primary.sideways.measurement.gap_over_2r)
            if sw_primary.full_face:
                sw_opp = detector.detect_file(
                    straight_path, mirrored=mirrored, mode="sideways", eye=opposite
                )
                if sw_opp.sideways is not None and sw_opp.sideways.measurement.gap_over_2r > 0.0:
                    gap_vals.append(sw_opp.sideways.measurement.gap_over_2r)
            if gap_vals:
                straight_gap_over_2r = float(np.mean(gap_vals))

    if other_eye_path is not None and mode == "axial":
        other_res = detector.detect_file(other_eye_path, mirrored=mirrored, eye=opposite)
        if other_res.measurement is not None and (
            0.0 <= other_res.measurement.pupil_rel_pos < straight_pupil
        ):
            buried_pupil = other_res.measurement.pupil_rel_pos

    return Calibration(
        straight_ahead_ratio=straight_pupil,
        straight_sclera_ratio=straight_sclera,
        buried_pupil_ratio=buried_pupil,
        straight_gap_over_2r=straight_gap_over_2r,
    )


def render_debug_overlay(
    rgb: NDArray[np.uint8],
    result: EyeDetectionResult,
    *,
    calibration: Calibration | None = None,
    max_yaw_deg: float | None = None,
    label: str = "",
) -> NDArray[np.uint8]:
    """Render a zoomed verification image (BGR) for either axial or sideways-gaze mode."""
    x0, y0, x1, y1 = result.roi_bounds
    crop_bgr = _as_u8(cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)).copy()

    geom = result.geometry
    meas = result.measurement

    lat = (geom.lateral_canthus.x - x0, geom.lateral_canthus.y - y0)
    med = (geom.medial_canthus.x - x0, geom.medial_canthus.y - y0)
    pup = (geom.pupil_center.x - x0, geom.pupil_center.y - y0)
    iri = (geom.iris_center.x - x0, geom.iris_center.y - y0)

    # Upscale first so ruler ticks, rays, drop line, and labels render sharply
    ch, cw = crop_bgr.shape[:2]
    scale = max(1.0, 640.0 / max(cw, 1))
    if scale > 1.0:
        crop_bgr = _as_u8(
            cv2.resize(
                crop_bgr,
                (round(cw * scale), round(ch * scale)),
                interpolation=cv2.INTER_CUBIC,
            )
        )

    def _pt(p: tuple[float, float]) -> tuple[int, int]:
        return (round(p[0] * scale), round(p[1] * scale))

    if result.sideways is not None:
        sw = result.sideways
        sw_m = sw.measurement
        ux, uy = sw.axis_u
        nx, ny = sw.axis_n

        # Iris circle (green), pupil circle (yellow), pupil center (red)
        cv2.circle(crop_bgr, _pt(iri), round(geom.iris_radius * scale), (0, 220, 0), 2, cv2.LINE_AA)
        cv2.circle(
            crop_bgr, _pt(pup), round(geom.pupil_radius * scale), (0, 255, 255), 1, cv2.LINE_AA
        )
        cv2.circle(crop_bgr, _pt(pup), 3, (0, 0, 255), -1, cv2.LINE_AA)

        # Draw orange equator-ray wedge when positive gap is detected (keeps 0.0 mm overlays clean)
        if sw_m.gap_px > 0.0:
            for ray in sw.ray_spans:
                if ray.valid:
                    bx = iri[0] + ray.y_offset_px * nx
                    by = iri[1] + ray.y_offset_px * ny
                    p_start = (bx - ray.start_s_px * ux, by - ray.start_s_px * uy)
                    p_end = (bx - ray.end_s_px * ux, by - ray.end_s_px * uy)
                    cv2.line(crop_bgr, _pt(p_start), _pt(p_end), (0, 180, 255), 2, cv2.LINE_AA)

        ray_lbl = (
            f"Sclera rays: {sw_m.valid_rays}/{sw_m.total_rays} (no gap found)"
            if sw_m.gap_px == 0.0
            else f"Rays: {sw_m.valid_rays}/{sw_m.total_rays}"
        )
        line1 = f"Score: {sw_m.score:.2f} / 4.00 (raw {sw_m.score_raw:.2f})"
        line2 = (
            f"Gap: {sw_m.est_mm:.1f} mm ({sw_m.gap_px:.1f} px, {sw_m.gap_over_2r:.3f} x 2r)  |  "
            f"Iris R: {sw_m.iris_radius_px:.1f} px  |  {ray_lbl}"
        )
    else:
        if meas is None:
            raise ValueError("EyeDetectionResult requires measurement when sideways is None")
        # Full L -> M axial line
        cv2.line(crop_bgr, _pt(lat), _pt(med), (210, 210, 210), 1, cv2.LINE_AA)

        dx = med[0] - lat[0]
        dy = med[1] - lat[1]
        ux = dx / meas.eye_width_px
        uy = dy / meas.eye_width_px
        # Unit normal pointing downward in image coordinates
        nx, ny = -uy, ux
        if ny < 0.0:
            nx, ny = -nx, -ny

        # Draw calibrated 0..4 ruler along the axial line
        zero_rel = (
            calibration.buried_pupil_ratio
            if calibration is not None and calibration.buried_pupil_ratio is not None
            else (geom.iris_radius / meas.eye_width_px)
        )
        four_rel = (
            calibration.straight_ahead_ratio
            if calibration is not None
            else DEFAULT_STRAIGHT_AHEAD_RATIO
        )
        p0 = (
            lat[0] + zero_rel * meas.eye_width_px * ux,
            lat[1] + zero_rel * meas.eye_width_px * uy,
        )
        p4 = (
            lat[0] + four_rel * meas.eye_width_px * ux,
            lat[1] + four_rel * meas.eye_width_px * uy,
        )
        cv2.line(crop_bgr, _pt(p0), _pt(p4), (0, 200, 255), 2, cv2.LINE_AA)

        for tick in range(5):
            rel = zero_rel + (tick / 4.0) * (four_rel - zero_rel)
            tx = lat[0] + rel * meas.eye_width_px * ux
            ty = lat[1] + rel * meas.eye_width_px * uy
            half_tick = 4.5 if tick in (0, 4) else 3.0
            t_top = (tx - half_tick * nx, ty - half_tick * ny)
            t_bot = (tx + half_tick * nx, ty + half_tick * ny)
            cv2.line(crop_bgr, _pt(t_top), _pt(t_bot), (0, 200, 255), 2, cv2.LINE_AA)
            lbl_pt = _pt((tx + 12.0 * nx - 2.0 * ux, ty + 12.0 * ny))
            cv2.putText(
                crop_bgr,
                str(tick),
                lbl_pt,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

        # Perpendicular projection line from pupil center onto the axial line
        proj = (lat[0] + meas.pupil_offset_px * ux, lat[1] + meas.pupil_offset_px * uy)
        cv2.line(crop_bgr, _pt(pup), _pt(proj), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(crop_bgr, _pt(proj), 5, (0, 0, 255), -1, cv2.LINE_AA)

        # Subtle iris circle (green), pupil circle (yellow), pupil center (red)
        cv2.circle(crop_bgr, _pt(iri), round(geom.iris_radius * scale), (0, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(
            crop_bgr, _pt(pup), round(geom.pupil_radius * scale), (0, 255, 255), 2, cv2.LINE_AA
        )
        cv2.circle(crop_bgr, _pt(pup), 4, (0, 0, 255), -1, cv2.LINE_AA)

        # Lateral (blue) and medial (magenta) canthi
        cv2.circle(crop_bgr, _pt(lat), 6, (255, 80, 0), -1, cv2.LINE_AA)
        cv2.circle(crop_bgr, _pt(med), 6, (255, 0, 255), -1, cv2.LINE_AA)

        line1 = (
            f"Score: {meas.score:.2f} / 4.00 (raw {meas.score_raw:.2f})  |  "
            f"Pupil axial pos: {meas.pupil_rel_pos * 100:.1f}%"
        )
        line2 = (
            f"Eye W: {meas.eye_width_px:.1f} px  |  Iris R: {meas.iris_radius_px:.1f} px  |  "
            f"Lateral sclera: {meas.lateral_sclera_px:.1f} px "
            f"({meas.lateral_sclera_ratio * 100:.1f}%)"
        )

    has_pose = result.head_pose is not None
    banner_h = 92 if has_pose else 68
    canvas: NDArray[np.uint8] = np.zeros(
        (crop_bgr.shape[0] + banner_h, crop_bgr.shape[1], 3), dtype=np.uint8
    )
    canvas[:banner_h, :] = (28, 28, 28)
    canvas[banner_h:, :] = crop_bgr

    if label:
        # OpenCV's Hershey font only renders ASCII; normalize spaces like macOS U+202F.
        safe_label = " ".join(label.split())
        line1 = f"{safe_label}  |  {line1}"

    cv2.putText(
        canvas, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA
    )
    cv2.putText(
        canvas, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 255), 1, cv2.LINE_AA
    )
    if result.head_pose is not None:
        pose = result.head_pose
        yaw_excluded = max_yaw_deg is not None and abs(pose.yaw_deg) > max_yaw_deg
        flag = f" [EXCLUDED >{max_yaw_deg:.1f}]" if yaw_excluded and max_yaw_deg is not None else ""
        eye_lbl = "Left eye" if result.eye == "left" else "Right eye"
        line3 = (
            f"{eye_lbl}  |  Yaw: {pose.yaw_deg:+.1f} deg  |  "
            f"Pitch: {pose.pitch_deg:+.1f} deg  |  Roll: {pose.roll_deg:+.1f} deg{flag}"
        )
        line3_color = (70, 185, 255) if yaw_excluded else (180, 220, 255)
        cv2.putText(
            canvas, line3, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, line3_color, 1, cv2.LINE_AA
        )
    return canvas
