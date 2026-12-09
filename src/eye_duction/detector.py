"""Hybrid MediaPipe + pixel-level eye, pupil, iris, and canthus detector."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path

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
    HeadPose,
    Point2D,
    compute_duction_measurement,
    extract_head_pose_euler,
)

register_heif_opener()

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_CACHE_MODEL_PATH = Path.home() / ".cache" / "eye-duction" / "face_landmarker.task"

# MediaPipe FaceLandmarker anatomical right-eye and left-eye indices
_MP_RIGHT_LATERAL_CANTHUS = 33
_MP_RIGHT_MEDIAL_CANTHUS = 133
_MP_LEFT_LATERAL_CANTHUS = 263
_MP_RIGHT_IRIS_CENTER = 468
_MP_RIGHT_IRIS_RING = (469, 470, 471, 472)


class DetectionError(RuntimeError):
    """Raised when the eye or its key landmarks cannot be reliably detected."""


@dataclass(frozen=True)
class EyeDetectionResult:
    """Full detection output including refined geometry, metrics, and diagnostic info."""

    geometry: EyeGeometry
    measurement: DuctionMeasurement
    pupil_refined: bool
    iris_refined: bool
    lateral_canthus_refined: bool
    medial_canthus_refined: bool
    full_face: bool
    head_pose: HeadPose | None
    lateral_sclera_area_ratio: float
    roi_bounds: tuple[int, int, int, int]  # (x0, y0, x1, y1) in original image coords
    fissure_mask_roi: NDArray[np.uint8] | None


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


def _inpaint_specular_highlights(roi_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Suppress bright corneal catchlights so pupil/iris boundaries are uninterrupted."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    bright_low_sat = ((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
    tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_kernel)
    local_peaks = (tophat > 65).astype(np.uint8) * 255

    spec_mask = cv2.bitwise_or(bright_low_sat, local_peaks)
    spec_mask = cv2.dilate(spec_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return _as_u8(cv2.inpaint(roi_bgr, spec_mask, 5, cv2.INPAINT_TELEA))


def _refine_pupil(
    gray_clean: NDArray[np.uint8],
    mp_lat_roi: Point2D,
    mp_med_roi: Point2D,
    mp_iris_roi: Point2D,
    mp_eye_width: float,
) -> tuple[Point2D, float] | None:
    """Locate the dark pupil inside the eye opening (handles circular & foreshortened gaze)."""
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
            bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            r_est = math.sqrt(area / math.pi)
            if r_est < mp_eye_width * 0.03 or r_est > mp_eye_width * 0.14:
                continue
            # Reject flat horizontal lid-shadow streaks; allow vertically elongated ellipses
            # caused by horizontal foreshortening at extreme lateral gaze.
            if bw > bh * 1.45:
                continue
            aspect = min(bw, bh) / max(bw, bh)
            if aspect < 0.40:
                continue
            if int(stats[lbl, cv2.CC_STAT_TOP]) <= 1:
                continue

            comp_mask = (labels == lbl).astype(np.uint8)
            contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            perim = float(cv2.arcLength(contours[0], True))
            if perim <= 0.0:
                continue
            circularity = (4.0 * math.pi * area) / (perim * perim)
            if circularity < 0.45:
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
            if contrast < 12.0:
                continue

            cx_c = float(centroids[lbl, 0])
            cy_c = float(centroids[lbl, 1])
            dist = math.hypot((px0 + cx_c) - mp_iris_roi.x, (py0 + cy_c) - mp_iris_roi.y)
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
        self, rgb: NDArray[np.uint8]
    ) -> tuple[Point2D, Point2D, Point2D, float, bool, HeadPose | None]:
        """Run MediaPipe FaceLandmarker with padding fallback for tightly cropped selfies."""
        h, w = rgb.shape[:2]
        attempts: tuple[tuple[int, int, int, int], ...] = (
            (0, 0, 0, 0),
            (0, 0, 0, w // 2),
            (h // 4, h // 4, w // 4, w // 2),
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
            if len(pts) <= max(_MP_RIGHT_IRIS_RING):
                continue

            lat = Point2D(
                x=float(pts[_MP_RIGHT_LATERAL_CANTHUS].x) * cw - left,
                y=float(pts[_MP_RIGHT_LATERAL_CANTHUS].y) * ch - top,
            )
            med = Point2D(
                x=float(pts[_MP_RIGHT_MEDIAL_CANTHUS].x) * cw - left,
                y=float(pts[_MP_RIGHT_MEDIAL_CANTHUS].y) * ch - top,
            )
            other_lat_x = float(pts[_MP_LEFT_LATERAL_CANTHUS].x) * cw - left
            full_face = (0.05 * w < lat.x < 0.95 * w) and (0.05 * w < other_lat_x < 0.95 * w)

            iris_c = Point2D(
                x=float(pts[_MP_RIGHT_IRIS_CENTER].x) * cw - left,
                y=float(pts[_MP_RIGHT_IRIS_CENTER].y) * ch - top,
            )
            radii = [
                math.hypot(
                    (float(pts[idx].x) * cw - left) - iris_c.x,
                    (float(pts[idx].y) * ch - top) - iris_c.y,
                )
                for idx in _MP_RIGHT_IRIS_RING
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
    ) -> EyeDetectionResult:
        """Analyze an RGB image array and return refined eye geometry and duction score."""
        h, w = rgb.shape[:2]
        mp_lat, mp_med, mp_iris, mp_iris_r, full_face, head_pose = self._detect_coarse_landmarks(
            rgb
        )
        mp_eye_width = math.hypot(mp_med.x - mp_lat.x, mp_med.y - mp_lat.y)
        if mp_eye_width < 15.0:
            raise DetectionError(f"Detected eye width too small ({mp_eye_width:.1f} px)")

        cx = (mp_lat.x + mp_med.x) / 2.0
        cy = (mp_lat.y + mp_med.y) / 2.0
        x0 = max(0, int(cx - mp_eye_width * 0.8))
        x1 = min(w, int(cx + mp_eye_width * 0.8))
        y0 = max(0, int(cy - mp_eye_width * 0.6))
        y1 = min(h, int(cy + mp_eye_width * 0.6))

        roi_bgr = _as_u8(cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
        roi_clean = _inpaint_specular_highlights(roi_bgr)
        gray_clean = _as_u8(cv2.cvtColor(roi_clean, cv2.COLOR_BGR2GRAY))
        red_clean = roi_clean[:, :, 2]

        mp_lat_roi = Point2D(mp_lat.x - x0, mp_lat.y - y0)
        mp_med_roi = Point2D(mp_med.x - x0, mp_med.y - y0)
        mp_iris_roi = Point2D(mp_iris.x - x0, mp_iris.y - y0)

        pupil_res = _refine_pupil(gray_clean, mp_lat_roi, mp_med_roi, mp_iris_roi, mp_eye_width)
        if pupil_res is not None:
            pupil_roi, pupil_r = pupil_res
            pupil_refined = True
        else:
            pupil_roi = mp_iris_roi
            pupil_r = mp_iris_r * 0.3
            pupil_refined = False

        iris_res = _refine_iris(red_clean, pupil_roi, pupil_r, mp_eye_width)
        if iris_res is not None:
            iris_roi, iris_r = iris_res
            iris_refined = True
        else:
            iris_roi = pupil_roi
            iris_r = mp_iris_r
            iris_refined = False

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
        active_cal = calibration if calibration is not None else self.calibration
        measurement = compute_duction_measurement(geometry, calibration=active_cal)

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
            roi_bounds=(x0, y0, x1, y1),
            fissure_mask_roi=fissure_mask,
        )

    def detect_file(
        self,
        path: Path,
        *,
        mirrored: bool = False,
        calibration: Calibration | None = None,
    ) -> EyeDetectionResult:
        """Load an image file and analyze the right eye."""
        rgb = load_image_rgb(path, mirrored=mirrored)
        return self.detect_rgb(rgb, calibration=calibration)


def calibrate_from_references(
    detector: RightEyeDetector,
    *,
    straight_path: Path | None = None,
    other_eye_path: Path | None = None,
    mirrored: bool = False,
) -> Calibration:
    """Derive subject-specific calibration anchors from STRAIGHT and/or OTHER_EYE photos.

    - straight_path: full-face or right-eye straight-ahead image. When both eyes are visible,
      averages the right eye and horizontally mirrored left eye to cancel minor head yaw.
    - other_eye_path: photo of the subject's left eye fully abducted to its lateral canthus;
      horizontally flipped so it acts as a score = 0.0 reference for the right eye.
    """
    straight_pupil = DEFAULT_STRAIGHT_AHEAD_RATIO
    straight_sclera: float | None = None
    buried_pupil: float | None = None

    if straight_path is not None:
        right_res = detector.detect_file(straight_path, mirrored=mirrored)
        pupil_vals = [right_res.measurement.pupil_rel_pos]
        sclera_vals = [right_res.measurement.lateral_sclera_ratio]
        if right_res.full_face:
            left_res = detector.detect_file(straight_path, mirrored=not mirrored)
            pupil_vals.append(left_res.measurement.pupil_rel_pos)
            sclera_vals.append(left_res.measurement.lateral_sclera_ratio)
        straight_pupil = float(np.mean(pupil_vals))
        straight_sclera = float(np.mean(sclera_vals))

    if other_eye_path is not None:
        other_res = detector.detect_file(other_eye_path, mirrored=not mirrored)
        buried_pupil = other_res.measurement.pupil_rel_pos

    return Calibration(
        straight_ahead_ratio=straight_pupil,
        straight_sclera_ratio=straight_sclera,
        buried_pupil_ratio=buried_pupil,
    )


def render_debug_overlay(
    rgb: NDArray[np.uint8],
    result: EyeDetectionResult,
    *,
    calibration: Calibration | None = None,
    max_yaw_deg: float | None = None,
    label: str = "",
) -> NDArray[np.uint8]:
    """Render a zoomed verification image (BGR) with axial 0-4 ruler ticks and pupil projection."""
    x0, y0, x1, y1 = result.roi_bounds
    crop_bgr = _as_u8(cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)).copy()

    geom = result.geometry
    meas = result.measurement

    lat = (geom.lateral_canthus.x - x0, geom.lateral_canthus.y - y0)
    med = (geom.medial_canthus.x - x0, geom.medial_canthus.y - y0)
    pup = (geom.pupil_center.x - x0, geom.pupil_center.y - y0)
    iri = (geom.iris_center.x - x0, geom.iris_center.y - y0)

    # Upscale first so ruler ticks, drop line, and labels render sharply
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
    p0 = (lat[0] + zero_rel * meas.eye_width_px * ux, lat[1] + zero_rel * meas.eye_width_px * uy)
    p4 = (lat[0] + four_rel * meas.eye_width_px * ux, lat[1] + four_rel * meas.eye_width_px * uy)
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
    cv2.circle(crop_bgr, _pt(pup), round(geom.pupil_radius * scale), (0, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(crop_bgr, _pt(pup), 4, (0, 0, 255), -1, cv2.LINE_AA)

    # Lateral (blue) and medial (magenta) canthi
    cv2.circle(crop_bgr, _pt(lat), 6, (255, 80, 0), -1, cv2.LINE_AA)
    cv2.circle(crop_bgr, _pt(med), 6, (255, 0, 255), -1, cv2.LINE_AA)

    has_pose = result.head_pose is not None
    banner_h = 92 if has_pose else 68
    canvas: NDArray[np.uint8] = np.zeros(
        (crop_bgr.shape[0] + banner_h, crop_bgr.shape[1], 3), dtype=np.uint8
    )
    canvas[:banner_h, :] = (28, 28, 28)
    canvas[banner_h:, :] = crop_bgr

    line1 = (
        f"Score: {meas.score:.2f} / 4.00 (raw {meas.score_raw:.2f})  |  "
        f"Pupil axial pos: {meas.pupil_rel_pos * 100:.1f}%"
    )
    line2 = (
        f"Eye W: {meas.eye_width_px:.1f} px  |  Iris R: {meas.iris_radius_px:.1f} px  |  "
        f"Lateral sclera: {meas.lateral_sclera_px:.1f} px ({meas.lateral_sclera_ratio * 100:.1f}%)"
    )
    if label:
        line1 = f"{label}  |  {line1}"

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
        line3 = (
            f"Yaw: {pose.yaw_deg:+.1f} deg  |  Pitch: {pose.pitch_deg:+.1f} deg  |  "
            f"Roll: {pose.roll_deg:+.1f} deg{flag}"
        )
        line3_color = (70, 185, 255) if yaw_excluded else (180, 220, 255)
        cv2.putText(
            canvas, line3, (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, line3_color, 1, cv2.LINE_AA
        )
    return canvas
