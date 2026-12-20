"""Pure geometric calculations for eye abduction (duction) scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

MAX_SCORE = 4.0
MIN_SCORE = 0.0
DEFAULT_STRAIGHT_AHEAD_RATIO = 0.5
MEAN_CORNEAL_DIAMETER_MM = 11.7
DEFAULT_STRAIGHT_GAP_OVER_2R = 0.35


@dataclass(frozen=True)
class Point2D:
    """A 2D point in image pixel coordinates."""

    x: float
    y: float


@dataclass(frozen=True)
class HeadPose:
    """3D head orientation in degrees extracted from a facial transformation matrix.

    Sign convention in an unmirrored camera image (MediaPipe Y-up canonical face):
    - yaw_deg: 0 when facing the camera straight on; positive when the subject turns their head
      to their left (nose pointing right in the image), negative when turned to their right.
      Horizontal mirroring (``--mirrored``) flips the sign of yaw_deg; ``--max-yaw`` filters on
      ``abs(yaw_deg)``.
    - pitch_deg: up-down head tilt.
    - roll_deg: clockwise/counter-clockwise head tilt.
    """

    yaw_deg: float
    pitch_deg: float
    roll_deg: float


def extract_head_pose_euler(matrix: Sequence[Sequence[float]]) -> HeadPose:
    """Extract ZYX Euler angles (yaw, pitch, roll in degrees) from a 3x3 or 4x4 transform.

    Columns of the upper-left 3x3 rotation block are normalized before decomposition so
    uniform scaling in an affine 4x4 matrix does not distort the angles.
    """
    if len(matrix) < 3 or any(len(row) < 3 for row in matrix[:3]):
        raise ValueError("transformation matrix must be at least 3x3")

    cols: list[tuple[float, float, float]] = []
    for col_idx in range(3):
        c0 = float(matrix[0][col_idx])
        c1 = float(matrix[1][col_idx])
        c2 = float(matrix[2][col_idx])
        if not (math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2)):
            raise ValueError("transformation matrix contains non-finite values")
        norm = math.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
        if norm <= 1e-12:
            raise ValueError("transformation matrix rotation block is degenerate")
        cols.append((c0 / norm, c1 / norm, c2 / norm))

    r00, r10, r20 = cols[0]
    _r01, r11, r21 = cols[1]
    _r02, r12, r22 = cols[2]

    sy = math.hypot(r00, r10)
    yaw = math.degrees(math.atan2(-r20, sy))
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(r21, r22))
        roll = math.degrees(math.atan2(r10, r00))
    else:
        pitch = math.degrees(math.atan2(-r12, r11))
        roll = 0.0

    return HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)


@dataclass(frozen=True)
class EyeGeometry:
    """Detected 2D anatomical geometry of the right eye."""

    lateral_canthus: Point2D
    medial_canthus: Point2D
    pupil_center: Point2D
    pupil_radius: float
    iris_center: Point2D
    iris_radius: float


@dataclass(frozen=True)
class Calibration:
    """Subject-specific reference calibration anchors for 0-4 duction scoring.

    - straight_ahead_ratio: normalized pupil position (p / W) along L -> M when looking
      straight forward (score = 4.0 in axial mode; measured from STRAIGHT reference photo).
    - buried_pupil_ratio: normalized pupil position (p / W) at full abduction (score = 0.0 in
      axial mode; measured from a mirrored OTHER_EYE reference photo). When None, defaults
      per-image to iris_radius / W (iris edge flush with the lateral canthus).
    - straight_sclera_ratio: optional visible lateral conjunctiva ratio (s / W) when looking
      straight forward, used for the secondary conjunctiva_score metric in axial mode.
    - straight_gap_over_2r: optional straight-ahead visible lateral conjunctiva gap normalized
      by iris diameter (gap / (2r)), used as the 4.0 anchor in sideways-gaze mode.
    """

    straight_ahead_ratio: float = DEFAULT_STRAIGHT_AHEAD_RATIO
    buried_pupil_ratio: float | None = None
    straight_sclera_ratio: float | None = None
    straight_gap_over_2r: float | None = None


@dataclass(frozen=True)
class SidewaysMeasurement:
    """Derived lateral-conjunctiva abduction metrics for sideways-gaze (oblique) mode.

    Normalizes directly measured visible lateral conjunctiva width (`gap_px`) by the face-on
    iris diameter (`2 * iris_radius_px`), providing both an estimated Kestenbaum millimeter
    readout (`11.7 * gap / (2r)`) and a 0.0-4.0 score anchored at 0 mm (0.0) and the
    straight-ahead reference gap ratio (4.0).
    """

    gap_px: float
    iris_radius_px: float
    gap_over_2r: float
    est_mm: float
    valid_rays: int
    total_rays: int
    score_raw: float
    score: float


@dataclass(frozen=True)
class DuctionMeasurement:
    """Derived abduction metrics computed from eye geometry.

    The primary `score` (0.0 to 4.0) tracks the pupil center projected onto the lateral-to-medial
    canthus axial line L -> M, mapped linearly from `buried_pupil_ratio` (0.0) to
    `straight_ahead_ratio` (4.0). Visible lateral conjunctiva metrics are also included as
    secondary diagnostics.
    """

    eye_width_px: float
    pupil_offset_px: float
    pupil_rel_pos: float
    iris_radius_px: float
    iris_width_ratio: float
    lateral_sclera_px: float
    lateral_sclera_ratio: float
    score_raw: float
    score: float
    conjunctiva_score_raw: float
    conjunctiva_score: float


def compute_duction_measurement(
    geometry: EyeGeometry,
    straight_ahead_ratio: float = DEFAULT_STRAIGHT_AHEAD_RATIO,
    *,
    calibration: Calibration | None = None,
) -> DuctionMeasurement:
    """Compute pupil axial position and 0-4 duction score along the eye axis L -> M.

    The eye axis runs from the lateral canthus L (person's right edge of the right eye,
    position 0) to the medial canthus M (person's left edge of the right eye, position W).

    Let p_rel = p / W be the normalized projection of the pupil center onto L -> M:
      - Primary score maps p_rel linearly from buried_pupil_ratio (0.0) to
        straight_ahead_ratio (4.0), clamped to [0.0, 4.0]. If buried_pupil_ratio is not
        calibrated, r / W (lateral iris edge flush with L) is used as the 0.0 anchor.
      - Secondary conjunctiva_score maps visible lateral sclera ratio (p - r) / W from 0.0
        to straight_sclera_ratio (or straight_ahead_ratio - r / W).
    """
    cal = (
        calibration
        if calibration is not None
        else Calibration(straight_ahead_ratio=straight_ahead_ratio)
    )

    if not (0.0 < cal.straight_ahead_ratio < 1.0):
        raise ValueError("straight_ahead_ratio must be strictly between 0 and 1")
    if cal.straight_sclera_ratio is not None and not (0.0 < cal.straight_sclera_ratio < 1.0):
        raise ValueError("straight_sclera_ratio must be strictly between 0 and 1")
    if cal.buried_pupil_ratio is not None and not (
        0.0 <= cal.buried_pupil_ratio < cal.straight_ahead_ratio
    ):
        raise ValueError("buried_pupil_ratio must be in [0, straight_ahead_ratio)")
    if geometry.iris_radius <= 0.0:
        raise ValueError("iris_radius must be positive")
    if geometry.pupil_radius < 0.0:
        raise ValueError("pupil_radius must be non-negative")

    dx = geometry.medial_canthus.x - geometry.lateral_canthus.x
    dy = geometry.medial_canthus.y - geometry.lateral_canthus.y
    eye_width = math.hypot(dx, dy)
    if eye_width <= 0.0:
        raise ValueError("lateral_canthus and medial_canthus must be distinct points")

    ux = dx / eye_width
    uy = dy / eye_width

    px_vec = geometry.pupil_center.x - geometry.lateral_canthus.x
    py_vec = geometry.pupil_center.y - geometry.lateral_canthus.y
    pupil_offset = px_vec * ux + py_vec * uy
    pupil_rel_pos = pupil_offset / eye_width

    r = geometry.iris_radius
    iris_rel_r = r / eye_width
    iris_width_ratio = 2.0 * iris_rel_r

    # Primary score: pupil center position along the L -> M axial line
    zero_pos = cal.buried_pupil_ratio if cal.buried_pupil_ratio is not None else iris_rel_r
    span = cal.straight_ahead_ratio - zero_pos
    if span <= 0.0:
        raise ValueError(
            f"zero anchor ({zero_pos:.3f}) must be smaller than straight_ahead_ratio "
            f"({cal.straight_ahead_ratio:.3f})"
        )
    score_raw = MAX_SCORE * ((pupil_rel_pos - zero_pos) / span)
    score = max(MIN_SCORE, min(MAX_SCORE, score_raw))

    # Secondary diagnostic: visible lateral conjunctiva/sclera width
    lateral_sclera = pupil_offset - r
    lateral_sclera_ratio_raw = lateral_sclera / eye_width
    if cal.straight_sclera_ratio is not None:
        sclera_denom = cal.straight_sclera_ratio
    else:
        sclera_denom = cal.straight_ahead_ratio - iris_rel_r
        if sclera_denom <= 0.0:
            raise ValueError(
                f"iris_radius ({r:.2f}) must be smaller than straight-ahead midpoint "
                f"({cal.straight_ahead_ratio * eye_width:.2f})"
            )
    conjunctiva_score_raw = MAX_SCORE * (lateral_sclera_ratio_raw / sclera_denom)
    conjunctiva_score = max(MIN_SCORE, min(MAX_SCORE, conjunctiva_score_raw))

    return DuctionMeasurement(
        eye_width_px=eye_width,
        pupil_offset_px=pupil_offset,
        pupil_rel_pos=pupil_rel_pos,
        iris_radius_px=r,
        iris_width_ratio=iris_width_ratio,
        lateral_sclera_px=max(0.0, lateral_sclera),
        lateral_sclera_ratio=max(0.0, lateral_sclera_ratio_raw),
        score_raw=score_raw,
        score=score,
        conjunctiva_score_raw=conjunctiva_score_raw,
        conjunctiva_score=conjunctiva_score,
    )


def compute_sideways_measurement(
    gap_px: float,
    iris_radius_px: float,
    *,
    valid_rays: int = 0,
    total_rays: int = 0,
    straight_gap_over_2r: float | None = None,
) -> SidewaysMeasurement:
    """Compute iris-diameter-normalized lateral conjunctiva metrics and 0-4 score.

    `gap_px` is the visible lateral conjunctiva width measured outward from the lateral
    limbus along the iris equator. Dividing by iris diameter `2 * iris_radius_px` cancels
    camera distance and oblique eye-width foreshortening.
    """
    if not math.isfinite(gap_px) or gap_px < 0.0:
        raise ValueError("gap_px must be a finite non-negative number")
    if not math.isfinite(iris_radius_px) or iris_radius_px <= 0.0:
        raise ValueError("iris_radius_px must be a finite positive number")
    if valid_rays < 0 or total_rays < 0 or valid_rays > total_rays:
        raise ValueError("valid_rays and total_rays must satisfy 0 <= valid_rays <= total_rays")

    baseline = (
        straight_gap_over_2r if straight_gap_over_2r is not None else DEFAULT_STRAIGHT_GAP_OVER_2R
    )
    if not math.isfinite(baseline) or baseline <= 0.0:
        raise ValueError("straight_gap_over_2r must be a finite positive number")

    gap_over_2r = gap_px / (2.0 * iris_radius_px)
    est_mm = MEAN_CORNEAL_DIAMETER_MM * gap_over_2r
    score_raw = MAX_SCORE * (gap_over_2r / baseline)
    score = max(MIN_SCORE, min(MAX_SCORE, score_raw))

    return SidewaysMeasurement(
        gap_px=gap_px,
        iris_radius_px=iris_radius_px,
        gap_over_2r=gap_over_2r,
        est_mm=est_mm,
        valid_rays=valid_rays,
        total_rays=total_rays,
        score_raw=score_raw,
        score=score,
    )


@dataclass(frozen=True)
class FaceOnShot:
    """Landmarks of both eyes in one face-on photo, for the inner-corner method (#52)."""

    right_canthus: Point2D
    left_canthus: Point2D
    right_iris_edge: Point2D | None
    left_iris_edge: Point2D | None
    iris_width_px: float
    outer_width_px: float
    """Distance between the two outer corners, used only to check the scale."""
    head_pose: HeadPose


# Largest head-turn difference from the straight shots. Movement changed by up to about 0.7%
# per degree in the first two sittings, so 8 degrees keeps that error near 5%.
DEFAULT_MAX_YAW_CHANGE_DEG = 8.0
# Largest change in inner-corner distance relative to outer-corner distance. Good shots changed
# by up to 5.6%; misplaced inner corners on one small photo changed it by 17%.
_MAX_SCALE_CHANGE = 0.10
# Fewer usable straight or side-gaze shots per eye than this give movements but no percentage.
# With one straight shot at a time, one sitting's percentage ranged from 92% to 106%.
DEFAULT_MIN_SHOTS_PER_EYE = 3


@dataclass(frozen=True)
class AbductionMovement:
    """How far each iris moved outward between straight and full side gaze.

    Movements are in iris widths, one per usable shot. ``right_percent_of_left`` compares the
    medians of the two eyes and does not depend on the iris width. It is ``None`` when either
    eye has too few usable straight or side-gaze shots to trust it. Skipped side-gaze shots had
    too much head turn, no visible iris edge, or inner corners that disagree with the straight
    shots.
    """

    right_movements: tuple[float, ...]
    left_movements: tuple[float, ...]
    right: float
    left: float
    right_percent_of_left: float | None
    straight_shots: int
    skipped_shots: int


def _between_corners(shot: FaceOnShot) -> float:
    """Distance between the inner corners, after checking that the shot has a usable scale."""
    between = math.hypot(
        shot.left_canthus.x - shot.right_canthus.x, shot.left_canthus.y - shot.right_canthus.y
    )
    if between <= 0.0 or shot.outer_width_px <= 0.0:
        raise ValueError("the inner corners and the outer corners must be distinct points")
    return between


def _corner_to_iris(shot: FaceOnShot, *, right_eye: bool) -> float | None:
    """Distance from inner corner to iris edge, as a share of the distance between corners.

    It is measured along the line joining the two inner corners, so a tilted head does not
    change it, and it is positive towards the ear.
    """
    own, other, edge = (
        (shot.right_canthus, shot.left_canthus, shot.right_iris_edge)
        if right_eye
        else (shot.left_canthus, shot.right_canthus, shot.left_iris_edge)
    )
    dx, dy = own.x - other.x, own.y - other.y
    if edge is None:
        return None
    return ((edge.x - own.x) * dx + (edge.y - own.y) * dy) / _between_corners(shot) ** 2


def compute_abduction_movement(
    straight: Sequence[FaceOnShot],
    right_gaze: Sequence[FaceOnShot],
    left_gaze: Sequence[FaceOnShot],
    *,
    max_yaw_change_deg: float = DEFAULT_MAX_YAW_CHANGE_DEG,
    min_shots_per_eye: int = DEFAULT_MIN_SHOTS_PER_EYE,
) -> AbductionMovement:
    """Measure each eye's outward movement in one sitting of face-on photos (#52).

    Movement is the corner-to-iris distance in full side gaze minus the median distance looking
    straight. The scale comes from the distance between the inner corners, never from the iris
    in side gaze, which looks narrower as the eye turns. Raises ``ValueError`` when an eye has
    no usable straight or side-gaze shot, or did not move outward.
    """
    if not math.isfinite(max_yaw_change_deg) or max_yaw_change_deg <= 0.0:
        raise ValueError("max_yaw_change_deg must be a finite positive number")
    if min_shots_per_eye < 1:
        raise ValueError("min_shots_per_eye must be at least 1")
    if not straight:
        raise ValueError("at least one straight-ahead shot is needed")

    if any(shot.iris_width_px <= 0.0 for shot in straight):
        raise ValueError("iris_width_px must be positive")
    iris_width = median(shot.iris_width_px / _between_corners(shot) for shot in straight)
    straight_scale = median(_between_corners(shot) / shot.outer_width_px for shot in straight)
    straight_yaw = median(shot.head_pose.yaw_deg for shot in straight)

    skipped = 0
    fewest_usable = len(straight)
    movements: list[tuple[float, ...]] = []
    for name, right_eye, shots in (("right", True, right_gaze), ("left", False, left_gaze)):
        base = [
            d for shot in straight if (d := _corner_to_iris(shot, right_eye=right_eye)) is not None
        ]
        if not base:
            raise ValueError(f"no straight-ahead shot shows the {name} iris edge")
        baseline = median(base)
        moved: list[float] = []
        for shot in shots:
            distance = _corner_to_iris(shot, right_eye=right_eye)
            scale = _between_corners(shot) / shot.outer_width_px
            if (
                distance is None
                or abs(shot.head_pose.yaw_deg - straight_yaw) > max_yaw_change_deg
                or abs(scale / straight_scale - 1.0) > _MAX_SCALE_CHANGE
            ):
                skipped += 1
                continue
            moved.append((distance - baseline) / iris_width)
        if not moved:
            raise ValueError(f"no usable shot of the {name} eye looking fully outward")
        if median(moved) <= 0.0:
            raise ValueError(f"the {name} eye did not move outward from the straight shots")
        movements.append(tuple(moved))
        fewest_usable = min(fewest_usable, len(base), len(moved))

    right, left = median(movements[0]), median(movements[1])
    enough = fewest_usable >= min_shots_per_eye
    return AbductionMovement(
        right_movements=movements[0],
        left_movements=movements[1],
        right=right,
        left=left,
        right_percent_of_left=100.0 * right / left if enough else None,
        straight_shots=len(straight),
        skipped_shots=skipped,
    )
