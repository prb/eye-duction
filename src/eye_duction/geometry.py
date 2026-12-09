"""Pure geometric calculations for eye abduction (duction) scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

MAX_SCORE = 4.0
MIN_SCORE = 0.0
DEFAULT_STRAIGHT_AHEAD_RATIO = 0.5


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
    """Subject-specific reference calibration anchors for 0-4 axial pupil scoring.

    - straight_ahead_ratio: normalized pupil position (p / W) along L -> M when looking
      straight forward (score = 4.0; measured from STRAIGHT reference photo).
    - buried_pupil_ratio: normalized pupil position (p / W) at full abduction (score = 0.0;
      measured from a mirrored OTHER_EYE reference photo). When None, defaults per-image to
      iris_radius / W (iris edge flush with the lateral canthus).
    - straight_sclera_ratio: optional visible lateral conjunctiva ratio (s / W) when looking
      straight forward, used for the secondary conjunctiva_score metric.
    """

    straight_ahead_ratio: float = DEFAULT_STRAIGHT_AHEAD_RATIO
    buried_pupil_ratio: float | None = None
    straight_sclera_ratio: float | None = None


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
