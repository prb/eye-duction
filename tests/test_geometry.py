"""Unit and Hypothesis property-based tests for eye abduction geometry."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from eye_duction.geometry import (
    MAX_SCORE,
    MEAN_CORNEAL_DIAMETER_MM,
    MIN_SCORE,
    Calibration,
    EyeGeometry,
    FaceOnShot,
    HeadPose,
    Point2D,
    compute_abduction_movement,
    compute_duction_measurement,
    compute_sideways_measurement,
    extract_head_pose_euler,
)

_FINITE_COORD = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
_EYE_WIDTH = st.floats(min_value=20.0, max_value=2000.0, allow_nan=False, allow_infinity=False)
_ANGLE = st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False)
_STRAIGHT_RATIO = st.floats(min_value=0.4, max_value=0.65, allow_nan=False, allow_infinity=False)


def _make_geometry(
    lat: Point2D,
    eye_width: float,
    angle: float,
    pupil_rel: float,
    iris_rel_radius: float,
    perp_offset: float = 0.0,
) -> EyeGeometry:
    ux, uy = math.cos(angle), math.sin(angle)
    nx, ny = -uy, ux
    med = Point2D(lat.x + eye_width * ux, lat.y + eye_width * uy)
    p_dist = pupil_rel * eye_width
    pup = Point2D(lat.x + p_dist * ux + perp_offset * nx, lat.y + p_dist * uy + perp_offset * ny)
    iris_r = iris_rel_radius * eye_width
    return EyeGeometry(
        lateral_canthus=lat,
        medial_canthus=med,
        pupil_center=pup,
        pupil_radius=iris_r * 0.25,
        iris_center=pup,
        iris_radius=iris_r,
    )


def _rotate_point(pt: Point2D, theta: float) -> Point2D:
    c, s = math.cos(theta), math.sin(theta)
    return Point2D(pt.x * c - pt.y * s, pt.x * s + pt.y * c)


@given(
    lat_x=_FINITE_COORD,
    lat_y=_FINITE_COORD,
    eye_width=_EYE_WIDTH,
    angle=_ANGLE,
    iris_rel=st.floats(min_value=0.05, max_value=0.30, allow_nan=False, allow_infinity=False),
    pupil_rel=st.floats(min_value=-0.2, max_value=1.2, allow_nan=False, allow_infinity=False),
    tx=_FINITE_COORD,
    ty=_FINITE_COORD,
    straight_ratio=_STRAIGHT_RATIO,
)
def test_translation_invariance(
    lat_x: float,
    lat_y: float,
    eye_width: float,
    angle: float,
    iris_rel: float,
    pupil_rel: float,
    tx: float,
    ty: float,
    straight_ratio: float,
) -> None:
    """Translating all eye landmarks by (tx, ty) preserves all measurements."""
    geom = _make_geometry(Point2D(lat_x, lat_y), eye_width, angle, pupil_rel, iris_rel)
    shifted = EyeGeometry(
        lateral_canthus=Point2D(geom.lateral_canthus.x + tx, geom.lateral_canthus.y + ty),
        medial_canthus=Point2D(geom.medial_canthus.x + tx, geom.medial_canthus.y + ty),
        pupil_center=Point2D(geom.pupil_center.x + tx, geom.pupil_center.y + ty),
        pupil_radius=geom.pupil_radius,
        iris_center=Point2D(geom.iris_center.x + tx, geom.iris_center.y + ty),
        iris_radius=geom.iris_radius,
    )
    m1 = compute_duction_measurement(geom, straight_ahead_ratio=straight_ratio)
    m2 = compute_duction_measurement(shifted, straight_ahead_ratio=straight_ratio)

    assert math.isclose(m1.score, m2.score, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.score_raw, m2.score_raw, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.pupil_rel_pos, m2.pupil_rel_pos, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(
        m1.lateral_sclera_ratio, m2.lateral_sclera_ratio, rel_tol=1e-9, abs_tol=1e-9
    )


@given(
    lat_x=_FINITE_COORD,
    lat_y=_FINITE_COORD,
    eye_width=_EYE_WIDTH,
    angle=_ANGLE,
    iris_rel=st.floats(min_value=0.05, max_value=0.30, allow_nan=False, allow_infinity=False),
    pupil_rel=st.floats(min_value=-0.2, max_value=1.2, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
    straight_ratio=_STRAIGHT_RATIO,
)
def test_scale_invariance(
    lat_x: float,
    lat_y: float,
    eye_width: float,
    angle: float,
    iris_rel: float,
    pupil_rel: float,
    scale: float,
    straight_ratio: float,
) -> None:
    """Uniformly scaling image resolution preserves normalized ratios and scores."""
    geom = _make_geometry(Point2D(lat_x, lat_y), eye_width, angle, pupil_rel, iris_rel)
    scaled = EyeGeometry(
        lateral_canthus=Point2D(geom.lateral_canthus.x * scale, geom.lateral_canthus.y * scale),
        medial_canthus=Point2D(geom.medial_canthus.x * scale, geom.medial_canthus.y * scale),
        pupil_center=Point2D(geom.pupil_center.x * scale, geom.pupil_center.y * scale),
        pupil_radius=geom.pupil_radius * scale,
        iris_center=Point2D(geom.iris_center.x * scale, geom.iris_center.y * scale),
        iris_radius=geom.iris_radius * scale,
    )
    m1 = compute_duction_measurement(geom, straight_ahead_ratio=straight_ratio)
    m2 = compute_duction_measurement(scaled, straight_ahead_ratio=straight_ratio)

    assert math.isclose(m1.score, m2.score, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.score_raw, m2.score_raw, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.pupil_rel_pos, m2.pupil_rel_pos, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.eye_width_px * scale, m2.eye_width_px, rel_tol=1e-9, abs_tol=1e-9)


@given(
    lat_x=_FINITE_COORD,
    lat_y=_FINITE_COORD,
    eye_width=_EYE_WIDTH,
    angle=_ANGLE,
    rot=_ANGLE,
    iris_rel=st.floats(min_value=0.05, max_value=0.30, allow_nan=False, allow_infinity=False),
    pupil_rel=st.floats(min_value=-0.2, max_value=1.2, allow_nan=False, allow_infinity=False),
    straight_ratio=_STRAIGHT_RATIO,
)
def test_rotation_invariance(
    lat_x: float,
    lat_y: float,
    eye_width: float,
    angle: float,
    rot: float,
    iris_rel: float,
    pupil_rel: float,
    straight_ratio: float,
) -> None:
    """Head roll (2D rotation) does not change any computed duction metrics."""
    geom = _make_geometry(Point2D(lat_x, lat_y), eye_width, angle, pupil_rel, iris_rel)
    rotated = EyeGeometry(
        lateral_canthus=_rotate_point(geom.lateral_canthus, rot),
        medial_canthus=_rotate_point(geom.medial_canthus, rot),
        pupil_center=_rotate_point(geom.pupil_center, rot),
        pupil_radius=geom.pupil_radius,
        iris_center=_rotate_point(geom.iris_center, rot),
        iris_radius=geom.iris_radius,
    )
    m1 = compute_duction_measurement(geom, straight_ahead_ratio=straight_ratio)
    m2 = compute_duction_measurement(rotated, straight_ahead_ratio=straight_ratio)

    assert math.isclose(m1.score, m2.score, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.score_raw, m2.score_raw, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.pupil_rel_pos, m2.pupil_rel_pos, rel_tol=1e-9, abs_tol=1e-9)


@given(
    eye_width=_EYE_WIDTH,
    angle=_ANGLE,
    iris_rel=st.floats(min_value=0.05, max_value=0.30, allow_nan=False, allow_infinity=False),
    straight_ratio=_STRAIGHT_RATIO,
)
def test_boundary_anchors(
    eye_width: float,
    angle: float,
    iris_rel: float,
    straight_ratio: float,
) -> None:
    """Score is 0 when iris touches lateral canthus and 4 when pointing straight forward."""
    buried = _make_geometry(Point2D(0.0, 0.0), eye_width, angle, iris_rel, iris_rel)
    straight = _make_geometry(Point2D(0.0, 0.0), eye_width, angle, straight_ratio, iris_rel)

    m_buried = compute_duction_measurement(buried, straight_ahead_ratio=straight_ratio)
    m_straight = compute_duction_measurement(straight, straight_ahead_ratio=straight_ratio)

    assert math.isclose(m_buried.score, 0.0, abs_tol=1e-9)
    assert math.isclose(m_buried.score_raw, 0.0, abs_tol=1e-9)
    assert math.isclose(m_buried.lateral_sclera_px, 0.0, abs_tol=1e-9)

    assert math.isclose(m_straight.score, 4.0, abs_tol=1e-9)
    assert math.isclose(m_straight.score_raw, 4.0, abs_tol=1e-9)


@given(
    eye_width=_EYE_WIDTH,
    iris_rel=st.floats(min_value=0.05, max_value=0.30, allow_nan=False, allow_infinity=False),
    p1=st.floats(min_value=-0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    dp=st.floats(min_value=1e-4, max_value=0.5, allow_nan=False, allow_infinity=False),
    straight_ratio=_STRAIGHT_RATIO,
)
def test_monotonicity_and_bounds(
    eye_width: float,
    iris_rel: float,
    p1: float,
    dp: float,
    straight_ratio: float,
) -> None:
    """Moving pupil away from lateral canthus strictly increases score_raw and stays in [0, 4]."""
    g1 = _make_geometry(Point2D(0.0, 0.0), eye_width, 0.0, p1, iris_rel)
    g2 = _make_geometry(Point2D(0.0, 0.0), eye_width, 0.0, p1 + dp, iris_rel)

    m1 = compute_duction_measurement(g1, straight_ahead_ratio=straight_ratio)
    m2 = compute_duction_measurement(g2, straight_ahead_ratio=straight_ratio)

    assert m1.score_raw < m2.score_raw
    assert 0.0 <= m1.score <= m2.score <= 4.0


def test_invalid_geometry_raises() -> None:
    """Invalid eye parameters raise ValueError."""
    same_corner = EyeGeometry(
        lateral_canthus=Point2D(10.0, 10.0),
        medial_canthus=Point2D(10.0, 10.0),
        pupil_center=Point2D(10.0, 10.0),
        pupil_radius=5.0,
        iris_center=Point2D(10.0, 10.0),
        iris_radius=15.0,
    )
    with pytest.raises(ValueError, match="distinct"):
        compute_duction_measurement(same_corner)

    oversized_iris = EyeGeometry(
        lateral_canthus=Point2D(0.0, 0.0),
        medial_canthus=Point2D(100.0, 0.0),
        pupil_center=Point2D(50.0, 0.0),
        pupil_radius=10.0,
        iris_center=Point2D(50.0, 0.0),
        iris_radius=55.0,
    )
    with pytest.raises(ValueError, match="zero anchor"):
        compute_duction_measurement(oversized_iris)


@given(
    eye_width=_EYE_WIDTH,
    buried_pos=st.floats(min_value=0.05, max_value=0.20, allow_nan=False, allow_infinity=False),
    straight_pos=st.floats(min_value=0.35, max_value=0.60, allow_nan=False, allow_infinity=False),
    straight_sclera=st.floats(
        min_value=0.10, max_value=0.35, allow_nan=False, allow_infinity=False
    ),
)
def test_calibration_anchor_properties(
    eye_width: float,
    buried_pos: float,
    straight_pos: float,
    straight_sclera: float,
) -> None:
    """Calibrated pupil_score hits 0 at buried_pos and 4 at straight_pos."""
    cal = Calibration(
        straight_ahead_ratio=straight_pos,
        straight_sclera_ratio=straight_sclera,
        buried_pupil_ratio=buried_pos,
    )
    g_buried = _make_geometry(Point2D(0.0, 0.0), eye_width, 0.0, buried_pos, 0.18)
    g_straight = _make_geometry(Point2D(0.0, 0.0), eye_width, 0.0, straight_pos, 0.18)

    m_buried = compute_duction_measurement(g_buried, calibration=cal)
    m_straight = compute_duction_measurement(g_straight, calibration=cal)

    assert math.isclose(m_buried.score, 0.0, abs_tol=1e-9)
    assert math.isclose(m_buried.score_raw, 0.0, abs_tol=1e-9)
    assert math.isclose(m_straight.score, 4.0, abs_tol=1e-9)
    assert math.isclose(m_straight.score_raw, 4.0, abs_tol=1e-9)


@given(
    yaw_deg=st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    pitch_deg=st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    roll_deg=st.floats(min_value=-175.0, max_value=175.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_extract_head_pose_euler_roundtrip(
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    scale: float,
) -> None:
    """ZYX Euler decomposition recovers (yaw, pitch, roll) accurately even with uniform scaling."""
    cx, sx = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cz, sz = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    # R = R_z(roll) @ R_y(yaw) @ R_x(pitch), scaled by `scale` and embedded in a 4x4 affine matrix
    mat = [
        [
            scale * (cz * cy),
            scale * (cz * sy * sx - sz * cx),
            scale * (cz * sy * cx + sz * sx),
            12.0,
        ],
        [
            scale * (sz * cy),
            scale * (sz * sy * sx + cz * cx),
            scale * (sz * sy * cx - cz * sx),
            -5.0,
        ],
        [scale * (-sy), scale * (cy * sx), scale * (cy * cx), 40.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    pose = extract_head_pose_euler(mat)
    assert math.isclose(pose.yaw_deg, yaw_deg, abs_tol=1e-6)
    assert math.isclose(pose.pitch_deg, pitch_deg, abs_tol=1e-6)
    assert math.isclose(pose.roll_deg, roll_deg, abs_tol=1e-6)


def test_extract_head_pose_identity_and_validation() -> None:
    """Identity matrix gives zero angles; malformed or degenerate matrices raise ValueError."""
    eye4 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    pose = extract_head_pose_euler(eye4)
    assert pose.yaw_deg == 0.0
    assert pose.pitch_deg == 0.0
    assert pose.roll_deg == 0.0

    with pytest.raises(ValueError, match="3x3"):
        extract_head_pose_euler([[1.0, 0.0], [0.0, 1.0]])

    with pytest.raises(ValueError, match="degenerate"):
        extract_head_pose_euler([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    with pytest.raises(ValueError, match="non-finite"):
        extract_head_pose_euler([[float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


@given(
    gap_px=st.floats(min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    iris_r=st.floats(min_value=5.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.2, max_value=5.0, allow_nan=False, allow_infinity=False),
    baseline=st.floats(min_value=0.15, max_value=0.80, allow_nan=False, allow_infinity=False),
)
def test_sideways_measurement_scale_invariance_and_bounds(
    gap_px: float,
    iris_r: float,
    scale: float,
    baseline: float,
) -> None:
    """Scaling gap_px and iris_radius_px identically leaves gap/(2r), mm, and score invariant."""
    m1 = compute_sideways_measurement(
        gap_px, iris_r, valid_rays=7, total_rays=9, straight_gap_over_2r=baseline
    )
    m2 = compute_sideways_measurement(
        gap_px * scale, iris_r * scale, valid_rays=7, total_rays=9, straight_gap_over_2r=baseline
    )

    assert math.isclose(m1.gap_over_2r, m2.gap_over_2r, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(m1.est_mm, m2.est_mm, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(m1.score_raw, m2.score_raw, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(m1.score, m2.score, rel_tol=1e-9, abs_tol=1e-12)
    assert MIN_SCORE <= m1.score <= MAX_SCORE
    assert math.isclose(m1.est_mm, MEAN_CORNEAL_DIAMETER_MM * m1.gap_over_2r, rel_tol=1e-9)


@given(
    iris_r=st.floats(min_value=10.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    baseline=st.floats(min_value=0.20, max_value=0.60, allow_nan=False, allow_infinity=False),
    gap1=st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    gap2=st.floats(min_value=0.0, max_value=60.0, allow_nan=False, allow_infinity=False),
)
def test_sideways_measurement_anchors_and_monotonicity(
    iris_r: float,
    baseline: float,
    gap1: float,
    gap2: float,
) -> None:
    """Sideways score is 0 at gap=0, 4 at gap=baseline*2r, and monotonic in gap_px."""
    m_zero = compute_sideways_measurement(0.0, iris_r, straight_gap_over_2r=baseline)
    assert m_zero.score == 0.0
    assert m_zero.est_mm == 0.0

    m_straight = compute_sideways_measurement(
        baseline * 2.0 * iris_r, iris_r, straight_gap_over_2r=baseline
    )
    assert math.isclose(m_straight.score, MAX_SCORE, abs_tol=1e-9)
    assert math.isclose(m_straight.score_raw, MAX_SCORE, abs_tol=1e-9)

    lo, hi = (gap1, gap2) if gap1 <= gap2 else (gap2, gap1)
    m_lo = compute_sideways_measurement(lo, iris_r, straight_gap_over_2r=baseline)
    m_hi = compute_sideways_measurement(hi, iris_r, straight_gap_over_2r=baseline)
    assert m_lo.score <= m_hi.score + 1e-12
    assert m_lo.est_mm <= m_hi.est_mm + 1e-12


def test_sideways_measurement_validation() -> None:
    """Invalid sideways inputs raise ValueError."""
    with pytest.raises(ValueError, match="gap_px"):
        compute_sideways_measurement(-1.0, 25.0)
    with pytest.raises(ValueError, match="iris_radius_px"):
        compute_sideways_measurement(5.0, 0.0)
    with pytest.raises(ValueError, match="valid_rays"):
        compute_sideways_measurement(5.0, 25.0, valid_rays=10, total_rays=9)
    with pytest.raises(ValueError, match="straight_gap_over_2r"):
        compute_sideways_measurement(5.0, 25.0, straight_gap_over_2r=0.0)


def _face_on_shot(
    right_mm: float | None,
    left_mm: float | None,
    *,
    yaw: float = 0.0,
    roll_deg: float = 0.0,
    px_per_mm: float = 10.0,
) -> FaceOnShot:
    """Draw a face with inner corners 32 mm apart and the given corner-to-iris distances."""
    c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))

    def at(x_mm: float, y_mm: float) -> Point2D:
        x, y = x_mm * px_per_mm, y_mm * px_per_mm
        return Point2D(500.0 + c * x - s * y, 400.0 + s * x + c * y)

    return FaceOnShot(
        right_canthus=at(-16.0, 0.0),
        left_canthus=at(16.0, 0.0),
        right_iris_edge=None if right_mm is None else at(-16.0 - right_mm, -2.0),
        left_iris_edge=None if left_mm is None else at(16.0 + left_mm, -2.0),
        iris_width_px=11.7 * px_per_mm,
        outer_width_px=96.0 * px_per_mm,
        head_pose=HeadPose(yaw_deg=yaw, pitch_deg=0.0, roll_deg=roll_deg),
    )


@given(
    right=st.floats(min_value=2.0, max_value=14.0),
    left=st.floats(min_value=2.0, max_value=14.0),
    roll=st.floats(min_value=-15.0, max_value=15.0),
    zoom=st.floats(min_value=3.0, max_value=30.0),
)
def test_abduction_movement_ignores_head_tilt_and_distance(
    right: float, left: float, roll: float, zoom: float
) -> None:
    """Known movements are recovered when side shots are tilted and at another distance."""
    result = compute_abduction_movement(
        [_face_on_shot(9.0, 8.0)],
        [_face_on_shot(9.0 + right, None, roll_deg=roll, px_per_mm=zoom)],
        [_face_on_shot(None, 8.0 + left, roll_deg=-roll, px_per_mm=zoom)],
        min_shots_per_eye=1,
    )
    assert result.right == pytest.approx(right / 11.7)
    assert result.left == pytest.approx(left / 11.7)
    assert result.right_percent_of_left == pytest.approx(100.0 * right / left)
    assert result.skipped_shots == 0


def test_abduction_movement_uses_medians_and_skips_unusable_shots() -> None:
    """One bad straight or side shot does not move the result; turned heads are skipped."""
    result = compute_abduction_movement(
        [
            _face_on_shot(9.0, 9.0, yaw=2.0),
            _face_on_shot(9.0, 9.0),
            _face_on_shot(9.0, 9.0),
            _face_on_shot(30.0, None),
        ],
        [
            _face_on_shot(18.0, None),
            _face_on_shot(18.2, None, yaw=7.9),
            _face_on_shot(12.0, None),
            _face_on_shot(25.0, None, yaw=8.1),
        ],
        [
            _face_on_shot(None, 19.0),
            _face_on_shot(None, None),
            _face_on_shot(None, 19.1),
            _face_on_shot(None, 18.0),
        ],
    )
    assert result.straight_shots == 4
    assert result.skipped_shots == 2
    assert len(result.right_movements) == 3
    assert result.right == pytest.approx(9.0 / 11.7)
    assert result.right_percent_of_left == pytest.approx(90.0)


def test_abduction_movement_skips_shots_with_misplaced_corners() -> None:
    """Inner corners found too close together would inflate the movement, so the shot is out."""
    good = _face_on_shot(18.0, None)
    nudged = replace(good, left_canthus=Point2D(good.left_canthus.x - 50.0, good.left_canthus.y))
    straight, left = [_face_on_shot(9.0, 9.0)], [_face_on_shot(None, 18.0)]
    result = compute_abduction_movement(straight, [good, nudged], left)
    assert result.right_movements == pytest.approx([9.0 / 11.7])
    assert result.skipped_shots == 1
    with pytest.raises(ValueError, match="no usable shot of the right eye"):
        compute_abduction_movement(straight, [nudged], left)


def test_abduction_movement_needs_three_shots_per_eye_for_a_percentage() -> None:
    """With too few shots for either eye, the movements are reported without a percentage."""
    straight = [_face_on_shot(9.0, 9.0)] * 3
    right, left = _face_on_shot(18.0, None), _face_on_shot(None, 19.0)
    full = compute_abduction_movement(straight, [right] * 3, [left] * 3)
    assert full.right_percent_of_left == pytest.approx(90.0)
    for n_right, n_left in ((2, 3), (3, 2), (1, 1)):
        few = compute_abduction_movement(straight, [right] * n_right, [left] * n_left)
        assert few.right_percent_of_left is None
        assert few.right == pytest.approx(9.0 / 11.7)
    turned = _face_on_shot(18.0, None, yaw=20.0)
    skipped = compute_abduction_movement(straight, [right, right, turned], [left] * 3)
    assert skipped.right_percent_of_left is None

    # Straight shots set the baseline for both eyes, so they need the same minimum.
    one_eye_hidden = [*straight[:2], _face_on_shot(9.0, None)]
    for too_few in (straight[:1], straight[:2], one_eye_hidden):
        assert (
            compute_abduction_movement(too_few, [right] * 3, [left] * 3).right_percent_of_left
            is None
        )


def test_abduction_movement_validation() -> None:
    """Sittings that cannot give a meaningful percentage raise a clear error."""
    straight, right, left = (
        [_face_on_shot(9.0, 9.0)],
        [_face_on_shot(18.0, None)],
        [_face_on_shot(None, 18.0)],
    )
    with pytest.raises(ValueError, match="straight-ahead shot is needed"):
        compute_abduction_movement([], right, left)
    with pytest.raises(ValueError, match="shows the left iris edge"):
        compute_abduction_movement([_face_on_shot(9.0, None)], right, left)
    with pytest.raises(ValueError, match="no usable shot of the right eye"):
        compute_abduction_movement(straight, [], left)
    with pytest.raises(ValueError, match="no usable shot of the left eye"):
        compute_abduction_movement(straight, right, [_face_on_shot(None, 18.0, yaw=20.0)])
    with pytest.raises(ValueError, match="right eye did not move outward"):
        compute_abduction_movement(straight, [_face_on_shot(8.0, None)], left)
    with pytest.raises(ValueError, match="min_shots_per_eye"):
        compute_abduction_movement(straight, right, left, min_shots_per_eye=0)
    with pytest.raises(ValueError, match="iris_width_px"):
        compute_abduction_movement([replace(straight[0], iris_width_px=0.0)], right, left)
    with pytest.raises(ValueError, match="max_yaw_change_deg"):
        compute_abduction_movement(straight, right, left, max_yaw_change_deg=0.0)
    same = replace(straight[0], left_canthus=straight[0].right_canthus)
    with pytest.raises(ValueError, match="distinct"):
        compute_abduction_movement([same], right, left)
    with pytest.raises(ValueError, match="distinct"):
        compute_abduction_movement(
            straight, [replace(right[0], left_canthus=right[0].right_canthus)], left
        )
