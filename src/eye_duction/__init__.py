"""Eye abduction measurement from time-series selfie images."""

from eye_duction.detector import (
    DetectionError,
    EyeDetectionResult,
    RightEyeDetector,
    calibrate_from_references,
    load_image_rgb,
    render_debug_overlay,
)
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
from eye_duction.metadata import (
    CaptureTimestamp,
    extract_capture_timestamp,
    list_image_files,
)
from eye_duction.plotting import (
    DEFAULT_FORECAST_DAYS,
    format_forecast_text,
    format_trend_summary,
    plot_timeline,
)
from eye_duction.trend import (
    ConfidenceBand,
    LinearTrend,
    ZeroCrossingForecast,
    fit_linear_trend,
    student_t_critical,
)

__all__ = [
    "DEFAULT_FORECAST_DAYS",
    "DEFAULT_STRAIGHT_AHEAD_RATIO",
    "Calibration",
    "CaptureTimestamp",
    "ConfidenceBand",
    "DetectionError",
    "DuctionMeasurement",
    "EyeDetectionResult",
    "EyeGeometry",
    "HeadPose",
    "LinearTrend",
    "Point2D",
    "RightEyeDetector",
    "ZeroCrossingForecast",
    "calibrate_from_references",
    "compute_duction_measurement",
    "extract_capture_timestamp",
    "extract_head_pose_euler",
    "fit_linear_trend",
    "format_forecast_text",
    "format_trend_summary",
    "list_image_files",
    "load_image_rgb",
    "plot_timeline",
    "render_debug_overlay",
    "student_t_critical",
]
