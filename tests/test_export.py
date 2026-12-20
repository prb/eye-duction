"""Tests for the Markdown export."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from eye_duction.cli import TimeSeriesRecord
from eye_duction.export import (
    BLOCK_END,
    BLOCK_START,
    DATA_FILENAME,
    chart_filename,
    export_markdown,
    main,
    note_filename,
    write_block,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
T0 = datetime(2026, 12, 15, 9, 42, tzinfo=UTC)
DAY = timedelta(days=1)
Pair = tuple[TimeSeriesRecord, TimeSeriesRecord]


def _photo(name: str, yaw: float, score: float | None = 1.2, at: datetime = T0) -> Pair:
    """Right- and left-eye records for a photo; `score=None` means it could not be measured."""

    def _rec(is_right: bool) -> TimeSeriesRecord:
        turned_for = is_right == (yaw > 0)
        ok = turned_for and score is not None
        return TimeSeriesRecord(
            timestamp=at,
            timestamp_source="filename",
            filename=name,
            status="ok" if ok else "skipped",
            error="" if ok else "head pitched",
            score=score if ok else None,
            score_raw=score if ok else None,
            pupil_rel_pos=None,
            conjunctiva_score=None,
            lateral_sclera_px=None,
            lateral_sclera_ratio=None,
            lateral_sclera_area_ratio=None,
            eye_width_px=120.0,
            iris_radius_px=None,
            head_yaw_deg=yaw,
            head_pitch_deg=0.0,
            head_roll_deg=None,
            full_face=None,
            pupil_refined=None,
            iris_refined=None,
            lateral_canthus_refined=None,
            medial_canthus_refined=None,
            mode="sideways",
            eye="right" if is_right else "left",
            conjunctiva_gap_mm=score if ok else None,
        )

    return _rec(True), _rec(False)


def _export(out: Path, *photos: Pair) -> dict[str, str]:
    results = export_markdown([p[0] for p in photos], [p[1] for p in photos], out)
    return {path.name: result for path, result in results}


SITTINGS = (
    _photo("secret-a.jpg", 30.0, 1.0, T0 - DAY),
    _photo("secret-b.jpg", 45.0, 1.5),
    _photo("secret-c.jpg", 28.0, 1.1),
    _photo("secret-d.jpg", -30.0, None),
)


def _rows(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("| ")][2:]


def test_data_table_has_a_row_per_sitting_and_eye_newest_first(tmp_path: Path) -> None:
    _export(tmp_path, *SITTINGS)
    assert _rows((tmp_path / DATA_FILENAME).read_text(encoding="utf-8")) == [
        "| 2026-12-15 | right | 2 of 2 | 28-45° | 1.3 (1.1-1.5) | 1.3 (1.1-1.5) | steep turn |",
        "| 2026-12-15 | left | 0 of 1 | - | - | - |  |",
        "| 2026-12-14 | right | 1 of 1 | 30° | 1.0 | 1.0 |  |",
        "| 2026-12-14 | left | 0 of 0 | - | - | - |  |",
    ]


def test_note_covers_latest_sitting_ordered_by_head_turn(tmp_path: Path) -> None:
    _export(tmp_path, *SITTINGS)
    text = (tmp_path / note_filename(T0.date())).read_text(encoding="utf-8")
    assert text.startswith("---\ndate: 2026-12-15\n")
    assert _rows(text) == [
        "| right | 28° | 1.1 | 1.1 | 09:42 |  |",
        "| right | 45° | 1.5 | 1.5 | 09:42 | steep turn |",
    ]
    assert "1 more photo could not be measured." in text
    assert f"]({chart_filename('right')})" in text
    assert chart_filename("left") not in text  # nothing measured, so no chart to embed
    assert (tmp_path / chart_filename("right")).is_file()
    assert not (tmp_path / note_filename((T0 - DAY).date())).exists()


def test_rerun_is_stable_and_later_photos_update_the_note(tmp_path: Path) -> None:
    _export(tmp_path, *SITTINGS)
    note = tmp_path / note_filename(T0.date())
    with note.open("a", encoding="utf-8") as f:
        f.write("Ran 7 miles.\n")
    again = _export(tmp_path, *SITTINGS)
    assert again[note.name] == again[DATA_FILENAME] == "unchanged"

    later = _photo("secret-e.jpg", -31.0, 0.4, T0 + timedelta(minutes=10))
    assert _export(tmp_path, *SITTINGS, later)[note.name] == "updated"
    text = note.read_text(encoding="utf-8")
    assert "| left | 31° | 0.4 | 0.4 | 09:52 |" in text
    assert text.endswith("## Notes\n\nRan 7 miles.\n")


def test_no_usable_photos_still_exports(tmp_path: Path) -> None:
    results = _export(tmp_path, _photo("x.jpg", 30.0, None))
    assert set(results) == {DATA_FILENAME, note_filename(T0.date())}
    assert "No photos could be measured." in (tmp_path / note_filename(T0.date())).read_text(
        encoding="utf-8"
    )


def test_every_exported_note_says_it_is_not_a_medical_device(tmp_path: Path) -> None:
    _export(tmp_path, *SITTINGS)
    notes = list(tmp_path.glob("*.md"))
    assert len(notes) == 2
    for note in notes:
        assert "Not a medical device" in note.read_text(encoding="utf-8")


def test_trend_export_notes_what_intervals_include(tmp_path: Path) -> None:
    from eye_duction.plotting import TREND_INTERVAL_NOTE

    _export(tmp_path, *SITTINGS)
    note = tmp_path / note_filename(T0.date())
    assert TREND_INTERVAL_NOTE not in note.read_text(encoding="utf-8")

    # Single sitting with --trend draws no curve, so the note must not describe trend bands.
    single_dir = tmp_path / "single"
    one_day = SITTINGS[1:]
    export_markdown(
        [p[0] for p in one_day],
        [p[1] for p in one_day],
        single_dir,
        include_trend=True,
    )
    assert TREND_INTERVAL_NOTE not in (single_dir / note_filename(T0.date())).read_text(
        encoding="utf-8"
    )

    export_markdown(
        [p[0] for p in SITTINGS],
        [p[1] for p in SITTINGS],
        tmp_path,
        include_trend=True,
    )
    assert TREND_INTERVAL_NOTE in note.read_text(encoding="utf-8")


def test_export_contains_no_photo_names_or_paths(tmp_path: Path) -> None:
    _export(tmp_path, *SITTINGS)
    for path in tmp_path.iterdir():
        data = path.read_bytes()
        assert b"secret" not in data
        assert str(tmp_path).encode() not in data


@pytest.mark.parametrize(
    "content",
    [
        "my own note\n",
        f"{BLOCK_START}\nno end\n",
        f"{BLOCK_END}\n{BLOCK_START}\n",
        f"{BLOCK_START}\n{BLOCK_END}\n{BLOCK_START}\n{BLOCK_END}\n",
    ],
)
def test_file_without_well_formed_markers_is_left_alone(tmp_path: Path, content: str) -> None:
    path = tmp_path / "note.md"
    path.write_text(content, encoding="utf-8")
    assert write_block(path, "new", before="x") == "kept"
    assert path.read_text(encoding="utf-8") == content


_prose = st.text(alphabet=st.characters(codec="utf-8", exclude_characters="<"), max_size=60)


@given(before=_prose, after=_prose)
def test_text_outside_the_block_is_preserved_exactly(
    tmp_path_factory: pytest.TempPathFactory, before: str, after: str
) -> None:
    path = tmp_path_factory.mktemp("note") / "note.md"
    path.write_bytes(f"{before}{BLOCK_START}old{BLOCK_END}{after}".encode())
    assert write_block(path, "new", before="unused") == "updated"
    content = path.read_bytes().decode()
    assert content.startswith(f"{before}{BLOCK_START}")
    assert content.endswith(f"{BLOCK_END}{after}")
    assert "new" in content
    assert "old" not in content.removeprefix(before).removesuffix(after)
    assert write_block(path, "new", before="unused") == "unchanged"


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    photos, out = tmp_path / "photos", tmp_path / "vault" / "eyes"
    photos.mkdir()
    assert main([str(photos), str(out)]) == 1
    assert main([str(tmp_path / "missing"), str(out)]) == 1
    assert not out.exists()
    with pytest.raises(SystemExit):
        main([str(photos), str(photos)])

    shutil.copy(FIXTURES_DIR / "IMG_5100.png", photos / "face.png")
    args = [str(photos), str(out), "--reference-dir", str(tmp_path / "none")]
    capsys.readouterr()
    assert main(args) == 0
    assert "Created: " in capsys.readouterr().out
    (out / DATA_FILENAME).write_text("mine\n", encoding="utf-8")
    assert main(args) == 0
    assert "Left alone: " in capsys.readouterr().out
