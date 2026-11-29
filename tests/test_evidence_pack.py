"""Evidence pack export tests (no live network, no HOIC)."""

import json
import zipfile

import pytest
from pathlib import Path

from judge.core.models import AnalysisResult, AnomalyEvent, Modality
from judge.reporting.evidence_pack import (
    PACK_SCHEMA_VERSION,
    SiteCoordinateError,
    export_evidence_pack,
    write_shapes_catalog,
)
from judge.__main__ import build_parser, main


def _sample_result() -> AnalysisResult:
    ev = AnomalyEvent(
        event_id="abc123",
        modality=Modality.VIDEO,
        start_time=12.4,
        duration=0.5,
        score=7.2,
        peak_score=9.1,
        features={"mean_flow": 1.2},
        description="kinematic transient",
        file_path="missing_clip.mp4",
        frame_start=10,
        frame_end=20,
        tags=["cross-modal"],
        shape_description="blob",
        geometry={"bbox": [1, 2, 3, 4], "area": 12.0, "aspect_ratio": 0.75, "centroid": [2.5, 4.0]},
    )
    audio = AnomalyEvent(
        event_id="aud9",
        modality=Modality.AUDIO,
        start_time=12.5,
        duration=0.2,
        score=5.0,
        peak_score=5.5,
        features={},
        description="onset",
        file_path="missing.wav",
        tags=["cross-modal"],
    )
    return AnalysisResult(
        session_id="sess-pack",
        files_processed=["missing_clip.mp4", "missing.wav"],
        events=[ev, audio],
        modality_stats={"video": {"event_count": 1, "max_score": 7.2}},
        parameters={"sensitivity": 0.5},
        duration_seconds=42.0,
        notes=["fixture"],
    )


def test_write_shapes_catalog(tmp_path):
    result = _sample_result()
    path = tmp_path / "shapes.csv"
    n = write_shapes_catalog(result.events, path)
    assert n == 1
    text = path.read_text(encoding="utf-8")
    assert "event_id" in text
    assert "abc123" in text
    assert "blob" in text


def test_export_pack_zip_and_rift_schema(tmp_path):
    result = _sample_result()
    out = tmp_path / "field_pack.zip"
    pack = export_evidence_pack(
        result,
        out,
        default_lat=37.77,
        default_lon=-122.42,
        include_clips=True,
        as_zip=True,
    )
    assert pack.zip_path is not None and pack.zip_path.is_file()
    assert pack.report_json.is_file()
    assert pack.shapes_csv.is_file()
    assert pack.readme.is_file()
    assert pack.manifest_json.is_file()
    assert pack.clips_exported == 0
    assert any("missing source" in s for s in pack.clips_skipped)

    data = json.loads(pack.report_json.read_text(encoding="utf-8"))
    # Rift is_judge_report / import_judge_report expectations
    assert data["session_id"] == "sess-pack"
    assert isinstance(data["events"], list) and data["events"]
    assert data["events"][0]["modality"] == "video"
    assert "file_path" in data["events"][0]
    assert "event_id" in data["events"][0]

    manifest = json.loads(pack.manifest_json.read_text(encoding="utf-8"))
    assert manifest["schema"] == "judge.evidence_pack"
    assert manifest["schema_version"] == PACK_SCHEMA_VERSION
    assert manifest["rift_import_file"] == "report.json"
    assert manifest["default_lat"] == 37.77
    assert manifest["local_only"] is True

    readme = pack.readme.read_text(encoding="utf-8")
    assert "37.77" in readme
    assert "report.json" in readme
    assert "Local-only" in readme

    with zipfile.ZipFile(pack.zip_path) as zf:
        names = set(zf.namelist())
    assert "report.json" in names
    assert "shapes.csv" in names
    assert "README.md" in names
    assert "pack_manifest.json" in names


def test_export_pack_dir_no_clips(tmp_path):
    result = _sample_result()
    out = tmp_path / "pack_dir"
    pack = export_evidence_pack(result, out, include_clips=False, as_zip=False)
    assert pack.zip_path is None
    assert pack.pack_dir.is_dir()
    assert pack.clips_exported == 0
    assert pack.clips_skipped == []


def test_cli_evidence_pack_parser():
    parser = build_parser()
    args = parser.parse_args(
        ["evidence-pack", "reports/demo.json", "-o", "out/pack.zip", "--lat", "40.7", "--lon", "-74.0", "--no-clips"]
    )
    assert args.command == "evidence-pack"
    assert args.report == "reports/demo.json"
    assert args.output == "out/pack.zip"
    assert args.lat == 40.7
    assert args.lon == -74.0
    assert args.no_clips is True


def test_export_refuses_non_pack_directory(tmp_path):
    result = _sample_result()
    occupied = tmp_path / "not_a_pack"
    occupied.mkdir()
    (occupied / "notes.txt").write_text("keep me", encoding="utf-8")
    try:
        export_evidence_pack(result, occupied, include_clips=False, as_zip=False)
        assert False, "expected ValueError for unrelated directory"
    except ValueError as exc:
        assert "non-pack" in str(exc)
    assert (occupied / "notes.txt").is_file()


def test_export_replaces_previous_pack(tmp_path):
    result = _sample_result()
    out = tmp_path / "pack_dir"
    first = export_evidence_pack(result, out, include_clips=False, as_zip=False)
    assert first.readme.is_file()
    second = export_evidence_pack(result, out, include_clips=False, as_zip=False)
    assert second.pack_dir.is_dir()
    assert second.readme.is_file()


def test_cli_evidence_pack_runs(tmp_path, capsys):
    result = _sample_result()
    report = tmp_path / "result.json"
    result.save_json(str(report))
    out = tmp_path / "cli_pack.zip"
    rc = main(
        [
            "evidence-pack",
            str(report),
            "-o",
            str(out),
            "--lat",
            "1.5",
            "--lon",
            "2.5",
            "--no-clips",
        ]
    )
    assert rc == 0
    assert out.is_file()
    printed = capsys.readouterr().out
    assert "Evidence pack" in printed or "pack" in printed.lower()


def test_export_embeds_lat_lon_in_report_json(tmp_path):
    result = _sample_result()
    pack = export_evidence_pack(
        result,
        tmp_path / "field_pack",
        default_lat=47.66,
        default_lon=-122.35,
        include_clips=False,
        as_zip=False,
    )
    data = json.loads(pack.report_json.read_text(encoding="utf-8"))
    assert data["default_lat"] == 47.66
    assert data["default_lon"] == -122.35
    assert data["parameters"]["site"]["lat"] == 47.66
    assert data["parameters"]["site"]["lon"] == -122.35
    # original result object is not mutated with invented site coords
    assert "site" not in (result.parameters or {})
    manifest = json.loads(pack.manifest_json.read_text(encoding="utf-8"))
    assert manifest["default_lat"] == 47.66
    assert manifest["default_lon"] == -122.35


def test_export_without_lat_lon_does_not_invent_nyc(tmp_path):
    result = _sample_result()
    pack = export_evidence_pack(result, tmp_path / "pack_dir", include_clips=False, as_zip=False)
    data = json.loads(pack.report_json.read_text(encoding="utf-8"))
    assert "default_lat" not in data
    assert "default_lon" not in data
    assert "site" not in (data.get("parameters") or {})
    # no silent NYC invent
    blob = pack.report_json.read_text(encoding="utf-8")
    assert "40.71" not in blob
    assert "-74.0" not in blob
    readme = pack.readme.read_text(encoding="utf-8")
    assert "REPLACE_ME" in readme


def test_cli_evidence_pack_embeds_coords_in_report(tmp_path):
    result = _sample_result()
    report = tmp_path / "result.json"
    result.save_json(str(report))
    out = tmp_path / "cli_pack"
    rc = main(
        [
            "evidence-pack",
            str(report),
            "-o",
            str(out),
            "--lat",
            "47.66",
            "--lon",
            "-122.35",
            "--no-clips",
            "--dir",
        ]
    )
    assert rc == 0
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert data["default_lat"] == 47.66
    assert data["default_lon"] == -122.35
    assert data["parameters"]["site"] == {"lat": 47.66, "lon": -122.35}


def test_out_of_range_lat_writes_nothing(tmp_path):
    result = _sample_result()
    out = tmp_path / "bad_pack"
    with pytest.raises(SiteCoordinateError, match="lat"):
        export_evidence_pack(
            result, out, default_lat=91.0, default_lon=0.0, include_clips=False, as_zip=False
        )
    assert not out.exists()


def test_out_of_range_lon_writes_nothing(tmp_path):
    result = _sample_result()
    out = tmp_path / "bad_pack"
    with pytest.raises(SiteCoordinateError, match="lon"):
        export_evidence_pack(
            result, out, default_lat=0.0, default_lon=181.0, include_clips=False, as_zip=False
        )
    assert not out.exists()


def test_nan_and_infinity_write_nothing(tmp_path):
    result = _sample_result()
    for lat, lon in (
        (float("nan"), 0.0),
        (0.0, float("nan")),
        (float("inf"), 0.0),
        (0.0, float("-inf")),
    ):
        out = tmp_path / f"bad_{lat}_{lon}"
        with pytest.raises(SiteCoordinateError, match="finite"):
            export_evidence_pack(
                result, out, default_lat=lat, default_lon=lon, include_clips=False, as_zip=False
            )
        assert not out.exists()


def test_report_json_dumps_refuse_nan():
    """allow_nan=False is on the report writer so invalid JSON cannot be emitted."""
    payload = {"default_lat": float("nan"), "default_lon": 0.0}
    with pytest.raises(ValueError):
        json.dumps(payload, allow_nan=False)

    src = Path("judge/reporting/evidence_pack.py").read_text(encoding="utf-8")
    assert "allow_nan=False" in src
    assert "math.isfinite" in src



def test_half_pair_writes_nothing(tmp_path):
    result = _sample_result()
    out = tmp_path / "half_lat"
    with pytest.raises(SiteCoordinateError, match="half pair"):
        export_evidence_pack(
            result, out, default_lat=47.66, default_lon=None, include_clips=False, as_zip=False
        )
    assert not out.exists()
    out = tmp_path / "half_lon"
    with pytest.raises(SiteCoordinateError, match="half pair"):
        export_evidence_pack(
            result, out, default_lat=None, default_lon=-122.35, include_clips=False, as_zip=False
        )
    assert not out.exists()


def test_cli_invalid_or_half_pair_is_usage_error(tmp_path, capsys):
    result = _sample_result()
    report = tmp_path / "result.json"
    result.save_json(str(report))
    cases = [
        (["--lat", "91", "--lon", "0"], "lat"),
        (["--lat", "0", "--lon", "181"], "lon"),
        (["--lat", "nan", "--lon", "0"], "finite"),
        (["--lat", "47.66"], "half pair"),
        (["--lon", "-122.35"], "half pair"),
    ]
    for flags, needle in cases:
        out = tmp_path / ("out_" + "_".join(flags).replace("-", "").replace(".", "p"))
        rc = main(
            ["evidence-pack", str(report), "-o", str(out), "--no-clips", "--dir", *flags]
        )
        assert rc == 2, flags
        assert not out.exists(), flags
        err = capsys.readouterr().err
        assert "ERROR:" in err
        assert needle in err


def test_reexport_without_flags_carries_forward_coords(tmp_path):
    result = _sample_result()
    first = export_evidence_pack(
        result,
        tmp_path / "first",
        default_lat=47.66,
        default_lon=-122.35,
        include_clips=False,
        as_zip=False,
    )
    out2 = tmp_path / "reexport"
    rc = main(
        [
            "evidence-pack",
            str(first.report_json),
            "-o",
            str(out2),
            "--no-clips",
            "--dir",
        ]
    )
    assert rc == 0
    data = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
    assert data["default_lat"] == 47.66
    assert data["default_lon"] == -122.35
    assert data["parameters"]["site"]["lat"] == 47.66
    assert data["parameters"]["site"]["lon"] == -122.35


def test_library_reexport_from_loaded_report_carries_site(tmp_path):
    """from_json drops top-level default_lat/lon; parameters.site still carries them."""
    result = _sample_result()
    first = export_evidence_pack(
        result,
        tmp_path / "first",
        default_lat=47.66,
        default_lon=-122.35,
        include_clips=False,
        as_zip=False,
    )
    loaded = AnalysisResult.from_json(str(first.report_json))
    assert "default_lat" not in loaded.to_dict()
    assert loaded.parameters["site"]["lat"] == 47.66
    second = export_evidence_pack(loaded, tmp_path / "second", include_clips=False, as_zip=False)
    data = json.loads(second.report_json.read_text(encoding="utf-8"))
    assert data["default_lat"] == 47.66
    assert data["default_lon"] == -122.35
    assert data["parameters"]["site"]["lat"] == 47.66
    assert data["parameters"]["site"]["lon"] == -122.35


def test_explicit_flags_override_carried_coords(tmp_path):
    result = _sample_result()
    first = export_evidence_pack(
        result,
        tmp_path / "first",
        default_lat=47.66,
        default_lon=-122.35,
        include_clips=False,
        as_zip=False,
    )
    out2 = tmp_path / "override"
    rc = main(
        [
            "evidence-pack",
            str(first.report_json),
            "-o",
            str(out2),
            "--lat",
            "10.0",
            "--lon",
            "20.0",
            "--no-clips",
            "--dir",
        ]
    )
    assert rc == 0
    data = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
    assert data["default_lat"] == 10.0
    assert data["default_lon"] == 20.0
    assert data["parameters"]["site"] == {"lat": 10.0, "lon": 20.0}
