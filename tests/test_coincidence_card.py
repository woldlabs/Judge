"""Assertions for the coincidence card. Parsing arguments is not the proof."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from judge.__main__ import main
from judge.core.models import AnalysisResult, AnomalyEvent, Modality
from judge.reporting.coincidence_card import generate_coincidence_card


def _event(event_id, modality, score, description, tags, **extra):
    return AnomalyEvent(
        event_id=event_id,
        modality=modality,
        start_time=10.5,
        duration=2.3,
        score=score,
        peak_score=score + 1,
        features={"motion_intensity": 0.85},
        description=description,
        file_path=f"{event_id}.bin",
        tags=tags,
        **extra,
    )


def _result(events):
    return AnalysisResult(
        session_id="session-proof-16",
        timestamp="2026-12-21T12:00:00Z",
        files_processed=["a.mp4"],
        events=events,
        duration_seconds=12.0,
    )


class TestCoincidenceCard(unittest.TestCase):
    def test_card_ranks_cross_modal_events_and_drops_the_rest(self):
        low = _event(
            "low",
            Modality.AUDIO,
            10.0,
            "quiet single tone",
            ["cross-modal"],
        )
        high = _event(
            "high",
            Modality.VIDEO,
            90.0,
            "vertical column <script>",
            ["cross-modal", "visual"],
            shape_description="vertical column",
            geometry={"bbox": [1, 2, 3, 4]},
        )
        ignored = _event(
            "solo",
            Modality.SENSOR,
            99.0,
            "sensor only, not on the card",
            ["sensor"],
        )
        card = generate_coincidence_card(_result([low, ignored, high]))
        self.assertIn("session-proof-16", card)
        self.assertLess(card.index("vertical column <script>"), card.index("quiet single tone"))
        self.assertNotIn("sensor only, not on the card", card)
        self.assertIn("**Shape:** vertical column", card)
        self.assertIn("bbox: [1, 2, 3, 4]", card)
        self.assertIn("`high.bin`", card)
        self.assertIn("**Cross-Modal Coincidences:** 2", card)
        self.assertIn("**Total Events:** 3", card)

    def test_max_coincidences_truncates_after_the_sort(self):
        events = [
            _event(str(i), Modality.VIDEO, float(i), f"event-{i}", ["cross-modal"])
            for i in (1, 3, 2)
        ]
        card = generate_coincidence_card(_result(events), max_coincidences=1)
        self.assertIn("event-3", card)
        self.assertNotIn("event-2", card)
        self.assertNotIn("event-1", card)

    def test_empty_card_states_that_none_were_tagged(self):
        card = generate_coincidence_card(_result([]))
        self.assertIn("No Cross-Modal Coincidences Found", card)
        self.assertIn("session-proof-16", card)

    def test_html_is_a_document_and_escapes_the_description(self):
        event = _event(
            "high",
            Modality.VIDEO,
            90.0,
            "vertical column <script>",
            ["cross-modal"],
        )
        card = generate_coincidence_card(_result([event]), format="html")
        self.assertTrue(card.startswith("<!DOCTYPE html>"))
        self.assertIn("<pre>", card)
        self.assertIn("vertical column &lt;script&gt;", card)
        self.assertNotIn("<script>", card)

    def test_unknown_format_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unsupported coincidence-card format"):
            generate_coincidence_card(_result([]), format="pdf")

    def test_writes_the_card_to_the_given_path(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "card.md"
            card = generate_coincidence_card(_result([]), output_path=out)
            self.assertEqual(out.read_text(encoding="utf-8"), card)

    def _write_report(self, path: Path) -> None:
        _result(
            [
                _event("high", Modality.VIDEO, 80.0, "ranked first", ["cross-modal"]),
                _event("low", Modality.AUDIO, 20.0, "ranked second", ["cross-modal"]),
            ]
        ).save_json(str(path))

    def test_cli_prints_the_card_and_honors_html(self):
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            self._write_report(report)
            stdout = StringIO()
            with redirect_stdout(stdout):
                rc = main(["coincidence-card", str(report)])
            text = stdout.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("session-proof-16", text)
            self.assertLess(text.index("ranked first"), text.index("ranked second"))

            stdout = StringIO()
            with redirect_stdout(stdout):
                rc = main(["coincidence-card", str(report), "--format", "html"])
            html_out = stdout.getvalue()
            self.assertEqual(rc, 0)
            self.assertTrue(html_out.startswith("<!DOCTYPE html>"))
            self.assertIn("ranked first", html_out)

    def test_cli_missing_report_is_a_failure(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            stderr = StringIO()
            with redirect_stderr(stderr):
                rc = main(["coincidence-card", str(missing)])
            self.assertEqual(rc, 1)
            self.assertIn("Report not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
