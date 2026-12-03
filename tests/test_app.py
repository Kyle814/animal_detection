"""Unit tests for app.py. AWS and YOLO are mocked, so no credentials or model needed.

Run with:  python -m unittest discover tests
"""

import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules["boto3"] = mock.MagicMock()
os.environ["SNS_TOPIC_ARN"] = "arn:aws:sns:us-east-1:123456789012:alerts"

import app  # noqa: E402

NAMES = {0: "person", 14: "bird", 15: "cat", 16: "dog", 21: "bear"}


def box(cls_id, conf):
    return SimpleNamespace(cls=[cls_id], conf=[conf])


def fake_model(boxes):
    model = mock.MagicMock(return_value=[SimpleNamespace(boxes=boxes)])
    model.names = NAMES
    return model


def s3_event(*keys, bucket="phone-uploads"):
    return {
        "Records": [
            {"s3": {"bucket": {"name": bucket}, "object": {"key": k}}} for k in keys
        ]
    }


class LambdaHandlerTests(unittest.TestCase):
    def setUp(self):
        app.s3_client = mock.MagicMock()
        app.sns_client = mock.MagicMock()
        quiet = mock.patch("builtins.print")
        quiet.start()
        self.addCleanup(quiet.stop)

    def run_with(self, boxes, event):
        with mock.patch.object(app, "_model", fake_model(boxes)):
            return app.lambda_handler(event, None)

    def test_animal_detected_sends_alert(self):
        resp = self.run_with([box(16, 0.9), box(16, 0.8), box(14, 0.7)], s3_event("a.jpg"))

        app.sns_client.publish.assert_called_once()
        msg = app.sns_client.publish.call_args.kwargs["Message"]
        self.assertIn("2 dog", msg)
        self.assertIn("bird", msg)
        self.assertEqual(json.loads(resp["body"])[0]["animals"], {"dog": 2, "bird": 1})

    def test_no_animal_no_alert(self):
        self.run_with([box(0, 0.95)], s3_event("person.jpg"))
        app.sns_client.publish.assert_not_called()

    def test_low_confidence_ignored(self):
        self.run_with([box(21, 0.2)], s3_event("blurry.jpg"))
        app.sns_client.publish.assert_not_called()

    def test_url_encoded_nested_key(self):
        self.run_with([], s3_event("uploads/2026/IMG+0001%281%29.jpg"))
        key = app.s3_client.download_file.call_args.args[1]
        self.assertEqual(key, "uploads/2026/IMG 0001(1).jpg")

    def test_temp_file_cleaned_up(self):
        self.run_with([], s3_event("a.jpg"))
        local_path = app.s3_client.download_file.call_args.args[2]
        self.assertFalse(os.path.exists(local_path))

    def test_non_image_skipped(self):
        resp = self.run_with([], s3_event("clip.mp4"))
        app.s3_client.download_file.assert_not_called()
        self.assertTrue(json.loads(resp["body"])[0]["skipped"])

    def test_emits_cloudwatch_metrics(self):
        event = s3_event("a.jpg")
        event["Records"][0]["eventTime"] = "2026-01-01T00:00:00.000Z"
        with mock.patch("builtins.print") as fake_print:
            self.run_with([box(16, 0.9), box(16, 0.8)], event)

        lines = [json.loads(c.args[0]) for c in fake_print.call_args_list]
        main, per_animal = lines
        self.assertEqual(main["PhotosProcessed"], 1)
        self.assertEqual(main["AlertsSent"], 1)
        self.assertEqual(main["AnimalsDetected"], 2)
        self.assertGreater(main["EndToEndLatency"], 0)
        self.assertEqual(main["_aws"]["CloudWatchMetrics"][0]["Namespace"], "AnimalDetection")
        self.assertEqual((per_animal["Animal"], per_animal["Detections"]), ("dog", 2))

    def test_loads_model_from_s3(self):
        fake_yolo = mock.MagicMock()
        ultralytics = mock.MagicMock(YOLO=fake_yolo)
        with mock.patch.object(app, "_model", None), \
             mock.patch.object(app, "MODEL_S3_URI", "s3://artifacts/models/job-1/best.pt"), \
             mock.patch.dict(sys.modules, {"ultralytics": ultralytics}):
            app.get_model()

        bucket, key, local = app.s3_client.download_file.call_args.args
        self.assertEqual((bucket, key), ("artifacts", "models/job-1/best.pt"))
        fake_yolo.assert_called_once_with(local)

    def test_replay_photos_are_measured_but_never_alert(self):
        with mock.patch("builtins.print") as fake_print:
            resp = self.run_with([box(16, 0.9)], s3_event("replay/run1/dog/1.jpg"))

        app.sns_client.publish.assert_not_called()
        self.assertEqual(json.loads(resp["body"])[0]["animals"], {"dog": 1})
        (line,) = [json.loads(c.args[0]) for c in fake_print.call_args_list]  # no per-species line
        self.assertEqual((line["Source"], line["Key"], line["Animals"]), ("replay", "replay/run1/dog/1.jpg", {"dog": 1}))
        self.assertEqual((line["PhotosProcessed"], line["AlertsSent"]), (1, 0))

    def test_processes_every_record(self):
        self.run_with([box(15, 0.9)], s3_event("a.jpg", "b.png"))
        self.assertEqual(app.s3_client.download_file.call_count, 2)
        self.assertEqual(app.sns_client.publish.call_count, 2)


if __name__ == "__main__":
    unittest.main()
