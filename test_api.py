"""API contract tests with lightweight model/audio stubs; no model download."""
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        env = patch.dict(os.environ, {"GIGAAM_DATA_ROOT": self.directory.name})
        env.start()
        self.addCleanup(env.stop)
        stubs = {name: types.ModuleType(name) for name in ("torch", "gigaam", "soundfile")}
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location("api_under_test", Path(__file__).with_name("app.py"))
            self.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.module)
        self.module.torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        self.module.torch.__version__ = 'test'
        self.module.torch.version = types.SimpleNamespace(cuda=None)
        self.client = self.module.app.test_client()
        self.module.get_model = lambda **kwargs: types.SimpleNamespace(transcribe=lambda path: "Текст встречи")
        self.module.sf.info = lambda path: types.SimpleNamespace(frames=32000, samplerate=16000)
        def normalize(path):
            folder = tempfile.mkdtemp(dir=self.directory.name)
            out = Path(folder) / "audio.wav"
            out.write_bytes(b"stub")
            return str(out)
        self.module.ffmpeg_to_wav_mono_16k = normalize

    def tearDown(self):
        self.directory.cleanup()

    def test_upload_status_and_primary_srt_download(self):
        response = self.client.post("/api/transcribe", data={"file": (io.BytesIO(b"audio"), "meeting.mp3")})
        self.assertEqual(response.status_code, 200)
        job_id = response.json["job_id"]
        for _ in range(100):
            job = self.client.get("/api/status/" + job_id).json
            if job["status"] in ("done", "error"):
                break
            time.sleep(.01)
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["result"]["primary_format"], "srt")
        with self.client.get("/download/" + job["result"]["files"]["srt"]) as response:
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.data.decode(), "1\n00:00:00,000 --> 00:00:02,000\nТекст встречи\n\n")
        other = self.module.OUTPUTS_DIR / "other-meeting.srt"
        other.write_text("keep")
        self.assertEqual(self.client.delete("/api/jobs/" + job_id).status_code, 200)
        self.assertEqual(self.client.get("/api/status/" + job_id).status_code, 404)
        self.assertFalse(list(self.module.INPUTS_DIR.iterdir()))
        self.assertEqual(list(self.module.OUTPUTS_DIR.iterdir()), [other])
        self.assertEqual(self.client.delete("/api/jobs/" + job_id).status_code, 200)

    def test_reset_clears_model_and_cuda_before_each_recording(self):
        events = []
        self.module.torch.cuda = types.SimpleNamespace(
            is_available=lambda: True, empty_cache=lambda: events.append("clear"))
        self.module._model = object()
        response = self.client.post("/api/clear-recognition-cache")
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.module._model)
        self.module.get_model = lambda **kwargs: types.SimpleNamespace(
            transcribe=lambda path: events.append("transcribe") or "Текст")
        for job_id in ("first", "second"):
            self.module.transcribe_path(job_id, "stub.wav")
            self.assertEqual(self.module.jobs[job_id]["status"], "done")
        self.assertEqual(events, ["clear", "clear", "transcribe", "clear", "transcribe"])

    def test_active_job_cannot_be_cleaned(self):
        self.module.set_job("active", status="running")
        self.assertEqual(self.client.delete("/api/jobs/active").status_code, 409)
        self.assertIn("active", self.module.jobs)

    def test_workspace_clears_inputs_outputs_and_history(self):
        (self.module.INPUTS_DIR / "old.wav").write_bytes(b"audio")
        (self.module.OUTPUTS_DIR / "old.txt").write_text("old")
        self.module.set_job("old", status="done")
        self.assertEqual(self.client.post("/api/clear", json={"target": "workspace"}).status_code, 200)
        self.assertEqual(self.client.get("/api/info").json["inputs"], [])
        self.assertEqual(list(self.module.OUTPUTS_DIR.iterdir()), [])
        self.assertEqual(self.module.jobs, {})

    def test_clear_rejects_active_jobs_and_preserves_files(self):
        path = self.module.INPUTS_DIR / "active.wav"
        path.write_bytes(b"audio")
        self.module.set_job("active", status="queued")
        self.assertEqual(self.client.post("/api/clear", json={"target": "workspace"}).status_code, 409)
        self.assertTrue(path.exists())

    def test_missing_file_and_unknown_job(self):
        self.assertEqual(self.client.post("/api/transcribe").status_code, 400)
        self.assertEqual(self.client.get("/api/status/missing").status_code, 404)


if __name__ == "__main__":
    unittest.main()
