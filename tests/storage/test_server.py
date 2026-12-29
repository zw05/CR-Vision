"""Exercise the real loopback server with temporary files and synthetic bytes."""

import json
import io
import unittest
from http.client import HTTPConnection
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from local_server import VIDEO_LIMIT, make_server
from data_pipeline.kaggle import export
from vision.extract import extract
from vision.label import label


class LocalStorage(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "index.html").write_bytes(b"dashboard")
        self.data = root / "local_data"
        self.server = make_server(root, 0)
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def request(self, path, body=None, mime="application/json", expected=200, **headers):
        headers = {"Origin": "http://" + self.server.host, "X-CR-Vision": "1",
                   "Content-Type": mime, **headers}
        if isinstance(body, dict):
            body = json.dumps(body)
        conn = HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            content = response.read()
            self.assertEqual(response.status, expected, content)
            if response.getheader("Content-Type").startswith("text/html"):
                return content
            return json.loads(content)
        finally:
            conn.close()

    def test_media_and_annotation_revisions(self):
        self.assertEqual(self.request("/"), b"dashboard")
        self.assertEqual(self.request("/api/status"), {"ok": True})
        fake = b"synthetic" * 120000
        capture = self.request("/api/recordings", fake, "video/mp4")
        key = capture["id"]
        self.assertRegex(key, r"^[0-9a-f]{32}$")
        self.assertEqual(capture["filename"], key + ".mp4")
        self.assertEqual((self.data / "recordings" / capture["filename"]).read_bytes(), fake)
        self.request("/local_data/recordings/" + capture["filename"], expected=404)
        url = "/api/annotations/" + key
        payload = json.loads(Path("tests/web/recording.json").read_text(encoding="utf8"))
        self.assertEqual(self.request(url, payload), {"id": key})
        payload["annotations"].pop()
        self.request(url, payload)
        self.request(url, dict(payload, source="live-screen"), expected=400)
        self.request(url, dict(payload, annotations=[{}]), expected=400)
        for deck in (None, {}, {"card": 2}, {str(i): True for i in range(8)},
                     {str(i): 11 for i in range(8)}, {"Wait": 1, **{str(i): 1 for i in range(7)}}):
            self.request(url, dict(payload, deck=deck), expected=400)
        path = self.data / "annotations" / (key + ".json")
        self.assertEqual(json.loads(path.read_bytes()), payload)

    def test_live_and_match_results(self):
        live = self.request("/api/live_sessions", b"live", "video/webm;codecs=vp8")
        self.assertEqual((self.data / "live_sessions" / live["filename"]).read_bytes(), b"live")
        self.request("/api/annotations/" + live["id"], {"source": "live-screen", "annotations": []})
        result = {"botVersion": "ember-v1", "opening": "12345670-76543210",
                  "botSide": "Ember", "outcome": "draw"}
        key = self.request("/api/match_results", result)["id"]
        path = self.data / "match_results" / (key + ".json")
        self.assertEqual(json.loads(path.read_bytes()), result)
        self.request("/api/match_results", dict(result, opening="invalid"), expected=400)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_rejections_do_not_write_files(self):
        for headers in [{"Host": "other"}, {"Origin": "http://other"}, {"X-CR-Vision": ""}]:
            self.request("/api/recordings", b"fake", "video/mp4", 403, **headers)
        self.request("/api/recordings", b"fake", "text/html", 415)
        self.request("/api/recordings", b"", "video/mp4", 413, **{"Content-Length": str(VIDEO_LIMIT + 1)})
        self.request("/api/annotations/../index.html", {}, expected=404)
        self.request("/api/annotations/" + "a" * 32, {}, expected=404)
        self.assertFalse(self.data.exists())

    @unittest.skipUnless(find_spec("av") and find_spec("PIL"), "optional video dependencies")
    def test_saved_clips_to_kaggle(self):
        import av
        from PIL import Image

        reviewed = []
        for split, kind, source, fmt, codec in [
            ("train", "recordings", "recording", "mp4", "mpeg4"),
            ("validation", "live_sessions", "live-screen", "webm", "libvpx"),
        ]:
            buf = io.BytesIO()
            with av.open(buf, "w", format=fmt) as clip:
                track = clip.add_stream(codec, rate=10)
                track.cctx.width, track.cctx.height = 160, 96
                for i in range(12):
                    frame = av.VideoFrame.from_image(Image.new("RGB", (160, 96), (i*20, 0, 0)))
                    clip.mux(track.encode(frame))
                clip.mux(track.encode())
            session = self.request("/api/" + kind, buf.getvalue(), "video/" + fmt)["id"]
            notes = [dict(seconds=t, player="Player", action=card)
                     for t, card in [(0.1, "Cannon"), (0.4, "Wait"), (0.8, "Cannon"),
                                     (1, "Ice Spirit"), (5, "Fireball")]]
            payload = dict(source=source, annotations=notes)
            if split == "validation":
                payload["deck"] = {"Cannon": 3, "Comet": 5, "Ice Spirit": 1, "Fireball": 4,
                                   "Skeletons": 1, "Flash": 2, "Frost": 3, "Rock": 5}
            self.request("/api/annotations/" + session, payload)
            self.assertEqual(extract(self.data, session), (2, 4))
            with self.assertRaises(ValueError):
                extract(self.data, session)
            for row, ms in [(3, 600), (4, 800)]:
                second = "Comet" if "deck" in payload else "Hog Rider"
                path = label(self.data, session, row, ["Cannon", second, "Ice Spirit", "Fireball"],
                             "Skeletons", 5, [20, 60, 100, 140])
                self.assertEqual(json.loads(path.read_bytes())["t_ms"], ms)
            reviewed.append(dict(match_id=session, split=split, player_id="tester",
                                 duplicate_id=session, reviewed=True, authorized=True))
        allowlist = self.data / "reviewed.json"
        allowlist.write_text(json.dumps(reviewed))
        report = export(self.data, allowlist, self.data / "test.zip", within_player=True)
        self.assertEqual(report["rows"], {"train": 2, "validation": 2})
        self.assertEqual(len(report["decks"]), 2)
