"""Serve the dashboard and save opt-in captures on this computer only."""

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from data_pipeline.importer import normalize


VIDEO_TYPES = {
    "video/webm": ".webm", "video/mp4": ".mp4",
    "video/quicktime": ".mov", "video/ogg": ".ogv",
}
VIDEO_SOURCES = {"recordings": "recording", "live_sessions": "live-screen"}
VIDEO_LIMIT = 2 * 1024**3
JSON_LIMIT = 2 * 1024**2


def validate_result(result):
    fields = {"botVersion", "opening", "botSide", "outcome"}
    if (not isinstance(result, dict) or result.keys() != fields
            or not all(isinstance(v, str) for v in result.values())
            or not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", result["botVersion"])
            or result["botSide"] not in ("Ember", "Azure")
            or result["outcome"] not in ("win", "loss", "draw")
            or not re.fullmatch(r"[0-7]{8}-[0-7]{8}", result["opening"])
            or any(len(set(order)) != 8 for order in result["opening"].split("-"))):
        raise ValueError("Invalid match result")


class Dashboard(BaseHTTPRequestHandler):
    timeout = 60

    def reply(self, status, payload):
        html = isinstance(payload, bytes)
        body = payload if html else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def valid_host(self):
        return self.headers.get_all("Host") == [self.server.host]

    def do_GET(self):
        if not self.valid_host():
            return self.reply(403, {"error": "Invalid host"})
        if self.path == "/api/status":
            return self.reply(200, {"ok": True})
        if self.path in ("/", "/index.html"):
            try:
                page = (self.server.root / "index.html").read_bytes()
            except OSError:
                return self.reply(500, {"error": "Cannot read dashboard"})
            return self.reply(200, page)
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if (not self.valid_host()
                or self.headers.get_all("Origin") != ["http://" + self.server.host]
                or self.headers.get_all("X-CR-Vision") != ["1"]):
            return self.reply(403, {"error": "Use the local dashboard"})
        match = re.fullmatch(r"/api/(recordings|live_sessions|match_results|annotations/([0-9a-f]{32}))", self.path)
        if not match:
            return self.reply(404, {"error": "Unknown destination"})
        folder = match[1].split("/")[0]
        media = folder in VIDEO_SOURCES
        mime = self.headers.get_content_type()
        ext = VIDEO_TYPES.get(mime) if media else ".json" if mime == "application/json" else None
        if not ext:
            return self.reply(415, {"error": "Unsupported file type"})
        lengths = self.headers.get_all("Content-Length", [])
        if ("Transfer-Encoding" in self.headers or len(lengths) != 1
                or not re.fullmatch("[0-9]{1,18}", lengths[0])):
            return self.reply(411, {"error": "Content-Length required"})
        size = int(lengths[0])
        limit = VIDEO_LIMIT if media else JSON_LIMIT
        if not 0 < size <= limit:
            return self.reply(413, {"error": f"Expected 1 to {limit} bytes"})

        data = self.server.root / "local_data"
        key = match[2] or uuid4().hex
        dest = data / folder / (key + ext)
        try:
            if not media:
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Incomplete JSON")
                value = json.loads(body.decode("utf-8"))
                if folder == "annotations":
                    source = next((src for name, src in VIDEO_SOURCES.items()
                                   for suffix in VIDEO_TYPES.values()
                                   if (data / name / (key + suffix)).is_file()), None)
                    if not source:
                        return self.reply(404, {"error": "Recording not found"})
                    if not isinstance(value, dict) or value.get("source") != source:
                        raise ValueError("Annotation source does not match video")
                    normalize(value, key)
                else:
                    validate_result(value)
                body = json.dumps(value, allow_nan=False).encode()

            dest.parent.mkdir(parents=True, exist_ok=True)
            # A cancelled upload must never look like a finished capture.
            tmp = NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part")
            try:
                with tmp:
                    if media:
                        while size:
                            block = self.rfile.read(min(size, 1024**2))
                            if not block:
                                raise ValueError("Incomplete video")
                            tmp.write(block)
                            size -= len(block)
                    else:
                        tmp.write(body)
                Path(tmp.name).replace(dest)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        except (ValueError, OverflowError, RecursionError):
            return self.reply(400, {"error": "Incomplete or invalid data"})
        except OSError:
            return self.reply(500, {"error": "Local save failed. Check disk space and permissions."})
        reply = {"id": key}
        if media:
            reply["filename"] = dest.name
        self.reply(200, reply)


def make_server(root: Path, port=8011):
    server = ThreadingHTTPServer(("127.0.0.1", port), Dashboard)
    server.root = root
    server.host = f"127.0.0.1:{server.server_port}"
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8011)
    with make_server(Path(__file__).resolve().parent, parser.parse_args().port) as server:
        print(f"Open http://{server.host}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
