# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Loopback HTTP host for the Pulse Lab workspace."""

import fcntl
import json
import mimetypes
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

from . import __version__
from .service import APP_DIR, ApiError, error_payload, json_bytes
from .starters import read_toolchain
from .workspace_registry import WorkspaceRegistry

MAX_REQUEST = 5 * 1024 * 1024
WEB_ROOT = APP_DIR / "web"


class Handler(BaseHTTPRequestHandler):
    server_version = f"PulseLab/{__version__}"

    def _verify_local_request(self):
        host = self.headers.get("Host", "")
        accepted = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return host in accepted and (origin is None or origin == f"http://{host}")

    def _headers(self, status, content_type, length, *, embedded=False, **additional):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        ancestors = "'self'" if embedded else "'none'"
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; font-src 'self' data:; "
            "style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; frame-src 'self'; "
            f"object-src 'none'; frame-ancestors {ancestors}; base-uri 'none'",
        )
        for header, value in additional.items():
            self.send_header(header.replace("_", "-"), value)
        self.end_headers()

    def _respond(self, status, payload):
        body = json_bytes(payload)
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _accept(self):
        if self._verify_local_request():
            return True
        self._respond(
            403,
            {
                "error": {
                    "message": "Pulse Lab accepts requests from its own loopback origin",
                    "code": "origin",
                }
            },
        )
        return False

    def do_POST(self):
        if not self._accept():
            return
        if self.path != "/api":
            self._respond(404, {"error": {"message": "Unknown route", "code": "not_found"}})
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ApiError("Use application/json", "invalid_content_type")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST:
                raise ApiError("Invalid request size", "request_size")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ApiError("Expected a JSON object")
            result = self.server.registry.call(
                request.get("method"), request.get("params"), request.get("workspace")
            )
            self._respond(200, {"result": result})
        except (ValueError, LookupError, OSError) as exc:
            self._respond(400, {"error": error_payload(exc)})
        except Exception as exc:
            self.log_error("Unexpected API exception: %r", exc)
            self._respond(
                500,
                {
                    "error": {
                        "message": "Pulse Lab could not complete this operation",
                        "code": "internal_error",
                    }
                },
            )

    def do_GET(self):
        if not self._accept():
            return
        route = urlsplit(self.path)
        if route.path == "/health":
            self._respond(200, {"status": "ok", "version": 1})
            return
        if route.path == "/artifact":
            self._download(parse_qs(route.query, keep_blank_values=True))
            return
        console = (
            "console/index.html"
            if (WEB_ROOT / "console" / "index.html").is_file()
            else "index.html"
        )
        filename = {"/": console, "/index.html": console, "/lab": "index.html"}.get(
            route.path, route.path.removeprefix("/")
        )
        file = (WEB_ROOT / filename).resolve()
        if not file.is_relative_to(WEB_ROOT) or not file.is_file():
            self._respond(404, {"error": {"message": "Page not found", "code": "not_found"}})
            return
        content = file.read_bytes()
        mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        self._headers(200, mime, len(content), embedded=filename == "pulse-builder.html")
        self.wfile.write(content)

    def _download(self, params):
        try:
            index = params.get("index", [None])[0]
            workspaces = params.get("workspace", [])
            if len(workspaces) > 1:
                raise ApiError("Choose one workspace for this artifact.")
            service = self.server.registry.service(workspaces[0] if workspaces else None)
            path = service.runs.artifact(
                params.get("id", [None])[0],
                params.get("name", [None])[0],
                index=int(index) if index is not None else None,
            )
            with path.open("rb") as file:
                disposition = f"attachment; filename*=UTF-8''{quote(path.name)}"
                self._headers(
                    200,
                    "application/octet-stream",
                    path.stat().st_size,
                    Content_Disposition=disposition,
                )
                shutil.copyfileobj(file, self.wfile)
        except (ValueError, LookupError, OSError) as exc:
            self._respond(404, {"error": error_payload(exc)})

    def log_message(self, *_args):
        pass

    def log_error(self, message, *args):
        print(message % args, file=sys.stderr)


def serve(project, state, port, *, open_browser=False, starter_profile=None):
    directory = Path(state).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "service.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another Pulse Lab process is using {directory}") from exc
        registry = WorkspaceRegistry(
            directory, project, starter_environment=read_toolchain(starter_profile)
        )
        try:
            with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
                server.registry = registry
                url = f"http://127.0.0.1:{server.server_port}"
                title = (
                    registry.projects[registry.default].name
                    if registry.default
                    else "Workspace hub"
                )
                print(f"Pulse Lab · {title} · {url}", flush=True)
                if open_browser:
                    import webbrowser

                    webbrowser.open(url)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        finally:
            registry.close()
