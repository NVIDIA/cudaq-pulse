# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small client for a running Pulse Lab workspace."""

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


class ClientError(ValueError):
    def __init__(self, message, code="connection"):
        super().__init__(message)
        self.code = code


class Client:
    def __init__(self, url, *, workspace=None):
        location = urlsplit(url)
        if (
            location.scheme != "http"
            or location.hostname not in {"127.0.0.1", "localhost"}
            or location.path not in {"", "/"}
            or location.query
            or location.fragment
            or location.username
        ):
            raise ClientError("Use a local Pulse Lab URL such as http://127.0.0.1:8765")
        self.url = url.rstrip("/") + "/api"
        self.workspace = workspace

    def proposal_review_url(self, proposal):
        workspace = urlencode({"workspace": self.workspace}) if self.workspace is not None else ""
        review = {"proposal": proposal["id"]}
        if "recipe" in proposal:
            review["recipe"] = proposal["path"]
        query = f"?{workspace}" if workspace else ""
        return f"{self.url.removesuffix('/api')}/{query}#/run?{urlencode(review)}"

    def call(self, method, params=None):
        payload = {"method": method, "params": params or {}}
        if self.workspace is not None:
            payload["workspace"] = self.workspace
        request = Request(
            self.url,
            data=json.dumps(payload, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
        except HTTPError as exc:
            try:
                error = json.load(exc)["error"]
            except (ValueError, KeyError) as invalid:
                raise ClientError(f"Pulse Lab returned HTTP {exc.code}") from invalid
            raise ClientError(error["message"], error["code"]) from exc
        except (URLError, TimeoutError) as exc:
            raise ClientError(
                f"Cannot reach Pulse Lab at {self.url.removesuffix('/api')}: {exc}"
            ) from exc
        return result["result"]

    def download_artifact(self, run_id, name, index, *, limit):
        params = {"id": run_id, "name": name, "index": index}
        if self.workspace is not None:
            params["workspace"] = self.workspace
        route = self.url.removesuffix("/api") + "/artifact?" + urlencode(params)
        try:
            with urlopen(route, timeout=30) as response:
                content = response.read(limit + 1)
        except (URLError, TimeoutError) as exc:
            raise ClientError(f"Cannot download the recorded {name} artifact: {exc}") from exc
        if len(content) > limit:
            raise ClientError(f"The recorded {name} artifact exceeds {limit} bytes.")
        return content
