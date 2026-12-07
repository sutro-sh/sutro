"""SDK identification follows every authenticated API transport."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
import runpy
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import pytest
import requests
from requests.structures import CaseInsensitiveDict

from sutro import _attached_requests, _client_context
from sutro._client_headers import (
    DEPLOYMENT_ONLY_HEADERS,
    drop_cross_origin_headers,
    sdk_request_headers,
)
from sutro.sdk import Sutro


REQUEST_ID = re.compile(
    r"request-[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}"
)
DETECTED = {
    "agent": "claude-code",
    "ci": None,
    "notebook": None,
    "interactive": "0",
    "python": "3.13",
    "os": "linux",
}


@pytest.fixture
def detected(monkeypatch):
    monkeypatch.delenv("SUTRO_CLIENT_CONTEXT", raising=False)
    monkeypatch.setattr(_client_context, "_detected", lambda: DETECTED)


def client_labels(headers):
    return dict(pair.split("=") for pair in headers["X-Sutro-Client"].split("; "))


@pytest.fixture
def client():
    result = Sutro.__new__(Sutro)
    result._api_url = "https://deployment.example.test/v1"
    result._api_url_error = None
    result.api_key = "test-key"
    return result


def response(status=200):
    result = requests.Response()
    result.status_code = status
    result._content = b"{}"
    return result


@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "PATCH", "DELETE"])
def test_api_requests_identify_the_installed_sdk(client, monkeypatch, method):
    send = Mock(return_value=response())
    monkeypatch.setattr(requests, method.lower(), send)

    client.do_request(method, "test-route")

    headers = send.call_args.kwargs["headers"]
    assert headers["X-Sutro-SDK-Version"] == version("sutro")
    assert headers["User-Agent"] == f"sutro-python/{version('sutro')}"
    assert headers["Authorization"] == "Key test-key"


def test_custom_headers_preserve_user_agent_and_cannot_replace_sdk_version(
    client, monkeypatch,
):
    send = Mock(return_value=response())
    monkeypatch.setattr(requests, "get", send)
    custom_headers = {
        "user-agent": "SutroBatch/custom",
        "x-sutro-sdk-version": "incorrect-version",
        "X-Request-ID": "request-1",
    }

    client.do_request("GET", "test-route", headers=custom_headers)

    headers = requests.structures.CaseInsensitiveDict(send.call_args.kwargs["headers"])
    assert headers["User-Agent"] == "SutroBatch/custom"
    assert headers["X-Sutro-SDK-Version"] == version("sutro")
    assert headers["X-Request-ID"] == "request-1"
    assert custom_headers["x-sutro-sdk-version"] == "incorrect-version"


def test_retries_and_progress_streams_keep_sdk_headers(client, monkeypatch):
    send = Mock(side_effect=[response(524), response()])
    monkeypatch.setattr(requests, "get", send)
    monkeypatch.setattr("sutro.sdk.time.sleep", lambda _: None)

    client.do_request("GET", "stream-job-progress/job-1", stream=True, max_retries=1)

    assert send.call_count == 2
    for call in send.call_args_list:
        assert call.kwargs["headers"]["X-Sutro-SDK-Version"] == version("sutro")
        assert call.kwargs["stream"] is True
    # A retry is the same logical request, so it keeps its request ID.
    request_ids = {
        call.kwargs["headers"]["X-Request-ID"] for call in send.call_args_list
    }
    assert len(request_ids) == 1


@pytest.mark.parametrize("installed", [True, False])
def test_sdk_headers_use_package_metadata_with_an_uninstalled_fallback(installed):
    metadata_version = Mock(return_value="1!2.0rc1+build.4")
    if not installed:
        metadata_version.side_effect = PackageNotFoundError("sutro")
    with patch("importlib.metadata.version", metadata_version):
        module = runpy.run_path(
            str(Path(__file__).parents[1] / "sutro" / "_client_headers.py")
        )

    headers = module["sdk_request_headers"]({})

    expected = "1!2.0rc1+build.4" if installed else "unknown"
    assert headers["X-Sutro-SDK-Version"] == expected
    assert headers["User-Agent"] == f"sutro-python/{expected}"
    metadata_version.assert_called_once_with("sutro")


def test_api_requests_carry_client_context_and_a_fresh_request_id(
    client, monkeypatch, detected
):
    send = Mock(return_value=response())
    monkeypatch.setattr(requests, "get", send)

    client.do_request("GET", "test-route")
    client.do_request("GET", "test-route")

    first, second = (call.kwargs["headers"] for call in send.call_args_list)
    assert client_labels(first) == {
        "surface": "library",
        "session": _client_context._session,
        "agent": "claude-code",
        "interactive": "0",
        "python": "3.13",
        "os": "linux",
    }
    assert REQUEST_ID.fullmatch(first["X-Request-ID"])
    assert REQUEST_ID.fullmatch(second["X-Request-ID"])
    assert first["X-Request-ID"] != second["X-Request-ID"]


@pytest.mark.parametrize("name", ["X-Request-ID", "x-request-id", "X-REQUEST-ID"])
def test_caller_request_ids_pass_through_unchanged(client, monkeypatch, name):
    send = Mock(return_value=response())
    monkeypatch.setattr(requests, "get", send)

    client.do_request("GET", "test-route", headers={name: "caller-id"})

    headers = send.call_args.kwargs["headers"]
    assert [key for key in headers if key.lower() == "x-request-id"] == [name]
    assert headers["X-Request-ID"] == "caller-id"


@pytest.mark.parametrize("value", ["0", "false", "No", "OFF"])
def test_opting_out_removes_only_the_client_context(
    client, monkeypatch, detected, value
):
    monkeypatch.setenv("SUTRO_CLIENT_CONTEXT", value)
    send = Mock(return_value=response())
    monkeypatch.setattr(requests, "get", send)

    client.do_request("GET", "test-route")

    headers = send.call_args.kwargs["headers"]
    assert "X-Sutro-Client" not in headers
    assert headers["X-Sutro-SDK-Version"] == version("sutro")
    assert headers["User-Agent"] == f"sutro-python/{version('sutro')}"
    assert REQUEST_ID.fullmatch(headers["X-Request-ID"])


def mock_async_transport(monkeypatch, module, handle):
    original = httpx.AsyncClient

    def send(request):
        # The SDK streams bodies, so return them unread.
        result = handle(request)
        return httpx.Response(
            result.status_code,
            headers=result.headers,
            stream=httpx.ByteStream(result.content),
        )

    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(send), **kwargs),
    )


def test_function_polls_and_cancellation_are_separate_labelled_requests(
    client, monkeypatch, detected
):
    run_id = "rt_" + "a" * 32
    pending = {
        "request_id": run_id,
        "poll_path": f"/v1/functions/triage/runs/{run_id}",
        "deadline_seconds": 1800,
        "retry_after_seconds": 0.001,
    }
    accepted = response(202)
    accepted._content = json.dumps(pending).encode()
    post = Mock(return_value=accepted)
    monkeypatch.setattr(requests, "post", post)
    polls = []

    def handle(request):
        polls.append(request)
        if request.method == "DELETE":
            return httpx.Response(202, json={"state": "cancelling"})
        if len(polls) == 1:
            return httpx.Response(202, json=pending)
        return httpx.Response(503, json={"detail": "unavailable"})

    mock_async_transport(monkeypatch, _attached_requests, handle)

    with pytest.raises(requests.HTTPError):
        client.run_function("triage", {"text": "a"})

    assert [request.method for request in polls] == ["GET", "GET", "DELETE"]
    sent = [post.call_args.kwargs["headers"], *(request.headers for request in polls)]
    assert {client_labels(headers)["method"] for headers in sent} == {"run_function"}
    assert len({headers["X-Request-ID"] for headers in sent}) == len(sent)


def test_attached_job_lookups_are_labelled(client, monkeypatch, detected):
    seen = []

    def handle(request):
        seen.append(request)
        return httpx.Response(200, json={"job_status": {"job-1": "RUNNING"}})

    mock_async_transport(monkeypatch, _attached_requests, handle)

    assert client._fetch_stream_job_status("job-1") == "RUNNING"
    assert client_labels(seen[0].headers)["surface"] == "library"
    assert REQUEST_ID.fullmatch(seen[0].headers["X-Request-ID"])


def test_presigned_downloads_never_carry_sutro_headers(
    client, monkeypatch, detected, tmp_path
):
    payload = {
        "artifact": {"filename": "results.parquet", "size_bytes": 3},
        "urls": {
            "head": "https://objects.test/head",
            "get": "https://objects.test/get",
        },
    }
    api_requests = []

    def handle(request):
        api_requests.append(request)
        return httpx.Response(200, json=payload)

    mock_async_transport(monkeypatch, _attached_requests, handle)
    head = Mock(headers={"Content-Length": "3", "ETag": "one"})
    body = Mock(status_code=200, headers={"Content-Length": "3", "ETag": "one"})
    body.__enter__ = Mock(return_value=body)
    body.__exit__ = Mock(return_value=None)
    body.iter_content.return_value = [b"abc"]
    send_head, send_get = Mock(return_value=head), Mock(return_value=body)
    monkeypatch.setattr(requests, "head", send_head)
    monkeypatch.setattr(requests, "get", send_get)
    destination = str(tmp_path / "results.parquet")

    assert client.download_job_results("job-1", output_path=destination) == destination

    assert client_labels(api_requests[0].headers)["method"] == "download_job_results"
    assert "headers" not in send_head.call_args.kwargs
    assert send_get.call_args.kwargs["headers"] is None


@pytest.mark.parametrize(
    "target,kept",
    [
        ("https://deployment.example.test/v1/other", True),
        ("https://DEPLOYMENT.example.test:443/v1/other", True),
        ("http://deployment.example.test/v1/other", False),
        ("https://deployment.example.test:8443/v1/other", False),
        ("https://objects.example.test/v1/other", False),
        ("https://deployment.example.test:invalid/", False),
    ],
)
def test_only_the_deployment_origin_keeps_deployment_only_headers(
    detected, target, kept
):
    headers = sdk_request_headers({"Authorization": "Key test-key"})

    drop_cross_origin_headers(headers, "https://deployment.example.test/v1/jobs", target)

    assert [name in headers for name in DEPLOYMENT_ONLY_HEADERS] == [kept] * 3
    # Each HTTP client decides about Authorization itself.
    assert headers["Authorization"] == "Key test-key"


@pytest.fixture
def origins(client):
    """The deployment and another origin on local ports, recording each request."""
    received, urls = [], {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            received.append(
                SimpleNamespace(
                    origin=self.server.origin,
                    path=self.path,
                    headers=CaseInsensitiveDict(self.headers.items()),
                )
            )
            if self.path == "/v1/to-other":
                self.reply(302, Location=f"{urls['other']}/landing")
            elif self.path == "/v1/to-same":
                self.reply(302, Location="/v1/landing")
            else:
                self.reply(200, b'{"ok": true}', **{"Content-Type": "application/json"})

        def reply(self, status, body=b"", **headers):
            self.send_response(status)
            for name, value in {**headers, "Content-Length": len(body)}.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    servers = []
    for origin in ("deployment", "other"):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads, server.origin = True, origin
        threading.Thread(
            target=server.serve_forever, args=(0.05,), daemon=True
        ).start()
        servers.append(server)
        urls[origin] = f"http://127.0.0.1:{server.server_port}"
    client._api_url = f"{urls['deployment']}/v1"
    try:
        yield received
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def follow(client, transport, route):
    if transport == "requests":
        return client.do_request("GET", route).json()
    # Attached job lookups follow redirects with httpx.
    return client._request_attached_job_json(route, (5, 5))


@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_cross_origin_redirects_drop_deployment_only_headers(
    client, origins, detected, transport
):
    assert follow(client, transport, "to-other") == {"ok": True}

    first, second = origins
    assert (first.origin, second.origin) == ("deployment", "other")
    for name in (*DEPLOYMENT_ONLY_HEADERS, "Authorization"):
        assert name in first.headers
        assert name not in second.headers, name
    assert second.headers["User-Agent"] == first.headers["User-Agent"]


@pytest.mark.parametrize("transport", ["requests", "httpx"])
def test_same_origin_redirects_keep_every_header(client, origins, detected, transport):
    assert follow(client, transport, "to-same") == {"ok": True}

    first, second = origins
    assert (second.origin, second.path) == ("deployment", "/v1/landing")
    for name in (*DEPLOYMENT_ONLY_HEADERS, "Authorization", "User-Agent"):
        assert second.headers[name] == first.headers[name]
