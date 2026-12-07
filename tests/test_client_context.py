"""X-Sutro-Client labels: detection, grammar, method attribution and CLI paths."""

import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import types
from unittest.mock import Mock, patch

from click.testing import CliRunner
import httpx
import pytest
import requests

from sutro import _batch, _client_context
from sutro._client_context import (
    _detect_agent,
    _detect_ci,
    _detect_notebook,
    _render,
    cli_command,
    client_context_header,
    public_method,
)
from sutro.cli import cli
from sutro.sdk import Sutro


ALLOWED_KEYS = {
    "surface",
    "session",
    "command",
    "method",
    "agent",
    "ci",
    "notebook",
    "interactive",
    "python",
    "os",
}
PAIR = re.compile(r"([a-z]+)=([A-Za-z0-9._-]{1,64})")


def parse(header):
    """Parse strictly: every pair must satisfy the contract grammar."""
    assert len(header.encode()) <= 512
    pairs = [pair.strip() for pair in header.split(";")]
    matches = [PAIR.fullmatch(pair) for pair in pairs]
    assert all(matches), header
    keys = [match[1] for match in matches]
    assert len(keys) == len(set(keys)) and set(keys) <= ALLOWED_KEYS, header
    return {match[1]: match[2] for match in matches}


@pytest.fixture
def environ(monkeypatch, tmp_path):
    """An environment with no agent, CI or notebook markers."""
    monkeypatch.setattr(_client_context, "_DEVIN_MARKER", str(tmp_path / "no-devin"))
    detected = _client_context._detected
    with patch.dict(os.environ, {}, clear=True):
        detected.cache_clear()
        yield os.environ
    detected.cache_clear()


def labels():
    return parse(client_context_header())


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, None),
        # Amp sets AGENT=amp alongside CLAUDECODE=1.
        ({"AGENT": "amp", "CLAUDECODE": "1"}, "amp"),
        ({"AGENT": "1", "CLAUDECODE": "1"}, "claude-code"),
        ({"AGENT": "1"}, "other"),
        ({"AGENT": "true"}, "other"),
        ({"AGENT": "some-new-agent"}, "other"),
        ({"AGENT": "0"}, None),
        ({"AGENT": "Off"}, None),
        ({"AGENT": ""}, None),
        ({"AGENT": "0", "CLAUDECODE": "1"}, "claude-code"),
        ({"AGENT": "Goose"}, "goose"),
        ({"AI_AGENT": "codex", "AGENT": "amp"}, "codex"),
        ({"AI_AGENT": "1", "AGENT": "amp"}, "amp"),
        ({"AI_AGENT": "yes", "GEMINI_CLI": "1"}, "gemini-cli"),
        ({"CLAUDE_CODE_IS_COWORK": "1", "CLAUDECODE": "1"}, "cowork"),
        ({"CLAUDE_CODE_IS_COWORK": "1", "CLAUDE_CODE": "1"}, "cowork"),
        ({"CLAUDE_CODE_IS_COWORK": "1"}, None),
        ({"CLAUDECODE": "1"}, "claude-code"),
        ({"CLAUDE_CODE": "1"}, "claude-code"),
        ({"CURSOR_AGENT": "1", "CI": "1"}, "cursor-cli"),
        ({"CURSOR_EXTENSION_HOST_ROLE": "agent-exec"}, "cursor-cli"),
        ({"CURSOR_EXTENSION_HOST_ROLE": "user"}, None),
        ({"CURSOR_TRACE_ID": "human-terminal"}, None),
        ({"KIMI_PLUGIN_ROOT": "x"}, "kimi"),
        ({"GROK_PLUGIN_DATA": "x"}, "grok"),
        ({"CLINE_ACTIVE": "true"}, "cline"),
        ({"CODEX_THREAD_ID": "x"}, "codex"),
        ({"CODEX_SANDBOX_NETWORK_DISABLED": "1"}, "codex"),
        ({"ANTIGRAVITY_CLI_ALIAS": "x"}, "antigravity"),
        ({"AUGMENT_AGENT": "1"}, "augment-cli"),
        ({"OPENCODE_CLIENT": "x"}, "opencode"),
        ({"GOOSE_TERMINAL": "1"}, "goose"),
        ({"JUNIE_SHIM_PATH": "x"}, "junie"),
        ({"REPL_ID": "x"}, "replit"),
        ({"COPILOT_ALLOW_ALL": "1"}, "github-copilot"),
        # Specific markers are checked in the contract's order.
        ({"OPENCODE": "1", "CLAUDECODE": "1"}, "opencode"),
        ({"CURSOR_AGENT": "1", "CODEX_CI": "1"}, "cursor-cli"),
        ({"CLAUDECODE": "1", "REPL_ID": "x"}, "claude-code"),
    ],
)
def test_agent_detection_order(environ, env, expected):
    assert _detect_agent(env) == expected


def test_devin_is_detected_from_its_marker_file(environ, monkeypatch, tmp_path):
    marker = tmp_path / ".devin"
    marker.touch()
    monkeypatch.setattr(_client_context, "_DEVIN_MARKER", str(marker))

    assert _detect_agent({}) == "devin"
    assert _detect_agent({"AGENT": "1"}) == "devin"
    assert _detect_agent({"COPILOT_MODEL": "x"}) == "github-copilot"


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, None),
        ({"GITHUB_ACTIONS": "true", "CI": "true"}, "github-actions"),
        ({"GITLAB_CI": "true"}, "gitlab"),
        ({"CIRCLECI": "true"}, "circleci"),
        ({"BUILDKITE": "true"}, "buildkite"),
        ({"JENKINS_URL": "https://jenkins.internal/"}, "jenkins"),
        ({"TF_BUILD": "True"}, "azure-pipelines"),
        ({"BITBUCKET_BUILD_NUMBER": "12"}, "bitbucket"),
        ({"CI": "1"}, "generic"),
        ({"CI": "woodpecker"}, "generic"),
        ({"CI": "false"}, None),
        ({"CI": "0"}, None),
    ],
)
def test_ci_detection(env, expected):
    assert _detect_ci(env) == expected


def kernel_ipython(kernel):
    shell = types.SimpleNamespace(kernel=kernel)
    return types.SimpleNamespace(get_ipython=lambda: shell)


@pytest.mark.parametrize(
    "env,modules,expected",
    [
        ({}, {}, None),
        ({}, {"google.colab": object(), "ipykernel": object()}, "colab"),
        ({"DATABRICKS_RUNTIME_VERSION": "15.4"}, {}, "databricks"),
        ({}, {"ipykernel": object(), "IPython": kernel_ipython(object())}, "jupyter"),
        # A terminal IPython shell has no kernel.
        ({}, {"ipykernel": object(), "IPython": kernel_ipython(None)}, None),
        ({}, {"IPython": kernel_ipython(object())}, None),
        # IPython is never imported just to look.
        ({}, {"ipykernel": object()}, None),
    ],
)
def test_notebook_detection(env, modules, expected):
    assert _detect_notebook(env, modules) == expected


def test_library_labels_describe_the_process(environ):
    header = labels()

    assert header == {
        "surface": "library",
        "session": _client_context._session,
        "interactive": header["interactive"],
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "os": "windows" if sys.platform == "win32" else sys.platform,
    }
    assert re.fullmatch(r"[0-9a-f]{16}", header["session"])
    assert header["interactive"] in ("0", "1")
    assert labels()["session"] == header["session"]


def test_cursor_agent_shells_report_both_agent_and_ci(environ):
    environ.update({"CURSOR_AGENT": "1", "CI": "1"})

    header = labels()

    assert header["agent"] == "cursor-cli"
    assert header["ci"] == "generic"


def test_notebook_and_interactive_flags(environ, monkeypatch):
    tty = types.SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(sys, "stdin", tty)
    monkeypatch.setattr(sys, "stdout", tty)
    monkeypatch.setitem(sys.modules, "google.colab", types.ModuleType("google.colab"))

    assert labels()["interactive"] == "1"
    assert labels()["notebook"] == "colab"


def test_missing_or_closed_streams_are_not_interactive(environ, monkeypatch):
    closed = types.SimpleNamespace(isatty=Mock(side_effect=ValueError("closed")))
    monkeypatch.setattr(sys, "stdin", None)
    monkeypatch.setattr(sys, "stdout", closed)

    assert labels()["interactive"] == "0"


def test_windows_is_reported_by_name(environ, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")

    assert labels()["os"] == "windows"


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "Off", " off "])
def test_opt_out_sends_no_header(environ, value):
    environ.update({"SUTRO_CLIENT_CONTEXT": value, "CLAUDECODE": "1"})

    assert client_context_header() is None


@pytest.mark.parametrize("value", ["", "1", "true", "on"])
def test_other_opt_out_values_keep_the_header(environ, value):
    environ["SUTRO_CLIENT_CONTEXT"] = value

    assert labels()["surface"] == "library"


@pytest.mark.parametrize(
    "bad", ["functions run", "naïve", "x;y=z", "a=b", "x" * 65, "", "tab\tvalue"]
)
def test_values_outside_the_grammar_are_dropped(environ, bad):
    token = _client_context._method.set(bad)
    try:
        with cli_command(bad):
            header = labels()
    finally:
        _client_context._method.reset(token)

    assert header["surface"] == "cli"
    assert "command" not in header and "method" not in header


def test_the_longest_possible_header_fits(environ, monkeypatch):
    detected = dict(_client_context._detected())
    detected.update(
        agent="github-copilot",
        ci="azure-pipelines",
        notebook="databricks",
        os="o" * 64,
    )
    monkeypatch.setattr(_client_context, "_detected", lambda: detected)
    token = _client_context._method.set("m" * 64)
    try:
        with cli_command("c" * 64):
            header = labels()
    finally:
        _client_context._method.reset(token)

    assert set(header) == ALLOWED_KEYS
    # Parsers ignore an oversized header entirely, so none is ever sent.
    assert _render({f"key{i}": "v" * 64 for i in range(10)}) is None


def test_detection_failures_never_raise(environ, monkeypatch):
    monkeypatch.setattr(
        _client_context, "_detected", Mock(side_effect=RuntimeError("odd embed"))
    )

    assert client_context_header() is None


def test_forked_children_get_their_own_session():
    if not hasattr(os, "fork"):
        pytest.skip("fork is POSIX only")
    # Fork in a fresh interpreter rather than inside the test runner.
    script = """
import os
from sutro import _client_context
parent = _client_context._session
read, write = os.pipe()
pid = os.fork()
if pid == 0:
    os.write(write, _client_context._session.encode())
    os._exit(0)
os.close(write)
child = os.read(read, 64).decode()
os.waitpid(pid, 0)
print(parent, child, _client_context._session)
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    parent, child, parent_after = result.stdout.split()

    assert re.fullmatch(r"[0-9a-f]{16}", child)
    assert child != parent and parent_after == parent


class Nested:
    @public_method
    def outer(self):
        return _client_context._method.get(), self.inner()

    @public_method
    def inner(self):
        return _client_context._method.get()

    @public_method
    def fails(self):
        raise ValueError("boom")


def test_the_outermost_public_method_is_reported():
    assert Nested().outer() == ("outer", "outer")
    assert Nested().inner() == "inner"
    assert _client_context._method.get() is None
    with pytest.raises(ValueError):
        Nested().fails()
    assert _client_context._method.get() is None
    assert Nested.outer.__name__ == "outer"


def response(payload, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


@pytest.fixture
def client():
    result = Sutro.__new__(Sutro)
    result._api_url = "https://deployment.example.test/v1"
    result._api_url_error = None
    result.api_key = "test-key"
    return result


def batch_transport(monkeypatch):
    sent = []

    def send(url, headers=None, **kwargs):
        sent.append((url.rsplit("/", 1)[-1], parse(headers["X-Sutro-Client"])))
        if url.endswith("batch-capabilities"):
            return response({"keyed_submission": 0})
        return response({"results": "job-1"})

    monkeypatch.setattr(requests, "get", send)
    monkeypatch.setattr(requests, "post", send)
    return sent


def test_batch_run_function_keeps_its_name_through_infer(environ, client, monkeypatch):
    sent = batch_transport(monkeypatch)

    assert client.batch_run_function("classify", [{"text": "a"}]) == "job-1"
    assert [route for route, _ in sent] == ["batch-capabilities", "batch-inference"]
    assert {header["method"] for _, header in sent} == {"batch_run_function"}

    sent.clear()
    assert client.infer(["a"], stay_attached=False) == "job-1"
    assert {header["method"] for _, header in sent} == {"infer"}


@pytest.fixture
def cli_environ(environ, monkeypatch, tmp_path):
    environ.update(
        {
            "SUTRO_API_URL": "https://deployment.example.test",
            "SUTRO_API_KEY": "test-key",
        }
    )
    monkeypatch.setattr("sutro.validation.CONFIG_DIR", str(tmp_path / ".sutro"))
    monkeypatch.setattr(
        "sutro.validation.CONFIG_FILE", str(tmp_path / ".sutro" / "config.json")
    )
    monkeypatch.setattr("sutro.sdk.check_version", lambda package: None)
    return environ


def test_cli_reports_functions_run_under_claude_code(cli_environ, monkeypatch):
    cli_environ["CLAUDECODE"] = "1"
    send = Mock(return_value=response({"request_id": "rt_1", "output": {"ok": True}}))
    monkeypatch.setattr(requests, "post", send)

    result = CliRunner().invoke(cli, ["functions", "run", "triage", "--input", "{}"])

    assert result.exit_code == 0, result.output
    header = parse(send.call_args.kwargs["headers"]["X-Sutro-Client"])
    assert header["surface"] == "cli"
    assert header["command"] == "functions.run"
    assert header["method"] == "run_function"
    assert header["agent"] == "claude-code"
    assert labels()["surface"] == "library"


def test_cli_reports_nested_command_paths(cli_environ, monkeypatch):
    send = Mock(return_value=response({"job_status": {"job-1": "RUNNING"}}))
    monkeypatch.setattr(requests, "get", send)

    result = CliRunner().invoke(cli, ["jobs", "status", "job-1"])

    assert result.exit_code == 0, result.output
    header = parse(send.call_args.kwargs["headers"]["X-Sutro-Client"])
    assert (header["command"], header["method"]) == ("jobs.status", "get_job_status")


def test_cli_function_polls_from_the_lookup_thread_keep_the_command(
    cli_environ, monkeypatch
):
    run_id = "rt_" + "a" * 32
    pending = {
        "request_id": run_id,
        "poll_path": f"/v1/functions/triage/runs/{run_id}",
        "deadline_seconds": 1800,
        "retry_after_seconds": 0.001,
    }
    monkeypatch.setattr(requests, "post", Mock(return_value=response(pending, 202)))
    polls = []

    def send(request):
        polls.append(request)
        body = json.dumps({"request_id": run_id, "output": {"ok": True}}).encode()
        # The SDK streams bodies, so return them unread.
        return httpx.Response(200, stream=httpx.ByteStream(body))

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx.MockTransport(send), **kwargs),
    )

    result = CliRunner().invoke(cli, ["functions", "run", "triage", "--input", "{}"])

    assert result.exit_code == 0, result.output
    header = parse(polls[0].headers["X-Sutro-Client"])
    assert (header["command"], header["method"]) == ("functions.run", "run_function")


def test_overlapping_cli_commands_keep_their_own_labels(
    environ, client, monkeypatch
):
    # In-process invocations on two threads: A enters, B enters, A exits, B exits.
    a_entered, b_entered, a_exited = (threading.Event() for _ in range(3))
    seen = {}

    def run_a():
        with cli_command("jobs.list"):
            a_entered.set()
            assert b_entered.wait(5)
            seen["a"] = labels()
        a_exited.set()

    def run_b():
        assert a_entered.wait(5)
        with cli_command("functions.run"):
            b_entered.set()
            assert a_exited.wait(5)
            seen["b after a exited"] = labels()
        seen["b after exiting"] = labels()

    threads = [threading.Thread(target=run_a), threading.Thread(target=run_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert seen["a"]["command"] == "jobs.list"
    assert seen["b after a exited"]["command"] == "functions.run"
    assert seen["b after exiting"]["surface"] == "library"
    assert "command" not in seen["b after exiting"]
    send = Mock(return_value=response({}))
    monkeypatch.setattr(requests, "get", send)
    client.do_request("GET", "list-jobs")
    header = parse(send.call_args.kwargs["headers"]["X-Sutro-Client"])
    assert header["surface"] == "library" and "command" not in header


def test_batch_run_labels_requests_from_its_progress_thread(
    cli_environ, monkeypatch, tmp_path
):
    cli_environ.update({"GITHUB_ACTIONS": "true", "CI": "true"})
    progress_requested = threading.Event()
    sent = []

    def send(url, headers=None, **kwargs):
        on_main_thread = threading.current_thread() is threading.main_thread()
        sent.append((url, on_main_thread, parse(headers["X-Sutro-Client"])))
        if url.endswith("stream-job-progress/job-1"):
            progress_requested.set()
            result = response({})
            result.raw = io.BytesIO(b"")
            return result
        # Finish only after the progress thread has made its request.
        assert progress_requested.wait(5)
        return response({"job_status": {"job-1": "SUCCEEDED"}})

    monkeypatch.setattr(requests, "get", send)

    def run_batch(client, emit, **options):
        receipt_path = Path(tmp_path) / "receipt.json"
        deadline = time.monotonic() + 30
        _batch._watch(client, receipt_path, {"job_id": "job-1"}, deadline, emit)

    monkeypatch.setattr("sutro._batch.run_batch", run_batch)

    result = CliRunner().invoke(
        cli,
        [
            "batch-run",
            "--function",
            "triage",
            "--dataset",
            "s3://bucket/input.csv",
            "-o",
            str(Path(tmp_path) / "out.parquet"),
        ],
    )

    assert result.exit_code == 0, result.output
    progress = [main for url, main, _ in sent if "stream-job-progress" in url]
    assert progress and not any(progress)
    for _, _, header in sent:
        assert header["surface"] == "cli"
        assert header["command"] == "batch-run"
        assert header["ci"] == "github-actions"
        assert "method" not in header
