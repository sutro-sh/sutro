"""Batch submission preserves HTTP failures without replay or secret diagnostics."""

import json
import traceback
import uuid
from unittest.mock import Mock

import pytest
import requests

from sutro.sdk import Sutro
from sutro import _batch
import time


SECRET_BODY = "private-response-body-sentinel"
SECRET_URL = "private-signed-url-sentinel"
SECRET_AUTH = "private-authorization-sentinel"


@pytest.fixture
def client(monkeypatch):
    # Construct only the explicit configuration used by do_request. Avoid the
    # constructor's unrelated package-version request and ambient config reads.
    result = Sutro.__new__(Sutro)
    result._api_url = "https://deployment.example.test/v1"
    result._api_url_error = None
    result.api_key = SECRET_AUTH
    monkeypatch.setattr(
        "sutro.sdk.time.sleep", Mock(side_effect=AssertionError("No retry"))
    )

    def get(url, **kwargs):
        # A deployment that predates keyed submission for every input.
        assert url.endswith("/batch-capabilities"), "No poll"
        return response(404, b'{"detail":"Not Found"}', "application/json")

    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr(
        "requests.delete", Mock(side_effect=AssertionError("No cancel"))
    )
    monkeypatch.setattr("sutro.sdk._create_batch_traces", Mock(return_value=False))
    return result


@pytest.fixture
def keyed(client, monkeypatch):
    """A deployment that replays keyed submissions; returns the waits."""
    capabilities = response(200, b'{"keyed_submission":1}', "application/json")
    monkeypatch.setattr("requests.get", Mock(return_value=capabilities))
    sleeps = []
    monkeypatch.setattr("sutro.sdk.time.sleep", sleeps.append)
    return sleeps


def response(status, body, content_type):
    result = requests.Response()
    result.status_code = status
    result._content = body
    result.headers["Content-Type"] = content_type
    result.url = (
        f"https://deployment.example.test/v1/batch-inference?signature={SECRET_URL}"
    )
    result.request = requests.Request(
        "POST", result.url, headers={"Authorization": f"Key {SECRET_AUTH}"}
    ).prepare()
    return result


def submit(client):
    return client.batch_run_function(
        "image-function", [{"question": "Describe"}], stay_attached=False
    )


@pytest.mark.parametrize(
    ("status", "body", "content_type"),
    [
        (500, SECRET_BODY.encode(), "text/plain"),
        (524, f"<html>{SECRET_BODY}</html>".encode(), "text/html"),
    ],
)
def test_non_json_http_error_preserves_status_without_replaying_or_leaking(
    client, monkeypatch, capsys, status, body, content_type
):
    failed = response(status, body, content_type)
    post = Mock(return_value=failed)
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(requests.HTTPError) as raised:
        submit(client)

    error = raised.value
    assert type(error) is requests.HTTPError
    assert error.response is failed
    assert error.response.status_code == status
    assert str(status) in str(error)
    assert error.__suppress_context__ is True
    diagnostics = "".join(
        traceback.format_exception(type(error), error, error.__traceback__)
    )
    captured = capsys.readouterr()
    diagnostics += captured.out + captured.err + repr(error)
    for secret in (SECRET_BODY, SECRET_URL, SECRET_AUTH):
        assert secret not in diagnostics
    assert "JSONDecodeError" not in diagnostics
    post.assert_called_once()
    assert (
        post.call_args.args[0] == "https://deployment.example.test/v1/batch-inference"
    )


@pytest.mark.parametrize("status", [500, 524])
def test_json_http_error_keeps_existing_error_details_and_no_retry(
    client, monkeypatch, capsys, status
):
    failed = response(
        status,
        json.dumps({"error": "synthetic rejection"}).encode(),
        "application/json",
    )
    post = Mock(return_value=failed)
    monkeypatch.setattr("requests.post", post)

    assert submit(client) is None

    assert "synthetic rejection" in capsys.readouterr().out
    post.assert_called_once()


def test_successful_json_submission_returns_the_original_job(client, monkeypatch):
    accepted = response(200, b'{"results":"job-synthetic"}', "application/json")
    post = Mock(return_value=accepted)
    monkeypatch.setattr("requests.post", post)

    assert submit(client) == "job-synthetic"
    post.assert_called_once()


def test_unspecified_priority_submits_priority_1_without_waiting(client, monkeypatch):
    accepted = response(200, b'{"results":"job-synthetic"}', "application/json")
    post = Mock(return_value=accepted)
    monkeypatch.setattr("requests.post", post)

    # The fixture answers only batch-capabilities, so a status poll, stream or
    # results request would fail here.
    assert client.infer(["prompt"]) == "job-synthetic"
    assert client.batch_run_function("image-function", [{"question": "Describe"}]) == "job-synthetic"
    assert client.infer_per_model(["prompt"], models=["gemma-4-26b-a4b-it", "gemma-4-31b-it"]) == [
        "job-synthetic", "job-synthetic",
    ]
    assert [call.kwargs["json"]["job_priority"] for call in post.call_args_list] == [1, 1, 1, 1]


def submitted_keys(post):
    return [call.kwargs["json"]["idempotency_key"] for call in post.call_args_list]


@pytest.mark.parametrize(
    "lost",
    [
        524,
        502,
        requests.ConnectionError("reset"),
        requests.ReadTimeout("stalled"),
        requests.exceptions.ChunkedEncodingError("truncated"),
    ],
)
def test_keyed_submission_replays_a_lost_reply_under_the_same_key(
    client, keyed, monkeypatch, lost
):
    accepted = response(200, b'{"results":"job-synthetic"}', "application/json")
    first = (
        lost
        if isinstance(lost, Exception)
        else response(lost, b"<html></html>", "text/html")
    )
    post = Mock(side_effect=[first, accepted])
    monkeypatch.setattr("requests.post", post)

    assert submit(client) == "job-synthetic"
    first_key, replayed_key = submitted_keys(post)
    assert first_key == replayed_key
    uuid.UUID(first_key)
    assert keyed == [2]
    # A stalled attempt cannot outlive its bounded timeout.
    for call in post.call_args_list:
        connect, read = call.kwargs["timeout"]
        assert connect == 10 and 0 < read <= 120


def test_callers_key_is_sent_and_an_ingesting_reply_is_checked_again(
    client, keyed, monkeypatch
):
    ingesting = response(
        202, b'{"status":"INGESTING","idempotency_key":"order-7"}', "application/json"
    )
    ingesting.headers["Retry-After"] = "5"
    accepted = response(
        200,
        b'{"status":"ACCEPTED","idempotency_key":"order-7","results":"job-synthetic"}',
        "application/json",
    )
    post = Mock(side_effect=[ingesting, accepted])
    monkeypatch.setattr("requests.post", post)

    assert (
        client.batch_run_function(
            "function", [{"q": "row"}], stay_attached=False, idempotency_key="order-7"
        )
        == "job-synthetic"
    )
    assert submitted_keys(post) == ["order-7", "order-7"]
    assert keyed == [5]


def test_keyed_submission_does_not_replay_a_rejection(
    client, keyed, monkeypatch, capsys
):
    conflict = response(
        409,
        b'{"detail":"Idempotency key belongs to a different request."}',
        "application/json",
    )
    post = Mock(return_value=conflict)
    monkeypatch.setattr("requests.post", post)

    assert submit(client) is None
    assert "belongs to a different request" in capsys.readouterr().out
    post.assert_called_once()
    assert keyed == []


def test_keyed_replays_are_bounded_and_report_the_key(
    client, keyed, monkeypatch, capsys
):
    from sutro.sdk import SUBMISSION_RETRIES

    lost = response(524, b"<html></html>", "text/html")
    # An HTTP-date Retry-After falls back to the client's own backoff.
    lost.headers["Retry-After"] = "Wed, 21 Oct 2026 07:28:00 GMT"
    post = Mock(return_value=lost)
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(requests.HTTPError):
        submit(client)
    assert post.call_count == SUBMISSION_RETRIES + 1
    (key,) = set(submitted_keys(post))
    assert keyed == [2**attempt for attempt in range(1, SUBMISSION_RETRIES + 1)]
    # The caller can still recover the job the lost replies may have created.
    assert f"idempotency_key={key!r}" in capsys.readouterr().out


def test_a_retained_input_past_the_deadline_reports_the_key(
    client, keyed, monkeypatch, capsys
):
    ingesting = response(202, b'{"status":"INGESTING"}', "application/json")
    ingesting.headers["Retry-After"] = "900"
    post = Mock(return_value=ingesting)
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(TimeoutError):
        submit(client)
    (key,) = submitted_keys(post)
    assert keyed == []
    assert f"idempotency_key={key!r}" in capsys.readouterr().out


def test_an_attempt_never_starts_after_the_deadline(
    client, keyed, monkeypatch, capsys
):
    from sutro.sdk import SUBMISSION_TIMEOUT_SECONDS

    clock = [0.0]
    monkeypatch.setattr("sutro.sdk.time.monotonic", lambda: clock[0])

    def oversleep(seconds):
        keyed.append(seconds)
        clock[0] += SUBMISSION_TIMEOUT_SECONDS

    monkeypatch.setattr("sutro.sdk.time.sleep", oversleep)
    post = Mock(return_value=response(524, b"<html></html>", "text/html"))
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(TimeoutError):
        submit(client)
    # The late wake gives up instead of dispatching with no time left.
    post.assert_called_once()
    (key,) = submitted_keys(post)
    assert f"idempotency_key={key!r}" in capsys.readouterr().out


def test_callers_key_needs_a_deployment_that_honours_it(client, monkeypatch):
    post = Mock(side_effect=AssertionError("No submission"))
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(ValueError, match="does not accept idempotency_key"):
        client.batch_run_function(
            "function", [{"q": "row"}], stay_attached=False, idempotency_key="order-7"
        )


def test_http_error_without_response_is_not_replaced_by_an_attribute_error(
    client, monkeypatch
):
    error = requests.HTTPError("Synthetic response unavailable")
    post = Mock(side_effect=error)
    monkeypatch.setattr("requests.post", post)

    with pytest.raises(requests.HTTPError) as raised:
        submit(client)

    assert raised.value is error
    post.assert_called_once()


@pytest.mark.parametrize("priority", [0, 1])
def test_disabled_batch_policy_is_explained_without_retry_or_cancellation(
    client, monkeypatch, capsys, priority
):
    message = (
        "New batch inference is disabled for this deployment. "
        "Existing jobs and results remain available."
    )
    failed = response(403, json.dumps({"detail": message}).encode(), "application/json")
    failed.headers["X-Sutro-Error-Code"] = "batch_inference_disabled"
    post = Mock(return_value=failed)
    monkeypatch.setattr("requests.post", post)
    assert (
        client.batch_run_function(
            "function",
            [{"question": "row"}],
            stay_attached=False,
            job_priority=priority,
        )
        is None
    )
    assert message in capsys.readouterr().out
    post.assert_called_once()


@pytest.mark.parametrize("priority", [0, 1])
def test_resumable_batch_explains_policy_and_preserves_submission_key(
    client, monkeypatch, priority
):
    failed = response(403, b'{"detail":"Batch unavailable"}', "application/json")
    failed.headers["X-Sutro-Error-Code"] = "batch_inference_disabled"
    post = Mock(return_value=failed)
    monkeypatch.setattr("requests.post", post)
    key = "00000000-0000-4000-8000-000000000002"
    body = {"idempotency_key": key, "job_priority": priority}
    with pytest.raises(
        _batch.ApiError, match="New batch inference is disabled"
    ) as error:
        _batch._submit_with_key(
            client,
            key,
            lambda: body,
            time.monotonic() + 60,
            lambda message: None,
            submit_first=True,
        )
    assert error.value.code == "batch_inference_disabled"
    assert "Check deployment access permissions" not in str(error.value)
    assert body["idempotency_key"] == key
    post.assert_called_once()


def run_estimate(client, monkeypatch, status, job, job_priority=1):
    """A dry run whose estimate job polls as `status`, then reads as `job` (or
    raises it) from the bounded job lookup."""
    accepted = response(200, b'{"results":"job-synthetic"}', "application/json")
    monkeypatch.setattr("requests.post", Mock(return_value=accepted))
    replies = {
        "/batch-capabilities": (404, {"detail": "Not Found"}),
        "/job-status/job-synthetic": (200, {"job_status": {"job-synthetic": status}}),
    }

    def get(url, **kwargs):
        (code, body), = (reply for path, reply in replies.items() if url.endswith(path))
        return response(code, json.dumps(body).encode(), "application/json")

    def lookup(*_args):
        if isinstance(job, Exception):
            raise job
        return {"job": job}

    monkeypatch.setattr("requests.get", get)
    monkeypatch.setattr(client, "_request_attached_job_json", lookup)
    return client.infer(["prompt"], dry_run=True, job_priority=job_priority)


def test_dry_run_announces_a_finished_estimate(client, monkeypatch, capsys):
    job = {"status": "SUCCEEDED", "cost_estimate": "0.4028"}

    assert run_estimate(client, monkeypatch, "SUCCEEDED", job) == "job-synthetic"
    assert (
        "Cost estimates retrieved for job job-synthetic: $0.4028"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("status", "job", "reported"),
    [
        # A running job can already hold a provisional estimate.
        ("RUNNING", {"status": "RUNNING", "cost_estimate": "0.12"}, "is not ready yet"),
        (
            "FAILED",
            {
                "status": "FAILED",
                "cost_estimate": "0.12",
                "failure_reason": {"message": "Sample failed"},
            },
            "Failure reason: Sample failed",
        ),
        # Job detail keeps the failure's own status; polling saw FAILED.
        (
            "FAILED",
            {
                "status": "FAILED_NO_RESOURCE",
                "cost_estimate": None,
                "failure_reason": {"message": "No GPUs"},
            },
            "Failure reason: No GPUs",
        ),
        ("CANCELLED", {"status": "CANCELLED", "cost_estimate": None}, "cancelled"),
        (
            "SUCCEEDED",
            requests.ConnectionError("unreachable"),
            "Could not retrieve the cost estimate",
        ),
        (
            "SUCCEEDED",
            {"status": "SUCCEEDED", "cost_estimate": None},
            "returned no cost estimate",
        ),
    ],
)
def test_dry_run_announces_no_unfinished_or_missing_estimate(
    client, monkeypatch, capsys, status, job, reported
):
    clock = [0.0]
    monkeypatch.setattr("sutro.sdk.time.monotonic", lambda: clock[0])
    # A poll of a running job outlasts the 24-hour wait.
    monkeypatch.setattr(
        "sutro.sdk.time.sleep", lambda _: clock.__setitem__(0, clock[0] + 86400)
    )

    assert run_estimate(client, monkeypatch, status, job) == "job-synthetic"
    output = capsys.readouterr().out
    assert reported in output
    assert "Cost estimates retrieved" not in output
    assert "$None" not in output and "$0.12" not in output
    assert "not ready yet" not in output or status == "RUNNING"


@pytest.mark.parametrize("job_priority", [0, 1])
def test_detaching_from_a_dry_run_returns_its_job_id(client, monkeypatch, job_priority):
    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(client, "await_job_completion", interrupt)
    # Detaching never falls through to an attached full job's wait.
    monkeypatch.setattr(client, "_await_job_start", Mock(side_effect=AssertionError))
    job = {"status": "RUNNING", "cost_estimate": None}

    assert run_estimate(client, monkeypatch, "RUNNING", job, job_priority) == "job-synthetic"
