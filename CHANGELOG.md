# Changelog

## Unreleased

- Default `job_priority` to 1 in `infer()`, `infer_per_model()` and
  `batch_run_function()`. Jobs that do not choose a priority now run as
  priority 1, the default production tier.
- `infer()` stays attached by default only for priority 0, so a plain
  `infer()` call now returns the job ID once the job is submitted. To keep
  streaming progress and, for a pandas DataFrame, filling `output_column` in
  place, pass `stay_attached=True`. `infer_per_model()` and
  `batch_run_function()` never attach by default.
- `await_job_completion()` now waits up to 24 hours by default (was 2 hours),
  the priority 1 completion target.
- `batch_run_function()` takes `job_priority: int`; `None` is no longer
  accepted.
- `dry_run` no longer prints `$None` when no estimate is available, and always
  returns the job ID.
- Upgrading: a job submitted by 0.4.0 or earlier with your own
  `idempotency_key` and no priority was priority 0. Repeating that call with
  this SDK sends priority 1 and is rejected as a different request; pass
  `job_priority=0` to recover the original job. Store the priority with your
  key to make retries independent of SDK defaults.

## 0.4.0

- Send an `X-Sutro-Client` header on Sutro API requests with usage labels: the
  library or CLI surface, the CLI command or SDK method, any detected coding
  agent, CI system or notebook, whether the session is interactive, the Python
  minor version, the OS and a random per-process session ID. It never includes
  environment variable values, paths, usernames or hostnames. Set
  `SUTRO_CLIENT_CONTEXT=0` to turn it off.
- Send an `X-Request-ID` with each Sutro API request unless the caller supplies
  one. Retries of a request reuse its ID; each Function poll gets its own.
- Send `X-Sutro-SDK-Version`, `X-Sutro-Client` and `X-Request-ID` only to the
  deployment. A redirect to another origin (scheme, host or port) now drops
  them; same-origin redirects keep them.
- Send an `idempotency_key` with every `infer()` and `batch_run_function()`
  submission when the deployment advertises `keyed_submission`. A lost or
  timed-out reply (HTTP 502, 503, 504, 524 or a dropped connection) is replayed
  with the same key and returns the original job instead of creating a
  duplicate. An `INGESTING` reply is checked again until the job is known.
- Accept a caller's `idempotency_key` in `infer()` and `batch_run_function()`
  for any input, not only pinned S3 URLs. `input_source` still requires one.
- Print the upgrade notice on stderr, at most once per process, so commands
  such as `sutro functions run` keep stdout parseable as JSON. It is colored
  only when stderr is a terminal.
- Record a Function run's request ID on its LangSmith trace as
  `sutro_request_id`. Traces previously had no Sutro ID because the SDK read a
  `run_id` field that responses never include.

## 0.3.1

- Recognize the `RECOVERING` Batch job status. Clients can keep polling the
  original job ID while recovery is in progress.

## 0.3.0

Breaking changes:

- Remove the `embed()`, `classify()`, `score()`, `rank()` and `elo()` templates.
  Use `infer()` with an embedding model or a prompt instead.
- Remove `gpt-oss-20b`, `gpt-oss-120b`, their `-no-thinking` variants, the
  Nemotron 3 models, `qwen-3-4b-base` and `qwen-3-30b-a3b`. Requests for them
  now fail with `Model not found`.
- Drop `qwen-3-embedding-4b`, which the service never served, and the hidden
  `qwen-3.5-2b` test models from `ModelOptions`.
- `infer()` defaults to `gemma-4-26b-a4b-it` instead of `gpt-oss-20b`.

## 0.2.0

- Give result URL preparation its own 180-second total deadline, configurable
  downward with `preparation_timeout` on `results_download_url` and
  `download_job_results`. Slow headers and trickling metadata share that budget.
- Send one authenticated cached results GET. Do not retry export preparation
  after HTTP errors or timeouts, follow deployment redirects, or recreate jobs.
- Preserve signed-file transfer inactivity limits and ETag-validated partial
  resume. Return a clear preparation failure while retaining existing work.
- Include the release's batch-disabled deployment policy and recovery behavior.

This release supersedes the unpublished 0.1.71 release candidate. Services keep
the existing results URL protocol; older SDKs retain their 45-second wait and
need an upgrade for large cold downloads with inputs.
