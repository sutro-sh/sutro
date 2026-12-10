![Sutro Logo](./assets/sutro-logo-dark.png)

[![PyPI - Version](https://img.shields.io/pypi/v/sutro)](https://pypi.org/project/sutro/)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/sutro)](https://pypi.org/project/sutro/)

# Sutro Python SDK

Sutro helps teams build grounded LLM judges, classifiers, and extractors, then run them confidently at scale.

Use Sutro when you need reliable offline AI over tables, traces, documents, or other collections of unstructured data:

- Judge model outputs, agent traces, and QA gates
- Classify tickets, leads, documents, events, and messy business records
- Extract structured fields, spans, labels, and normalized schemas
- Run large-scale evals, synthetic data generation, semantic tagging, and embeddings

Visit [sutro.sh](https://sutro.sh), read the [docs](https://docs.sutro.sh/), or [get access](https://sutro.sh) to start using Sutro. Sutro Functions are currently in research preview; contact [team@sutro.sh](mailto:team@sutro.sh) for access, design-partner support, higher quotas, or enterprise deployment options.

## What You Can Run

### Sutro Functions

Sutro Functions are task-specific judges, classifiers, and extractors aligned to your decision preferences. Instead of hand-maintaining prompts, you define the task, review ambiguous examples, add rationale where needed, and deploy a reusable Function that can be invoked online or in batch.

Typical Functions include:

- Support-agent pass/fail judges
- Lead qualification and routing
- Trust, safety, fraud, spam, or compliance classifiers
- Document categorization and structured extraction
- Data quality filters and normalization steps
- Model and query routers

### Sutro Batch

Sutro Batch is serverless async inference for high-volume AI workloads. Run Sutro Functions or pre-trained open-source LLMs over large datasets with [machine-time pricing in GPU-hours](https://docs.sutro.sh/batch/production#machine-time-pricing), DataFrame-friendly inputs and outputs, live observability, and result downloads.

Batch is best when latency is less important than quality, cost, throughput, and reproducibility.

## Quickstart

### Install

```bash
pip install sutro
```

With `uv`:

```bash
uv pip install sutro
```

Native Functions and image Batch inputs require SDK **0.1.69 or later**
for automatic cold-start polling and image uploads. After that version is
published, upgrade an existing installation with:

```bash
pip install --upgrade "sutro>=0.1.69"
```

### Authenticate

Create a [deployment API key](https://docs.sutro.sh/reference/authentication#manage-deployment-api-keys)
in your Sutro deployment and copy the key when it is created.

Configure the SDK with your deployment URL and key:

```bash
export SUTRO_API_URL="https://your-sutro-deployment.example.com"
export SUTRO_API_KEY="sk_..."
```

`SUTRO_API_URL` is your Sutro deployment's origin. The SDK adds `/v1` and sends
all requests through that deployment.

Sutro API requests include `X-Sutro-SDK-Version` with the installed package
version and default to `User-Agent: sutro-python/<version>`. `sutro batch-run`
and `sutro jobs resume` send `User-Agent: SutroBatch/<version>` on capability,
submission, job status and progress requests, but not on their results URL
request; `batch_run_function()` with `input_source` sends it on capability and
submission requests. Retries, polling, cancellation and progress
streams include the version header too, and Harmonize forwards it to the batch
backend as client metadata. Source checkouts without installed package metadata
report `unknown`. Direct requests to signed object-storage URLs do not receive
these SDK headers.

The same requests also include an `X-Sutro-Client` header so Sutro can
understand how the SDK, the CLI and coding agents use it. The header holds
labels only: whether the request came from the library or the CLI, the CLI
command or SDK method that started it (such as `functions.run` or
`batch_run_function`), the name of any detected coding agent, CI system or
notebook (such as `claude-code`, `github-actions` or `jupyter`), whether the
terminal is interactive, the Python minor version, the operating system and a
random session ID generated once per process. It never includes environment
variable values, file paths, usernames or hostnames. To stop sending it, set
`SUTRO_CLIENT_CONTEXT=0`; the version and User-Agent headers are unaffected. Each
request also gets an `X-Request-ID` of the form `request-<uuid>`, which retries
of that request reuse. Only the deployment receives these three headers: a
redirect to another origin (a different scheme, host or port) drops them.

You can instead persist both values interactively for future SDK and CLI calls:

```bash
sutro login
```

Or configure the shared Python client directly:

```python
import sutro as so

so.set_api_url("https://your-sutro-deployment.example.com")
so.set_api_key("sk_...")
```

Set the URL first: changing deployments clears the current key so it cannot be
sent to another deployment accidentally.

Explicit constructor values take precedence over environment variables, which
take precedence over saved `sutro login` credentials. `Sutro(api_key="...")`
can use `SUTRO_API_URL`, but it will not borrow a saved deployment URL because
that URL may be paired with a different saved key. An explicit URL similarly
reuses a fallback key only when the normalized URLs match exactly.

## Run a Sutro Function

If your team has published a Function, call it by name with rows whose fields
match its input schema:

```python
import polars as pl
import sutro as so


df = pl.DataFrame(
    {
        "conversation": [
            "Customer: I cannot log in. Agent: I reset your password.",
            "Customer: Where is my refund? Agent: Please contact your bank.",
        ],
        "rubric": [
            "Pass if the agent directly resolves the customer issue.",
            "Pass if the agent gives a correct refund status or next step.",
        ],
    }
)

job_id = so.batch_run_function(
    name="support-agent-judge",
    data=df,
    job_priority=1,
    job_name="support-agent-eval",
)

results = so.await_job_completion(job_id)
print(results)
```

Function inputs must match the schema configured for that Function in Sutro. Replace the Function name and fields above with your published Function.

### Run an S3 dataset with durable recovery

The CLI signs one S3 CSV, Parquet, or JSONL object, watches the job and downloads
normalized Parquet. On macOS or Linux, configure deployment credentials with
`sutro login` and your usual local AWS credentials, then run:

```bash
sutro batch-run --function support-agent-judge \
  --dataset s3://my-bucket/evaluations/input.jsonl -o results.parquet
```

Repeat the same command and output path after interruption. Keep the private
`results.parquet.sutro.json` receipt and partial-download files: they preserve
one submission across lost responses, Ctrl-C and interrupted downloads.
Timeout and Ctrl-C leave remote work running. `--new-run` deliberately submits
new work; `--overwrite` only permits replacing local output.

To watch/download a known job without its receipt or source AWS credentials:

```bash
sutro jobs resume job-00000000-0000-4000-8000-000000000000 -o recovered.parquet
```

See the [CLI reference](https://docs.sutro.sh/reference/cli/index#resumable-s3-batches)
for input constraints, owner binding, result options and recovery behavior.
The deployment must support resumable submission.

Python uses the existing `batch_run_function()` → job ID → job methods flow.
Every submission carries an `idempotency_key` on deployments that support it,
so the SDK can replay a lost reply without creating a duplicate job; pass your
own key (for example your scheduler's job ID) to make resubmission after a
restart safe too.
For retry-safe S3 submission, pass a persisted `idempotency_key` and pinned
`input_source` with a signed HTTPS URL. Reuse the same key, owner, source
identity and request options on retry; only the signed URL may change.
See the [Python reference](https://docs.sutro.sh/reference/python-sdk/functions#retry-safe-s3-submission).

## Run Standalone Batch Inference

You can also run pre-trained LLMs directly with `infer`. This is useful for prototyping, evals, extraction, classification, generation, and one-off data transformations.

```python
import polars as pl
import sutro as so
from pydantic import BaseModel


df = pl.DataFrame(
    {
        "review": [
            "The battery life is terrible.",
            "Great camera and build quality!",
            "Too expensive for what it offers.",
        ]
    }
)


class ReviewSentiment(BaseModel):
    sentiment: str
    rationale: str


job_id = so.infer(
    data=df,
    column="review",
    model="gemma-4-26b-a4b-it",
    system_prompt=(
        "Classify each product review as positive, neutral, or negative. "
        "Return a short rationale."
    ),
    output_schema=ReviewSentiment,
    stay_attached=False,
)

results = so.await_job_completion(job_id)
print(results)
```

`infer()` returns a job ID. From SDK 0.5.0, jobs default to priority 1 and `infer()` returns once submitted (0.4.0 and earlier default to priority 0 and wait). For priority 0 jobs, or with `stay_attached=True`, the SDK streams progress, prints a result preview in your terminal and, for a pandas DataFrame, fills `output_column` in place.

![Prototyping Job Result](./assets/terminal-4.png)

## Download large Batch results

SDK **0.2.0** gives result URL preparation a separate total deadline of
180 seconds. Preparing a cold Parquet download can take more than 45 seconds
when it includes a large input dataset. Upgrade older clients for this case:

```bash
pip install --upgrade "sutro>=0.2.0"
```

```python
path = so.download_job_results(
    job_id,
    output_path="results.parquet",
    include_inputs=True,
    preparation_timeout=180,
)
```

`preparation_timeout` may be lowered to any positive finite number up to 180
seconds. It includes the connection, response headers and bounded URL metadata
body. A timeout, HTTP error or interruption does not automatically repeat the
export request or create a new Batch job. The server may finish its cached
artifact after a client disconnects; use the same job and options when checking
again. An intermediary may return an earlier HTTP error.

The signed file transfer starts after the URL is ready. Its separate connection
and read-inactivity limits remain 10 and 120 seconds; this is not a total limit
on the file's download duration. Interrupted transfers retain their `.part`
file and validate its ETag before a later Range resume. API credentials are
never added to requests to signed file URLs.

Deployments should use the paired service release for the bounded preparation
and export-concurrency fixes. Existing API servers retain the same results URL
protocol. SDK 0.1.71 and earlier keep their 45-second URL wait, so large cold
downloads with inputs can still time out until those clients upgrade.

## Move to Production

Sutro supports two Batch priorities today:

- `job_priority=1` (the default): production jobs with a 24-hour completion target
- `job_priority=0`: jobs with a 3-hour completion target, at a higher GPU-hour rate

Before running a large job, use `dry_run=True` to create an estimate job. The SDK waits for and prints the estimate, then returns its job ID. This does not launch the full workload; sufficiently large priority-1 estimates measure inference time on a small sample and extrapolate the charge at the job's saved hourly rate.

```python
import polars as pl
import sutro as so


df = pl.read_parquet(
    "hf://datasets/sutro/synthetic-product-reviews-20k/results.parquet"
)

estimate_job_id = so.infer(
    data=df,
    column="review_text",
    model="gemma-4-26b-a4b-it",
    system_prompt="Summarize the review in one sentence.",
    job_priority=1,
    dry_run=True,
)
print(estimate_job_id)

job_id = so.infer(
    data=df,
    column="review_text",
    model="gemma-4-26b-a4b-it",
    system_prompt="Summarize the review in one sentence.",
    job_priority=1,
    name="review-summary-prod",
    stay_attached=False,
)

so.await_job_completion(job_id, obtain_results=False)
if so.get_job_status(job_id) != "SUCCEEDED":
    raise RuntimeError("Job did not complete successfully")

results = so.get_job_results(job_id, include_inputs=True)
print(results.head())
```

The result helper above is convenient for manageable result sets. For large production results, use the resumable Parquet results-download workflow in the [Batch documentation](https://docs.sutro.sh/batch-api-reference/job-results-url). You can also follow progress, inspect sample outputs, download results, and cancel jobs from the **Batch** page of your Sutro deployment.

## Data Sources

The SDK accepts:

- Python lists
- Pandas and Polars DataFrames
- Local CSV, Parquet, and TXT files
- HTTP(S) CSV or Parquet download URLs

Results preserve input order. SDK result helpers return Polars DataFrames by default and can join results back to the original Pandas or Polars DataFrame.

Structured JSON results preserve customer properties, including objects named
`content` alongside `reasoning_content`. Reasoning envelopes are no longer
flattened automatically because that shape can also be valid customer data.
For jobs whose outputs are known legacy reasoning envelopes, opt in to the
previous flattening behavior:

```python
results = so.get_job_results(job_id, unwrap_reasoning=True)
# Also supported by so.await_job_completion(job_id, unwrap_reasoning=True).
```

Use `unpack_json=False` to retain the original output strings. These options
apply equally to cached and freshly fetched results.

## More SDK Patterns

### Multi-model comparison

```python
import sutro as so


job_ids = so.infer_per_model(
    data=["Explain quantum computing in simple terms."],
    models=["gemma-4-26b-a4b-it", "gemma-4-31b-it"],
    names=["gemma-4-26b-test", "gemma-4-31b-test"],
    system_prompt="Give a concise, accurate answer.",
)
```

### Embeddings

```python
import sutro as so


job_id = so.infer(
    data=["battery life", "camera quality", "price sensitivity"],
    model="qwen-3-embedding-0.6b",
    stay_attached=False,
)
results = so.await_job_completion(job_id)
```

### Job management

```python
so.list_jobs()
so.get_job_status(job_id)
so.attach(job_id)
so.await_job_completion(job_id)
so.get_job_results(job_id, include_inputs=True)
so.cancel_job(job_id)
so.get_quotas()
```

CLI equivalents:

```bash
sutro jobs list
sutro jobs status <job_id>
sutro jobs attach <job_id>
sutro jobs results <job_id> --save --save-format parquet
sutro quotas
```

## Documentation

- [Sutro Docs](https://docs.sutro.sh/)
- [Quickstart](https://docs.sutro.sh/quickstart)
- [Sutro Functions](https://docs.sutro.sh/sutro-functions)
- [Python SDK: Batch Inference](https://docs.sutro.sh/python-sdk/batch-inference)
- [Production Batch Inputs from S3](https://docs.sutro.sh/python-sdk/presigned-s3-inputs)
- [Python SDK: Functions](https://docs.sutro.sh/python-sdk/functions)
- [Models and Pricing](https://sutro.sh/pricing)
- [Synthetic Data Zero to Hero](https://docs.sutro.sh/examples/synthetic-data-zero-to-hero)
- [Synthetic Data for Privacy Preservation](https://docs.sutro.sh/examples/synthetic-data-privacy)
- [Large Scale Embedding Generation](https://docs.sutro.sh/examples/large-scale-embeddings)
- [LLM-as-a-Judge](https://docs.sutro.sh/examples/llm-as-a-judge)

## Security and Deployment

The SDK has no centralized API fallback. Requests and deployment API keys are
sent only to the Sutro deployment configured by `SUTRO_API_URL`. Manage and
revoke those keys under **Settings → API keys** in that deployment.

Job data is retained for up to 90 days by default. Custom retention is
available on request, and enterprise deployments can also support custom
integrations or isolated cloud requirements.

For security, deployment, or procurement questions, contact [team@sutro.sh](mailto:team@sutro.sh).

## Contributing

We welcome contributions and feedback. Please reach out at [team@sutro.sh](mailto:team@sutro.sh) before larger changes so we can coordinate.

Maintainers publish with `make -C sutro publish` from the clean release checkout
after the services are verified. See [SDK publication](https://github.com/sutro-sh/foundation/blob/main/ROLLOUT.md#sdk-publication)
for workstation credentials and how to verify an upload.

## License

Apache-2.0
