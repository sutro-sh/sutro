"""Label Sutro API requests with how the SDK is being used (``X-Sutro-Client``).

The header carries fixed labels only: the surface (library or CLI), the CLI
command or public SDK method, the detected coding agent, CI system and
notebook, whether the session is interactive, the Python minor version, the OS
and a random per-process session ID. It never carries environment variable
values, paths, user names or host names. ``SUTRO_CLIENT_CONTEXT=0`` turns it off.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import functools
import os
import re
import secrets
import sys
from typing import Optional


CLIENT_CONTEXT_HEADER = "X-Sutro-Client"
OPT_OUT_ENV = "SUTRO_CLIENT_CONTEXT"
MAX_HEADER_BYTES = 512

_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_VALUE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_DEVIN_MARKER = "/opt/.devin"


def _set(*names):
    return lambda env: any(env.get(name) for name in names)


# Specific agent markers in detection order, from github.com/vercel/detect-agent.
# CURSOR_TRACE_ID is deliberately absent: human Cursor terminals set it too.
_AGENT_MARKERS = (
    (
        "cursor-cli",
        lambda env: bool(env.get("CURSOR_AGENT"))
        or env.get("CURSOR_EXTENSION_HOST_ROLE") == "agent-exec",
    ),
    ("kimi", _set("KIMI_PLUGIN_ROOT")),
    ("grok", _set("GROK_PLUGIN_ROOT", "GROK_PLUGIN_DATA")),
    ("gemini-cli", _set("GEMINI_CLI")),
    ("cline", _set("CLINE_ACTIVE")),
    (
        "codex",
        _set(
            "CODEX_SANDBOX",
            "CODEX_CI",
            "CODEX_THREAD_ID",
            "CODEX_SANDBOX_NETWORK_DISABLED",
        ),
    ),
    ("antigravity", _set("ANTIGRAVITY_AGENT", "ANTIGRAVITY_CLI_ALIAS")),
    ("augment-cli", _set("AUGMENT_AGENT")),
    ("opencode", _set("OPENCODE_CLIENT", "OPENCODE")),
    ("goose", _set("GOOSE_PROVIDER", "GOOSE_TERMINAL")),
    ("junie", _set("JUNIE_DATA", "JUNIE_SHIM_PATH")),
    # Cowork runs inside Claude Code, so it is checked first.
    (
        "cowork",
        lambda env: bool(env.get("CLAUDE_CODE_IS_COWORK"))
        and _set("CLAUDECODE", "CLAUDE_CODE")(env),
    ),
    ("claude-code", _set("CLAUDECODE", "CLAUDE_CODE")),
    ("replit", _set("REPL_ID")),
    (
        "github-copilot",
        _set("COPILOT_MODEL", "COPILOT_ALLOW_ALL", "COPILOT_GITHUB_TOKEN"),
    ),
    ("devin", lambda env: os.path.exists(_DEVIN_MARKER)),
)
_KNOWN_AGENTS = frozenset({"amp", *(slug for slug, _ in _AGENT_MARKERS)})

_CI_MARKERS = (
    ("github-actions", "GITHUB_ACTIONS"),
    ("gitlab", "GITLAB_CI"),
    ("circleci", "CIRCLECI"),
    ("buildkite", "BUILDKITE"),
    ("jenkins", "JENKINS_URL"),
    ("azure-pipelines", "TF_BUILD"),
    ("bitbucket", "BITBUCKET_BUILD_NUMBER"),
)

# The outermost public Sutro method on this call stack.
_method: ContextVar[Optional[str]] = ContextVar("sutro_client_method", default=None)

# The running CLI command. Threads that make requests for a command run in a
# copy of its context (see ``_batch._watch``).
_cli_command: ContextVar[Optional[str]] = ContextVar(
    "sutro_client_cli_command", default=None
)

_session = secrets.token_hex(8)


def _new_session():
    global _session
    _session = secrets.token_hex(8)


if hasattr(os, "register_at_fork"):
    # A forked child is a new process, so it gets its own session.
    os.register_at_fork(after_in_child=_new_session)


def _truthy(value: str) -> bool:
    value = value.strip().lower()
    return bool(value) and value not in _FALSE_VALUES


def _detect_agent(env) -> Optional[str]:
    fallback = None
    for name in ("AI_AGENT", "AGENT"):
        value = env.get(name, "").strip().lower()
        # Amp sets AGENT=amp alongside CLAUDECODE=1, so a known slug wins here.
        if value in _KNOWN_AGENTS:
            return value
        if _truthy(value):
            fallback = "other"
    for slug, matches in _AGENT_MARKERS:
        if matches(env):
            return slug
    return fallback


def _detect_ci(env) -> Optional[str]:
    for slug, name in _CI_MARKERS:
        if env.get(name):
            return slug
    return "generic" if _truthy(env.get("CI", "")) else None


def _detect_notebook(env, modules) -> Optional[str]:
    if "google.colab" in modules:
        return "colab"
    if env.get("DATABRICKS_RUNTIME_VERSION"):
        return "databricks"
    # Only consult IPython when the process has already imported it.
    ipython = modules.get("IPython")
    if "ipykernel" in modules and ipython is not None:
        if getattr(ipython.get_ipython(), "kernel", None) is not None:
            return "jupyter"
    return None


def _isatty(stream) -> bool:
    # Streams can be None (pythonw) or closed (daemons).
    try:
        return stream.isatty()
    except (AttributeError, ValueError, OSError):
        return False


@functools.cache
def _detected() -> dict:
    env = os.environ
    return {
        "agent": _detect_agent(env),
        "ci": _detect_ci(env),
        "notebook": _detect_notebook(env, sys.modules),
        "interactive": "1" if _isatty(sys.stdin) and _isatty(sys.stdout) else "0",
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "os": "windows" if sys.platform == "win32" else sys.platform,
    }


def _render(pairs: dict) -> Optional[str]:
    header = "; ".join(
        f"{key}={value}"
        for key, value in pairs.items()
        if value is not None and _VALUE.fullmatch(value)
    )
    return header if len(header) <= MAX_HEADER_BYTES else None


def client_context_header() -> Optional[str]:
    """Return the ``X-Sutro-Client`` value, or None when the user opted out."""
    try:
        if os.environ.get(OPT_OUT_ENV, "").strip().lower() in _FALSE_VALUES:
            return None
        command = _cli_command.get()
        return _render(
            {
                "surface": "library" if command is None else "cli",
                "session": _session,
                "command": command,
                "method": _method.get(),
                **_detected(),
            }
        )
    except Exception:
        # Labels are best effort and never fail a request.
        return None


def public_method(function):
    """Attribute the requests ``function`` makes to it, unless an outer public
    method started the call (``batch_run_function`` calling ``infer`` reports
    ``batch_run_function``)."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        if _method.get() is not None:
            return function(*args, **kwargs)
        token = _method.set(function.__name__)
        try:
            return function(*args, **kwargs)
        finally:
            _method.reset(token)

    return wrapper


@contextmanager
def cli_command(path: str):
    """Label requests made in this block as the ``sutro`` CLI command ``path``."""
    token = _cli_command.set(path)
    try:
        yield
    finally:
        _cli_command.reset(token)
