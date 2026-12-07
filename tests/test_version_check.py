"""The upgrade notice stays off stdout, which agents parse as command output."""

import io
import json
import os
import subprocess
import sys
from unittest.mock import Mock, patch

from colorama import Fore
import pytest

from sutro.validation import check_version


class Terminal(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture(autouse=True)
def uncached_check():
    check_version.cache_clear()


def pypi_release(version):
    result = Mock()
    result.json.return_value = {"info": {"version": version}}
    return result


def test_outdated_sdk_warns_once_on_stderr_and_cli_stdout_stays_json():
    # A fresh process builds both clients a command uses: the ``import sutro``
    # singleton and the command's own.
    script = r"""
from unittest.mock import Mock, patch
pypi = Mock()
pypi.json.return_value = {"info": {"version": "999.0.0"}}
with patch("requests.get", return_value=pypi) as get:
    from sutro.cli import cli
    from sutro.sdk import Sutro
    result = {"request_id": "rt_1", "output": "ok"}
    with patch.object(Sutro, "run_function", return_value=result):
        cli.main(
            ["functions", "run", "image-check", "--input", "{}"],
            standalone_mode=False,
        )
assert get.call_count == 1, get.call_args_list
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        env={
            **os.environ,
            "SUTRO_API_URL": "https://deployment.example.test",
            "SUTRO_API_KEY": "test-key",
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"request_id": "rt_1", "output": "ok"}
    assert result.stderr.count("but the latest release is 999.0.0") == 1
    assert "\x1b[" not in result.stderr


@pytest.mark.parametrize("stderr_is_terminal", [True, False])
def test_upgrade_notice_color_follows_stderr_not_stdout(
    monkeypatch, stderr_is_terminal
):
    terminal, pipe = Terminal(), io.StringIO()
    stdout, stderr = (pipe, terminal) if stderr_is_terminal else (terminal, pipe)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)

    with patch("requests.get", return_value=pypi_release("999.0.0")):
        check_version("sutro")

    assert stdout.getvalue() == ""
    assert "latest release is 999.0.0" in stderr.getvalue()
    assert (Fore.MAGENTA in stderr.getvalue()) is stderr_is_terminal


def test_missing_package_is_reported_on_stderr(capsys):
    check_version("sutro-test-missing-package")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "sutro-test-missing-package is not installed.\n"
