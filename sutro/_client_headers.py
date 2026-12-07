"""Identify the installed SDK on requests to Sutro deployments."""

from collections.abc import Mapping, MutableMapping
from importlib.metadata import PackageNotFoundError, version
from urllib.parse import urljoin, urlsplit
import uuid

from requests.structures import CaseInsensitiveDict

from sutro._client_context import CLIENT_CONTEXT_HEADER, client_context_header


try:
    SDK_VERSION = version("sutro")
except PackageNotFoundError:
    SDK_VERSION = "unknown"

# Only the deployment receives these. A redirect to another origin drops them,
# as requests and httpx already drop Authorization.
DEPLOYMENT_ONLY_HEADERS = ("X-Sutro-SDK-Version", "X-Request-ID", CLIENT_CONTEXT_HEADER)
_DEFAULT_PORTS = {"http": 80, "https": 443}


def sdk_request_headers(headers: Mapping[str, str]) -> CaseInsensitiveDict:
    """Headers for one logical request; its retries reuse the returned mapping."""
    result = CaseInsensitiveDict({"User-Agent": f"sutro-python/{SDK_VERSION}"})
    result.update(headers)
    result["X-Sutro-SDK-Version"] = SDK_VERSION
    result.setdefault("X-Request-ID", f"request-{uuid.uuid4()}")
    client_context = client_context_header()
    if client_context is not None:
        result[CLIENT_CONTEXT_HEADER] = client_context
    return result


def _origin(url) -> tuple:
    parts = urlsplit(str(url))
    scheme = parts.scheme.lower()
    return scheme, parts.hostname, parts.port or _DEFAULT_PORTS.get(scheme)


def drop_cross_origin_headers(headers: MutableMapping, source, target) -> None:
    """Remove the deployment-only headers from a redirect that changes origin."""
    try:
        same_origin = _origin(source) == _origin(target)
    except ValueError:
        # An invalid port is never the deployment's origin.
        same_origin = False
    if not same_origin:
        for name in DEPLOYMENT_ONLY_HEADERS:
            headers.pop(name, None)


def drop_headers_before_cross_origin_redirect(response, **kwargs):
    """``requests`` response hook for every hop of a redirect.

    requests runs response hooks before it copies the request it just sent into
    the next hop, so headers removed here never reach the redirect target.
    """
    if response.is_redirect:
        target = urljoin(response.url, response.headers["location"])
        drop_cross_origin_headers(response.request.headers, response.url, target)
