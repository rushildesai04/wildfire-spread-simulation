"""Small HTTP helper used by providers for catalogue/API requests.

Raster bytes from cloud-optimised GeoTIFFs are read through GDAL (see ``rasterio_env``);
this module covers JSON/CSV requests. All calls have timeouts, bounded retries on
transient statuses, and a response-size cap. Tests inject an ``httpx.MockTransport`` so
the default test suite never touches the network.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
import rasterio

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
MAX_RESPONSE_BYTES = 50 * 1024 * 1024
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
USER_AGENT = "wildfire-cv-research/0.1 (+academic research; contact via project README)"


class ProviderHTTPError(RuntimeError):
    pass


class HttpClient:
    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        backoff_s: float = 2.0,
    ) -> None:
        self._client = httpx.Client(
            timeout=DEFAULT_TIMEOUT,
            transport=transport,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
        self.max_retries = max_retries
        self.backoff_s = backoff_s

    def request(self, method: str, url: str, *, redact: str | None = None, **kw: Any) -> bytes:
        """Return the response body. ``redact`` hides a secret (e.g. an API key) in logs."""
        shown = url.replace(redact, "***") if redact else url
        for attempt in range(self.max_retries + 1):
            try:
                with self._client.stream(method, url, **kw) as resp:
                    if resp.status_code in RETRY_STATUSES and attempt < self.max_retries:
                        wait = self.backoff_s * (2**attempt)
                        log.warning(
                            "%s %s -> %d; retry in %.0fs", method, shown, resp.status_code, wait
                        )
                        time.sleep(wait)
                        continue
                    if resp.status_code >= 400:
                        raise ProviderHTTPError(f"{method} {shown} -> HTTP {resp.status_code}")
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        total += len(chunk)
                        if total > MAX_RESPONSE_BYTES:
                            raise ProviderHTTPError(
                                f"{shown}: response exceeds {MAX_RESPONSE_BYTES} bytes"
                            )
                        chunks.append(chunk)
                    return b"".join(chunks)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= self.max_retries:
                    raise ProviderHTTPError(
                        f"{method} {shown} failed: {type(exc).__name__}"
                    ) from exc
                wait = self.backoff_s * (2**attempt)
                log.warning("%s %s: %s; retry in %.0fs", method, shown, type(exc).__name__, wait)
                time.sleep(wait)
        raise ProviderHTTPError(f"{method} {shown}: retries exhausted")

    def head(self, url: str) -> httpx.Headers | None:
        """Single HEAD request (no retries); None on HTTP error. Transport errors propagate."""
        resp = self._client.head(url)
        return None if resp.status_code >= 400 else resp.headers

    def get(self, url: str, **kw: Any) -> bytes:
        return self.request("GET", url, **kw)

    def post_json(self, url: str, body: dict[str, Any]) -> bytes:
        return self.request("POST", url, json=body)

    def close(self) -> None:
        self._client.close()


def rasterio_env() -> rasterio.Env:
    """GDAL settings for anonymous, bounded reads of public cloud-optimised GeoTIFFs."""
    return rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.TIF",
        GDAL_HTTP_TIMEOUT="60",
        GDAL_HTTP_CONNECTTIMEOUT="10",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
        AWS_NO_SIGN_REQUEST="YES",
        VSI_CACHE="TRUE",
    )
