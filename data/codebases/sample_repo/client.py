import time

from service import fetch_data


def request_with_retry(url: str, retries: int = 3, timeout: float = 1.0):
    """Retry network requests on timeout errors."""
    last_error = None
    for attempt in range(retries):
        try:
            return fetch_data(url, timeout=timeout)
        except TimeoutError as exc:
            last_error = exc
            time.sleep(0.1 * (attempt + 1))
    raise last_error
