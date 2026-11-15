def fetch_data(url: str, timeout: float = 1.0):
    """Fetch data from a remote endpoint (stub)."""
    if "timeout" in url:
        raise TimeoutError("request timed out")
    return {"url": url, "timeout": timeout, "items": [1, 2, 3]}


def parse_items(payload):
    return payload.get("items", [])
