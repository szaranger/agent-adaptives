from client import request_with_retry
from service import parse_items


def run(url: str):
    payload = request_with_retry(url)
    return parse_items(payload)
