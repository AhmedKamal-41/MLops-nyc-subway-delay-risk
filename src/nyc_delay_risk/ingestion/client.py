import logging
import requests

logger = logging.getLogger(__name__)


def fetch_bytes(url):
    """Fetch feed bytes from URL. Retry once on transient errors."""
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        return response.content
    except (requests.exceptions.RequestException, requests.exceptions.Timeout) as e:
        logger.warning(f"First attempt failed for {url}: {e}, retrying once...")
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            return response.content
        except Exception as retry_error:
            logger.error(f"Retry also failed for {url}: {retry_error}")
            raise

