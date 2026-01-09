import os
import logging

logger = logging.getLogger(__name__)

# Default subway feed URLs
DEFAULT_SUBWAY_FEED_URLS = [
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-ace",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-bdfm",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-g",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-jz",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-nqrw",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-l",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-7",
    "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-si",
]

DEFAULT_ALERTS_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/camsys%2Fsubway-alerts"


def get_subway_feed_urls():
    """Get subway feed URLs from environment or return defaults."""
    urls_str = os.getenv('SUBWAY_FEED_URLS')
    if urls_str:
        urls = [url.strip() for url in urls_str.split(',') if url.strip()]
        if urls:
            return urls
    return DEFAULT_SUBWAY_FEED_URLS


def get_alerts_feed_url():
    """Get alerts feed URL from environment or return default."""
    return os.getenv('ALERTS_FEED_URL', DEFAULT_ALERTS_FEED_URL)

