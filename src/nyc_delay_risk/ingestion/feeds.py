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

# Feed URL constants
BASE_GTFS_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs"
ACE_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-ace"
BDFM_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-bdfm"
G_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-g"
JZ_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-jz"
NQRW_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-nqrw"
L_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-l"
SEVEN_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-7"
SI_FEED_URL = "https://api-endpoint.mta.info/Dataservice/mtagtfsfeeds/nyct%2Fgtfs-si"


def route_to_feed_url_map():
    """Return mapping of route_id to feed URL.
    
    Returns:
        dict[str, str]: Mapping of route_id (e.g., 'A') to feed URL
    """
    return {
        # ACE routes
        'A': ACE_FEED_URL,
        'C': ACE_FEED_URL,
        'E': ACE_FEED_URL,
        # BDFM routes
        'B': BDFM_FEED_URL,
        'D': BDFM_FEED_URL,
        'F': BDFM_FEED_URL,
        'M': BDFM_FEED_URL,
        # NQRW routes
        'N': NQRW_FEED_URL,
        'Q': NQRW_FEED_URL,
        'R': NQRW_FEED_URL,
        'W': NQRW_FEED_URL,
        # JZ routes
        'J': JZ_FEED_URL,
        'Z': JZ_FEED_URL,
        # L route
        'L': L_FEED_URL,
        # G route
        'G': G_FEED_URL,
        # 7 route
        '7': SEVEN_FEED_URL,
        # SI (Staten Island Railway)
        'SI': SI_FEED_URL,
        'SIR': SI_FEED_URL,
        # Numbered routes (1-6) -> base gtfs
        '1': BASE_GTFS_URL,
        '2': BASE_GTFS_URL,
        '3': BASE_GTFS_URL,
        '4': BASE_GTFS_URL,
        '5': BASE_GTFS_URL,
        '6': BASE_GTFS_URL,
        # Shuttle routes
        'GS': BASE_GTFS_URL,  # 42 St Shuttle
        'FS': BASE_GTFS_URL,  # Franklin Av Shuttle
        'H': ACE_FEED_URL,  # Rockaway Park Shuttle (maps to ACE)
    }


def get_target_routes():
    """Get target routes from environment variable.
    
    Returns:
        set[str]: Set of route IDs (uppercased). Empty set if TARGET_ROUTES not set.
    """
    routes_str = os.getenv('TARGET_ROUTES', '').strip()
    if not routes_str:
        return set()
    
    routes = set()
    for route in routes_str.split(','):
        route_clean = route.strip().upper()
        if route_clean:
            routes.add(route_clean)
    
    return routes


def get_required_feed_urls_for_routes(routes):
    """Get feed URLs required for the given routes.
    
    Args:
        routes: set[str] of route IDs. If empty, returns all subway feed URLs.
        
    Returns:
        list[str]: Sorted list of unique feed URLs
    """
    if not routes:
        return get_subway_feed_urls()
    
    route_map = route_to_feed_url_map()
    feed_urls = set()
    unknown_routes = []
    
    for route in routes:
        if route in route_map:
            feed_urls.add(route_map[route])
        else:
            unknown_routes.append(route)
    
    if unknown_routes:
        logger.warning(f"Unknown routes specified in TARGET_ROUTES: {unknown_routes}. Ignoring them.")
    
    return sorted(list(feed_urls))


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

