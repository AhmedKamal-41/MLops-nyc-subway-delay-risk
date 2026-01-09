import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


def utc_now():
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def from_epoch_seconds(ts):
    """Convert epoch seconds to UTC datetime. If None, return utc_now()."""
    if ts is None:
        return utc_now()
    return datetime.fromtimestamp(ts, tz=timezone.utc)

