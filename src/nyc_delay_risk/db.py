import logging
import psycopg
from psycopg.rows import dict_row
from .config import get_db_dsn

logger = logging.getLogger(__name__)


def get_conn():
    """Get a database connection using psycopg."""
    dsn = get_db_dsn()
    conn = psycopg.connect(dsn, row_factory=dict_row)
    return conn


def query_one(sql, params=()):
    """Execute a query and return one row as a dict."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()

