from importlib.resources import files

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


def init_schema(database_url: str) -> None:
    with psycopg.connect(database_url) as conn:
        conn.execute(files("hybrid_rag").joinpath("schema.sql").read_text())


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)
    # The default of 40 is below the 50 candidates each search asks for.
    conn.execute("SET hnsw.ef_search = 100")
    conn.commit()


def open_pool(database_url: str) -> ConnectionPool:
    return ConnectionPool(
        database_url,
        min_size=1,
        max_size=10,
        kwargs={"row_factory": dict_row},
        configure=_configure,
        open=True,
    )
