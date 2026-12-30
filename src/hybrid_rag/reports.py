"""Wrong answers that people reported, waiting to become golden questions."""

from psycopg_pool import ConnectionPool


def add(pool: ConnectionPool, tenant_id: int, question: str, answer: str, comment: str) -> int:
    with pool.connection() as conn:
        return conn.execute(
            """
            INSERT INTO reports (tenant_id, question, answer, comment)
            VALUES (%s, %s, %s, %s) RETURNING id
            """,
            [tenant_id, question, answer, comment],
        ).fetchone()["id"]


def unused(pool: ConnectionPool, tenant_id: int) -> list[dict]:
    with pool.connection() as conn:
        return conn.execute(
            """
            SELECT id, question, answer, comment, created_at FROM reports
            WHERE tenant_id = %s AND used_at IS NULL ORDER BY id
            """,
            [tenant_id],
        ).fetchall()


def question(pool: ConnectionPool, tenant_id: int, report_id: int) -> str | None:
    return next((r["question"] for r in unused(pool, tenant_id) if r["id"] == report_id), None)


def mark_used(pool: ConnectionPool, tenant_id: int, report_id: int) -> None:
    with pool.connection() as conn:
        conn.execute(
            "UPDATE reports SET used_at = now() WHERE tenant_id = %s AND id = %s",
            [tenant_id, report_id],
        )
