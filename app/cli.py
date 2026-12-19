"""Command line: `uv run python -m app.cli {migrate,ingest,search}`."""

import argparse
import json
import sys
from dataclasses import asdict

from app.db import pool
from app.db.migrate import upgrade_to_head
from app.log import configure_logging
from app.rag.embeddings import get_embedder
from app.rag.ingest import ingest
from app.rag.retrieval import hybrid_search
from app.settings import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="busyai")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate", help="apply database migrations")
    sub.add_parser("ingest", help="migrate, then (re)index data/kb into pgvector")
    search = sub.add_parser("search", help="hybrid search the knowledge base")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging("WARNING")
    if settings.database_url is None:
        print("DATABASE_URL is not set", file=sys.stderr)
        return 2
    url = settings.database_url.get_secret_value()

    if args.command in ("migrate", "ingest"):
        upgrade_to_head(url)
        if args.command == "migrate":
            print("migrations applied")
            return 0

    pool.open_pool(settings)
    try:
        embedder = get_embedder(settings)
        if args.command == "ingest":
            report = pool.run(lambda conn: ingest(conn, settings, embedder))
            print(json.dumps(asdict(report), indent=2))
        else:
            hits = pool.run(lambda conn: hybrid_search(conn, embedder, args.query, k=args.k))
            for h in hits:
                print(
                    f"{h.similarity:.3f}  rrf={h.score:.4f}  v={h.vector_rank} t={h.text_rank}  {h.id}"
                )
    finally:
        pool.close_pool()
    return 0


if __name__ == "__main__":
    sys.exit(main())
