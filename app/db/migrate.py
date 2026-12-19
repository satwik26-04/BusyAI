"""Run Alembic migrations programmatically (at start-up and from the CLI)."""

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config

from app.db.pool import sqlalchemy_url

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def alembic_config(database_url: str) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    # ConfigParser treats % as interpolation; escape it in passwords.
    cfg.set_main_option("sqlalchemy.url", sqlalchemy_url(database_url).replace("%", "%%"))
    cfg.attributes["configure_logger"] = False
    return cfg


def upgrade_to_head(database_url: str) -> None:
    logger.info("running database migrations")
    command.upgrade(alembic_config(database_url), "head")
