"""Explicit, separate configuration for disposable PostgreSQL integration tests."""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL
from sqlalchemy.engine import make_url


class IntegrationSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")
    postgres_url: SecretStr | None = Field(default=None, validation_alias="KT_TEST_DATABASE_URL")

    def database_url(self) -> URL | None:
        if self.postgres_url is None:
            return None
        try:
            url = make_url(self.postgres_url.get_secret_value())
        except Exception:
            raise ValueError("invalid PostgreSQL integration URL") from None
        if (
            url.get_backend_name() != "postgresql"
            or url.host not in {"127.0.0.1", "localhost", "::1"}
            or not url.database
            or not url.database.startswith("kt_test_")
            or url.query
        ):
            raise ValueError(
                "integration tests require loopback PostgreSQL and a kt_test_ database"
            )
        return url.set(drivername="postgresql+psycopg")
