"""Keep the real-database gate isolated from application configuration."""

from pathlib import Path

import pytest

from config.integration import IntegrationSettings


def test_integration_url_does_not_fall_back_to_application_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("KT_TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/application")
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("KT_TEST_DATABASE_URL=postgresql://localhost/kt_test_dotenv\n")
    assert IntegrationSettings().database_url() is None


@pytest.mark.parametrize(
    "value",
    [
        "not-a-url",
        "sqlite:///kt_test_file",
        "postgresql://remote.example/kt_test_remote",
        "postgresql://localhost/application",
        "postgresql://localhost/",
        "postgresql://localhost/kt_test_local?host=remote.example",
    ],
)
def test_integration_url_rejects_unsafe_targets(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("KT_TEST_DATABASE_URL", value)
    with pytest.raises(ValueError):
        IntegrationSettings().database_url()


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_integration_url_accepts_loopback_and_hides_secrets(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv(
        "KT_TEST_DATABASE_URL", f"postgresql://test:fake-secret@{host}/kt_test_local"
    )
    settings = IntegrationSettings()
    url = settings.database_url()
    assert url is not None and url.drivername == "postgresql+psycopg"
    assert "fake-secret" not in repr(settings)
    assert "fake-secret" not in str(url)
