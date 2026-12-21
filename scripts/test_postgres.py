"""Run integration checks on a private native PostgreSQL cluster; stop it afterward.

uv run --no-sync python -m scripts.test_postgres --postgres-bin "C:/Program Files/PostgreSQL/18/bin"
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import psycopg
from psycopg import sql
from sqlalchemy import URL


def run_checks(postgres_bin: Path, *, report: Path | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    executable = ".exe" if os.name == "nt" else ""
    initdb, pg_ctl = (postgres_bin / (name + executable) for name in ("initdb", "pg_ctl"))
    if not initdb.is_file() or not pg_ctl.is_file():
        raise ValueError("postgres-bin must contain initdb and pg_ctl")
    directory = (root / ".models" / "postgres-tests" / uuid.uuid4().hex).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("test cluster must remain within the workspace")
    directory.mkdir(parents=True, exist_ok=False)
    password_file, data = directory / "password.txt", directory / "data"
    password = secrets.token_urlsafe(32)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW
    else:
        flags = 0

    def control(arguments: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
        # Windows server descendants can inherit pipe handles after pg_ctl exits.
        # File-backed output lets subprocess wait for pg_ctl itself without hanging.
        output = directory / ("control-" + uuid.uuid4().hex + ".log")
        with output.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                arguments,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                creationflags=flags,
            )
        return subprocess.CompletedProcess(
            arguments, result.returncode, output.read_text(encoding="utf-8"), ""
        )

    started_server = False
    startup_attempted = False
    exit_code = 2
    server_version = "unknown"
    started = time.perf_counter()
    try:
        password_file.write_text(password, encoding="utf-8")
        initialized = control(
            [
                str(initdb),
                "-D",
                str(data),
                "-U",
                "kt_test",
                "--encoding=UTF8",
                "--locale=C",
                "--auth=scram-sha-256",
                "--pwfile=" + str(password_file),
            ]
        )
        password_file.unlink(missing_ok=True)
        (directory / "initdb.log").write_text(
            initialized.stdout + initialized.stderr, encoding="utf-8"
        )
        if initialized.returncode:
            raise RuntimeError(
                "private PostgreSQL initialization failed; inspect local installation"
            )
        startup_attempted = True
        launched = control(
            [
                str(pg_ctl),
                "-D",
                str(data),
                "-l",
                str(directory / "server.log"),
                "-o",
                f"-h 127.0.0.1 -p {port}",
                "-w",
                "-t",
                "30",
                "start",
            ]
        )
        if launched.returncode:
            raise RuntimeError("private PostgreSQL startup failed; inspect ignored server.log")
        started_server = True
        database = "kt_test_local_" + uuid.uuid4().hex[:12]
        with psycopg.connect(
            host="127.0.0.1",
            port=port,
            user="kt_test",
            password=password,
            dbname="postgres",
            autocommit=True,
            connect_timeout=5,
        ) as connection:
            connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
            row = connection.execute("SHOW server_version").fetchone()
            server_version = str(row[0]) if row else "unknown"
        url = URL.create(
            "postgresql+psycopg",
            username="kt_test",
            password=password,
            host="127.0.0.1",
            port=port,
            database=database,
        ).render_as_string(hide_password=False)
        environment = os.environ.copy()
        environment.update(
            {
                "KT_TEST_DATABASE_URL": url,
                "DATABASE_URL": url,
                "OLLAMA_BASE_URL": "http://127.0.0.1:9",
                "EMBED_CACHE_ENABLED": "false",
                "VERIFICATION_ENABLED": "false",
                "RERANK_ENABLED": "false",
            }
        )
        print(f"Running isolated PostgreSQL {server_version} integration checks", flush=True)
        tests = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-m",
                "postgres",
                "--require-postgres",
                "tests/integration",
                "tests/test_connector_lifecycle.py",
                "--tb=short",
                "--junitxml=" + str(directory / "junit.xml"),
            ],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=300,
            creationflags=flags,
        )
        (directory / "pytest.log").write_text(tests.stdout + tests.stderr, encoding="utf-8")
        print(tests.stdout, end="", flush=True)
        print(tests.stderr, end="", file=sys.stderr, flush=True)
        exit_code = tests.returncode
    finally:
        password_file.unlink(missing_ok=True)
        if startup_attempted:
            # A startup timeout may still leave a running server. Check our private data
            # directory even when pg_ctl start did not report success.
            status = control([str(pg_ctl), "-D", str(data), "status"])
            if status.returncode == 0:
                stopped = control(
                    [str(pg_ctl), "-D", str(data), "-w", "-t", "30", "-m", "fast", "stop"]
                )
                if stopped.returncode:
                    raise RuntimeError(
                        "private PostgreSQL did not stop; inspect ignored server.log"
                    )
            elif status.returncode != 3:
                raise RuntimeError("could not confirm private PostgreSQL shutdown")
    if report is not None:
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        junit = directory / "junit.xml"
        if junit.exists():
            for suite in ET.parse(junit).getroot().iter("testsuite"):
                for key in counts:
                    counts[key] += int(suite.attrib.get(key, "0"))
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "postgres_version": server_version,
                    "exit_code": exit_code,
                    "pytest": counts,
                    "elapsed_seconds": time.perf_counter() - started,
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "private_cluster_stopped": started_server,
                    "application_database_modified": False,
                    "real_ai_or_vector_services_used": False,
                    "scope": (
                        "real migrations and PostgreSQL transactions/locks; "
                        "controlled AI/vector adapters"
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return exit_code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    detected = shutil.which("initdb")
    parser.add_argument(
        "--postgres-bin", type=Path, default=Path(detected).parent if detected else None
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.postgres_bin is None:
        parser.error("provide --postgres-bin for the installed PostgreSQL binaries")
    try:
        return run_checks(args.postgres_bin, report=args.report)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, psycopg.Error) as exc:
        print(f"PostgreSQL checks failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
