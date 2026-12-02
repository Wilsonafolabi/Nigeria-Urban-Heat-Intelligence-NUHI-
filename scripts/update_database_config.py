from pathlib import Path

path = Path("services/nuhi_api/app/database.py")
original = path.read_text(encoding="utf-8")

marker = "class Base(DeclarativeBase):"

if marker not in original:
    raise RuntimeError("Could not find ORM model boundary. No changes made.")

existing_models_and_functions = original[original.index(marker):]

header = '''import os
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

from sqlalchemy import (
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    URL,
    create_engine,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)

# Resolve the NUHI project root independently of the current directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = PROJECT_ROOT / ".env"

if not ENV_FILE.is_file():
    raise RuntimeError(f"NUHI environment file not found: {ENV_FILE}")

# Root .env is the authoritative local configuration.
load_dotenv(ENV_FILE, override=True)

required_variables = (
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_PORT",
)

missing_variables = [
    name for name in required_variables
    if not os.getenv(name)
]

if missing_variables:
    raise RuntimeError(
        "Missing database configuration: "
        + ", ".join(missing_variables)
    )

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    host="127.0.0.1",
    port=int(os.environ["POSTGRES_PORT"]),
    database=os.environ["POSTGRES_DB"],
)

'''

path.write_text(
    header + existing_models_and_functions,
    encoding="utf-8"
)

print("database.py updated.")
print("Existing ORM models and persistence functions preserved.")
