"""Apply the HELIOS AI conversation and memory PostgreSQL schema."""

from __future__ import annotations

from api.memory_store import create_store_from_environment


def main() -> int:
    store = create_store_from_environment()
    store.apply_schema()
    print("HELIOS AI memory schema is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
