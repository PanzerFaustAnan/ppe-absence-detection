"""
Make a downloaded MLflow store usable on this computer.

MLflow saves absolute artifact paths (where the store was created, e.g. /kaggle/working/mlflow).
This rewrites them, once, to wherever the store folder is now.

    python scripts/mlflow_relocate.py path/to/mlflow
    mlflow ui --backend-store-uri sqlite:///path/to/mlflow/mlflow.db
"""
import sqlite3
import sys
from pathlib import Path

OLD = "/kaggle/working/mlflow"


def relocate(store: Path, old: str = OLD) -> int:
    store = store.resolve()
    db = store / "mlflow.db"
    if not db.exists():
        sys.exit(f"No mlflow.db in {store}")
    new_uri = store.as_uri()                    # file:///C:/Users/... or file:///home/...
    new_plain = store.as_posix()                # C:/Users/... or /home/...
    con = sqlite3.connect(db)
    changed = 0
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    for table in tables:
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")') if "CHAR" in r[2].upper() or "TEXT" in r[2].upper()]
        for col in cols:
            for before, after in [(f"file://{old}", new_uri), (old, new_plain)]:
                cur = con.execute(f'UPDATE "{table}" SET "{col}" = REPLACE("{col}", ?, ?) WHERE "{col}" LIKE ?',
                                  (before, after, f"%{before}%"))
                changed += cur.rowcount
    con.commit(); con.close()
    return changed


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "mlflow")
    n = relocate(folder)
    print(f"Updated {n} stored path(s) -> {folder.resolve()}")
    print(f"Now run:  mlflow ui --backend-store-uri sqlite:///{(folder.resolve() / 'mlflow.db').as_posix()}")
