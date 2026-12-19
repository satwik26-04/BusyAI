"""Local dev server: `uv run python -m app` (auto-reload, works on Windows)."""

import os
import sys

import uvicorn


def main() -> None:
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "8000")),
        reload=True,
        # Psycopg async cannot use the Windows Proactor loop; Linux (prod) keeps the default.
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )


if __name__ == "__main__":
    main()
