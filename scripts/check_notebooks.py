"""Run each notebook in a fresh kernel, saving only fully successful outputs."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    folder = Path(__file__).resolve().parents[1] / "notebooks"
    for path in sorted(folder.glob("*.ipynb")):
        print(path.name, flush=True)
        book = nbformat.read(path, as_version=4)
        NotebookClient(
            book, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(folder)}}
        ).execute()
        nbformat.validate(book)
        nbformat.write(book, path)


if __name__ == "__main__":
    main()
