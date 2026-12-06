"""Выполнить ноутбуки в текущем Python без глобальной установки ядра."""
import argparse
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec
from nbclient import NotebookClient


class LocalKernelManager(KernelManager):
    @property
    def kernel_spec(self):
        return KernelSpec(
            argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="Project Python", language="python",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.notebooks:
        notebook = nbformat.read(path, as_version=4)
        with tempfile.TemporaryDirectory() as runtime:
            manager = LocalKernelManager(connection_file=str(Path(runtime) / "kernel.json"))
            try:
                NotebookClient(notebook, timeout=600, km=manager, resources={"metadata": {"path": str(Path.cwd())}}).execute()
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
        nbformat.write(notebook, path)
        print(f"OK: {path}", flush=True)
