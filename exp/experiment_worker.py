"""Command prefix for a native Experiment executable or a managed snapshot."""

from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "native/build/cpp/Experiment"


def default_worker(snapshot):
    return NATIVE if NATIVE.is_file() else snapshot


def is_dll(worker):
    return Path(worker).suffix.lower() == ".dll"


def worker_prefix(worker, dotnet):
    path = Path(worker).resolve()
    if is_dll(path):
        return [str(dotnet() if callable(dotnet) else dotnet), str(path)]
    return [str(path)]
