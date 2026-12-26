import hashlib
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def files_sha256(root, paths):
    """One hash over the names relative to root and the contents of paths, in the given order."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{path.relative_to(root)} {file_sha256(path)}\n".encode())
    return digest.hexdigest()


def sizes_sha256(paths):
    """Names and sizes only: a data set is too large to read at every start."""
    digest = hashlib.sha256()
    for path in map(Path, paths):
        digest.update(f"{path.name} {path.stat().st_size}\n".encode())
    return digest.hexdigest()


def base_files(directory):
    """All files of the base model folder except the metadata of the download client in .cache."""
    directory = Path(directory)
    paths = [path for path in sorted(directory.rglob("*")) if path.is_file()]
    return [path for path in paths if ".cache" not in path.relative_to(directory).parts]


def base_sha256(directory):
    return files_sha256(Path(directory), base_files(directory))
