from pathlib import Path


def relative_to_dataset(dataset_root, path):
    """
    Return a POSIX-style path relative to dataset_root when possible.

    Example:
        dataset_root = .
        path = ./processed/xxx.npy
        return = processed/xxx.npy
    """
    root = Path(dataset_root).resolve()
    target = Path(path).resolve()

    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return target.as_posix()