"""Safe loaders for the two public datasets."""

from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd

_SAFE_NUMPY = {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}
_SAFE_PANDAS = {"DataFrame", "Series", "BlockManager", "SingleBlockManager", "Index",
                "RangeIndex", "Int64Index", "_new_Index", "new_block", "_unpickle_block",
                "BlockPlacement"}  # fmt: skip
_RENAMED = {"pandas.indexes": "pandas.core.indexes", "pandas.core.indexes.numeric": "pandas"}


class _RestrictedUnpickler(pickle.Unpickler):
    """LSWMD.pkl comes from a third party, so only array/frame constructors may be loaded."""

    def find_class(self, module: str, name: str) -> Any:
        module = "builtins" if module == "__builtin__" else module  # Python 2 era pickle
        module = "copyreg" if module == "copy_reg" else module
        for old, new in _RENAMED.items():
            if module.startswith(old):
                module = module.replace(old, new)
        if name == "Int64Index":
            return pd.Index
        root = module.split(".")[0]
        if (root == "numpy" and name in _SAFE_NUMPY) or (root == "pandas" and name in _SAFE_PANDAS):
            return super().find_class(module, name)
        if module == "builtins" and name in {"slice", "object"}:
            return super().find_class(module, name)
        if module == "copyreg" and name == "_reconstructor":
            return super().find_class(module, name)
        if module == "_codecs" and name == "encode":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global: {module}.{name}")


def safe_load_pickle(handle: IO[bytes]) -> Any:
    return _RestrictedUnpickler(handle, encoding="latin1").load()


def load_lswmd(path: Path) -> pd.DataFrame:
    with path.open("rb") as handle:
        frame = safe_load_pickle(handle)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("LSWMD.pkl did not contain a DataFrame")
    return frame


def load_secom(raw_dir: Path) -> pd.DataFrame:
    """SECOM signals as float32, columns ``s000``..``s590``."""
    archive = raw_dir / "secom.zip"
    if archive.exists():
        with zipfile.ZipFile(archive) as zf:
            source: Any = io.BytesIO(zf.read("secom.data"))
    else:
        source = raw_dir / "secom.data"
    frame = pd.read_csv(source, sep=r"\s+", header=None, na_values="NaN", dtype=np.float32)
    frame.columns = pd.Index([f"s{i:03d}" for i in range(frame.shape[1])])
    return frame
