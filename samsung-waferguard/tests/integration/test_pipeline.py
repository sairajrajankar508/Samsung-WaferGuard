import numpy as np
import pandas as pd

from waferguard.config import Settings
from waferguard.data.wafer_maps import build_channels, export_npz, resize_nearest
from waferguard.features.telemetry import SUMMARY_COLUMNS, downcast, memory_mb
from waferguard.models.dataset import MemmapWaferDataset, iter_wafer_batches


def test_resize_and_channels() -> None:
    stack = np.array([[[0, 1], [2, 1]]], dtype=np.uint8)
    out = resize_nearest(stack, 4)
    assert set(np.unique(out).tolist()) <= {0, 1, 2} and out.shape == (1, 4, 4)
    channels = build_channels(out)
    assert channels.shape == (1, 3, 4, 4)
    assert ((channels[0, 2] > 0) == (out[0] > 0)).all()


def test_splits_and_memmap(fab: Settings) -> None:
    out = fab.processed_dir
    index = pd.read_parquet(out / "wafer_maps_index.parquet")
    known = index[index["split"] != "zero_day"]
    assert known.groupby("lot_id")["split"].nunique().max() == 1
    zero = index["failure_type"].isin(["Near-full", "Random"])
    assert (index.loc[zero, "split"] == "zero_day").all()
    data = MemmapWaferDataset(out / "wafer_maps.npy", index)
    maps, label, row = data[3]
    assert maps.shape == (3, 64, 64) and row == 3 and len(data) == len(index)
    batches = list(iter_wafer_batches(out / "wafer_maps.npy", index.head(10), 4))
    assert [len(ids) for _, _, ids in batches] == [4, 4, 2]
    export_npz(fab, limit=5)
    with np.load(out / "wafer_maps.npz") as saved:
        assert saved["X"].shape == (5, 3, 64, 64)


def test_context_tables(fab: Settings) -> None:
    out = fab.processed_dir
    steps = pd.read_parquet(out / "tool_routing_steps.parquet")
    assert (steps.groupby("lot_id", observed=True).size() == 14).all()
    truth = pd.read_parquet(out / "root_causes.parquet")
    assert len(truth) and not truth["chamber_id"].str.match("INSP|TEST").any()
    summary = pd.read_parquet(out / "lot_sensor_summary.parquet")
    assert list(summary.columns[1:]) == SUMMARY_COLUMNS and len(SUMMARY_COLUMNS) == 48


def test_clock_offsets_recovered(fab: Settings) -> None:
    out = fab.processed_dir
    true = pd.read_parquet(out / "clock_offsets_true.parquet")
    estimated = pd.read_parquet(out / "clock_offsets_estimated.parquet")
    both = estimated.merge(true, on="chamber_id")
    assert len(both) == 18
    assert (both["estimated_offset_s"] - both["true_offset_s"]).abs().max() <= 10


def test_downcast_saves_memory() -> None:
    frame = pd.DataFrame({"a": np.zeros(1000), "b": np.arange(1000),
                          "c": np.array(["x"] * 1000, dtype=object)})  # fmt: skip
    assert memory_mb(downcast(frame)) < 0.4 * memory_mb(frame)
