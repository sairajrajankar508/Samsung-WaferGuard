"""Week 1 EDA figures: examples, radial/angular profiles and a drift window."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from waferguard.config import KNOWN_CLASSES, ZERO_DAY_CLASSES, Settings
from waferguard.features.telemetry import load_features


def run_eda(settings: Settings) -> list[str]:
    out, figures = settings.processed_dir, settings.reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    index = pd.read_parquet(out / "wafer_maps_index.parquet")
    index["failure_type"] = index["failure_type"].astype(str)
    polar = pd.read_parquet(out / "polar_features.parquet")
    data = index[["wafer_id", "failure_type"]].merge(polar, on="wafer_id")
    maps = np.load(out / "wafer_maps.npy", mmap_mode="r")
    classes = [*KNOWN_CLASSES, *ZERO_DAY_CLASSES]
    rng = np.random.default_rng(settings.seed)

    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(figures / name, dpi=110)
        plt.close()

    _, axes = plt.subplots(len(classes), 5, figsize=(9, 1.8 * len(classes)))
    for row, name in enumerate(classes):
        rows = index.loc[index["failure_type"] == name, "row"].to_numpy()
        for ax, pick in zip(axes[row], rng.choice(rows, 5, replace=False), strict=True):
            ax.imshow(maps[pick, 0] + 2 * maps[pick, 1], vmin=0, vmax=2)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row][0].set_ylabel(name, fontsize=9)
    save("eda_examples.png")

    means = data.groupby("failure_type").mean(numeric_only=True)
    for prefix, count, filename in (("radial", 10, "eda_radial.png"),
                                    ("angular", 16, "eda_angular.png")):  # fmt: skip
        plt.figure(figsize=(8, 5))
        for name in classes:
            values = means.loc[name, [f"{prefix}_{k}" for k in range(count)]]
            plt.plot(range(1, count + 1), values.to_numpy(), marker="o", label=name)
        plt.xlabel(f"{prefix} bin")
        plt.ylabel("mean failing-die density")
        plt.legend(fontsize=8)
        save(filename)

    truth = pd.read_parquet(out / "root_causes.parquet")
    event = truth[truth["signature"] == "Donut"].iloc[0]
    features = load_features(out / "chamber_features", event["chamber_id"]).set_index("ts")
    pad = pd.Timedelta("8h")
    window = features.loc[event["start_ts"] - pad : event["end_ts"] + pad]
    plt.figure(figsize=(9, 3.5))
    plt.plot(window.index, window["hotplate_delta60"])
    plt.axvspan(event["start_ts"], event["end_ts"], alpha=0.2, color="red", label="injected drift")
    plt.title(f"{event['chamber_id']}: hotplate Z2 minus mean(Z1, Z3), 60 min")
    plt.legend()
    save("eda_drift_window.png")
    return sorted(p.name for p in figures.glob("eda_*.png"))


if __name__ == "__main__":
    print(run_eda(Settings()))
