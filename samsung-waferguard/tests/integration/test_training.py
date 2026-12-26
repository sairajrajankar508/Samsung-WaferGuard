import json
from collections.abc import Iterator

import pytest
import torch

from waferguard.agent.security import looks_like_injection
from waferguard.cli import main
from waferguard.config import Settings
from waferguard.evaluation import experiments
from waferguard.evaluation.perf import run_perf
from waferguard.evaluation.vision_eval import run_vision_eval
from waferguard.models.inference import VisionService
from waferguard.models.trainer import TrainConfig, train_and_register


@pytest.fixture(autouse=True)
def _restore_denormals() -> Iterator[None]:
    """Training switches on flush-to-zero process-wide; Hypothesis needs it off."""
    yield
    torch.set_flush_denormal(False)


def test_train_evaluate_serve(fab: Settings, monkeypatch) -> None:
    config = TrainConfig(epochs=2, batch_size=32, samples_per_epoch=320, width=8, val_none_cap=50)
    result = train_and_register(fab, config)
    assert result["version"] == "v1"
    report = run_vision_eval(fab)
    assert 0 <= report["novelty"]["auroc_combined"] <= 1
    assert (fab.reports_dir / "figures" / "confusion_matrix.png").exists()

    service = VisionService(fab)
    wafers = service.lot_wafers("lot1")
    out = service.analyze_ids(wafers)
    assert len(out.results) == len(wafers) and out.model_version.endswith("v1")
    assert service.heatmap(wafers[0]).shape == (64, 64)

    monkeypatch.setattr(experiments, "RUNS", {"gamma0": {"gamma": 0.0}})
    monkeypatch.setattr(experiments, "BASE", config.model_copy(update={"epochs": 1}))
    experiments.run_experiments(fab)
    rows = json.loads((fab.reports_dir / "experiments.json").read_text())
    assert [r["run"] for r in rows] == ["baseline_lightgbm_polar", "gamma0"]

    perf = run_perf(fab, service, repeats=3, score_limit=64, embed_offline=True)
    assert perf["vision_single_ms_p95"] > 0
    assert not looks_like_injection("ok")


def test_cli_audit(capsys, monkeypatch) -> None:
    monkeypatch.setenv("WG_APPROVAL_SECRET", "s")
    main(["token", "--case-id", "EXC-2026-1207-0001", "--engineer-id", "e1"])
    assert len(capsys.readouterr().out.strip()) == 64
    main(["verify-audit"])
