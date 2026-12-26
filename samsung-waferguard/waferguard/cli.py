"""``python -m waferguard.cli <step>`` (the Makefile is a thin wrapper around this)."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from waferguard.config import Settings


def cmd_data(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.data.fab_context import build_fab_context
    from waferguard.data.loaders import load_lswmd, load_secom
    from waferguard.data.sop_corpus import ensure_corpus
    from waferguard.data.wafer_maps import build_wafer_maps

    if not args.context_only:
        frame = load_lswmd(settings.raw_dir / "LSWMD.pkl")
        index = build_wafer_maps(frame, settings)
        del frame
        print(index.groupby(["split", "failure_type"], observed=True).size().to_string())
    ensure_corpus(settings.sop_path)
    return build_fab_context(settings, load_secom(settings.raw_dir))


def cmd_features(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.features.polar import build_polar_features
    from waferguard.features.telemetry import build_telemetry_features

    start = time.perf_counter()
    build_polar_features(settings)
    polar_s = time.perf_counter() - start
    start = time.perf_counter()
    stats = build_telemetry_features(settings)
    stats |= {"polar_seconds": polar_s, "telemetry_seconds": time.perf_counter() - start}
    path = settings.reports_dir / "features_stats.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(stats, indent=2))
    return stats


def cmd_train(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.models.trainer import TrainConfig, train_and_register

    config = TrainConfig.from_yaml(settings.configs_dir / "train.yaml")
    if args.epochs:
        config = config.model_copy(update={"epochs": args.epochs})
    return train_and_register(settings, config)


def cmd_experiments(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.evaluation.experiments import run_experiments

    return run_experiments(settings)


def cmd_eval(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.evaluation.agent_eval import run_agent_eval
    from waferguard.evaluation.vision_eval import run_vision_eval

    return {"vision": run_vision_eval(settings), "agent": run_agent_eval(settings)}


def cmd_agent_eval(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.evaluation.agent_eval import run_agent_eval

    return run_agent_eval(settings)


def cmd_index(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.evaluation.rag_eval import run_rag_eval
    from waferguard.rag.index import build_index

    build_index(settings)
    return run_rag_eval(settings)


def cmd_perf(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.evaluation.perf import run_perf

    return run_perf(settings)


def cmd_serve(settings: Settings, args: argparse.Namespace) -> Any:
    import uvicorn

    uvicorn.run("waferguard.api.main:app", host=args.host, port=args.port)


def cmd_token(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.agent.security import issue_token

    if settings.approval_secret is None:
        raise SystemExit("Set WG_APPROVAL_SECRET (environment or .env) before issuing tokens.")
    secret = settings.approval_secret.get_secret_value()
    print(issue_token(secret, args.case_id, args.engineer_id))


def cmd_verify_audit(settings: Settings, args: argparse.Namespace) -> Any:
    from waferguard.core.audit import HashChainAuditLog

    logs = sorted((settings.artifacts_dir / "audit").glob("*.jsonl"))
    return {path.name: HashChainAuditLog(path).head for path in logs}


COMMANDS = {
    "data": cmd_data, "features": cmd_features, "train": cmd_train,
    "experiments": cmd_experiments, "eval": cmd_eval, "agent-eval": cmd_agent_eval,
    "index": cmd_index, "perf": cmd_perf, "serve": cmd_serve, "token": cmd_token,
    "verify-audit": cmd_verify_audit,
}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="waferguard")
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--context-only", action="store_true", help="reuse existing wafer maps")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--case-id", default="")
    parser.add_argument("--engineer-id", default="")
    args = parser.parse_args(argv)
    result = COMMANDS[args.command](Settings(), args)
    if result is not None:
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
