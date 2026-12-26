import json
import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeVision
from waferguard.agent.providers.factory import LLMResult, ProviderFactory
from waferguard.agent.security import issue_token
from waferguard.agent.service import build_services
from waferguard.agent.state import InvestigationState
from waferguard.api.main import create_app
from waferguard.config import Settings
from waferguard.core.audit import HashChainAuditLog
from waferguard.evaluation.agent_eval import build_cases, investigate, run_agent_eval
from waferguard.evaluation.rag_eval import run_rag_eval
from waferguard.rag.index import hashing_embedder


def services_for(settings: Settings, name: str = "test.jsonl"):
    return build_services(settings, FakeVision(settings), hashing_embedder(), name)


def test_rag_recall(fab: Settings) -> None:
    result = run_rag_eval(fab, hashing_embedder())
    assert result["queries"] == 50 and result["recall_at_3"] > 0.7


async def test_investigation_and_metrics(fab: Settings) -> None:
    services = services_for(fab)
    case = build_cases(fab)[0]
    state = await investigate(services, case)
    assert state.dossier is not None
    assert state.dossier.status == "PENDING_APPROVAL"
    assert state.dossier.d4_root_cause.module not in {"INSP", "TEST"}
    assert state.dossier.falsified_hypotheses and state.dossier.citations
    assert all(services.retriever.lookup(c) for c in state.dossier.citations)
    assert services.audit.verify_chain() == services.audit.head
    functions = {json.loads(x)["function"] for x in services.audit.path.read_text().splitlines()}
    assert len(functions) == 4


def test_agent_eval(fab: Settings) -> None:
    services = services_for(fab, "eval_test.jsonl")
    metrics = run_agent_eval(fab, services)
    assert metrics["downstream_blame_rate"] == 0
    assert metrics["falsification_rate"] == 1.0 and metrics["citation_validity"] == 1.0
    assert metrics["top3_accuracy"] >= metrics["top1_accuracy"] >= 0.5
    assert (fab.reports_dir / "agent_eval_v1.md").exists()


class _Scripted:
    name = "openai"

    def __init__(self, reply=None, error: Exception | None = None) -> None:
        self.reply, self.error = reply, error

    async def complete(self, messages, tools, response_model=None):
        if self.error:
            raise self.error
        allowed = json.loads(messages[-1].content)["supported_chambers"]
        data = self.reply(allowed)
        return LLMResult(json.dumps(data), response_model.model_validate(data))


@pytest.mark.parametrize(
    "provider,mode",
    [
        (_Scripted(lambda a: {"root_chamber_id": a[0], "problem_statement":
                              "Failures match the leading upstream chamber evidence."}), "LLM"),
        (_Scripted(lambda a: {"root_chamber_id": "INSP-11", "problem_statement": "x"}),
         "DEGRADED"),
        (_Scripted(error=TimeoutError()), "DEGRADED"),
    ],
)  # fmt: skip
async def test_llm_paths(fab: Settings, provider, mode: str) -> None:
    services = services_for(fab, "llm.jsonl")
    services.agent.provider = provider
    services.agent._llm_call = provider.complete
    case = build_cases(fab)[0]
    state = await investigate(services, case)
    assert state.dossier is not None and state.dossier.mode == mode
    assert state.dossier.d4_root_cause.chamber_id != "INSP-11"


async def test_novel_and_normal_lots(fab: Settings) -> None:
    services = services_for(fab, "novel.jsonl")
    index = services.vision.index
    zero = index[index["failure_type"].astype(str) == "Random"]["lot_id"].iloc[0]
    wafers = services.vision.lot_wafers(zero)
    state = await services.agent.run(
        InvestigationState("EXC-2026-1207-0900", zero, wafers, "INSP-11")
    )
    assert state.signature.label == "NOVEL"
    if state.dossier:
        assert state.dossier.d3_containment[0].action == "ENGINEER_REVIEW"


def test_api_flow(fab: Settings) -> None:
    app = create_app(fab, lambda s: services_for(s, "api.jsonl"))
    case = build_cases(fab)[0]
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.post("/v1/excursions", json={"lot_id": "nope"}).status_code == 404
        bad = {"lot_id": case["lot_id"], "wafer_ids": ["other-W01"]}
        assert client.post("/v1/excursions", json=bad).status_code == 422
        accepted = client.post("/v1/excursions", json={"lot_id": case["lot_id"]})
        assert accepted.status_code == 202
        case_id = accepted.json()["case_id"]
        stream = client.get(accepted.json()["stream_url"]).text
        assert "OBSERVE" in stream and "done" in stream
        for _ in range(100):
            view = client.get(f"/v1/excursions/{case_id}").json()
            if view["status"] != "INVESTIGATING":
                break
            time.sleep(0.05)
        assert view["status"] == "PENDING_APPROVAL" and view["actions_recorded"] == []

        url = f"/v1/dossiers/{case_id}/approve"
        refused = client.post(url, json={"engineer_id": "eng1", "token": "0" * 64})
        assert refused.status_code == 403
        assert app.state.wg.executor.executed == []
        token = issue_token("test-secret", case_id, "eng1")
        ok = client.post(url, json={"engineer_id": "eng1", "token": token})
        assert ok.status_code == 200 and ok.json()["status"] == "APPROVED"
        assert ok.json()["actions_recorded"]
        assert client.post(url, json={"engineer_id": "eng1", "token": token}).status_code == 409

        health = client.get("/v1/health").json()
        assert health["status"] == "OK" and set(health["breakers"]) == {
            "telemetry_store", "rag", "llm"}  # fmt: skip
        wafer = view["wafer_ids"][0]
        assert len(client.get(f"/v1/wafers/{wafer}").json()["die"]) == 64
        assert client.get("/v1/wafers/none").status_code == 404
        assert client.get("/v1/excursions/none").status_code == 404
    HashChainAuditLog(fab.artifacts_dir / "audit" / "api.jsonl")


def test_approvals_disabled_without_secret(fab: Settings) -> None:
    settings = Settings(root=fab.root, approval_secret=None)
    app = create_app(settings, lambda s: services_for(s, "nosecret.jsonl"))
    case = build_cases(fab)[0]
    with TestClient(app) as client:
        case_id = client.post("/v1/excursions", json={"lot_id": case["lot_id"]}).json()["case_id"]
        response = client.post(f"/v1/dossiers/{case_id}/reject",
                               json={"engineer_id": "eng1", "token": "0" * 64})  # fmt: skip
        assert response.status_code == 503


def test_unknown_provider(fab: Settings) -> None:
    with pytest.raises(ValueError):
        ProviderFactory.create(Settings(llm_provider="nope"))
