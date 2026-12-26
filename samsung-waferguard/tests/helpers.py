from waferguard.domain.schemas import (
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    RootCause,
)


def dossier(root: RootCause) -> EightDDossier:
    return EightDDossier(
        case_id="EXC-2026-1207-0001",
        d2_problem="Edge ring failures observed on nine of twenty five wafers in the lot.",
        d3_containment=[ContainmentAction(action="MONITOR", target="x", rationale="y")],
        d4_root_cause=root,
        falsified_hypotheses=[
            FalsifiedHypothesis(chamber_id="CVD-03A", module="CVD", evidence="lift 1.02x")
        ],
        d5_corrective=[],
        citations=["SOP-ETCH-114.3"],
        ranked_chambers=[root.chamber_id],
    )
