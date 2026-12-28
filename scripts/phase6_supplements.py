"""Run matched authentic controls for the earlier offline interventions."""

import pandas as pd
from phase6_native import ROOT
from run_phase2 import save_frame
from run_phase6 import Study

from intelligence.contextual_steering import Arm


def main():
    study = Study()
    rows = study.origins[study.origins.phase6_diagnostic]
    data = [
        study.run_arm(rows, "validation", name, arm)
        for name, arm in (
            ("supported_reference", Arm("robustness", "N10", "S2", offline=True)),
            ("factual_reference", Arm("robustness", "N4", "S1", offline=True)),
            ("compact_reference", Arm("robustness", "N1", "S1", offline=True)),
        )
    ]
    save_frame(ROOT / "offline-supplements.parquet", pd.concat(data, ignore_index=True))


if __name__ == "__main__":
    main()
