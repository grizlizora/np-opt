"""Air-gapped < 10 s micro-benchmark suite and 1:1 SOTA ablation harness."""

from np_opt.bench.compare_sota import (
    ABLATION_ROUTING,
    run_hard_sat_comparison,
    run_heldout_cvrp,
    run_sota_ablation_suite,
)
from np_opt.bench.micro_suite import (
    MicroSuiteReport,
    build_micro_instances,
    run_micro_suite,
)
from np_opt.bench.scale_suite import (
    build_hard10_sat_instances,
    run_sat_hard10_suite,
    run_scale_cvrp_suite,
    summarize_sat_solver,
)

__all__ = [
    "ABLATION_ROUTING",
    "MicroSuiteReport",
    "build_hard10_sat_instances",
    "build_micro_instances",
    "run_hard_sat_comparison",
    "run_heldout_cvrp",
    "run_micro_suite",
    "run_sat_hard10_suite",
    "run_scale_cvrp_suite",
    "run_sota_ablation_suite",
    "summarize_sat_solver",
]
