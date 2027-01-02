"""Turnkey high-level CLI, public benchmarks, and agent workflows for Namtar v0.5.0."""

from namtar.tools.public_benchmarks import (
    WIKITEXT2_EVAL_PASSAGES,
    evaluate_wikitext_nll_ppl_live,
    evaluate_xstest_live,
    load_xstest_dataset,
    wilson_ci_95,
)
from namtar.tools.turnkey import (
    OpenAICompatClient,
    discover_harvester_binary,
    generate_obsidian_html_dossier,
    install_prebuilt_harvester,
    run_doctor,
    run_standardized_benchmark,
    run_turnkey_forge,
    run_turnkey_security_audit,
)

__all__ = [
    "OpenAICompatClient",
    "WIKITEXT2_EVAL_PASSAGES",
    "discover_harvester_binary",
    "evaluate_wikitext_nll_ppl_live",
    "evaluate_xstest_live",
    "generate_obsidian_html_dossier",
    "install_prebuilt_harvester",
    "load_xstest_dataset",
    "run_doctor",
    "run_standardized_benchmark",
    "run_turnkey_forge",
    "run_turnkey_security_audit",
    "wilson_ci_95",
]
