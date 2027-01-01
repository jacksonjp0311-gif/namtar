"""Turnkey high-level CLI and agent workflows for Namtar v0.4.0."""

from namtar.tools.turnkey import (
    OpenAICompatClient,
    generate_obsidian_html_dossier,
    run_doctor,
    run_standardized_benchmark,
    run_turnkey_forge,
    run_turnkey_security_audit,
)

__all__ = [
    "OpenAICompatClient",
    "generate_obsidian_html_dossier",
    "run_doctor",
    "run_standardized_benchmark",
    "run_turnkey_forge",
    "run_turnkey_security_audit",
]
