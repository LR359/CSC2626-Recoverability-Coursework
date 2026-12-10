"""Explicit finite-mode evidence semantics; no hidden mode enters observations."""

MODES = ("cross_then_pause", "wait_on_sidewalk")
CANDIDATES = ("brake", "nominal")


def aggregate_modes(evidence, compatible_modes=MODES):
    """Universal support needs every compatible mode; a valid failure refutes.

    The caller must establish common public history before declaring modes compatible.
    Missing/invalid evidence remains unresolved, never zero-valued supervision.
    A margin is returned only when all compatible per-mode margins are resolved.
    """
    if not compatible_modes:
        raise ValueError("An empty compatibility set cannot certify recovery")
    rows = [evidence.get(mode, {}) for mode in compatible_modes]
    statuses = [row.get("status", "UNRESOLVED") for row in rows]
    if any(s not in ("SUPPORTED", "REFUTED", "UNRESOLVED") for s in statuses):
        raise ValueError("Unexpected evidence status")
    complete = all(s != "UNRESOLVED" for s in statuses)
    status = "REFUTED" if "REFUTED" in statuses else "SUPPORTED" if complete else "UNRESOLVED"
    margin = min(float(row["margin"]) for row in rows) if complete else None
    return dict(
        status=status,
        margin=margin,
        margin_resolved=complete,
        classification_resolved=status != "UNRESOLVED",
        modes=list(compatible_modes),
    )
