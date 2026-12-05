"""Historical reasoning-condition configurations.

T1 requests A/B choices with a ten-token limit. T2 requests a rationale and
uses an unvalidated 1,024-token starting budget. No T3 condition is configured.
The published streetscape pilot uses choice-only responses; see frozen_design.json
for its effective settings. Reasoning mode is independent of model checkpoint.
"""

CONDITIONS = {
    "t1": dict(
        with_reasoning=False,
        max_new_tokens=10,  # Baseline choice-only token limit.
    ),
    "t2": dict(
        with_reasoning=True,
        max_new_tokens=1024,  # Unvalidated reasoning-mode starting budget.
    ),
    # No native-reasoning condition is configured.
}


def get_condition(name: str) -> dict:
    """Return a condition configuration, raising ValueError for unknown names."""
    if name not in CONDITIONS:
        available = ", ".join(sorted(CONDITIONS))
        raise ValueError(f"Unknown condition {name!r}, available: {available}")
    return dict(CONDITIONS[name])  # Return a copy so callers cannot mutate the shared configuration.
