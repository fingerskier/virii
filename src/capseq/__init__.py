"""capseq — viral capability prediction from genome sequence (POC).

Predict a virus's *capabilities* (Baltimore class, host domain) directly from raw
genome sequence, and measure whether a learned model generalizes to viral clades
absent from training — where k-mer/alignment lookup tools structurally fail.

See VIRII_PLAN.md for the thesis, phases, and exit gates.
"""

__version__ = "0.1.0"

# Canonical label spaces (frozen in Phase 0 — see PLAN.md "Prediction targets").
BALTIMORE_CLASSES = [
    "dsDNA",
    "ssDNA",
    "dsRNA",
    "ssRNA(+)",
    "ssRNA(-)",
    "ssRNA-RT",
    "dsDNA-RT",
]
HOST_DOMAINS = ["Bacteria", "Archaea", "Eukaryota"]
LIFESTYLES = ["temperate", "virulent"]

TARGET_CLASSES = {
    "baltimore": BALTIMORE_CLASSES,
    "host_domain": HOST_DOMAINS,
    "lifestyle": LIFESTYLES,
}
