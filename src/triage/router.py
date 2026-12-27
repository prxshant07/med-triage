# src/triage/router.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

Modality = Literal["cxr", "dr", "skin"]


@dataclass
class TriageDecision:
    modality: Modality
    status: Literal["AUTO_TRIAGE", "REFER_TO_SPECIALIST"]
    reason: str
    predictive_entropy: float
    mutual_information: float
    top_label: str
    top_probability: float
    probabilities: Dict[str, float]


class TriageRouter:
    def __init__(self, thresholds: Dict[Modality, Dict[str, float]]) -> None:
        self.thresholds = thresholds

    def decide(
        self,
        modality: Modality,
        labels: list[str],
        mean_probs: list[float],
        entropy: float,
        mutual_info: float,
    ) -> TriageDecision:
        cfg = self.thresholds[modality]
        max_entropy = cfg["max_entropy"]
        max_mi = cfg["max_mi"]
        min_prob = cfg.get("min_top_prob", 0.0)

        probs_map = {lbl: float(p) for lbl, p in zip(labels, mean_probs)}
        top_idx = max(range(len(mean_probs)), key=lambda i: mean_probs[i])
        top_label = labels[top_idx]
        top_prob = float(mean_probs[top_idx])

        reasons = []
        if entropy >= max_entropy:
            reasons.append(f"entropy {entropy:.3f} >= {max_entropy:.3f}")
        if mutual_info >= max_mi:
            reasons.append(f"epistemic MI {mutual_info:.3f} >= {max_mi:.3f}")
        if top_prob < min_prob:
            reasons.append(f"top prob {top_prob:.3f} < {min_prob:.3f}")

        if reasons:
            return TriageDecision(
                modality=modality,
                status="REFER_TO_SPECIALIST",
                reason="; ".join(reasons),
                predictive_entropy=float(entropy),
                mutual_information=float(mutual_info),
                top_label=top_label,
                top_probability=top_prob,
                probabilities=probs_map,
            )

        return TriageDecision(
            modality=modality,
            status="AUTO_TRIAGE",
            reason="within calibrated confidence bounds",
            predictive_entropy=float(entropy),
            mutual_information=float(mutual_info),
            top_label=top_label,
            top_probability=top_prob,
            probabilities=probs_map,
        )