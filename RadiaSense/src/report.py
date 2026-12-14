from typing import Dict, List

DISCLAIMER = ("This is an AI-generated draft for educational/decision-support use only. "
              "It is NOT a medical diagnosis and must be reviewed by a qualified radiologist.")


def generate_report(probs: Dict[str, float], regions: Dict[str, str], threshold: float = 0.5) -> str:
    """Template-based structured report. Replace with an encoder-decoder
    (CNN + LSTM/Transformer) report generator for the advanced level."""
    findings = sorted([(k, v) for k, v in probs.items() if v >= threshold], key=lambda t: -t[1])
    lines: List[str] = ["FINDINGS:"]
    if not findings:
        lines.append("- No abnormality exceeded the confidence threshold.")
    for name, p in findings:
        loc = regions.get(name, "undetermined region")
        lines.append(f"- Possible {name.lower()} (confidence {p:.0%}); model attention in the {loc}.")
    lines.append("")
    lines.append("IMPRESSION:")
    if findings:
        lines.append("Findings suggestive of " + ", ".join(n.lower() for n, _ in findings[:3])
                     + ". Clinical correlation and radiologist review recommended.")
    else:
        lines.append("No significant abnormality detected by the model. Radiologist review recommended.")
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)


def bleu4(reference: str, candidate: str) -> float:
    """BLEU-4 for evaluating generated reports against ground truth."""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    return float(sentence_bleu([reference.lower().split()], candidate.lower().split(),
                               weights=(0.25, 0.25, 0.25, 0.25),
                               smoothing_function=SmoothingFunction().method1))
