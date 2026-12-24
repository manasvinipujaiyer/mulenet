"""What an investigator is shown: only what the checker could support.

A claim is kept if the checker marks it supported. A summary sentence is kept if it has at least
one citation and every one of its citations is a cite of a kept claim (for a structured flow claim,
``tx:<tx_index>`` counts as one). So no unsupported or uncheckable *claim* is shown, by
construction. A kept sentence can still word something wrongly: its text is not checked.
"""

from mulenet.alertpilot.summary_schema import INLINE_CITE, sentences
from mulenet.alertpilot.verify import AFTER_STOP, BRACKET, SUPPORTED, check_claim


def claim_cites(claim: dict) -> set[str]:
    named = {f"tx:{claim['tx_index']}"} if "tx_index" in claim else set()
    return set(claim["cites"]) | named


def filter_draft(draft: dict, pack: dict) -> dict:
    kept = [c for c in draft["claims"] if check_claim(c, pack)["verdict"] == SUPPORTED]
    allowed = set().union(*(claim_cites(c) for c in kept)) if kept else set()
    text = AFTER_STOP.sub(lambda m: f"{m[2]}{m[1]}", draft["summary"])
    every = sentences(text)
    shown = []
    for sentence in every:
        cites = [b[1:-1] for b in BRACKET.findall(sentence)]
        well_formed = all(INLINE_CITE.fullmatch(b) for b in BRACKET.findall(sentence))
        if cites and well_formed and set(cites) <= allowed:
            shown.append(sentence)
    return {
        "claims": kept,
        "summary": " ".join(shown),
        "claims_total": len(draft["claims"]),
        "sentences_total": len(every),
        "sentences_kept": len(shown),
    }
