"""Language router - the zero-training counterpart of the fusion detector.

Sends each claim to one of two already-trained detectors by its script: Bangla
claims (Bengali Unicode block) go to the Bangla specialist, everything else goes to
the multilingual encoder. It uses the SAME two encoders and the SAME script-based
language signal as the fusion detector, combined by a hard switch instead of a
learned gate. So it isolates exactly one question: does the learned gate add
anything over simply picking the right encoder per language?

The pairing is read from config.FUSION_* - it is fixed by the fusion architecture,
never chosen by looking at test scores - so the router is a legitimate held-out
result rather than a test-set-selected one.
"""
import re

import numpy as np

from config import TRANSFORMER_MODELS, FUSION_BANGLA_MODEL, FUSION_MULTI_MODEL

ROUTER_NAME = "Router"

_BENGALI = re.compile("[\u0980-\u09FF]")


def _display_name(hf_id):
    """Benchmark display name for a HuggingFace checkpoint id, if it is a baseline."""
    for name, model_id in TRANSFORMER_MODELS.items():
        if model_id == hf_id:
            return name
    return None


ROUTER_BANGLA = _display_name(FUSION_BANGLA_MODEL)   # -> "BanglaBERT"
ROUTER_OTHER = _display_name(FUSION_MULTI_MODEL)     # -> "XLM-R"


def script_is_bangla(texts):
    """Same rule as fusion_model.detect_lang_id: Bangla iff more than half of the
    letters fall in the Bengali block. Never reads the dataset's language field."""
    out = np.zeros(len(texts), dtype=bool)
    for i, t in enumerate(texts):
        t = str(t)
        alpha = sum(ch.isalpha() for ch in t)
        out[i] = bool(alpha) and len(_BENGALI.findall(t)) / alpha > 0.5
    return out


def route(preds_by_model, texts):
    """Routed test predictions, or None while either component is not trained."""
    if not ROUTER_BANGLA or not ROUTER_OTHER:
        return None
    if ROUTER_BANGLA not in preds_by_model or ROUTER_OTHER not in preds_by_model:
        return None
    return np.where(script_is_bangla(texts),
                    preds_by_model[ROUTER_BANGLA], preds_by_model[ROUTER_OTHER])
