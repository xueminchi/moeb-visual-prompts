"""Two NoCaps prompt searches for EmbeddingGemma 2."""

from moeb.config import ROOT

RELEASE = ROOT / "gepa-pilot"
DEFAULT = "search result"
SEEDS = (5363, 15363)
MODES = ("pilot", "short")
BASE = (
    DEFAULT,
    "image search",
    "image retrieval",
    "photo search",
    "visual search",
    "image matching",
    "caption matching",
    "photograph retrieval",
    "matching image",
)
FIXED = {
    "pilot": BASE
    + (
        "Find an image that matches the given caption.",
        "Retrieve the picture described by this text.",
        "Which photo matches this description?",
    ),
    "short": BASE + ("retrieval", "image", "image search result"),
}
