"""Global-feature gallery exploitation (no dataset or identity dependencies)."""
from .context import GalleryContext, build_context
from .scorer import GalleryScorer
from .scores import normalize_scores, fuse_scores, gallery_loss
