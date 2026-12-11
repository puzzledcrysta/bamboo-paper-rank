"""Bamboo Paper Rank: deterministic micro-batch ranking for rare-book conservation paper."""

from .archive_db.service import ArchiveDbService
from .fiber_norm.service import FiberNormService
from .folio_intake.service import FolioIntakeService
from .folio_probe.service import FolioProbeService
from .grain_gate.service import GrainGateService
from .laid_reduce.service import LaidReduceService
from .paper_ranker.service import PaperRankerService
from .rank_audit.service import RankAuditService

__version__ = "0.1.0"

__all__ = [
    "ArchiveDbService",
    "FiberNormService",
    "FolioIntakeService",
    "FolioProbeService",
    "GrainGateService",
    "LaidReduceService",
    "PaperRankerService",
    "RankAuditService",
    "__version__",
]
