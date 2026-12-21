"""Add the same opt-in profiler and teacher to the standalone GDN worker."""
from replay_worker import Diagnostics
from window_worker import WindowWorker

from gdn_pack.worker import GdnPackWorker


class PackCheckWorker(Diagnostics, GdnPackWorker, WindowWorker):
    pass
