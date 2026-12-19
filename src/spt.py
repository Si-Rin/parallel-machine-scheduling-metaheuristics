"""SPT: Shortest Processing Time first, with mold constraints.

Jobs are sorted by non-decreasing duration (ties: input order) and given to
the shared list-scheduling decoder (``src.decoder.list_schedule``): each time
a machine is free it takes the first job of that list whose mold is
available. SPT is a classic rule for sum-of-completion-times objectives; for
the makespan it is expected to be weak, because the longest jobs come last.
"""
from __future__ import annotations

from .base import Scheduler
from .decoder import list_schedule
from .instance import Instance


class SPTScheduler(Scheduler):
    name = "SPT"

    def _schedule(self, inst: Instance):
        order = sorted(range(inst.nb_tasks), key=lambda j: (inst.durations[j], j))
        return list_schedule(inst, order)
