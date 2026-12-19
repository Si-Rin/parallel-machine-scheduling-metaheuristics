"""LPT: Longest Processing Time first, with mold constraints.

Jobs are sorted by non-increasing duration (ties: input order) and given to
the shared list-scheduling decoder (``src.decoder.list_schedule``): each time
a machine is free it takes the first job of that list whose mold is
available. For the plain makespan problem LPT is the classic strong rule
(Graham: at most 4/3 - 1/(3m) times the optimum), because small jobs are left
at the end to even out the machine loads.
"""
from __future__ import annotations

from .base import Scheduler
from .decoder import list_schedule
from .instance import Instance


class LPTScheduler(Scheduler):
    name = "LPT"

    def _schedule(self, inst: Instance):
        order = sorted(range(inst.nb_tasks), key=lambda j: (-inst.durations[j], j))
        return list_schedule(inst, order)
