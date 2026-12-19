"""Greedy list scheduling with mold constraints (instances A and B).

Jobs are considered in the order of the input file. Each time a machine
becomes free it takes the first job of that list whose mold is not being used
by the other machine (see ``src.decoder.list_schedule``).
"""
from __future__ import annotations

from .base import Scheduler
from .decoder import list_schedule
from .instance import Instance


class GreedyScheduler(Scheduler):
    name = "Greedy"

    def _schedule(self, inst: Instance):
        return list_schedule(inst, range(inst.nb_tasks))
