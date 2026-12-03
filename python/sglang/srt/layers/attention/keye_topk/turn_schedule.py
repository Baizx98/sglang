"""Deterministic turn-admission clock for the opt-in live Keye experiment."""

import json
from pathlib import Path

_ready_mask = 0


def ready_claims():
    return _ready_mask


class TurnSchedule:
    def __init__(self, path):
        runs = json.loads(Path(path).read_text())
        self.owners = {rid: int(owner) for owner, sequence in runs.items() for rid in sequence}
        self.pending = {int(owner): list(sequence) for owner, sequence in runs.items()}
        self.seen = set()
        self.finished = set()
        self.positions = dict.fromkeys(self.pending, 0)
        self.due = dict.fromkeys(self.pending, 0)
        self.clock = 0
        self.started = False

    def eligible(self, requests, running):
        self.seen.update(r.rid for r in requests if r.rid in self.owners)
        if not self.started:
            self.started = self.seen == self.owners.keys()
        if not self.started:
            return [r for r in requests if r.rid not in self.owners]
        queued = {r.rid for r in requests}
        available = {owner: due for owner, due in self.due.items()
                     if self.pending[owner] and self.pending[owner][0] in queued}
        if not running and available and min(available.values()) > self.clock:
            self.clock = min(available.values())
        current = {self.pending[owner][0] for owner,due in available.items() if due <= self.clock}
        return [r for r in requests if r.rid in current or r.rid not in self.owners]

    def before_decode(self, batch, queue):
        global _ready_mask
        _ready_mask = 0
        if not self.started or not batch.forward_mode.is_decode():
            return
        for r in queue:
            owner = self.owners.get(r.rid)
            if (owner is not None and self.pending[owner] and self.pending[owner][0]==r.rid
                    and self.due[owner]<=self.clock):
                _ready_mask |= 1 << owner

    def after(self,batch):
        if not self.started or not batch.forward_mode.is_decode():
            return
        self.clock += 1
        for r in batch.reqs:
            if not r.finished() or r.rid in self.finished or r.rid not in self.owners:
                continue
            owner = self.owners[r.rid]
            if not self.pending[owner] or self.pending[owner][0] != r.rid:
                raise RuntimeError("Live turn scheduler completed a request out of order")
            self.finished.add(r.rid)
            self.pending[owner].pop(0)
            self.positions[owner] += 1
            wait = (4,32)[(owner+self.positions[owner])%2]
            self.due[owner] = self.clock+wait
