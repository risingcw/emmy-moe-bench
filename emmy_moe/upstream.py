"""Cross-check a reference replay against emmy-ml's actual torch paging modules on CPU."""

import torch
from emmy import config
from emmy.compiler.backend.paging import PagingProgram, PagingUpdate


class Oracle:
    def __init__(self, n, k, budget):
        slots, fixed = config.paged_split(budget, n, k)
        self.n, self.k, self.slots = n, k, slots
        self.decide = PagingProgram().eval()
        self.update = PagingUpdate().eval()
        # Addresses are integer labels here. No weights are allocated or dereferenced.
        self.host = torch.arange(n)
        self.addresses = torch.arange(n, n + slots)
        self.table = torch.arange(n + 1)
        self.pages = torch.full((slots + 1,), n)
        self.locations = torch.full((n + 1,), slots)
        self.locations[:fixed] = -1
        self.ages = torch.zeros(slots + 1, dtype=torch.long)
        self.clock = torch.ones(1, dtype=torch.long)

    @torch.no_grad()
    def check(self, marked, moves, cache, ages):
        marks = torch.zeros(self.n + 1, dtype=torch.int32)
        marks[list(marked)] = 1
        blank = torch.zeros(self.k, dtype=torch.long)
        hit, miss, evict, pages, slots = self.decide(
            marks,
            self.pages,
            self.locations,
            self.ages,
            self.clock,
            blank,
            blank.clone(),
        )
        actual = [
            (p, s)
            for p, s in zip(pages.tolist(), slots.tolist(), strict=True)
            if p < self.n
        ]
        if actual != moves:
            raise AssertionError(
                f"step {self.clock.item()}: Emmy moves {actual}, expected {moves}"
            )
        self.table, self.pages, self.locations, self.ages, self.clock = self.update(
            self.table,
            self.pages,
            self.locations,
            self.ages,
            self.host,
            self.addresses,
            self.clock,
            hit,
            miss,
            evict,
        )
        if self.pages[:-1].tolist() != cache or self.ages[:-1].tolist() != ages:
            raise AssertionError(
                f"Emmy cache disagrees after step {self.clock.item() - 1}"
            )
        expected_table = list(range(self.n))
        for i, p in enumerate(cache):
            if p < self.n:
                expected_table[p] = self.n + i
        if self.table[:-1].tolist() != expected_table:
            raise AssertionError("Emmy page table mismatch")
