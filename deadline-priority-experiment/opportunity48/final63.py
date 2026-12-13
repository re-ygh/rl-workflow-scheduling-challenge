"""Frozen final replication. No new parameters or retuning."""
from dataclasses import replace

from .factor61 import Factor
from .replicate59 import experiment


class Final(Factor):
    def __call__(self, *args):
        if args[-1] == "cost":
            return replace(self.model, size=33)(*args)
        return super().__call__(*args)


if __name__ == "__main__":
    arms = "full cost flag33 learned33"
    experiment(63, arms, Final(), {a: 33 for a in arms.split()[1:]}, 4,
               ("compare60", "factor61", "final63"))
