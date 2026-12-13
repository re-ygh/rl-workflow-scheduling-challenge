import numpy as np


def displacement(finish, due, now):
    """Extra tardiness of the earliest-due OTHER ready task, in seconds."""
    rows, machines = finish.shape
    if rows < 2:
        return np.zeros_like(finish)
    first, second = np.argsort(due, kind="stable")[:2]
    rivals = np.full(rows, first)
    rivals[first] = second
    rival_finish = finish[rivals]
    # Waiting until the reservation ends delays the rival by at most its
    # projected completion offset. An alternative VM can avoid this wait.
    alternative = np.full_like(rival_finish, np.inf)
    if machines > 1:
        best = rival_finish.argmin(axis=1)
        alternative[:] = rival_finish.min(axis=1)[:, None]
        alternative[np.arange(rows), best] = np.partition(rival_finish, 1, axis=1)[:, 1]
    after = np.minimum(alternative, finish + rival_finish - now)
    before = rival_finish.min(axis=1)[:, None]
    return np.maximum(0, after - due[rivals, None]) - np.maximum(0, before - due[rivals, None])

