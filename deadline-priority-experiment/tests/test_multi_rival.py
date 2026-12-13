import unittest
import numpy as np
import importlib
from unittest.mock import patch
import run
import scheduler


class ReservationForecastTests(unittest.TestCase):
    def test_reservation_uses_busy_alternative_and_overlaps_transfer(self):
        with patch.multiple(run, Actor=run.Actor, Features=run.Features, DEFAULT=run.DEFAULT, VARIANTS=run.VARIANTS), patch.object(scheduler, "GAMMA", scheduler.GAMMA):
            reservation_loss = importlib.import_module("multi_rival").reservation_loss
        arrivals = np.array([[10., 0.], [14., 0.]])
        duration = np.array([[2., 4.], [2., 4.]])
        # VM B is busy until 11. Reserving A until 18 sends the first rival
        # to B at 11, finishing at 15 instead of 12. The chosen task is excluded.
        actual = reservation_loss(np.array([18., 18.]), arrivals, duration, np.array([0., 11.]),
                                  np.array([1, 0]), np.array([0, 1]), np.array([0, 0]),
                                  np.array([11., 14.]))
        np.testing.assert_array_equal(actual, [[3., 0.], [0., 0.]])

        # The transfer for rival 1 finishes after the new reservation ends.
        # Waiting on the machine therefore adds zero delay.
        actual = reservation_loss(np.array([12.]), arrivals[1:, :1], duration[1:, :1],
                                  np.array([0.]), np.array([0]), np.array([1]),
                                  np.array([0]), np.array([14.]))
        np.testing.assert_array_equal(actual, [[0.]])

