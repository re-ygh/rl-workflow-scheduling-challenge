import unittest
import numpy as np
from queue_displacement import displacement

class DisplacementTests(unittest.TestCase):
    def test_rival_excludes_selected_task_and_has_alternative(self):
        finish = np.array([[3., 9.], [4., 5.]])
        result = displacement(finish, np.array([0., 3.]), 0.)
        np.testing.assert_array_equal(result, [[1.,0.],[4.,0.]])

    def test_single_vm_and_single_task(self):
        np.testing.assert_array_equal(displacement(np.array([[12.],[14.]]),np.array([11.,13.]),10.),
                                      [[2.],[4.]])
        np.testing.assert_array_equal(displacement(np.array([[12.,13.]]),np.array([0.]),10.), [[0.,0.]])


