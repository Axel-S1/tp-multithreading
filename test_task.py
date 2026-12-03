"""Test module for verifying task.py's Task class solves A*x = b correctly."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from task import Task


class TestTask(unittest.TestCase):
    """Test cases for the Task class."""

    def test_task_solves_Ax_equals_b(self):
        """Test that Task.work() correctly solves A*x = b."""
        np.random.seed(69)
        task = Task(identifier=1, size=100)
        task.work()

        Ax = task.a @ task.x
        assert_allclose(
            Ax,
            task.b,
            err_msg="Task solution incorrect: A*x does not equal b",
        )

    def test_task_solves_Ax_equals_b_different_sizes(self):
        """Test Task with different matrix sizes."""
        for size in [10, 50, 200, 99]:
            with self.subTest(size=size):
                np.random.seed(420)
                task = Task(identifier=2, size=size)
                task.work()

                Ax = task.a @ task.x
                assert_allclose(
                    Ax,
                    task.b,
                    err_msg=f"Task solution incorrect for size {size}: A*x does not equal b",
                )


if __name__ == "__main__":
    unittest.main()
