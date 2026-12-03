"""Port of joinMatrix4.m: rebuild a block matrix from its four blocks."""
import numpy as np


def joinMatrix4(A):
    """A: dict with S11, S12, S21, S22 -> [[S11, S12], [S21, S22]]."""
    return np.block([[A['S11'], A['S12']], [A['S21'], A['S22']]])
