# src/utils_color.py
import numpy as np
import random

def get_color_for_id(obj_id: int):
    random.seed(int(obj_id) * 919)
    vals = [int(x) for x in np.random.choice(range(60, 230), size=3)]
    return tuple(vals)
