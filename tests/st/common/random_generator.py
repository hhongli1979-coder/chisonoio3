import numpy as np


def get_numpy_global_seed():
    return 1967515154


def set_numpy_global_seed():
    np.random.seed(get_numpy_global_seed())


def get_numpy_random_seed():
    ii32 = np.iinfo(np.int32)
    seed = np.random.randint(0, ii32.max, size=1).astype(np.int32)
    return seed


def set_numpy_random_seed(seed=None):
    if seed is None:
        set_numpy_global_seed()
    else:
        print(f"random_generator: set random seed={seed} for numpy.random.method.")
        np.random.seed(seed)
