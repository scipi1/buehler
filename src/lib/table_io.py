"""Portable loading of exported numeric tables."""

import numpy as np
import pandas as pd


def load_table(path):
    """Load an exported table and context arrays; only use trusted NPZ archives."""
    with np.load(path, allow_pickle=True) as archive:
        names = archive['feature_names'] if 'feature_names' in archive else archive['columns']
        frame = pd.DataFrame(archive['X'], columns=[str(n) for n in names])
        for name in ('day', 'cycvar', 'timestamp', 'y'):
            if name in archive:
                frame[name] = archive[name]
    return frame.copy()


