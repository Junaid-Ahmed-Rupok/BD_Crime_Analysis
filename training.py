"""Train, evaluate and save the model (same as ``python -m bd_crime train``).

Kept for backward compatibility; the logic lives in ``bd_crime/train.py``.

    python training.py [path/to/raw.csv]
"""

import sys

from bd_crime.schema import DEFAULT_DATA
from bd_crime.train import train_and_evaluate

if __name__ == "__main__":
    train_and_evaluate(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA)
