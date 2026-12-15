"""Clean the raw crime CSV and print a short summary.

Kept for backward compatibility; the logic lives in ``bd_crime/data.py``.

    python cleaning.py [path/to/raw.csv]
"""

import sys

from bd_crime.data import clean, load_raw
from bd_crime.schema import DEFAULT_DATA, TARGET

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA
    df = clean(load_raw(path))
    print(f"{len(df)} rows, {df.shape[1]} columns after cleaning")
    print(df[TARGET].value_counts().to_string())
