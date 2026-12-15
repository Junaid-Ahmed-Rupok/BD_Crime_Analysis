"""BD Crime Analysis: crime-type classification on a Dhaka crime sample dataset.

Public API::

    from bd_crime import CrimePredictor
    predictor = CrimePredictor.load()
    predictor.predict_one({...})
"""

from .predict import CrimePredictor

__all__ = ["CrimePredictor"]
__version__ = "1.0.0"
