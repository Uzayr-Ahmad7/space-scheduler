"""Orbital compute scheduler.

Milestone 1 (orbits): load a constellation, propagate it with SGP4, and work
out when each satellite is in sunlight or in Earth's shadow.
"""

from orbsched.constellation import Constellation, load_celestrak, load_omm_csv, walker_delta
from orbsched.propagate import OrbitTrack, propagate

__all__ = [
    "Constellation",
    "OrbitTrack",
    "load_celestrak",
    "load_omm_csv",
    "propagate",
    "walker_delta",
]
__version__ = "0.1.0"
