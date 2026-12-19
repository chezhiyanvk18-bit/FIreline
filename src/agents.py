"""Member C: firefighting units + planners. STUB."""
from dataclasses import dataclass

@dataclass
class Unit:
    id: int
    pos: tuple
    speed: int = 2
    capacity: int = 3
    cooldown_left: int = 0

def plan(state, units, risk_map, strategy):
    """strategy: 'baseline' | 'optimised'. Returns
    [{"unit_id": i, "cell": (r, c), "type": "suppress"|"firebreak"}]"""
    return []
