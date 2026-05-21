"""Small self-contained reduced Distinction Engine utilities.

These utilities are deliberately compact.  They reproduce the activation-count
child law, carrier uniqueness tests, two-phase beam law, and small uniform
reduced-sector simulations used by the notebooks.  They are not the full Stage-K
collision engine; the full replay requires the original pickled engine states.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from typing import Iterable, Tuple, List, Dict
import random

Face = Tuple[int, int, int]
CountFace = Tuple[int, int, int]


def sorted_counts(counts: Iterable[int]) -> CountFace:
    return tuple(sorted(map(int, counts)))  # type: ignore[return-value]


def child_count_types(face_type: CountFace) -> List[CountFace]:
    """Child count types from a selected sorted face type (x,y,z)."""
    x, y, z = sorted_counts(face_type)
    return [sorted_counts((0, y + 1, z + 1)),
            sorted_counts((0, x + 1, z + 1)),
            sorted_counts((0, x + 1, y + 1))]


def is_carrier(face_type: CountFace) -> bool:
    return sorted_counts(face_type) == (0, 1, 2)


def carrier_children() -> List[CountFace]:
    return child_count_types((0, 1, 2))


def self_reproducing_count_faces(max_count: int = 8) -> List[CountFace]:
    """Brute-force search for count faces that create a child of their own type."""
    out: list[CountFace] = []
    for x in range(max_count + 1):
        for y in range(x, max_count + 1):
            for z in range(y, max_count + 1):
                ft = (x, y, z)
                if ft in child_count_types(ft):
                    out.append(ft)
    return out


def c_child_count(face_type: CountFace) -> int:
    return sum(1 for c in child_count_types(face_type) if is_carrier(c))


def old_01_pair_count(face_type: CountFace) -> int:
    vals = list(sorted_counts(face_type))
    count = 0
    for i in range(3):
        for j in range(i + 1, 3):
            if sorted((vals[i], vals[j])) == [0, 1]:
                count += 1
    return count


@dataclass
class ReducedBoundaryEngine:
    """Minimal activation-count boundary engine.

    Faces are triples of node ids.  Node counts increment whenever a face is
    selected.  The selected face is replaced by three newborn faces.
    """
    counts: Dict[int, int] = field(default_factory=lambda: {0: 0, 1: 0, 2: 0, 3: 0})
    active_faces: List[Face] = field(default_factory=lambda: [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
    next_node: int = 4
    round: int = 0
    rng: random.Random = field(default_factory=lambda: random.Random(137))

    def face_type(self, face: Face) -> CountFace:
        return sorted_counts(self.counts[v] for v in face)

    def select_face(self, index: int) -> dict:
        face = self.active_faces.pop(index)
        pre_type = self.face_type(face)
        for v in face:
            self.counts[v] += 1
        n = self.next_node
        self.next_node += 1
        self.counts[n] = 0
        a, b, c = face
        children = [(n, a, b), (n, a, c), (n, b, c)]
        self.active_faces.extend(children)
        self.round += 1
        return {
            "round": self.round,
            "selected_face": face,
            "pre_type": pre_type,
            "child_faces": children,
            "child_types": [self.face_type(f) for f in children],
        }

    def step_uniform(self) -> dict:
        return self.select_face(self.rng.randrange(len(self.active_faces)))

    def step_first_carrier(self) -> dict | None:
        for i, face in enumerate(self.active_faces):
            if is_carrier(self.face_type(face)):
                return self.select_face(i)
        return None

    def type_counter(self) -> Counter:
        return Counter(self.face_type(f) for f in self.active_faces)

    def carrier_count(self) -> int:
        return self.type_counter()[(0, 1, 2)]


def run_uniform_small(steps: int = 10_000, seed: int = 137) -> dict:
    eng = ReducedBoundaryEngine(rng=random.Random(seed))
    records = []
    for _ in range(steps):
        eng.step_uniform()
        if eng.round in {10, 100, 1000, steps}:
            records.append({
                "round": eng.round,
                "active_faces": len(eng.active_faces),
                "active_carriers": eng.carrier_count(),
                "rho_C": eng.carrier_count() / len(eng.active_faces),
                "distinct_count_face_types": len(eng.type_counter()),
            })
    return {"engine": eng, "records": records}


def beam_demo(steps: int = 20) -> list[dict]:
    """Select the first active carrier repeatedly and log carrier count.

    This demonstrates stable carrier-current identity in the reduced grammar,
    but is not the full target-only beam construction from the production notebook.
    """
    eng = ReducedBoundaryEngine()
    # bootstrap until carriers exist
    for _ in range(8):
        if eng.carrier_count():
            break
        eng.step_uniform()
    rows = []
    for k in range(steps):
        if eng.carrier_count() == 0:
            eng.step_uniform()
        else:
            eng.step_first_carrier()
        rows.append({"beam_step": k + 1, "round": eng.round, "active_C": eng.carrier_count()})
    return rows
