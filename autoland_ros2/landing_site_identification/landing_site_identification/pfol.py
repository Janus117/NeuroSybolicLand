from typing import Dict, Iterable, Optional, Tuple, Any
from scallopy import ScallopContext

# ----- Default program bits (you can pass your own in the constructor) -----
DEFAULT_TYPES = """
type landable_area(i32)
type paved_area(i32)
type dirt(i32)
type grass(i32)
type is_large_object(i32)

type water(i32)
type pool(i32)
type rocks(i32)
type vegetation(i32)
type obstacle(i32)
type car(i32)
type person(i32)
type dog(i32)
type tree(i32)
type bold_tree(i32)
type wall(i32)
type fence(i32)
type bicycle(i32)

type adjacent_to(i32, i32)
type contain(i32, i32)
type near_to(i32, i32)

type hazard(i32)
type has_target(i32)

"""

DELIVERY_RULES = [
    "landable_area(x) :- paved_area(x)",
    "landable_area(x) :- dirt(x)",
    "landable_area(x) :- grass(x)",
    'hazard(x) :- landable_area(x), water(y), (adjacent_to(x, y) or contain(x, y))',
    'hazard(x) :- landable_area(x), tree(y),  (adjacent_to(x, y) or contain(x, y))',
    'hazard(x) :- landable_area(x), bold_tree(y), (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)  :- landable_area(x), pool(y), (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)      :- landable_area(x), rocks(y),(adjacent_to(x, y) or contain(x, y))',
    'hazard(x) :- landable_area(x), vegetation(y), contain(x, y)',
    'hazard(x)   :- landable_area(x), obstacle(y),   (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)    :- landable_area(x), car(y),    (adjacent_to(x, y) or contain(x, y))',
    'hazard(x) :- landable_area(x), person(y), (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)    :- landable_area(x), dog(y),   (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)    :- landable_area(x), bicycle(y),   (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)    :- landable_area(x), wall(y),   (adjacent_to(x, y) or contain(x, y))',
    'hazard(x)    :- landable_area(x), fence(y),   (adjacent_to(x, y) or contain(x, y))',
]
EMERGENCY_RULES = [
    "landable_area(x) :- paved_area(x)",
    "landable_area(x) :- dirt(x)",
    "landable_area(x) :- grass(x)",
    'hazard(x) :- landable_area(x), emergency_flag()'
]

RESCUE_RULES = [
    "landable_area(x) :- paved_area(x)",
    "landable_area(x) :- dirt(x)",
    "landable_area(x) :- grass(x)",
    "has_target(x) :- landable_area(x), person(y), contain(x, y)"
]

DEFAULT_X2REL = {
    "paved-area": "paved_area",
    "dirt": "dirt",
    "grass": "grass",
}

DEFAULT_Y2REL = {
    "water": "water",
    "pool": "pool",
    "vegetation": "vegetation",
    "car": "car",
    "person": "person",
    "dog": "dog",
    "obstacle": "obstacle",
    "bold_tree": "bold_tree", "fence": "fence", "wall": "wall",
}

DEFAULT_PROPERTY2REL={
    "large_area": "is_large_object",
}


DEFAULT_REL2REL = {
    "adjacent_to": "adjacent_to",
    "contain": "contain",
    "near_to": "near_to",
}


class SallopDroneSafetyReasoner:
    """
    Wraps a Scallop program for UAV landing-site safety assessment.
    """

    def __init__(
        self,
        provenance: str = "topkproofs",
        k: int = 3,
        rules_type: str = "delivery",
        x2rel: Dict[str, str] = DEFAULT_X2REL,
        y2rel: Dict[str, str] = DEFAULT_Y2REL,
        property2rel: Dict[str, str] = DEFAULT_PROPERTY2REL,
        rel2rel: Dict[str, str] = DEFAULT_REL2REL,
    ):
        if provenance not in ("topkproofs", "unit"):
            raise ValueError("provenance must be 'topkproofs' or 'unit'")

        self.provenance = provenance
        self.k = int(k)

        self.types_src = DEFAULT_TYPES
        self.rules_type = rules_type
        if rules_type == "delivery":
            self.rules_src = DELIVERY_RULES
        elif rules_type == "emergency":
            self.rules_src = EMERGENCY_RULES
        elif rules_type == "rescue":
            self.rules_src = RESCUE_RULES
        else:
            raise ValueError(f"unknown rules_type: {rules_type}")

        self.x2rel = dict(x2rel)
        self.y2rel = dict(y2rel)
        self.property2rel = dict(property2rel)
        self.rel2rel = dict(rel2rel)

        self._base: Optional[ScallopContext] = None  # program only (no facts)
        self._ctx: Optional[ScallopContext] = None   # working ctx (facts go here)

        self._build_base_context()  # compile program once
        self.reset()                # start with a fact-free working ctx

    # ---------- public API ---------------------------------------------------

    def set_topk(self, k: int):
        """Change k for topkproofs. Rebuild base program; facts will be cleared."""
        self.k = int(k)
        self._build_base_context()
        self.reset()

    def set_provenance(self, provenance: str):
        """Switch provenance ('unit' or 'topkproofs'). Rebuild base program."""
        if provenance not in ("topkproofs", "unit"):
            raise ValueError("provenance must be 'topkproofs' or 'unit'")
        self.provenance = provenance
        self._build_base_context()
        self.reset()

    def set_rules_type(self, rules_type: str):
        """Swap between 'delivery' | 'emergency' | 'rescue'. Rebuild base program."""
        self.rules_type = rules_type
        if rules_type == "delivery":
            self.rules_src = DELIVERY_RULES
        elif rules_type == "emergency":
            self.rules_src = EMERGENCY_RULES
        elif rules_type == "rescue":
            self.rules_src = RESCUE_RULES
        else:
            raise ValueError(f"unknown rules_type: {rules_type}")
        self._build_base_context()
        self.reset()

    def add_rules(self, extra_rules: Iterable[str]):
        """Permanently extend the rule set (compile once), then clear facts."""
        self.rules_src = list(self.rules_src) + list(extra_rules)
        self._build_base_context()
        self.reset()

    def reset(self):
        """Clear facts only by cloning the base (program stays)."""
        if self._base is None:
            self._build_base_context()
        # clone keeps program/provenance; gives us an empty fact store
        self._ctx = self._base.clone()  # fast fact reset
        # NOTE: no re-adding of rules/types here

    def add_scene_facts(
        self,
        sub_graph: Any,
        focus_node: Any,
        *,
        add_x: bool = True,
        add_y: bool = True,
        add_y_property: bool = True,
        add_edges: bool = True,
    ):
        if self._ctx is None:
            self.reset()
        ctx = self._ctx

        # X (candidate landing zones) — only the focus_node goes to X2REL
        if add_x:
            rel = self.x2rel.get(getattr(focus_node, "name", None))
            if rel:
                ctx.add_facts(rel, [(float(getattr(focus_node, "semantic_conf", 1.0)), (int(focus_node.id),))])

        # Y (objects / hazards)
        if add_y:
            for n in list(sub_graph.nodes()):
                rel = self.y2rel.get(getattr(n, "name", None))
                if rel:
                    ctx.add_facts(rel, [(float(getattr(n, "semantic_conf", 1.0)), (int(n.id),))])

        # Y properties (e.g., is_large_object)
        if add_y_property:
            for n in list(sub_graph.nodes()):
                props = getattr(n, "properties", None) or {}
                for k, v in props.items():
                    rel = self.property2rel.get(k)
                    if rel:
                        ctx.add_facts(rel, [(float(v), (int(n.id),))])

        # Relations between nodes (edges)
        if add_edges:
            for (u, v, e) in list(sub_graph.edges(data=True)):
                rname = self.rel2rel.get(e.get("relation"))
                if rname:
                    uid = int(getattr(u, "id", u))
                    vid = int(getattr(v, "id", v))
                    prob = float(e.get("prob", 1.0))
                    ctx.add_facts(rname, [(prob, (uid, vid))])

    def _evaluate(self) -> Tuple[float, list]:
        if self._ctx is None:
            self.reset()
        self._ctx.run()
        rows = list(self._ctx.relation("has_target") if self.rules_type == "rescue" else self._ctx.relation("hazard"))
        if not rows:
            return 0.0, rows
        try:
            score = float(rows[0][0])  # tag is probability under probabilistic provenance
        except Exception:
            score = 1.0
        return score, rows

    def score_scene(self, sub_graph: Any, focus_node: Any) -> float:
        """Stateless convenience: clear facts, add new facts, run, return score."""
        self.reset()
        self.add_scene_facts(sub_graph, focus_node)
        score, _ = self._evaluate()
        return score

    # ---------- internals ----------------------------------------------------

    def _build_base_context(self):
        """(Re)build a base context that contains ONLY program (types + rules)."""
        if self.provenance == "topkproofs":
            base = ScallopContext(provenance="topkproofs", k=self.k)
        else:
            base = ScallopContext(provenance="unit")

        base.add_program(self.types_src)
        for r in self.rules_src:
            base.add_rule(r)

        self._base = base


    def add_scene_facts_batch(
            self,
            scene_graph: Any,
            focus_nodes: Iterable[Any],
            *,
            add_x: bool = True,
            add_y: bool = True,
            add_y_property: bool = True,
            add_edges: bool = True,
    ):
        """
        Add facts for one whole scene once, with multiple candidate X nodes.
        """
        if self._ctx is None:
            self.reset()
        ctx = self._ctx

        # X: add all candidate landing zones into X2REL
        if add_x:
            for n in focus_nodes:
                rel = self.x2rel.get(getattr(n, "name", None))
                if rel:
                    ctx.add_facts(
                        rel,
                        [(float(getattr(n, "semantic_conf", 1.0)), (int(n.id),))]
                    )

        # Y: add all objects / hazards once (entire graph)
        if add_y:
            for n in list(scene_graph.get_nodes()):
                rel = self.y2rel.get(getattr(n, "name", None))
                if rel:
                    ctx.add_facts(
                        rel,
                        [(float(getattr(n, "semantic_conf", 1.0)), (int(n.id),))]
                    )

        # Y properties once
        if add_y_property:
            for n in list(scene_graph.get_nodes()):
                props = getattr(n, "properties", None) or {}
                for k, v in props.items():
                    rel = self.property2rel.get(k)
                    if rel:
                        ctx.add_facts(rel, [(float(v), (int(n.id),))])

        # Edges once
        if add_edges:
            for (u, v, e) in list(scene_graph._graph.edges(data=True)):
                rname = self.rel2rel.get(e.get("relation"))
                if rname:
                    uid = int(getattr(u, "id", u))
                    vid = int(getattr(v, "id", v))
                    prob = float(e.get("prob", 1.0))
                    ctx.add_facts(rname, [(prob, (uid, vid))])

    def score_scene_batch(self, scene_graph: Any, focus_nodes: Iterable[Any]) -> Dict[int, float]:
        """
        Run Scallop once and return score per focus node id.
        For delivery/emergency: score = P(hazard(x))
        For rescue: score = P(has_target(x))
        """
        self.reset()
        self.add_scene_facts_batch(scene_graph, focus_nodes)
        self._ctx.run()

        out_rel = "has_target" if self.rules_type == "rescue" else "hazard"
        scores: Dict[int, float] = {}

        for row in self._ctx.relation(out_rel):
            # Be tolerant to row shapes
            # Common case: row == (tag, (x,))
            tag = row[0]
            args = row[1] if len(row) > 1 else None

            try:
                p = float(tag)
            except Exception:
                p = 1.0

            if isinstance(args, (tuple, list)):
                x = int(args[0])
            else:
                x = int(args)

            scores[x] = p

        return scores

        # do not assign to self._ctx here; reset() will clone it
# ===== test_reasoner.py =====
# Minimal test for SallopDroneSafetyReasoner (no external data needed)

from dataclasses import dataclass, field
from typing import Dict, Tuple

# If your class is in another file, do:
# from your_module import SallopDroneSafetyReasoner

# --- Optional: networkx for convenience; we also provide a fallback graph ---
try:
    import networkx as nx
    HAVE_NX = True
except Exception:
    HAVE_NX = False

class TinyGraph:
    """Fallback graph with a networkx-like API for this test."""
    def __init__(self):
        self._nodes = []
        self._edges = []  # list[(u, v, data_dict)]
    def add_node(self, n):
        self._nodes.append(n)
    def add_edge(self, u, v, **data):
        self._edges.append((u, v, data))
    def nodes(self):
        return list(self._nodes)
    # mimic networkx .edges(data=True)
    def edges(self, data=True):
        return list(self._edges)

@dataclass(frozen=True)
class Node:
    id: int
    name: str
    semantic_conf: float = 1.0
    properties: Dict[str, float] = field(default_factory=dict)

    def __hash__(self):
        # Allows node objects to be used as graph keys (networkx)
        return hash(self.id)

def make_graph_delivery() -> Tuple[object, Node]:
    """
    Scene:
      - focus_node: paved-area (candidate LZ)
      - hazards: water near_to LZ, car contained in LZ
      -> Should produce a positive hazard score under 'delivery' rules.
    """
    G = nx.DiGraph() if HAVE_NX else TinyGraph()

    lz = Node(1, "paved-area", 0.95)
    water = Node(2, "water", 0.90)
    car = Node(3, "car", 0.80)

    # add nodes
    if HAVE_NX:
        G.add_node(lz)
        G.add_node(water)
        G.add_node(car)
    else:
        G.add_node(lz)
        G.add_node(water)
        G.add_node(car)

    # relations (edges)
    # hazard(x) :- landable_area(x), water(y), near_to(x, y)
    if HAVE_NX:
        G.add_edge(lz, water, relation="near_to", prob=0.90)
    else:
        G.add_edge(lz, water, relation="near_to", prob=0.90)

    # hazard(x) :- paved_area(x), car(y), contain(x, y)
    if HAVE_NX:
        G.add_edge(lz, car, relation="contain", prob=0.80)
    else:
        G.add_edge(lz, car, relation="contain", prob=0.80)

    return G, lz

def make_graph_rescue() -> Tuple[object, Node]:
    """
    Scene:
      - focus_node: grass (candidate LZ)
      - target: person contained in LZ
      -> Under 'rescue' rules, we query has_target(x) and expect positive score.
    """
    G = nx.DiGraph() if HAVE_NX else TinyGraph()

    lz = Node(10, "grass", 0.92)
    person = Node(11, "person", 0.85)

    if HAVE_NX:
        G.add_node(lz)
        G.add_node(person)
        G.add_edge(lz, person, relation="contain", prob=0.75)
    else:
        G.add_node(lz)
        G.add_node(person)
        G.add_edge(lz, person, relation="contain", prob=0.75)

    return G, lz

def run_delivery_test():
    print("\n=== DELIVERY TEST ===")
    reasoner = SallopDroneSafetyReasoner(provenance="topkproofs", k=3, rules_type="delivery")
    G, focus = make_graph_delivery()
    reasoner.reset()  # facts cleared; program preserved
    reasoner.add_scene_facts(G, focus)
    score, rows = reasoner._evaluate()
    print("Hazard score:", score)
    print("Hazard rows:", rows)

    # Now verify reset clears facts (score should go to 0 with no facts added)
    reasoner.reset()
    score2, rows2 = reasoner._evaluate()
    print("After reset (no facts), score:", score2, "| rows:", rows2)

def run_rescue_test():
    print("\n=== RESCUE TEST ===")
    reasoner = SallopDroneSafetyReasoner(provenance="topkproofs", k=3, rules_type="rescue")
    G, focus = make_graph_rescue()
    reasoner.reset()
    reasoner.add_scene_facts(G, focus)
    score, rows = reasoner._evaluate()  # in rescue mode we inspect 'has_target'
    print("has_target score:", score)
    print("has_target rows:", rows)

    # Facts cleared, program stays
    reasoner.reset()
    score2, rows2 = reasoner._evaluate()
    print("After reset (no facts), score:", score2, "| rows:", rows2)


if __name__ == "__main__":
    run_delivery_test()
    run_rescue_test()

    # --- Optional: EMERGENCY test ---
    # If you want to test 'emergency', make sure your DEFAULT_TYPES includes:
    #   type emergency_flag()
    # and then assert the 0-ary fact like this:
    #
    # r = SallopDroneSafetyReasoner(rules_type="emergency")
    # r.reset()
    # # assert emergency_flag() once per scene
    # r._ctx.add_facts("emergency_flag", [(1.0, tuple())])
    # G, focus = make_graph_delivery()
    # r.add_scene_facts(G, focus)
    # score, rows = r._evaluate()
    # print("EMERGENCY hazard score:", score, "rows:", rows)
