import logging
import torch
import csv
import os
import datetime
from typing import Dict, Iterable, Optional, Tuple, Any, List
from dataclasses import dataclass, field
from scallopy import ScallopContext

# ==========================================
# 1. 日志与数据记录配置 (Logging & Data Config)
# ==========================================

# 标准日志 (用于 Debug)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("drone_safety.log", mode='a', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("DroneSafety")


class DataRecorder:
    """
    专门负责将结构化数据写入 CSV 的类。
    支持自动处理表头和追加写入。
    """

    def __init__(self, filename="drone_analysis.csv"):
        self.filename = filename
        self.headers = [
            "timestamp", "mode", "focus_node_id", "focus_node_type",
            "semantic_conf", "final_score", "provenance_type",
            # 下面是动态规则权重列的预留位置，实际写入时会根据字典自动匹配
            "r_near_water", "r_near_tree", "r_adj_pool",
            "r_cont_rocksL", "r_cont_vegL", "r_cont_obsL",
            "r_cont_car", "r_cont_person", "r_cont_dog"
        ]
        self._initialize_csv()

    def _initialize_csv(self):
        # 如果文件不存在，则创建并写入表头
        if not os.path.exists(self.filename):
            with open(self.filename, mode='w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=self.headers)
                writer.writeheader()

    def record_frame(self, data: Dict[str, Any]):
        """
        写入一行数据。
        data: 包含字段值的字典。缺失的字段会自动留空。
        """
        # 添加时间戳
        if "timestamp" not in data:
            data["timestamp"] = datetime.datetime.now().isoformat()

        try:
            with open(self.filename, mode='a', newline='', encoding='utf-8') as f:
                # extrasaction='ignore' 防止传入了表头里没有的额外数据导致报错
                writer = csv.DictWriter(f, fieldnames=self.headers, extrasaction='ignore')
                writer.writerow(data)
        except Exception as e:
            logger.error(f"Failed to write to CSV: {e}")


# ==========================================
# 2. Scallop 程序与规则定义 (保持不变)
# ==========================================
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
    'hazard(x) :- landable_area(x), emergency_flag()',
]

RESCUE_RULES = [
    "landable_area(x) :- paved_area(x)",
    "landable_area(x) :- dirt(x)",
    "landable_area(x) :- grass(x)",
    "has_target(x) :- landable_area(x), person(y), contain(x, y)",
]

DEFAULT_X2REL = {"paved-area": "paved_area", "dirt": "dirt", "grass": "grass"}
DEFAULT_Y2REL = {
    "water": "water", "pool": "pool", "vegetation": "vegetation",
    "car": "car", "person": "person", "dog": "dog",
    "obstacle": "obstacle", "rocks": "rocks", "tree": "tree",
    "bold_tree": "bold_tree", "fence": "fence", "wall": "wall",
}
DEFAULT_PROPERTY2REL = {"large_area": "is_large_object"}
DEFAULT_REL2REL = {"adjacent_to": "adjacent_to", "contain": "contain", "near_to": "near_to"}


# ==========================================
# 3. 推理器类 (Reasoner Class) - 改进版
# ==========================================
class SallopDroneSafetyReasoner:
    def __init__(
            self,
            provenance: str = "topkproofs",
            k: int = 3,
            rules_type: str = "delivery",
            csv_path: str = "drone_analysis.csv",  # 新增参数
            x2rel: Dict[str, str] = DEFAULT_X2REL,
            y2rel: Dict[str, str] = DEFAULT_Y2REL,
            property2rel: Dict[str, str] = DEFAULT_PROPERTY2REL,
            rel2rel: Dict[str, str] = DEFAULT_REL2REL,
    ):
        if provenance not in ("topkproofs", "unit", "difftopkproofsdebug"):
            raise ValueError("provenance must be 'topkproofs', 'unit', or 'difftopkproofsdebug'")

        self.provenance = provenance
        self.k = int(k)
        self.rules_type = rules_type

        # 初始化 CSV 记录器
        self.recorder = DataRecorder(csv_path)

        # 规则初始化
        if rules_type == "delivery":
            self.rules_src = DELIVERY_RULES
        elif rules_type == "emergency":
            self.rules_src = EMERGENCY_RULES
        elif rules_type == "rescue":
            self.rules_src = RESCUE_RULES
        else:
            raise ValueError(f"unknown rules_type: {rules_type}")

        self.x2rel, self.y2rel = dict(x2rel), dict(y2rel)
        self.property2rel, self.rel2rel = dict(property2rel), dict(rel2rel)
        self._base, self._ctx = None, None
        self._next_fact_id, self._fact_meta = 1, {}

        self._build_base_context()
        self.reset()

    def _build_base_context(self):
        base = ScallopContext(provenance=self.provenance, k=self.k)
        base.add_program(DEFAULT_TYPES)
        for r in self.rules_src: base.add_rule(r)
        self._base = base

    def reset(self):
        self._ctx = self._base.clone()
        self._next_fact_id, self._fact_meta = 1, {}

    def _alloc_fact_id(self, meta: Dict[str, Any]) -> int:
        fid = self._next_fact_id
        self._next_fact_id += 1
        self._fact_meta[fid] = meta
        return fid

    def _make_tag(self, prob: float, meta: Dict[str, Any]):
        if self.provenance == "unit": return 1.0
        if self.provenance == "topkproofs": return float(prob)
        if self.provenance == "difftopkproofsdebug":
            fid = self._alloc_fact_id(meta)
            return (torch.tensor(float(prob), dtype=torch.float32), fid)
        raise RuntimeError("unknown provenance")

    def add_scene_facts(self, sub_graph: Any, focus_node: Any):
        ctx = self._ctx
        # 处理 LZ (X)
        rel = self.x2rel.get(getattr(focus_node, "name", None))
        if rel:
            tag = self._make_tag(float(getattr(focus_node, "semantic_conf", 1.0)), {"kind": "x", "id": focus_node.id})
            ctx.add_facts(rel, [(tag, (int(focus_node.id),))])

        # 处理对象 (Y)
        for n in list(sub_graph.nodes()):
            rel_y = self.y2rel.get(getattr(n, "name", None))
            if rel_y:
                tag = self._make_tag(float(getattr(n, "semantic_conf", 1.0)), {"kind": "y", "id": n.id})
                ctx.add_facts(rel_y, [(tag, (int(n.id),))])

            # 属性
            props = getattr(n, "properties", None) or {}
            for k, v in props.items():
                rel_p = self.property2rel.get(k)
                if rel_p:
                    tag = self._make_tag(float(v), {"kind": "prop", "key": k, "id": n.id})
                    ctx.add_facts(rel_p, [(tag, (int(n.id),))])

        # 处理关系 (Edges)
        for (u, v, e) in list(sub_graph.edges(data=True)):
            rname = self.rel2rel.get(e.get("relation"))
            if rname:
                tag = self._make_tag(float(e.get("prob", 1.0)), {"kind": "edge", "rel": rname})
                ctx.add_facts(rname, [(tag, (int(getattr(u, "id", u)), int(getattr(v, "id", v))))])

    def _evaluate(self) -> Tuple[float, list]:
        self._ctx.run()
        rel_name = "has_target" if self.rules_type == "rescue" else "hazard"
        rows = list(self._ctx.relation(rel_name))
        if not rows: return 0.0, rows
        try:
            tag = rows[0][0]
            score = float(tag[0]) if self.provenance == "difftopkproofsdebug" else float(tag)
        except:
            score = 1.0
        return score, rows

    def _evaluate_debug_and_record(self, sub_graph: Any, focus_node: Any) -> Tuple[float, list]:
        """
        核心评估函数：执行解释，打印日志，并写入CSV。
        """
        explanation = self.explain_scene_with_rules(sub_graph, focus_node)

        # 1. 打印文本日志 (Debug)
        log_lines = [
            "\n" + "=" * 60,
            f"DEBUG REPORT: Node {getattr(focus_node, 'id', '?')} ({getattr(focus_node, 'name', 'unknown')})",
            f"Semantic Confidence: {getattr(focus_node, 'semantic_conf', 1.0):.4f}",
            f"Final Hazard Score: {explanation['hazard_score']:.4f}",
            "-" * 30,
            "Rule Contribution Breakdown (Normalized):"
        ]

        sorted_w = sorted(explanation['rule_weights_normalized'].items(), key=lambda x: x[1], reverse=True)
        active = False
        for rname, weight in sorted_w:
            if weight > 0.0001:
                raw = explanation['rule_weights'].get(rname, 0.0)
                log_lines.append(f"  [{weight:6.1%}] {rname:<25} (raw: {raw:.4f})")
                active = True

        if not active: log_lines.append("  (No rules triggered)")
        log_lines.append("=" * 60)
        logger.info("\n".join(log_lines))

        # 2. 准备 CSV 数据行 (Analysis)
        csv_row = {
            "mode": self.rules_type,
            "focus_node_id": str(getattr(focus_node, "id", "unknown")),
            "focus_node_type": getattr(focus_node, "name", "unknown"),
            "semantic_conf": f"{getattr(focus_node, 'semantic_conf', 1.0):.4f}",
            "final_score": f"{explanation['hazard_score']:.4f}",
            "provenance_type": self.provenance,
        }
        # 将所有的规则权重展平到 row 中 (例如 r_near_water: 0.8)
        # 这里记录的是归一化后的权重(影响占比)，如果你想记录原始值，改用 explanation['rule_weights']
        csv_row.update(explanation['rule_weights_normalized'])

        # 3. 写入 CSV
        self.recorder.record_frame(csv_row)

        return self._evaluate()

    def score_scene(self, sub_graph: Any, focus_node: Any) -> float:
        self.reset()
        self.add_scene_facts(sub_graph, focus_node)
        # 调用改进后的评估函数，同时做 Log 和 CSV
        score, _ = self._evaluate_debug_and_record(sub_graph, focus_node)
        return score

    def explain_scene_with_rules(self, sub_graph: Any, focus_node: Any) -> Dict[str, Any]:
        """
        如果不是 delivery 模式，我们返回一个基本的空权重字典，防止 CSV 写入报错。
        """
        if self.rules_type != "delivery":
            # 对于非 Delivery 模式，我们只计算分数，不计算具体的规则归因（或者可以在此扩展其他模式的规则）
            self.reset()
            self.add_scene_facts(sub_graph, focus_node)
            score, _ = self._evaluate()
            return {
                "hazard_score": score,
                "rule_weights": {},
                "rule_weights_normalized": {}
            }

        # Delivery 模式下的手动归因逻辑 (保持不变)
        self.reset()
        self.add_scene_facts(sub_graph, focus_node)
        hazard_score, _ = self._evaluate()

        fx_id = int(focus_node.id)
        fx_name = getattr(focus_node, "name", None)
        fx_conf = float(getattr(focus_node, "semantic_conf", 1.0))

        node_map = {int(getattr(n, "id", n)): n for n in sub_graph.nodes()}

        rule_weights = {
            "r_near_water": 0.0, "r_near_tree": 0.0, "r_adj_pool": 0.0,
            "r_cont_rocksL": 0.0, "r_cont_vegL": 0.0, "r_cont_obsL": 0.0,
            "r_cont_car": 0.0, "r_cont_person": 0.0, "r_cont_dog": 0.0,
        }

        is_landable = fx_name in ("paved-area", "dirt", "grass")

        for (u, v, e) in sub_graph.edges(data=True):
            if int(getattr(u, "id", u)) != fx_id: continue
            vid = int(getattr(v, "id", v))
            rel, p_edge = e.get("relation"), float(e.get("prob", 1.0))
            n_y = node_map.get(vid)
            if not n_y: continue
            name_y, conf_y = getattr(n_y, "name", None), float(getattr(n_y, "semantic_conf", 1.0))
            base_w = fx_conf * conf_y * p_edge

            if is_landable:
                if rel == "near_to":
                    if name_y == "water":
                        rule_weights["r_near_water"] += base_w
                    elif name_y == "tree":
                        rule_weights["r_near_tree"] += base_w
                elif rel == "adjacent_to" and name_y == "pool":
                    rule_weights["r_adj_pool"] += base_w
                elif rel == "contain":
                    p_large = float((getattr(n_y, "properties", None) or {}).get("large_area", 0.0))
                    if p_large > 0:
                        w_l = base_w * p_large
                        if name_y == "rocks":
                            rule_weights["r_cont_rocksL"] += w_l
                        elif name_y == "vegetation":
                            rule_weights["r_cont_vegL"] += w_l
                        elif name_y == "obstacle":
                            rule_weights["r_cont_obsL"] += w_l

            if fx_name == "paved-area" and rel == "contain":
                if name_y == "car":
                    rule_weights["r_cont_car"] += base_w
                elif name_y == "person":
                    rule_weights["r_cont_person"] += base_w
                elif name_y == "dog":
                    rule_weights["r_cont_dog"] += base_w

        total = sum(rule_weights.values())
        norm_w = {k: (v / total if total > 0 else 0.0) for k, v in rule_weights.items()}
        return {"hazard_score": hazard_score, "rule_weights": rule_weights, "rule_weights_normalized": norm_w}


# ==========================================
# 4. 辅助测试类与数据 (Mock Data)
# ==========================================
@dataclass(frozen=True)
class Node:
    id: int
    name: str
    semantic_conf: float = 1.0
    properties: Dict[str, float] = field(default_factory=dict)

    def __hash__(self): return hash(self.id)


class TinyGraph:
    def __init__(self):
        self._nodes, self._edges = [], []

    def add_node(self, n): self._nodes.append(n)

    def add_edge(self, u, v, **data): self._edges.append((u, v, data))

    def nodes(self): return self._nodes

    def edges(self, data=True): return self._edges


def make_graph_delivery():
    G = TinyGraph()
    lz = Node(1, "paved-area", 0.95)
    water = Node(2, "water", 0.90)
    car = Node(3, "car", 0.80)
    G.add_node(lz);
    G.add_node(water);
    G.add_node(car)
    G.add_edge(lz, water, relation="near_to", prob=0.90)
    G.add_edge(lz, car, relation="contain", prob=0.80)
    return G, lz


def make_graph_rescue():
    G = TinyGraph()
    lz = Node(10, "grass", 0.92)
    person = Node(11, "person", 0.85)
    G.add_node(lz);
    G.add_node(person)
    G.add_edge(lz, person, relation="contain", prob=0.75)
    return G, lz


# ==========================================
# 5. 测试执行
# ==========================================
def run_tests():
    logger.info("Starting Scallop UAV Reasoner Tests...")

    # 1. Delivery 模式测试 (Debug + CSV)
    logger.info(">>> Running Delivery Explanation Test")
    # 注意：这里实例化时会自动创建/追加 drone_analysis.csv
    reasoner_dbg = SallopDroneSafetyReasoner(
        provenance="difftopkproofsdebug",
        rules_type="delivery",
        csv_path="drone_analysis.csv"
    )
    g_d, f_d = make_graph_delivery()

    # 模拟多次运行以生成多行数据
    logger.info("  Processing Frame 1...")
    reasoner_dbg.score_scene(g_d, f_d)

    # 稍微修改数据再跑一次，模拟下一帧
    logger.info("  Processing Frame 2 (Changed Data)...")
    f_d_2 = Node(1, "paved-area", 0.60)  # 降低置信度
    g_d_2 = TinyGraph()
    g_d_2.add_node(f_d_2)
    reasoner_dbg.score_scene(g_d_2, f_d_2)

    # 2. Rescue 模式测试 (也会记录到CSV，但规则权重列为空)
    logger.info(">>> Running Rescue Mode Test")
    reasoner_res = SallopDroneSafetyReasoner(provenance="topkproofs", rules_type="rescue")
    g_r, f_r = make_graph_rescue()
    reasoner_res.score_scene(g_r, f_r)

    logger.info("Tests Completed.")
    logger.info("Check 'drone_safety.log' for text logs.")
    logger.info("Check 'drone_analysis.csv' for structured data.")


if __name__ == "__main__":
    run_tests()
