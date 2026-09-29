from sympy import symbols, And, Implies, Or, Not, sympify, Function, Lambda, Symbol, true, false
import re
from sympy.abc import x, y

sym_dict = {'x': x, 'y': y}
SEMANTIC_LABELS = ['unlabeled', 'paved-area', 'dirt', 'grass', 'gravel', 'water',
                'rocks', 'pool', 'vegetation', 'roof', 'wall', 'window', 'door',
                'fence', 'fence-pole', 'person', 'dog', 'car', 'bicycle', 'tree',
                'bald-tree', 'ar-marker', 'obstacle', 'conflicting']

class Expression:
    def __init__(self, expr_str):
        self.pred_name = expr_str.split('(')[0]
        self.args_name = []
        for arg in expr_str.split('(')[1].split(')')[0].split(','):
            self.args_name.append(arg.strip())
        self.args = [sym_dict[arg] for arg in self.args_name]
        self.expr = Symbol('{}({})'.format(self.pred_name, ','.join(arg for arg in self.args_name)))

class Predicate:
    def __init__(self, pred_name, value, *nodes):
        self.pred_name = pred_name
        self.value = value
        self.nodes = nodes

    def __str__(self):
        return f"{self.pred_name}({', '.join(node.name for node in self.nodes)})"
    
    def __repr__(self):
        return self.__str__()

class PredicateEvaluator:
    def __init__(self, evaluate_nodes):
        self.predicate_list = []
        self.evaluate_nodes = evaluate_nodes
        self.rules = []

    def add_rule(self, rule_str):
        rule = Rule(rule_str)
        rule_func, num_vars = rule.create_rule_function(rule_str, self)
        self.rules.append((rule_func, num_vars))

    def generate_predicate_list(self, scene_graph):
        for node in scene_graph.get_nodes():
            if node.name in self.evaluate_nodes:
                for _, value in node.properties.items():
                    self.add_predicate(value, True, node)
            
                for relation in scene_graph.get_relations():
                    if relation.parent.name == node.name or relation.child.name == node.name:
                        self.add_predicate(relation.name, True, relation.parent, relation.child)

    def add_predicate(self, pred_name, value, *nodes):
        self.predicate_list.append(Predicate(pred_name, value, *nodes))


    def evaluate_predicate(self, node):
        # For each rule, try all possible combinations of nodes
        for rule_func, num_vars in self.rules:
            # Get all nodes from the predicate list
            all_nodes = set(node for pred in self.predicate_list for node in pred.nodes)
            
            # If this node is not in position 0, skip (since rules check for dangerous(x) where x is first arg)
            if node not in all_nodes:
                continue

            # For each possible combination of other nodes
            for other_nodes in self._get_node_combinations(all_nodes - {node}, num_vars - 1):
                # Try evaluating with this node first
                nodes = (node,) + other_nodes
                if rule_func(*nodes):
                    node.properties['dangerous'] = True
                    print(f"Node {node.name} marked as dangerous due to rule")
                    return

    def _get_node_combinations(self, nodes, count):
        if count == 0:
            return [()]
        return [
            (node,) + rest 
            for i, node in enumerate(nodes)
            for rest in self._get_node_combinations(list(nodes)[i+1:], count - 1)
        ]
    
class Rule:
    def __init__(self, rule_str):
        self.rule_str = rule_str
        self.quantifiers, self.antecedent, self.conclusion = self._parse_rule(rule_str)
    

    def evaluate(self, sub_graph, landable_node):
        """
        Evaluate if the given subgraph satisfies this rule for the landable node.
        
        Args:
            sub_graph: A NetworkX graph representing the subgraph around the landable node
            landable_node: The node to check (will be bound to the first variable in the rule)
            
        Returns:
            bool: True if the rule is satisfied (making the node dangerous), False otherwise
        """
        # We need at least one quantifier
        if not self.quantifiers:
            return False
        
        # Get all nodes from the subgraph
        all_nodes = list(sub_graph.nodes())
        
        # If we don't have enough nodes to satisfy the rule, return False
        if len(all_nodes) < len(self.quantifiers):
            return False
        
        # Generate all possible bindings for the variables
        # The first variable is always bound to the landable node
        def generate_bindings(remaining_vars, remaining_nodes, current_binding):
            if not remaining_vars:
                return [current_binding]
            
            var = remaining_vars[0]
            bindings = []
            
            # If this is the first variable, bind it to the landable node
            if var == self.quantifiers[0]:
                new_binding = current_binding.copy()
                new_binding[var] = landable_node
                return generate_bindings(remaining_vars[1:], remaining_nodes, new_binding)
            
            # Otherwise, try all possible nodes for this variable
            for i, node in enumerate(remaining_nodes):
                new_binding = current_binding.copy()
                new_binding[var] = node
                bindings.extend(generate_bindings(
                    remaining_vars[1:], 
                    remaining_nodes[:i] + remaining_nodes[i+1:],
                    new_binding
                ))
            
            return bindings
        
        # Generate all possible bindings
        all_bindings = generate_bindings(self.quantifiers, [n for n in all_nodes if n != landable_node], {})
        
        # Check each binding
        for binding in all_bindings:
            # Evaluate the antecedent with this binding
            if self._evaluate_binding(self.antecedent, binding, sub_graph):
                # If the antecedent is true, the rule is satisfied
                return True
        
        # If no binding satisfies the rule, return False
        return False

    def _evaluate_binding(self, expr, binding, sub_graph):
        """
        Evaluate a logical expression with the given variable bindings.
        
        Args:
            expr: The SymPy expression to evaluate
            binding: A dictionary mapping variable names to nodes
            sub_graph: The subgraph containing relations between nodes
            
        Returns:
            bool: The result of evaluating the expression
        """
        # Handle AND expressions
        if isinstance(expr, And):
            return all(self._evaluate_binding(arg, binding, sub_graph) for arg in expr.args)
        
        # Handle OR expressions
        elif isinstance(expr, Or):
            return any(self._evaluate_binding(arg, binding, sub_graph) for arg in expr.args)
        
        # Handle NOT expressions
        elif isinstance(expr, Not):
            return not self._evaluate_binding(expr.args[0], binding, sub_graph)
        
        # Handle atomic predicates (Symbol objects)
        elif isinstance(expr, Symbol):
            # Extract predicate name and arguments
            pred_str = str(expr)
            match = re.match(r'([^(]+)\(([^)]+)\)', pred_str)
            if not match:
                return False
            
            pred_name = match.group(1)
            arg_names = [arg.strip() for arg in match.group(2).split(',')]
            
            # Map variable names to actual nodes
            node_args = [binding[arg] for arg in arg_names]
            
            # Check if this is a type predicate (e.g., paved-area(x))
            if len(node_args) == 1 and pred_name in SEMANTIC_LABELS:
                # Check if the node is of this type
                return node_args[0].name == pred_name

            elif pred_name == 'landable_area':
                return node_args[0].name in SEMANTIC_LABELS
            
            # Check if this is a property predicate (e.g., is_large_area(x))
            elif len(node_args) == 1:
                # Check if the node has this property
                # First, try direct property match
                if pred_name in node_args[0].properties:
                    return node_args[0].properties[pred_name]
                
                # Then try with 'is_' prefix removed (for properties like 'is_large_area')
                if pred_name.startswith('is_') and pred_name[3:] in node_args[0].properties:
                    return node_args[0].properties[pred_name[3:]]
                
                # Finally, try with 'has_' prefix removed (for properties like 'has_irregular_shape')
                if pred_name.startswith('has_') and pred_name[4:] in node_args[0].properties:
                    return node_args[0].properties[pred_name[4:]]
                
                # If property not found, return False
                return False
            

            
            # Check if this is a relation predicate (e.g., on(y, x))
            elif len(node_args) == 2:
                # Check if this relation exists in the subgraph
                if sub_graph.has_edge(node_args[0], node_args[1]):
                    edge_data = sub_graph.get_edge_data(node_args[0], node_args[1])
                    return edge_data.get('relation') == pred_name
                
                # Also check the reverse direction
                # if sub_graph.has_edge(node_args[1], node_args[0]):
                #     edge_data = sub_graph.get_edge_data(node_args[1], node_args[0])
                #     return edge_data.get('relation') == pred_name
            
            # If not found, return False
            return False
        
        # Default case
        return False        

    def _parse_rule(self, rule):
        # Extract quantifiers
        quantifier_part = re.match(r'^∀([\w,\s]+):', rule)
        if quantifier_part:
            quantifiers = [q.strip() for q in quantifier_part.group(1).split(',')]
        else:
            quantifiers = []
        
        # Extract predicates and conclusion
        # Split by the implication arrow
        parts = rule.split('→')
        if len(parts) != 2:
            raise ValueError(f"Invalid rule format: {rule}. Expected format: '∀x, y: pred1 ∧ pred2 → conclusion'")
        
        # Get the part after the quantifiers and before the arrow
        antecedent_part = parts[0]
        if ':' in antecedent_part:
            antecedent_part = antecedent_part.split(':', 1)[1]
        
        # Parse the antecedent into a SymPy expression
        antecedent_expr = self._parse_logical_expression(antecedent_part.strip())
        
        # Get the conclusion
        conclusion = Expression(parts[1].strip())
        
        return quantifiers, antecedent_expr, conclusion

    def _parse_logical_expression(self, expr_str):
        """
        Parse a logical expression string into a SymPy expression.
        Handles AND (∧), OR (∨), and NOT (¬) operations.
        """
        # First check if the expression contains OR operations
        if '∨' in expr_str:
            # Split by OR and parse each subexpression
            or_parts = expr_str.split('∨')
            or_exprs = [self._parse_logical_expression(part.strip()) for part in or_parts]
            return Or(*or_exprs)
        
        # If no OR, check for AND operations
        elif '∧' in expr_str:
            # Split by AND and parse each subexpression
            and_parts = expr_str.split('∧')
            and_exprs = [self._parse_logical_expression(part.strip()) for part in and_parts]
            return And(*and_exprs)
        
        # Check for NOT operations
        elif expr_str.startswith('¬'):
            # Parse the expression after the NOT
            inner_expr = self._parse_logical_expression(expr_str[1:].strip())
            return Not(inner_expr)
        
        # Base case: a simple predicate
        else:
            return Expression(expr_str).expr
    
    def __str__(self):
        return self.rule_str