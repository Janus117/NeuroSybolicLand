from landing_site_identification.fol import Rule
from landing_site_identification.onnx_semantic_seg import load_model, run_inference
from landing_site_identification.kg import SceneGraph
import numpy as np
import os
import cv2
from landing_site_identification.utils import draw_interest_regions
from landing_site_identification.settings import DATA_DIR, DATA_TRAIN, DATA_VAL, DATA_TEST, set_rules
import torch
import json
from shapely.geometry import Polygon
from landing_site_identification.pfol import SallopDroneSafetyReasoner


# def eval_context(neuroysm, image_path, context):
#     image = cv2.imread(os.path.join('test_images', image_path))
#     image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_NEAREST)

#     # Get semantic segmentation
#     semantic_map, prob_map = oneformer_predict(oneformer, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), device)

class NeuroSymLand:
    def __init__(self, context='delivery', params=None):
        # Default parameters
        self.params = {
            'IMG_SIZE_X': 640,
            'IMG_SIZE_Y': 480,
            'PIXEL_RESOLUTION': 0.01,
            'AREA_THRESHOLD': 100,
            'LANDABLE_SEMANTICS': ['paved-area', 'grass', 'dirt'],
            'OBSTACLE_SEMANTICS': ['person', 'car', 'bicycle', 'tree', 'obstacle']
        }

        # Update with provided parameters
        if params:
            self.params.update(params)

        self.model = None
        # if model_path is None:
        #     raise ValueError("model_path is required")

        # self.model = load_model(model_path)
        self.set_context(context)

        # warm up
        # dummy_image = np.zeros((int(self.params['IMG_SIZE_Y']), int(self.params['IMG_SIZE_X']), 3), dtype=np.uint8)
        # for i in range(10):
        #     run_inference(self.model, dummy_image, size=(int(self.params['IMG_SIZE_X']), int(self.params['IMG_SIZE_Y'])))

    def set_context(self, context):
        self.context = context
        rules_str, rule_natural = set_rules(context)
        self.rules = [Rule(rule) for rule in rules_str]
        self.rule_natural = rule_natural
        self.reasoner = SallopDroneSafetyReasoner(provenance="topkproofs",
                                                  k=3,
                                                  rules_type=context)
        self.context = context
        if context == 'delivery':
            self.flatness_weight = 0.4
            self.distance_weight = 0.4
            self.drone_distance_weight = 0.2
        elif context == 'emergency':
            self.flatness_weight = 0.2
            self.distance_weight = 0.2
            self.drone_distance_weight = 0.6
        elif context == 'rescue':
            self.flatness_weight = 0.2
            self.distance_weight = 0.8
            self.drone_distance_weight = 0

    def gen_scene_graph(self, image):
        semantic_map = run_inference(self.model, image,
                                     size=(int(self.params['IMG_SIZE_X']), int(self.params['IMG_SIZE_Y'])))
        mask = np.argmax(semantic_map, axis=1).squeeze()
        scene_graph = SceneGraph.create_graph(image, mask, float(self.params['PIXEL_RESOLUTION']),
                                              int(self.params['AREA_THRESHOLD']))
        return scene_graph, mask

    def calculate_flatness_map(self, image, method="sobel"):
        """
        Calculate a flatness map for the entire image.
        
        Args:
            image: RGB image
            method: Method for flatness calculation
                
        Returns:
            Flatness map where higher values indicate flatter regions
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Calculate gradients based on selected method
        if method == "sobel":
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
        elif method == "scharr":
            grad_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
            grad_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
            magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
        elif method == "laplacian":
            magnitude = np.abs(cv2.Laplacian(gray, cv2.CV_64F))

        # Normalize and invert (so higher values mean flatter)
        max_val = 100.0  # Empirical maximum value for normalization
        flatness_map = 1.0 - np.minimum(magnitude / max_val, 1.0)

        return flatness_map

    def calculate_flatness_score(self, flatness_map, box):
        """
        Calculate flatness score for a region using a pre-computed flatness map.
        
        Args:
            flatness_map: Pre-computed flatness map
            box: Region of interest (x, y, width, height)
            
        Returns:
            Flatness score (higher is better, 1.0 = perfectly flat)
        """
        x, y, w, h = box
        roi = flatness_map[y:y + h, x:x + w]

        # Calculate average flatness in the region
        flatness_score = np.mean(roi)

        return flatness_score

    def calculate_distance_score(self, distance, max_distance=10.0):
        """
        Calculate score based on distance to nearest obstacle.
        
        Args:
            distance: Distance to nearest obstacle
            max_distance: Maximum distance to consider (normalization factor)
            
        Returns:
            Distance score (higher is better)
        """
        # Normalize distance to 0-1 range
        normalized_distance = min(distance / max_distance, 1.0)
        return normalized_distance

    def find_optimal_landing_site(self, image, safe_nodes, scene_graph, tile_height=50, tile_width=50,
                                  # flatness_weight=0.4, distance_weight=0.3, drone_distance_weight=0.3,
                                  flatness_method="sobel", stride=10):
        """
        Find the optimal landing site within safe nodes using a sliding window approach.
        
        Args:
            image: RGB image
            safe_nodes: List of safe nodes from symbolic reasoning
            scene_graph: Scene graph containing relations
            tile_height: Height of landing region
            tile_width: Width of landing region
            flatness_weight: Weight for flatness score (0-1)
            distance_weight: Weight for distance to obstacles score (0-1)
            drone_distance_weight: Weight for distance to drone score (0-1)
            flatness_method: Method for flatness calculation
            stride: Step size for sliding window
            
        Returns:
            List of (region, combined_score, flatness_score, distance_score, drone_distance_score) tuples, sorted by score
        """
        # Pre-compute flatness map for the entire image
        flatness_map = self.calculate_flatness_map(image, method=flatness_method)

        # Calculate image center (drone position)
        image_height, image_width = image.shape[:2]
        image_center = (image_width / 2, image_height / 2)

        # First pass: collect all potential regions and their raw scores
        potential_regions = []

        # For each safe node
        for node in safe_nodes:
            # Get node polygon and bounding box
            polygon = node.polygon

            # Make sure the polygon is valid
            if not polygon.is_valid:
                # Try to fix the polygon
                polygon = polygon.buffer(0)
                if not polygon.is_valid:
                    # Skip this node if we can't fix the polygon
                    continue

            x, y, w, h = node.bbox

            # Apply sliding window within the node's bounding box
            for window_y in range(y, y + h - tile_height + 1, stride):
                for window_x in range(x, x + w - tile_width + 1, stride):
                    # Create window rectangle (x, y, width, height format)
                    window_rect = (window_x, window_y, tile_width, tile_height)

                    # Create window polygon with coordinates in correct order
                    window_coords = [
                        (window_x, window_y),
                        (window_x + tile_width, window_y),
                        (window_x + tile_width, window_y + tile_height),
                        (window_x, window_y + tile_height)
                    ]
                    try:
                        window_polygon = Polygon(window_coords)

                        # Ensure the window polygon is valid
                        if not window_polygon.is_valid:
                            window_polygon = window_polygon.buffer(0)
                            if not window_polygon.is_valid:
                                continue

                        # Check if window is completely within the node using a try-except block
                        try:
                            if not polygon.contains(window_polygon):
                                continue
                        except Exception as e:
                            # If there's an error with the topology check, skip this window
                            continue

                        # check if the window's semantic is safe
                        window_mask = node.mask[window_y:window_y + tile_height, window_x:window_x + tile_width]

                        if np.sum(window_mask) / (tile_height * tile_width) < 0.99:
                            # print(np.sum(window_mask) / (tile_height * tile_width))

                            continue

                        # Calculate flatness score from pre-computed map
                        flatness_score = self.calculate_flatness_score(flatness_map, window_rect)

                        # Calculate raw distance to nearest obstacle
                        obstacle_distance = self._calculate_distance_to_obstacles(node, window_polygon, scene_graph)

                        # Calculate raw distance to drone
                        drone_distance = self.calculate_distance_to_drone_score(window_rect, image_center)

                        # Add to list of potential regions
                        potential_regions.append((window_rect, flatness_score, obstacle_distance, drone_distance))
                    except Exception as e:
                        # Skip this window if there's any error
                        continue

                        # If no potential regions found, return empty list
        if not potential_regions:
            return [], flatness_map

        # Second pass: normalize scores and calculate combined scores
        scored_regions = []

        # Find max distances for normalization
        max_obstacle_distance = max(region[2] for region in potential_regions)
        max_drone_distance = max(region[3] for region in potential_regions)

        # If max distances are 0, avoid division by zero
        if max_obstacle_distance == 0:
            max_obstacle_distance = 1.0
        if max_drone_distance == 0:
            max_drone_distance = 1.0

        # Calculate normalized scores and combined scores
        for window_rect, flatness_score, obstacle_distance, drone_distance in potential_regions:
            # Normalize distances to 0-1 range
            if self.context == 'rescue':
                obstacle_distance_score = 1 - (obstacle_distance / max_obstacle_distance)
                if obstacle_distance_score > 0.9:
                    obstacle_distance_score = 0.5

            else:
                obstacle_distance_score = obstacle_distance / max_obstacle_distance

            # For drone distance, we want closer to be better, so invert the normalized score
            drone_distance_score = 1.0 - (drone_distance / max_drone_distance)

            # Calculate combined score

            combined_score = (self.flatness_weight * flatness_score) + \
                             (self.distance_weight * obstacle_distance_score) + \
                             (self.drone_distance_weight * drone_distance_score)

            # Add to list of scored regions
            scored_regions.append((window_rect, combined_score, flatness_score,
                                   obstacle_distance_score, drone_distance_score))

        # Sort regions by combined score (highest first)
        scored_regions.sort(key=lambda x: x[1], reverse=True)

        return scored_regions, flatness_map

    def calculate_distance_to_drone_score(self, window_rect, image_center, max_distance=None):
        """
        Calculate score based on distance to drone (image center).
        
        Args:
            window_rect: Region of interest (x, y, width, height)
            image_center: Center point of the image (drone position)
            max_distance: Maximum distance for normalization (optional)
                
        Returns:
            Raw distance to drone (for normalization later)
        """
        x, y, w, h = window_rect
        # Calculate center of the window
        window_center = (x + w / 2, y + h / 2)

        # Calculate Euclidean distance to drone
        distance = np.sqrt((window_center[0] - image_center[0]) ** 2 +
                           (window_center[1] - image_center[1]) ** 2)

        return distance

    def _calculate_distance_to_obstacles(self, node, window_polygon, scene_graph):
        """
        Calculate the minimum distance from the window to any obstacle using BFS.
        
        Args:
            node: The safe node containing the window
            window_polygon: Polygon representing the landing window
            scene_graph: The scene graph containing all relations
            
        Returns:
            Minimum distance to any obstacle
        """
        # Create a point at the center of the window
        window_center = window_polygon.centroid

        # Get obstacle semantics from parameters
        obstacle_semantics = self.params['OBSTACLE_SEMANTICS']

        if self.context == 'rescue':
            obstacle_semantics = ["person"]

        # Initialize BFS
        visited = set()
        queue = [node]
        visited.add(node)

        # Find minimum distance to any obstacle
        min_distance = float('inf')

        while queue:
            current_node = queue.pop(0)

            # If current node is an obstacle (except the starting node), calculate distance
            if current_node != node and current_node.name in obstacle_semantics:
                distance = current_node.polygon.distance(window_center)
                min_distance = min(min_distance, distance)

            # Add unvisited successors to the queue
            for successor in scene_graph._graph.successors(current_node):
                if successor not in visited:
                    visited.add(successor)
                    queue.append(successor)

        # If no obstacles found, return a default maximum distance
        if min_distance == float('inf'):
            min_distance = 10.0  # Default maximum distance

        return min_distance

    def run(self, image, semantic_map=None, tile_height=50, tile_width=50,
            flatness_method="sobel", stride=10):
        """
        Run the NeuroSym system with flatness score integration.
        
        Args:
            image: Input RGB image
            semantic_map: Pre-computed semantic map (optional)
            tile_height: Height of landing region
            tile_width: Width of landing region
            flatness_weight: Weight for flatness score (0-1)
            distance_weight: Weight for distance to obstacles score (0-1)
            drone_distance_weight: Weight for distance to drone score (0-1)
            flatness_method: Method for flatness calculation
            stride: Step size for sliding window
            
        Returns:
            Tuple of (landing_regions, visualization_images)
        """
        assert abs((
                               self.flatness_weight + self.distance_weight + self.drone_distance_weight) - 1.0) < 1e-6, "Weights must sum to 1.0"

        vis_image = image.copy()
        # Step 1: Generate scene graph
        # if semantic_map is None:
        #     scene_graph, semantic_map = self.gen_scene_graph(image)
        # else:
        scene_graph = SceneGraph.create_graph(image, semantic_map, float(self.params['PIXEL_RESOLUTION']),
                                              int(self.params['AREA_THRESHOLD']))

        # Step 2: Get landable nodes and their sub graphs
        landable_nodes = scene_graph.get_nodes_by_semantics(self.params['LANDABLE_SEMANTICS'])
        safe_nodes = []
        dangerous_nodes = []
        danger_reasons = {}

        for node in landable_nodes:
            sub_graph = scene_graph.get_sub_graph(node)
            if self.context == 'rescue':
                is_dangerous = True
            else:
                is_dangerous = False

            for rule in self.rules:
                result = rule.evaluate(sub_graph, node)
                if self.context == 'rescue':
                    if result:
                        is_dangerous = False
                        break
                else:
                    if result:
                        is_dangerous = True
                        danger_reasons[node] = self.rule_natural[str(rule)]
                        break

            if not is_dangerous:
                safe_nodes.append(node)
            else:
                dangerous_nodes.append(node)
                if self.context != 'rescue':
                    rule_text = self._convert_rule_to_ascii(danger_reasons[node])
                    # if 'person' in rule_text:
                    #     continue
                    lines = self._split_text_to_fit(rule_text, 20)

                    # Calculate text dimensions for background overlay
                    line_height = 15
                    text_height = len(lines) * line_height
                    max_text_width = 0
                    for line in lines:
                        text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                        max_text_width = max(max_text_width, text_size[0])

                    # Add padding to the background
                    padding_x, padding_y = 5, 5
                    bg_width = max_text_width + 2 * padding_x
                    bg_height = text_height + 2 * padding_y

                    # Calculate background position
                    bg_x = int(node.center[0] - bg_width / 2)
                    bg_y = int(node.center[1] - bg_height / 2)

                    # Create a semi-transparent overlay
                    overlay = vis_image.copy()
                    cv2.rectangle(overlay, (bg_x, bg_y), (bg_x + bg_width, bg_y + bg_height),
                                  (0, 0, 0), -1)  # Black background
                    # Apply the overlay with transparency
                    alpha = 0.6  # Transparency factor (0.0 = fully transparent, 1.0 = opaque)
                    cv2.addWeighted(overlay, alpha, vis_image, 1 - alpha, 0, vis_image)

                    # Draw text on top of the overlay
                    text_y = int(node.center[1] - (text_height / 2) + padding_y)
                    for line in lines:
                        text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                        text_x = int(node.center[0] - text_size[0] / 2)
                        cv2.putText(vis_image, line, (text_x, text_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)  # White text
                        text_y += line_height

        # print('safe nodes: ', safe_nodes)

        # Step 3: Find optimal landing sites using sliding window
        scored_regions, flatness_map = self.find_optimal_landing_site(
            image,
            safe_nodes,
            scene_graph,
            tile_height=tile_height,
            tile_width=tile_width,
            # flatness_weight=self.flatness_weight,
            # distance_weight=self.distance_weight,
            # drone_distance_weight=self.drone_distance_weight,
            flatness_method=flatness_method,
            stride=stride
        )

        # Step 4: Visualize the best landing regions
        if len(scored_regions) > 0:
            best_region, best_score, flatness_score, obstacle_distance_score, drone_distance_score = scored_regions[0]
            x, y, w, h = best_region

            # Convert from (x, y, w, h) to (x1, y1, x2, y2) format
            region_corners = (x, y, x + w, y + h)
            vis_image = draw_interest_regions(vis_image, [region_corners], (0, 255, 0), 3)

            # Add score information
            # cv2.putText(vis_image, f"Score: {best_score:.2f}", (x, y-10), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # cv2.putText(vis_image, f"F: {flatness_score:.2f} O: {obstacle_distance_score:.2f} D: {drone_distance_score:.2f}", 
            #             (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Draw drone position (image center)
            image_height, image_width = image.shape[:2]
            drone_center = (int(image_width / 2), int(image_height / 2))
            # cv2.drawMarker(vis_image, drone_center, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        # else:
        #     # put text no landing site found
        #     cv2.putText(vis_image, "No safe landing site found", (20, 240), 
        #                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        # Create semantic visualization
        semantic_vis = self._create_semantic_visualization(semantic_map)

        # Create flatness visualization using the pre-computed flatness map
        flatness_vis = self._create_flatness_visualization_from_map(flatness_map)

        return scored_regions, (vis_image, semantic_vis, flatness_vis)

    def run_prob(self, image, semantic_map=None, prob=None, tile_height=50, tile_width=50,
                 flatness_method="sobel", stride=10):
        """
        Run the NeuroSym system with flatness score integration.

        Args:
            image: Input RGB image
            semantic_map: Pre-computed semantic map (optional)
            tile_height: Height of landing region
            tile_width: Width of landing region
            flatness_weight: Weight for flatness score (0-1)
            distance_weight: Weight for distance to obstacles score (0-1)
            drone_distance_weight: Weight for distance to drone score (0-1)
            flatness_method: Method for flatness calculation
            stride: Step size for sliding window

        Returns:
            Tuple of (landing_regions, visualization_images)
        """
        assert abs((
                           self.flatness_weight + self.distance_weight + self.drone_distance_weight) - 1.0) < 1e-6, "Weights must sum to 1.0"

        vis_image = image.copy()
        # Step 1: Generate scene graph
        # if semantic_map is None:
        #     scene_graph, semantic_map = self.gen_scene_graph(image)
        # else:
        scene_graph = SceneGraph.create_graph_prob(image, semantic_map,prob, float(self.params['PIXEL_RESOLUTION']),
                                              int(self.params['AREA_THRESHOLD']))

        # Step 2: Get landable nodes and their sub graphs
        landable_nodes = scene_graph.get_nodes_by_semantics(self.params['LANDABLE_SEMANTICS'])
        safe_nodes = []
        dangerous_nodes = []
        danger_reasons = {}

        for node in landable_nodes:
            sub_graph = scene_graph.get_sub_graph(node)


            p = self.reasoner.score_scene(sub_graph, node)
            if self.context == 'rescue':
                if p > 0.5:
                    safe_nodes.append(node)
                else:
                    dangerous_nodes.append(node)
            else:
                if p < 0.4:
                    safe_nodes.append(node)
                else:
                    dangerous_nodes.append(node)


        # print('safe nodes: ', safe_nodes)

        # Step 3: Find optimal landing sites using sliding window
        scored_regions, flatness_map = self.find_optimal_landing_site(
            image,
            safe_nodes,
            scene_graph,
            tile_height=tile_height,
            tile_width=tile_width,
            # flatness_weight=self.flatness_weight,
            # distance_weight=self.distance_weight,
            # drone_distance_weight=self.drone_distance_weight,
            flatness_method=flatness_method,
            stride=stride
        )

        # Step 4: Visualize the best landing regions
        if len(scored_regions) > 0:
            best_region, best_score, flatness_score, obstacle_distance_score, drone_distance_score = scored_regions[0]
            x, y, w, h = best_region

            # Convert from (x, y, w, h) to (x1, y1, x2, y2) format
            region_corners = (x, y, x + w, y + h)
            vis_image = draw_interest_regions(vis_image, [region_corners], (0, 255, 0), 3)

            # Add score information
            # cv2.putText(vis_image, f"Score: {best_score:.2f}", (x, y-10),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            # cv2.putText(vis_image, f"F: {flatness_score:.2f} O: {obstacle_distance_score:.2f} D: {drone_distance_score:.2f}",
            #             (x, y-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Draw drone position (image center)
            image_height, image_width = image.shape[:2]
            drone_center = (int(image_width / 2), int(image_height / 2))
            # cv2.drawMarker(vis_image, drone_center, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        # else:
        #     # put text no landing site found
        #     cv2.putText(vis_image, "No safe landing site found", (20, 240),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        # Create semantic visualization
        semantic_vis = self._create_semantic_visualization(semantic_map)

        # Create flatness visualization using the pre-computed flatness map
        flatness_vis = self._create_flatness_visualization_from_map(flatness_map)

        return scored_regions, (vis_image, semantic_vis, flatness_vis)

    def _create_flatness_visualization_from_map(self, flatness_map):
        """Create a visualization from a pre-computed flatness map"""
        # Normalize to 0-255 range
        flatness_vis = (flatness_map * 255).astype(np.uint8)

        # Apply colormap
        flatness_vis = cv2.applyColorMap(flatness_vis, cv2.COLORMAP_JET)

        return flatness_vis

    def _convert_rule_to_ascii(self, rule):
        """Convert a rule with special symbols to ASCII-friendly text"""
        # Replace special symbols with ASCII equivalents
        rule = rule.replace('∀', 'For all ')
        rule = rule.replace('∧', ' AND ')
        rule = rule.replace('∨', ' OR ')
        rule = rule.replace('¬', 'NOT ')
        rule = rule.replace('→', ' -> ')

        # Remove quantifier part for brevity
        if ':' in rule:
            rule = rule.split(':', 1)[1]

        return rule.strip()

    def _split_text_to_fit(self, text, max_chars_per_line):
        """Split text into multiple lines to fit within a certain width"""
        words = text.split()
        lines = []
        current_line = ""

        for word in words:
            # If adding this word would exceed the max length, start a new line
            if len(current_line) + len(word) + 1 > max_chars_per_line and current_line:
                lines.append(current_line)
                current_line = word
            else:
                # Add the word to the current line (with a space if not the first word)
                if current_line:
                    current_line += " " + word
                else:
                    current_line = word

        # Add the last line if it's not empty
        if current_line:
            lines.append(current_line)

        return lines

    def _create_semantic_visualization(self, semantic_mask):
        """Create a colored visualization for semantic segmentation"""
        # Create a color map for semantic classes
        color_map = {
            1: (128, 64, 128),  # paved-area: blue-purple
            2: (130, 76, 0),  # dirt: brown
            3: (0, 102, 0),  # grass: green
            4: (112, 103, 87),  # gravel: gray-brown
            5: (28, 42, 168),  # water: blue
            6: (48, 41, 30),  # rocks: dark brown
            7: (0, 50, 89),  # pool: dark blue
            8: (107, 142, 35),  # vegetation: olive green
            9: (70, 70, 70),  # roof: gray
            10: (102, 102, 156),  # wall: purple-gray
            11: (254, 228, 12),  # window: yellow
            12: (254, 148, 12),  # door: orange
            13: (190, 153, 153),  # fence: pink-gray
            14: (153, 153, 153),  # fence-pole: light gray
            15: (255, 22, 96),  # person: pink
            16: (102, 51, 0),  # dog: dark brown
            17: (9, 143, 150),  # car: teal
            18: (119, 11, 32),  # bicycle: dark red
            19: (51, 51, 0),  # tree: dark green
            20: (190, 250, 190),  # bald-tree: light green
            21: (112, 150, 146),  # ar-marker: gray-green
            22: (2, 135, 115),  # obstacle: green-blue
            23: (255, 0, 0),  # conflicting: red
        }

        # Create an empty visualization image (black background)
        vis = np.zeros((semantic_mask.shape[0], semantic_mask.shape[1], 3), dtype=np.uint8)

        # Fill the visualization with colors based on semantic mask
        for class_id, color in color_map.items():
            vis[semantic_mask == class_id] = color

        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
