import numpy as np
from landing_site_identification.utils import calculate_contour_center, get_bounding_box, get_line_points, \
    get_angle_from_slope, find_max_area, find_landing_region
from shapely import LineString, Polygon, Point, box
from shapely.ops import nearest_points
import random
import networkx as nx
import matplotlib.pyplot as plt
from landing_site_identification.fol import Predicate, PredicateEvaluator
import shapely
import cv2
import math

# RELATIONS = {'left at':0, 'right at':1, 'top of':2, 'bottom of':3, 'in':4, 'on':5, 'near':6, 'contain':7,
#              'top left of':8, 'top right of':9, 'bottom left of':10, 'bottom right of':11, 'intersect with':12}

RELATIONS = {'adjacent to': 0, 'on': 1, 'contain': 2}
RELATIONS_INV = {v: k for k, v in RELATIONS.items()}

AREA_SEMANTICS = ['paved-area', 'dirt', 'grass', 'gravel', 'water', 'pool', 'fence', 'tree', 'bald-tree', 'roof']
SMALL_OBJECTS = ['wall', 'window', 'door', 'fence-pole', 'vegetation', 'ar-marker', 'person', 'dog', 'car', 'bicycle',
                 'obstacle', 'rocks']

HAZARD_NATURAL_AREAS = ['pool']
HAZARD_NATURAL_OBJS = ['water', 'tree']

LANDABLE_AREAS = ['paved-area', 'dirt', 'grass']
ARTIFICIAL_AREAS = ['paved-area', 'wall', 'window', 'door', 'fence', 'fence-pole', 'ar-marker', 'person', 'dog', 'car',
                    'bicycle', 'obstacle']
NATURAL_AREAS = ['dirt', 'grass', 'gravel', 'water', 'pool', 'vegetation', 'rocks', 'tree', 'bald-tree']

SEMANTIC_LABELS = ['unlabeled', 'paved-area', 'dirt', 'grass', 'gravel', 'water',
                   'rocks', 'pool', 'vegetation', 'roof', 'wall', 'window', 'door',
                   'fence', 'fence-pole', 'person', 'dog', 'car', 'bicycle', 'tree',
                   'bald-tree', 'ar-marker', 'obstacle', 'conflicting']

''' 
specific relation for semantic labels:
adjacent to: [paved-area, dirt, grass, gravel, water, pool, vegetation, fence, tree, bald-tree]
on: [roof, wall, window, door, fence-pole, ar-marker, person, dog, car, bicycle, obstacle]
'''


# RELATIONS = {
#     # Directional relations
#     'left of': 0, 'right of': 1, 'above': 2, 'below': 3,
#     'top left of': 4, 'top right of': 5, 'bottom left of': 6, 'bottom right of': 7,

#     # Containment relations
#     'inside': 8, 'surrounds': 9,

#     # Distance relations
#     'very close to': 10, 'close to': 11, 'near': 12, 'far from': 13,

#     # Positional relations
#     'adjacent to': 14, 'between': 15, 'aligned with': 16,
# }

def _prob_from_area_ratio(ratio, tau=0.10, softness=0.05, edge_p=0.99):
    """
    ratio: area / (H*W) in [0,1]
    tau: center (your old 0.10 threshold)
    softness: half-width of the transition; larger = smoother (e.g., 0.05)
    edge_p: probability at tau ± softness (e.g., 0.99 => 0.01/0.99)
    """
    ratio = max(0.0, min(1.0, float(ratio)))
    k = math.log(edge_p / (1.0 - edge_p)) / softness  # slope so that p(tau±softness)=edge/1-edge
    return 1.0 / (1.0 + math.exp(-k * (ratio - tau)))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def split_large_contours(contour, mask, min_area=1000, max_area=50000):
    """Split large contours into smaller, more meaningful segments.
    
    Args:
        contour: The large contour to split
        mask: Binary mask of the contour
        min_area: Minimum area for a valid sub-contour
        max_area: Threshold above which contours should be split
        
    Returns:
        List of sub-contours
    """
    area = cv2.contourArea(contour)
    if area <= max_area:
        return [contour]

    # Method 1: Distance transform and watershed
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = sure_fg.astype(np.uint8)

    # Find markers for watershed
    _, markers = cv2.connectedComponents(sure_fg)

    # Add 1 to all labels to ensure background is not 0
    markers = markers + 1

    # Mark unknown region as 0
    unknown = cv2.subtract(mask, sure_fg)
    markers[unknown == 255] = 0

    # Apply watershed
    markers = cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers)

    # Extract contours from watershed result
    sub_contours = []
    for label in range(2, markers.max() + 1):
        sub_mask = np.zeros_like(mask)
        sub_mask[markers == label] = 255
        sub_contours_found, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for sub_contour in sub_contours_found:
            sub_area = cv2.contourArea(sub_contour)
            if sub_area >= min_area:
                sub_contours.append(sub_contour)

    # If watershed didn't split effectively, try morphological operations
    if len(sub_contours) <= 1:
        kernel = np.ones((5, 5), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=2)
        eroded_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for sub_contour in eroded_contours:
            sub_area = cv2.contourArea(sub_contour)
            if sub_area >= min_area:
                sub_contours.append(sub_contour)

    # If still no good splits, use skeleton-based approach
    if len(sub_contours) <= 1:
        skeleton = cv2.ximgproc.thinning(mask)
        # Use skeleton endpoints and branch points to create cuts
        sub_mask = mask.copy()
        sub_mask[skeleton > 0] = 0
        sub_contours_found, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for sub_contour in sub_contours_found:
            sub_area = cv2.contourArea(sub_contour)
            if sub_area >= min_area:
                sub_contours.append(sub_contour)

    # If all methods failed, return the original contour
    return sub_contours if sub_contours else [contour]


def _split_contour_by_grid(full_h, full_w, contour, tile_px=50, min_cov=0.5):
    """
    Return a list of sub-contours (in full-image coordinates) obtained by tiling the
    component defined by `contour`.
    """
    x, y, w, h = cv2.boundingRect(contour)
    # ROI mask of the component
    comp_mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(comp_mask, [contour - [x, y]], -1, 255, thickness=cv2.FILLED)

    pieces = []
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for yy in range(0, h, tile_px):
        for xx in range(0, w, tile_px):
            y2 = min(yy + tile_px, h)
            x2 = min(xx + tile_px, w)
            tile_mask = comp_mask[yy:y2, xx:x2]
            if tile_mask.size == 0:
                continue
            cov = float(cv2.countNonZero(tile_mask)) / float((y2 - yy) * (x2 - xx))
            if cov < min_cov:
                continue

            # lift back to full image and lightly clean
            full_piece = np.zeros((full_h, full_w), np.uint8)
            full_piece[y + yy:y + y2, x + xx:x + x2] = tile_mask
            full_piece = cv2.morphologyEx(full_piece, cv2.MORPH_OPEN, kernel)

            # Each kept tile may contain 1+ small contours—collect them
            res, _ = cv2.findContours(full_piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for sc in res:
                pieces.append(sc)
    return pieces


def check_relation(angle):
    if 337.5 < angle < 360 or 0 <= angle <= 22.5:
        relation = RELATIONS['right at']
    elif angle > 22.5 and angle <= 67.5:
        relation = RELATIONS['top right of']
    elif 67.5 < angle <= 112.5:  # need to consider the case when the angle is 90
        relation = RELATIONS['top of']
    elif angle > 112.5 and angle <= 157.5:
        relation = RELATIONS['top left of']
    elif angle > 157.5 and angle <= 202.5:
        relation = RELATIONS['left at']
    elif angle > 202.5 and angle <= 247.5:
        relation = RELATIONS['bottom left of']
    elif angle > 247.5 and angle <= 292.5:
        relation = RELATIONS['bottom of']
    elif angle > 292.5 and angle <= 337.5:
        relation = RELATIONS['bottom right of']
    # print(angle)
    return relation


# node class for knowledge graph
class Node:
    def __init__(self, name):
        self.name = name
        self.children = []
        self.parents = []
        self.data = None
        self.properties = {}

    def add_child(self, child):
        self.children.append(child)
        child.parents.append(self)

    def add_parent(self, parent):
        self.parents.append(parent)
        parent.children.append(self)

    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name


class Zone(Node):
    _id = 0
    IMAGE = None
    SEMANTIC_MAP = None

    @staticmethod
    def set_image(image):
        Zone.IMAGE = image

    @staticmethod
    def set_semantic_map(semantic_map):
        Zone.SEMANTIC_MAP = semantic_map

    def __init__(self, semantic_class, semantic_val, contour, area, prob_map=None):
        super().__init__(semantic_class)
        self.id = Zone._id
        self.semantic_val = semantic_val
        Zone._id += 1
        self.contour = contour
        self.area = area
        self.shape_props = self.analyze_shape()
        self.properties = {}
        if self.name in ARTIFICIAL_AREAS:
            self.properties['type'] = 'artificial'
        elif self.name in NATURAL_AREAS:
            self.properties['type'] = 'natural'
        else:
            self.properties['type'] = 'unknown'
        # self.area = area
        # self.center = calculate_contour_center(contour)
        self.bbox = get_bounding_box(contour)
        # print("bbox: ", self.bbox)
        self.polygon = Polygon(contour.reshape(-1, 2))
        self.center = self.polygon.centroid.coords[0]

        self.mask = self.generate_mask(self.contour, Zone.IMAGE.shape[:2])
        # print("mask: ", self.mask.sum())
        # self.area = self.mask.sum()
        if prob_map is not None:
            self.semantic_conf = self.cal_semantic_confidence(prob_map)
            H, W = Zone.IMAGE.shape[:2]
            ratio = self.area / (H * W)
            p = _prob_from_area_ratio(ratio, tau=0.10, softness=0.05, edge_p=0.99)
            self.properties['large_area'] = p
        else:
            if self.area / (Zone.IMAGE.shape[0] * Zone.IMAGE.shape[1]) > 0.1:
                self.properties['large_area'] = True
            else:
                self.properties['large_area'] = False

        if self.shape_props['shape'] == 'complex polygon' or self.shape_props['shape'] == 'unknown':
            self.properties['irregular_shape'] = True
        else:
            self.properties['irregular_shape'] = False

        self.interest_regions = []

    def analyze_shape(self):
        properties = {}

        # Area
        properties['area'] = cv2.contourArea(self.contour)

        # Perimeter
        properties['perimeter'] = cv2.arcLength(self.contour, True)

        # Circularity
        properties['circularity'] = 4 * np.pi * properties['area'] / (properties['perimeter'] ** 2)

        # Convexity
        hull = cv2.convexHull(self.contour)
        hull_area = cv2.contourArea(hull)
        properties['convexity'] = properties['area'] / hull_area if hull_area > 0 else 0

        # Rectangularity
        x, y, w, h = cv2.boundingRect(self.contour)
        properties['rectangularity'] = properties['area'] / (w * h) if w * h > 0 else 0

        # Number of vertices (after approximation)
        epsilon = 0.02 * properties['perimeter']
        approx = cv2.approxPolyDP(self.contour, epsilon, True)
        properties['vertices'] = len(approx)

        # Determine shape based on properties
        properties['shape'] = self.determine_shape(properties)

        return properties

    def determine_shape(self, props):
        if props['vertices'] == 3:
            return 'triangle'
        elif props['vertices'] == 4:
            if 0.95 < props['rectangularity'] <= 1.05:
                return 'rectangle'
            else:
                return 'quadrilateral'
        elif props['vertices'] == 5:
            return 'pentagon'
        elif props['vertices'] == 6:
            return 'hexagon'
        elif props['vertices'] > 6:
            if props['circularity'] > 0.8:
                return 'circle'
            else:
                return 'complex polygon'
        else:
            return 'unknown'

    def has_sharp_edges(self, angle_threshold=30, simplification_tolerance=0.02, perimeter_ratio_threshold=0.9):
        # Convert contour to numpy array if it's not already
        contour = np.array(self.contour).reshape(-1, 2)

        # 1. Analyze angles between consecutive edges
        sharp_angles = 0
        for i in range(len(contour)):
            prev = contour[i - 1]
            curr = contour[i]
            next = contour[(i + 1) % len(contour)]

            v1 = prev - curr
            v2 = next - curr
            angle = np.abs(np.degrees(np.arctan2(np.cross(v1, v2), np.dot(v1, v2))))
            if angle < angle_threshold or angle > (360 - angle_threshold):
                sharp_angles += 1

        # 2. Simplify the polygon and check number of vertices
        epsilon = simplification_tolerance * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # 3. Compare original perimeter to simplified perimeter
        original_perimeter = cv2.arcLength(contour, True)
        simplified_perimeter = cv2.arcLength(approx, True)
        perimeter_ratio = simplified_perimeter / original_perimeter

        # Determine if the polygon has sharp edges
        has_sharp_edges = (sharp_angles > len(contour) * 0.1 or  # More than 10% of angles are sharp
                           len(approx) > len(contour) * 0.5 or  # Simplified polygon retains more than 50% of vertices
                           perimeter_ratio > perimeter_ratio_threshold)  # Simplified perimeter is close to original

        return has_sharp_edges

    def is_near_to(self, other_zone, distance_threshold=100):
        if self.center_distance_to(other_zone) <= distance_threshold:
            return True
        return False

    def is_adjacent_to(self, other_zone, distance_threshold=1.0):
        # Check if the polygons are within a small distance of each other
        try:
            if self.polygon.distance(
                    other_zone.polygon) <= distance_threshold and self.name in AREA_SEMANTICS and other_zone.name in AREA_SEMANTICS:
                return True

            # Alternative method: Check if the polygons share any edges
            intersection = self.polygon.intersection(other_zone.polygon)
            if isinstance(intersection,
                          LineString) and self.name in AREA_SEMANTICS and other_zone.name in AREA_SEMANTICS:
                return True

            return False
        except shapely.errors.GEOSException:
            # Handle topology exceptions by using buffer to clean up the polygons
            try:
                # Apply a small buffer to clean up the polygons
                clean_poly1 = self.polygon.buffer(0)
                clean_poly2 = other_zone.polygon.buffer(0)

                # Try the intersection again with cleaned polygons
                if clean_poly1.distance(
                        clean_poly2) <= distance_threshold and self.name in AREA_SEMANTICS and other_zone.name in AREA_SEMANTICS:
                    return True

                intersection = clean_poly1.intersection(clean_poly2)
                if isinstance(intersection,
                              LineString) and self.name in AREA_SEMANTICS and other_zone.name in AREA_SEMANTICS:
                    return True

                return False
            except Exception:
                # If all else fails, assume they're not adjacent
                print(f"Warning: Could not determine adjacency between {self.name} and {other_zone.name}")
                return False

    def is_on(self, other_zone, distance_threshold=1):
        try:
            if self.name in SMALL_OBJECTS and other_zone.name in AREA_SEMANTICS:
                if self.polygon.distance(other_zone.polygon) <= distance_threshold and self.center[0] <= \
                        other_zone.polygon.bounds[2] and self.center[0] >= other_zone.polygon.bounds[0] and self.center[
                    1] <= other_zone.polygon.bounds[3] and self.center[1] >= other_zone.polygon.bounds[1]:
                    return True

                center_point = Point(self.center)
                if other_zone.polygon.contains(center_point) or other_zone.polygon.distance(
                        center_point) <= distance_threshold:
                    return True
            return False
        except shapely.errors.GEOSException:
            try:
                # Clean up polygons
                clean_poly = other_zone.polygon.buffer(0)
                center_point = Point(self.center)

                if self.name in SMALL_OBJECTS and other_zone.name in AREA_SEMANTICS:
                    if clean_poly.contains(center_point) or clean_poly.distance(center_point) <= distance_threshold:
                        return True
                return False
            except Exception:
                print(f"Warning: Could not determine if {self.name} is on {other_zone.name}")
                return False

    def contains(self, other_zone):
        # Check if both zones are AREA_SEMANTICS
        # if self.name in AREA_SEMANTICS and other_zone.name in AREA_SEMANTICS:
        # return self.polygon.covers(other_zone.polygon)
        return other_zone.is_on(self)
        # return False

    def cal_semantic_confidence(self, prob_map):
        # calculate the mean value of prob_map in the self.mask region
        return np.mean(prob_map[self.mask == 1])

    def set_interest_region(self, region):
        self.interest_regions.append(region)

    def generate_mask(self, contour, image_shape):
        # Create a blank image of zeros
        mask = np.zeros(image_shape, dtype=np.uint8)

        # Draw the contour on the image with color 1
        cv2.drawContours(mask, [contour], 0, 1, -1)
        # check whether the semantic value of the pixels with value equal to 1 is the same as the semantic value of the zone,
        #  if not, change the value on the mask to 0
        # print("semantic_val: ", self.semantic_val)
        mask = mask * (Zone.SEMANTIC_MAP == self.semantic_val)

        # plt.imshow(mask)
        # plt.show()
        # cv2.imshow('mask', cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        return mask

    def min_distance_to(self, other_zone):
        return cv2.pointPolygonTest(other_zone.contour, self.center, True)

    def center_distance_to(self, other_zone):
        # return np.sqrt((self.center[0] - other_zone.center[0])**2 + (self.center[1] - other_zone.center[1])**2)
        center_point = Point(self.center[0], self.center[1])
        distance = other_zone.polygon.distance(center_point)
        return distance

    def relation_to(self, other_zone):
        relation = None
        # adjacent to
        if self.is_adjacent_to(other_zone):
            relation = 'adjacent_to'
            if self.is_near_to(other_zone):
                relation = 'near_to'

        # on
        elif self.is_on(other_zone):
            relation = 'on'

        # contain
        elif self.contains(other_zone):
            relation = 'contain'

        # in
        elif other_zone.contains(self):
            relation = 'in'

        return relation

        # left
        # nearest = nearest_points(Point(self.center[0], self.center[1]), other_zone.polygon)
        # coord = list(nearest[1].coords)[0]
        # coord_transform =(coord[0], Zone.IMAGE.shape[0]-coord[1])
        # center_transform = (self.center[0], Zone.IMAGE.shape[0]-self.center[1])
        # # slope = (coord_transform[1] - center_transform[1]) / ((coord_transform[0] - center_transform[0]) + 0.0001)
        # angle = get_angle_from_slope(coord_transform[1] - center_transform[1], coord_transform[0] - center_transform[0])
        # # print(angle)
        # relations.append(check_relation(angle))

        # other_center_transform = (other_zone.center[0], Zone.IMAGE.shape[0]-other_zone.center[1])
        # # slope = (other_center_transform[1] - center_transform[1]) / ((other_center_transform[0] - center_transform[0]) + 0.0001)
        # angle = get_angle_from_slope(other_center_transform[1] - center_transform[1], other_center_transform[0] - center_transform[0])
        # relations.append(check_relation(angle))  

        # if other_zone.polygon.contains(self.polygon):
        #     relations.append(RELATIONS['in'])
        # if self.polygon.contains(other_zone.polygon):
        #     relations.append(RELATIONS['contain'])        

        # return list(set(relations))

    def relation_to_old(self, other_zone):

        # left
        left_segment = LineString([(0, self.center[1]), (self.center[0], self.center[1])])

        right_segment = LineString([(self.center[0], self.center[1]), (1152, self.center[1])])
        top_segment = LineString([(self.center[0], 0), (self.center[0], self.center[1])])
        bottom_segment = LineString([(self.center[0], self.center[1]), (self.center[0], 648)])
        relations = []
        if other_zone.polygon.intersects(left_segment):
            relations.append(RELATIONS['left at'])
        if other_zone.polygon.intersects(right_segment):
            relations.append(RELATIONS['right at'])
        if other_zone.polygon.intersects(top_segment):
            relations.append(RELATIONS['top of'])
        if other_zone.polygon.intersects(bottom_segment):
            relations.append(RELATIONS['bottom of'])
        if other_zone.polygon.contains(self.polygon):
            relations.append(RELATIONS['in'])
        if self.polygon.contains(other_zone.polygon):
            relations.append(RELATIONS['contain'])

        slope_line_points = get_line_points(Zone.IMAGE, self.center, slope=1)
        top_left_line = LineString([slope_line_points[0], self.center])
        bottom_right_line = LineString([self.center, slope_line_points[1]])
        if other_zone.polygon.intersects(top_left_line):
            relations.append(RELATIONS['top left of'])
        if other_zone.polygon.intersects(bottom_right_line):
            relations.append(RELATIONS['bottom right of'])

        slope_line_points = get_line_points(Zone.IMAGE, self.center, slope=-1)
        bottom_left_line = LineString([slope_line_points[0], self.center])
        top_right_line = LineString([self.center, slope_line_points[1]])
        if other_zone.polygon.intersects(top_right_line):
            relations.append(RELATIONS['top right of'])
        if other_zone.polygon.intersects(bottom_left_line):
            relations.append(RELATIONS['bottom left of'])

        return relations

    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name

    def is_very_close_to(self, other_zone, threshold=2.0):
        """Check if this zone is very close to another zone."""
        return self.polygon.distance(other_zone.polygon) <= threshold

    def is_far_from(self, other_zone, threshold=10.0):
        """Check if this zone is far from another zone."""
        return self.polygon.distance(other_zone.polygon) >= threshold

    def surrounds(self, other_zone):
        """Check if this zone surrounds another zone without containing it."""
        return (self.polygon.contains(other_zone.polygon.centroid) and
                not self.polygon.contains(other_zone.polygon))

    def borders(self, other_zone, min_boundary_length=5.0):
        """Check if this zone shares a significant boundary with another zone."""
        try:
            intersection = self.polygon.intersection(other_zone.polygon)
            if isinstance(intersection, LineString):
                return intersection.length >= min_boundary_length
            return False
        except Exception:
            return False

    def intersects(self, other_zone):
        """Check if this zone intersects with another zone."""
        return self.polygon.intersects(other_zone.polygon) and not self.polygon.contains(other_zone.polygon)

    def is_shadowed_by(self, other_zone, sun_direction=(0, -1)):
        """Check if this zone is shadowed by another zone given sun direction."""
        # Simplified shadow calculation
        if other_zone.name in ['tree', 'bald-tree', 'building']:
            # Project a shadow line from the other zone in the sun direction
            other_center = other_zone.center
            shadow_length = 10.0  # Approximate shadow length
            shadow_end = (other_center[0] + sun_direction[0] * shadow_length,
                          other_center[1] + sun_direction[1] * shadow_length)
            shadow_line = LineString([other_center, shadow_end])
            return self.polygon.intersects(shadow_line)
        return False

    def is_accessible_from(self, other_zone):
        """Check if this zone is accessible from another zone."""
        # Two zones are accessible if they're adjacent and no obstacles between them
        if not self.is_adjacent_to(other_zone):
            return False

        # Check if there's a clear path between centers
        center_line = LineString([self.center, other_zone.center])

        # Check if any obstacle intersects this line
        for node in Zone.all_zones:
            if node.name in ['obstacle', 'fence', 'wall'] and node.polygon.intersects(center_line):
                return False

        return True

    ##### prob
    def prob_adjacent_to(
            self,
            other_zone: "Zone",
            *,
            dist_tau: float = 8.0,  # 修改点1：从 1.0 改为 8.0 (允许约8像素的缝隙)
            dist_alpha: float = 0.5,  # 修改点2：从 4.0 改为 0.5 (让概率下降得更平缓)
            dist_cap: float = 25.0,

            # overlap penalty
            overlap_beta: float = 10.0,
            overlap_eps: float = 0.05,  # 修改点3：从 0.005 改为 0.02 (容忍 2% 的边缘重叠噪音)
    ):
        """
        Adjusted for robustness:
        - dist_tau=8.0: 距离 8 像素以内都算有 adjacent 的可能性
        - dist_alpha=0.5: 距离每增加 1 像素，概率下降不会那么剧烈
        - overlap_eps=0.02: 容忍边缘处理时产生的微小重叠
        """
        A, B = self.polygon, other_zone.polygon

        def _compute(polyA, polyB):
            # ... (这部分逻辑不变) ...
            d = min(polyA.distance(polyB), dist_cap)
            p_dist = _sigmoid(dist_alpha * (dist_tau - d))

            inter_area = polyA.intersection(polyB).area
            min_area = max(min(polyA.area, polyB.area), 1e-9)
            overlap_ratio = inter_area / min_area

            penalty = math.exp(-overlap_beta * max(0.0, overlap_ratio - overlap_eps))
            p_adj = p_dist * penalty

            p_adj = _clip01(p_adj)
            # ...
            return p_adj, {}  # 简化返回

        try:
            return _compute(A, B)
        except shapely.errors.GEOSException:
            try:
                return _compute(A.buffer(0), B.buffer(0))
            except Exception as e:
                print(f"[prob_adjacent_to] topology_failed: {e}")
                return 0.0, {"error": "topology_failed"}

    def prob_near_to(self, other_zone, tau=100.0, softness=20.0):
        d = float(self.polygon.distance(other_zone.polygon))  # or approx_edge_distance / center_distance

        def p_near_from_distance(d, tau=100.0, softness=20.0, edge_p=0.99):
            """
            d: edge (or center) distance in pixels (or meters)
            tau: 'near' center; was your old threshold
            softness: half-width of the transition; larger = smoother
            edge_p: probability at d = tau ± softness (0.99/0.01 by default)
            """
            k = math.log(edge_p / (1.0 - edge_p)) / float(softness)
            return 1.0 / (1.0 + math.exp(k * (d - tau)))

        return p_near_from_distance(d, tau=tau, softness=softness, edge_p=0.99)

    def prob_contains(self, other_zone, coverage_tau: float = 0.05, coverage_alpha: float = 10.0):
        """
        Modified to detect ANY significant intersection (Collision).
        Checks both:
        1. How much of Child (Obstacle) is in Parent (Zone).
        2. How much of Parent (Zone) is covered by Child (Obstacle).
        """
        A, B = self.polygon, other_zone.polygon
        if not B.is_valid:
            B = B.buffer(0)
        if not A.is_valid:
            A = A.buffer(0)
        # 快速检查
        if B.area < 1e-6 or A.area < 1e-6:
            return 0.0, {"p_contain": 0.0}

        try:
            inter_area = A.intersection(B).area
        except Exception:
            inter_area = A.buffer(0).intersection(B.buffer(0)).area

        if inter_area <= 0:
            return 0.0, {"p_contain": 0.0}

        # 计算双向覆盖率
        ratio_b_in_a = float(inter_area / B.area)  # 障碍物有多少在区域里 (Contain)
        ratio_a_in_b = float(inter_area / A.area)  # 区域有多少被障碍物覆盖 (Covered By)

        # 核心修改：取两者的最大值
        # 逻辑：无论是障碍物进了区域，还是区域进了障碍物，只要重叠严重，就是 Collision
        ratio = max(ratio_b_in_a, ratio_a_in_b)

        # Sigmoid 映射
        p = _sigmoid(coverage_alpha * (ratio - coverage_tau))

        return _clip01(p), {
            "coverage_ratio": float(ratio),
            "ratio_b_in_a": ratio_b_in_a,
            "ratio_a_in_b": ratio_a_in_b,
            "p_contain": float(_clip01(p))
        }

    def prob_relation_to(self, other_zone):
        # 基础过滤：只计算 Landable Area 对其他物体的关系
        if self.name not in LANDABLE_AREAS:
            return 0.0, None

        # 避免计算 Landable 对 Landable 的关系（根据你的需求保留或删除）
        if other_zone.name in LANDABLE_AREAS:
            return 0.0, None

        # --- 核心修改开始 ---

        # 1. 优先计算 Contain (包含)
        # 逻辑：如果 B 有 >60% 的面积在 A 里面，这就不仅是靠近了，这是包含
        p_contain, _ = self.prob_contains(other_zone)
        if p_contain > 0.6:  # 阈值可以根据松紧度调整，0.6 比较稳健
            return p_contain, 'contain'

        # 2. 其次计算 Adjacent (相邻/接触)
        # 逻辑：如果不包含，但是边缘贴合紧密
        p_adj, _ = self.prob_adjacent_to(other_zone)
        # 由于 adjacent 带有重叠惩罚(overlap penalty)，数值通常偏小
        # 我们给它一个较低的通过门槛，只要显著大于 0 就认为是相邻
        if p_adj > 0.3:
            return p_adj, 'adjacent_to'

        # 3. 最后计算 Near (靠近)
        # 逻辑：如果不包含也不相邻，但距离很近
        p_near_to = self.prob_near_to(other_zone)
        if p_near_to > 0.5:
            return p_near_to, 'near_to'

        # --- 核心修改结束 ---

        return 0.0, None


class Relation:
    def __init__(self, parent, child, name, property=None, prob=None):
        self.name = name
        self.parent = parent
        self.child = child
        self.property = property
        self.prob = prob

    def __str__(self):
        return f'{self.parent} - {self.name}, {self.prob} - {self.child}'

    def __repr__(self):
        return self.name


class SceneGraph:
    def __init__(self, scene_image):
        self._scene_image = scene_image
        self._semantic = None
        self._nodes = []
        self._relations = []
        self._graph = nx.DiGraph()

    def set_semantic(self, semantic):
        self._semantic = semantic

    def get_nodes(self):
        return self._nodes

    def get_relations(self):
        return self._relations

    @staticmethod
    def create_graph(scene_image, semantic_mask, pixel_ratio, area_threshold):
        scene_graph = SceneGraph(scene_image)
        Zone.set_image(scene_image)
        Zone.set_semantic_map(semantic_mask)
        # Find the zones (nodes) in the scene graph
        zones = []
        prob_map = None
        unique_semantics = np.unique(semantic_mask)

        for semantic_label in unique_semantics:
            semantic_label = int(semantic_label)
            semantic_class = SEMANTIC_LABELS[semantic_label]
            mask = np.where(semantic_mask == semantic_label, 1, 0)
            # Convert the mask to uint8
            mask_uint8 = (mask * 255).astype(np.uint8)

            # Check if mask_uint8 is valid and has nonzero pixels
            if mask_uint8 is None or np.count_nonzero(mask_uint8) == 0:
                continue
            # Find contours in the mask
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            H, W = semantic_mask.shape[:2]
            if semantic_class in LANDABLE_AREAS:
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if area < area_threshold:
                        continue

                    if area >= area_threshold * 2:
                        sub_contours = _split_contour_by_grid(
                            H, W, contour,
                        )
                        if len(sub_contours) == 0:
                            # Fallback: keep the original if splitting produced nothing
                            zone = Zone(semantic_class, semantic_label, contour, area, prob_map)
                            zones.append(zone)
                        else:
                            for sc in sub_contours:
                                sub_area = cv2.contourArea(sc)
                                zone = Zone(semantic_class, semantic_label, sc, sub_area, prob_map)
                                zones.append(zone)
                    else:
                        zone = Zone(semantic_class, semantic_label, contour, area, prob_map)
                        zones.append(zone)
            else:
                # if semantic_class not in SMALL_OBJECTS:
                #     continue
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if contour.shape[0] < 3:
                        continue
                    zone = Zone(semantic_class, semantic_label, contour, area)
                    # if area < 100:
                    # continue
                    zones.append(zone)

        for i in range(len(zones)):
            scene_graph.add_node(zones[i])
            # print(zones[i].name, zones[i].semantic_conf)

        for i, zone_1 in enumerate(zones):
            if zone_1.name in LANDABLE_AREAS:
                # we only care about the relations between landable zones and others
                for j, zone_2 in enumerate(zones):
                    if i != j:
                        relation = zone_1.relation_to(zone_2)
                        if relation is not None:
                            # print(zone_1.name, zone_2.name, relation)
                            distance = zone_1.center_distance_to(zone_2) * pixel_ratio
                            scene_graph.add_relation(Relation(zone_1, zone_2, relation, {'distance': distance}))

        return scene_graph

    # @staticmethod
    # def create_graph_prob(scene_image, semantic_mask, prob_map, pixel_ratio, area_threshold):
    #     scene_graph = SceneGraph(scene_image)
    #     Zone.set_image(scene_image)
    #     Zone.set_semantic_map(semantic_mask)
    #     # Find the zones (nodes) in the scene graph
    #     zones = []
    #     unique_semantics = np.unique(semantic_mask)
    #
    #     H, W = semantic_mask.shape[:2]
    #     for semantic_label in unique_semantics:
    #         semantic_label = int(semantic_label)
    #         semantic_class = SEMANTIC_LABELS[semantic_label]
    #         mask = np.where(semantic_mask == semantic_label, 1, 0)
    #         # Convert the mask to uint8
    #         mask_uint8 = (mask * 255).astype(np.uint8)
    #
    #         # Check if mask_uint8 is valid and has nonzero pixels
    #         if mask_uint8 is None or np.count_nonzero(mask_uint8) == 0:
    #             continue
    #         # Find contours in the mask
    #         contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #         if semantic_class in LANDABLE_AREAS:
    #             for contour in contours:
    #                 area = cv2.contourArea(contour)
    #                 if area < area_threshold:
    #                     continue
    #
    #                 if area >= area_threshold * 2:
    #                     sub_contours = _split_contour_by_grid(
    #                         H, W, contour,
    #                     )
    #                     if len(sub_contours) == 0:
    #                         # Fallback: keep the original if splitting produced nothing
    #                         zone = Zone(semantic_class, semantic_label, contour, area, prob_map)
    #                         zones.append(zone)
    #                     else:
    #                         for sc in sub_contours:
    #                             sub_area = cv2.contourArea(sc)
    #                             zone = Zone(semantic_class, semantic_label, sc, sub_area, prob_map)
    #                             zones.append(zone)
    #                 else:
    #                     zone = Zone(semantic_class, semantic_label, contour, area, prob_map)
    #                     zones.append(zone)
    #         else:
    #             # if semantic_class not in SMALL_OBJECTS:
    #             #     continue
    #             for contour in contours:
    #                 area = cv2.contourArea(contour)
    #                 if contour.shape[0] < 3:
    #                     continue
    #                 zone = Zone(semantic_class, semantic_label, contour, area, prob_map)
    #                 if area < 100:
    #                     continue
    #                 zones.append(zone)
    #
    #     for i in range(len(zones)):
    #         scene_graph.add_node(zones[i])
    #         # print(zones[i].name, zones[i].semantic_conf)
    #
    #     for i, zone_1 in enumerate(zones):
    #         if zone_1.name in LANDABLE_AREAS:
    #             # we only care about the relations between landable zones and others
    #             for j, zone_2 in enumerate(zones):
    #                 if i != j:
    #                     p, relation = zone_1.prob_relation_to(zone_2)
    #                     if relation is not None:
    #                         # print(zone_1.name, zone_2.name, relation)
    #                         distance = zone_1.center_distance_to(zone_2) * pixel_ratio
    #                         scene_graph.add_relation(Relation(zone_1, zone_2, relation, {'distance': distance}, p))
    #
    #     return scene_graph

    @staticmethod
    def create_graph_prob(scene_image, semantic_mask, prob_map, pixel_ratio, area_threshold):
        # 引入 STRtree 用于加速几何查询
        from shapely.strtree import STRtree

        scene_graph = SceneGraph(scene_image)
        Zone.set_image(scene_image)
        Zone.set_semantic_map(semantic_mask)

        zones = []
        unique_semantics = np.unique(semantic_mask)
        H, W = semantic_mask.shape[:2]

        # 1. 提取 Zones (优化了 Mask 生成和代码结构)
        for semantic_label in unique_semantics:
            semantic_label = int(semantic_label)
            semantic_class = SEMANTIC_LABELS[semantic_label]

            # 忽略未标记区域或特定忽略类别
            if semantic_class == 'unlabeled':
                continue

            # 优化：直接布尔运算转 uint8，比 np.where 略快
            mask_uint8 = (semantic_mask == semantic_label).astype(np.uint8) * 255

            # 快速检查：如果该类别像素极少，直接跳过，避免 findContours 开销
            if cv2.countNonZero(mask_uint8) < 3:
                continue

            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)

                # 统一的极小面积过滤 (根据实际情况调整阈值，例如 5 或 10)
                if area < 5:
                    continue

                # 针对 Landable Area 的特殊处理 (大区域分割)
                if semantic_class in LANDABLE_AREAS:
                    if area < area_threshold:
                        # 虽然是 Landable 但太小，忽略或作为普通 Zone 添加?
                        # 保持原逻辑：忽略太小的 landable
                        continue


                    if area >= area_threshold * 2:
                        sub_contours = _split_contour_by_grid(H, W, contour)
                        if not sub_contours:
                            zones.append(Zone(semantic_class, semantic_label, contour, area, prob_map))
                        else:
                            for sc in sub_contours:
                                sub_area = cv2.contourArea(sc)
                                # 分割后也要过滤太小的碎片
                                if sub_area > 200:
                                    zones.append(Zone(semantic_class, semantic_label, sc, sub_area, prob_map))
                    else:
                        zones.append(Zone(semantic_class, semantic_label, contour, area, prob_map))

                # 针对其他物体的处理
                else:
                    if semantic_class in SMALL_OBJECTS:
                        if area < 20:
                            continue
                    else:
                        if area < 100:
                            continue
                    zones.append(Zone(semantic_class, semantic_label, contour, area, prob_map))

        # 将所有 Zone 添加到图节点
        for zone in zones:
            scene_graph.add_node(zone)

        # 2. 建立空间关系 (优化核心：使用 STRtree 替代 N^2 循环)

        # 分离 Landable 和 Non-Landable
        landable_zones = [z for z in zones if z.name in LANDABLE_AREAS]
        other_zones = [z for z in zones if z not in landable_zones]  # 包括其他 landable zones 吗？
        # 原逻辑是：if zone_1 in LANDABLE... for zone_2 in zones (if i!=j)
        # 这意味着 Landable zone 需要计算与 "所有其他 zone" 的关系

        if not landable_zones or len(zones) < 2:
            return scene_graph

        # 构建 R-Tree 索引 (索引所有 zones，方便查询)
        # 注意：STRtree 存储的是几何对象，我们需要一种方式映射回 Zone 对象
        # 方法 A: 另外维护一个列表映射 (Shapely 2.0+ 推荐方式)
        all_geoms = [z.polygon for z in zones]
        tree = STRtree(all_geoms)

        # 定义查询半径 (像素)，对应 prob_near_to 的有效范围
        # 如果 prob_near_to 在很远的地方也可能 > 0，这里需要设大一点，或者分两层过滤
        search_radius = 100.0  # 举例：只计算 100 像素以内的关系

        for zone_1 in landable_zones:
            # 查询所有与 zone_1 包围盒相交或距离很近的 zones
            # query 返回的是 indices

            # 获取 zone_1 的几何对象
            geom_1 = zone_1.polygon

            # 使用 buffer 扩大查询范围，以包含 'near' 关系的物体
            # 或者使用 tree.query_nearest (取决于 shapely 版本，这里用通用的 buffer query)
            search_geom = geom_1.buffer(search_radius)
            candidate_indices = tree.query(search_geom)

            for idx in candidate_indices:
                zone_2 = zones[idx]

                # 跳过自身
                if zone_1 is zone_2:
                    continue

                # 计算概率关系
                p, relation = zone_1.prob_relation_to(zone_2)

                if relation is not None:
                    distance = zone_1.center_distance_to(zone_2) * pixel_ratio
                    if p > 0.01:
                        scene_graph.add_relation(
                            Relation(zone_1, zone_2, relation, {'distance': distance}, p)
                        )

        return scene_graph

    def add_node(self, node):
        self._nodes.append(node)
        self._graph.add_node(node, pos=node.center)

    def add_relation(self, relation):
        self._relations.append(relation)

        self._graph.add_edge(relation.parent,
                             relation.child, relation=relation.name, distance=relation.property['distance']
                             , prob=relation.prob)

    def get_nodes_by_semantics(self, semantics):
        nodes = []
        for node in self._nodes:
            if node.name in semantics:
                nodes.append(node)
        return nodes

    def get_sub_graph(self, node):
        sub_graph = nx.DiGraph()
        sub_graph.add_node(node)
        for relation in self._relations:
            if relation.parent == node:
                sub_graph.add_node(relation.child)
                sub_graph.add_edge(node, relation.child, relation=relation.name)
            elif relation.child == node:
                sub_graph.add_node(relation.parent)
                sub_graph.add_edge(relation.parent, node, relation=relation.name)
        return sub_graph

    def draw_nodes(self, semantic_class=None):
        output_image = self._scene_image.copy()
        if not semantic_class:
            for node in self._nodes:
                # set a random color
                # color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                # cv2.drawContours(output_image, [node.contour], -1, color, 2)
                if 'suspicious' in node.properties and node.properties['suspicious']:
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 0)
                cv2.circle(output_image, tuple(map(int, node.center)), 5, color, -1)
                # write the name of the node on the image
                cv2.putText(output_image, node.name, tuple(map(int, node.center)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 0, 0), 1)
        else:
            for node in self._nodes:
                if node.name == semantic_class:
                    color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                    cv2.drawContours(output_image, [node.contour], -1, color, 2)

        return output_image

    def validate_nodes(self):
        pass

    def filter_landing_zones(self, tile_height, tile_width):
        landable_zones = []
        for node in self._graph.nodes():
            if node.name in ['grass-merged', 'gravel', 'pavement-merged', 'dirt-merged', 'paved-area', 'dirt', 'grass']:
                viable = True
                # print("node: ", node.name, node.area)

                if node.area < tile_height * tile_width:
                    continue
                successors = list(self._graph.successors(node))
                for successor in successors:
                    if successor.name == 'rock-merged' and self._graph.edges[node, successor]['distance'] < 5:
                        viable = False
                        break
                    elif successor.name == 'obstacle':
                        viable = False
                        break

                if viable:
                    landable_zones.append(node)

        return landable_zones

    def get_landing_regions(self, landing_zones, tile_height, tile_width):
        landable_regions = []
        for zone in landing_zones:
            regions = find_landing_region(zone.mask, zone.bbox, 1, (tile_height, tile_width))
            # landable_regions.extend(regions)
            zone_best_region = None
            zone_max_distance = 0
            if len(regions) != 0:
                successors = list(self._graph.successors(zone))
                for region in regions:
                    region_center = Point((region[0] + region[2]) // 2, (region[1] + region[3]) // 2)
                    min_distance = 100000
                    for successor in successors:
                        # distance = (region_center[0] - successor.center[0])**2 + (region_center[1] - successor.center[1])**2
                        # print(zone.name, successor.name, distance, region_center, successor.center)

                        distance = successor.polygon.distance(region_center)
                        if distance < min_distance:
                            min_distance = distance
                    if min_distance > zone_max_distance:
                        zone_max_distance = min_distance
                        zone_best_region = region
                if zone_best_region:
                    zone.set_interest_region(zone_best_region)
                    # print('zone best region: ', zone.name, zone_best_region, zone_max_distance)
                    landable_regions.append((zone_best_region, zone_max_distance))

        # sort the regions based on the distance to the nearest obstacle
        landable_regions = sorted(landable_regions, key=lambda x: x[1], reverse=True)

        return landable_regions

    def draw_sub_graph(self, sub_graph):
        output_image = self._scene_image.copy()
        for node in sub_graph.nodes():
            cv2.circle(output_image, tuple(map(int, node.center)), 5, (0, 255, 0), -1)
            # write the name of the node on the image
            cv2.putText(output_image, node.name, tuple(map(int, node.center)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 0, 0), 1)

        # Correctly access edge attributes
        for source, target in sub_graph.edges():
            # Get the edge data (attributes)
            edge_data = sub_graph.get_edge_data(source, target)
            relation = edge_data.get('relation', 'unknown')

            if relation != 'distance_to':
                cv2.line(output_image, tuple(map(int, source.center)), tuple(map(int, target.center)), (0, 0, 255), 1)
                # Optionally display the relation name
                midpoint = ((source.center[0] + target.center[0]) // 2,
                            (source.center[1] + target.center[1]) // 2)
                cv2.putText(output_image, relation, tuple(map(int, midpoint)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return output_image

    def draw_graph(self):
        # create a white image with the same size as the original image
        # output_image = np.ones_like(self._scene_image) * 255
        output_image = self._scene_image.copy()
        # draw nodes on the image using node center
        for node in self._nodes:
            cv2.circle(output_image, tuple(map(int, node.center)), 5, (0, 255, 0), -1)
            # write the name of the node on the image
            cv2.putText(output_image, node.name, tuple(map(int, node.center)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 1)

        # draw relations on the image
        for relation in self._relations:
            # write the name of the relation on the image
            if relation.name != 'distance_to':
                cv2.line(output_image, tuple(map(int, relation.parent.center)), tuple(map(int, relation.child.center)),
                         (0, 0, 255), 1)
                cv2.putText(output_image, relation.name,
                            tuple(map(int, ((relation.parent.center[0] + relation.child.center[0]) // 2,
                                            (relation.parent.center[1] + relation.child.center[1]) // 2))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            elif relation.property['value'] < 3:
                cv2.line(output_image, tuple(map(int, relation.parent.center)), tuple(map(int, relation.child.center)),
                         (0, 0, 255), 1)
                # print(relation.parent.name, relation.name, relation.child.name)
                cv2.putText(output_image, 'near',
                            tuple(map(int, ((relation.parent.center[0] + relation.child.center[0]) // 2,
                                            (relation.parent.center[1] + relation.child.center[1]) // 2))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        return output_image

    def draw_graph_nx(self):
        pos = nx.get_node_attributes(self._graph, 'pos')
        edge_labels = nx.get_edge_attributes(self._graph, 'relation')
        nx.draw(self._graph, pos, with_labels=True, node_size=1000, font_size=8, node_color='skyblue',
                font_color='black')
        nx.draw_networkx_edge_labels(self._graph, pos, edge_labels=edge_labels)
        plt.show()

    def __str__(self):
        return f"Nodes: {self._nodes}, Relations: {self._relations}"

    def __repr__(self):
        return f"Nodes: {self._nodes}, Relations: {self._relations}"

    def generate_predicates(self):
        """Generate predicates based on node properties and relations"""
        predicates = []

        # Generate predicates for node properties
        for node in self._nodes:
            # Type predicates
            if 'type' in node.properties:
                pred = Predicate(f"{node.properties['type']}", True, [node.name])
                predicates.append(pred)

            # Area size predicates
            if 'large_area' in node.properties:
                pred = Predicate("is_large_area" if node.properties['large_area'] else "is_small_area", [node.name])
                predicates.append(pred)

            # Shape predicates
            if 'irregular_shape' in node.properties:
                pred = Predicate("has_irregular_shape" if node.properties['irregular_shape'] else "has_regular_shape",
                                 [node.name])
                predicates.append(pred)

            # Semantic class predicates
            if node.name in LANDABLE_AREAS:
                pred = Predicate("is_landable", [node.name])
                predicates.append(pred)

            # Shape properties predicates
            if hasattr(node, 'shape_props'):
                pred = Predicate(f"has_shape_{node.shape_props['shape']}", [node.name])
                predicates.append(pred)

        # Generate predicates for relations between nodes
        for relation in self._relations:
            # Basic relation predicates
            pred = Predicate(relation.name.replace(" ", "_"), [relation.parent.name, relation.child.name])
            predicates.append(pred)

            # Distance-based predicates
            if 'distance' in relation.property:
                distance = relation.property['distance']
                if distance < 2.0:
                    pred = Predicate("very_close_to", [relation.parent.name, relation.child.name])
                    predicates.append(pred)
                elif distance < 5.0:
                    pred = Predicate("close_to", [relation.parent.name, relation.child.name])
                    predicates.append(pred)

        self._predicates = predicates
        return predicates

    def get_predicates(self):
        """Return all predicates in the scene graph"""
        if not self._predicates:
            self.generate_predicates()
        return self._predicates
