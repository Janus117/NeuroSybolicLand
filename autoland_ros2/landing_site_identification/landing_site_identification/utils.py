import numpy as np
import cv2
import math
from skimage.transform import integral_image
import matplotlib.pyplot as plt


def draw_interest_regions(image, interest_regions, color=(255, 0, 0), thickness=3):
    """
    Draw interest regions (tiles) as rectangles on the input image.

    Args:
        image (numpy.ndarray): Input image.
        interest_regions (list): List of interest regions (tiles) represented as (x_min, y_min, x_max, y_max) tuples.
        color (tuple): Color of the rectangle (BGR format).
        thickness (int): Thickness of the rectangle line.

    Returns:
        numpy.ndarray: Output image with interest regions drawn.
    """
    output_image = image.copy()
    # colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    for i, (x_min, y_min, x_max, y_max) in enumerate(interest_regions):
        cv2.rectangle(output_image, (x_min, y_min), (x_max, y_max), color, thickness)

    return output_image

def create_interest_regions(image_size, capture_size, tile_size):
    """
    Create interest regions (tiles) on an image with a given size and overlap.

    Args:
        image_size (tuple): (width, height) of the image in pixels.
        capture_size (tuple): (width, height) of the captured area on the ground in meters.
        tile_size (tuple): (width, height) of the interest region (tile) in meters.
        overlap (float): Overlap between tiles as a fraction (0.0 to 1.0).

    Returns:
        list: List of interest regions (tiles) represented as (x_min, y_min, x_max, y_max) tuples in pixel coordinates.
    """
    image_width, image_height = image_size
    capture_width, capture_height = capture_size
    tile_width, tile_height = tile_size

    # Calculate the pixel-to-meter ratio
    pixel_width_ratio = round(capture_width / image_width, 5)
    pixel_height_ratio = round(capture_height / image_height, 5)

    # Calculate the number of tiles in each direction
    num_tiles_width = int(capture_width / tile_width)
    num_tiles_height = int(capture_height / tile_height)

    pixel_tile_width = int(tile_width / pixel_width_ratio)
    pixel_tile_height = int(tile_height / pixel_height_ratio)

    # Create interest regions (tiles)
    interest_regions = []
    for i in range(num_tiles_height):
        for j in range(num_tiles_width):
            x_min = j * pixel_tile_width
            y_min = i * pixel_tile_height
            x_max = x_min + pixel_tile_width
            y_max = y_min + pixel_tile_height
            interest_regions.append((x_min, y_min, x_max, y_max))

    return interest_regions, (pixel_tile_width, pixel_tile_height)

def calculate_captured_size(fov_h, fov_v, altitude):
    """
    Calculate the captured size in the image given the intrinsic parameters
    of a downward camera, the sensor size, and the altitude of the drone.

    Args:
        intrinsic_matrix (numpy.ndarray): 3x3 intrinsic matrix of the camera.
        sensor_size (tuple): (width, height) of the camera sensor in meters.
        altitude (float): Altitude of the drone in meters.

    Returns:
        tuple: (width, height) of the captured area on the ground in meters.
    """

    # Calculate the captured size on the ground
    width = 2 * altitude * np.tan(fov_h / 2)
    height = 2 * altitude * np.tan(fov_v / 2)

    return width, height


def find_landing_region(mask, bounding_box, area_threshold, kernel_size):

    mask_int = mask.astype(np.uint8)
    # int_img = integral_image(mask_int)
    region = []

    for i in range(bounding_box[1], bounding_box[1]+bounding_box[3], kernel_size[0]//8): # row
        for j in range(bounding_box[0], bounding_box[0]+bounding_box[2], kernel_size[1]//8): # col
            patch = mask[i:i+kernel_size[0], j:j+kernel_size[1]]
            patch_sum = np.sum(patch)
            # print(j, i, j+kernel_size[1], i+kernel_size[0], patch_sum/(kernel_size[0]*kernel_size[1]))
            if patch_sum/(kernel_size[0]*kernel_size[1]) >= area_threshold:
                # print(patch_sum, kernel_size[0], kernel_size[1], area_threshold)
                region.append([j, i, j+kernel_size[1], i+kernel_size[0]])

            # patch_sum = int_img[j+kernel_size[0], i+kernel_size[1]] - int_img[j, i+kernel_size[1]] - int_img[j+kernel_size[0], i] + int_img[j, i]
            # if patch_sum/(mask.shape[0]*mask.shape[1]) > area_threshold:
            #     region.append([j, i, j+kernel_size[1], i+kernel_size[0]])

    return region


def find_max_area(mask, kernel_size=(128, 128)):
    mask_int = mask.astype(np.uint8)
    int_img = integral_image(mask_int)

    rows, cols = mask.squeeze().shape
    max_sum = -1
    max_location = None

    for i in range(rows-kernel_size[0]):
        for j in range(cols-kernel_size[1]):
            patch_sum = int_img[i+kernel_size[0], j+kernel_size[1]] - int_img[i, j+kernel_size[1]] - int_img[i+kernel_size[0], j] + int_img[i, j]
            if patch_sum > max_sum:
                max_sum = patch_sum
                max_location = (i, j)

    return [max_location[1], max_location[0], max_location[1]+kernel_size[1], max_location[0]+kernel_size[0]], max_sum/(kernel_size[0]*kernel_size[1])


def gen_mask_patch(image, mask, patch_pos):
    # mask_max, max_val = find_max_area(mask)
    # print(mask_max, max_val)
    image_mask = np.zeros_like(image)
    # get the mask area in the image
    image_mask = image * np.expand_dims(mask, axis=2)
    # image_mask = image[mask]
    # point_1 = (candidate[0], candidate[1])
    # point_2 = (candidate[2], candidate[3])
    # print(patch_pos)
    image_patch = image_mask[patch_pos[1]:patch_pos[3], patch_pos[0]:patch_pos[2]]
    
    return image_patch


def calculate_bounding_box(mask):
    # Find the x and y coordinates where the mask is true
    x = np.where(np.any(mask, axis=0))[0]
    y = np.where(np.any(mask, axis=1))[0]

    # The bounding box is the min and max of these coordinates
    xmin, xmax = np.min(x), np.max(x)
    ymin, ymax = np.min(y), np.max(y)

    return xmin, ymin, xmax, ymax

def calculate_contour_center(contour):
    # Calculate moments for each contour
    M = cv2.moments(contour)

    # Calculate x,y coordinate of center
    cX = int(M["m10"] / M["m00"])
    cY = int(M["m01"] / M["m00"])

    return cX, cY

def calculate_min_distance(center, contour):
    # Calculate the minimum distance from the center to the contour
    min_distance = cv2.pointPolygonTest(contour, center, True)

    # If the center is inside the contour, the distance is returned as a negative value.
    # We take the absolute value to get the distance.
    return abs(min_distance)

def get_bounding_box(contour):
    # Get the bounding box of the contour
    x, y, w, h = cv2.boundingRect(contour)

    return x, y, w, h

def get_line_points(image, point, slope=1):
    # Calculate the y-intercept of the line
    c = point[1] - slope * point[0]

    # Calculate the start and end points of the line
    start_point = (0, c)
    end_point = (image.shape[1], image.shape[1] + c)

    # Calculate the points of the line within the width of the image
    # line_points = [(i, i + c) for i in range(image.shape[1])]

    # Draw the line on the image
    # cv2.line(image, start_point, end_point, (255, 0, 0), 2)

    return [start_point, end_point]


def get_slope_from_angle(angle):
    # Convert the angle to radians
    angle_rad = math.radians(angle)

    # Calculate the slope of the line
    slope = math.tan(angle_rad)

    return slope

def get_angle_from_slope(slope, x):
    # Calculate the angle in radians
    angle_rad = math.atan2(slope, x)

    # Convert the angle to degrees
    angle_deg = math.degrees(angle_rad)

    # Normalize the angle to the range 0-360
    if angle_deg < 0:
        angle_deg += 360

    return angle_deg


def get_eight_direction_regions(center_point, image_size):
    # split 360 degrees into 8 directions, for each direction, we have a polygon region, each region is represented as a shaply polygon
    # the regions are defined in the image coordinate system, the center_point is the origin
    pass

if __name__ == "__main__":
    # fov_h = np.deg2rad(69)
    # fov_v = np.deg2rad(42)
    # # fov_v = np.deg2rad(90 *  / 640)
    # altitude = 30
    # width, height = calculate_captured_size(fov_h, fov_v, altitude)
    # regions, num_tiles = create_interest_regions((1920, 1080), (width, height), (1, 1))
    # print(regions)
    # image = cv2.imread('test_data/rgb_img.png')
    # # image = cv2.resize(image, (640, 480))
    # output_image = draw_interest_regions(image, regions)

    # cv2.imshow('Image with Interest Regions', output_image)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    # cv2.imwrite('ior.jpg', output_image)
    pass