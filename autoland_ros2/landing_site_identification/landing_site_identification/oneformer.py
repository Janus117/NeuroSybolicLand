from transformers import OneFormerProcessor, OneFormerForUniversalSegmentation, DinatModel, AutoModelForUniversalSegmentation
from PIL import Image
import requests
import torch
import numpy as np

# COCO-Stuff color mapping (133 classes)
COCO_STUFF_COLORS = {
    0: [0, 0, 0],           # background
    1: [220, 20, 60],       # person
    2: [119, 11, 32],       # bicycle
    3: [0, 0, 142],         # car
    4: [0, 0, 230],         # motorcycle
    5: [106, 0, 228],       # airplane
    6: [0, 60, 100],        # bus
    7: [0, 80, 100],        # train
    8: [0, 0, 70],          # truck
    9: [0, 0, 192],         # boat
    10: [250, 170, 30],     # traffic light
    11: [100, 170, 30],     # fire hydrant
    12: [220, 220, 0],      # stop sign
    13: [175, 116, 175],    # parking meter
    14: [250, 0, 30],       # bench
    15: [165, 42, 42],      # bird
    16: [255, 77, 255],     # cat
    17: [0, 226, 252],      # dog
    18: [182, 182, 255],    # horse
    19: [0, 82, 0],         # sheep
    20: [120, 166, 157],    # cow
    21: [110, 76, 0],       # elephant
    22: [174, 57, 255],     # bear
    23: [199, 100, 0],      # zebra
    24: [72, 0, 118],       # giraffe
    25: [255, 179, 240],    # backpack
    26: [0, 125, 92],       # umbrella
    27: [209, 0, 151],      # handbag
    28: [188, 208, 182],    # tie
    29: [0, 220, 176],      # suitcase
    30: [255, 99, 164],     # frisbee
    31: [92, 0, 73],        # skis
    32: [133, 129, 255],    # snowboard
    33: [78, 180, 255],     # sports ball
    34: [0, 228, 0],        # kite
    35: [174, 255, 243],    # baseball bat
    36: [45, 89, 255],      # baseball glove
    37: [134, 134, 103],    # skateboard
    38: [145, 148, 174],    # surfboard
    39: [255, 208, 186],    # tennis racket
    40: [197, 226, 255],    # bottle
    41: [171, 134, 1],      # wine glass
    42: [109, 63, 54],      # cup
    43: [207, 138, 255],    # fork
    44: [151, 0, 95],       # knife
    45: [9, 80, 61],        # spoon
    46: [84, 105, 51],      # bowl
    47: [74, 65, 105],      # banana
    48: [166, 196, 102],    # apple
    49: [208, 195, 210],    # sandwich
    50: [255, 109, 65],     # orange
    51: [0, 143, 149],      # broccoli
    52: [179, 0, 194],      # carrot
    53: [209, 99, 106],     # hot dog
    54: [5, 121, 0],        # pizza
    55: [227, 255, 205],    # donut
    56: [147, 186, 208],    # cake
    57: [153, 69, 1],       # chair
    58: [3, 95, 161],       # couch
    59: [163, 255, 0],      # potted plant
    60: [119, 0, 170],      # bed
    61: [0, 182, 199],      # dining table
    62: [0, 165, 120],      # toilet
    63: [183, 130, 88],     # tv
    64: [95, 32, 0],        # laptop
    65: [130, 114, 135],    # mouse
    66: [110, 129, 133],    # remote
    67: [166, 74, 118],     # keyboard
    68: [219, 142, 185],    # cell phone
    69: [79, 210, 114],     # microwave
    70: [178, 90, 62],      # oven
    71: [65, 70, 15],       # toaster
    72: [127, 167, 115],    # sink
    73: [59, 105, 106],     # refrigerator
    74: [142, 108, 45],     # book
    75: [196, 172, 0],      # clock
    76: [95, 54, 80],       # vase
    77: [128, 76, 255],     # scissors
    78: [201, 57, 1],       # teddy bear
    79: [246, 0, 122],      # hair drier
    80: [191, 162, 208],    # toothbrush
    81: [255, 255, 128],    # banner
    82: [147, 211, 203],    # blanket
    83: [150, 100, 100],    # bridge
    84: [168, 171, 172],    # cardboard
    85: [146, 112, 198],    # counter
    86: [210, 170, 100],    # curtain
    87: [92, 136, 89],      # door-stuff
    88: [218, 88, 184],     # floor-wood
    89: [241, 129, 0],      # flower
    90: [217, 17, 255],     # fruit
    91: [124, 74, 181],     # gravel
    92: [70, 70, 70],       # house
    93: [255, 228, 255],    # light
    94: [154, 208, 0],      # mirror-stuff
    95: [193, 0, 92],       # net
    96: [76, 91, 113],      # pillow
    97: [255, 180, 195],    # platform
    98: [106, 154, 176],    # playingfield
    99: [230, 150, 140],    # railroad
    100: [60, 143, 255],    # river
    101: [128, 64, 128],    # road
    102: [92, 82, 55],      # roof
    103: [254, 212, 124],   # sand
    104: [73, 77, 174],     # sea
    105: [255, 160, 98],    # shelf
    106: [255, 255, 255],   # snow
    107: [104, 84, 109],    # stairs
    108: [169, 164, 131],   # tent
    109: [225, 199, 255],   # towel
    110: [137, 54, 74],     # wall-brick
    111: [135, 158, 223],   # wall-stone
    112: [7, 246, 231],     # wall-tile
    113: [107, 255, 200],   # wall-wood
    114: [58, 41, 149],     # water-other
    115: [183, 121, 142],   # window-blind
    116: [255, 73, 97],     # window-other
    117: [107, 142, 35],    # tree-merged
    118: [190, 153, 153],   # fence-merged
    119: [146, 139, 141],   # ceiling-merged
    120: [70, 130, 180],    # sky-other-merged
    121: [134, 199, 156],   # cabinet-merged
    122: [209, 226, 140],   # table-merged
    123: [96, 36, 108],     # floor-other-merged
    124: [96, 96, 96],      # pavement-merged
    125: [64, 170, 64],     # mountain-merged
    126: [152, 251, 152],   # grass-merged
    127: [208, 229, 228],   # dirt-merged
    128: [206, 186, 171],   # paper-merged
    129: [152, 161, 64],    # food-other-merged
    130: [116, 112, 0],     # building-other-merged
    131: [0, 114, 143],     # rock-merged
    132: [102, 102, 156],   # wall-other-merged
    133: [250, 141, 255]    # rug-merged
}


# semantic classes: {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush', 80: 'banner', 81: 'blanket', 82: 'bridge', 83: 'cardboard', 84: 'counter', 85: 'curtain', 86: 'door-stuff', 87: 'floor-wood', 88: 'flower', 89: 'fruit', 90: 'gravel', 91: 'house', 92: 'light', 93: 'mirror-stuff', 94: 'net', 95: 'pillow', 96: 'platform', 97: 'playingfield', 98: 'railroad', 99: 'river', 100: 'road', 101: 'roof', 102: 'sand', 103: 'sea', 104: 'shelf', 105: 'snow', 106: 'stairs', 107: 'tent', 108: 'towel', 109: 'wall-brick', 110: 'wall-stone', 111: 'wall-tile', 112: 'wall-wood', 113: 'water-other', 114: 'window-blind', 115: 'window-other', 116: 'tree-merged', 117: 'fence-merged', 118: 'ceiling-merged', 119: 'sky-other-merged', 120: 'cabinet-merged', 121: 'table-merged', 122: 'floor-other-merged', 123: 'pavement-merged', 124: 'mountain-merged', 125: 'grass-merged', 126: 'dirt-merged', 127: 'paper-merged', 128: 'food-other-merged', 129: 'building-other-merged', 130: 'rock-merged', 131: 'wall-other-merged', 132: 'rug-merged'}

# load OneFormer fine-tuned on ADE20k for universal segmentation
def load_oneformer(device, model_path):
    processor = OneFormerProcessor.from_pretrained("shi-labs/oneformer_coco_swin_large")
    semantic_labels = ['unlabeled', 'paved-area', 'dirt', 'grass', 'gravel', 'water',
                    'rocks', 'pool', 'vegetation', 'roof', 'wall', 'window', 'door',
                    'fence', 'fence-pole', 'person', 'dog', 'car', 'bicycle', 'tree',
                    'bald-tree', 'ar-marker', 'obstacle', 'conflicting']

    # Create id2label and label2id dictionaries
    id2label = {i: label for i, label in enumerate(semantic_labels)}
    # model = OneFormerForUniversalSegmentation.from_pretrained("shi-labs/oneformer_coco_swin_large")
    model = AutoModelForUniversalSegmentation.from_pretrained(model_path,  is_training=False, id2label=id2label, ignore_mismatched_sizes=True)

    model = model.to(device)
    return {'model': model, 'processor': processor}

def get_segmentation(outputs, target_sizes):
    class_queries_logits = outputs.class_queries_logits  # [batch_size, num_queries, num_classes+1]
    masks_queries_logits = outputs.masks_queries_logits  # [batch_size, num_queries, height, width]

    # Remove the null class `[..., :-1]`
    masks_classes = class_queries_logits.softmax(dim=-1)[..., :-1]
    masks_probs = masks_queries_logits.sigmoid()  # [batch_size, num_queries, height, width]

    # Semantic segmentation logits of shape (batch_size, num_classes, height, width)
    segmentation = torch.einsum("bqc, bqhw -> bchw", masks_classes, masks_probs)
    batch_size = class_queries_logits.shape[0]
    # Resize logits and compute semantic segmentation maps

    if batch_size != len(target_sizes):
        raise ValueError(
            "Make sure that you pass in as many target sizes as the batch dimension of the logits"
        )

    semantic_segmentation = []
    probs = []
    for idx in range(batch_size):
        resized_logits = torch.nn.functional.interpolate(
            segmentation[idx].unsqueeze(dim=0), size=target_sizes[idx], mode="bilinear", align_corners=False
        )
        semantic_map = resized_logits[0].argmax(dim=0)
        # logits to probabilities
        logit_sum = resized_logits[0].sum(dim=0)
        resized_logits = resized_logits[0]/logit_sum
        probs.append(resized_logits)
        semantic_segmentation.append(semantic_map)

    return semantic_segmentation, probs


def oneformer_predict(oneformer, image, device):
    processor = oneformer['processor']
    model = oneformer['model']

    inputs = processor(image, ["semantic"], return_tensors="pt")
    with torch.no_grad():
        for k in inputs.keys():
            inputs[k] = inputs[k].to(device)
        outputs = model(**inputs)

    # you can pass them to processor for semantic postprocessing
    # predicted_semantic_map = processor.post_process_semantic_segmentation(
    #     outputs, target_sizes=[(image.shape[0], image.shape[1])]
    # )[0]
    predicted_semantic_map, prob = get_segmentation(outputs, [(image.shape[0], image.shape[1])])
    semantic_map = predicted_semantic_map[0].detach().cpu().numpy()
    prob = prob[0].detach().cpu().numpy()
    # for each element in the semantic map, get its probability
    # prob = prob[0]
    # prob = prob.cpu().numpy()

    # Assuming semantic_map is a 2D numpy array
    indices = semantic_map.astype(int)
    prob_map = np.zeros_like(semantic_map).astype(np.float32)

    # Use the indices to index into prob
    prob_map = prob[indices, np.arange(prob_map.shape[0])[:, None], np.arange(prob_map.shape[1])]
    
    # prob_map = np.zeros_like(semantic_map).astype(np.float32)

    # for i in range(prob_map.shape[0]):
    #     for j in range(prob_map.shape[1]):
    #         # prob_map[i][j] = 1
    #         prob_map[i][j] = prob[semantic_map[i][j]][i][j]
    #         print(prob_map[i][j], prob[semantic_map[i][j]][i][j])

    return semantic_map, prob_map        

# def semantic_to_rgb(semantic_map):
#     """
#     Convert COCO-Stuff semantic segmentation map to RGB visualization
    
#     Args:
#         semantic_map: numpy array of shape (H, W) with class indices
        
#     Returns:
#         rgb_map: numpy array of shape (H, W, 3) with RGB colors
#     """
#     height, width = semantic_map.shape
#     rgb_map = np.zeros((height, width, 3), dtype=np.uint8)
    
#     # Convert the color dictionary to a numpy array for faster indexing
#     max_class_id = max(COCO_STUFF_COLORS.keys())
#     color_array = np.zeros((max_class_id + 1, 3), dtype=np.uint8)
#     for class_id, color in COCO_STUFF_COLORS.items():
#         color_array[class_id] = color
    
#     # Use the semantic map as indices to get colors
#     valid_indices = (semantic_map >= 0) & (semantic_map <= max_class_id)
#     rgb_map[valid_indices] = color_array[semantic_map[valid_indices]]
    
#     return rgb_map

def semantic_to_rgb(semantic_map):
    palette = np.array([[  0,   0,   0],
                                        [128,  64, 128],
                                        [130,  76,   0],
                                        [  0, 102,   0],
                                        [112, 103,  87],
                                        [ 28,  42, 168],
                                        [ 48,  41,  30],
                                        [  0,  50,  89],
                                        [107, 142,  35],
                                        [ 70,  70,  70],
                                        [102, 102, 156],
                                        [254, 228,  12],
                                        [254, 148,  12],
                                        [190, 153, 153],
                                        [153, 153, 153],
                                        [255,  22,  96],
                                        [102,  51,   0],
                                        [  9, 143, 150],
                                        [119,  11,  32],
                                        [ 51,  51,   0],
                                        [190, 250, 190],
                                        [112, 150, 146],
                                        [  2, 135, 115],
                                        [255,   0,   0]], dtype=np.uint8)

    # Convert semantic map to uint8 if it's not already
    if semantic_map.dtype != np.uint8:
        # If your semantic map has values > 255, you need to handle that
        if np.max(semantic_map) > 255:
            # Option 1: Clip values to 255
            semantic_map_uint8 = np.clip(semantic_map, 0, 255).astype(np.uint8)
        else:
            semantic_map_uint8 = semantic_map.astype(np.uint8)
    else:
        semantic_map_uint8 = semantic_map
    
    # Use the semantic map as indices to get colors
    rgb_map = palette[semantic_map_uint8]
    
    return rgb_map

if __name__ == "__main__":
    # load OneFormer fine-tuned on ADE20k for universal segmentation

    url = (
        "https://huggingface.co/datasets/hf-internal-testing/fixtures_ade20k/resolve/main/ADE_val_00000001.jpg"
    )
    image = Image.open(requests.get(url, stream=True).raw)

    # Loading a single model for all three tasks
    processor = OneFormerProcessor.from_pretrained("shi-labs/oneformer_coco_swin_large")
    model = load_oneformer(torch.device("cuda"))

    # Semantic Segmentation
    semantic_inputs = processor(images=image, task_inputs=["semantic"], return_tensors="pt")
    outputs = model(**semantic_inputs)
    # pass through image_processor for postprocessing
    predicted_semantic_map = processor.post_process_semantic_segmentation(outputs, target_sizes=[image.size[::-1]])[0]
    print(predicted_semantic_map.shape)
