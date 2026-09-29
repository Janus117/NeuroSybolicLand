from marker_detection.detectors.marker_general_detector import MarkerGeneralDetector
from marker_detection.result import PixelResult
import cv2
from cv2 import aruco
import numpy as np

cv2_minor_version = int(cv2.__version__.split('.')[1])


class OpenCVGeneralDetector(MarkerGeneralDetector):
    def __init__(self, name='opencv_detector', marker_dict=aruco.DICT_5X5_50, target_marker_id=0):

        self.name = name
        self.target_marker_id = target_marker_id
        self.type = 'fiducial'
        self.encoding = 'mono8'

        self.dictionary = aruco.getPredefinedDictionary(marker_dict)

        if cv2_minor_version < 7:
            self.parameters = aruco.DetectorParameters_create()
        else:
            self.parameters = aruco.DetectorParameters()
            self.detector = aruco.ArucoDetector(self.dictionary, self.parameters)

    def detect(self, image:np.ndarray) -> PixelResult:  
        """This will be called along with the image to process, and the camera parameters for that image
        The 'debug' flag will specify if a debug image should be provided on return
        """

        image_debug = None
        
        if cv2_minor_version < 7:
            corners, ids, rejected = aruco.detectMarkers(image, self.dictionary, parameters=self.parameters)
        else:
            corners, ids, rejected = self.detector.detectMarkers(image)
        # print(corners, ids)
        pixel_result = PixelResult()
        detected = False
        if corners:
            for i in range(len(corners)):
                corner = corners[i][0]
                marker_id = ids[i][0]
                print('marker_id: ', marker_id)
                if marker_id == self.target_marker_id:

                    print('detected marker corners: ', corner)
                    confidence = 1
                    min_x = min([point[0] for point in corner])
                    max_x = max([point[0] for point in corner])
                    min_y = min([point[1] for point in corner])
                    max_y = max([point[1] for point in corner])
                    print('min_x: ', min_x, max_x, min_y, max_y)
                    pixel_result = PixelResult(marker_id, confidence, min_x, min_y,
                                        max_x, max_y)
                    detected = True
                    break
            
        return pixel_result
