from collections import deque
import numpy as np
from src.homography.homography import *
from src.utils.calibration import Calibration

class FrameProcessor:
    """Class for processing frames and computing homography."""
    def __init__(self, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF):
        self.reference_image = None
        self.transformed_frame = None
        self.camera = Calibration()
        self.stream = deque(maxlen=10)
        self.kp1 = None
        self.des1 = None
        self.detector = get_Detector(detector_type)
        self.matcher = get_Matcher(matcher_type, detector_type)
        self.detector_type = detector_type
        self.matcher_type = matcher_type

    def get_matches(self, frame):
        """returns the keypoints and matches between the reference image and the frame"""
        if self.reference_image is None:
            return frame, None, None, None, None

        if len(self.reference_image.shape) == 3:
            self.reference_image = cv2.cvtColor(self.reference_image, cv2.COLOR_BGR2GRAY)

        if self.kp1 is None:
            self.kp1, self.des1 = get_KeyPoints_Descriptors(self.detector, self.reference_image)
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        kp2, des2 = get_KeyPoints_Descriptors(self.detector, frame)
        matches = get_Matches(self.matcher, self.des1, des2, self.matcher_type)
        return kp2, matches

    def get_homography(self, frame):
        """returns the homography between the reference image and the frame"""
        kp2, matches = self.get_matches(frame)
        homography, mask = get_Homography(self.kp1, kp2, matches)
        return frame, kp2, matches, homography, mask


    def get_wraped_image(self, frame):
        """warps the second image to the first image"""
        # Set up the images and compute the homography
        frame, _, _, homography, _ = self.get_homography(frame)
        if homography is None:
            return frame, frame if self.reference_image is None else self.reference_image
        # Get the dimensions of the reference image
        h, w = self.reference_image.shape
        # Define points for perspective transformation
        pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
        # Apply perspective transformation to the points
        dst = cv2.perspectiveTransform(pts, homography)
        # Compute the perspective transformation matrix
        M = cv2.getPerspectiveTransform(dst, pts)
        # Warp the second image to the first image
        warped_img2 = cv2.warpPerspective(frame, M, (w, h))
        return frame, warped_img2

    def process_frame(self, frame):
        """Processes the frame and returns the transformed frame"""
        if frame is None:
            # return random numpy array 2D
            return np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        _, wraped = self.get_wraped_image(frame)
        self.stream.append(wraped)
        return np.mean(self.stream, axis=0).astype(np.uint8)


