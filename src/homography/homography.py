import numpy as np
import cv2
from enum import Enum


class DetectorType(Enum):
    SIFT = 1
    SURF = 2
    ORB = 3


class MatcherType(Enum):
    BF = 1
    FLANN = 2


def load_images(path1: str, path2: str):
    """Returns the images for the given paths"""
    img1 = cv2.imread(path1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(path2, cv2.IMREAD_GRAYSCALE)
    return img1, img2


def get_Detector(type: DetectorType):
    """Returns the detector for the given type"""
    if type == DetectorType.SIFT:
        return cv2.SIFT_create()
    elif type == DetectorType.SURF:
        return cv2.SURF_create()
    elif type == DetectorType.ORB:
        return cv2.ORB_create()
    else:
        raise Exception("Invalid detector type")


def get_Matcher(type: MatcherType, dtype: DetectorType, trees=5):
    """Returns the matcher for the given type"""
    if type == MatcherType.BF:
        if dtype == DetectorType.SIFT or dtype == DetectorType.SURF:
            return cv2.BFMatcher(cv2.NORM_L2)
        elif dtype == DetectorType.ORB:
            return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    elif type == MatcherType.FLANN:
        if dtype == DetectorType.SIFT or dtype == DetectorType.SURF:
            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=trees)
            search_params = dict()
            return cv2.FlannBasedMatcher(index_params, search_params)
        elif dtype == DetectorType.ORB:
            FLANN_INDEX_LSH = 6
            index_params = dict(
                algorithm=FLANN_INDEX_LSH,
                table_number=6,
                key_size=12,
                multi_probe_level=2,
            )
            search_params = dict()
            return cv2.FlannBasedMatcher(index_params, search_params)

    else:
        raise Exception("Invalid matcher type")


def get_KeyPoints_Descriptors(detector: DetectorType, img):
    """Returns the keypoints and descriptors for the given image"""
    return detector.detectAndCompute(img, None)


def get_Matches(matcher, des1, des2, m_type, ratio=0.75):
    """Returns the matches for the given descriptors"""
    if m_type == MatcherType.BF:
        return matcher.match(des1, des2)
    matches = matcher.knnMatch(des1, des2, k=2)
    # Apply ratio test
    res = [m for m, n in matches if m.distance < ratio * n.distance]
    return res


def get_Homography(kp1, kp2, matches, min_matches=50):
    """Returns the homography matrix and mask for the given keypoints and matches"""
    # Check if there are enough matches to compute homography
    if len(matches) < min_matches:
        print("Not enough matches")
        return None, None

    # Extract the coordinates of the matched keypoints
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Compute the homography matrix using RANSAC or LEAST_MEDIAN
    return cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=5.0)


def setup(img1, img2, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF):
    """Sets up the homography algorithm"""
    detector = get_Detector(detector_type)
    matcher = get_Matcher(matcher_type, detector_type)
    kp1, des1 = get_KeyPoints_Descriptors(detector, img1)
    kp2, des2 = get_KeyPoints_Descriptors(detector, img2)
    matches = get_Matches(matcher, des1, des2, matcher_type)
    homography, mask = get_Homography(kp1, kp2, matches)
    return img1, img2, kp1, kp2, matches, homography, mask


def get_wraped_image(
    img1, img2, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF
):
    """warps the second image to the first image"""
    # Set up the images and compute the homography
    if len(img1.shape) == 3:
        img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    img1, img2, _, _, _, homography, _ = setup(img1, img2, detector_type, matcher_type)
    h, w = img1.shape
    # Define points for perspective transformation
    pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    # Apply perspective transformation to the points
    dst = cv2.perspectiveTransform(pts, homography)
    # Compute the perspective transformation matrix
    M = cv2.getPerspectiveTransform(dst, pts)
    # Warp the second image to the first image
    warped_img2 = cv2.warpPerspective(img2, M, (w, h))
    return img1, img2, warped_img2


def get_panaroma(images, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF):
    """Returns the panaroma image for the given images"""
    if len(images) == 1:
        return images[0]
    if len(images) == 2:
        return get_wraped_image(images[0], images[1], detector_type, matcher_type)
    return get_wraped_image(
        images[0], get_panaroma(images[1:], detector_type, matcher_type)
    )
