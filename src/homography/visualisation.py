from homography.homography import *
import matplotlib.pyplot as plt


def add_polylines(img1, img2, kp1, kp2, matches, homography, mask):
    """Adds polylines to the given images"""
    # Get the dimensions of the first image
    h, w = img1.shape
    # Define points for perspective transformation
    pts = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)
    # Apply perspective transformation to the points
    dst = cv2.perspectiveTransform(pts, homography)
    # Draw polylines on the second image
    img2 = cv2.polylines(img2, [np.int32(dst)], True, 255, 3, cv2.LINE_AA)
    # Define parameters for drawing matches
    draw_params = dict(matchColor=(0, 255, 0), singlePointColor=None, matchesMask=mask, flags=2)
    # Draw matches on the images and return the result
    return cv2.drawMatches(img1, kp1, img2, kp2, matches, None, **draw_params)


def draw_matches(img1, img2, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF):
    """Draws the matches between the two images"""
    img1, img2, kp1, kp2, matches, homography, mask = setup(img1, img2, detector_type, matcher_type)
    mask = mask.ravel().tolist()
    return add_polylines(img1, img2, kp1, kp2, matches, homography, mask)


def show_matches(img1, img2, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF):
    """Shows the matches between the two images"""
    res = draw_matches(img1, img2, detector_type, matcher_type)
    plt.imshow(res, cmap="gray"), plt.title("Matches")
    plt.show()


def show_wraped_image(path1, path2, detector_type=DetectorType.ORB, matcher_type=MatcherType.BF):
    """Shows the warped image alongside the first image"""
    img1, img2 = load_images(path1, path2)
    img1, img2, wraped = get_wraped_image(img1, img2, detector_type, matcher_type)
    plt.figure(figsize=(18, 6))
    plt.subplot(1, 3, 1), plt.imshow(img1, cmap="gray"), plt.title("Image 1")
    plt.subplot(1, 3, 2), plt.imshow(img2, cmap="gray"), plt.title("Image 2")
    plt.subplot(1, 3, 3), plt.imshow(wraped, cmap="gray"), plt.title("Wraped Image")
    plt.show()
