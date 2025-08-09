import os
import cv2
from src.homography.homography import DetectorType, MatcherType
from src.homography.FramePocessor import FrameProcessor

frame_processor = FrameProcessor()


def wrap_stream(image_path: str, url: str, detector=DetectorType.ORB, matcher=MatcherType.BF, is_color=False):
    """
    This function wraps a stream with an image using a specified detector and matcher.

    :param image_path: The path to the image file.
    :param url: url of camera feed.
    :param detector: The detector type to use.
    :param matcher: The matcher type to use.
    :param is_color: A flag indicating whether the output should be in color.
    :raises Exception: If an error occurs while reading the video.
    """

    try:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE if not is_color else cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"No file found at {image_path}")

        video_capture = cv2.VideoCapture(url)
        if not video_capture.isOpened():
            raise FileNotFoundError(f"No file found at {url}")
        frame_processor.reference_image = image
        while True:
            ret, frame = video_capture.read()
            if not is_color:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if not ret:
                raise Exception("Error reading video")
            _, wrapped = frame_processor.get_wraped_image(frame)
            cv2.imshow("frame", wrapped)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Done processing video")
                break
    finally:
        video_capture.release()
        cv2.destroyAllWindows()