import os
import cv2
import numpy as np
from src.homography.homography import DetectorType, MatcherType
from src.homography.FramePocessor import FrameProcessor
from skimage.util import random_noise

frame_processor = FrameProcessor()

def wrap_video(image_path: str, video_path: str, is_color=False, add_noise=False):
    """
    This function wraps a video with an image using a specified detector and matcher.

    :param image_path: The path to the image file.
    :param video_path: The path to the video file.
    :param detector: The detector type to use.
    :param matcher: The matcher type to use.
    :param is_color: A flag indicating whether the output should be in color.
    :raises Exception: If an error occurs while reading the video.
    """
    # check if output_test.avi exists then deletes it
    if os.path.exists("../videos/output_test.avi"):
        os.remove("../videos/output_test.avi")

    try:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE if not is_color else cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"No file found at {image_path}")

        video_capture = cv2.VideoCapture(video_path)
        if not video_capture.isOpened():
            raise FileNotFoundError(f"No file found at {video_path}")

        # Define the codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        video_writer = cv2.VideoWriter(
            "../videos/output_test.avi", fourcc, 20.0, (image.shape[1], image.shape[0]), isColor=is_color
        )
        frame_processor.reference_image = image
        while video_capture.isOpened():
            ret, frame = video_capture.read()
            if not ret:
                raise Exception("Error reading video")
            if not is_color:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if add_noise:
                frame = frame / 255.0
                frame = random_noise(frame, mode="s&p", amount=0.05)
                frame = (255 * frame).astype(np.uint8)

            wrapped = frame_processor.process_frame(frame)
            video_writer.write(wrapped)
            frame = cv2.resize(frame, (800, 700))
            cv2.imshow("Original frame", frame)
            cv2.imshow(" wrapped frame", wrapped)
            if (video_capture.get(cv2.CAP_PROP_POS_FRAMES) == video_capture.get(cv2.CAP_PROP_FRAME_COUNT) or
                cv2.waitKey(1) & 0xFF == ord("q")):
                print("Done processing video")
                break
    finally:
        video_capture.release()
        video_writer.release()
        cv2.destroyAllWindows()
