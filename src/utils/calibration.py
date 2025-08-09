import cv2
from matplotlib import pyplot as plt
import numpy as np
import os

class Calibration:
    def __init__(self, path="../images", chessboard_size=(8, 6)):
        self.path = path
        self.chessboard_size = chessboard_size
        self.images = []
        self.ret = None
        self.mtx = None
        self.dist = None
        self.rvecs = None
        self.tvecs = None
        self.load_images()
        
    def save_images_from_capture(self):
        # Save images from camera capture
        cap = cv2.VideoCapture(0)
        i = 0
        while True:
            ret, frame = cap.read()
            if ret:
                cv2.imshow("frame", frame)
                key = cv2.waitKey(1)
                if key == ord("q"):
                    break
                elif key == ord("s"):
                    cv2.imwrite(self.path + "/img" + str(i) + ".jpg", frame)
                    i += 1
        cap.release()
        cv2.destroyAllWindows()
        

    def load_images(self):
        # Load images from direectory in self.path
        # List all files in directory
        files = os.listdir(self.path)
        # Filter out all non image files
        files = [file for file in files if file.endswith(".jpg") or file.endswith(".png")]
        # Sort files by name
        files.sort()
        # Load images
        for file in files:
            self.images.append(cv2.imread(self.path + "/" + file))

    def calibrate(self):
        # Find the chessboard corners
        # Prepare object points
        objp = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0:self.chessboard_size[0], 0:self.chessboard_size[1]].T.reshape(-1, 2)
        # Arrays to store object points and image points from all the images
        objpoints = []
        imgpoints = []
        gray = None
        # Go through all images
        for img in self.images:
            # Convert image to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Find the chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
            # If found, add object points, image points
            if ret:
                print("Found corners")
                objpoints.append(objp)
                imgpoints.append(corners)
        # Calibrate camera
        self.ret, self.mtx, self.dist, self.rvecs, self.tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    def undistort(self, img):
        # Undistort the image
        return cv2.undistort(img, self.mtx, self.dist, None, self.mtx)

    def save(self, path = "../cam_calib/cam.npz"):
        # Save the calibration
        np.savez(path, ret=self.ret, mtx=self.mtx, dist=self.dist, rvecs=self.rvecs, tvecs=self.tvecs)

    def load(self, path = "../cam_calib/cam.npz"):
        # Load the calibration
        npzfile = np.load(path)
        self.ret = npzfile["ret"]
        self.mtx = npzfile["mtx"]
        self.dist = npzfile["dist"]
        self.rvecs = npzfile["rvecs"]
        self.tvecs = npzfile["tvecs"]
        
if __name__ == "__main__":
    calib = Calibration("../images/cam_calib/phone")
    calib.load("../cam_calib/cam_phone.npz")
    print(calib.mtx)