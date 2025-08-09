import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from mayavi import mlab
from test.pySBA import PySBA


# Load images
path = "../images/templeRing"
files = os.listdir(path)
images = [cv2.imread(path + "/" + f) for f in files if f.endswith(".png")]
print("Done loading images")

# Initialize SIFT detector
sift = cv2.SIFT_create()

# Compute keypoints and descriptors for all images
keypoints = []
descriptors = []
for image in images:
    kp, des = sift.detectAndCompute(image, None)
    keypoints.append(kp)
    descriptors.append(des)
print("Done computing keypoints and descriptors")

# Match features between pairs of images
bf = cv2.BFMatcher()
matches = []
for i in range(len(images) - 1):
    matches.append(bf.knnMatch(descriptors[i], descriptors[i+1], k=2))

# Apply ratio test to select good matches
good = []
for m in matches:
    good.append([g for g,n in m if g.distance < 0.7*n.distance])
print("Done matching features")
# Compute fundamental matrices for each pair of images
fundamental_matrices = []
K = K = np.matrix('1520.40 0.00 302.32; 0.00 1525.90 246.87; 0.00 0.00 1.00')  # Intrinsic matrix
# Compute essential matrices with RANSAC
essential_matrices = []
masks = []
p1 = []
p2 = []
for i in range(len(good)):
    pts1 = np.float32([ keypoints[i][m.queryIdx].pt for m in good[i] ]).reshape(-1,1,2)
    pts2 = np.float32([ keypoints[i+1][m.trainIdx].pt for m in good[i] ]).reshape(-1,1,2)
    if pts1.shape[0] < 8 or pts2.shape[0] < 8:
        continue

    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    essential_matrices.append(E)
    # We select only inlier points
    pts1 = pts1[mask.ravel()==1]
    pts2 = pts2[mask.ravel()==1]
    masks.append(mask)
    p1.append(pts1)
    p2.append(pts2)

# Decompose essential matrix to get R and t with RANSAC
poses = []
for E, pts1, pts2, mask in zip(essential_matrices, p1, p2, masks):
    _, R, t, _ = cv2.recoverPose(E, pts1, pts2, K, mask)
    poses.append((R, t))
print("Done computing poses")
# Triangulate points
points_3d = []
points_3d_2 = []
for i in range(len(poses) - 1):
    P1 = np.hstack((np.eye(3), np.zeros((3, 1))))
    P2 = np.hstack((poses[i][0], poses[i][1]))
    points = cv2.triangulatePoints(P1, P2, p1[i], p2[i])
    points /= points[3]
    points_3d.append(points[:3])
    points_3d_2.extend(points[:3].T.tolist())
print("Done triangulating points")


# Reshape 3D points to a 1D array for optimization
print("Starting bundle adjustment")
# Extract camera parameters and 3D points from the existing code
camera_parameters = []
points_3d_2 = np.array(points_3d_2).reshape(-1, 3)
# Assuming poses contain (R, t) pairs
for R, t in poses:
    # Extract rotation vector
    rot_vec, _ = cv2.Rodrigues(R)

    # Combine rotation vector, translation vector, and intrinsic parameters
    camera_params = np.concatenate((rot_vec.flatten(), t.flatten(), np.array([1520.40, 1525.90, 1.00])))
    camera_parameters.append(camera_params)

# Assuming points_3d contains triangulated 3D points
# for points in points_3d:
#     points_3d_list = points[:3].T.tolist()
#     print(len(points_3d_list))
#     points_3d_2.append(points_3d_list)

# Convert lists to numpy arrays
camera_parameters = np.array(camera_parameters)
points_3d_2 = np.array(points_3d_2)

# Extract 2D observations and corresponding indices
points_2d = []
camera_indices = []
point_indices = []
for i in range(len(good)):
    camera_index = i  # You might need to adjust this based on your camera indexing
    for j, m in enumerate(good[i]):
        # Check if the index is within the bounds of p1[i]
        if i < len(p1) and m.queryIdx < len(p1[i]):
            point_index = m.queryIdx
            points_2d.append(p1[i][point_index].flatten())
            camera_indices.append(camera_index)
            point_indices.append(point_index)


points_2d = np.array(points_2d)
camera_indices = np.array(camera_indices)
point_indices = np.array(point_indices)
print("Camera params ",camera_parameters.shape)
print("3D points ",points_3d_2.shape)
print("2D points ",points_2d.shape)
print("Camera indices ",camera_indices.shape)
print("Point indices ",point_indices.shape)


# Create an instance of PySBA
sba_instance = PySBA(camera_parameters, points_3d_2, points_2d, camera_indices, point_indices)

# Perform bundle adjustment
optimized_params = sba_instance.bundleAdjust_g2o()

# Retrieve the optimized camera parameters and 3D points
optimized_camera_params, optimized_points_3d = optimized_params
print(len(optimized_points_3d))
# Plot the optimized 3D points
fig = mlab.figure()
# Save figure
mlab.points3d(optimized_points_3d[:, 0], optimized_points_3d[:, 1], optimized_points_3d[:, 2])
mlab.savefig("optimized_points_1.png")
mlab.show()
