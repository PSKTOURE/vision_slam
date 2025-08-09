import numpy as np
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares
import g2o
import cv2

class PySBA:
    """Python class for Simple Bundle Adjustment"""

    def __init__(self, cameraArray, points3D, points2D, cameraIndices, point2DIndices):
        """Intializes all the class attributes and instance variables.
            Write the specifications for each variable:

            cameraArray with shape (n_cameras, 9) contains initial estimates of parameters for all cameras.
                    First 3 components in each row form a rotation vector,
                    next 3 components form a translation vector,
                    then a focal distance and two distortion parameters.

            points_3d with shape (n_points, 3)
                    contains initial estimates of point coordinates in the world frame.

            camera_ind with shape (n_observations,)
                    contains indices of cameras (from 0 to n_cameras - 1) involved in each observation.

            point_ind with shape (n_observations,)
                    contatins indices of points (from 0 to n_points - 1) involved in each observation.

            points_2d with shape (n_observations, 2)
                    contains measured 2-D coordinates of points projected on images in each observations.
        """
        self.cameraArray = cameraArray
        self.points3D = points3D
        self.points2D = points2D

        self.cameraIndices = cameraIndices
        self.point2DIndices = point2DIndices


    def rotate(self, points, rot_vecs):
        """Rotate points by given rotation vectors.

        Rodrigues' rotation formula is used.
        """
        theta = np.linalg.norm(rot_vecs, axis=1)[:, np.newaxis]
        with np.errstate(invalid='ignore'):
            v = rot_vecs / theta
            v = np.nan_to_num(v)
        dot = np.sum(points * v, axis=1)[:, np.newaxis]
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)

        return cos_theta * points + sin_theta * np.cross(v, points) + dot * (1 - cos_theta) * v


    def project(self, points, cameraArray):
        """Convert 3-D points to 2-D by projecting onto images."""
        points_proj = self.rotate(points, cameraArray[:, :3])
        points_proj += cameraArray[:, 3:6]
        points_proj = -points_proj[:, :2] / points_proj[:, 2, np.newaxis]
        f = cameraArray[:, 6]
        k1 = cameraArray[:, 7]
        k2 = cameraArray[:, 8]
        n = np.sum(points_proj ** 2, axis=1)
        r = 1 + k1 * n + k2 * n ** 2
        points_proj *= (r * f)[:, np.newaxis]
        return points_proj


    def fun(self, params, n_cameras, n_points, camera_indices, point_indices, points_2d):
        """Compute residuals.

        `params` contains camera parameters and 3-D coordinates.
        """
        camera_params = params[:n_cameras * 9].reshape((n_cameras, 9))
        points_3d = params[n_cameras * 9:].reshape((n_points, 3))
        points_proj = self.project(points_3d[point_indices], camera_params[camera_indices])
        return (points_proj - points_2d).ravel()

    def bundle_adjustment_sparsity(self, numCameras, numPoints, cameraIndices, pointIndices):
        m = cameraIndices.size * 2
        n = numCameras * 9 + numPoints * 3
        A = lil_matrix((m, n), dtype=int)

        i = np.arange(cameraIndices.size)
        for s in range(9):
            A[2 * i, cameraIndices * 9 + s] = 1
            A[2 * i + 1, cameraIndices * 9 + s] = 1

        for s in range(3):
            A[2 * i, numCameras * 9 + pointIndices * 3 + s] = 1
            A[2 * i + 1, numCameras * 9 + pointIndices * 3 + s] = 1

        return A


    def optimizedParams(self, params, n_cameras, n_points):
        """
        Retrieve camera parameters and 3-D coordinates.
        """
        camera_params = params[:n_cameras * 9].reshape((n_cameras, 9))
        points_3d = params[n_cameras * 9:].reshape((n_points, 3))

        return camera_params, points_3d


    def bundleAdjust(self):
        """ Returns the bundle adjusted parameters, in this case the optimized
         rotation and translation vectors. """
        numCameras = self.cameraArray.shape[0]
        numPoints = self.points3D.shape[0]

        x0 = np.hstack((self.cameraArray.ravel(), self.points3D.ravel()))
        f0 = self.fun(x0, numCameras, numPoints, self.cameraIndices, self.point2DIndices, self.points2D)

        A = self.bundle_adjustment_sparsity(numCameras, numPoints, self.cameraIndices, self.point2DIndices)

        res = least_squares(self.fun, x0, jac_sparsity=A, verbose=2, x_scale='jac', ftol=1e-4, method='dogbox',
                            args=(numCameras, numPoints, self.cameraIndices, self.point2DIndices, self.points2D))

        params = self.optimizedParams(res.x, numCameras, numPoints)

        return params

    def bundleAdjust_g2o(self):
        # Create a g2o optimization problem
        optimizer = g2o.SparseOptimizer()
        solver = g2o.BlockSolverSE3(g2o.LinearSolverEigenSE3())
        solver = g2o.OptimizationAlgorithmLevenberg(solver)
        optimizer.set_algorithm(solver)

        # Add camera parameters to the optimization problem
        for i in range(self.cameraArray.shape[0]):
            rotation_matrix = cv2.Rodrigues(self.cameraArray[i, :3])[0]
            translation_vector = self.cameraArray[i, 3:6]

            # Create SE3Quat with rotation matrix and translation vector
            pose = g2o.SE3Quat(rotation_matrix, translation_vector)

            # Create CameraParameters
            fx = self.cameraArray[i, 0]
            cx = self.cameraArray[i, 2]
            cy = self.cameraArray[i, 3]
            principal_point = np.array([cx, cy], dtype=np.float64).reshape((2, 1))
            baseline = 0.0
            cam = g2o.CameraParameters(fx, principal_point, baseline)
            cam.set_id(i * 9)  # Set unique ID for each camera parameter
            optimizer.add_parameter(cam)

            v_se3 = g2o.VertexSE3Expmap()
            v_se3.set_id(i)
            v_se3.set_estimate(pose)
            v_se3.set_fixed(i == 0)  # Fix the first camera pose
            optimizer.add_vertex(v_se3)
            # Add 3D points to the optimization problem
            for i in range(self.points3D.shape[0]):
                point = g2o.VertexPointXYZ()
                point.set_id(i + self.cameraArray.shape[0] * 9)  # Set unique ID for each 3D point
                point.set_estimate(self.points3D[i])
                optimizer.add_vertex(point)

            v_p = None

            for j in range(len(self.cameraIndices)):
                i = self.point2DIndices[j]
                if i < self.points3D.shape[0]:
                    v_p = optimizer.vertex(i + self.cameraArray.shape[0] * 9)  # Use the correct vertex for 3D point

                edge = g2o.EdgeProjectP2MC()
                edge.set_vertex(0, v_p)  # Use the correct vertex
                edge.set_vertex(1, optimizer.vertex(self.cameraIndices[j]))
                edge.set_measurement(self.points2D[j])
                edge.set_information(np.eye(2)) # Set the information matrix to identity
                optimizer.add_edge(edge)

        # Perform optimization
        optimizer.initialize_optimization()
        optimizer.optimize(10)  # You can adjust the number of iterations

        # Retrieve optimized parameters
        points_3D_optimized = []
        camera_optimized = []

        for i in range(self.cameraArray.shape[0]):
            v_se3 = optimizer.vertex(i)
            if v_se3 is not None:  # Check if the vertex exists
                pose_optimized = v_se3.estimate()

                # Ensure rotation and translation have the correct dimensions
                rotation_optimized = np.asarray(pose_optimized.rotation())
                translation_optimized = np.asarray(pose_optimized.translation())

                # Concatenate rotation and translation
                pose_combined = np.concatenate([rotation_optimized.flatten(), translation_optimized.flatten()])
                camera_optimized.append(pose_combined)

        for i in range(self.points3D.shape[0]):
            v_p = optimizer.vertex(i + self.cameraArray.shape[0])
            if v_p is not None:  # Check if the vertex exists
                point_optimized = v_p.estimate()
                point_optimized = np.asarray(point_optimized)
                points_3D_optimized.append(point_optimized)

        points_3D_optimized = np.array(points_3D_optimized)
        return camera_optimized, points_3D_optimized
