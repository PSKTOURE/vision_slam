import pycolmap
import os
import numpy as np
import open3d as o3d
import argparse
from src.utils import get_abs_path


class ColMap:
    def __init__(
        self,
        workspace_path="bin/sfm_dir",
        image_path="images/templeRing",
        database="database.db",
        reconstruction_dir="sparse",
        file_name="bin/points3D.ply",
    ):
        self.workspace_path = get_abs_path(workspace_path)
        self.image_path = get_abs_path(image_path)
        self.file_name = get_abs_path(file_name)
        # Initialize workspace
        # remove colmap database
        if os.path.exists(os.path.join(self.workspace_path, database)):
            print("remove database")
            os.remove(os.path.join(self.workspace_path, database))
        self.database = os.path.join(self.workspace_path, database)
        self.reconstruction_dir = os.path.join(self.workspace_path, reconstruction_dir)

    def reconstruct(self):
        """3D reconstruction using colmap

        Returns:
            tuple: 3D points coordinates and colors
        """
        os.makedirs(self.workspace_path, exist_ok=True)
        os.makedirs(self.reconstruction_dir, exist_ok=True)
        # Features extraction
        pycolmap.extract_features(
            database_path=self.database, image_path=self.image_path
        )

        # Match features
        pycolmap.match_exhaustive(
            database_path=self.database,
            sift_options={
                "cross_check": True,
                "max_ratio": 0.8,
            },
        )
        # Perform reconstruction
        maps = pycolmap.incremental_mapping(
            self.database, self.image_path, self.workspace_path
        )
        maps[0].write(self.reconstruction_dir)
        # Load 3D points
        reconstruction = pycolmap.Reconstruction(self.reconstruction_dir)
        points3D = []
        for point3D_id, point3D in reconstruction.points3D.items():
            points3D.append(point3D)
        # Extract 3D points
        x = [point.xyz[0] for point in points3D]
        y = [point.xyz[1] for point in points3D]
        z = [point.xyz[2] for point in points3D]
        r = [point.color[0] for point in points3D]
        g = [point.color[1] for point in points3D]
        b = [point.color[2] for point in points3D]
        xyz = np.dstack([x, y, z]).reshape(-1, 3)
        colors = np.dstack([r, g, b]).reshape(-1, 3)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
        # save 3D points
        o3d.io.write_point_cloud(self.file_name, pcd)
        return pcd


def main():
    parser = argparse.ArgumentParser(description="3D reconstruction using colmap")
    parser.add_argument(
        "--workspace_path",
        type=str,
        default="bin/sfm_dir",
        help="Path to the workspace where the database will be saved",
    )
    parser.add_argument(
        "--image_path",
        type=str,
        default="images/templeRing",
        help="Path to the images",
    )
    parser.add_argument(
        "--database",
        type=str,
        default="database.db",
        help="Name of the database",
    )
    parser.add_argument(
        "--reconstruction_dir",
        type=str,
        default="sparse",
        help="Name of the reconstruction directory",
    )
    parser.add_argument(
        "--file_name",
        type=str,
        default="bin/points3D.ply",
        help="Name of the file to save the 3D points",
    )
    args = parser.parse_args()
    colmap = ColMap(
        args.workspace_path,
        args.image_path,
        args.database,
        args.reconstruction_dir,
        args.file_name,
    )
    pcd = colmap.reconstruct()
    o3d.visualization.draw_geometries([pcd])


if __name__ == "__main__":
    main()
