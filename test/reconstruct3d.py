import open3d as o3d
import subprocess
import numpy as np

# Set the dataset path
#DATASET_PATH = r"C:\Users\RCR\Documents\MASTER\Master1\Project_M1\images\templeRing"
DATASET_PATH = r"C:\Users\RCR\Documents\desolation_4"

# Define the commands
# commands = [
#     f'colmap feature_extractor --database_path "{DATASET_PATH}\\database.db" --image_path "{DATASET_PATH}"',
#     f'colmap exhaustive_matcher --database_path "{DATASET_PATH}\\database.db"',
#     f'mkdir "{DATASET_PATH}\\sparse"',
#     f'colmap mapper --database_path "{DATASET_PATH}\\database.db" --image_path "{DATASET_PATH}" --output_path "{DATASET_PATH}\\sparse"',
#     f'mkdir "{DATASET_PATH}\\dense"',
#     f'colmap image_undistorter --image_path "{DATASET_PATH}" --input_path "{DATASET_PATH}\\sparse\\0" --output_path "{DATASET_PATH}\\dense" --output_type COLMAP --max_image_size 2000',
#     f'colmap patch_match_stereo --workspace_path "{DATASET_PATH}\\dense" --workspace_format COLMAP --PatchMatchStereo.geom_consistency true',
#     f'colmap stereo_fusion --workspace_path "{DATASET_PATH}\\dense" --workspace_format COLMAP --input_type geometric --output_path "{DATASET_PATH}\\dense\\fused.ply"',
#     f'colmap poisson_mesher --input_path "{DATASET_PATH}\\dense\\fused.ply" --output_path "{DATASET_PATH}\\dense\\meshed-poisson.ply"',
#     #f'colmap delaunay_mesher --input_path "{DATASET_PATH}\\dense" --output_path "{DATASET_PATH}\\dense\\meshed-delaunay.ply"',
# ]

# # Execute the commands
# for command in commands:
#     subprocess.run(command, shell=True)

# # Load the mesh
# mesh = o3d.io.read_triangle_mesh(f"{DATASET_PATH}/dense/meshed-poisson.ply")
# Red points cloud
#pcd = o3d.io.read_point_cloud("sfm_dir/meshed-poisson.ply")
mesh = o3d.io.read_triangle_mesh("sfm_dir/meshed-poisson.ply")
o3d.io.write_triangle_mesh("bin/mesh_hall.obj", mesh)
# pcd.estimate_normals()
# pcd.orient_normals_towards_camera_location(pcd.get_center())

# # Flip the normals to make them point outward
# pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))
# # create a mesh from the point cloud
# mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10, width=0, scale=1.1, linear_fit=True)

# Visualize the mesh
# o3d.visualization.draw_geometries([mesh])
  
# Visualize the mesh
o3d.visualization.draw_geometries([mesh])
#colmap model_converter --input_type binary --output_type ply --input_path "C:\Users\RCR\Documents\desolation680\dense\0\sparse\points3D.bin" --output_path "C:\Users\RCR\Documents\desolation680\dense\0\sparse\points3D.ply"
