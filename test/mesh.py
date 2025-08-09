import open3d as o3d
import numpy as np
import pickle


# Load 3D points
with open('sfm_dir/points3D.pkl', 'rb') as f:
    x, y, z = pickle.load(f)[:3]

# Create a point cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(np.vstack((x, y, z)).T)
#pcd = pcd.voxel_down_sample(voxel_size=0.05)
# Outlier removal
pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=0.8)
#o3d.visualization.draw_geometries([pcd])

#exit()
# Estimate normals
pcd.estimate_normals()

# Consistent normal orientation
pcd.orient_normals_towards_camera_location(pcd.get_center())

# Flip the normals to make them point outward
pcd.normals = o3d.utility.Vector3dVector(-np.asarray(pcd.normals))

# Perform surface reconstruction using Poisson reconstruction
mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=12)
mesh = mesh.filter_smooth_simple(number_of_iterations=1)

# Compute vertex normals and triangle normals
mesh.compute_vertex_normals()
mesh.compute_triangle_normals()

# convert mesh to mayavi format
vertices = np.asarray(mesh.vertices)

# Normalize the y-coordinates to the range [0, 1]
y_coordinates = vertices[:, 1]
y_min, y_max = y_coordinates.min(), y_coordinates.max()
normalized_y_coordinates = (y_coordinates - y_min) / (y_max - y_min)

# Create a color gradient from blue to red
colors = np.zeros_like(vertices)
colors[:, 0] = normalized_y_coordinates  # Red channel
colors[:, 2] = 1 - normalized_y_coordinates  # Blue channel

# Apply the colors to the mesh
mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

# Save the mesh
o3d.io.write_triangle_mesh("bin/mesh_temple.obj", mesh)

# visualize the mesh
o3d.visualization.draw_geometries([mesh])