import sys

sys.path.append("../lib/Depth-Anything/")
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import open3d as o3d
import numpy as np
import torch
from skimage.color import rgb2gray
from torchvision.transforms import Compose
from depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize
from depth_anything.dpt import DepthAnything
from src.utils import get_abs_path
import argparse


class Depth:
    def __init__(self, encoder="vits", dh=480, dw=640):
        self.encoder = encoder
        self.dh = dh
        self.dw = dw
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.depth_anything = DepthAnything.from_pretrained(
            "LiheYoung/depth_anything_{}14".format(encoder)
        ).to(self.DEVICE)
        self.depth_anything.eval()
        self.transform = Compose(
            [
                Resize(
                    width=518,
                    height=518,
                    resize_target=False,
                    keep_aspect_ratio=True,
                    ensure_multiple_of=14,
                    resize_method="lower_bound",
                    image_interpolation_method=cv2.INTER_CUBIC,
                ),
                NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                PrepareForNet(),
            ]
        )

    def generate_depth_map(self, raw_image, invert=True) -> np.ndarray:
        """Generates a depth map from an image

        Args:
            raw_image (np.ndarray): input image
            invert (bool, optional): invert the depth map. Defaults to True.

        Raises:
            ValueError: No image provided

        Returns:
            np.ndarray: depth map
        """
        if raw_image is None:
            raise ValueError("No image provided")
        image = np.divide(raw_image, 255.0)
        h, w = image.shape[:2]
        image = self.transform({"image": image})["image"]
        image = torch.from_numpy(image).unsqueeze(0).to(self.DEVICE)
        with torch.no_grad():
            depth = self.depth_anything(image)
        depth = torch.nn.functional.interpolate(
            depth[None], (h, w), mode="bilinear", align_corners=False
        )[0, 0]
        depth = depth.cpu().numpy()
        if invert:
            depth = depth.max() - depth
            return depth
        return depth

    def generate_depth_map_color(self, raw_image) -> np.ndarray:
        """Generates a colored depth map from an image

        Args:
            raw_image (np.ndarray): input image

        Returns:
            np.ndarray: colored depth map
        """
        depth = self.generate_depth_map(raw_image, invert=False)
        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        depth = depth.astype(np.uint8)
        depth_color = cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)
        depth_color = cv2.cvtColor(depth_color, cv2.COLOR_BGR2RGB)
        return depth_color

    def show_depth_map(self, raw_image=None):
        """Show depth map

        Args:
            raw_image (np.ndarray, optional): input image. Defaults to None.
        """
        depth_map = self.generate_depth_map(raw_image)
        res = np.hstack([raw_image, depth_map])
        plt.imshow(res)
        plt.show()

    def normalize_depth_map(self, depth_map) -> np.ndarray:
        """Normalize depth map

        Args:
            depth_map (np.ndarray): input depth map

        Returns:
            np.ndarray: normalized depth map
        """
        depth_map_rescaled = 1 - (depth_map - depth_map.min()) / (
            depth_map.max() - depth_map.min()
        )
        return depth_map_rescaled

    def generate_point_cloud(
        self, raw_image=None, depth_map=None, K=None, d=False, g=False
    ) -> o3d.geometry.PointCloud:
        """Generate point cloud from image

        Args:
            raw_image (np.ndarray, optional): input image. Defaults to None.
            depth_map (np.ndarr, optional): input depth map. Defaults to None.
            K (list, optional): Camera params. Defaults to None.
            d (bool, optional): if true return also depth map. Defaults to False.
            g (bool, optional): if true generate the colored dmap. Defaults to False.

        Returns:
            o3d.geometry.PointCloud: point cloud
        """
        print("Generating point cloud...")
        raw_image = cv2.resize(raw_image, (self.dw, self.dh))
        if g:
            depth_map = self.generate_depth_map_color(raw_image)
            depth_map = rgb2gray(depth_map)
            depth_map = self.normalize_depth_map(depth_map)
        elif depth_map is None:
            depth_map = self.generate_depth_map(raw_image)
        depth_copy = depth_map.copy()
        depth_copy = self.normalize_depth_map(depth_copy)

        h, w = depth_map.shape[:2]
        if K is None:
            fx, fy, cx, cy = w, h, w / 2, h / 2
        else:
            fx, fy, cx, cy = K[0], K[1], K[2], K[3]
        x, y = np.meshgrid(range(w), range(h))
        z3d = depth_map
        x3d = (x - cx) * z3d / fx
        y3d = (y - cy) * z3d / fy
        points = np.dstack([x3d, y3d, z3d])
        points = points.reshape(-1, 3)
        colors = raw_image.reshape(-1, 3)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors / 255.0)
        pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        if d:
            return pcd, depth_copy
        return pcd

    def mesh(self, raw_image=None, depth_map=None) -> o3d.geometry.TriangleMesh:
        """Generate mesh from image

        Args:
            raw_image (np.ndarray, optional): Input image. Defaults to None.
            depth_map (np.ndarray, optional): Input depth map. Defaults to None.

        Returns:
            o3d.geometry.TriangleMesh: mesh
        """
        pcd, depth = self.generate_point_cloud(raw_image, depth_map, d=True, g=True)
        print("Estimating normals...")
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30)
        )
        pcd.orient_normals_towards_camera_location(
            camera_location=np.array([0.0, 0.0, 1000.0])
        )
        pcd.transform([[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        print("Creating mesh...")
        mesh_raw, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=10, width=0, scale=1.1, linear_fit=False
        )

        voxel_size = max(mesh_raw.get_max_bound() - mesh_raw.get_min_bound()) / 256
        print(f"voxel_size = {voxel_size:e}")
        mesh = mesh_raw.simplify_vertex_clustering(
            voxel_size=voxel_size,
            contraction=o3d.geometry.SimplificationContraction.Average,
        )

        bbox = pcd.get_axis_aligned_bounding_box()
        mesh_crop = mesh.crop(bbox)
        return mesh_crop, depth

    def save_point_cloud(self, raw_image=None, depth_map=None, K=None) -> tuple:
        """Save point cloud

        Args:
            raw_image (np.ndarray, optional): input image. Defaults to None.
            depth_map (np.ndarray, optional): input depth map. Defaults to None.
            K (list, optional): camera params. Defaults to None.

        Returns:
            tuple: path to obj file and depth map
        """
        path = get_abs_path("bin/point_cloud.obj")
        mesh, depth = self.mesh(raw_image)
        o3d.io.write_triangle_mesh(path, mesh)
        print(f"Obj saved at {path}")
        return path, depth

    def show_mesh(self, raw_image=None) -> None:
        mesh = self.mesh(raw_image)
        o3d.visualization.draw_geometries([mesh])

    def show_point_cloud(self, raw_image=None) -> None:
        pcd = self.generate_point_cloud(raw_image)
        o3d.visualization.draw_geometries([pcd])

    def run_cam(self) -> None:
        """Run the webcam to show depth map"""
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (self.dh, self.dw))
            depth_map = self.generate_depth_map(frame)
            res = np.hstack([frame, depth_map])
            cv2.imshow("Depth Map", res)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    def process_video(self, video_path) -> None:
        if os.path.exists(get_abs_path("videos/output_test_depth.avi")):
            os.remove(get_abs_path("videos/output_test_depth.avi"))

        try:
            cap = cv2.VideoCapture(video_path)
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            video_writer = cv2.VideoWriter(
                get_abs_path("videos/output_test_depth.avi"),
                fourcc,
                20.0,
                (self.dh, self.dw),
                isColor=True,
            )
            if not cap.isOpened():
                raise FileNotFoundError(f"No file found at {video_path}")
            print("Processing video...")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    raise Exception("Error reading video")
                frame = cv2.resize(frame, (self.dh, self.dw))
                depth_map = self.generate_depth_map(frame)
                res = np.hstack([frame, depth_map])
                cv2.imshow("Depth Map", res)
                video_writer.write(res)
                if cap.get(cv2.CAP_PROP_POS_FRAMES) == cap.get(
                    cv2.CAP_PROP_FRAME_COUNT
                ) or cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Done processing video")
                    break
        finally:
            cap.release()
            video_writer.release()
            cv2.destroyAllWindows()


def show_depth_maps(dir_path: str):
    res = []
    for file in os.listdir(dir_path):
        if "board" in file:
            depth = Depth()
            raw_image = np.array(Image.open(os.path.join(dir_path, file)))
            depth_map = depth.generate_depth_map_color(raw_image)
            res.append(np.hstack([raw_image, depth_map]))
    plt.imshow(np.vstack(res))
    plt.show()


def compute_depth_maps_from_directory(dir_path: str):
    if os.path.exists(dir_path + "depth/"):
        print("Depth folder exists... deleting...")
        os.system(f"rm -r {dir_path + 'depth/'}")
    os.mkdir(dir_path + "depth/")
    depth = Depth()
    for file in os.listdir(dir_path + "image/"):
        if file.endswith((".jpg", ".png")):
            image = np.array(Image.open(dir_path + "image/" + file))
            d = depth.generate_depth_map(image) * 100
            fm = dir_path + "depth/depth" + file[5:]
            cv2.imwrite(fm, d)
            print("Depth map saved at {}".format(fm))

def main():
    parser = argparse.ArgumentParser(description="Depth map generation from one image")
    parser.add_argument("--encoder", type=str, default="vits", help="Encoder to use")
    parser.add_argument("--image", type=str, default="../images/misc/board3.jpg", help="Path to the image")
    args = parser.parse_args()
    depth = Depth(encoder=args.encoder)
    raw_image = np.array(Image.open(args.image))
    depth_map = depth.generate_depth_map_color(raw_image)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(raw_image)
    ax[0].set_title("Input Image")
    ax[0].axis("off")
    ax[1].imshow(depth_map)
    ax[1].set_title("Depth Map")
    ax[1].axis("off")
    plt.show()


if __name__ == "__main__":
    main()
    
