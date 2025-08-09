from src.depth.depth import *
from src.utils.calibration import Calibration


class MultiDepth:
    def __init__(
        self, dir_path=None, rgb_images=None, depth_maps=None, encoder="vits", K=None
    ) -> None:
        self.dir_path = dir_path
        self.depth = Depth(encoder=encoder)
        self.rgb_images = rgb_images
        self.depth_maps = depth_maps
        self.K = (
            np.array([K[0][0], K[1][1], K[0][2], K[1][2]]) if K is not None else None
        )

    def generate_depth_maps(self) -> list:
        depth_maps = []
        rgb_images = []
        for file in os.listdir(self.dir_path):
            if file.endswith((".jpg", ".png")):
                raw_image = cv2.imread(
                    os.path.join(self.dir_path, file), cv2.IMREAD_UNCHANGED
                )
                raw_image = cv2.resize(
                    raw_image, (640, 480), interpolation=cv2.INTER_AREA
                )
                raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
                rgb_images.append(raw_image.copy())
                depth_map = self.depth.generate_depth_map(raw_image)
                depth_maps.append(depth_map)
        return rgb_images, depth_maps

    def process_image(self, rgb_image, depth_map, points3D: list, rgbds: list):
        h, w = rgb_image.shape[:2]
        self.K = o3d.camera.PinholeCameraIntrinsic()
        self.K.set_intrinsics(w, h, 500, 500, w / 2, h / 2)
        rgb_image = o3d.geometry.Image(rgb_image)
        depth_map = o3d.geometry.Image(depth_map)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_image, depth_map, convert_rgb_to_intensity=False
        )
        points3D.append(o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.K))
        rgbds.append(rgbd)

    def generate_point_cloud(self) -> list:
        """Generates a point cloud from the depth maps

        Returns:
            list: list of point clouds and rgbd images
        """
        points3D = []
        rgbds = []
        if self.dir_path != None:
            self.rgb_images, self.depth_maps = self.generate_depth_maps()
            print(len(self.depth_maps))
        i = 0
        for rgb_image, depth_map in zip(self.rgb_images, self.depth_maps):
            self.process_image(rgb_image, depth_map, points3D, rgbds)
            print(f"Processed image {i}")
            i += 1

        return points3D, rgbds

    def register_point_clouds(self) -> o3d.geometry.PointCloud:
        """Registers the point clouds using odometry

        Raises:
            RuntimeError: Not enough correspondance points

        Returns:
            o3d.geometry.PointCloud: registered point cloud
        """
        points3D, rgbds = self.generate_point_cloud()
        transformations = []
        option = o3d.pipelines.odometry.OdometryOption()
        odo_init = np.identity(4)
        for i in range(len(rgbds) - 1):
            print("Computing transformation between frame %d and frame %d" % (i, i + 1))
            source = rgbds[i]
            target = rgbds[i + 1]
            success, transformation, info = (
                o3d.pipelines.odometry.compute_rgbd_odometry(
                    source,
                    target,
                    self.K,
                    odo_init,
                    o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
                    option,
                )
            )
            if not success:
                raise RuntimeError("Not enough correspondance points")
            transformations.append(transformation)
        res = o3d.geometry.PointCloud()
        res += points3D[0]
        for i in range(len(points3D) - 1):
            print(f"fusing point cloud {i} with {i + 1}")
            res.transform(transformations[i])
            res += points3D[i + 1]
        res.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        return res

    def show_point_cloud(self) -> None:
        point_cloud = self.register_point_clouds()
        o3d.visualization.draw_geometries([point_cloud])


def main():
    parser = argparse.ArgumentParser(
        description="3D reconstruction from mutliple images"
    )
    parser.add_argument(
        "--dir_path",
        type=str,
        default="../images/335",
        help="Path to the directory containing the images",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="vits",
        help="Encoder to use for depth estimation",
    )
    args = parser.parse_args()
    multi_depth = MultiDepth(dir_path=args.dir_path, encoder=args.encoder)
    multi_depth.show_point_cloud()


if __name__ == "__main__":
    main()
