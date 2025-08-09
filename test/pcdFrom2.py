from depth.depth import *
from skimage.transform import resize, rotate


class pcdFrom2:
    def __init__(self, img1, img2, d1=None, d2=None, K=None) -> None:
        self.img1 = img1
        self.img2 = img2
        self.d1 = d1
        self.d2 = d2
        self.K = K
        self.depth = Depth()
    
    def get_rgbd(self):
        if self.d1 is None or self.d2 is None:
            self.d1 = self.depth.generate_depth_map(self.img1)
            self.d2 = self.depth.generate_depth_map(self.img2)
        d1 = o3d.geometry.Image(self.d1)
        d2 = o3d.geometry.Image(self.d2)
        i1 = o3d.geometry.Image(self.img1)
        i2 = o3d.geometry.Image(self.img2)
        rgbd1 = o3d.geometry.RGBDImage.create_from_color_and_depth(i1, d1, convert_rgb_to_intensity=False)
        rgbd2 = o3d.geometry.RGBDImage.create_from_color_and_depth(i2, d2, convert_rgb_to_intensity=False)
        return rgbd1, rgbd2
    
    def get_point_cloud(self, source, target):
        h, w = self.img1.shape[:2]
        if self.K is None:
            self.K = o3d.camera.PinholeCameraIntrinsic()
            self.K.set_intrinsics(w, h, 500, 500, w / 2, h / 2)
        option = o3d.pipelines.odometry.OdometryOption()
        odo_init = np.identity(4)
        print(option)
        success, transformation, info = o3d.pipelines.odometry.compute_rgbd_odometry(
            source, 
            target, 
            self.K, 
            odo_init,
            o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(), 
            option
            )
        if not success:
            raise RuntimeError("Not enough correspondance points")
        source_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(source, self.K)
        target_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(target, self.K)
        source_pcd.transform(transformation)
        pcd = o3d.geometry.PointCloud()
        pcd += source_pcd
        pcd += target_pcd
        pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
        return pcd
    
    def show_point_cloud(self, pcd):
        o3d.visualization.draw_geometries([pcd])
        
    def run(self):
        rgbd1, rgbd2 = self.get_rgbd()
        pcd = self.get_point_cloud(rgbd1, rgbd2)
        self.show_point_cloud(pcd)

if __name__=='__main__':
    redwood_rgbd = o3d.data.SampleRedwoodRGBDImages()
    img1 = cv2.imread(redwood_rgbd.color_paths[0])
    depth1 = cv2.imread(redwood_rgbd.depth_paths[0], cv2.IMREAD_UNCHANGED)
    img2 = cv2.imread(redwood_rgbd.color_paths[4])
    depth2 = cv2.imread(redwood_rgbd.depth_paths[4], cv2.IMREAD_UNCHANGED)
    plt.imshow(np.hstack([img1, img2]))
    plt.show()
    K = o3d.io.read_pinhole_camera_intrinsic(redwood_rgbd.camera_intrinsic_path)
    print(K.intrinsic_matrix)
    obj = pcdFrom2(img1, img2)
    #obj = pcdFrom2(img1, img2, depth1, depth2, K)
    obj.run()
    
    
    # python3 run_system.py --config ~/Documents/config_test.json --make --register --refine --integrate 
    # ./ffmpeg -i ~/Documents/video_test.mp4 -vf scale=640:480  ~/Documents/test2/image/image%04d.png
    # ./ffmpeg -i ~/Téléchargements/VID_20240502_121836.mp4 -frames:v 100  ~/Documents/UNICAEN/MASTER/Master1/Project_M1/images/335/image%04d.jpg
    # pcd = o3d.io.read_point_cloud("/home/toure215/Documents/test1/ground_truth/scene/integrated.ply")
    # o3d.visualization.draw_geometries([pcd])
