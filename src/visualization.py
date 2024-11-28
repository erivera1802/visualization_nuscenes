import rerun as rr
from nuscenes import nuscenes
import numpy as np
import matplotlib
from pathlib import Path
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.geometry_utils import points_in_box
import logging
from tqdm import tqdm
from src.camera_inference import CameraInference
from scipy.spatial.transform import Rotation
from pyquaternion import Quaternion
import utm
logging.basicConfig(level=logging.INFO)


class NuscenesVisualizer:
    def __init__(self, nusc: nuscenes.NuScenes, camera_inference: CameraInference):
        self.nusc = nusc
        self.camera_inference = camera_inference

    def get_blueprint(self) -> rr.blueprint.Blueprint:
        camera_sensor_names = set()

        scene = self.nusc.scene[0]
        first_sample = self.nusc.get("sample", scene["first_sample_token"])
        for sample_data_token in first_sample["data"].values():
            sample_data = self.nusc.get("sample_data", sample_data_token)
            if sample_data["sensor_modality"] == "camera":
                camera_sensor_names.add(sample_data["channel"])

        sensor_space_views = [
            rr.blueprint.Spatial2DView(
                name=f"{sensor_name}",
                origin=f"world/ego_vehicle/{sensor_name}/img",
            )
            for sensor_name in camera_sensor_names
        ]
        blueprint = rr.blueprint.Vertical(
            rr.blueprint.Spatial3DView(
                name="3D",
                origin="/",
                # Default for `ImagePlaneDistance` so that the pinhole frustum visualizations don't take up too much space.
                defaults=[rr.components.ImagePlaneDistance(4.0)],
                # Transform arrows for the vehicle shouldn't be too long.
                overrides={
                   "world/ego_vehicle": [rr.components.AxisLength(5.0)]},
            ),
            rr.blueprint.Grid(*sensor_space_views),
            row_shares=[4, 2],
        )
        return blueprint

    def log_scene(self, scene_name: str) -> None:
        logging.info(f"Logging scene {scene_name}")
        first_sample_token: str = self.nusc.scene[0]["first_sample_token"]
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        logging.info("Collecting sample data")
        annotations: dict[float, list[str]]
        sensors: dict[tuple[str, str], list[str]]
        annotations, sensors = self._collect_sample_data(first_sample_token)

        logging.info("Checking sample data")
        sensors = self._check_sample_data(sensors)

        logging.info("Logging sensor calibration")
        self._log_sensor_calibration(sensors)

        logging.info("Logging LIDAR pointcloud")
        self._log_lidar(sensors)

        logging.info("Logging camera images")
        self._log_camera(sensors)

        logging.info("Logging annotations")
        class_to_id = self._log_annotations(annotations)

        if self.camera_inference is not None:
            logging.info("Running camera inference")
            self._camera_onnx_predict(class_to_id, sensors)

    def _collect_sample_data(self, first_sample_token: str) -> tuple[dict[float, list[str]], dict[tuple[str, str], list[str]]]:
        annotations: dict[float, list[str]] = {}
        sensors: dict[tuple[str, str], list[str]] = {}
        current_sample_token = first_sample_token
        while current_sample_token != "":
            sample = self.nusc.get("sample", current_sample_token)
            for sample_data_token in sample["data"].values():
                sample_data = self.nusc.get("sample_data", sample_data_token)
                sensor_name = sample_data["channel"]
                sensor_modality = sample_data["sensor_modality"]
                if sensor_modality not in ["lidar", "camera"]:
                    continue
                if (sensor_name, sensor_modality) not in sensors:
                    sensors[(sensor_name, sensor_modality)] = []
                sensors[(sensor_name, sensor_modality)
                        ].append(sample_data_token)
            if sample["timestamp"] not in annotations:
                annotations[sample["timestamp"]] = []
            for ann in sample["anns"]:
                annotations[sample["timestamp"]].append(ann)
            current_sample_token = sample["next"]
        
        annotations = {timestamp: tokens for timestamp, tokens in annotations.items() if len(tokens) > 0}

        return annotations, sensors

    def _check_sample_data(self, sensors: dict[tuple[str, str], list[str]]) -> dict[tuple[str, str], list[str]]:
        sensors_checked = {}

        samples = []
        for sensor_name, sensor_modality in sensors.keys():
            samples.extend(sensors[(sensor_name, sensor_modality)])

        for sample_data_token in tqdm(samples):
            sample_data = self.nusc.get("sample_data", sample_data_token)
            data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
            if not data_file_path.exists():
                continue
            if (sample_data["channel"], sample_data["sensor_modality"]) not in sensors_checked:
                sensors_checked[(sample_data["channel"],
                                 sample_data["sensor_modality"])] = []
            sensors_checked[(sample_data["channel"], sample_data["sensor_modality"])].append(
                sample_data_token)

        for sensor_name, sensor_modality in sensors.keys():
            if (sensor_name, sensor_modality) not in sensors_checked:
                logging.warning(
                    f"Sensor {sensor_name} of modality {sensor_modality} has no data")
                continue
            if len(sensors[(sensor_name, sensor_modality)]) != len(sensors_checked[(sensor_name, sensor_modality)]):
                logging.warning(
                    f"Sensor {sensor_name} has {len(sensors[(sensor_name, sensor_modality)]) - len(sensors_checked[(sensor_name, sensor_modality)])} missing data files")

        return sensors

    def _log_sensor_calibration(self, sensors: dict[tuple[str, str], list[str]]) -> None:
        for (sensor_name, sensor_modality) in sensors.keys():
            sample_data_token = sensors[(sensor_name, sensor_modality)][0]
            sample_data = self.nusc.get("sample_data", sample_data_token)
            calibrated_sensor_token = sample_data["calibrated_sensor_token"]
            calibrated_sensor = self.nusc.get(
                "calibrated_sensor", calibrated_sensor_token)
            rotation_xyzw = np.roll(calibrated_sensor["rotation"], shift=-1)
            rr.log(
                f"world/ego_vehicle/{sensor_name}",
                rr.Transform3D(
                    translation=calibrated_sensor["translation"],
                    rotation=rr.Quaternion(xyzw=rotation_xyzw),
                    from_parent=False,
                ),
                static=True,
            )
            if len(calibrated_sensor["camera_intrinsic"]) != 0:
                rr.log(
                    f"world/ego_vehicle/{sensor_name}/img",
                    rr.Pinhole(
                        image_from_camera=calibrated_sensor["camera_intrinsic"],
                        width=sample_data["width"],
                        height=sample_data["height"],
                    ),
                    static=True,
                )
            # if sensor_modality == "lidar":
            #     ego_pose = self.nusc.get(
            #         "ego_pose", sample_data["ego_pose_token"])
            #     rotation_xyzw = np.roll(ego_pose["rotation"], shift=-1)
            #     rr.set_time_seconds("timestamp", sample_data["timestamp"])
            #     rr.log(
            #         "world/ego_vehicle",
            #         rr.Transform3D(
            #             translation=ego_pose["translation"],
            #             rotation=rr.Quaternion(xyzw=rotation_xyzw),
            #             #from_parent=True,
            #         )
            #     )

    def _log_lidar(self, sensors: dict[tuple[str, str], list[str]]) -> None:
        samples = []
        ego_trajectory_lat_lon = []
        for sensor_name, sensor_modality in sensors.keys():
            if sensor_modality == "lidar":
                samples.extend(sensors[(sensor_name, sensor_modality)])

        cmap = matplotlib.colormaps["turbo_r"]
        norm = matplotlib.colors.Normalize(
            vmin=3.0,
            vmax=75.0,
        )
        norm_heigth = matplotlib.colors.Normalize(
            vmin=0.0,
            vmax=3.0,
        )
        for sample_data_token in tqdm(samples):
            sample_data = self.nusc.get("sample_data", sample_data_token)
            sample = self.nusc.get("sample", sample_data["sample_token"])
            annotations = [self.nusc.get("sample_annotation", ann_token) for ann_token in sample["anns"]]
            ego_pose = self.nusc.get(
                    "ego_pose", sample_data["ego_pose_token"])
            position_lat_lon = utm.to_latlon(ego_pose["translation"][0], ego_pose["translation"][1], 32, "N")
            ego_trajectory_lat_lon.append(position_lat_lon)
            sensor_name = sample_data["channel"]
            data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
            pointcloud = nuscenes.LidarPointCloud.from_file(
                str(data_file_path))
            points = pointcloud.points[:3].T
            points_in_boxes = []
            for ann in annotations:
                box_center, box_quat = self.transform_to_ego(ann, ego_pose)
                box_size = ann["size"]
                box = nuscenes.Box(center=box_center, size=ann["size"], orientation=box_quat)
                in_box = points_in_box(box, np.array(points).T)
                # box_corners = np.array([
                #     [box_size[0] / 2, box_size[1] / 2, box_size[2] / 2],
                #     [box_size[0] / 2, box_size[1] / 2, -box_size[2] / 2],
                #     [box_size[0] / 2, -box_size[1] / 2, box_size[2] / 2],
                #     [box_size[0] / 2, -box_size[1] / 2, -box_size[2] / 2],
                #     [-box_size[0] / 2, box_size[1] / 2, box_size[2] / 2],
                #     [-box_size[0] / 2, box_size[1] / 2, -box_size[2] / 2],
                #     [-box_size[0] / 2, -box_size[1] / 2, box_size[2] / 2],
                #     [-box_size[0] / 2, -box_size[1] / 2, -box_size[2] / 2],
                # ])
                # box_corners = np.dot(box_quat.rotation_matrix, box_corners.T).T + box_center
                # in_box = np.all(np.logical_and(
                #     np.min(box_corners, axis=0) <= points,
                #     points <= np.max(box_corners, axis=0)
                # ), axis=1)
                points_in_boxes.append(points[in_box])
            points_masked = np.concatenate(points_in_boxes, axis=0) if points_in_boxes else np.empty((0, 3))
            point_distances = np.linalg.norm(points, axis=1)
            point_heights = points[:, 2]
            point_colors = cmap(norm_heigth(point_heights))
            rr.set_time_seconds("timestamp", sample_data["timestamp"])
            rotation_xyzw = np.roll(ego_pose["rotation"], shift=-1)
            # rr.log(
            #     "world/ego_vehicle",
            #     rr.Transform3D(
            #         translation=ego_pose["translation"],
            #         rotation=rr.Quaternion(xyzw=rotation_xyzw),
            #         from_parent=False,
            #     )
            # )
            rr.log(f"world/ego_vehicle/{sensor_name}",
                   rr.Points3D(points,radii=rr.Radius.ui_points(1.0), colors=(255,255,255)),
                   )
            rr.log(f"world/ego_vehicle/{sensor_name}/objects",
                   rr.Points3D(points_masked,radii=rr.Radius.ui_points(2.0), colors=(0,76,153)),
                   )
            rr.log(f"world/ego_vehicle/",
                  rr.GeoPoints(lat_lon=position_lat_lon, radii=rr.Radius.ui_points(8.0), colors=0xFF0000FF),
                   )
            rr.log(
            "world/ego_vehicle/trajectory",
            rr.GeoLineStrings(lat_lon=ego_trajectory_lat_lon, radii=rr.Radius.ui_points(1.0), colors=0xFF0000FF),
        )

            
    def _log_camera(self, sensors: dict[tuple[str, str], list[str]]) -> None:
        samples = []
        for sensor_name, sensor_modality in sensors.keys():
            if sensor_modality == "camera":
                samples.extend(sensors[(sensor_name, sensor_modality)])
        for sample_data_token in tqdm(samples):
            sample_data = self.nusc.get("sample_data", sample_data_token)
            sensor_name = sample_data["channel"]
            data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
            if data_file_path.exists():
                rr.set_time_seconds("timestamp", sample_data["timestamp"])
                rr.log(f"world/ego_vehicle/{sensor_name}/img",
                       rr.EncodedImage(path=data_file_path))

    def _log_annotations(self, annotations: dict[float, list[str]]) -> dict[str, int]:
        class_to_id = {}
        for timestamp, ann_tokens in tqdm(annotations.items()):
            sizes = []
            centers = []
            colors=[]
            quaternions = []
            class_ids = []
            for ann_token in ann_tokens:
                ann = self.nusc.get("sample_annotation", ann_token)
                sample = self.nusc.get("sample", ann["sample_token"])
                sample_data = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
                ego_pose = self.nusc.get(
                    "ego_pose", sample_data["ego_pose_token"])
                class_name = category_to_detection_name(ann["category_name"])
                if class_name not in class_to_id.keys():
                    class_to_id[class_name] = len(class_to_id)
                class_ids.append(class_to_id[class_name])
                centerbox_in_ego , quatbox_in_ego = self.transform_to_ego(ann, ego_pose)
                #quaternions.append(rr.Quaternion(xyzw=np.roll(ann["rotation"], shift=-1)))
                quaternions.append(rr.Quaternion(xyzw=np.roll(quatbox_in_ego.elements,-1)))
                sizes.append(tuple([ann["size"][1],ann["size"][0],ann["size"][2]]))
                centers.append(list(centerbox_in_ego))
                colors.append((0,76,153))
            rr.set_time_seconds("timestamp", timestamp)
            rr.log(
                "world/ego_vehicle/nu_annotations",
                rr.Boxes3D(
                    sizes=sizes,
                    centers=centers,
                    quaternions=quaternions,
                    class_ids=class_ids,
                    fill_mode=rr.components.FillMode.MajorWireframe,
                    colors=colors,
                    radii=0.1)
            )
        return class_to_id

    def _camera_onnx_predict(self, class_to_id: dict[str, int], sensors: dict[tuple[str, str], list[str]]) -> None:
        class_to_id = {class_name.lower().strip(): class_id for class_name, class_id in class_to_id.items()}

        sample_data_tokens = []
        for sensor_name, sensor_modality in sensors.keys():
            if sensor_modality == "camera":
                sample_data_tokens.extend(sensors[(sensor_name, sensor_modality)])
        
        for sample_data_token in tqdm(sample_data_tokens):
            sample_data = self.nusc.get("sample_data", sample_data_token)
            sensor_name = sample_data["channel"]
            data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
            intrinsics = self.nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])["camera_intrinsic"]
            intrinsics = np.hstack((intrinsics, np.zeros((3, 1))))
            dets = self.camera_inference.predict(data_file_path, intrinsics)
            rotation_correction_matrix = self._get_rotation_correction_matrix(sample_data)

            sizes = []
            centers = []
            quaternions = []
            class_ids = []

            for det in dets:
                rotation_matrix = Rotation.from_euler("y", det["ry"], degrees=False).as_matrix()
                rotation_matrix = rotation_correction_matrix @ rotation_matrix
                rotation_xyzw = Rotation.from_matrix(rotation_matrix).as_quat()[0]

                cls_id = det["cls_id"]
                if self.camera_inference.class_names[cls_id].lower() in class_to_id.keys():
                    cls_id = class_to_id[self.camera_inference.class_names[cls_id].lower()]
                else:
                    cls_id = len(class_ids) + cls_id

                class_ids.append(cls_id)
                quaternions.append(rr.Quaternion(xyzw=rotation_xyzw))
                sizes.append([det["dimension"][2], det["dimension"][0], det["dimension"][1]])
                centers.append([det["location"][0], det["location"][1] - det["dimension"][0]/2, det["location"][2]])
            
            rr.set_time_seconds("timestamp", sample_data["timestamp"])
            rr.log(
                f"world/ego_vehicle/{sensor_name}/predictions",
                rr.Boxes3D(
                    sizes=sizes,
                    centers=centers,
                    quaternions=quaternions,
                    class_ids=class_ids,
                    fill_mode=rr.components.FillMode.DenseWireframe)
            )

    def _get_rotation_correction_matrix(self, sample_data: dict) -> np.ndarray:
        calibrated_sensor = self.nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
        extrinsics = np.eye(4)
        extrinsics[:3, :3] = Rotation.from_quat(calibrated_sensor["rotation"], scalar_first=True).as_matrix()
        extrinsics[:3, 3] = calibrated_sensor["translation"]
        z_vector_world = extrinsics[:3, 2]
        norm = np.linalg.norm(z_vector_world)
        rot_x = -np.arcsin(z_vector_world[2] / norm)
        bbox_rotation_correction = Rotation.from_euler("x", rot_x).as_matrix()
        return bbox_rotation_correction,

    def transform_to_ego(self,annotation, ego_pose_record):
        """
        Transform a box from the global coordinate system to the ego vehicle coordinate system.

        Parameters
        ----------
        annotation : dict
            The annotation of the box, containing the keys 'translation' and 'rotation'.
        ego_pose_record : dict
            The ego pose, containing the keys 'translation' and 'rotation'.

        Returns
        -------
        center_in_ego : numpy array
            The center of the box in the ego vehicle coordinate system.
        quat_in_ego : pyquaternion.Quaternion
            The rotation of the box in the ego vehicle coordinate system.
        """

        ego_quat = Quaternion(ego_pose_record['rotation'])
        center_in_ego = np.array(annotation['translation']) - np.array(ego_pose_record['translation'])
        center_in_ego = np.dot(ego_quat.rotation_matrix.T, center_in_ego)
        quat_in_ego = Quaternion(ego_pose_record['rotation']).inverse*Quaternion(annotation['rotation'])
        return center_in_ego, quat_in_ego
