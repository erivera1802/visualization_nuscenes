import rerun as rr
import rerun.blueprint as rrb
from nuscenes import nuscenes
import numpy as np
import matplotlib
from pathlib import Path
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.color_map import get_colormap
import logging
from tqdm import tqdm
#from src.camera_inference import CameraInference
from scipy.spatial.transform import Rotation
from pyquaternion import Quaternion
from nuscenes.utils.color_map import get_colormap
import utm
import mgrs
import json
import random
logging.basicConfig(level=logging.INFO)


class NuscenesVisualizer:
    def __init__(self, 
                 nusc: nuscenes.NuScenes,
                 data_root: str, 
                 #camera_inference: CameraInference, 
                 colorize: bool = False, 
                 show_attributes: bool = False,
                 show_tracking_id: bool = False,
                 sweeps: bool = False,
                 threshold: float = 0.35,
                 results_file: str = None,
                 results_folder: str = None
                 ):
        self.nusc = nusc
        #self.camera_inference = camera_inference
        self.cameras = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
                           "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"]
        self.classes = ["Other", "Barrier", "Traffic_Cone", "Construction_Barrier", "Construction_Vehicle",
                        "Truck", "Bus", "Trailer", "Car", "Pedestrian", "Motorcycle", "Bicycle", "Scooter", "Tram"]
        self.reverse_mapping = {
            "car":"vehicle.car",
            "bus":"vehicle.bus.rigid",
            "bicycle":"vehicle.bicycle",
            "motorcycle":"vehicle.motorcycle",
            "pedestrian":"human.pedestrian.adult",
            "truck":"vehicle.truck",
            "trailer":"vehicle.trailer",
            "tram":"vehicle.tram",
            "construction_vehicle":"vehicle.construction",
            "traffic_cone":"movable_object.trafficcone",
            "barrier":"movable_object.barrier",
            "construction_barrier":"movable_object.barrier",
            "other":"movable_object.other"
        }
        self.colormap = get_colormap()
        self.colormap["vehicle.tram"] = (173,235,179)
        self.colormap["Other"] = (255, 255, 255)
        self.colorize_points = colorize
        self.show_attributes = show_attributes
        self.show_tracking_id = show_tracking_id
        self.sweeps = sweeps
        self.show_labels = show_attributes or show_tracking_id
        self.mgrs = mgrs.MGRS()
        self.zone = "32U"
        self.square_id = "PU"
        self.threshold = threshold
        self.results_file = results_file
        self.results_folder = Path(results_folder) if results_folder else None

    def get_blueprint(self, scene_name) -> rr.blueprint.Blueprint:
        camera_sensor_names = set()

        scene = next(s for s in self.nusc.scene if s["name"] == scene_name)
        sensor_space_views = [
            rrb.Spatial2DView(
                name=sensor_name,
                origin=f"world/ego_vehicle/{sensor_name}/img",
                contents=["$origin/**", "world/anns"],
                # TODO(#6670): Can't specify rr.components.FillMode.MajorWireframe right now, need to use batch type instead.
                # overrides={
                #     "world/anns": [rr.components.FillModeBatch("majorwireframe")]},
            )
            for sensor_name in self.cameras
        ]
        blueprint = rrb.Blueprint(
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial3DView(
                        name="3D",
                        origin="/world/ego_vehicle",
                        # Set the image plane distance to 5m for all camera visualizations.
                        background =[0,0,0],
                        line_grid= rrb.archetypes.LineGrid3D(
            visible=False),
                        #defaults=[],
                        # TODO(#6670): Can't specify rr.components.FillMode.MajorWireframe right now, need to use batch type instead.
                        # overrides={
                        #     "world/anns": [rr.components.FillMode.MajorWireframe]},
                    ),
                    rrb.Vertical(
                        rrb.TextDocumentView(
                            origin="description", name="Description"),
                        rrb.MapView(
                            origin="/world/ego_vehicle",
                            name="MapView",
                            zoom=rrb.archetypes.MapZoom(30.0),
                            background=rrb.archetypes.MapBackground(
                                rrb.components.MapProvider.OpenStreetMap),
                        ),
                        row_shares=[1, 1],
                    ),
                    column_shares=[3, 1],
                ),
                rrb.Grid(*sensor_space_views),
                row_shares=[4, 2],
            ),
            #rrb.TimePanel(state="collapsed"),
            rrb.TimePanel(state="expanded"),
        )
        return blueprint

    def log_scene(self, scene_name: str) -> None:
        logging.info(f"Logging scene {scene_name}")
        scene = next(s for s in self.nusc.scene if s["name"] == scene_name)
        first_sample_token: str = scene["first_sample_token"]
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
        self._log_lidar(sensors, first_sample_token)

        logging.info("Logging camera images")
        self._log_camera(sensors, first_sample_token)

        logging.info("Logging annotations")
        class_to_id = self._log_annotations(annotations)

        if self.results_file is not None:
            logging.info(f"Logging results from {self.results_file}")
            self.log_json_inference(self.results_file, scene_name)
        if self.results_folder is not None and self.results_file is None:
            logging.info(f"Logging results from {self.results_folder}")
            self.compare_models(scene=scene_name)

        logging.info("Logging annotations")
        self._log_pseudo_annotations_from_json()

        # if self.camera_inference is not None:
        #     logging.info("Running camera inference")
        #     self._camera_onnx_predict(class_to_id, sensors)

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

        annotations = {timestamp: tokens for timestamp,
                       tokens in annotations.items() if len(tokens) > 0}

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

    def _log_lidar(self, sensors: dict[tuple[str, str], list[str]], first_sample_token: str) -> None:
        """
        Logs LiDAR data from the given sensors.

        This function processes LiDAR data from the specified sensors, extracts relevant information,
        and logs the data for visualization. It also tracks the ego vehicle's trajectory.

        Args:
            sensors (dict[tuple[str, str], list[str]]): A dictionary where the keys are tuples containing
                the sensor name and modality, and the values are lists of sample data tokens.

        Returns:
            None
        """
        samples = []
        ego_trajectory_lat_lon = []
        for sensor_name, sensor_modality in sensors.keys():
            if sensor_modality == "lidar":
                samples.extend(sensors[(sensor_name, sensor_modality)])

        cmap = matplotlib.colormaps["coolwarm"]
        norm = matplotlib.colors.Normalize(
            vmin=-50,
            vmax=150.0,
        )
        norm_heigth = matplotlib.colors.Normalize(
            vmin=0.0,
            vmax=3.0,
        )
        sample = self.nusc.get("sample", first_sample_token)
        lidar_sample_data_token = sample["data"]["LIDAR_TOP"]
        sample_data = self.nusc.get("sample_data", lidar_sample_data_token)
        pbar = tqdm(total=0, dynamic_ncols=True)
        while True:
            if sample_data["sensor_modality"] != "lidar":
                raise Exception(f"Unexpected sensor modality: {sample_data['sensor_modality']}")
            if not sample_data["is_key_frame"] and not self.sweeps:
                if sample_data["next"] == "":
                    pbar.close()
                    break
                sample_data = self.nusc.get("sample_data", sample_data["next"])
                sample = self.nusc.get("sample", sample_data["sample_token"])
                continue
            samples.append(sample_data["token"])
            annotations = [self.nusc.get(
                "sample_annotation", ann_token) for ann_token in sample["anns"]]
            instances = [self.nusc.get(
                "instance", ann["instance_token"]) for ann in annotations]
            instance_classes = [self.nusc.get("category", instance["category_token"])[
                "name"] for instance in instances]
            ego_pose = self.nusc.get(
                "ego_pose", sample_data["ego_pose_token"])
            try:
                position_lat_lon = utm.to_latlon(
                ego_pose["translation"][0], ego_pose["translation"][1], 32, "N")
            except:
                position_lat_lon = self.transform_to_mgrs(ego_pose["translation"][0], ego_pose["translation"][1])
            ego_trajectory_lat_lon.append(position_lat_lon)
            sensor_name = sample_data["channel"]
            data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
            pointcloud = nuscenes.LidarPointCloud.from_file(
                str(data_file_path))
            points = pointcloud.points[:3].T
            distances = np.linalg.norm(points, axis=1)
            if self.colorize_points:
                colors = self._get_point_colors(
                    annotations, instance_classes, ego_pose, points)
            else:
                colors = cmap(norm(distances))
            rr.set_time_seconds("timestamp", sample_data["timestamp"])
            rr.log(f"world/ego_vehicle/{sensor_name}",
                rr.Points3D(points, radii=rr.Radius.ui_points(
                    1.0),colors=colors),
                )
            rr.log(f"world/ego_vehicle/",
                rr.GeoPoints(lat_lon=position_lat_lon, radii=rr.Radius.ui_points(
                    8.0), colors=(0,101,189)),
                )
            rr.log(
                "world/ego_vehicle/trajectory",
                rr.GeoLineStrings(lat_lon=ego_trajectory_lat_lon,
                                radii=rr.Radius.ui_points(1.0), colors=(0,101,189)),
            )
            if sample_data["next"] == "":
                pbar.close()
                break
            sample_data = self.nusc.get("sample_data", sample_data["next"])
            sample = self.nusc.get("sample", sample_data["sample_token"])
            pbar.update(1)
        pbar.close()

    def transform_to_mgrs(self,x_coordinate: float, y_coordinate: float):
        """
        Transforms given x and y coordinates to MGRS (Military Grid Reference System) coordinates and converts them to latitude and longitude.
        Args:
            x_coordinate (float): The x coordinate (easting) to be transformed.
            y_coordinate (float): The y coordinate (northing) to be transformed.
        Returns:
            tuple: A tuple containing the latitude and longitude corresponding to the given MGRS coordinates.
        """
        easting = int(x_coordinate)  # Ensure this is an integer
        northing = int(y_coordinate)  # Ensure this is an integer
        mgrs_string = f"{self.zone}{self.square_id}{int(easting):05d}{int(northing):05d}"
        position_lat_lon = mgrs.MGRS().toLatLon(mgrs_string)
        return position_lat_lon
    
    def _log_camera(self, sensors: dict[tuple[str, str], list[str]], first_sample_token: str) -> None:
        samples = []
        for sensor_name, sensor_modality in sensors.keys():
            if sensor_modality == "camera":
        
                first_sample = self.nusc.get("sample", first_sample_token)
                first_camera_sample_data_token = first_sample["data"][sensor_name]
                sample_data = self.nusc.get("sample_data", first_camera_sample_data_token)
                print(f"Processing {sensor_name}")
                pbar = tqdm(total=0, dynamic_ncols=True)
                while True:
                    sample = self.nusc.get("sample", sample_data["sample_token"])
                    if sample_data["sensor_modality"] != "camera":
                        raise Exception(f"Unexpected sensor modality: {sample_data['sensor_modality']}")
                    if not sample_data["is_key_frame"] and not self.sweeps:
                        if sample_data["next"] == "":
                            pbar.close()
                            break
                        sample_data = self.nusc.get("sample_data", sample_data["next"])
                        continue
                    #sample_data = self.nusc.get("sample_data", sample_data_token)
                    sensor_name = sample_data["channel"]
                    data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
                    if data_file_path.exists():
                        rr.set_time_seconds("timestamp", sample_data["timestamp"])
                        rr.log(f"world/ego_vehicle/{sensor_name}/img",
                            rr.EncodedImage(path=data_file_path))
                    if sample_data["next"] == "":
                        break
                    sample_data = self.nusc.get("sample_data", sample_data["next"])
                    pbar.update(1)
                pbar.close()
    def _log_pseudo_annotations_from_json(self) -> None:
        pseudo_annotations_file_path = Path(self.nusc.dataroot) /"v1.0-test"/"pseudo_sample_annotation.json"
        pseudo_instances_file_path = Path(self.nusc.dataroot) /"v1.0-test"/"pseudo_instance.json"
        if not pseudo_annotations_file_path.exists() or not pseudo_instances_file_path.exists():
            logging.warning("Pseudo annotations or instances file does not exist.")
            return
        with open(pseudo_annotations_file_path, 'r') as f:
            pseudo_annotations = json.load(f)
        with open(pseudo_instances_file_path, 'r') as f:
            pseudo_instances = json.load(f) 
        

        class_to_id = {}
        sample_pseudolabels = self.convert_annotations_to_dict(pseudo_annotations)
        pseudo_instances = self.convert_instances_to_dict(pseudo_instances)
        for token in sample_pseudolabels:
            sizes = []
            centers = []
            colors = []
            quaternions = []
            class_ids = []
            attributes = []
            lat_lons = []
            sample = self.nusc.get("sample", token)
            sample_data = self.nusc.get(
            "sample_data", sample["data"]["LIDAR_TOP"])
            timestamp = sample_data["timestamp"]
            ego_pose = self.nusc.get(
            "ego_pose", sample_data["ego_pose_token"])
            for box in sample_pseudolabels[token]:
                instance_token = box["instance_token"]
                category_token = pseudo_instances[instance_token]["category_token"]
                category_name = self.nusc.get("category", category_token)["name"]
                class_name = category_to_detection_name(category_name)
                if class_name not in class_to_id.keys():
                    class_to_id[class_name] = len(class_to_id)
                class_ids.append(class_to_id[class_name])
                centerbox_in_ego, quatbox_in_ego = self.transform_to_ego(
                box, ego_pose)
                try:
                    position_lat_lon = utm.to_latlon(
                    box["translation"][0], box["translation"][1], 32, "N")
                except:
                    position_lat_lon = self.transform_to_mgrs(box["translation"][0], box["translation"][1])
                quaternions.append(rr.Quaternion(
                    xyzw=np.roll(quatbox_in_ego.elements, -1)))
                sizes.append(
                    tuple([box["size"][1], box["size"][0], box["size"][2]]))
                centers.append(list(centerbox_in_ego))
                colors.append(self.colormap[class_name])
                lat_lons.append(position_lat_lon)
            rr.set_time_seconds("timestamp", timestamp)
            rr.log(
                "world/ego_vehicle/pseudo_annotations",
                rr.Boxes3D(
                    sizes=sizes,
                    centers=centers,
                    quaternions=quaternions,
                    class_ids=class_ids,
                    fill_mode=rr.components.FillMode.MajorWireframe,
                    colors=colors,
                    radii=0.1,
                    )
            )
    def _log_annotations(self, annotations: dict[float, list[str]]) -> dict[str, int]:
        class_to_id = {}
        tracking_ids = {}
        for timestamp, ann_tokens in tqdm(annotations.items()):
            sizes = []
            centers = []
            colors = []
            quaternions = []
            class_ids = []
            text_labels = []
            attributes = []
            lat_lons = []
            for ann_token in ann_tokens:
                ann = self.nusc.get("sample_annotation", ann_token)
                sample = self.nusc.get("sample", ann["sample_token"])
                sample_data = self.nusc.get(
                    "sample_data", sample["data"]["LIDAR_TOP"])
                ego_pose = self.nusc.get(
                    "ego_pose", sample_data["ego_pose_token"])
                class_name = ann["category_name"]
                if class_name not in class_to_id.keys():
                    class_to_id[class_name] = len(class_to_id)
                class_ids.append(class_to_id[class_name])
                centerbox_in_ego, quatbox_in_ego = self.transform_to_ego(
                    ann, ego_pose)
                if "attribute_tokens" in ann.keys() and len(ann["attribute_tokens"]) > 0:
                    attribute = self.nusc.get(
                        'attribute', ann['attribute_tokens'][0])['name']
                    attribute = ann["category_name"]
                else:
                    attribute = ann["category_name"]
                instance_token = ann["instance_token"]
                if instance_token not in tracking_ids.keys():
                    tracking_ids[instance_token] = len(tracking_ids)
                text_label = ""
                if self.show_tracking_id:
                    text_label = "id: " + \
                        str(tracking_ids[instance_token]) + ", "
                if self.show_attributes:
                    text_label += attribute
                try:
                    position_lat_lon = utm.to_latlon(
                ann["translation"][0], ann["translation"][1], 32, "N")
                except:
                    position_lat_lon = self.transform_to_mgrs(ann["translation"][0], ann["translation"][1])
                quaternions.append(rr.Quaternion(
                    xyzw=np.roll(quatbox_in_ego.elements, -1)))
                sizes.append(
                    tuple([ann["size"][1], ann["size"][0], ann["size"][2]]))
                centers.append(list(centerbox_in_ego))
                if class_name is not None:
                    colors.append(self.colormap[ann["category_name"]])
                else:
                    colors.append(self.colormap["Other"])
                text_labels.append(text_label)

                attributes.append(attribute)
                lat_lons.append(position_lat_lon)
            rr.set_time_seconds("timestamp", timestamp)
            rr.log(
                "world/ego_vehicle/nu_annotations",
                rr.Boxes3D(
                    sizes=sizes,
                    centers=centers,
                    quaternions=quaternions,
                    class_ids=class_ids,
                    fill_mode=rr.components.FillMode.Solid,
                    colors=colors,
                    radii=0.1,
                    labels=text_labels,
                    show_labels=self.show_labels)
            )
            rr.log(f"world/ego_vehicle/map_annotations",
                   rr.GeoPoints(lat_lon=lat_lons, radii=rr.Radius.ui_points(
                       4.0), colors=colors),
                   )

        return class_to_id
    def log_json_inference(self, inference_result_file: str, scene: str, model_name=None) -> None:
        with open(inference_result_file, 'r') as file:
            data = json.load(file)
        color_model = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        if model_name is None:
            model_name = Path(inference_result_file).stem
        
        for sample_token in tqdm(data["results"].keys()):
            sizes = []
            centers = []
            colors = []
            quaternions = []
            class_ids = []
            text_labels = []
            attributes = []
            lat_lons = []
            sample = self.nusc.get("sample", sample_token)
            sample_scene = self.nusc.get("scene", sample["scene_token"])
            if sample_scene["name"] != scene:
                continue
            sample_data = self.nusc.get(
                    "sample_data", sample["data"]["LIDAR_TOP"])
            timestamp = sample_data["timestamp"]
            boxes = data["results"][sample_token]
            ego_pose = self.nusc.get(
                    "ego_pose", sample_data["ego_pose_token"])
            for box in boxes:
                class_name = box["detection_name"]
                if float(box["detection_score"])< self.threshold:
                    continue
                text_label = f"{box['detection_score']:.2f}"
                centerbox_in_ego, quatbox_in_ego = self.transform_to_ego(
                    box, ego_pose)
                if box["attribute_name"]!="" or box["attribute_name"] is not None:
                    attribute = box["attribute_name"]
                else:
                    attribute = box["detection_name"]
                try:
                    position_lat_lon = utm.to_latlon(
                box["translation"][0], box["translation"][1], 32, "N")
                except:
                    position_lat_lon = self.transform_to_mgrs(box["translation"][0], box["translation"][1])
                quaternions.append(rr.Quaternion(
                    xyzw=np.roll(quatbox_in_ego.elements, -1)))
                sizes.append(
                    tuple([box["size"][1], box["size"][0], box["size"][2]]))
                centers.append(list(centerbox_in_ego))
                if model_name is None:
                    if class_name is not None:
                        colors.append(self.colormap[self.reverse_mapping[class_name]])
                    else:
                        colors.append(self.colormap["Other"])
                    text_labels.append(text_label)
                else:
                    
                    colors.append(color_model)
                    text_labels.append(f"{model_name}\n{text_label}")

                attributes.append(attribute)
                lat_lons.append(position_lat_lon)
            rr.set_time_seconds("timestamp", timestamp)
            rr.log(
                f"world/ego_vehicle/{model_name}",
                rr.Boxes3D(
                    sizes=sizes,
                    centers=centers,
                    quaternions=quaternions,
                    class_ids=class_ids,
                    fill_mode=rr.components.FillMode.DenseWireframe,
                    colors=colors,
                    radii=0.1,
                    labels=text_labels,
                    show_labels=True)
            )
            rr.log(f"world/ego_vehicle/map_annotations",
                   rr.GeoPoints(lat_lon=lat_lons, radii=rr.Radius.ui_points(
                       4.0), colors=colors),
                   )
            
    def compare_models(self, scene: str) -> None:
        for results_file in self.results_folder.glob("*.json"):
            model_name = results_file.stem
            self.log_json_inference(results_file, scene, model_name)
    
    def _camera_onnx_predict(self, class_to_id: dict[str, int], sensors: dict[tuple[str, str], list[str]]) -> None:
        class_to_id = {class_name.lower().strip(
        ): class_id for class_name, class_id in class_to_id.items()}

        sample_data_tokens = []
        for sensor_name, sensor_modality in sensors.keys():
            if sensor_modality == "camera":
                sample_data_tokens.extend(
                    sensors[(sensor_name, sensor_modality)])

        for sample_data_token in tqdm(sample_data_tokens):
            sample_data = self.nusc.get("sample_data", sample_data_token)
            sensor_name = sample_data["channel"]
            data_file_path = Path(self.nusc.dataroot) / sample_data["filename"]
            intrinsics = self.nusc.get(
                "calibrated_sensor", sample_data["calibrated_sensor_token"])["camera_intrinsic"]
            intrinsics = np.hstack((intrinsics, np.zeros((3, 1))))
            dets = self.camera_inference.predict(data_file_path, intrinsics)
            rotation_correction_matrix = self._get_rotation_correction_matrix(
                sample_data)

            sizes = []
            centers = []
            quaternions = []
            class_ids = []

            for det in dets:
                rotation_matrix = Rotation.from_euler(
                    "y", det["ry"], degrees=False).as_matrix()
                rotation_matrix = rotation_correction_matrix @ rotation_matrix
                rotation_xyzw = Rotation.from_matrix(
                    rotation_matrix).as_quat()[0]

                cls_id = det["cls_id"]
                if self.camera_inference.class_names[cls_id].lower() in class_to_id.keys():
                    cls_id = class_to_id[self.camera_inference.class_names[cls_id].lower(
                    )]
                else:
                    cls_id = len(class_ids) + cls_id

                class_ids.append(cls_id)
                quaternions.append(rr.Quaternion(xyzw=rotation_xyzw))
                sizes.append(
                    [det["dimension"][2], det["dimension"][0], det["dimension"][1]])
                centers.append([det["location"][0], det["location"]
                               [1] - det["dimension"][0]/2, det["location"][2]])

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
        calibrated_sensor = self.nusc.get(
            "calibrated_sensor", sample_data["calibrated_sensor_token"])
        extrinsics = np.eye(4)
        extrinsics[:3, :3] = Rotation.from_quat(
            calibrated_sensor["rotation"], scalar_first=True).as_matrix()
        extrinsics[:3, 3] = calibrated_sensor["translation"]
        z_vector_world = extrinsics[:3, 2]
        norm = np.linalg.norm(z_vector_world)
        rot_x = -np.arcsin(z_vector_world[2] / norm)
        bbox_rotation_correction = Rotation.from_euler("x", rot_x).as_matrix()
        return bbox_rotation_correction,

    def _get_point_colors(self, annotations, instance_classes, ego_pose, points):
        """
        Assigns colors to points based on their belonging to annotated boxes.
        Args:
            annotations (list): List of annotation dictionaries, each containing box attributes.
            instance_classes (list): List of class names corresponding to each annotation.
            ego_pose (dict): Dictionary containing the ego vehicle's pose information.
            points (np.ndarray): Nx3 array of points to be colored.
        Returns:
            list: List of colors corresponding to each point.
        """

        boxes = []
        box_classes = []
        # Get box attributes
        for i, ann in enumerate(annotations):
            box_center, box_quat = self.transform_to_ego(ann, ego_pose)
            box_size = ann["size"]
            box_size = [box_size[1], box_size[0], box_size[2]]
            box = nuscenes.Box(center=box_center,
                               size=box_size, orientation=box_quat)
            boxes.append(box)
            box_classes.append(self.classes.index(instance_classes[i]))

        # Extract box attributes in a vectorized format
        box_centers = np.array([box.center for box in boxes])  # Mx3
        box_sizes = np.array([box.wlh for box in boxes]
                             ) / 2  # Mx3 (half-extents)
        # Mx3x3 (inverse rotation matrices)
        box_rotations = np.array([box.rotation_matrix for box in boxes])

        # Translate points to the local coordinates of each box
        translated_points = points[:, np.newaxis, :] - \
            box_centers[np.newaxis, :, :]  # NxMx3

        # Rotate points into the box's local coordinate system
        local_points = np.einsum(
            'nmj,mjk->nmk', translated_points, box_rotations)  # NxMx3

        # Check if points are within the half-extents of each box
        # NxM boolean array
        inside = np.all(np.abs(local_points) <=
                        box_sizes[np.newaxis, :, :], axis=2)

        # Assign classes based on the first box a point belongs to
        # Default to class 0 for points outside all boxes
        class_labels = np.zeros(len(points), dtype=int)
        for box_idx, box_class in enumerate(box_classes):
            class_labels[inside[:, box_idx]] = box_class

        class_labels = [self.classes[int(i)] for i in class_labels]
        colors = [self.colormap[color] for color in class_labels]
        return colors

    def transform_to_ego(self, annotation, ego_pose_record):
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
        center_in_ego = np.array(
            annotation['translation']) - np.array(ego_pose_record['translation'])
        center_in_ego = np.dot(ego_quat.rotation_matrix.T, center_in_ego)
        quat_in_ego = Quaternion(
            ego_pose_record['rotation']).inverse*Quaternion(annotation['rotation'])
        return center_in_ego, quat_in_ego

    def nuscene_sensor_names(self, nusc: nuscenes.NuScenes, scene_name: str) -> list[str]:
        """Return all sensor names in the scene."""

        sensor_names = set()

        scene = next(s for s in nusc.scene if s["name"] == scene_name)
        first_sample = nusc.get("sample", scene["first_sample_token"])
        for sample_data_token in first_sample["data"].values():
            sample_data = nusc.get("sample_data", sample_data_token)
            if sample_data["sensor_modality"] == "camera":
                current_camera_token = sample_data_token
                while current_camera_token != "":
                    sample_data = nusc.get("sample_data", current_camera_token)
                    sensor_name = sample_data["channel"]
                    sensor_names.add(sensor_name)
                    current_camera_token = sample_data["next"]

        # For a known set of cameras, order the sensors in a circle.
        ordering = {
            "CAM_FRONT_LEFT": 0,
            "CAM_FRONT": 1,
            "CAM_FRONT_RIGHT": 2,
            "CAM_BACK_RIGHT": 3,
            "CAM_BACK": 4,
            "CAM_BACK_LEFT": 5,
        }
        return sorted(list(sensor_names), key=lambda sensor_name: ordering.get(sensor_name, float("inf")))

    def convert_annotations_to_dict(self, annotations) -> dict:

        annotations_dict = {}
        for annotation in annotations:
            sample_token = annotation["sample_token"]
            if sample_token not in annotations_dict:
                annotations_dict[sample_token] = []
            annotations_dict[sample_token].append(annotation)

        return annotations_dict
    
    def convert_instances_to_dict(self, instances) -> dict:

        instances_dict = {}
        for instance in instances:
            token = instance["token"]
            instances_dict[token] = instance

        return instances_dict
    
class mapVisualizer:
    def __init__(self, 
                    data_root: str):
            #self.camera_inference = camera_inference
            self.cameras = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
                            "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"]
            self.classes = ["Other", "Barrier", "Traffic_Cone", "Construction_Barrier", "Construction_Vehicle",
                            "Truck", "Bus", "Trailer", "Car", "Pedestrian", "Motorcycle", "Bicycle", "Scooter", "Tram"]
            self.colormap = get_colormap()
            self.colormap["Other"] = (255, 255, 255)

    def get_blueprint(self) -> rr.blueprint.Blueprint:
        blueprint = rrb.Blueprint(
                        rrb.MapView(
                            origin="/world/ego_vehicle",
                            name="MapView",
                            zoom=rrb.archetypes.MapZoom(12.0),
                            background=rrb.archetypes.MapBackground(
                                rrb.components.MapProvider.OpenStreetMap),
                        )
        )
        return blueprint
    def log_ego_pose(self, scene_name: str, nusc) -> None:
        scene = next(s for s in nusc.scene if s["name"] == scene_name)
        ego_trajectory_lat_lon = []

        sample = nusc.get("sample", scene["first_sample_token"])
        sample_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        while sample["next"] != "":
            sample = nusc.get("sample", sample["next"])
            sample_data = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
            position_lat_lon = utm.to_latlon(
                ego_pose["translation"][0], ego_pose["translation"][1], 32, "N")
            ego_trajectory_lat_lon.append(position_lat_lon)
        rr.set_time_seconds(timeline="timestamp",seconds=0.0)
        rr.log(
                f"world/ego_vehicle/trajectory/{scene_name}",
                rr.GeoLineStrings(lat_lon=ego_trajectory_lat_lon,
                                  radii=rr.Radius.ui_points(3.0), colors=(0,101,189)),
            )
    
    def log_ego_pose_json(self,ego_pose_json) -> None:
        ego_trajectory_lat_lon = []
        try:
            with open(ego_pose_json, 'r') as f:
            
                scene_ego_pose= json.load(f)
        except:
            return
        for ego_pose in scene_ego_pose:
            position_lat_lon = utm.to_latlon(
                ego_pose["translation"][0], ego_pose["translation"][1], 32, "N")
            ego_trajectory_lat_lon.append(position_lat_lon)
        rr.set_time_seconds(timeline="timestamp",seconds=0.0)
        scene_name = ego_pose_json.split("/")[-3]
        rr.log(
                f"world/ego_vehicle/trajectory/{scene_name}",
                rr.GeoLineStrings(lat_lon=ego_trajectory_lat_lon,
                                  radii=rr.Radius.ui_points(6.0), colors=(0,101,189)),
            )