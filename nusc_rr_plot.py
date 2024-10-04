import rerun as rr
from nuscenes import nuscenes
import numpy as np
import matplotlib
from pathlib import Path
from nuscenes.eval.detection.utils import category_to_detection_name

def get_blueprint(nusc: nuscenes.NuScenes, scene_name: str) -> rr.blueprint.Blueprint:
    camera_sensor_names = set()

    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    first_sample = nusc.get("sample", scene["first_sample_token"])
    for sample_data_token in first_sample["data"].values():
        sample_data = nusc.get("sample_data", sample_data_token)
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
                origin="world",
                # Default for `ImagePlaneDistance` so that the pinhole frustum visualizations don't take up too much space.
                defaults=[rr.components.ImagePlaneDistance(4.0)],
                # Transform arrows for the vehicle shouldn't be too long.
                overrides={"world/ego_vehicle": [rr.components.AxisLength(5.0)]},
            ),
        rr.blueprint.Grid(*sensor_space_views),
        row_shares=[4, 2],
    )
    return blueprint

def log_nu_scene(nusc: nuscenes.NuScenes, scene_name: str) -> None:
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    current_sample_token = scene["first_sample_token"]
    while current_sample_token != "":
        sample = nusc.get("sample", current_sample_token)

        if current_sample_token == scene['first_sample_token']:
            log_sensor_calibration(sample, nusc)
        
        for sample_data_token in sample["data"].values():
            sample_data = nusc.get("sample_data", sample_data_token)
            if sample_data["sensor_modality"] == "lidar":
                log_ego_pose(sample_data, nusc)
                log_lidar(sample_data, nusc)
            elif sample_data["sensor_modality"] == "camera":
                log_camera(sample_data, nusc)

        log_annotations(sample, nusc)

        current_sample_token = sample["next"]
            

def log_sensor_calibration(sample: dict, nusc: nuscenes.NuScenes) -> None:

    for sample_data_token in sample["data"].values():
        sample_data = nusc.get("sample_data", sample_data_token)
        sensor_name = sample_data["channel"]
        if sample_data["sensor_modality"] not in ["lidar", "camera"]:
            continue
        calibrated_sensor_token = sample_data["calibrated_sensor_token"]
        calibrated_sensor = nusc.get("calibrated_sensor", calibrated_sensor_token)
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

def log_ego_pose(sample_data: dict, nusc: nuscenes.NuScenes) -> None:
    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    rotation_xyzw = np.roll(ego_pose["rotation"], shift=-1)
    rr.set_time_seconds("timestamp", sample_data["timestamp"] * 1e-6)
    rr.log(
        "world/ego_vehicle",
        rr.Transform3D(
            translation=ego_pose["translation"],
            rotation=rr.Quaternion(xyzw=rotation_xyzw),
            from_parent=False,
        )
    )

def log_lidar(sample_data: dict, nusc: nuscenes.NuScenes) -> None:
    cmap = matplotlib.colormaps["turbo_r"]
    norm = matplotlib.colors.Normalize(
        vmin=3.0,
        vmax=75.0,
    )
    
    sensor_name = sample_data["channel"]
    data_file_path = Path(nusc.dataroot) / sample_data["filename"]
    pointcloud = nuscenes.LidarPointCloud.from_file(str(data_file_path))
    points = pointcloud.points[:3].T  # shape after transposing: (num_points, 3)
    point_distances = np.linalg.norm(points, axis=1)
    point_colors = cmap(norm(point_distances))
    
    rr.set_time_seconds("timestamp", sample_data["timestamp"] * 1e-6)
    rr.log(f"world/ego_vehicle/{sensor_name}", rr.Points3D(points, colors=point_colors))

def log_camera(sample_data: dict, nusc: nuscenes.NuScenes) -> None:
    sensor_name = sample_data["channel"]
    rr.set_time_seconds("timestamp", sample_data["timestamp"] * 1e-6)
    data_file_path = Path(nusc.dataroot) / sample_data["filename"]
    if data_file_path.exists():
        rr.log(f"world/ego_vehicle/{sensor_name}/img", rr.EncodedImage(path=data_file_path))

def log_annotations(sample: dict, nusc: nuscenes.NuScenes) -> None:
    ann_tokens = sample["anns"]
    sizes = []
    centers = []
    quaternions = []
    class_ids = []
    label_to_id = {}
    for ann_token in ann_tokens:
        ann = nusc.get("sample_annotation", ann_token)
        class_name =  category_to_detection_name(ann["category_name"])
        if class_name not in label_to_id.keys():
            label_to_id[class_name] = len(label_to_id)
        class_ids.append(label_to_id[class_name])
        rotation_xyzw = np.roll(ann["rotation"], shift=-1)  # go from wxyz to xyzw
        width, length, height = ann["size"]
        sizes.append((length, width, height))  # x, y, z sizes
        centers.append(ann["translation"])
        quaternions.append(rr.Quaternion(xyzw=rotation_xyzw))

    rr.set_time_seconds("timestamp", sample["timestamp"] * 1e-6)
    rr.log(
        "world/lidar_pred_labels",
        rr.Boxes3D(
            sizes=sizes,
            centers=centers,
            quaternions=quaternions,
            class_ids=class_ids,
            fill_mode=rr.components.FillMode.Solid,

        ),
    )