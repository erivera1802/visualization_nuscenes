from argparse import ArgumentParser
from nuscenes import nuscenes
import rerun as rr
import os
from src.visualization import NuscenesVisualizer, mapVisualizer
# from src.camera_inference import CameraInference


def main():
    parser = ArgumentParser(description='Scene visualization')
    parser.add_argument('--data_root', type=str,
                        required=True, help='Dataset to visualize')
    parser.add_argument('--dataset_version', type=str,
                        default='v1.0-trainval', help='Output directory')
    
    rr.script_add_args(parser)
    args = parser.parse_args()
    rr.script_setup(args, "rerun_nusc_visualization", default_blueprint=None)
    dataset_root = args.data_root
    dataset_version = args.dataset_version
    nusc_vis = mapVisualizer(
    data_root=dataset_root)
    rr.send_blueprint(nusc_vis.get_blueprint())
    
    
    for scene in os.listdir(dataset_root):
        try:
            nusc = nuscenes.NuScenes(version=dataset_version,
                                dataroot=os.path.join(dataset_root,scene), verbose=True)
        except:
            continue
        nusc_vis.log_ego_pose(scene, nusc)
    rr.script_teardown(args)


if __name__ == '__main__':
    main()
