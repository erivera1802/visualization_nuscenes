from argparse import ArgumentParser
import rerun as rr
import os
from src.visualization import mapVisualizer
from nuscenes import NuScenes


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
    map_vis = mapVisualizer(
    data_root=dataset_root)
    rr.send_blueprint(map_vis.get_blueprint())
    
    nusc = NuScenes(version=dataset_version, dataroot=dataset_root)
    for scene in nusc.scene:
        scene_token = scene['token']
        scene_name = scene['name']
        print(f"Processing scene: {scene_name} (token: {scene_token})")
        map_vis.log_ego_pose(scene_name=scene_name,nusc=nusc)
    rr.script_teardown(args)


if __name__ == '__main__':
    main()
