from argparse import ArgumentParser
import rerun as rr
import os
from src.visualization import mapVisualizer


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
    
    
    for scene in os.listdir(dataset_root):
        ego_pose_json = os.path.join(dataset_root,scene,dataset_version,"ego_pose.json")
        map_vis.log_ego_pose_json(ego_pose_json)
    rr.script_teardown(args)


if __name__ == '__main__':
    main()
