from argparse import ArgumentParser
from nuscenes import nuscenes
import rerun as rr
import nusc_rr_plot

def main():
    parser = ArgumentParser(description='Scene visualization')
    parser.add_argument('--data_root', type=str, required=True, help='Dataset to visualize')
    parser.add_argument('--scene', type=str, required=True, help='Scene to visualize')
    parser.add_argument('--dataset_version', type=str, default='v1.0-trainval', help='Output directory')

    rr.script_add_args(parser)
    args = parser.parse_args()
    dataset_root = args.data_root
    scene = args.scene
    dataset_version = args.dataset_version

    nusc = nuscenes.NuScenes(version=dataset_version, dataroot=dataset_root, verbose=True)
    
    blueprint = nusc_rr_plot.get_blueprint(nusc, scene)

    rr.script_setup(args, "rerun_nusc_visualization", default_blueprint=blueprint)

    nusc_rr_plot.log_nu_scene(nusc, scene)

    rr.script_teardown(args)


if __name__ == '__main__':
    main()