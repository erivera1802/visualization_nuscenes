from argparse import ArgumentParser
from nuscenes import nuscenes
import rerun as rr
import nusc_rr_plot

def main():
    parser = ArgumentParser(description='Scene visualization')
    parser.add_argument('--data_root', type=str, required=True, help='Dataset to visualize')

    rr.script_add_args(parser)
    args = parser.parse_args()

    dataset_root = args.data_root
    dataset_version = 'v1.0-test'
    scene = 'muenchen_bag'
    nusc = nuscenes.NuScenes(version=dataset_version, dataroot=dataset_root, verbose=True)
    
    blueprint = nusc_rr_plot.get_blueprint(nusc, scene)

    rr.script_setup(args, "rerun_nusc_visualization", default_blueprint=blueprint)

    nusc_rr_plot.log_nu_scene(nusc, scene)

    rr.script_teardown(args)


if __name__ == '__main__':
    main()