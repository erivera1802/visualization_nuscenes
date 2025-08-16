from argparse import ArgumentParser
from nuscenes import nuscenes
import rerun as rr
from src.visualization import NuscenesVisualizer
# from src.camera_inference import CameraInference


def main():
    parser = ArgumentParser(description='Scene visualization')
    parser.add_argument('--data_root', type=str,
                        required=True, help='Dataset to visualize')
    parser.add_argument('--scene', type=str, required=True,
                        help='Scene to visualize')
    parser.add_argument('--dataset_version', type=str,
                        default='v1.0-trainval', help='Output directory')
    parser.add_argument('--camera_onnx', type=str,
                        help='Path to camera onnx model')
    parser.add_argument('--threshold', type=float, default=0.35,
                        help='Threshold for object detection')
    parser.add_argument('--colorize', action='store_true',
                        help='Colorize objects')
    parser.add_argument('--show_attributes', action='store_true',
                        help='Show object attributes')
    parser.add_argument('--show_tracking_id', action='store_true',
                        help='Show tracking ID')
    parser.add_argument('--sweeps', action='store_true',
                        help='True if you want to visualize sweeps')
    parser.add_argument('--results_file', default=None, type=str,
                        help='Path to results file')
    parser.add_argument('--results_folder', type=str, default=None,
                        help='Path to folder with results files for comparison')
    
    rr.script_add_args(parser)
    args = parser.parse_args()
    dataset_root = args.data_root
    scene = args.scene
    dataset_version = args.dataset_version
    colorize = args.colorize
    show_attributes = args.show_attributes
    show_tracking_id = args.show_tracking_id
    sweeps = args.sweeps
    threshold = args.threshold
    results_file = args.results_file

    nusc = nuscenes.NuScenes(version=dataset_version,
                             dataroot=dataset_root, verbose=True)

    # camera_inference = None
    # if args.camera_onnx is not None:
    #     camera_inference = CameraInference(args.camera_onnx, args.threshold)

    nusc_vis = NuscenesVisualizer(
        nusc,
        data_root=dataset_root, 
        #camera_inference, 
        colorize=colorize, 
        show_attributes=show_attributes,
        show_tracking_id=show_tracking_id,
        sweeps=sweeps,
        threshold=threshold,
        results_file=results_file,
        results_folder=args.results_folder
        )

    rr.script_setup(args, "rerun_nusc_visualization", default_blueprint=None)
    rr.send_blueprint(nusc_vis.get_blueprint(scene))
    nusc_vis.log_scene(scene)

    rr.script_teardown(args)


if __name__ == '__main__':
    main()
