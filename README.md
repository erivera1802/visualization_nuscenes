# EDGAR Nuscenes visualization
The goal of this repo is to make the visualization of the perception data of EDGAR easier using [Rerun](https://rerun.io/). It supports sequential visualization of camera, lidar and annotation data following the nuScenes format. Additionally, it can run a specified ONNX model (produced by the repo [camera3ddetection](https://gitlab.lrz.de/perception/camera3ddetection) ) on all the camera images and plot the predicted bounding boxes.


## Installation
We use a modified version of the nuscenes-devkit, which you can download here: https://gitlab.lrz.de/av2.0/perception/nuscenes-devkit.
1) Change the nuscenes-devkit path in the conda-env.yml file
2) Create a new conda environment and install all the dependencies by running `conda env create -f conda-env.yml`
3) Activate the environment

## Usage

`python main_vis --data_root <data_root> --scene <scene> --dataset_version <dataset_version> --threshold <threshold>`

Arguments:
- `data_root` : path to a fold3r that contains the visualizable data in nuScenes format (to convert the EDGAR rosbags to nuScenes use: [edgar2nuscenes](https://gitlab.lrz.de/av2.0/data/edgar2nuscenes))
- `scene` : which scene to visualize (eg. *scene-0000*)
- `dataset_version` : dataset version to load (eg. *v1.0-trainval*)
- `camera_onnx` : path to the ONNX model to run on the camera images (optional)
- `threshold` : detection threshold for the ONNX model (default: *0.2*)
- `colorize`: colorize bounding boxes according to object class. It is slow and takes about 1 second per pointcloud
- `show_attributes`: shows the annotation attributes of the instance
- `show_tracking_id`: shows a unique ID for every object in the order of its appearance
- `results_path`: Path to the json file with results in nuscenes format to visualize

## Example
Lidar pointcloud + annotations
![Alt Text](img/rerun_lidar.gif)

Lidar pointcloud + camera image + monocular model predictions by ONNX
![Alt Text](img/rerun_camera.gif)

## Author

This script was developed by **Levi Tempfli**. If you have any questions, issues, or suggestions regarding the code, feel free to reach out at [lev.tempfli@gmail.com](lev.tempfli@gmail.com)
