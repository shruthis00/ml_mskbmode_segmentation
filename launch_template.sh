#!/bin/bash

date
hostname
# activate conda environment
source path_to_conda_envs segmentation_env_name
cd slicer_path

# generate nrrds for each volume
./Slicer --python-script 'segmentation_repo_path/rawfile_IQ_to_nrrd.py' input_data_path output_nrrd_path format_option --no-splash --no-main-window

# then start segmentation
cd segmentation_repo_path/UNet/
python unet_inference.py --raw_file 'output_nrrd_path' --output 'output_segmentations_path' --images --model 'segmentation_repo_path/UNet_cuda_1.pt'
date
