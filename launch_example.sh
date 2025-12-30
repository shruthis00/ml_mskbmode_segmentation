#!/bin/bash

date
hostname
# source /hpc/group/ultrasound/ss1294/miniconda3/bin/activate timuscle_env
cd /hpc/group/ultrasound/ss1294/Slicer-5.8.1-linux-amd64/
# generate nrrds for each volume
./Slicer --python-script 'repo_path/image_to_nrrd.py' repo_path/test_data/examplebmode_mat.mat repo_path/test_data/examplebmode_mat/manual_segmentation/MyNewVolume.nrrd "mat" --no-splash --no-main-window

# then start segmentation
cd repo_path/UNet/
python unet_inference.py --raw_file 'repo_path/test_data/examplebmode_mat/manual_segmentation/MyNewVolume.nrrd' --output 'repo_path/test_data/examplebmode_mat/manual_segmentation/' --images --model 'repo_path/UNet_cuda_1.pt'