# AI Segmentation Repository for MSK Bmode Segmentation of _vastus lateralis_ images

## Getting started
- You'll need to setup a conda environment to reference when running the ML inference. We recomment using miniconda for this, (install instructions [here](https://docs.anaconda.com/miniconda/miniconda-install/)).

- Create a conda environment, and install the requirements to run the note book using the following code (assuming you are in the repo directory)
- This repository requires Python 3.10 or higher.
```
conda create -n <envname>
conda activate <envname>
conda install python
python -m pip install -r requirements.txt
```

## Slicer installation
In order to use the segmentation tool, you'll be running part of this workflow through Slicer. Please download Slicer to your workstation and have the directory where it's installed handy.

## Populating the launch script
use launch_template.sh to get started. You'll need to fill in the following variables (if you're on a Linux workstation)
- path_to_conda_envs
- segmentation_env_name
- slicer_path
- segmentation_repo_path
- input_data_path
- output_nrrd_path
- format_option (your options here are bulksave, manysave, and mat - you will likely use the latter if you've stored your images in a mat file)
- output_segmentations_path

#### an example launch script is shown in the file `launch_example.sh`, and test data can be found in `test_data/examplebmode.mat`.

## formatting your data
- The most streamlined method to format your data would be storing it as a mat file. You will need these three items in one stored struct for this option:
    - `lat` with lateral position in SI units (x axis)
    - `axial` with axial position in SI units (y axis)
    - `images` with all images stored in a 3D array (dimensions: lat x axial x slice)
- please refer to the formatting of `test_data/examplebmode.mat` for additional guidance

Finally, once your data is formatted and the launch script is populated, run this command in your linux terminal:
`bash launch_script.sh`