import os
import numpy as np
from pathlib import Path
import nrrd
from typing import List, Dict
import logging
import json
from nrrd_to_dataset import SegmentationDataset, create_segmentation_dataloader
import torchvision.transforms as transforms

def find_segmentation_files(json_path, base_dir=""):
    """
    Scans through the directory structure to find all Segmentation.seg.nrrd files
    that are located in manual_segmentation subfolders.
    
    Returns:
        List of dictionaries containing file paths and metadata
    """
    # Setup logging
    logging.basicConfig(level=logging.INFO, filename='logging.txt')
    logger = logging.getLogger(__name__)

    # Extract list from JSON with data
    json_dict = json_extractor(json_path)
    patient_path_list = []
    patient_segmentation_data = []
    patient_segmentation_header = []
    raw_image_data = []
    raw_image_header = []
    for d in json_dict:
        patient = d['patient_scan']
        # acq = d['angle_acq']
        # patient_path = os.path.join(base_dir, patient, acq)
        patient_path = os.path.join(base_dir, patient)
        patient_path_list.append(patient_path)

    manual_seg = 'manual_segmentation'
    for data_path in patient_path_list:
        for acq_path in os.listdir(data_path):
            # add every path in and then check if file exists
            final_path = os.path.join(data_path, acq_path, manual_seg)
            try:
                for subject_dir in Path(final_path).iterdir():
                    if not subject_dir.is_dir():
                        continue
                    logger.info(f"Scanning subject directory: {subject_dir}")
                    seg_file = os.path.join(subject_dir, "Segmentation.seg.nrrd")
                    seg_file_2 = os.path.join(subject_dir, "Segmentation.seg.nrrd")
                    raw_image_file = os.path.join(subject_dir, "MyNewVolume.nrrd")
                    if Path(seg_file).exists() and Path(raw_image_file).exists():
                        logging.info(f'Logging info for: {subject_dir.name}')
                        readdata, header = nrrd.read(seg_file)
                        raw_image, raw_header = nrrd.read(raw_image_file)
                        patient_segmentation_data.append(readdata)
                        patient_segmentation_header.append(header)
                        raw_image_data.append(raw_image)
                        raw_image_header.append(raw_header)
                    elif Path(seg_file_2).exists() and Path(raw_image_file).exists():
                        logging.info(f'Logging info for: {subject_dir.name}')
                        readdata, header = nrrd.read(seg_file_2)
                        raw_image, raw_header = nrrd.read(raw_image_file)
                        patient_segmentation_data.append(readdata)
                        patient_segmentation_header.append(header)
                        raw_image_data.append(raw_image)
                        raw_image_header.append(raw_header)
            except:
                logger.info(f"Could not find segementation folder for {acq_path}")
    
    logger.info(f"Scan complete. Found {len(patient_segmentation_data)} segmentation files.")
    return patient_segmentation_data, patient_segmentation_header, raw_image_data, raw_image_header

def numpy_to_pytorch(segmentation_data_all, img_data_all):
    final_segmentation_list = []
    final_img_list = []
    for segmentation_data,img_data in zip(segmentation_data_all, img_data_all):
        segmentation_data = np.array(segmentation_data).transpose(1, 0, 2)
        final_segmentation_list.append(segmentation_data)
        img_data = np.array(img_data).transpose(1, 0, 2)
        final_img_list.append(img_data)
    final_segmentation_list = np.array(final_segmentation_list)
    final_img_list = np.array(final_img_list)
    
    transform = transforms.Compose([
        transforms.Pad((0,0,1,1)),
        transforms.CenterCrop((192,96))
        ])
    
    
    
    dataset = SegmentationDataset(final_segmentation_list, final_img_list, transform=transform)
    train_loader, val_loader, test_loader = create_segmentation_dataloader(dataset)
    
    return train_loader, val_loader, test_loader
    

def main():
    """
    Main function to execute the file search and save results
    """
    json_path = 'patient_data.json'
    # Find all segmentation files
    segmentation_data, segmentation_header, img_data, img_header = find_segmentation_files(json_path)
    train_loader, val_loader, test_loader = numpy_to_pytorch(segmentation_data, img_data)
    
    return train_loader, val_loader, test_loader

def json_extractor(json_path):
    with open(json_path) as f:
        json_data = json.load(f)
    return json_data

if __name__ == "__main__":
    main()
