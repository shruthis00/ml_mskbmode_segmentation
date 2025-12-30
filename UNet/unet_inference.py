import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import nrrd
import cv2
import json
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

from model import UNet

class SimpleInferenceDataset(Dataset):
    def __init__(self, raw_data, transform=None):
        self.images = raw_data
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]

        if not torch.is_tensor(image):
            image = torch.from_numpy(image).float()

        if self.transform:
            image = self.transform(image)

        return image.unsqueeze(0)  # Add channel dimension

def postprocess_mask(mask, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return (closed > 127).astype(np.float32)


def load_nrrd_data(raw_file, reorder_dim):
    data, header = nrrd.read(raw_file)
    return np.array(data).transpose(reorder_dim[0], reorder_dim[1], reorder_dim[2]), header

def run_simple_inference(model, dataloader, device):
    model.eval()
    predictions = []

    with torch.no_grad():
        for image in dataloader:
            image = image.to(device)
            output = model(image)
            binary_mask = (output > 0.5).float().squeeze().cpu().numpy()
            processed_mask = postprocess_mask(binary_mask)
            predictions.append(processed_mask)

    return np.stack(predictions)


def save_nrrd_and_images(predictions, raw_data, out_dir, save_images=False,raw_header=None):
    os.makedirs(out_dir, exist_ok=True)
    print(raw_header)
    nrrd.write(os.path.join(out_dir, 'predicted_segmentation.nrrd'), predictions, header=raw_header)

    if save_images:
        for idx, mask in enumerate(predictions):
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(raw_data[idx], cmap='gray')
            plt.title('Original Image')
            plt.axis('off')

            plt.subplot(1, 2, 2)
            plt.imshow(raw_data[idx], cmap='gray')
            plt.imshow(mask, alpha=0.3, cmap='cool')
            plt.title('Segmentation Overlay')
            plt.axis('off')

            plt.savefig(os.path.join(out_dir, f'frame_{idx}.png'), bbox_inches='tight')
            plt.close()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    reorder_dim = [1,0,2]
    raw_data, raw_header = load_nrrd_data(args.raw_file, reorder_dim)

    crop_lat = 96
    crop_axial = 192
    transform = transforms.Compose([
        transforms.Pad((0, 0, 1, 1)),
        transforms.CenterCrop((crop_axial, crop_lat))
    ])

    dataset = SimpleInferenceDataset(raw_data, transform=transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    print(f"Loading model from {args.model}")
    model = UNet()
    model.to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    print("Running inference...")
    predictions = run_simple_inference(model, dataloader, device)

    print(f"Saving predictions to {args.output}")
    raw_header['center_crop']=[crop_lat, crop_axial]
    raw_header['real_size'] = raw_header['sizes']
    
    save_nrrd_and_images(predictions, raw_data, args.output, save_images=args.images, raw_header=raw_header)

    print("Inference complete")


if __name__ == '__main__':
    import os
    parser = argparse.ArgumentParser(description="Simple UNet Inference for NRRD Files")
    parser.add_argument('-rf', '--raw_file', type=str, required=True, help='Raw image NRRD file')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output directory')
    parser.add_argument('-m', '--model', type=str, required=True, help='Model weights file', 
        default= os.getcwd() + '/UNet_cuda_1.pt')
    parser.add_argument('-i', '--images', action='store_true', help='Save overlay images')

    args = parser.parse_args()
    main(args)
