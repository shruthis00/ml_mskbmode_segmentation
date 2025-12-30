import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Tuple, List
import torchvision.transforms as transforms

class SegmentationDataset(Dataset):
    def __init__(
        self, images, segmentations, transform=None):
        self.images = []
        self.segmentations = []
        self.transform = transform
        
        for img, seg in zip(images, segmentations):
            for i in range(img.shape[0]):
                self.images.append(img[i])
                self.segmentations.append(seg[i])
        images = np.clip(images, -35, 5)
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):

        image = self.images[idx]
        segmentation = self.segmentations[idx]
        
        image = image.astype(np.float32)
        segmentation = segmentation.astype(np.float32)
        
        image_tensor = torch.from_numpy(image).unsqueeze(0)
        segmentation_tensor = torch.from_numpy(segmentation).unsqueeze(0)
        
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)
            segmentation_tensor = self.transform(segmentation_tensor)
            
        return image_tensor, segmentation_tensor

def create_segmentation_dataloader(dataset, batch_size=32):

    # Split into train, validation, test sets (70/10/20 split)
    train_size = int(0.7 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    return train_loader, val_loader, test_loader