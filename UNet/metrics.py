import numpy as np
import torch

def dice_coefficent(y_true, y_pred, smooth=1e-8):

    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    
    # Calculate intersection and unions
    intersection = np.sum(y_true_f * y_pred_f)
    union = np.sum(y_true_f) + np.sum(y_pred_f)
    
    dice = (2. * intersection + smooth) / (union + smooth)
    
    return dice


def dice(true, pred):
    total_dice = 0
    for i in range(len(pred)):
        total_dice += dice_coefficent(np.array(true),np.array(pred))
    return total_dice/len(pred)