import torch

def loss_function(inputs,targets,criterion,mask=None):
    loss=criterion(inputs,targets)
    if mask is None:
        return loss.mean()
    else:
        mask_expanded = mask.unsqueeze(-1)  # Shape: [BATCH_SIZE, 128, 1,1]
        mask_expanded = mask_expanded.expand(-1, -1, 3)  # Shape: [BATCH_SIZE, 128, 3]
        masked_loss = (loss * mask_expanded).mean()  # Apply mask and compute mean loss
        return masked_loss
    