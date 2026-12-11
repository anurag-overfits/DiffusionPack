from BPP_experiments.trainer import train
import torch 
import torch.nn as nn 
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from BPP_experiments.data import *
from BPP_experiments.models.diffusion import *
from BPP_experiments.models.model_DiT import CuboidDiTDenoiser
from BPP_experiments.models.config import DiTConfig
from BPP_experiments.losses import loss_function
from functools import partial
import os,yaml

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

BATCH_SIZE=8192
DEVICE='cuda'
NUM_TRAINING_STEPS=500
NUM_EPOCHS=650
LEARNING_RATE=8e-5
model_name="DiT"
steps_per_validation=1000
use_ema=False
step_start_ema=1
update_ema_every=20
use_amp=True
early_stopper_patience=10
wandb_log=True

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--train", required=True, help="training set .pickle")
_ap.add_argument("--val", default=None, help="validation set .pickle (default: the training set)")
_ap.add_argument("--out-dir", default="ckpt", help="folder in which the run folder is created")
_ap.add_argument("--run-name", default=f"DiT_BS_{BATCH_SIZE}_EPOCHS_{NUM_EPOCHS}")
_ap.add_argument("--resume", default=None, help="checkpoint .pth to start from")
_ap.add_argument("--no-wandb", action="store_true")
_args = _ap.parse_args()
wandb_log = not _args.no_wandb
load_pretrained_ckpt = _args.resume is not None
checkpoint_path = os.path.abspath(_args.resume) if _args.resume else ""
run_name = _args.run_name
shuffle_dataset=False # False if you want training to be done in increasing order of seq_len
RANDOM_LENGTH=False


file_train_path = os.path.abspath(_args.train)
file_val_path = os.path.abspath(_args.val or _args.train)

loss_fn=val_loss_fn=loss_function
steps_till_summary=30
model_dir = os.path.join(os.path.abspath(_args.out_dir), run_name)
steps_till_checkpoint=10000
clip_grad=True

train_dataset=CuboidDataset(file_train_path,shuffle_dataset=shuffle_dataset,random_length=RANDOM_LENGTH,weighted_probs=False)
val_dataset=CuboidDataset(file_val_path,random_length=RANDOM_LENGTH,weighted_probs=False)
g_cuda = torch.Generator(device=DEVICE)

collate_function=partial(collate_fn,fixed_length=-1)
train_loader=DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=shuffle_dataset, collate_fn=collate_function,num_workers=4)
val_loader=DataLoader(dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_function,num_workers=4)
noise_scehduler=DDPM(generator=g_cuda,schedule="cosine",num_training_steps=NUM_TRAINING_STEPS)

criterion=nn.MSELoss(reduction='none')

# model_config=Denoiser_config_large_2()
model_config=DiTConfig(d_model=512)
# model=Denoiser(config=model_config)
model=CuboidDiTDenoiser(config=model_config)
model.to(DEVICE) 
model.compile()
if load_pretrained_ckpt:
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}, starting from scratch.")
optimizer=torch.optim.Adam(params=model.parameters(),lr=LEARNING_RATE)


wandb_config = {
    "project": "DiffusionPack",
    "name": run_name,
    
    # Model + training settings
    "model_name": model_name,
    "seed": SEED,
    "model_config": model_config.__dict__,  # will also be saved to YAML separately
    "device": DEVICE,
    "use_amp": use_amp,
    "use_ema": use_ema,
    "step_start_ema": step_start_ema,
    "update_ema_every": update_ema_every,
    "clip_grad": clip_grad,

    # Training hyperparameters
    "epochs": NUM_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "num_training_steps": NUM_TRAINING_STEPS,
    "early_stopper_patience": early_stopper_patience,
    "steps_till_summary": steps_till_summary,
    "steps_till_checkpoint": steps_till_checkpoint,
    "steps_per_validation": steps_per_validation,

    # Dataset settings
    "file_train_path": file_train_path,
    "file_val_path": file_val_path,
    "shuffle_dataset": shuffle_dataset,
    "collate_fixed_length": -1,
    "train_dataset_random_length": RANDOM_LENGTH,
    "val_dataset_random_length": RANDOM_LENGTH,
    "weighted_probs": False,

    # Diffusion noise scheduler
    "noise_schedule": "cosine",
    "noise_scheduler_steps": NUM_TRAINING_STEPS,

    # Misc
    "run_name": run_name,
    "model_dir": model_dir,
}


os.makedirs(model_dir, exist_ok=True)
config_path = os.path.join(model_dir, "config.yaml")

# Combine wandb_config and model config
full_config = dict(wandb_config)
full_config["model_config"] = model_config.__dict__

with open(config_path, "w") as f:
    yaml.dump(full_config, f)


train(model=model, train_dataloader=train_loader,
      epochs=NUM_EPOCHS, steps_til_summary=steps_till_summary,
      model_dir=model_dir,loss_fn=loss_fn,criterion=criterion,steps_til_checkpoint=steps_till_checkpoint,
      steps_per_validation=steps_per_validation,use_ema=use_ema,
      val_dataloader=val_loader,clip_grad=clip_grad,
      val_loss_fn=val_loss_fn, optimizer=optimizer, use_amp=use_amp,NUM_TRAINING_STEPS=NUM_TRAINING_STEPS
      ,noise_scheduler=noise_scehduler,DEVICE=DEVICE,wandb_log=wandb_log,wandb_config=wandb_config)

print("Finished Training")