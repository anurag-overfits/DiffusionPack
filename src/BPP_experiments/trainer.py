import os
import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
def train(
    model=None,
    train_dataloader=None,
    epochs=None,
    lr=None,
    steps_til_summary=None,
    model_dir=None,
    loss_fn=None,
    criterion=nn.MSELoss(reduction='none'),
    steps_til_checkpoint=None,
    val_dataloader=None,
    clip_grad=False,
    clip_grad_max_norm=1.0,
    val_loss_fn=None,
    optimizer=None,
    steps_per_validation=2,
    use_ema: bool = True,
    ema_decay: float = 0.995,
    step_start_ema: int = 1000,
    update_ema_every: int = 10,
    use_amp=False,
    early_stopper_patience=-1,
    debug=False,
    wandb_log=False,
    NUM_TRAINING_STEPS=1000,
    noise_scheduler=None,
    wandb_config=None,
    DEVICE="cuda"
):  
    if wandb_log:
        import wandb
        print("project name is ", wandb_config['project'])
        run = wandb.init(
            # Set the project where this run will be logged
            project=wandb_config['project'],
            name=wandb_config['name'],
            # Track hyperparameters and run metadata
            config=wandb_config,
        )
        # Initialize the experiment here
    if model is None or train_dataloader is None or epochs is None or loss_fn is None or optimizer is None:
        raise ValueError("Model, dataloader, epochs, loss_fn, and optimizer are required arguments.")

    # Directories and logging setup
    os.makedirs(model_dir, exist_ok=True)
    summary_writer = SummaryWriter(log_dir=model_dir) if not debug else None

    # EMA setup
    if use_ema:
        ema_model = torch.optim.swa_utils.AveragedModel(model)
    else:
        ema_model = None

    # AMP setup
    scaler = torch.amp.GradScaler("cuda",enabled=use_amp)

    # Early stopping setup
    best_val_loss = float('inf')
    early_stopping_counter = 0

    global_step = 0
    print("Total number of steps ",(len(train_dataloader)*epochs))
    for epoch in range(epochs):
        model.train()
        epoch_start_time = time.time()

        for batch_idx, (centroids,dimensions,batch_mask) in enumerate(train_dataloader):
            global_step += 1
            # print("global step is ",global_step )   
            # Move batch to device
            centroids=centroids.to(DEVICE)
            dimensions=dimensions.to(DEVICE)
            batch_mask=batch_mask.to(DEVICE)
            t=torch.randint(0,NUM_TRAINING_STEPS,(centroids.shape[0],)).to(DEVICE)
            noisy_centroids,noise=noise_scheduler.add_noise(centroids,t)

            optimizer.zero_grad()

            # Mixed precision training
            with torch.amp.autocast("cuda",enabled=use_amp,dtype=torch.float16):
                noise_pred = model(noisy_centroids,dimensions,t)
                if batch_mask is not None:
                    loss = loss_fn(noise, noise_pred,criterion,mask=batch_mask)
                else:
                    loss = loss_fn(noise, noise_pred,criterion,mask=batch_mask)

            scaler.scale(loss).backward()

            # Gradient clipping
            if clip_grad:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_max_norm)

            scaler.step(optimizer)
            scaler.update()

            # Update EMA
            if use_ema and global_step >= step_start_ema and global_step % update_ema_every == 0:
                ema_model.update_parameters(model)

            # Log training summary
            if steps_til_summary and global_step % steps_til_summary == 0:
                if summary_writer:
                    summary_writer.add_scalar('train/loss', loss.item(), global_step)

            if wandb_log:
                wandb.log({'train_loss': loss.item(), 'global_step': global_step})

            # Save checkpoint
            if steps_til_checkpoint and global_step % steps_til_checkpoint == 0:
                checkpoint_path = os.path.join(model_dir, f'model_step_{global_step}.pth')
                torch.save(model.state_dict(), checkpoint_path)
                if use_ema:
                    torch.save(ema_model.state_dict(), checkpoint_path.replace("model", "ema_model"))

            # Validation
            if val_dataloader and global_step % steps_per_validation == 0:
                val_loss = evaluate(model, val_dataloader, val_loss_fn or loss_fn,criterion,noise_scheduler,DEVICE,NUM_TRAINING_STEPS,use_amp=use_amp)
                if summary_writer:
                    summary_writer.add_scalar('val/loss', val_loss, global_step)

                if wandb_log:
                    wandb.log({'val_loss': val_loss, 'global_step': global_step})

                # Early stopping logic
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    early_stopping_counter = 0

                    # Save the best model
                    checkpoint_path = os.path.join(model_dir, 'best_model.pth')
                    torch.save(model.state_dict(), checkpoint_path)
                    local_checkpoint_path=Path(checkpoint_path)
                    checkpoint_artifact = wandb.Artifact(
                    name=f"best_model",
                    type="model",
                    description="Saving best_model",
                    )
                    checkpoint_artifact.add_file(str(local_checkpoint_path))
                    wandb.log_artifact(checkpoint_artifact)
                    
                    if use_ema:
                        torch.save(ema_model.state_dict(), checkpoint_path.replace("model", "ema_model"))
                else:
                    early_stopping_counter += 1

                if early_stopper_patience > 0 and early_stopping_counter >= early_stopper_patience:
                    print("Early stopping triggered.")
                    return

        # End of epoch logging
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch {epoch + 1}/{epochs} completed in {epoch_time:.2f}s")

    print("Training complete.")
    wandb.finish()


def evaluate(model, dataloader, loss_fn,criterion,noise_scheduler,DEVICE="cuda", NUM_TRAINING_STEPS=1000, use_amp=False):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for centroids, dimensions,batch_mask in dataloader:

            centroids=centroids.to(DEVICE)
            dimensions=dimensions.to(DEVICE)
            batch_mask=batch_mask.to(DEVICE)
            # getting the position and dimensions
            t=torch.randint(0,NUM_TRAINING_STEPS,(centroids.shape[0],)).to(DEVICE)
            noisy_positions,noise=noise_scheduler.add_noise(centroids,t)
            with torch.amp.autocast("cuda",enabled=use_amp):
                noise_pred = model(noisy_positions,dimensions,t)
                if batch_mask is not None:
                    loss = loss_fn(noise, noise_pred,criterion,mask=batch_mask)
                else:
                    loss = loss_fn(noise, noise_pred,criterion)
            total_loss += loss.item()
    model.train() 
  
    return total_loss / len(dataloader)
