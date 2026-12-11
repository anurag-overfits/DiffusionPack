import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
import einops #type: ignore
from einops import rearrange #type: ignore
import ipdb
from BPP_experiments.config import color_to_index, COLORS_CUBOIDS
from BPP_experiments.util import plot_cuboids_pretty_plotly
    

class DDPM:
    def __init__(self,generator, num_training_steps,schedule, beta_start=0.0001, beta_end=0.02):
        if schedule.lower()=="cosine":
            s=0.008
            t = np.linspace(0, num_training_steps, num_training_steps + 1)  # Time steps including T
            f_t = np.cos((t / num_training_steps + s) / (1 + s) * (np.pi / 2)) ** 2
            betas = np.clip(1 - (f_t[1:] / f_t[:-1]), 0, 0.999)  # Compute betas, avoiding extreme values
            self.betas = torch.tensor(betas, dtype=torch.float32)
        else: 
            self.betas=np.linspace(beta_start**0.5,beta_end**0.5,num_training_steps)**2
        self.alphas=1.0-self.betas
        self.prod_alphas=torch.cumprod(torch.tensor(self.alphas),0)

        self.generator=generator
        self.num_training_steps=num_training_steps
        self.time_steps=torch.from_numpy(np.arange(0,num_training_steps)[::-1].copy())

    
    def set_inference_timesteps(self,num_time_steps):
        self.num_inference_steps=num_time_steps
        step_ratio=self.num_training_steps//self.num_inference_steps
        timesteps=(np.arange(0,self.num_inference_steps)*step_ratio).round()[::-1].copy()
        self.time_steps=torch.from_numpy(timesteps)

    def get_previous_time_step(self,time_step):
        prev_time_step=time_step-(self.num_training_steps//self.num_inference_steps)
        return prev_time_step


    def step(self, time_step, noisified_image,predicted_noise, dimensions,guide,cost_function,**kwargs):
        with torch.no_grad():
            prev_t=self.get_previous_time_step(time_step)
            alpha_prod_t=self.prod_alphas[time_step]
            alpha_prod_t_prev=self.prod_alphas[prev_t] if prev_t>=0 else torch.tensor(1.0)

            beta_prod_t = 1 - alpha_prod_t
            beta_prod_t_prev = 1 - alpha_prod_t_prev
            current_alpha_t = alpha_prod_t / alpha_prod_t_prev
            current_beta_t = 1 - current_alpha_t
            pred_original_sample = (noisified_image - beta_prod_t ** (0.5) * predicted_noise) / alpha_prod_t ** (0.5)
            if kwargs.get("clipping",False):
                min_clip = kwargs.get("clip_min", 0)
                max_clip = kwargs.get("clip_max", 1)
                pred_original_sample=torch.clamp(pred_original_sample,min_clip,max_clip)

            pred_original_sample_coeff = (alpha_prod_t_prev ** (0.5) * current_beta_t) / beta_prod_t
            current_sample_coeff = current_alpha_t ** (0.5) * beta_prod_t_prev / beta_prod_t

            # Compute predicted previous sample µ_t
            pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * noisified_image
            # Add noise
            variance = 0
            if time_step > 0:
                device = predicted_noise.device
                noise = torch.randn(predicted_noise.shape, generator=self.generator, device=device, dtype=predicted_noise.dtype)
                variance = (self._get_variance(time_step) ** 0.5) * noise   
            # sample from N(mu, sigma) = X can be obtained by X = mu + sigma * N(0, 1)
            # the variable "variance" is already multiplied by the noise N(0, 1)

            pred_prev_sample = pred_prev_sample + variance
        
        return pred_prev_sample


    def add_noise(self, input, time_step):
        alpha_prod = self.prod_alphas.to(device=input.device, dtype=input.dtype)
        time_step = time_step.to(device=input.device)

        sqrt_alpha_prod = alpha_prod[time_step] ** 0.5
        sqrt_alpha_prod = sqrt_alpha_prod.flatten()

        while len(sqrt_alpha_prod.shape) < len(input.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)

        sqrt_one_minus_alpha_prod = (1.0 - alpha_prod[time_step]) ** 0.5
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.flatten()

        while len(sqrt_one_minus_alpha_prod.shape) < len(input.shape):
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)

        # Generate noise with shape (BS, seq_len, 3)
        noise = torch.randn_like(input, device=input.device, dtype=input.dtype)
        # Expand noise to match the input shape (broadcasting across dim=-2)
        noisified_input = (sqrt_alpha_prod * input) + sqrt_one_minus_alpha_prod * noise
        return noisified_input, noise

    
    def _get_variance(self, timestep):
        prev_t = self.get_previous_time_step(timestep)

        alpha_prod_t = self.prod_alphas[timestep]
        alpha_prod_t_prev = self.prod_alphas[prev_t] if prev_t >= 0 else torch.tensor(1.0)
        current_beta_t = 1 - alpha_prod_t / alpha_prod_t_prev
        variance = (1 - alpha_prod_t_prev) / (1 - alpha_prod_t) * current_beta_t
        variance = torch.clamp(variance, min=1e-20)
        return variance
    
    # def guide_gradient_steps(x,guide=None,n_guide_steps=1):
    #     for _ in range(n_guide_steps):
    #         grad_scaled = guide(x)
    #         x = x + grad_scaled
    #     return x


def grid_search_eta(kwargs,SAMPLE_SIZE):
    # hyperparam grid search
    grid_length=SAMPLE_SIZE//kwargs.get("grid_size",16)

    if SAMPLE_SIZE%grid_length!=0:
        raise AssertionError("Sample size should always be divisible by grid length")
        exit(0)

    else:
        etas = torch.linspace(kwargs['eta_start'], kwargs['eta_end'], grid_length)  # (20,)
        # Repeat each eta equally
        repeat_each = SAMPLE_SIZE // grid_length  # number of samples per eta
        eta_tensor = etas.repeat_interleave(repeat_each)  # shape: (BS,)

        # Handle rounding mismatch if BS not divisible by grid_length
        if eta_tensor.numel() < SAMPLE_SIZE:
            eta_tensor = torch.cat([eta_tensor, etas[-1:].repeat(SAMPLE_SIZE - eta_tensor.numel())])

        # Reshape to (BS, 1, 1)
        eta_tensor = eta_tensor.view(SAMPLE_SIZE, 1, 1)

    return eta_tensor