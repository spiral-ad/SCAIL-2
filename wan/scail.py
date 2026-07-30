# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import logging
import math
import os
import random
import sys
import types
from contextlib import contextmanager
from functools import partial

import numpy as np
import torch
import kornia
import torch.cuda.amp as amp
import torch.distributed as dist
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from tqdm import tqdm
from einops import rearrange
from safetensors.torch import load_file
import gc

from .distributed.fsdp import shard_model
from .modules.clip import CLIPModel
from .modules.model_scail import SCAILModel
from .modules.model_scail2 import SCAIL2Model
from .modules.t5 import T5EncoderModel
from .modules.vae import WanVAE
from .utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from .utils.lora import fuse_lora_with_diff_b
from .utils.rolling_history import (
    build_clean_history_mask,
    latent_frames_for_pixel_overlap,
    latent_span_for_pixel_segment,
    select_next_rolling_history,
)
from .utils.scail_utils import extract_and_compress_mask_to_latent

class SCAIL2Pipeline:

    def __init__(
        self,
        config,
        checkpoint_dir,
        scail_safetensors_path, 
        scail_config_path="./config.json",
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
        init_on_cpu=True,
        lora_path=None,
        lora_alpha=None,
    ):
        r"""
        Initializes the image-to-video generation model components.

        Args:
            config (EasyDict):
                Object containing model parameters initialized from config.py
            checkpoint_dir (`str`):
                Path to directory containing model checkpoints
            device_id (`int`,  *optional*, defaults to 0):
                Id of target GPU device
            rank (`int`,  *optional*, defaults to 0):
                Process rank for distributed training
            t5_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for T5 model
            dit_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for DiT model
            use_usp (`bool`, *optional*, defaults to False):
                Enable distribution strategy of USP.
            t5_cpu (`bool`, *optional*, defaults to False):
                Whether to place T5 model on CPU. Only works without t5_fsdp.
            init_on_cpu (`bool`, *optional*, defaults to True):
                Enable initializing Transformer Model on CPU. Only works without FSDP or USP.
        """
        self.device = torch.device(f"cuda:{device_id}")
        self.config = config
        self.rank = rank
        self.use_usp = use_usp
        self.t5_cpu = t5_cpu
        self.lora_path = lora_path
        self.lora_alpha = lora_alpha

        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype

        shard_fn = partial(shard_model, device_id=device_id)
        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device('cpu'),
            checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
            shard_fn=shard_fn if t5_fsdp else None,
        )

        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.vae = WanVAE(
            vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint),
            device=self.device)

        self.clip = CLIPModel(
            dtype=config.clip_dtype,
            device=self.device,
            checkpoint_path=os.path.join(checkpoint_dir,
                                         config.clip_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.clip_tokenizer))

        logging.info(f"Creating WanSCAILModel from {scail_safetensors_path}")
        self.model = SCAIL2Model.from_config(scail_config_path)
        state_dict = load_file(scail_safetensors_path)
        self.model.load_state_dict(state_dict)
        if self.lora_path is not None:
            if self.lora_alpha is None:
                self.lora_alpha = 1.0
            self.fuse_lora(self.lora_path, self.lora_alpha)
        self.model.eval().requires_grad_(False)

        if t5_fsdp or dit_fsdp or use_usp:
            init_on_cpu = False

        if use_usp:
            from xfuser.core.distributed import get_sequence_parallel_world_size

            from .distributed.xdit_context_parallel import (
                usp_attn_forward,
                usp_dit_forward,
            )
            for block in self.model.blocks:
                block.self_attn.forward = types.MethodType(
                    usp_attn_forward, block.self_attn)
            self.model.forward = types.MethodType(usp_dit_forward, self.model)
            self.sp_size = get_sequence_parallel_world_size()
        else:
            self.sp_size = 1

        if dist.is_initialized():
            dist.barrier()
        if dit_fsdp:
            self.model = shard_fn(self.model)
        else:
            if not init_on_cpu:
                self.model.to(self.device)

        self.sample_neg_prompt = config.sample_neg_prompt

    def fuse_lora(self, lora_path, alpha=1.0):
        logging.info(f"Fusing LoRA from {lora_path}, strength = {alpha}.")
        lora_state_dict = load_file(lora_path)
        fuse_lora_with_diff_b(self.model, lora_state_dict, alpha=alpha)

    def generate(self,
                 input_prompt,
                 img,
                 ref_mask_img: torch.Tensor,
                 pose_video: torch.Tensor,
                 driving_mask_video: torch.Tensor,
                 replace_flag: bool,
                 segment_len=81,
                 segment_overlap=5,
                 shift=5.0,
                 sample_solver='unipc',
                 sampling_steps=40,
                 guide_scale=5.0,
                 n_prompt=None,
                 seed=-1,
                 offload_model=True,
                 additional_ref_imgs: list[torch.Tensor] = None,
                 additional_ref_mask_imgs: list[torch.Tensor] = None,
                 initial_history_pixel: torch.Tensor = None,
                 clip_img: torch.Tensor = None,
                 rolling_history_mode: str = 'pixel_reencode',
                 allow_partial_final_segment: bool = False,
                 reset_seed_per_segment: bool = False,
                 conditioning_resize_mode: str = 'bilinear',
                 extension_color_transfer: bool = False,
                 **kwargs):
        r"""
        Generates video frames from input image and text prompt using diffusion process.

        Args:
            input_prompt (`str`):
                Text prompt for content generation.
            img (torch.Tensor):
                Input image tensor. Shape: [3, H, W], Range: (-1, 1)
            ref_mask_img (torch.Tensor):
                Input image mask tensor. Shape: [3, H, W], Range: (-1, 1)
            pose_video (torch.Tensor):
                Input pose video. Shape: [T, C, H, W]
            driving_mask_video (torch.Tensor):
                Input driving mask tensor. Shape: [3, T, H, W], Range: (-1, 1)
            replace_flag (bool):
                True for replacement mode, False for animation mode
            segment_len (`int`, *optional*, defaults to 81):
                Number of pixel frames sampled in each segment.
            segment_overlap (`int`, *optional*, defaults to 5):
                Number of pixel frames shared with the previous segment as clean history.
            shift (`float`, *optional*, defaults to 5.0):
                Noise schedule shift parameter. Affects temporal dynamics
                [NOTE]: If you want to generate a 480p video, it is recommended to set the shift value to 3.0.
            sample_solver (`str`, *optional*, defaults to 'unipc'):
                Solver used to sample the video.
            sampling_steps (`int`, *optional*, defaults to 40):
                Number of diffusion sampling steps. Higher values improve quality but slow generation
            guide_scale (`float`, *optional*, defaults 5.0):
                Classifier-free guidance scale. Controls prompt adherence vs. creativity
            n_prompt (`str`, *optional*, defaults to None):
                Negative prompt for content exclusion. If not given, use ""
            seed (`int`, *optional*, defaults to -1):
                Random seed for noise generation. If -1, use random seed
            offload_model (`bool`, *optional*, defaults to True):
                If True, offloads models to CPU during generation to save VRAM
            initial_history_pixel (`torch.Tensor`, *optional*, defaults to None):
                Clean generated history shaped [C, T, H, W], where
                1 <= T <= segment_overlap. The first T output frames are
                conditioned on this history and dropped.
            rolling_history_mode (`str`, *optional*, defaults to 'pixel_reencode'):
                ``pixel_reencode`` preserves the original behavior: decode
                each segment, keep its final pixel frames, and VAE-encode
                them for the next segment. ``latent`` carries the final
                denoised latent frames across globally aligned latent
                conditioning windows, stitches owned latent steps, and
                VAE-decodes the complete result once.
            clip_img (`torch.Tensor`, *optional*, defaults to None):
                Separate raw reference for CLIP vision. ``img`` remains the
                black-matted VAE reference used by replacement mode.
            allow_partial_final_segment (`bool`, *optional*, defaults to False):
                Generate a final 4n+1 partial window instead of dropping it.
            reset_seed_per_segment (`bool`, *optional*, defaults to False):
                Restart the fixed noise seed for every rolling window.
            conditioning_resize_mode (`str`, *optional*, defaults to 'bilinear'):
                Half-resolution pose/mask resize mode. ComfyUI uses ``area``.
            extension_color_transfer (`bool`, *optional*, defaults to False):
                Apply ComfyUI's per-frame Reinhard-Lab color transfer to each
                extension's owned frames before they become later history.

        Returns:
            torch.Tensor:
                Generated video frames tensor. Dimensions: (C, T, H, W).
        """
        if segment_len <= 0:
            raise ValueError("segment_len must be positive")
        if segment_overlap <= 0 or segment_overlap >= segment_len:
            raise ValueError("segment_overlap must be in (0, segment_len)")
        if rolling_history_mode not in {'pixel_reencode', 'latent'}:
            raise ValueError(
                "rolling_history_mode must be 'pixel_reencode' or 'latent'")
        if conditioning_resize_mode not in {'bilinear', 'area'}:
            raise ValueError(
                "conditioning_resize_mode must be 'bilinear' or 'area'")
        if extension_color_transfer and rolling_history_mode != 'pixel_reencode':
            raise ValueError(
                "extension_color_transfer requires pixel_reencode history")
        if rolling_history_mode == 'latent':
            latent_frames_for_pixel_overlap(
                segment_overlap,
                self.vae_stride[0],
            )
            latent_span_for_pixel_segment(
                0,
                segment_len,
                self.vae_stride[0],
            )
            if (segment_len - segment_overlap) % self.vae_stride[0]:
                raise ValueError(
                    "direct latent segment stride must align to the VAE "
                    "temporal stride; got segment_len="
                    f"{segment_len}, segment_overlap={segment_overlap}, "
                    f"temporal_stride={self.vae_stride[0]}")

        if initial_history_pixel is not None:
            if initial_history_pixel.ndim != 4:
                raise ValueError(
                    "initial_history_pixel must have shape [C, T, H, W]")
            if not 0 < initial_history_pixel.shape[1] <= segment_overlap:
                raise ValueError(
                    "initial_history_pixel frame count must be between 1 and "
                    f"segment_overlap ({segment_overlap}), got "
                    f"{initial_history_pixel.shape[1]}")

        pose_video = pose_video.to(self.device)
        driving_mask_video = driving_mask_video.to(self.device)
        if not isinstance(img, torch.Tensor):
            img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device) # 3 H W
        else:
            img = img.to(self.device) # 3 H W, -1 ~ 1
        ori_img = img.unsqueeze(0).to(self.device) # 1, 3, H, W
        if clip_img is None:
            clip_img = img
        elif not isinstance(clip_img, torch.Tensor):
            clip_img = TF.to_tensor(clip_img).sub_(0.5).div_(0.5).to(
                self.device)
        else:
            clip_img = clip_img.to(self.device)
        if clip_img.shape != img.shape:
            raise ValueError(
                f"clip_img must match img shape, got {clip_img.shape} and {img.shape}")

        if not isinstance(ref_mask_img, torch.Tensor):
            ref_mask_img = TF.to_tensor(ref_mask_img).sub_(0.5).div_(0.5).to(self.device) # 3 H W
        else:
            ref_mask_img = ref_mask_img.to(self.device) # 3 H W, -1 ~ 1

        if additional_ref_imgs is not None:
            if additional_ref_mask_imgs is None:
                raise ValueError('additional_ref_mask_imgs is required when additional_ref_imgs is provided.')
            if isinstance(additional_ref_imgs, torch.Tensor):
                additional_ref_imgs = [additional_ref_imgs]
            if isinstance(additional_ref_mask_imgs, torch.Tensor):
                additional_ref_mask_imgs = [additional_ref_mask_imgs]
            if len(additional_ref_imgs) != len(additional_ref_mask_imgs):
                raise ValueError(
                    'additional_ref_imgs and additional_ref_mask_imgs must have the same length, '
                    'got %d and %d.' % (len(additional_ref_imgs), len(additional_ref_mask_imgs)))
            additional_ref_imgs = [
                TF.to_tensor(u).sub_(0.5).div_(0.5).to(self.device)
                if not isinstance(u, torch.Tensor) else u.to(self.device)
                for u in additional_ref_imgs
            ]
            additional_ref_mask_imgs = [
                TF.to_tensor(u).sub_(0.5).div_(0.5).to(self.device)
                if not isinstance(u, torch.Tensor) else u.to(self.device)
                for u in additional_ref_mask_imgs
            ]
        elif additional_ref_mask_imgs is not None:
            raise ValueError('additional_ref_mask_imgs requires additional_ref_imgs.')
        num_frames = pose_video.shape[0]
        if driving_mask_video.shape[1] != num_frames:
            raise ValueError(
                f"pose_video and driving_mask_video must have the same frame count, "
                f"got {num_frames} and {driving_mask_video.shape[1]}")

        def build_segments(total_frames):
            if total_frames <= segment_len:
                keep = ((total_frames - 1) // self.vae_stride[0]) * self.vae_stride[0] + 1
                return [(0, keep)]
            segments = []
            start = 0
            stride = segment_len - segment_overlap
            while start < total_frames:
                requested_end = min(start + segment_len, total_frames)
                keep = (
                    ((requested_end - start - 1) // self.vae_stride[0])
                    * self.vae_stride[0]
                    + 1
                )
                end = start + keep
                if keep <= 0:
                    break
                if end < start + segment_len and not allow_partial_final_segment:
                    break
                if segments and keep <= segment_overlap:
                    break
                segments.append((start, end))
                if end >= total_frames:
                    break
                start += stride
            return segments

        segments = build_segments(num_frames)
        if len(segments) == 0:
            raise ValueError(
                f"No valid segment was produced for {num_frames} frames. "
                f"Use a longer driving video or reduce segment_len.")
        if len(segments) > 1:
            logging.info(
                f"Sampling {len(segments)} segments with segment_len={segment_len}, "
                f"segment_overlap={segment_overlap}.")

        ref_latent = self.vae.encode([rearrange(ori_img, 't c h w -> c t h w')])[0]
        
        additional_ref_latent = None
        additional_ref_mask_latent_28ch = None
        if additional_ref_imgs is not None:
            additional_ref_latents = []
            additional_ref_mask_latents = []
            for additional_ref_img, additional_ref_mask_img in zip(additional_ref_imgs, additional_ref_mask_imgs):
                ori_additional_ref_img = additional_ref_img.unsqueeze(0).to(self.device)
                additional_ref_latents.append(
                    self.vae.encode([rearrange(ori_additional_ref_img, 't c h w -> c t h w')])[0]
                )
                additional_ref_mask_latents.append(
                    extract_and_compress_mask_to_latent(
                        additional_ref_mask_img.unsqueeze(1), additional_spatial_downsample=1
                    )
                )
            additional_ref_latent = torch.cat(additional_ref_latents, dim=1)
            additional_ref_mask_latent_28ch = torch.cat(additional_ref_mask_latents, dim=1)
        ref_mask_latent_28ch = extract_and_compress_mask_to_latent(
            ref_mask_img.unsqueeze(1), additional_spatial_downsample=1
        )  # (28, 1, H_lat, W_lat)
        lat_c = ref_latent.shape[0]

        full_pose_latent = None
        full_driving_masks = None
        if rolling_history_mode == 'latent':
            resize_kwargs = {
                'scale_factor': 0.5,
                'mode': conditioning_resize_mode,
            }
            if conditioning_resize_mode == 'bilinear':
                resize_kwargs['align_corners'] = False
            smpl_render_video = F.interpolate(pose_video, **resize_kwargs)
            full_pose_latent = self.vae.encode([
                rearrange(smpl_render_video, 't c h w -> c t h w')
            ])[0]
            full_driving_mask_video = F.interpolate(
                driving_mask_video,
                **resize_kwargs,
            )
            full_driving_masks = extract_and_compress_mask_to_latent(
                full_driving_mask_video,
                additional_spatial_downsample=1,
            )
            if full_pose_latent.shape[1] != full_driving_masks.shape[1]:
                raise RuntimeError(
                    "global pose and driving-mask latent timelines differ: "
                    f"{full_pose_latent.shape[1]} != "
                    f"{full_driving_masks.shape[1]}")
            logging.info(
                "Prepared globally aligned latent conditioning: "
                f"{full_pose_latent.shape[1]} frames.")

        # TODO: support sequence_parallel
        max_seq_len = 1e10
        # max_seq_len = ((F - 1) // self.vae_stride[0] + 1) * lat_h * lat_w // (
        #     self.patch_size[1] * self.patch_size[2])
        # max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        if n_prompt is None:
            n_prompt = ""

        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        self.clip.model.to(self.device)
        clip_context = self.clip.visual([clip_img[:, None, :, :]])
        if offload_model:
            self.clip.model.cpu()

        @contextmanager
        def noop_no_sync():
            yield

        no_sync = getattr(self.model, 'no_sync', noop_no_sync)

        def apply_clean_history(latent, history_latent):
            if history_latent is None:
                return latent
            history_t = history_latent.shape[1]
            latent[:, :history_t] = history_latent.to(device=latent.device, dtype=latent.dtype)
            return latent

        def reinhard_lab_per_frame(video, reference):
            """Match ComfyUI ColorTransfer(reinhard_lab, per_frame, 1)."""
            original_dtype = video.dtype
            target = video.movedim(0, -1).float().add(1).mul(0.5)
            ref = reference.movedim(0, -1).float().add(1).mul(0.5)
            target_lab = kornia.color.rgb_to_lab(
                target.permute(0, 3, 1, 2))
            ref_lab = kornia.color.rgb_to_lab(ref.permute(0, 3, 1, 2))
            target_flat = target_lab.flatten(2)
            ref_flat = ref_lab.flatten(2)
            target_mean = target_flat.mean(dim=-1, keepdim=True)
            target_std = target_flat.std(
                dim=-1, keepdim=True, unbiased=False).clamp_min_(1e-6)
            ref_mean = ref_flat.mean(dim=-1, keepdim=True).mean(
                dim=0, keepdim=True)
            ref_var = (
                (ref_flat - ref_mean).square().mean(dim=-1, keepdim=True)
            ).mean(dim=0, keepdim=True)
            ref_std = ref_var.sqrt().clamp_min_(1e-6)
            corrected = (
                (target_flat - target_mean) * (ref_std / target_std)
                + ref_mean
            ).view_as(target_lab)
            rgb = kornia.color.lab_to_rgb(corrected).clamp_(0, 1)
            return rgb.permute(1, 0, 2, 3).mul(2).sub(1).to(original_dtype)

        output_segments = []
        output_latent_segments = []
        prev_history_pixel = initial_history_pixel
        prev_history_latent = None

        with amp.autocast(dtype=self.param_dtype), torch.no_grad(), no_sync():

            def build_sample_scheduler():
                if sample_solver in {'euler', 'res_2m_ode'}:
                    # Exact ComfyUI ModelSamplingSD3 + simple schedule.
                    base_sigmas = [
                        (1000 - int(i * (1000 / sampling_steps))) / 1000
                        for i in range(sampling_steps)
                    ]
                    shifted_sigmas = [
                        shift * sigma / (1 + (shift - 1) * sigma)
                        for sigma in base_sigmas
                    ]
                    sigmas = torch.tensor(
                        shifted_sigmas + [0.0], dtype=torch.float32)

                    class FlowEulerScheduler:
                        def __init__(self, values):
                            self.sigmas = values
                            self.timesteps = values[:-1].to(
                                self_device) * 1000
                            self.step_index = 0

                        def step(self, model_output, timestep, sample, **kwargs):
                            dt = (
                                self.sigmas[self.step_index + 1]
                                - self.sigmas[self.step_index]
                            )
                            self.step_index += 1
                            return (sample + model_output * dt,)

                    self_device = self.device
                    if sample_solver == 'euler':
                        sample_scheduler = FlowEulerScheduler(sigmas)
                    else:
                        from lib.scail2_schedulers import FlowRes2MOdeScheduler
                        sample_scheduler = FlowRes2MOdeScheduler(
                            sigmas, device=self.device)
                    timesteps = sample_scheduler.timesteps
                elif sample_solver == 'unipc':
                    sample_scheduler = FlowUniPCMultistepScheduler(
                        num_train_timesteps=self.num_train_timesteps,
                        shift=1,
                        use_dynamic_shifting=False)
                    sample_scheduler.set_timesteps(
                        sampling_steps, device=self.device, shift=shift)
                    timesteps = sample_scheduler.timesteps
                elif sample_solver == 'dpm++':
                    sample_scheduler = FlowDPMSolverMultistepScheduler(
                        num_train_timesteps=self.num_train_timesteps,
                        shift=1,
                        use_dynamic_shifting=False)
                    sampling_sigmas = get_sampling_sigmas(sampling_steps, shift)
                    timesteps, _ = retrieve_timesteps(
                        sample_scheduler,
                        device=self.device,
                        sigmas=sampling_sigmas)
                else:
                    raise NotImplementedError("Unsupported solver.")
                return sample_scheduler, timesteps

            def sample_func(latent, arg_c, arg_null, history_latent):
                if offload_model:
                    self.model.to(self.device)
                latent = apply_clean_history(latent, history_latent)
                for _, t in enumerate(tqdm(timesteps)):
                    latent_model_input = [apply_clean_history(latent.to(self.device), history_latent)]
                    timestep = [t]

                    timestep = torch.stack(timestep).to(self.device)

                    noise_pred_cond = self.model(
                        latent_model_input, t=timestep, **arg_c)[0].to(
                            torch.device('cpu') if offload_model else self.device)
                    if offload_model:
                        torch.cuda.empty_cache()
                    if guide_scale <= 1.0:
                        noise_pred = noise_pred_cond
                    else:
                        noise_pred_uncond = self.model(
                            latent_model_input, t=timestep, **arg_null)[0].to(
                                torch.device('cpu') if offload_model else self.device)
                        if offload_model:
                            torch.cuda.empty_cache()
                        noise_pred = noise_pred_uncond + guide_scale * (
                            noise_pred_cond - noise_pred_uncond)

                    latent = latent.to(
                        torch.device('cpu') if offload_model else self.device)

                    temp_x0 = sample_scheduler.step(
                        noise_pred.unsqueeze(0),
                        t,
                        latent.unsqueeze(0),
                        return_dict=False,
                        generator=seed_g)[0]
                    latent = apply_clean_history(temp_x0.squeeze(0), history_latent)

                    x0 = [latent.to(self.device)]
                    del latent_model_input, timestep

                if offload_model:
                    self.model.cpu()
                    torch.cuda.empty_cache()

                if self.rank == 0:
                    final_latent = x0[0].detach()
                    if rolling_history_mode == 'latent':
                        return None, final_latent
                    videos = self.vae.decode(x0)
                    return videos, final_latent
                return None, None

            for seg_idx, (seg_start, seg_end) in enumerate(segments):
                logging.info(
                    f"Processing segment {seg_idx + 1}/{len(segments)}: "
                    f"frames [{seg_start}, {seg_end})")
                sample_scheduler, timesteps = build_sample_scheduler()
                if reset_seed_per_segment:
                    seed_g.manual_seed(seed)

                if rolling_history_mode == 'latent':
                    latent_start, latent_end = latent_span_for_pixel_segment(
                        seg_start,
                        seg_end,
                        self.vae_stride[0],
                    )
                    if (
                        full_pose_latent is None
                        or full_driving_masks is None
                    ):
                        raise RuntimeError(
                            "global latent conditioning is missing")
                    pose_latent = full_pose_latent[
                        :, latent_start:latent_end
                    ]
                    driving_masks = full_driving_masks[
                        :, latent_start:latent_end
                    ]
                    expected_latent_frames = latent_end - latent_start
                    if (
                        pose_latent.shape[1] != expected_latent_frames
                        or driving_masks.shape[1] != expected_latent_frames
                    ):
                        raise RuntimeError(
                            "global latent conditioning slice is incomplete: "
                            f"expected {expected_latent_frames}, got pose="
                            f"{pose_latent.shape[1]}, mask="
                            f"{driving_masks.shape[1]}")
                    logging.info(
                        "Using global latent conditioning slice "
                        f"[{latent_start}, {latent_end}).")
                else:
                    pose_segment = pose_video[seg_start:seg_end]
                    resize_kwargs = {
                        'scale_factor': 0.5,
                        'mode': conditioning_resize_mode,
                    }
                    if conditioning_resize_mode == 'bilinear':
                        resize_kwargs['align_corners'] = False
                    smpl_render_video = F.interpolate(
                        pose_segment, **resize_kwargs)
                    pose_latent = self.vae.encode([
                        rearrange(
                            smpl_render_video,
                            't c h w -> c t h w',
                        )
                    ])[0]
                    driving_mask_segment = driving_mask_video[
                        :, seg_start:seg_end
                    ]
                    driving_mask_segment = F.interpolate(
                        driving_mask_segment,
                        **resize_kwargs,
                    )
                    driving_masks = extract_and_compress_mask_to_latent(
                        driving_mask_segment,
                        additional_spatial_downsample=1,
                    )

                lat_t = pose_latent.shape[1]
                _, lat_h, lat_w = ref_latent.shape[1:]

                null_noisy_mask = torch.zeros(
                    ref_mask_latent_28ch.shape[0], lat_t, lat_h, lat_w,
                    device=self.device, dtype=ref_mask_latent_28ch.dtype)
                ref_masks = torch.cat([ref_mask_latent_28ch, null_noisy_mask], dim=1)

                history_latent = None
                history_mask = None
                history_t = 0
                if (
                    rolling_history_mode == 'latent'
                    and prev_history_latent is not None
                ):
                    history_latent = prev_history_latent
                elif prev_history_pixel is not None:
                    history_latent = self.vae.encode([
                        prev_history_pixel.to(self.device, dtype=self.param_dtype)
                    ])[0]
                if history_latent is not None:
                    history_mask, history_t = build_clean_history_mask(
                        history_latent,
                        target_frames=lat_t,
                        height=lat_h,
                        width=lat_w,
                    )
                    logging.info(
                        f"Using {history_t} clean latent history frames "
                        f"(mode={rolling_history_mode}).")

                noise = torch.randn(
                    lat_c,
                    lat_t,
                    lat_h,
                    lat_w,
                    dtype=torch.float32,
                    generator=seed_g,
                    device=self.device)

                arg_c = {
                    'context': [context[0]],
                    'clip_fea': clip_context,
                    'seq_len': max_seq_len,
                    'ref_latents': [ref_latent],
                    'ref_masks': [ref_masks],
                    'pose_latents': [pose_latent],
                    'driving_masks': [driving_masks],
                    'history_mask': [history_mask] if history_mask is not None else None,
                    'replace_flag': replace_flag,
                    'additional_ref_latents': None if additional_ref_latent is None else [additional_ref_latent],
                    'additional_ref_masks': None if additional_ref_mask_latent_28ch is None else [additional_ref_mask_latent_28ch],
                }

                arg_null = {
                    'context': context_null,
                    'clip_fea': clip_context,
                    'seq_len': max_seq_len,
                    'ref_latents': [ref_latent],
                    'ref_masks': [ref_masks],
                    'pose_latents': [pose_latent],
                    'driving_masks': [driving_masks],
                    'history_mask': [history_mask] if history_mask is not None else None,
                    'replace_flag': replace_flag,
                    'additional_ref_latents': None if additional_ref_latent is None else [additional_ref_latent],
                    'additional_ref_masks': None if additional_ref_mask_latent_28ch is None else [additional_ref_mask_latent_28ch],
                }

                if offload_model:
                    torch.cuda.empty_cache()

                videos, final_latent = sample_func(
                    noise,
                    arg_c,
                    arg_null,
                    history_latent,
                )
                if self.rank == 0:
                    if rolling_history_mode == 'latent':
                        if seg_idx == 0:
                            output_latent_segments.append(
                                final_latent.cpu())
                        else:
                            if history_t <= 0:
                                raise RuntimeError(
                                    "direct latent segment is missing "
                                    "clean history")
                            output_latent_segments.append(
                                final_latent[:, history_t:].cpu())
                        segment_video = None
                    else:
                        if videos is None:
                            raise RuntimeError(
                                "pixel history mode did not decode segment")
                        segment_video = videos[0]
                        initial_drop = 0
                        if seg_idx == 0:
                            initial_drop = (
                                0
                                if initial_history_pixel is None
                                else initial_history_pixel.shape[1]
                            )
                        else:
                            initial_drop = segment_overlap
                        owned_video = segment_video[:, initial_drop:]
                        color_reference = None
                        if output_segments:
                            color_reference = output_segments[-1][:, -1:]
                        elif initial_history_pixel is not None:
                            color_reference = initial_history_pixel[:, -1:].cpu()
                        if (
                            extension_color_transfer
                            and color_reference is not None
                            and owned_video.shape[1] > 0
                        ):
                            owned_video = reinhard_lab_per_frame(
                                owned_video.to(self.device),
                                color_reference.to(self.device),
                            )
                            segment_for_history = segment_video.clone()
                            segment_for_history[:, initial_drop:] = owned_video
                            segment_video = segment_for_history
                        output_segments.append(owned_video.cpu())
                    (
                        prev_history_pixel,
                        prev_history_latent,
                    ) = select_next_rolling_history(
                        mode=rolling_history_mode,
                        segment_video=segment_video,
                        final_latent=final_latent,
                        pixel_frames=segment_overlap,
                        temporal_stride=self.vae_stride[0],
                    )

                del (
                    noise,
                    pose_latent,
                    ref_masks,
                    driving_masks,
                    sample_scheduler,
                    final_latent,
                )
                if history_latent is not None:
                    del history_latent, history_mask
                if offload_model:
                    torch.cuda.empty_cache()

        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        if self.rank == 0:
            if rolling_history_mode == 'latent':
                if not output_latent_segments:
                    raise RuntimeError(
                        "direct latent generation produced no segments")
                combined_latent = torch.cat(
                    output_latent_segments,
                    dim=1,
                ).to(self.device)
                video = self.vae.decode([combined_latent])[0]
                if initial_history_pixel is not None:
                    video = video[
                        :, initial_history_pixel.shape[1]:
                    ]
                return video
            return torch.cat(output_segments, dim=1).to(self.device)
        return None
