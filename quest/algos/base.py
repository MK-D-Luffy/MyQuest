import torch
import torch.nn as nn
from collections import deque
# from quest.modules.v1 import *
import quest.utils.tensor_utils as TensorUtils
from quest.utils.utils import map_tensor_to_device
import quest.utils.obs_utils as ObsUtils
import einops

from abc import ABC, abstractmethod

import os
from PIL import Image
import torch
import numpy as np
import cv2
import einops

class Policy(nn.Module, ABC):
    '''
    Super class with some basic functionality and functions we expect
    from all policy classes in our training loop
    '''

    def __init__(self, 
                 image_encoder_factory,
                 lowdim_encoder_factory,
                 aug_factory,
                 optimizer_factory,
                 scheduler_factory,
                 embed_dim,
                 obs_reduction,
                 shape_meta,
                 device,
                 ):
        super().__init__()

        self.use_augmentation = aug_factory is not None
        self.obs_reduction = obs_reduction
        self.shape_meta = shape_meta
        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory
        self.device = device
        total_obs_channels = 0

        do_image = image_encoder_factory is not None
        do_lowdim = lowdim_encoder_factory is not None

        self.prev_img_encodings = []
        
        # observation encoders
        self.image_encoders = {}
        if do_image and shape_meta['observation']['rgb'] is not None:
            for name, shape in shape_meta["observation"]['rgb'].items():
                shape_in = list(shape)
                encoder = image_encoder_factory(shape_in)
                total_obs_channels += encoder.out_channels
                if obs_reduction == 'stack' and encoder.out_channels != embed_dim:
                    encoder = nn.Sequential(
                        encoder,
                        nn.ReLU(),
                        nn.Linear(encoder.out_channels, embed_dim)
                    )
                self.image_encoders[name] = encoder
            self.image_encoders = nn.ModuleDict(self.image_encoders)
        
        self.lowdim_encoders = {}
        if do_lowdim and shape_meta['observation']['lowdim'] is not None:
            for name, shape in shape_meta['observation']['lowdim'].items():
                encoder = lowdim_encoder_factory(shape)
                total_obs_channels += encoder.out_channels
                if obs_reduction == 'stack' and encoder.out_channels != embed_dim:
                    encoder = nn.Sequential(
                        encoder,
                        nn.ReLU(),
                        nn.Linear(encoder.out_channels, embed_dim)
                    )
                self.lowdim_encoders[name] = encoder
            self.lowdim_encoders = nn.ModuleDict(self.lowdim_encoders)
        
        if obs_reduction == 'cat':
            self.obs_proj = nn.Linear(total_obs_channels, embed_dim)
        else: self.obs_proj = None
        
        if self.use_augmentation:
            self.aug = aug_factory(shape_meta=shape_meta)

        if shape_meta.task.type == "onehot":
            self.task_encoder = nn.Embedding(
                num_embeddings=shape_meta.task.n_tasks,
                embedding_dim=embed_dim
            )
        else:
            self.task_encoder = nn.Linear(shape_meta.task.dim, embed_dim)

        self.device = device

    @abstractmethod
    def compute_loss(self, data):
        raise NotImplementedError('Implement in subclass')

    def get_optimizers(self):
        decay, no_decay = TensorUtils.separate_no_decay(self)
        optimizers = [
            self.optimizer_factory(params=decay),
            self.optimizer_factory(params=no_decay, weight_decay=0.)
        ]
        return optimizers

    def get_schedulers(self, optimizers):
        if self.scheduler_factory is None:
            return []
        else:
            return [self.scheduler_factory(optimizer=optimizer) for optimizer in optimizers]
    
    def preprocess_input(self, data, train_mode=True):
        if train_mode and self.use_augmentation:
            data = self.aug(data)
        for key in self.image_encoders:
            for obs_key in ('obs', 'next_obs'):
                if obs_key in data:
                    x = TensorUtils.to_float(data[obs_key][key])
                    x = x / 255.
                    x = torch.clip(x, 0, 1)
                    data[obs_key][key] = x
        return data

    # 记录x，然后再进行操作
    def obs_encode(self, data, hwc=False, obs_key='obs'):
        ### 1. encode image
        img_encodings, lowdim_encodings = [], []

        for img_name in self.image_encoders.keys():
            if img_name.endswith("_flow"):
                continue
            x = data[obs_key][img_name]
            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
            B, T, C, H, W = x.shape
            e = self.image_encoders[img_name](x.reshape(B * T, C, H, W),)
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append(e)
        
        # 2. add proprio info
        # Proprioception（本体感知） 是指机器人通过自身内部的传感器获取有关其自身状态的信息。它帮助机器人感知和理解自己的姿态、位置、运动速度和关节状态等
        for lowdim_name in self.lowdim_encoders.keys():
            lowdim_encodings.append(self.lowdim_encoders[lowdim_name](data[obs_key][lowdim_name]))  # add (B, T, H_extra)

        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            # 256 + 256 + 128 + 128 + 128 = 896 
            encoded = torch.cat(encoded, -1)  # (B, T, H_all)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb

    def obs_encode(self, data, hwc=False, obs_key='obs'):
        ### 1. encode image
        img_encodings, lowdim_encodings = [], []

        for img_name in self.image_encoders.keys():
            x = data[obs_key][img_name]
            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
            B, T, C, H, W = x.shape
            e = self.image_encoders[img_name](x.reshape(B * T, C, H, W),)
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append(e)
        
        # 2. add proprio info
        # Proprioception（本体感知） 是指机器人通过自身内部的传感器获取有关其自身状态的信息。它帮助机器人感知和理解自己的姿态、位置、运动速度和关节状态等
        for lowdim_name in self.lowdim_encoders.keys():
            lowdim_encodings.append(self.lowdim_encoders[lowdim_name](data[obs_key][lowdim_name]))  # add (B, T, H_extra)

        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            # 256 + 256 + 128 + 128 + 128 = 896 
            encoded = torch.cat(encoded, -1)  # (B, T, H_all)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb


    def obs_encode2(self, data, hwc=False, obs_key='obs'):
        img_encodings, lowdim_encodings = [], []

        # 初始化前一帧
        if self.prev_img_encodings == []:
            self.prev_img_encodings = data[obs_key]

        self.flow_frame_counter = getattr(self, 'flow_frame_counter', 0)
        self.flow_frame_interval = getattr(self, 'flow_frame_interval', 5)
        recalculate_flow = (self.flow_frame_counter % self.flow_frame_interval == 0)

        if recalculate_flow:
            self.prev_flow_imgs = {}

        for img_name in self.image_encoders.keys():
            x = data[obs_key][img_name]
            x_prev = self.prev_img_encodings[img_name]

            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
                x_prev = einops.rearrange(x_prev, 'B T H W C -> B T C H W')

            B, T, C, H, W = x.shape

            x_np = x.detach().cpu().numpy()
            x_prev_np = x_prev.detach().cpu().numpy()
            flow_imgs = []

            for b in range(B):
                for t in range(T):
                    if recalculate_flow:
                        img1 = x_prev_np[b, t].transpose(1, 2, 0)
                        img2 = x_np[b, t].transpose(1, 2, 0)

                        img1_gray = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                        img2_gray = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

                        flow = cv2.calcOpticalFlowFarneback(
                            img1_gray, img2_gray, None,
                            pyr_scale=0.5, levels=3, winsize=15,
                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                        )

                        hsv = np.zeros((H, W, 3), dtype=np.uint8)
                        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                        hsv[..., 0] = ang * 180 / np.pi / 2
                        hsv[..., 1] = 255
                        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                        flow_rgb_norm = (flow_rgb.astype(np.float32)) / 255.0

                        img2_float = img2.astype(np.float32)
                        overlaid_hsv = cv2.addWeighted(img2_float, 0.8, flow_rgb_norm, 0.2, 0)

                        if img_name not in self.prev_flow_imgs:
                            self.prev_flow_imgs[img_name] = {}
                        self.prev_flow_imgs[img_name][(b, t)] = overlaid_hsv
                    else:
                        overlaid_hsv = self.prev_flow_imgs[img_name][(b, t)]

                    flow_imgs.append(overlaid_hsv.transpose(2, 0, 1))

            x_flow_tensor = torch.tensor(flow_imgs, dtype=x.dtype, device=x.device).reshape(B * T, C, H, W)
            e = self.image_encoders[img_name](x_flow_tensor)
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append(e)

        self.prev_img_encodings = {k: v.clone().detach() for k, v in data[obs_key].items()}
        self.flow_frame_counter += 1

        for lowdim_name in self.lowdim_encoders.keys():
            lowdim_encodings.append(self.lowdim_encoders[lowdim_name](data[obs_key][lowdim_name]))

        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.cat(encoded, -1)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb
    
    def init_epoch_start(self):
        self.prev_img_encodings = []
        self.prev_flow_imgs = {}
        self.flow_frame_counter = 0
    
    def obs_encode_hsv(self, data, hwc=False, obs_key='obs'):
        img_encodings, lowdim_encodings = [], []

        # 初始化前一帧图像
        if self.prev_img_encodings == []:
            self.prev_img_encodings = data[obs_key]

        self.flow_frame_counter = getattr(self, 'flow_frame_counter', 0)
        self.flow_frame_interval = getattr(self, 'flow_frame_interval', 5)
        recalculate_flow = (self.flow_frame_counter % self.flow_frame_interval == 0)

        # 差异阈值（越小越敏感）
        mse_threshold = 0.001

        if recalculate_flow:
            self.prev_flow_imgs = {}

        for img_name in self.image_encoders.keys():
            x = data[obs_key][img_name]
            x_prev = self.prev_img_encodings[img_name]

            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
                x_prev = einops.rearrange(x_prev, 'B T H W C -> B T C H W')

            B, T, C, H, W = x.shape

            x_np = x.detach().cpu().numpy()
            x_prev_np = x_prev.detach().cpu().numpy()
            flow_imgs = []

            for b in range(B):
                for t in range(T):
                    recalc = False
                    if recalculate_flow:
                        img2 = x_np[b, t].transpose(1, 2, 0)
                        img1 = x_prev_np[b, t].transpose(1, 2, 0)

                        mse = np.mean((img1 - img2) ** 2)
                        recalc = mse > mse_threshold

                    if recalculate_flow and recalc:
                        img1_gray = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                        img2_gray = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

                        flow = cv2.calcOpticalFlowFarneback(
                            img1_gray, img2_gray, None,
                            pyr_scale=0.5, levels=3, winsize=15,
                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                        )

                        hsv = np.zeros((H, W, 3), dtype=np.uint8)
                        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                        ang = np.nan_to_num(ang)
                        mag = np.nan_to_num(mag)
                        hsv[..., 0] = ang * 180 / np.pi / 2
                        hsv[..., 1] = 255
                        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

                        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                        flow_rgb_norm = flow_rgb.astype(np.float32) / 255.0
                        img2_float = img2.astype(np.float32)
                        overlaid_hsv = cv2.addWeighted(img2_float, 0.8, flow_rgb_norm, 0.2, 0)

                        if img_name not in self.prev_flow_imgs:
                            self.prev_flow_imgs[img_name] = {}
                        self.prev_flow_imgs[img_name][(b, t)] = overlaid_hsv

                        # print(f"Optical flow recalculated for ({b}, {t}) in {img_name} (MSE={mse:.6f})")
                    else:
                        overlaid_hsv = self.prev_flow_imgs.get(img_name, {}).get((b, t), x_np[b, t].transpose(1, 2, 0))

                    flow_imgs.append(overlaid_hsv.transpose(2, 0, 1))

            flow_imgs_np = np.array(flow_imgs)
            x_flow_tensor = torch.tensor(flow_imgs_np, dtype=x.dtype, device=x.device).reshape(B * T, C, H, W)

            e = self.image_encoders[img_name](x_flow_tensor)
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append(e)

        self.prev_img_encodings = {k: v.clone().detach() for k, v in data[obs_key].items()}
        self.flow_frame_counter += 1

        for lowdim_name in self.lowdim_encoders.keys():
            lowdim_encodings.append(self.lowdim_encoders[lowdim_name](data[obs_key][lowdim_name]))

        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.cat(encoded, -1)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb

    def obs_encode_arrow(self, data, hwc=False, obs_key='obs'):
        img_encodings, lowdim_encodings = [], []

        # 初始化前一帧图像
        if self.prev_img_encodings == []:
            self.prev_img_encodings = data[obs_key]

        self.flow_frame_counter = getattr(self, 'flow_frame_counter', 0)
        self.flow_frame_interval = getattr(self, 'flow_frame_interval', 5)
        recalculate_flow = (self.flow_frame_counter % self.flow_frame_interval == 0)

        # 差异阈值（越小越敏感）
        mse_threshold = 0.001

        if recalculate_flow:
            self.prev_flow_imgs = {}

        for img_name in self.image_encoders.keys():
            x = data[obs_key][img_name]
            x_prev = self.prev_img_encodings[img_name]

            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
                x_prev = einops.rearrange(x_prev, 'B T H W C -> B T C H W')

            B, T, C, H, W = x.shape

            x_np = x.detach().cpu().numpy()
            x_prev_np = x_prev.detach().cpu().numpy()
            flow_imgs = []

            for b in range(B):
                for t in range(T):
                    recalc = False
                    if recalculate_flow:
                        img2 = x_np[b, t].transpose(1, 2, 0)
                        img1 = x_prev_np[b, t].transpose(1, 2, 0)

                        mse = np.mean((img1 - img2) ** 2)
                        recalc = mse > mse_threshold

                    if recalculate_flow and recalc:
                        img1_gray = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                        img2_gray = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

                        flow = cv2.calcOpticalFlowFarneback(
                            img1_gray, img2_gray, None,
                            pyr_scale=0.5, levels=3, winsize=15,
                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                        )

                        # 创建箭头图像
                        arrow_img = (img2 * 255).astype(np.uint8).copy()
                        step = 16
                        for y in range(0, H, step):
                            for x_coord in range(0, W, step):
                                fx, fy = flow[y, x_coord].astype(np.int32)
                                cv2.arrowedLine(arrow_img, (x_coord, y), (x_coord + fx, y + fy), (0, 255, 0), 1, tipLength=0.3)

                        overlaid_arrows = arrow_img.astype(np.float32) / 255.0

                        if img_name not in self.prev_flow_imgs:
                            self.prev_flow_imgs[img_name] = {}
                        self.prev_flow_imgs[img_name][(b, t)] = overlaid_arrows

                    else:
                        overlaid_arrows = self.prev_flow_imgs.get(img_name, {}).get((b, t), x_np[b, t].transpose(1, 2, 0))

                    flow_imgs.append(overlaid_arrows.transpose(2, 0, 1))

            flow_imgs_np = np.array(flow_imgs)
            x_flow_tensor = torch.tensor(flow_imgs_np, dtype=x.dtype, device=x.device).reshape(B * T, C, H, W)

            e = self.image_encoders[img_name](x_flow_tensor)
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append(e)

        self.prev_img_encodings = {k: v.clone().detach() for k, v in data[obs_key].items()}
        self.flow_frame_counter += 1

        for lowdim_name in self.lowdim_encoders.keys():
            lowdim_encodings.append(self.lowdim_encoders[lowdim_name](data[obs_key][lowdim_name]))

        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.cat(encoded, -1)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb

    def obs_encode_save_all(self, data, hwc=False, obs_key='obs'):
        img_encodings, lowdim_encodings = [], []

        # 初始化前一帧
        if self.prev_img_encodings == []:
            self.prev_img_encodings = data[obs_key]

        # 创建保存路径
        os.makedirs("debug_flow/hsv", exist_ok=True)
        os.makedirs("debug_flow/arrows", exist_ok=True)
        os.makedirs("debug_flow/raw", exist_ok=True)

        for img_name in self.image_encoders.keys():
            x = data[obs_key][img_name]
            x_prev = self.prev_img_encodings[img_name]

            if hwc:
                x = einops.rearrange(x, 'B T H W C -> B T C H W')
                x_prev = einops.rearrange(x_prev, 'B T H W C -> B T C H W')

            B, T, C, H, W = x.shape

            x_np = x.detach().cpu().numpy()
            x_prev_np = x_prev.detach().cpu().numpy()
            flow_imgs = []

            for b in range(B):
                for t in range(T):
                    img1 = x_prev_np[b, t].transpose(1, 2, 0)  # (C, H, W) → (H, W, C)
                    img2 = x_np[b, t].transpose(1, 2, 0)

                    # 保存原始图像
                    if img_name == 'agentview_rgb':
                        raw_path = f"debug_flow/raw/frame_{b}_{t}.png"
                        Image.fromarray((img2 * 255).astype(np.uint8)).save(raw_path)

                    # 灰度图用于计算光流
                    img1_gray = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                    img2_gray = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

                    flow = cv2.calcOpticalFlowFarneback(
                        img1_gray, img2_gray, None,
                        pyr_scale=0.5, levels=3, winsize=15,
                        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
                    )

                    # === 1️⃣ HSV 彩图可视化 ===
                    hsv = np.zeros((H, W, 3), dtype=np.uint8)
                    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    hsv[..., 0] = ang * 180 / np.pi / 2
                    hsv[..., 1] = 255
                    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                    flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
                    flow_rgb_norm = (flow_rgb.astype(np.float32)) / 255.0

                    img2_float = img2.astype(np.float32)
                    overlaid_hsv = cv2.addWeighted(img2_float, 0.8, flow_rgb_norm, 0.2, 0)

                    # === 2️⃣ 方向箭头图可视化 ===
                    img_arrow = (img2 * 255).astype(np.uint8).copy()
                    step = 16  # 每 16 像素绘一个箭头
                    for y in range(0, H, step):
                        for x_ in range(0, W, step):
                            dx, dy = flow[y, x_]
                            end_point = (int(x_ + dx), int(y + dy))
                            cv2.arrowedLine(img_arrow, (x_, y), end_point, color=(0, 255, 0), thickness=1, tipLength=0.3)

                    img2_255_float = (img2 * 255).astype(np.float32)
                    img_arrow_float = img_arrow.astype(np.float32)
                    overlaid_arrow = cv2.addWeighted(img2_255_float, 0.8, img_arrow_float, 0.2, 0)
                    overlaid_arrow = np.clip(overlaid_arrow, 0, 255).astype(np.uint8)

                    # === 保存图像 ===
                    hsv_path = f"debug_flow/hsv/frame_{b}_{t}.png"
                    arrow_path = f"debug_flow/arrows/frame_{b}_{t}.png"
                    if img_name == 'agentview_rgb':
                        Image.fromarray((overlaid_hsv * 255).astype(np.uint8)).save(hsv_path)
                        Image.fromarray(overlaid_arrow).save(arrow_path)

                    # 使用 HSV 图作为编码输入（可根据你需要换成 arrow 图）
                    flow_imgs.append(overlaid_hsv.transpose(2, 0, 1))  # (H, W, C) → (C, H, W)

            # 转为 torch 输入
            x_flow_tensor = torch.tensor(flow_imgs, dtype=x.dtype, device=x.device).reshape(B * T, C, H, W)
            e = self.image_encoders[img_name](x_flow_tensor)
            e = e.view(B, T, *e.shape[1:])
            img_encodings.append(e)

        # 更新 prev（深拷贝）
        self.prev_img_encodings = {k: v.clone().detach() for k, v in data[obs_key].items()}

        # 加入低维编码
        for lowdim_name in self.lowdim_encoders.keys():
            lowdim_encodings.append(self.lowdim_encoders[lowdim_name](data[obs_key][lowdim_name]))

        # 拼接 obs embedding
        if self.obs_reduction == 'cat':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.cat(encoded, -1)
            if self.obs_proj is not None:
                obs_emb = self.obs_proj(encoded)
        elif self.obs_reduction == 'stack':
            encoded = img_encodings + lowdim_encodings
            encoded = torch.stack(encoded, dim=2)
            obs_emb = encoded
        elif self.obs_reduction == 'none':
            return img_encodings, lowdim_encodings
        return obs_emb

    def reset(self):
        return

    def get_task_emb(self, data):
        if "task_emb" in data:
            return self.task_encoder(data["task_emb"])
        else:
            return self.task_encoder(data["task_id"])
    
    def get_action(self, obs, task_id, task_emb=None):
        self.eval()
        for key, value in obs.items():
            if key in self.image_encoders:
                value = ObsUtils.process_frame(value, channel_dim=3)
            obs[key] = torch.tensor(value)
        batch = {}
        batch["obs"] = obs
        if task_emb is not None:
            batch["task_emb"] = task_emb
        else:
            batch["task_id"] = torch.tensor([task_id], dtype=torch.long)
        batch = map_tensor_to_device(batch, self.device)
        with torch.no_grad():
            action = self.sample_actions(batch)
        return action
        
    def preprocess_dataset(self, dataset, use_tqdm=True):
        return

    @abstractmethod
    def sample_actions(self, obs):
        raise NotImplementedError('Implement in subclass')


class ChunkPolicy(Policy):
    '''
    Super class for policies which predict chunks of actions
    '''
    def __init__(self, 
                 action_horizon,
                 **kwargs):
        super().__init__(**kwargs)

        self.action_horizon = action_horizon
        self.action_queue = None


    def reset(self):
        self.action_queue = deque(maxlen=self.action_horizon)
    
    def get_action(self, obs, task_id, task_emb=None):
        assert self.action_queue is not None, "you need to call policy.reset() before getting actions"

        self.eval()
        if len(self.action_queue) == 0:
            for key, value in obs.items():
                if key in self.image_encoders:
                    value = ObsUtils.process_frame(value, channel_dim=3)
                elif key in self.lowdim_encoders:
                    value = TensorUtils.to_float(value) # from double to float
                obs[key] = torch.tensor(value)
            batch = {}
            batch["obs"] = obs
            if task_emb is not None:
                batch["task_emb"] = task_emb
            else:
                batch["task_id"] = torch.tensor([task_id], dtype=torch.long)
            batch = map_tensor_to_device(batch, self.device)
            with torch.no_grad():
                actions = self.sample_actions(batch) # 获取解码后的动作（32，bs，7）
                self.action_queue.extend(actions[:self.action_horizon]) # 取前8个
        action = self.action_queue.popleft() # self.action_queue (8,bs,7)
        return action # action (bs,7)
    
    @abstractmethod
    def sample_actions(self, obs):
        raise NotImplementedError('Implement in subclass')

