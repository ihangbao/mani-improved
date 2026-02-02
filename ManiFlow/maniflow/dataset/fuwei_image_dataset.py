from typing import Dict, List
import torch
import numpy as np
import copy
from maniflow.common.pytorch_util import dict_apply
from maniflow.common.replay_buffer import ReplayBuffer
from maniflow.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from maniflow.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from maniflow.dataset.base_dataset import BaseDataset
from termcolor import cprint

class FuweiImageDataset(BaseDataset):
    def __init__(self,
            data_dir, 
            shape_meta: dict,
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            task_name=None,
            **kwargs
            ):
        super().__init__()
        self.data_dir = data_dir
        self.task_name = task_name
        self.cameras = []
        for key, attr in shape_meta['obs'].items():
            # 兼容 Hydra 的 OmegaConf 格式和普通字典
            type_val = attr.get('type', 'low_dim')
            if type_val == 'rgb':
                self.cameras.append(key)
        
        # 排序以保证确定性
        self.cameras.sort()
        cprint(f'Loading MyCustomDataset from {data_dir}', 'green')
        cprint(f'Using cameras: {self.cameras}', 'cyan')

        # 1. 定义需要从 Zarr 读取的 Key
        # 对应转换脚本中的名字
        buffer_keys = [
            'state', 
            'action'
        ] + self.cameras # 动态添加相机 key
        
        # 2. 加载 ReplayBuffer
        self.replay_buffer = ReplayBuffer.copy_from_path(
                data_dir, keys=buffer_keys)

        # 3. 划分验证集
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask

        if max_train_episodes is None:
            max_train_episodes = self.replay_buffer.n_episodes - np.sum(val_mask)

        # 4. 创建采样器
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)
        
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask)
        
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        
        self.train_episodes_num = np.sum(train_mask)
        self.val_episodes_num = np.sum(val_mask)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        # 归一化 Action 和 State
        data = {
            'action': self.replay_buffer['action'],
            'agent_pos': self.replay_buffer['state'] # 假设 state 需要归一化
        }

        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        
        # 图像不需要 LinearNormalizer，在 _sample_to_data 里除以 255 即可
        # 但为了接口一致性，这里注册 Identity (不做改变)
        for cam in self.cameras:
            normalizer[cam] = SingleFieldLinearNormalizer.create_identity()
            
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        # 1. 处理状态数据
        agent_pos = sample['state'][:,].astype(np.float32)
        action = sample['action'].astype(np.float32)
        
        # 2. 构建观测字典
        obs_dict = {
            'agent_pos': agent_pos,
        }

        # 3. 循环处理所有相机
        for cam_name in self.cameras:
            # 读取数据
            img_data = sample[cam_name] # shape: (T, H, W, C)
            
            # 归一化到 [0, 1]
            img_data = img_data.astype(np.float32) / 255.0
            
            # 转换维度: (T, H, W, C) -> (T, C, H, W)
            # PyTorch 的 Conv2d 需要通道在前
            img_data = np.moveaxis(img_data, -1, 1)
            
            obs_dict[cam_name] = img_data

        data = {
            'obs': obs_dict,
            'action': action
        }

        return data
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data