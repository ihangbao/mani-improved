from typing import Dict, List
import torch
import numpy as np
import copy
import h5py
import os
import glob
import cv2
from tqdm import tqdm
from termcolor import cprint

from maniflow.common.pytorch_util import dict_apply
from maniflow.common.replay_buffer import ReplayBuffer
from maniflow.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from maniflow.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from maniflow.dataset.base_dataset import BaseDataset

class FuweiHDF5Dataset(BaseDataset):
    def __init__(self,
            data_dir,
            resize_shape=(224, 224),
            # 这里定义我们要使用的相机名称列表，对应 HDF5 里的 observations/color_images/ 下的 key
            camera_names=['camera_top', 'camera_middle', 'camera_left_wrist'], 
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
        self.task_name = task_name
        self.resize_shape = tuple(resize_shape)
        self.camera_names = camera_names # 保存相机列表
        cprint(f'Loading FuweiHDF5Dataset from {data_dir}', 'green')
        cprint(f'Using cameras: {self.camera_names}', 'cyan')

        # 1. 读取数据
        self.replay_buffer = self._load_data_to_buffer(data_dir)

        # 2. 验证集掩码
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask

        if max_train_episodes is None:
            max_train_episodes = self.replay_buffer.n_episodes - np.sum(val_mask)
        
        cprint(f'Total episodes: {self.replay_buffer.n_episodes}', 'yellow')
        cprint(f'Training episodes: {max_train_episodes}', 'yellow')

        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)
        
        # 3. 采样器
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

    def _load_data_to_buffer(self, data_dir):
        file_paths = glob.glob(os.path.join(data_dir, "*.hdf5"))
        file_paths.sort()
        
        if len(file_paths) == 0:
            raise FileNotFoundError(f"No .hdf5 files found in {data_dir}")

        # 初始化存储结构
        all_data = {
            'action': [],
            'agent_pos': []
        }
        # 为每个相机初始化列表
        for cam in self.camera_names:
            all_data[cam] = []

        episode_ends = []
        curr_end = 0
        loaded_count = 0  # 统计成功加载的数量

        cprint(f"Found {len(file_paths)} episodes. Loading into memory...", "cyan")

        for fp in tqdm(file_paths, desc="Loading HDF5"):
            # === 新增：Try-Except 块 ===
            try:
                with h5py.File(fp, 'r') as f:
                    action = f['action'][:] 
                    qpos = f['observations/qpos'][:] 

                    # 临时存储当前 episode 的图像数据
                    temp_imgs = {}
                    
                    # === 读取多个相机 ===
                    for cam_name in self.camera_names:
                        # 构建 HDF5 内的路径
                        hdf5_path = f'observations/color_images/{cam_name}'
                        if hdf5_path not in f:
                            raise KeyError(f"Camera {cam_name} not found in {fp}")
                        
                        imgs = f[hdf5_path][:] # (T, 480, 640, 3)
                        
                        # Resize
                        resized_imgs = []
                        for img in imgs:
                            img_resized = cv2.resize(img, self.resize_shape, interpolation=cv2.INTER_AREA)
                            resized_imgs.append(img_resized)
                        
                        # 转 uint8 并暂存
                        temp_imgs[cam_name] = np.array(resized_imgs, dtype=np.uint8)

                    # 如果上面的读取都没有报错，才把数据加入总列表
                    all_data['action'].append(action)
                    all_data['agent_pos'].append(qpos)
                    for cam_name in self.camera_names:
                        all_data[cam_name].append(temp_imgs[cam_name])

                    curr_end += len(action)
                    episode_ends.append(curr_end)
                    loaded_count += 1
            
            except Exception as e:
                # 捕获所有错误（包括 OSError: bad object header），打印红色警告并跳过
                print(f"\n") # 换行以免 tqdm 覆盖
                cprint(f"[Warning] Skipping corrupted file: {fp}", "red")
                cprint(f"Error details: {e}", "red")
                continue 
            # === 修改结束 ===

        # 检查是否成功加载了数据
        if loaded_count == 0:
            raise RuntimeError("All HDF5 files failed to load!")

        cprint(f"Successfully loaded {loaded_count}/{len(file_paths)} episodes.", "green")

        # === 合并数据 ===
        data_dict = {
            'action': np.concatenate(all_data['action'], axis=0).astype(np.float32),
            'agent_pos': np.concatenate(all_data['agent_pos'], axis=0).astype(np.float32),
        }
        # 合并每个相机的数据
        for cam in self.camera_names:
            data_dict[cam] = np.concatenate(all_data[cam], axis=0)

        # 2. 处理 meta 数据
        episode_ends = np.array(episode_ends, dtype=np.int64)

        # 3. 组合成 root 字典
        # ReplayBuffer 强制要求输入字典必须包含 'data' 这个 key
        root = {
            'data': data_dict,
            'meta': {
                'episode_ends': episode_ends
            }
        }

        # 4. 初始化
        buffer = ReplayBuffer(root=root)
        
        # === 修改结束 ===
        
        return buffer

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
        data = {
            'action': self.replay_buffer['action'],
            'agent_pos': self.replay_buffer['agent_pos']
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        
        # 对所有相机不做归一化（图像单独处理）
        for cam in self.camera_names:
            normalizer[cam] = SingleFieldLinearNormalizer.create_identity()
        
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        agent_pos = sample['agent_pos'][:,].astype(np.float32)
        
        obs_dict = {
            'agent_pos': agent_pos
        }

        # 处理所有相机的图像
        for cam in self.camera_names:
            # 取出数据 (T, H, W, C)
            img_data = sample[cam].astype(np.float32) / 255.0
            # 转置为 (T, C, H, W)
            img_data = np.moveaxis(img_data, -1, 1)
            # 放入 obs 字典
            obs_dict[cam] = img_data

        data = {
            'obs': obs_dict,
            'action': sample['action'].astype(np.float32)
        }

        return data
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data