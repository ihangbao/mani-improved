if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to('cpu')
    elif isinstance(x, dict):
        result = dict()
        for k, v in x.items():
            result[k] = _copy_to_cpu(v)
        return result
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)

import os
import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
from termcolor import cprint
import time
import threading

from hydra.core.hydra_config import HydraConfig
from maniflow.dataset.base_dataset import BaseDataset
from maniflow.common.checkpoint_util import TopKCheckpointManager
from maniflow.common.pytorch_util import dict_apply, optimizer_to
from maniflow.model.diffusion.ema_model import EMAModel
from maniflow.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainManiFlowFuweiWorkspace:
    include_keys = ['global_step', 'epoch']
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None
        
        # Set seed for reproducibility
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # 初始化策略模型
        self.model = hydra.utils.instantiate(cfg.policy)

        # 初始化 EMA 模型（如果启用）
        self.ema_model = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except: 
                self.ema_model = hydra.utils.instantiate(cfg.policy)

        # 初始化优化器
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # 配置
        USE_WANDB = cfg.get('use_wandb', True)
        ENABLE_VALIDATION = cfg.training.get('enable_validation', True)
        
        if cfg.training.debug:
            cprint("=" * 50, 'yellow')
            cprint("DEBUG MODE ENABLED", 'yellow', attrs=['bold'])
            cprint("=" * 50, 'yellow')
            cfg.training.num_epochs = 100
            cfg.training.max_train_steps = 10
            cfg.training.max_val_steps = 3
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
        
        # 从检查点恢复（如果指定）
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                cprint(f"Resuming from checkpoint {lastest_ckpt_path}", 'green')
                self.load_checkpoint(path=lastest_ckpt_path)

        # ========== 加载数据集 ==========
        cprint("\n" + "=" * 50, 'cyan')
        cprint("加载数据集", 'cyan', attrs=['bold'])
        cprint("=" * 50, 'cyan')
        
        dataset: BaseDataset = hydra.utils.instantiate(cfg.fuwei_task.dataset)
        assert isinstance(dataset, BaseDataset), f"Expected BaseDataset, got {type(dataset)}"
        
        # 打印数据集信息
        cprint(f"数据集类别: {dataset.__class__.__name__}", 'green')
        data_path = getattr(dataset, 'zarr_path', 
                           getattr(dataset, 'data_dir', 
                                   getattr(dataset, 'root_dir', 'Unknown')))
        cprint(f"数据集路径: {data_path}", 'green')
        cprint(f"训练集样本数: {dataset.train_episodes_num}", 'green')
        cprint(f"验证集样本数: {dataset.val_episodes_num}", 'green')
        
        if hasattr(dataset, 'cameras'):
            cprint(f"摄像头信息: {dataset.cameras}", 'cyan')
        
        # 创建数据加载器
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()
        
        # 验证数据集
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)
        
        if dataset.val_episodes_num == 0:
            cprint("Warning: No validation episodes available", 'yellow')
            ENABLE_VALIDATION = False

        # 为模型设置归一化器
        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # ========== 配置训练 ==========
        # 学习率调度器
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step-1
        )

        # EMA
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)

        # WandB 日志
        cfg.logging.name = str(cfg.fuwei_task.name)
        cprint("\n" + "=" * 50, 'yellow')
        cprint(f"[WandB] Group: {cfg.logging.group}", 'yellow')
        cprint(f"[WandB] Name: {cfg.logging.name}", 'yellow')
        cprint("=" * 50 + "\n", 'yellow')

        wandb_run = None
        if USE_WANDB:
            wandb_run = wandb.init(
                dir=str(self.output_dir),
                config=OmegaConf.to_container(cfg, resolve=True),
                **cfg.logging
            )
            wandb.config.update({"output_dir": self.output_dir})

        # Checkpoint 管理器
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # 移动到设备
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # 梯度裁剪
        max_grad_norm = cfg.training.get('max_grad_norm', 1.0)

        # 保存一个批次用于采样
        train_sampling_batch = None
        
        # ========== 训练循环 ==========
        cprint("\n" + "=" * 50, 'green')
        cprint("开始训练", 'green', attrs=['bold'])
        cprint("=" * 50 + "\n", 'green')
        
        for local_epoch_idx in range(cfg.training.num_epochs):
            step_log = dict()
            
            # ========== 训练阶段 ==========
            train_losses = list()
            self.model.train()
            
            with tqdm.tqdm(train_dataloader, desc=f"Epoch {self.epoch}", 
                          leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    # 移动到设备
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    
                    # 保存第一个批次用于采样
                    if train_sampling_batch is None:
                        train_sampling_batch = batch
                
                    # 前向传播
                    raw_loss, loss_dict = self.model.compute_loss(batch, self.ema_model)
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    loss.backward()
                    
                    # 优化器步骤
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        # 梯度裁剪
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_grad_norm)
                        
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()
                    
                    # 更新 EMA
                    if cfg.training.use_ema:
                        ema.step(self.model)
                    
                    # 日志记录
                    raw_loss_cpu = raw_loss.item()
                    tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                    train_losses.append(raw_loss_cpu)
                    
                    step_log = {
                        'train_loss': raw_loss_cpu,
                        'global_step': self.global_step,
                        'epoch': self.epoch,
                        'lr': lr_scheduler.get_last_lr()[0]
                    }
                    step_log.update(loss_dict)
                    
                    # 记录到 wandb（除了最后一个批次，在 epoch 结束时记录）
                    is_last_batch = (batch_idx == len(train_dataloader) - 1)
                    if not is_last_batch and USE_WANDB and wandb_run is not None:
                        wandb_run.log(step_log, step=self.global_step)
                        self.global_step += 1

                    # 调试时的提前停止
                    if (cfg.training.max_train_steps is not None) \
                        and batch_idx >= (cfg.training.max_train_steps - 1):
                        break

            # Epoch 训练损失
            train_loss = np.mean(train_losses)
            step_log['train_loss'] = train_loss

            # ========== 验证阶段 ==========
            policy = self.ema_model if cfg.training.use_ema else self.model
            policy.eval()

            val_loss_scalar = None
            if (self.epoch % cfg.training.val_every) == 0 and ENABLE_VALIDATION:
                if len(val_dataloader) > 0:
                    with torch.no_grad():
                        val_losses = list()
                        with tqdm.tqdm(val_dataloader, desc=f"Validation", 
                                      leave=False, mininterval=cfg.training.tqdm_interval_sec) as vepoch:
                            for batch_idx, batch in enumerate(vepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                loss, _ = self.model.compute_loss(batch, self.ema_model)
                                val_losses.append(loss.item())
                                
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps - 1):
                                    break
                        
                        if len(val_losses) > 0:
                            val_loss_scalar = np.mean(val_losses)
                            step_log['val_loss'] = val_loss_scalar
                            cprint(f'Epoch {self.epoch} | Val Loss: {val_loss_scalar:.6f}', 'cyan')

            # ========== 动作预测采样 ==========
            if (self.epoch % cfg.training.sample_every) == 0:
                with torch.no_grad():
                    batch = dict_apply(train_sampling_batch, 
                                      lambda x: x.to(device, non_blocking=True))
                    obs_dict = batch['obs']
                    gt_action = batch['action']
                    
                    result = policy.predict_action(obs_dict)
                    pred_action = result['action_pred']
                    mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                    step_log['train_action_mse'] = mse.item()
                    
                    if cfg.training.debug:
                        cprint(f"Action MSE: {mse.item():.6f}", 'magenta')

            # ========== 计算用于检查点保存的分数 ==========
            # 使用负损失作为分数 (higher is better)
            if val_loss_scalar is not None:
                step_log['test_mean_score'] = -val_loss_scalar
            else:
                step_log['test_mean_score'] = -train_loss

            # ========== 保存检查点 ==========
            if (self.epoch % cfg.training.checkpoint_every) == 0:
                if cfg.checkpoint.save_last_ckpt:
                    self.save_checkpoint()
                if cfg.checkpoint.save_last_snapshot:
                    self.save_snapshot()

                # 保存 top-k 检查点
                if cfg.checkpoint.save_ckpt:
                    metric_dict = {k.replace('/', '_'): v for k, v in step_log.items()}
                    
                    try:
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                        if topk_ckpt_path is not None:
                            self.save_checkpoint(path=topk_ckpt_path)
                    except Exception as e:
                        cprint(f"Error saving top-k checkpoint: {e}", 'red')

            # ========== 训练结束 ==========
            if USE_WANDB and wandb_run is not None:
                wandb_run.log(step_log, step=self.global_step)
            
            self.global_step += 1
            self.epoch += 1

        # 训练完成
        cprint("\n" + "=" * 50, 'green')
        cprint("训练完成！", 'green', attrs=['bold'])
        cprint("=" * 50, 'green')
        
        if USE_WANDB and wandb_run is not None:
            wandb_run.finish()
    
    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir
    
    def save_checkpoint(self, path=None, tag='latest', 
                       exclude_keys=None, include_keys=None, use_thread=False):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        else:
            path = pathlib.Path(path)
        
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)
            
        path.parent.mkdir(parents=False, exist_ok=True)
        
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict()
        }

        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                if key not in exclude_keys:
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload['state_dicts'][key] = value.state_dict()
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        
        if use_thread:
            self._saving_thread = threading.Thread(
                target=lambda: torch.save(payload, path.open('wb'), pickle_module=dill))
            self._saving_thread.start()
        else:
            torch.save(payload, path.open('wb'), pickle_module=dill)
        
        del payload
        torch.cuda.empty_cache()
        return str(path.absolute())
    
    def get_checkpoint_path(self, tag='latest', monitor_key='test_mean_score'):
        if tag == 'latest':
            return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        elif tag == 'best':
            checkpoint_dir = pathlib.Path(self.output_dir).joinpath('checkpoints')
            if not checkpoint_dir.exists():
                return pathlib.Path(self.output_dir).joinpath('checkpoints', 'latest.ckpt')

            all_checkpoints = os.listdir(checkpoint_dir)
            best_ckpt = None
            best_score = -float('inf')

            for ckpt in all_checkpoints:
                if 'latest' in ckpt:
                    continue
                try:
                    score_str = ckpt.split(f'{monitor_key}=')[1].split('.ckpt')[0]
                    score = float(score_str)
                    
                    if score > best_score:
                        best_ckpt = ckpt
                        best_score = score
                except (IndexError, ValueError):
                    continue
            
            if best_ckpt is None:
                cprint(f"No checkpoints with {monitor_key}, using latest", 'yellow')
                return pathlib.Path(self.output_dir).joinpath('checkpoints', 'latest.ckpt')
            
            return pathlib.Path(self.output_dir).joinpath('checkpoints', best_ckpt)
        else:
            raise NotImplementedError(f"tag {tag} not implemented")

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        
        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])
    
    def load_checkpoint(self, path=None, tag='latest',
                       exclude_keys=None, include_keys=None, **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        
        payload = torch.load(path.open('rb'), pickle_module=dill, map_location='cpu')
        self.load_payload(payload, exclude_keys=exclude_keys, include_keys=include_keys)
        return payload
    
    @classmethod
    def create_from_checkpoint(cls, path, exclude_keys=None, 
                               include_keys=None, **kwargs):
        payload = torch.load(open(path, 'rb'), pickle_module=dill)
        instance = cls(payload['cfg'])
        instance.load_payload(payload=payload, exclude_keys=exclude_keys,
                            include_keys=include_keys, **kwargs)
        return instance

    def save_snapshot(self, tag='latest'):
        path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open('wb'), pickle_module=dill)
        return str(path.absolute())
    
    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, 'rb'), pickle_module=dill)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath('config'))
)
def main(cfg):
    workspace = TrainManiFlowFuweiWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()