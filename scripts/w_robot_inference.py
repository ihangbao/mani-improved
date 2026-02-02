import sys
import os
import pathlib
import time
import cv2
import numpy as np
import torch
import hydra
import msgpack
import asyncio
import websockets
from collections import deque
from termcolor import cprint
from omegaconf import OmegaConf

# --- 环境设置 (确保能引用到 ManiFlow 模块) ---
# 获取当前脚本所在目录
CURRENT_DIR = pathlib.Path(__file__).parent.absolute()
# 获取项目根目录 (ManiFlow_Policy) -> 往上跳一级
ROOT_DIR = str(CURRENT_DIR.parent)
# 将当前目录和 ManiFlow 子目录加入 Python 路径
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'ManiFlow'))

# 引入你的 Workspace 用于加载模型
# 注意：这里假设你的 workspace 文件名为 train_maniflow_fuwei_workspace.py
# 并且位于 ManiFlow/maniflow/workspace/ 目录下
from ManiFlow.maniflow.workspace.train_maniflow_fuwei_workspace import TrainManiFlowFuweiWorkspace

# 注册 eval resolver 防止加载配置文件时报错
OmegaConf.register_new_resolver("eval", eval, replace=True)

class InferenceServer:
    def __init__(self, checkpoint_path, host='0.0.0.0', port=8765, device='cuda:0'):
        self.host = host
        self.port = port
        self.device = torch.device(device)
        
        # --- 1. 加载模型 ---
        cprint(f"🚀 正在加载模型: {checkpoint_path}", 'cyan')
        
        # 使用 Workspace 的类方法直接从 checkpoint 恢复
        # 这会自动处理 Config、Model、EMA 和 Normalizer 的加载
        try:
            self.workspace = TrainManiFlowFuweiWorkspace.create_from_checkpoint(
                path=checkpoint_path
            )
        except Exception as e:
            cprint(f"❌ 模型加载失败: {e}", 'red')
            cprint("请确保你是在正确的环境下运行，并且 ManiFlow 代码路径正确。", 'yellow')
            raise e
        
        # 提取 Policy 模型 (优先使用 EMA 模型，因为效果通常更好)
        if self.workspace.cfg.training.use_ema:
            self.policy = self.workspace.ema_model
            cprint("✅ 使用 EMA 模型进行推理", 'green')
        else:
            self.policy = self.workspace.model
            cprint("✅ 使用标准模型进行推理", 'green')
            
        self.policy.eval()
        self.policy.to(self.device)
        
        # --- 2. 推理配置 ---
        # 历史观测长度 (n_obs_steps)
        self.n_obs_steps = self.workspace.cfg.policy.n_obs_steps
        cprint(f"ℹ️ 模型需要历史观测长度: {self.n_obs_steps}", 'blue')
        
        # 初始化观测队列 (用于堆叠历史帧)
        # 队列中存储处理好的字典
        self.obs_deque = deque(maxlen=self.n_obs_steps)
        
        # --- 3. 相机映射配置 ---
        # 键: 机器人客户端发送的 key (msgpack协议)
        # 值: 模型训练时使用的 key (dataset/config)
        self.camera_map = {
            'base_rgb_images': 'camera_top',
            'low_rgb_images': 'camera_middle',
            'left_wrist_rgb_images': 'camera_left_wrist',
            # 如果模型训练时用了右手，可以解开下面这行
            # 'right_wrist_rgb_images': 'camera_right_wrist' 
        }

    def process_image(self, img_bytes):
        """解压并预处理图像"""
        if not img_bytes:
            return None
            
        # 1. 解压 JPEG/PNG
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR) # BGR 格式
        
        if img is None:
            return None

        # 2. 调整大小 (确保是 640x480)
        # 你的模型输入是 640x480，如果客户端发来不一样的大小需要缩放
        if img.shape[0] != 480 or img.shape[1] != 640:
            img = cv2.resize(img, (640, 480))
            
        # 3. 归一化 & 通道变换
        # (H, W, C) -> (C, H, W), 0-255 -> 0.0-1.0
        img = img.astype(np.float32) / 255.0
        img = np.moveaxis(img, -1, 0) 
        return img

    def get_action(self, robot_data):
        """核心推理逻辑"""
        current_obs = {}
        
        # --- 1. 解析关节状态 ---
        # 客户端发来的是弧度列表
        state = np.array(robot_data['state'], dtype=np.float32)
        current_obs['agent_pos'] = state
        
        # --- 2. 解析图像 ---
        for protocol_key, model_key in self.camera_map.items():
            # 检查数据包里是否有这个相机的数据
            if protocol_key in robot_data:
                img_info = robot_data[protocol_key]
                img_data = self.process_image(img_info.get('data', b''))
                
                if img_data is not None:
                    current_obs[model_key] = img_data
                else:
                    # 如果数据为空或解压失败，生成全黑图防止报错 (但会警告)
                    # print(f"⚠️ 警告: 相机 {protocol_key} 数据为空")
                    current_obs[model_key] = np.zeros((3, 480, 640), dtype=np.float32)
            else:
                # 如果完全没发这个key，也补全黑图 (针对部分相机缺失的情况)
                # print(f"⚠️ 警告: 数据包缺少 {protocol_key}")
                current_obs[model_key] = np.zeros((3, 480, 640), dtype=np.float32)

        # --- 3. 维护历史队列 ---
        self.obs_deque.append(current_obs)
        
        # 冷启动处理：如果历史数据不够，复制当前帧填充
        while len(self.obs_deque) < self.n_obs_steps:
            self.obs_deque.append(current_obs)
            
        # --- 4. 组装 PyTorch Batch ---
        batch_obs = {}
        
        # 堆叠 agent_pos: List[(D,)] -> (1, T, D)
        states = np.stack([x['agent_pos'] for x in self.obs_deque])
        batch_obs['agent_pos'] = torch.from_numpy(states).unsqueeze(0).to(self.device)
        
        # 堆叠图像: List[(C,H,W)] -> (1, T, C, H, W)
        for model_key in self.camera_map.values():
            imgs = np.stack([x[model_key] for x in self.obs_deque])
            batch_obs[model_key] = torch.from_numpy(imgs).unsqueeze(0).to(self.device)
            
        # --- 5. 模型推理 ---
        with torch.no_grad():
            # policy.predict_action 返回字典 {'action_pred': tensor}
            # action_pred shape: (B, T_pred, D_action) -> (1, 16, 26)
            result = self.policy.predict_action(batch_obs)
            action_pred = result['action_pred'][0].cpu().numpy() # 取出 Batch 0
            
        # --- 6. 后处理 ---
        # 默认发送所有预测步数 (通常是16步)
        # 客户端会以固定频率执行这些动作
        action_to_send = action_pred
        
        return action_to_send.tolist()

    async def handler(self, websocket):
        """WebSocket 连接处理"""
        cprint(f"🤖 机器人客户端已连接: {websocket.remote_address}", 'green', attrs=['bold'])
        try:
            async for message in websocket:
                start_time = time.time()
                
                # 1. 解包数据
                try:
                    data = msgpack.unpackb(message, raw=False)
                except Exception as e:
                    print(f"❌ 数据解包失败: {e}")
                    continue
                
                # 2. 检查是否是观测数据
                if isinstance(data, dict) and 'state' in data:
                    task_id = data.get('task_id', 1)
                    part_id = data.get('part_id', 1)
                    
                    # 3. 推理
                    try:
                        action_sequence = self.get_action(data)
                        
                        # 4. 构造响应包 (符合你的新客户端协议)
                        response = {
                            "task_id": task_id,
                            "part_id": part_id,
                            "action_sequence": action_sequence,
                            "action_sequence_length": len(action_sequence),
                            "action_joint_length": len(action_sequence[0]) if len(action_sequence)>0 else 0,
                            "execute_state": 1  # 1: 执行中 (告诉客户端可以执行)
                        }
                        
                        # 5. 发送
                        await websocket.send(msgpack.packb(response))
                        
                        fps = 1 / (time.time() - start_time)
                        print(f"⚡ 推理完成 | 任务: {task_id} | 长度: {len(action_sequence)} | 耗时: {(time.time()-start_time)*1000:.1f}ms | FPS: {fps:.1f}", end='\r')
                        
                    except Exception as e:
                        print(f"\n❌ 推理过程出错: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    # 可能是握手消息或其他控制消息
                    msg_type = data.get("type", "unknown") if isinstance(data, dict) else "unknown"
                    print(f"ℹ️ 收到控制消息: {msg_type}")
                    
        except websockets.exceptions.ConnectionClosed:
            cprint("\n🔌 机器人断开连接", 'yellow')
        except Exception as e:
            cprint(f"\n❌ 连接处理错误: {e}", 'red')

    async def start(self):
        cprint(f"🚀 推理服务正在启动 -> ws://{self.host}:{self.port}", 'cyan', attrs=['bold'])
        # 设置较大的 max_size 以允许传输图片
        async with websockets.serve(self.handler, self.host, self.port, max_size=50*1024*1024):
            await asyncio.Future()  # run forever

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True, help='模型 Checkpoint 路径 (.ckpt)')
    parser.add_argument('--port', type=int, default=8765, help='WebSocket 端口')
    parser.add_argument('--device', type=str, default='cuda:0', help='推理设备')
    parser.add_argument('--ip', type=str, default='0.0.0.0', help='监听IP')
    args = parser.parse_args()

    server = InferenceServer(args.ckpt, host=args.ip, port=args.port, device=args.device)
    asyncio.run(server.start())