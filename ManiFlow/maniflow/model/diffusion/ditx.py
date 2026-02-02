# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DiT: https://github.com/facebookresearch/DiT
# RDT: https://github.com/thu-ml/RoboticsDiffusionTransformer
# --------------------------------------------------------

import re
import logging
from typing import Union, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Mlp, RmsNorm
from maniflow.model.diffusion.positional_embedding import SinusoidalPosEmb
from maniflow.model.diffusion.ditx_block import DiTXBlock, AdaptiveLayerNorm
from termcolor import cprint

logger = logging.getLogger(__name__)

'''
1. 什么是一致性流训练模型？一致性的含义是什么？是如何定义的？
'''

#最后一层
class FinalLayer(nn.Module):
    """
    DIT-X 的最终输出层，改编自 RDT (Robotics Diffusion Transformer)。
    作用：将 Transformer 的隐层特征映射回动作空间 (output_dim)。
    """
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        # 使用 RMSNorm 进行最终归一化，比 LayerNorm 更稳定
        self.norm_final = RmsNorm(hidden_size, eps=1e-6)
        # 近似 GELU 激活函数
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        # 最终的 MLP 映射，不使用 Dropout，输出维度为动作维度
        self.ffn_final = Mlp(in_features=hidden_size,
            hidden_features=hidden_size,
            out_features=out_channels, 
            act_layer=approx_gelu, drop=0)

    def forward(self, x):
        x = self.norm_final(x)
        x = self.ffn_final(x)
        return x
    
class DiTX(nn.Module):
    """
    一致性流训练模型 with a 扩散 Transformer backbone.
    """
    def __init__(
        self,
        input_dim: int,          # 输入动作/状态的维度
        output_dim: int,         # 输出动作的维度
        horizon: int,            # 预测的时间步长 (Action Horizon) 
        n_obs_steps: int = None, # 观测历史步数
        cond_dim: int = 256,     # 视觉条件特征的维度
        visual_cond_len: int = 1024, # 视觉 Tokens 的最大长度
        diffusion_timestep_embed_dim: int = 256, # 时间步嵌入维度
        diffusion_target_t_embed_dim: int = 256, # 目标时间步 (Consistency Target) 嵌入维度
        block_type: str = "DiTX", # Transformer 块类型
        n_layer: int = 12,       # Transformer 层数
        n_head: int = 12,        # 注意力头数
        n_emb: int = 768,        # 隐层维度 (Embedding Dimension)
        mlp_ratio: float = 4.0,  # MLP 扩充比例
        p_drop_attn: float = 0.1, # Attention Dropout
        qkv_bias: bool = False,
        qk_norm: bool = False,
        pre_norm_modality: bool = False, # 是否对模态输入进行预归一化 (Pre-norm)
        language_conditioned: bool=False, # 是否使用语言条件 
        language_model: str = "t5-small", # 默认使用 T5-small 作为语言编码器
    ):
        super().__init__()
        self.n_obs_steps = n_obs_steps
        self.visual_cond_len = visual_cond_len
        self.language_conditioned = language_conditioned
        self.pre_norm_modality = pre_norm_modality
        
        # 常量定义
        T = horizon
        self.T = T
        self.horizon = horizon

        ''' --- 1. 输入嵌入层 (Input Embedding Stem) ---'''
        self.hidden_dim = n_emb
        # 将低维动作/状态映射到 Transformer 隐层维度
        self.input_emb = nn.Linear(input_dim, n_emb)
        # 可学习的动作序列位置编码 (Positional Embedding)
        self.pos_emb = nn.Parameter(torch.zeros(1, T, n_emb))
        # 视觉条件嵌入：将视觉特征映射到隐层维度
        self.vis_cond_obs_emb = nn.Linear(cond_dim, n_emb)
        # 视觉序列专用的可学习位置编码
        self.vis_cond_pos_embed = nn.Parameter(
            torch.zeros(1, visual_cond_len * n_obs_steps, n_emb)
            )  
        
        # 视觉模态预归一化 (可选)
        if self.pre_norm_modality:
            # 使用 AdaLN 对视觉输入进行调节，增强模态融合的稳定性
            self.vis_norm = AdaptiveLayerNorm(
                dim=n_emb,
                dim_cond=n_emb,
            )

        ''' --- 2. 时间步编码 (Time Conditioning) ---'''
        # 论文核心：ManiFlow 引入了 "Consistency Training" 
        # 需要同时处理当前时间步 t 和目标时间步 target_t (用于计算一致性损失)。
        
        # 当前时间步 t 的编码器 (Flow Timestep)
        flow_timestep_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_timestep_embed_dim),
            nn.Linear(diffusion_timestep_embed_dim, diffusion_timestep_embed_dim * 4),
            nn.Mish(),        # 使用 Mish 激活函数
            nn.Linear(diffusion_timestep_embed_dim * 4, n_emb),
        )
        
        # 目标时间步 target_t 的编码器 (Target Timestep for Consistency)
        # 在 Flow Matching 训练中用于指示轨迹的终点或下一步位置
        flow_target_t_encoder = nn.Sequential(
            SinusoidalPosEmb(diffusion_target_t_embed_dim),
            nn.Linear(diffusion_target_t_embed_dim, diffusion_target_t_embed_dim * 4),
            nn.Mish(),
            nn.Linear(diffusion_target_t_embed_dim * 4, self.hidden_dim),
        )
        self.flow_timestep_encoder = flow_timestep_encoder
        self.flow_target_t_encoder = flow_target_t_encoder
        
        # 将 t 和 target_t 的特征融合，生成统一的时间条件 time_c
        self.timestep_target_t_adaptor = nn.Linear(self.hidden_dim * 2, self.hidden_dim)

        ''' --- 3. 语言条件 (Language Conditioning) ---'''
        if self.language_conditioned:
            #加载 T5 编码器 (冻结参数)
            self.load_T5_encoder(
                model_name=language_model,
                freeze=True)
            # 语言特征适配器：将 T5 的 512 维输出投影到 n_emb
            self.lang_adaptor = self.build_condition_adapter(
                "mlp2x_gelu", 
                in_features=self.language_encoder_out_dim, 
                out_features=n_emb
            )
            # 语言模态预归一化 (可选)
            if self.pre_norm_modality:
                self.lang_norm = AdaptiveLayerNorm(
                    dim=n_emb,
                    dim_cond=n_emb,
                )
            
        ''' --- 4. 构建 Transformer 主干 ---'''
        self.block_type = block_type
        if block_type == "DiTX":
            # 堆叠 DiTXBlock
            # DiTXBlock 支持 AdaLN-Zero 和 Cross-Attention 调节
            self.blocks = nn.ModuleList([
                DiTXBlock(n_emb, n_head, mlp_ratio=mlp_ratio, p_drop_attn=p_drop_attn, 
                    qkv_bias=qkv_bias, qk_norm=qk_norm) for _ in range(n_layer)
            ])
            cprint(f"[DiTX Transformer] Initialized {n_layer} DiTX blocks with hidden size {n_emb}, "
                    f"num heads {n_head}, mlp ratio {mlp_ratio}, dropout {p_drop_attn}, qkv_bias {qkv_bias}, qk_norm {qk_norm}", "cyan")
        
        '''--- 5. 输出层 ---'''
        self.final_layer = FinalLayer(n_emb, output_dim)

        # 初始化权重 (AdaLN-Zero 初始化策略)
        self.initialize_weights()
        cprint(f"[DiTX Transformer] Initialized weights for DiTX", "green")

        
        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )
    
    def build_condition_adapter(
        self, projector_type, in_features, out_features):
        """构建条件适配器 (通常是 MLP)，用于将不同模态特征投影到统一维度"""
        projector = None
        if projector_type == 'linear':
            projector = nn.Linear(in_features, out_features)
        else:
            # 解析 mlpDx_gelu 格式，例如 mlp2x_gelu
            mlp_gelu_match = re.match(r'^mlp(\d+)x_gelu$', projector_type)
            if mlp_gelu_match:
                mlp_depth = int(mlp_gelu_match.group(1))
                modules = [nn.Linear(in_features, out_features)]
                for _ in range(1, mlp_depth):
                    modules.append(nn.GELU(approximate="tanh"))
                    modules.append(nn.Linear(out_features, out_features))
                projector = nn.Sequential(*modules)

        if projector is None:
            raise ValueError(f'Unknown projector type: {projector_type}')

        return projector
    
    # --- T5 语言编码器相关方法 ---
    def load_T5_encoder(self, model_name, freeze=True):
        """加载 HuggingFace T5 模型并根据需要冻结权重"""
        from transformers import (
            T5Config,
            T5EncoderModel,
            AutoTokenizer
        )
        T5_model_name = ["t5-small", "t5-base", "t5-large", "t5-3b", "t5-11b"]
        assert model_name in T5_model_name, f"Model name {model_name} not in {T5_model_name}"
        encoder_name = model_name
        pretrained_model_id = f"google-t5/{encoder_name}"
        encoder_cfg = T5Config()
        self.language_encoder = T5EncoderModel(encoder_cfg).from_pretrained(
                pretrained_model_id
            )
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_id)
        if freeze:
            self.language_encoder.eval()
            # 冻结语言编码器参数，这是机器人学习中的常见做法，以保留预训练语义 
            for param in self.language_encoder.parameters():
                param.requires_grad = False

        self.language_encoder_out_dim = 512
        cprint(f"Loaded T5 encoder: {encoder_name}", "green")

    def encode_text_input_T5(self,
                             lang_cond,
                             norm_lang_embedding=False,
                             output_type="sentence",
                             device="cuda" if torch.cuda.is_available() else "cpu"
                             ):
        """使用 T5 对文本指令进行编码"""
        language_inputs = self.tokenizer(
            lang_cond,
            return_tensors="pt",
            padding=True,
            truncation=True,
            )
        input_ids = language_inputs["input_ids"].to(device)
        attention_mask = language_inputs["attention_mask"].to(device)
        encoder_outputs = self.language_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            )
        token_embeddings = encoder_outputs.last_hidden_state      # 返回 Token 级别的嵌入 (B, Seq_Len, Dim)
        if output_type == "token":
            return token_embeddings
        # 如果需要句子级别的嵌入，则取平均
        sentence_embedding = torch.mean(token_embeddings, dim=1).squeeze(1) # (B, 512)
        if norm_lang_embedding:
            sentence_embedding = F.normalize(sentence_embedding, p=2, dim=-1)

        return sentence_embedding

    def initialize_weights(self):
        """
        权重初始化逻辑。
        特别注意：AdaLN-Zero 初始化策略
        """
        for block in self.blocks:
            # Initialize self_attn's in_proj_weight and out_proj
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            if block.self_attn.in_proj_bias is not None:
                nn.init.zeros_(block.self_attn.in_proj_bias)
            
            nn.init.xavier_uniform_(block.self_attn.out_proj.weight)
            if block.self_attn.out_proj.bias is not None:
                nn.init.zeros_(block.self_attn.out_proj.bias)

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # DiT 特有的 AdaLN-Zero 初始化：
        # 将 adaLN 调制层的最后一个全连接层初始化为 0。
        # [cite_start]这样模型在训练初期表现为恒等映射 (Identity Function)，有助于训练稳定 [cite: 32, 156]。
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        

        # 普通嵌入层使用正态分布初始化
        nn.init.normal_(self.input_emb.weight, std=0.02)
        nn.init.constant_(self.input_emb.bias, 0) if self.input_emb.bias is not None else None

        # 位置嵌入层使用正态分布初始化
        nn.init.normal_(self.pos_emb, std=0.02)       
        # nn.init.constant_(self.pos_emb, 0) # not used 

        # 时间步编码器初始化
        for layer in self.flow_timestep_encoder:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
        
        # 目标时间步编码器初始化
        for layer in self.flow_target_t_encoder:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
        
        # 视觉条件嵌入初始化
        nn.init.normal_(self.vis_cond_obs_emb.weight, std=0.02)
        nn.init.constant_(self.vis_cond_obs_emb.bias, 0) if self.vis_cond_obs_emb.bias is not None else None

        # 时间步和目标时间步适配器初始化
        nn.init.normal_(self.timestep_target_t_adaptor.weight, std=0.02)
        nn.init.constant_(self.timestep_target_t_adaptor.bias, 0)

        if self.language_conditioned:
            # 语言条件适配器初始化
            nn.init.normal_(self.lang_adaptor[0].weight, std=0.02)
            nn.init.constant_(self.lang_adaptor[0].bias, 0) if self.lang_adaptor[0].bias is not None else None
            nn.init.normal_(self.lang_adaptor[-1].weight, std=0.02)
            nn.init.constant_(self.lang_adaptor[-1].bias, 0) if self.lang_adaptor[-1].bias is not None else None
        
        if self.pre_norm_modality:
            # 视觉条件的自适应层归一化初始化
            nn.init.zeros_(self.vis_norm.cond_linear.weight)
            nn.init.constant_(self.vis_norm.cond_linear.bias[:self.hidden_dim], 1.)
            nn.init.zeros_(self.vis_norm.cond_linear.bias[self.hidden_dim:])
            if self.language_conditioned:
                # 语言条件的自适应层归一化初始化
                nn.init.zeros_(self.lang_norm.cond_linear.weight)
                nn.init.constant_(self.lang_norm.cond_linear.bias[:self.hidden_dim], 1.)
                nn.init.zeros_(self.lang_norm.cond_linear.bias[self.hidden_dim:])

        # 最终层初始化：将最后一个线性层的权重和偏置初始化为0
        nn.init.constant_(self.final_layer.ffn_final.fc2.weight, 0)
        nn.init.constant_(self.final_layer.ffn_final.fc2.bias, 0)

    def get_optim_groups(self, weight_decay: float=1e-3):
        """
        获取优化器参数分组。
        逻辑：对 Linear 和 Attention 的权重应用 weight_decay，
        但对 Biases、LayerNorm、Embedding 等参数禁用 weight_decay 以提高稳定性。
        """
        # 将所有参数分离出来，以区分那些将经历正则化权重衰减和不会经历正则化权重衰减的参数
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, torch.nn.MultiheadAttention)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding, RmsNorm)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = "%s.%s" % (mn, pn) if mn else pn  # full param name

                if pn.endswith("bias"):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.startswith("bias"):
                    # MultiheadAttention bias starts with "bias"
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)

        # 特殊处理根 GPT 模块中的位置嵌入参数，不进行权重衰减
        no_decay.add("pos_emb")
        if self.vis_cond_pos_embed is not None:
            # 这是一个可学习的参数，因此我们不希望对其进行权重衰减
            no_decay.add("vis_cond_pos_embed") 

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert (
            len(inter_params) == 0
        ), "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert (
            len(param_dict.keys() - union_params) == 0
        ), "parameters %s were not separated into either decay/no_decay set!" % (
            str(param_dict.keys() - union_params),
        )

        # create the pytorch optimizer object
        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(list(decay))],
                "weight_decay": weight_decay,
            },
            {
                "params": [param_dict[pn] for pn in sorted(list(no_decay))],
                "weight_decay": 0.0,
            },
        ]
        return optim_groups

    def configure_optimizers(self, 
            learning_rate: float=1e-4, 
            weight_decay: float=1e-3,
            betas: Tuple[float, float]=(0.9,0.95)):
        optim_groups = self.get_optim_groups(weight_decay=weight_decay)
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas
        )
        return optimizer


    def forward(self, 
            sample: torch.Tensor, 
            timestep: Union[torch.Tensor, float, int], 
            target_t: Union[torch.Tensor, float, int], 
            vis_cond: torch.Tensor,
            lang_cond: Union[torch.Tensor, list, str] = None,
            **kwargs):
        """
        DiTX 模型的前向传播。
        输入:
            sample: (B, T, input_dim) - 当前带噪声的动作序列
            timestep: (B,) - 当前扩散时间步 t
            [cite_start]target_t: (B,) - 目标时间步 (Consistency Training 用) [cite: 73]
            vis_cond: (B, T_obs, vis_cond_dim) - 视觉特征输入
            lang_cond: (B,) - 语言指令列表或 Tensor
        输出:
            action: (B, T, output_dim) - 预测的动作或速度场 (Velocity Field)
        """

        '''--- 0. 处理输入序列 ---'''
        input_emb = self.input_emb(sample)    # (B, T, n_emb)
        x = input_emb + self.pos_emb          # 加上位置编码 (B, T, n_emb)
 

        ''' --- 1. 时间步条件编码 ---'''
        timesteps = timestep
        # 确保时间步是 Tensor 并移动到正确设备
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])
        timestep_embed = self.flow_timestep_encoder(timesteps) # (B, n_emb)
        

        '''--- 2. 处理目标时间步 (Target Time - for Consistency) ---'''
        target_ts = target_t
        if not torch.is_tensor(target_ts): 
            target_ts = torch.tensor([target_ts], dtype=torch.float32, device=sample.device)    
        elif torch.is_tensor(target_ts) and len(target_ts.shape) == 0:
            target_ts = target_ts[None].to(sample.device)
        target_ts = target_ts.expand(sample.shape[0])
        target_t_embed = self.flow_target_t_encoder(target_ts) # (B, n_emb)
        
        # 融合 t 和 target_t，生成用于 AdaLN 的全局时间条件 time_c
        time_c = torch.cat([timestep_embed, target_t_embed], dim=-1) # (B, 2*n_emb)
        time_c = self.timestep_target_t_adaptor(time_c) # (B, n_emb)
        

        '''--- 3. 处理视觉条件 (Visual Condition) ---'''
        vis_con_obs_emb = self.vis_cond_obs_emb(vis_cond) # (B, L, n_emb)
        # 加上视觉专用的位置编码
        vis_cond_pos_embed = self.vis_cond_pos_embed[:, :vis_cond.shape[1]]
        context_c = vis_con_obs_emb + vis_cond_pos_embed # (B, L, n_emb)
        
        # 如果启用 Pre-norm，使用时间条件 time_c 对视觉特征进行 AdaLN 调节
        if self.pre_norm_modality:
            context_c = self.vis_norm(context_c, time_c)


        '''--- 4. 处理语言条件 (Language Condition) ---'''
        if self.language_conditioned:
            assert lang_cond is not None
            # T5 编码文本 -> (B, L_lang, 512)
            lang_c = self.encode_text_input_T5(lang_cond, output_type="token", device=sample.device) # (B, L_lang, 512)
            # 投影到隐层维度
            lang_c = self.lang_adaptor(lang_c) # (B, L, D) or (B, D)
            if self.pre_norm_modality:
                lang_c = self.lang_norm(lang_c, time_c)
            # 将视觉 Token 和语言 Token 拼接作为 Cross-Attention 的上下文
            context_c = torch.cat([context_c, lang_c], dim=1) # (B, L + L_lang, n_emb)


        '''--- 5. 通过 Transformer Block (DiT-X) ---'''
        for block in self.blocks:
            x = block(x, time_c, context_c) # (B, T, n_emb)


        '''--- 6. 输出头 ---'''
        x = self.final_layer(x)
       
        # # 裁剪输出以匹配预测 Horizon (B, T, output_dim)
        x = x[:, -self.horizon:] # (B, T, out_channels)
        
        return x

if __name__ == "__main__":
    # Example usage of DiTX model
    torch.manual_seed(0)  # For reproducibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sample = torch.randn(2, 10, 16).to(device)  # Batch size 2, horizon 10, input_dim 16
    timestep = torch.tensor([1, 2]).to(device)  # Example timesteps for each sample in the batch
    target_t = torch.tensor([0.1, 0.2]).to(device)  # Example target_ts for each sample in the batch
    vis_cond = torch.randn(2, 256, 256).to(device)  # 5 time steps of visual condition
    lang_cond = ["This is a test sentence.", "Another test sentence."]
    model = DiTX(
        input_dim=16,
        output_dim=16,
        horizon=10,
        n_obs_steps=2,
        cond_dim=256,
        visual_cond_len=128,
        diffusion_timestep_embed_dim=256,
        diffusion_target_t_embed_dim=256,
        block_type="DiTX",
        n_layer=2,  # Reduced for testing
        n_head=8,
        n_emb=768,
        mlp_ratio=4.0,
        p_drop_attn=0.1,
        language_conditioned=True,
        pre_norm_modality=True,
    )
    model = model.to(device)
    output = model(sample, timestep, target_t, vis_cond, lang_cond)
    print("Output shape:", output.shape)  # Should be (2, 10, 768)
    assert output.shape == (2, 10, 16), "Output shape mismatch!"
    # Check if the model is initialized correctly
    logger.info("DiTX model initialized and tested successfully.")