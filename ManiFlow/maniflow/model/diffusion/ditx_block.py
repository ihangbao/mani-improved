# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DiT: https://github.com/facebookresearch/DiT
# RDT: https://github.com/thu-ml/RoboticsDiffusionTransformer
# --------------------------------------------------------

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.jit import Final
from einops.layers.torch import Rearrange
from timm.models.vision_transformer import Mlp, use_fused_attn

logger = logging.getLogger(__name__)

# --- 核心辅助函数：AdaLN 的具体执行操作 ---
def modulate(x, shift, scale):
    """
    AdaLN 的核心数学公式实现。
    x: 输入特征 (B, L, D)
    shift: 平移因子 beta (B, D) -> 需要 unsqueeze 变成 (B, 1, D) 以广播
    scale: 缩放因子 gamma (B, D) -> 需要 unsqueeze 变成 (B, 1, D)
    公式: y = x * (1 + scale) + shift
    注意: 这里用 (1 + scale) 是为了让初始状态 (scale=0) 时保持恒等映射。
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class AdaptiveLayerNorm(nn.Module):
    """
    自适应层归一化模块 (独立版)。
    主要用于 DiTX 主模型中对视觉/语言模态进行预处理 (Pre-norm)，
    根据时间步 t 动态调整模态特征的分布。
    """
    def __init__(
        self,
        dim,       # 特征维度
        dim_cond,  # 条件向量(时间嵌入)的维度
    ):
        super().__init__()

        # 基础 LayerNorm，关闭自带的 affine 参数 (即固定的 gamma/beta)，因为我们要自己生成
        self.ln = nn.LayerNorm(dim, elementwise_affine = False)
 
        # 线性层：将时间条件映射为 (scale, shift) 两组参数，所以输出维度是 dim * 2
        self.cond_linear = nn.Linear(dim_cond, dim * 2)

        # 条件调制网络：重排 -> 激活 -> 线性投影
        self.cond_modulation = nn.Sequential(
            Rearrange('b d -> b 1 d'),
            nn.SiLU(),
            self.cond_linear
        )

        # --- Zero 初始化 (关键) ---
        # 将线性层的权重和偏置初始化为 0 (bias 的 scale 部分设为 1 对应的对数或通过 modulate 中的 +1 处理)
        # 这里 bias[:dim] 初始化为 1，对应 scale 部分 (乘法因子默认是 1)
        # bias[dim:] 初始化为 0，对应 shift 部分 (加法因子默认是 0)
        nn.init.zeros_(self.cond_linear.weight)
        nn.init.constant_(self.cond_linear.bias[:dim], 1.)
        nn.init.zeros_(self.cond_linear.bias[dim:])

    def forward(
        self,
        x,
        cond = None   # 这里的 cond 就是时间嵌入 time_c
    ):
        x = self.ln(x)   #先做标准归一化
        # 将 cond 映射并切分为 gamma (scale) 和 beta (shift)
        gamma, beta = self.cond_modulation(cond).chunk(2, dim = -1)
        # 应用动态参数
        x = x * gamma + beta

        return x

class CrossAttention(nn.Module):
    """
    交叉注意力层 (支持 Flash Attention)。
    用于动作序列 (Query) 与多模态上下文 (Key/Value) 之间的交互。
    """
    fused_attn: Final[bool]
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0,
            proj_drop: float = 0,
            norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()     # 检查是否支持加速版 Attention

        #Q 来源于动作序列 (Action)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        # K, V 来源于上下文 (Visual + Language)
        # 输出维度是 dim * 2，因为要同时生成 K 和 V
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        # QK Norm: 一种稳定训练的技巧 (比如 ViT-22B 中使用)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
    
    def forward(self, x: torch.Tensor, c: torch.Tensor, 
                mask: None) -> torch.Tensor:
        """
        x: 动作序列 (Batch, N_action, Dim) -> Query
        c: 上下文序列 (Batch, N_context, Dim) -> Key, Value
        """
        B, N, C = x.shape
        _, L, _ = c.shape
        
        # 计算 Q (动作)
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # 计算 K, V (多模态上下文)
        # c 是视觉和语言特征的拼接
        kv = self.kv(c).reshape(B, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)# 分离 K 和 V
        q, k = self.q_norm(q), self.k_norm(k) 

        # 处理 Mask (如果有)
        if mask is not None:
            mask = mask.reshape(B, 1, 1, L)
            mask = mask.expand(-1, -1, N, -1)
        
        # 计算 Attention
        if self.fused_attn:
            # 使用 PyTorch 内置的优化 Attention (FlashAttention)
            x = F.scaled_dot_product_attention(
                query=q,
                key=k,
                value=v,
                dropout_p=self.attn_drop.p if self.training else 0.,
                attn_mask=mask
            )
        else:
            # 标准 Attention 实现: Softmax(Q @ K^T / scale) @ V
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            if mask is not None:
                attn = attn.masked_fill_(mask.logical_not(), float('-inf'))
            attn = attn.softmax(dim=-1)
            if self.attn_drop.p > 0:
                attn = self.attn_drop(attn)
            x = attn @ v
            
        # 还原维度并输出
        x = x.permute(0, 2, 1, 3).reshape(B, N, C)
        x = self.proj(x)
        if self.proj_drop.p > 0:
            x = self.proj_drop(x)
        return x

class DiTXBlock(nn.Module):
    """
    DiT-X 的核心 Transformer 块。
    结构类似 Transformer Decoder，包含：
    1. Self-Attention (动作序列内部交互)
    2. Cross-Attention (动作与多模态交互)
    3. MLP (前馈网络)
    所有子模块都由 AdaLN-Zero 进行时间调节。
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, p_drop_attn=0., qkv_bias=False, qk_norm=False, 
                 **block_kwargs):
        super().__init__()
        
        self.hidden_size = hidden_size

        # 1. 自注意力 (处理动作序列的时序依赖)
        self.self_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, 
                                            dropout=p_drop_attn,
                                            )
        
        # 2. 交叉注意力 (融合视觉和语言信息)
        self.cross_attn = CrossAttention(
            dim=hidden_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_norm=qk_norm,
            norm_layer=nn.LayerNorm, **block_kwargs
        )
       
        # MLP
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")  # Standard GELU
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0.0)

        # 基础归一化层 (会被 AdaLN 调制，所以关闭 affine)
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)  # For self-attention
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)  # For cross-attention
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)  # For MLP

        # --- 核心：AdaLN 调制生成器 ---
        # 这里的 modulation_size = 9 * hidden_size，为什么是 9？
        # 因为有 3 个子模块 (Self-Attn, Cross-Attn, MLP)
        # 每个子模块需要 3 组参数: shift (偏移), scale (缩放), gate (门控/残差权重)
        # 3 * 3 = 9
        modulation_size = 9 * hidden_size
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, modulation_size, bias=True)
        )
        
    def forward(self, x, time_c, context_c, attn_mask=None):
        """
        x: 动作序列 (Batch, Seq_Len, Dim)
        time_c: 融合了 timestep 和 target_t 的时间条件 (Batch, Dim)
        context_c: 多模态上下文 (Batch, Context_Len, Dim)
        """

        # 1. 生成所有调制参数
        # time_c 包含了普通流匹配的 t 和 一致性训练的 target_t 信息
        modulation = self.adaLN_modulation(time_c)

        # 2. 切分成 9 份
        chunks = modulation.chunk(9, dim=-1)
        
        # 提取参数: alpha(shift), gamma(scale), gate
        # Self-Attention 用
        shift_msa, scale_msa, gate_msa = chunks[0], chunks[1], chunks[2]
        
        # Cross-Attention 用  
        shift_cross, scale_cross, gate_cross = chunks[3], chunks[4], chunks[5]
        
        # MLP 用
        shift_mlp, scale_mlp, gate_mlp = chunks[6], chunks[7], chunks[8]


        # --- Block 1: Self-Attention ---
        # modulate: 应用 AdaLN (归一化 + 缩放 + 偏移)
        normed_x = modulate(self.norm1(x), shift_msa, scale_msa)  # Shape: (batch_size, seq_length, hidden_size)
        self_attn_output, _ = self.self_attn(normed_x, normed_x, normed_x, attn_mask=attn_mask)  # Shape: (batch_size, seq_length, hidden_size)
        # 门控残差连接: x + gate * output
        # gate 控制了该模块对最终结果的贡献度 (初始为 0，逐渐学习)
        x = x + gate_msa.unsqueeze(1) * self_attn_output  # Apply gating and residual connection
        

        # --- Block 2: Cross-Attention ---
        # 应用 AdaLN (使用独立的 shift/scale 参数)
        normed_x_cross = modulate(self.norm2(x), shift_cross, scale_cross)  # Apply adaLN to x before cross-attn
        # 与多模态上下文 context_c 交互
        cross_attn_output = self.cross_attn(normed_x_cross, context_c, mask=None)  # Shape: (batch_size, seq_length, hidden_size)
        # 门控残差
        x = x + gate_cross.unsqueeze(1) * cross_attn_output  # Apply gating and residual connection
       

        # --- Block 3: MLP ---
        # 应用 AdaLN
        normed_x_mlp = modulate(self.norm3(x), shift_mlp, scale_mlp)
        mlp_output = self.mlp(normed_x_mlp)
        # 门控残差
        x = x + gate_mlp.unsqueeze(1) * mlp_output  # Apply gating and residual connection

        return x