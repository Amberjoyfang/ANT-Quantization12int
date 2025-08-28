import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import quant_cuda

# Additional utilities for simulated annealing quantization
import math
from dataclasses import dataclass
from typing import Tuple

def _split_modes(mode: str):
    # "sa+ant-flint" / "sa+int" / "int+int" 等
    if "+" in mode:
        wmode, amode = mode.split("+", 1)
    else:
        wmode, amode = mode, mode
    return wmode, amode

class QuantBase():
    def _quantization(x, quant_grid):
        shape = x.shape
        quant_array = x.reshape(-1)
        quant_grid = quant_grid.type_as(quant_array)
        quant_array, _ = quant_cuda.quant(quant_array, quant_grid)
        quant_array = quant_array.view(shape)
        return quant_array

    @staticmethod
    def forward(real_val, quant_grid):
        with torch.no_grad():
            dequantized_val = QuantBase._quantization(real_val, quant_grid)
            return dequantized_val




class Quantizer(nn.Module):
    def __init__(self, mode="base", bit=8, is_signed=True, is_enable=False, is_input=False, args=None, operator=None):
        super(Quantizer, self).__init__()
        self.mode = mode
        self.is_input = is_input
        self.is_signed = is_signed
        self.is_enable = is_enable
        self.is_enable_activation = is_enable
        self.is_enable_weight = is_enable
        self.args = args
        self.operator = operator
        
        self.w_up = self.args.w_up
        self.a_up = self.args.a_up
        self.w_low = self.args.w_low
        self.a_low = self.args.a_low

        self.alpha = nn.Parameter(torch.tensor(1.0, requires_grad=True))
        self.register_buffer('bit', torch.tensor(bit))
        self.register_buffer('has_inited_quant_para', torch.tensor(0.0))
        self.register_buffer('quant_grid', torch.ones(2**bit))
        self.register_buffer('outliers', torch.ones(2**bit))
        self.has_custom_grid = False
        self.register_buffer('sa_basis', None)  # 形状稍后说明这是新增代码20250826凌晨 两行代码
        self.percent = self.args.percent / 100
        self.is_perchannel = True
        if is_input:
            # 输入不应该是逐通道量化！
            self.is_perchannel = False
        self.search = args.search
        self.mse = torch.tensor(0.0)
        self.has_custom_grid = False    # 有自定义码本（例如 SA）时，初始化不再覆盖 quant_grid
        self.sa_quant_data = None       # SA 量化后缓存的权重张量（tensor_forward 会优先返回它）


        ## debug
        self.name = None

        # 判断是否应使用模拟退火量化
        mode_lower = self.mode.lower() if isinstance(self.mode, str) else ""
        enable_by_mode = ("sa" in mode_lower) or ("anneal" in mode_lower)
        enable_by_search = False
        try:
            enable_by_search = bool(self.args.search) and (bit <= 6)
        except Exception:
            enable_by_search = False
        self.use_sa = enable_by_mode or enable_by_search

        # 用于存储模拟退火结果和缓存量化后权重的变量
        self.sa_result = None
        self.sa_quant_data = None

    def disable_input_quantization(self):
        self.is_enable_activation = False
        
    def enable_quantization(self, name):
        self.name = name
        self.is_enable = True

    def disable_quantization(self, name):
        self.name = name
        self.is_enable = False

    def update_signed(self, tensor):
        if tensor.min() < 0:
            self.is_signed = True

    @torch.no_grad()
    def int_value(self):
        bit_width = self.bit.item()
        B = bit_width
        if self.is_signed:
            B = bit_width - 1

        values = []
        values.append(0.)
        for i in range(1, 2 ** B):
            values.append(i)
            if self.is_signed:
                values.append(-i)
                
        values = torch.tensor(values, device=self.quant_grid.device) 
        values, _ = torch.sort(values)
        # add a bias to normalize the codebook (the threshold between outliers and normal values is 32)
        values *= 32 / (2 ** B)

        return values

    @torch.no_grad()
    def flint_value(self,  exp_base = 0):
        B = self.bit.item()
        if self.is_signed:
            B = B - 1
        value_bit = B
        assert(value_bit >= 2)

        exp_num =     value_bit * 2 - 1
        neg_exp_num = value_bit - 1
        pos_exp_num = value_bit - 1
        
        exp_max = pos_exp_num + exp_base
        exp_min = -neg_exp_num

        ## zero
        values = [0.]

        ## exponent negtive
        for i in range(0, neg_exp_num + 1):
            exp_bit = i + 2
            exp_value = -(exp_bit - 1)
            mant_bit = value_bit - exp_bit
            for j in range(int(2 ** mant_bit)):
                v = 2 ** exp_value * (1 + 2 ** (-mant_bit) * j)
                values.append(v)
                if self.is_signed:
                    values.append(-v)

        ## exponent zero
        exp_bit = 2
        exp_value = 0
        mant_bit = value_bit - exp_bit
        for j in range(int(2 ** mant_bit)):
            v = 2 ** (exp_value + exp_base) * (1 + 2 ** (-mant_bit) * j)
            values.append(v)
            if self.is_signed:
                values.append(-v)
                
        ## exponent positive     
        for i in range(1, pos_exp_num):
            exp_bit = i + 2
            exp_value = i
            mant_bit = value_bit - exp_bit
            for j in range(int(2 ** mant_bit)):
                v = 2 ** (exp_value + exp_base) * (1 + 2 ** (-mant_bit) * j)
                values.append(v)
                if self.is_signed:
                    values.append(-v)
                    
        ## max value
        values.append(2 ** exp_max)
        if self.is_signed:
            values.append(-2 ** exp_max)
            
        values = torch.tensor(values, device=self.quant_grid.device)
        values, _ = torch.sort(values)
        # add a bias to normalize the codebook (the threshold between outliers and normal values is 32)
        values *= 32 / (2 ** exp_max)

        return values
    
    # abfloat 
    @torch.no_grad()
    def outlier_value(self, exp_bit = 2, exp_base = 5):
        B = self.bit.item()
        if self.is_signed:
            B = B - 1
            
        value_bit = B
        mant_bit = value_bit - exp_bit
        values = []
        
        for i in range(exp_base, exp_base + 2 ** exp_bit):
            for j in range(int(2 ** mant_bit)):
                if i == exp_base and j == 0:
                    continue

                v = 2 ** i * (1 + 2 ** (-mant_bit) * j)
                values.append(v)
                if self.is_signed:
                    values.append(-v)
                    
        values = torch.tensor(values, device=self.quant_grid.device)
        values, _ = torch.sort(values)
                    
        return values
    
    @torch.no_grad()#0826凌晨新增代码 整个函数
    def set_sa_basis(self, basis: torch.Tensor):
        """
        basis: shape [K] 或 [C, K]。权重是 per-channel 量化，建议 [out_channels, K]。
        我们用一个简单且通用的 codebook 生成：所有 +/- 组合的线性叠加，
        并做一次范围归一化，让网格动态范围与 int/flint 类似。
        """
        self.mode = "sa"
        device = self.quant_grid.device

        if basis.dim() == 1:
            basis = basis.to(device)  # [K]
            # 生成 2^K 个符号组合（K<=6时可行），e.g. K=6 -> 64 个 code
            # combos in {-1, +1}^K，包含全零则稍后手动加 0
            K = basis.numel()
            assert K <= int(self.bit.item()), "K should not exceed bit width."
            # 生成 +/- 1 的组合
            combos = torch.stack(torch.meshgrid(*([torch.tensor([-1.0, 1.0], device=device)]*K), indexing='ij'), dim=-1).reshape(-1, K)
            values = combos @ basis
            # 加上 0，并去重、排序
            values = torch.cat([values, values.new_zeros(1)])
            values, _ = torch.sort(values.unique())
            # 归一到和 int 网格相近的阈值尺度（保持和现有 32 的阈值习惯一致）
            values = values * (32.0 / values.abs().max().clamp(min=1e-6))
            self.quant_grid.data = values
            self.has_custom_grid = True
            self.sa_basis = basis

        elif basis.dim() == 2 and not self.is_input:
            # per-channel: [C, K]
            # 当前实现的量化核是共享 quant_grid 的（1 维），严格逐通道 codebook 需要改更多代码。
            # 先给个“平均基底”的折中：把多通道基底做平均，得到单个 K 再按上法生成。
            avg_basis = basis.to(device).mean(dim=0)
            self.set_sa_basis(avg_basis)
        else:
            raise ValueError("Unsupported basis shape for SA.")

    @torch.no_grad()
    def mse_loss(self, quant_tensor, source_tensor, p=2.0, is_perchannel=True):
        if is_perchannel:
            mean_tensor =  (quant_tensor-source_tensor).abs().pow(p).view(quant_tensor.shape[0], -1).mean(-1).unsqueeze(1)
            return mean_tensor
        else:
            return (quant_tensor-source_tensor).abs().pow(p).mean()
        
    @torch.no_grad()
    def search_mse(self, tensor):
        if self.is_perchannel and (not self.is_input):
            if not self.args.no_outlier:
                mean = tensor.view(tensor.shape[0], -1).mean(dim=-1)
                std = tensor.view(tensor.shape[0], -1).std(dim=-1)
                x_max = torch.maximum((mean + 3 * std).abs(), (mean - 3 * std).abs())
            else:
                x_max, _ = tensor.view(tensor.shape[0], -1).abs().max(1)
            x_max = x_max.unsqueeze(1)            
            best_score = torch.ones_like(x_max) * 1e10
            alpha = x_max.clone()
            base_alpha = x_max.clone()
            lb = int(self.w_low)
            ub = int(self.w_up)
            for i in range(lb, ub, 2):
                new_alpha = base_alpha * (i * 0.01)
                self.alpha.data = new_alpha
                quant_tensor = self._forward(tensor)

                score = self.mse_loss(quant_tensor, tensor)
                alpha[score < best_score] = new_alpha[score < best_score]
                best_score[score < best_score] = score[score < best_score]
        else:        
            if not self.args.no_outlier:
                mean = tensor.mean()
                std = tensor.std()
                x_max = torch.maximum((mean + 3 * std).abs(), (mean - 3 * std).abs())
            else:
                x_max = tensor.abs().max()
            best_score = 1e10
            alpha = x_max.clone()
            base_alpha = alpha.clone()            
            lb = int(self.a_low)
            ub = int(self.a_up)
            for i in range(lb, ub, 2):
                new_alpha = base_alpha * (i * 0.01)
                self.alpha.data = new_alpha
                quant_tensor = self._forward(tensor)
                score = self.mse_loss(quant_tensor, tensor, p = 2, is_perchannel=False)
                if score < best_score:
                    best_score = score
                    alpha = new_alpha

        return best_score.sum(), alpha, (alpha / x_max).mean().item()

    @torch.no_grad()
    def search_adaptive_numeric_type(self, data):
        modes = []
        mse_list = []
        mode = self.mode
        if "-int" in mode or mode == "sa":
            self.mode = 'int'
            self.quant_grid.data = self.int_value()
            best_score_int, _, _ = self.search_mse(data)
            modes.append('int')
            mse_list.append(best_score_int.item())

        if "-flint" in mode or mode == "sa":
            self.mode = 'flint'
            self.quant_grid.data = self.flint_value()
            best_score_flint, _, _ = self.search_mse(data)
            modes.append('flint')
            mse_list.append(best_score_flint.item())

        mse_list = np.array(mse_list)
        mse_idx = np.argsort(mse_list)
        self.mode = modes[mse_idx[0]]

    @torch.no_grad()
    def _init_quant_para(self, data, data_b):
        with torch.no_grad():
            if self.has_inited_quant_para == 0:
                # ====== SA 路径：仅权重 && bit<=6 && 显式启用 use_sa ======
                if self.use_sa and (not self.is_input) and int(self.bit.item()) <= 6:
                    print(f"==> [Simulated Annealing] Searching for optimal basis for: {self.name}...")
                    # 1) 运行 SA，得到 basis / levels / codes 等
                    result = annealing_quantize(data, bit=int(self.bit.item()))
                    self.sa_result = result

                    # 2) 安装 SA 网格（levels 写入 quant_grid）
                    self.quant_grid.data = result.levels.to(self.quant_grid.data.device)
                    self.has_custom_grid = True  # 关键：告知后续不要再覆盖 codebook

                    # 3) 在 SA 的网格下搜索 alpha（scale）
                    _, self.alpha.data, _ = self.search_mse(data)

                    # 4) 生成并缓存量化后的权重（后续 forward 直接复用）
                    quant_data = self._forward(data)
                    self.sa_quant_data = quant_data
                    self.mse = self.mse_loss(quant_data, data, is_perchannel=self.is_perchannel).mean()

                    print("sa", end="\t")
                    print("%d-bit \t %s," % (self.bit.item(), self.name))
                    print(f"    Learned Basis: {result.basis.detach().cpu().numpy().tolist()}")

                    self.has_inited_quant_para.data = torch.ones_like(self.has_inited_quant_para)
                    return

                # ====== 常规路径：ANT / INT / FLINT ======
                self.update_signed(data)
                self.outliers.data = self.outlier_value()

                # alpha 的初值
                if self.is_perchannel:
                    x_max = data.view(data.shape[0], -1).abs().max(1).values
                    self.alpha.data = x_max.unsqueeze(1)
                else:
                    self.alpha.data = data.abs().max()

                # -------- 这里是你问的“不要覆盖自定义网格”的块 --------
                if not self.has_custom_grid:
                    if self.bit > 6:
                        # 位宽>6 直接用 int
                        self.mode = 'int'
                        self.quant_grid.data = self.int_value()
                    else:
                        # 位宽<=6：ANT 自适应仅在 "ant-" 前缀时触发
                        if "ant-" in self.mode:
                            self.search_adaptive_numeric_type(data)

                    # 根据最终 self.mode 设置 quant_grid
                    if self.mode == "flint":
                        self.quant_grid.data = self.flint_value()
                    elif self.mode == "int":
                        self.quant_grid.data = self.int_value()
                    elif self.mode == "sa":
                        # 允许用户用 --mode sa + set_sa_basis() 的组合：
                        # 如果真的是 sa，但还没安装自定义网格，就明确报错
                        raise RuntimeError("SA mode requires calling set_sa_basis() to install quant_grid.")
                    else:
                        raise RuntimeError("Unsupported mode: " + self.mode)
                # ---------------------------------------------------------

                # 在当前 quant_grid 下搜索更优 alpha
                _, self.alpha.data, alpha_ratio = self.search_mse(data)

                # 量化并计算误差
                quant_data = self._forward(data)
                self.mse = self.mse_loss(quant_data, data, 2, is_perchannel=self.is_perchannel).mean()

                # 打印当前采用的模式
                print(self.mode, end="\t")
                print("%d-bit \t %s," % (self.bit.item(), self.name))

                self.has_inited_quant_para.data = torch.ones_like(self.has_inited_quant_para)

         
    @torch.no_grad()   
    def _forward(self, data, display=False):
        scale = self.alpha / torch.max(self.quant_grid)
        
        if self.is_perchannel: 
            data = (data.view(data.shape[0], -1) / scale).view(data.shape)
        else:
            data = data / scale
            
        if not self.args.no_outlier:
            quant_grid = torch.cat((self.quant_grid, self.outliers), dim = 0)
        else:
            quant_grid = self.quant_grid
            
        quant_data = QuantBase.forward(data, quant_grid)
        shape = data.shape
        
        # Outlier Victim Pair Encoding
        if not self.args.no_outlier:
            quant_data = quant_data.view(-1)                
            mask = quant_data.abs() > 32
            victim_odd = torch.roll(mask, 1, -1)
            victim_odd[::2] = 0
            victim_even = torch.roll(mask & (~victim_odd), -1, -1)
            victim_even[1::2] = 0
            victim = victim_even | victim_odd
            quant_data = quant_data * (~victim)

        quant_data = quant_data.view(shape)
        tensor = (quant_data - data).detach() + data
        
        if self.is_perchannel:
            tensor = (tensor.view(tensor.shape[0], -1) * scale).view(data.shape)
        else:
            tensor = tensor * scale

        return tensor

    @torch.no_grad()
    def tensor_forward(self, tensor, input_tensor = None):
        if self.mode == "base":
            return tensor
        if not self.is_enable:
            return tensor
        if self.is_input:
            if not self.is_enable_activation:
                return tensor
        else:
            if not self.is_enable_weight:
                return tensor

        self._init_quant_para(tensor, input_tensor)

        # 如果已应用模拟退火量化，则重用缓存的张量
        # 而不是调用标准的 forward 方法
        if self.use_sa and (not self.is_input) and (self.sa_quant_data is not None):
            return self.sa_quant_data

        q_tensor = self._forward(tensor)

        return q_tensor    

class TensorQuantizer(Quantizer):
    def __init__(self, **kwargs):
        super(TensorQuantizer, self).__init__(**kwargs)

    def forward(self, tensor, input_tensor = None):
        return self.tensor_forward(tensor, input_tensor)

class Conv1dQuantizer(nn.Module):
    """
    Class to quantize given convolutional layer
    """
    def __init__(self, mode=None, wbit=None, abit=None, args=None):
        super(Conv1dQuantizer, self).__init__()
        assert mode is not None,'Quantizer is not initilized!'
        wmode, amode = _split_modes(mode)
        self.quant_weight = TensorQuantizer(mode=wmode, bit=wbit, is_signed=True, is_enable=True, args=args, operator=...)
        self.quant_input  = TensorQuantizer(mode=amode, bit=abit, is_signed=False, is_enable=True, args=args, operator=..., is_input=True)


    def set_param(self, conv):

        self.nf = conv.nf
        self.weight = nn.Parameter(conv.weight.data.clone())
        try:
            self.bias = nn.Parameter(conv.bias.data.clone())
        except AttributeError:
            self.bias = None
            
    def _conv_forward(self, x, weight):
        size_out = x.size()[:-1] + (self.nf,)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), weight)
        x = x.view(size_out)
        return x

    def forward(self, input):
        weight = self.quant_weight(self.weight, input)
        input = self.quant_input(input, self.weight)
        return self._conv_forward(input, weight)


class Conv2dQuantizer(nn.Module):
    """
    Class to quantize given convolutional layer
    """
    def __init__(self, mode=None, wbit=None, abit=None, args=None):
        super(Conv2dQuantizer, self).__init__()
        assert mode is not None,'Quantizer is not initilized!'
        wmode, amode = _split_modes(mode)
        self.quant_weight = TensorQuantizer(mode=wmode, bit=wbit, is_signed=True, is_enable=True, args=args, operator=...)
        self.quant_input  = TensorQuantizer(mode=amode, bit=abit, is_signed=False, is_enable=True, args=args, operator=..., is_input=True)

    def set_param(self, conv):
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        
        self.quant_weight.alpha.data = torch.ones([self.out_channels,1])

        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.weight = nn.Parameter(conv.weight.data.clone())
        try:
            self.bias = nn.Parameter(conv.bias.data.clone())
        except AttributeError:
            self.bias = None

    def _conv_forward(self, input, weight):
        return F.conv2d(input, weight, self.bias, self.stride,
                        self.padding, self.dilation, self.groups)

    def forward(self, input):
        weight = self.quant_weight(self.weight, input)
        input = self.quant_input(input, self.weight)
        return self._conv_forward(input, weight)


class LinearQuantizer(nn.Module):
    """
    Class to quantize given linear layer
    """
    def __init__(self, mode=None, wbit=None, abit=None, args=None):
        super(LinearQuantizer, self).__init__()
        assert mode is not None,'Quantizer is not initilized!'
        wmode, amode = _split_modes(mode)
        self.quant_weight = TensorQuantizer(mode=wmode, bit=wbit, is_signed=True, is_enable=True, args=args, operator=...)
        self.quant_input  = TensorQuantizer(mode=amode, bit=abit, is_signed=False, is_enable=True, args=args, operator=..., is_input=True)


    def set_param(self, linear):
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.quant_weight.alpha.data = torch.ones([self.out_features, 1])

        self.weight = nn.Parameter(linear.weight.data.clone())
        try:
            self.bias = nn.Parameter(linear.bias.data.clone())
        except AttributeError:
            self.bias = None

    def forward(self, input):
        weight = self.quant_weight(self.weight, input)
        input = self.quant_input(input, self.weight)
        return F.linear(input, weight, self.bias)


# ---------------------------------------------------------------------------
# Simulated annealing based weight quantization
# ---------------------------------------------------------------------------


@dataclass
class SAQuantizationResult:
    """Stores the result of simulated annealing quantization."""

    basis: torch.Tensor          # ★★★ 新增：存储找到的最优基底 ★★★
    levels: torch.Tensor         # 量化级别 (由基底生成的码本)
    codes: torch.Tensor          # 权重对应的码本索引
    outlier_mask: torch.Tensor   # 异常值掩码
    outlier_values: torch.Tensor # 编码后的异常值
    mse: float                   # 最终的均方误差

def _quantize_with_levels(
    w: torch.Tensor, levels: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize w to the nearest levels and return codes and MSE."""

    w_flat = w.view(-1) # 只展平，不增加维度
    levels_sorted, _ = torch.sort(levels)

    # --- 新增的分块计算逻辑 ---
    codes = torch.zeros_like(w_flat, dtype=torch.long)
    chunk_size = 1024 * 1024  # 每次处理约100万个元素

    for i in range(0, w_flat.numel(), chunk_size):
        w_chunk = w_flat[i:i+chunk_size].unsqueeze(1) # 对每个块增加维度
        dist_chunk = torch.abs(w_chunk - levels_sorted)
        codes[i:i+chunk_size] = torch.argmin(dist_chunk, dim=1)
    # --- 分块计算逻辑结束 ---

    q_w = levels_sorted[codes].view_as(w)
    mse = torch.mean((q_w - w) ** 2)
    return q_w, codes.view_as(w), mse


def _detect_outliers(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detect outliers using ``|x| > mean + 3 * std`` and zero them."""

    mean = w.mean()
    std = w.std()
    threshold = mean.abs() + 3 * std
    mask = torch.abs(w) > threshold
    w = w.clone()
    w[mask] = 0.0
    return w, mask


# ======================================================================= #
# |             ★★★ 这是全新的、基于基底搜索的算法 ★★★              | #
# ======================================================================= #

def _generate_codebook_from_basis(basis: torch.Tensor, bit: int) -> torch.Tensor:
    """根据基底向量生成码本"""
    n_levels = 2 ** bit
    # 创建每个级别的二进制系数矩阵, 形状为 (n_levels, bit)
    indices = torch.arange(n_levels, device=basis.device).unsqueeze(1)
    powers_of_2 = (2 ** torch.arange(bit - 1, -1, -1, device=basis.device)).unsqueeze(0)
    binary_coeffs = (indices // powers_of_2) % 2

    # 通过矩阵乘法生成码本: (n_levels, bit) @ (bit, 1) -> (n_levels,)
    codebook = torch.matmul(binary_coeffs.float(), basis.unsqueeze(1)).squeeze(1)
    return codebook

def annealing_quantize(
    w: torch.Tensor,
    bit: int = 6,
    n_iter: int = 2000,
    init_temp: float = 1.0,
    clip_ratio: float = 2.5,
) -> SAQuantizationResult:
    """使用模拟退火寻找最优基底 (basis) 并进行量化"""

    device = w.device
    w_clip, outlier_mask = _detect_outliers(w)
    std = w_clip.std()
    clip_val = clip_ratio * std
    w_clip = torch.clamp(w_clip, -clip_val, clip_val)

    basis = clip_val / (2 ** torch.arange(1, bit + 1, device=device).float())

    levels = _generate_codebook_from_basis(basis, bit)
    q_w, _, best_mse = _quantize_with_levels(w_clip, levels)
    best_basis = basis.clone()

    temp = init_temp
    anneal_rate = 0.99
    for _ in range(n_iter):
        perturb = torch.randn_like(basis) * temp * (clip_val / bit)
        proposal_basis = basis + perturb
        proposal_levels = _generate_codebook_from_basis(proposal_basis, bit)

        # =================================================================== #
        # |           ★★★ 关键修正：移除循环内部的强制归一化 ★★★          | #
        # =================================================================== #
        proposal_levels = torch.sort(proposal_levels).values

        q_w_prop, _, mse_prop = _quantize_with_levels(w_clip, proposal_levels)

        if mse_prop < best_mse or torch.rand(1).item() < math.exp((best_mse - mse_prop) / temp):
            basis = proposal_basis
            best_mse = mse_prop
            best_basis = proposal_basis

        temp *= anneal_rate

    # =================================================================== #
    # |         ★★★ 关键修正：只在循环结束后进行一次归一化 ★★★          | #
    # =================================================================== #
    final_levels = _generate_codebook_from_basis(best_basis, bit)
    final_levels = final_levels - final_levels.mean()
    if final_levels.abs().max() > 1e-9:
        final_levels = final_levels / final_levels.abs().max() * clip_val
    final_levels = torch.sort(final_levels).values

    q_w, codes, mse = _quantize_with_levels(w, final_levels) # 注意：这里用回原始的 w

    outlier_values = torch.zeros_like(w)
    if outlier_mask.any():
        scale = (2 ** 12 - 1) / clip_val
        outlier_values[outlier_mask] = torch.clamp(w[outlier_mask], -clip_val, clip_val) * scale

    return SAQuantizationResult(
        basis=best_basis,
        levels=final_levels,
        codes=codes,
        outlier_mask=outlier_mask,
        outlier_values=outlier_values.to(torch.int32),
        mse=float(mse.item()),
    )

def dequantize(result: SAQuantizationResult) -> torch.Tensor:
    """Reconstruct the tensor from :class:`SAQuantizationResult`."""

    values = result.levels[result.codes]
    if result.outlier_mask.any():
        clip_val = result.levels.max().abs()
        scale = (2 ** 12 - 1) / clip_val
        recovered = result.outlier_values.to(values.dtype) / scale
        values[result.outlier_mask] = recovered[result.outlier_mask]
    return values


def evaluate_perplexity(model: torch.nn.Module, data_loader) -> float:
    """Evaluate perplexity of a language model for comparison."""

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
    with torch.no_grad():
        for input_ids, labels in data_loader:
            logits = model(input_ids)[0]
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            total_loss += loss.item() * labels.numel()
            total_tokens += labels.numel()
    return math.exp(total_loss / total_tokens)