# RSCR模型增强功能说明

## 概述
本次修改为RSCR模型添加了warm-up机制和特征对齐功能，以提高训练稳定性和模型性能。

## 主要修改

### 1. main.py文件修改

#### 新增功能：
- **Warm-up机制**：在训练的前`warmup_epochs`轮只使用分类损失，之后才加入对比损失和对齐损失
- **特征对齐损失**：使用Wasserstein距离和余弦相似度计算特征对齐损失
- **迭代特征更新**：每轮训练后存储更新后的特征，下一轮使用更新后的特征作为输入
- **增强的损失函数**：包含分类损失、对比损失、对齐损失、正则化损失和边缘损失

#### 新增参数：
```python
# Warm-up和对齐参数
parser.add_argument('--warmup_epochs', type=int, default=50)
parser.add_argument('--align_weight', type=float, default=0.1)
parser.add_argument('--lambda_wass', type=float, default=0.4)
parser.add_argument('--eta_weight', type=float, default=0.4)

# 额外损失权重
parser.add_argument('--reg_weight', type=float, default=0.1)
parser.add_argument('--edge_weight', type=float, default=0.1)
```

#### 核心函数：

**1. 特征对齐损失计算**
```python
def compute_alignment_loss(processed_rw, processed_node, lambda_wass=0.4):
    # 计算Wasserstein距离损失
    L_wass = sinkhorn_loss(processed_rw, processed_node)
    # 计算余弦相似度损失
    L_cos = torch.mean((1 - F.cosine_similarity(processed_rw, processed_node, dim=1)) ** 2)
    # 结合对齐损失
    L_align = lambda_wass * L_wass + (1 - lambda_wass) * L_cos
    return L_align
```

**2. 增强的损失函数**
```python
def compute_enhanced_loss(logits, labels, L_C, L_align, refined_x, original_x, 
                         epoch, warmup_epochs, contrast_weight, align_weight, 
                         reg_weight=0.1, edge_weight=0.1):
    # 基础分类损失
    ce_loss = F.cross_entropy(logits, labels)
    
    # Warm-up阶段：只使用分类损失
    if epoch <= warmup_epochs:
        total_loss = ce_loss
    else:
        # Warm-up后：加入所有损失项
        contrast_loss = contrast_weight * L_C
        align_loss = align_weight * L_align
        reg_loss = reg_weight * torch.norm(refined_x, p=2)
        edge_loss = edge_weight * torch.mean(torch.norm(refined_x - original_x, p=2, dim=1))
        total_loss = ce_loss + contrast_loss + align_loss + reg_loss + edge_loss
    
    return total_loss, loss_components
```

### 2. RSCR.py文件修改

#### 新增功能：
- **迭代特征更新支持**：forward方法支持使用更新后的特征作为输入
- **特征对齐损失**：在模型内部计算特征对齐损失
- **Warm-up机制**：根据当前epoch判断是否计算对齐损失

#### 修改的方法：

**1. forward方法**
```python
def forward(self, data, use_updated_features=False, updated_features=None):
    # 支持使用更新后的特征
    if use_updated_features and updated_features is not None:
        x_hidden = updated_features
    else:
        x_hidden = self.input_proj(x)
    
    # ... 其他处理逻辑 ...
    
    # 计算特征对齐损失（在warm-up阶段后）
    L_align = torch.tensor(0.0, device=refined_x.device)
    if self.current_epoch > self.warmup_epochs and self.training:
        processed_rw = x_hidden  # 随机游走特征
        processed_node = refined_x
        L_align = self.compute_alignment_loss(processed_rw, processed_node)
    
    # 返回更新后的特征用于下一轮迭代
    if self.training:
        return logits, L_C, L_align, refined_x
    else:
        return logits, L_C
```

**2. 新增方法**
```python
def sinkhorn_loss(self, x, y, num_iterations=3, temperature=0.1):
    """计算Sinkhorn距离作为Wasserstein距离的近似"""
    
def compute_alignment_loss(self, processed_rw, processed_node):
    """计算特征对齐损失"""
    
def update_epoch(self, epoch):
    """更新当前epoch，用于warm-up机制"""
```

## 使用方法

### 1. 基本训练
```bash
python main.py --dataset MUTAG --model_name RSCR --epochs 150 --warmup_epochs 50
```

### 2. 调整参数
```bash
python main.py --dataset MUTAG --model_name RSCR --epochs 150 \
    --warmup_epochs 50 --align_weight 0.1 --lambda_wass 0.4 \
    --contrast_weight 0.5 --reg_weight 0.1 --edge_weight 0.1
```

### 3. 带噪声训练
```bash
python main.py --dataset MUTAG --model_name RSCR --epochs 150 \
    --add_noise --noise_percentage 0.1 --warmup_epochs 50
```

## 参数说明

### Warm-up参数
- `warmup_epochs`: Warm-up阶段的轮数，建议设置为总epochs的1/3
- `align_weight`: 对齐损失权重，建议从0.1开始调优
- `lambda_wass`: Wasserstein距离权重，建议在0.3-0.7之间

### 损失权重
- `contrast_weight`: 对比学习损失权重
- `reg_weight`: 正则化损失权重，防止过拟合
- `edge_weight`: 边缘损失权重，保持特征平滑性

## 优势

1. **训练稳定性**：Warm-up机制让模型先学习基本分类任务，再逐步引入复杂正则化
2. **特征质量**：通过特征对齐确保结构修正后的特征质量
3. **迭代改进**：每轮使用更新后的特征，逐步改善特征表示
4. **鲁棒性**：多种损失函数的组合提高模型鲁棒性

## 注意事项

1. **内存管理**：对于大数据集，考虑限制`updated_features_storage`的大小
2. **随机游走特征**：当前代码中`processed_rw`使用原始特征作为占位符，实际使用时需要传入真实的随机游走处理后的特征
3. **参数调优**：建议根据具体数据集调整各种损失权重
4. **计算开销**：Sinkhorn算法会增加一定的计算开销，可以通过调整`num_iterations`参数平衡精度和效率