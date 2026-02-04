"""
分析局部特征聚合的数学问题
验证当前的实现方式是否正确
"""

import torch
import numpy as np
import matplotlib.pyplot as plt

def analyze_current_method():
    """
    分析当前实现：logits_local = sum(logits * softmax(logits, dim=1), dim=1)

    这个实现的问题：
    对于每个类别c，计算：sum_i (logits_i,c * softmax(logits_:,c)_i)
    这会导致 logits_local[:,c] = sum_i (logits_i,c * exp(logits_i,c) / sum_j exp(logits_j,c))

    这个函数 f(x) = x * exp(x) / sum(exp(x)) 会导致：
    1. 高logits被过度放大
    2. 不同类别的logits受到不同程度的扭曲
    """

    print("=" * 80)
    print("分析当前的局部特征聚合方法")
    print("=" * 80)

    # 模拟一个场景：10个patches，5个类别
    N, C = 10, 5

    # 场景1：只有一个类别出现（单标签情况）
    print("\n场景1：单标签 - 只有类别0存在")
    print("-" * 80)
    logits = torch.zeros(1, N, C)
    logits[0, 0, 0] = 5.0   # patch 0 强烈预测类别0
    logits[0, 1, 0] = 3.0   # patch 1 中等预测类别0
    logits[0, 2, 0] = 1.0   # patch 2 弱预测类别0
    # 其他patch和类别接近0

    print(f"原始logits (类别0): {logits[0, :, 0].numpy()}")

    # 当前的实现
    w = torch.softmax(logits, dim=1)
    current_result = torch.sum(logits * w, dim=1)
    print(f"当前方法结果 (类别0): {current_result[0, 0].item():.4f}")

    # 对比：简单平均
    mean_result = torch.mean(logits, dim=1)
    print(f"简单平均 (类别0): {mean_result[0, 0].item():.4f}")

    # 对比：最大值
    max_result = torch.max(logits, dim=1)[0]
    print(f"最大值 (类别0): {max_result[0, 0].item():.4f}")

    # 场景2：多标签 - 两个类别在不同区域
    print("\n场景2：多标签 - 类别0和类别2在不同patch")
    print("-" * 80)
    logits = torch.zeros(1, N, C)
    # 类别0在前半部分
    logits[0, 0, 0] = 4.0
    logits[0, 1, 0] = 3.0
    logits[0, 2, 0] = 2.0
    # 类别2在后半部分
    logits[0, 5, 2] = 4.0
    logits[0, 6, 2] = 3.0
    logits[0, 7, 2] = 2.0

    print(f"类别0 logits: {logits[0, :, 0].numpy()}")
    print(f"类别2 logits: {logits[0, :, 2].numpy()}")

    # 当前的实现
    w = torch.softmax(logits, dim=1)
    current_result = torch.sum(logits * w, dim=1)
    print(f"\n当前方法结果:")
    print(f"  类别0: {current_result[0, 0].item():.4f}")
    print(f"  类别2: {current_result[0, 2].item():.4f}")

    # 对比：简单平均
    mean_result = torch.mean(logits, dim=1)
    print(f"\n简单平均:")
    print(f"  类别0: {mean_result[0, 0].item():.4f}")
    print(f"  类别2: {mean_result[0, 2].item():.4f}")

    # 对比：最大值
    max_result = torch.max(logits, dim=1)[0]
    print(f"\n最大值:")
    print(f"  类别0: {max_result[0, 0].item():.4f}")
    print(f"  类别2: {max_result[0, 2].item():.4f}")

    # 场景3：分析函数 f(x) = x * exp(x) / sum(exp(x)) 的性质
    print("\n场景3：分析聚合函数的数学性质")
    print("-" * 80)

    def f(x, all_x):
        """当前的聚合函数"""
        exp_x = torch.exp(all_x)
        return x * exp_x[0] / exp_x.sum()

    # 测试不同的logits分布
    test_cases = [
        ([5.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "一个强激活"),
        ([5.0, 4.9, 4.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "多个强激活"),
        ([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "均匀分布"),
    ]

    for logits_list, desc in test_cases:
        x = torch.tensor(logits_list).float()
        w = torch.softmax(x, dim=0)
        result = (x * w).sum().item()
        mean = x.mean().item()
        max_val = x.max().item()

        print(f"\n{desc}:")
        print(f"  原始logits: {logits_list}")
        print(f"  当前方法结果: {result:.4f}")
        print(f"  平均值: {mean:.4f}")
        print(f"  最大值: {max_val:.4f}")
        print(f"  比率 (当前/平均): {result/mean if mean > 0 else 0:.4f}")
        print(f"  比率 (当前/最大): {result/max_val if max_val > 0 else 0:.4f}")


def visualize_distortion():
    """可视化当前方法对logits的扭曲效应"""
    print("\n" + "=" * 80)
    print("可视化扭曲效应")
    print("=" * 80)

    # 创建一个范围
    x = torch.linspace(-5, 10, 100)

    # 对于不同的max值，计算扭曲
    plt.figure(figsize=(12, 8))

    scenarios = [
        ([5.0, 3.0, 1.0, 0.0, 0.0], "Low entropy"),
        ([5.0, 4.5, 4.0, 3.5, 3.0], "High entropy"),
    ]

    for i, (logits_list, title) in enumerate(scenarios):
        plt.subplot(2, 2, i+1)

        x_orig = torch.tensor(logits_list)
        w = torch.softmax(x_orig, dim=0)
        x_transformed = x_orig * w

        plt.bar(range(len(x_orig)), x_orig.numpy(), alpha=0.5, label='Original logits')
        plt.bar(range(len(x_transformed)), x_transformed.numpy(), alpha=0.5, label='After transformation')
        plt.xlabel('Patch index')
        plt.ylabel('Logit value')
        plt.title(f'{title}\nSum: {x_transformed.sum().item():.2f}')
        plt.legend()

    plt.tight_layout()
    plt.savefig('/home/czh/mnt/TaI-DPT/local_aggregation_analysis.png', dpi=150)
    print(f"可视化结果已保存到: /home/czh/mnt/TaI-DPT/local_aggregation_analysis.png")


def propose_correct_methods():
    """提出正确的实现方法"""
    print("\n" + "=" * 80)
    print("建议的正确实现方法")
    print("=" * 80)

    print("""
方法1: 简单平均（最简单，可能效果好）
    logits_local = torch.mean(logits_tok, dim=1)  # [B, C]

    优点：
    - 简单直接
    - 不会扭曲logits
    - 对所有patch一视同仁

    缺点：
    - 没有选择性，可能包含噪声


方法2: 最大值（适合检测型任务）
    logits_local = torch.max(logits_tok, dim=1)[0]  # [B, C]

    优点：
    - 保留最强的信号
    - 不会扭曲logits
    - 适合"是否存在"的判断

    缺点：
    - 只看最强patch，可能丢失信息


方法3: Top-K平均
    k = 5  # 选择top-5 patches
    topk_values, _ = torch.topk(logits_tok, k=k, dim=1)
    logits_local = torch.mean(topk_values, dim=1)  # [B, C]

    优点：
    - 有一定选择性
    - 过滤噪声
    - 不会严重扭曲logits

    缺点：
    - 需要调参k


方法4: 自适应加权（使用独立的注意力机制）
    # 不使用logits自己作为权重，而是使用patch特征
    attention_scores = patches_only.norm(dim=-1)  # [B, N]
    w = F.softmax(attention_scores, dim=1).unsqueeze(-1)  # [B, N, 1]
    patches_weighted = (patches_only * w).sum(dim=1)  # [B, D]
    logits_local = (patches_weighted @ self.text_features.t()) * scale + bias

    优点：
    - 权重独立于logits
    - 更合理的注意力机制

    缺点：
    - 更复杂
    - 需要额外的设计


方法5: 类别独立的注意力（推荐用于多标签）
    # 对每个类别独立地计算patch重要性
    # 使用patch与类别text特征的相似度，但不经过softmax
    sim = patches_only @ self.text_features.t()  # [B, N, C]
    # 使用ReLU过滤负相似度，然后归一化
    sim_positive = F.relu(sim)
    w = sim_positive / (sim_positive.sum(dim=1, keepdim=True) + 1e-8)  # [B, N, C]
    logits_local = (sim * w).sum(dim=1)  # [B, C]

    优点：
    - 对每个类别独立
    - 过滤负相关patches
    - 适合多标签场景

    缺点：
    - 需要处理sum=0的情况
    - 稍微复杂


方法6: GAP-style（类似CNN的全局平均池化）
    # 直接在特征层面聚合，而不是logits层面
    patches_aggregated = torch.mean(patches_only, dim=1)  # [B, D]
    logits_local = (patches_aggregated @ self.text_features.t()) * scale + bias

    优点：
    - 最符合CNN的GAP思想
    - 简单有效
    - 在CLIP论文中验证过

    缺点：
    - 完全没有选择性
    """)


if __name__ == "__main__":
    analyze_current_method()
    visualize_distortion()
    propose_correct_methods()

    print("\n" + "=" * 80)
    print("结论")
    print("=" * 80)
    print("""
当前的实现方式存在数学问题：
  logits_local = sum(logits * softmax(logits, dim=1), dim=1)

这会导致logits被非线性扭曲，使得高logits被过度放大，
不同类别受到不同程度的扭曲，最终影响多标签分类性能。

建议至少尝试方法1（简单平均）或方法6（GAP-style）来验证是否是这个问题。
    """)