# ====================== 梯度排查代码片段 ======================
# 需插入到你的 test003.py 中：模型定义完成后、正式训练前
import torch
import torch.nn as nn

# 1. 第一步：强制设置模型为训练模式（解决误设 eval 模式的问题）
print("="*50)
model.train()  # 关键：确保模型处于训练模式，开启梯度计算
print(f"当前模型模式: {'训练模式（正常）' if model.training else '评估模式（异常！）'}")
print("="*50)

# 2. 第二步：检查参数梯度开关（解决参数被冻结的问题）
total_params = 0
trainable_params = 0
frozen_layers = []  # 记录被冻结的层

for name, param in model.named_parameters():
    param_count = param.numel()
    total_params += param_count
    if param.requires_grad:
        trainable_params += param_count
    else:
        frozen_layers.append(name)  # 收集冻结层名称

# 输出梯度状态统计
print(f"\n1. 参数梯度状态统计:")
print(f"总参数数量: {total_params:,}")
print(f"可训练参数数量: {trainable_params:,}")
print(f"可训练参数比例: {trainable_params/total_params*100:.2f}%")

# 若存在冻结层，打印具体层名（方便定位）
if frozen_layers:
    print(f"\n⚠️  发现 {len(frozen_layers)} 个冻结层（需检查是否误冻结）:")
    for idx, layer_name in enumerate(frozen_layers[:5]):  # 打印前5个（避免输出过长）
        print(f"   - {layer_name}")
    if len(frozen_layers) > 5:
        print(f"   - ... 还有 {len(frozen_layers)-5} 个冻结层")
else:
    print(f"\n✅ 所有层均未冻结，梯度开关正常")

# 3. 第三步：模拟前向+反向传播（验证梯度是否能正常生成）
print("\n" + "="*50)
print("2. 模拟反向传播，检查梯度是否生成:")

# 构造随机输入（模拟一张3通道、640x640的图片，符合YOLOv5输入规格）
dummy_input = torch.randn(1, 3, 640, 640)  # shape: [batch_size, channels, height, width]
dummy_target = torch.randn(1, 3, 80, 80, 8)  # 模拟目标标签（仅用于计算损失，无需真实标签）

# 前向传播：获取模型输出
model_output = model(dummy_input)

# 构造简单损失（仅用于触发反向传播，无需与真实任务一致）
if isinstance(model_output, tuple):
    loss = model_output[0].sum()  # 若输出是tuple，取第一个元素（通常是损失）求和
else:
    loss = model_output.sum()     # 若输出是tensor，直接求和

# 反向传播：计算梯度
loss.backward()

# 检查梯度是否存在（随机抽查3个参数层）
grad_exists = False
checked_layers = 0
for name, param in model.named_parameters():
    if param.requires_grad and param.grad is not None:
        # 检查梯度是否非全零（避免“梯度存在但全为0”的情况）
        if not torch.all(param.grad == 0):
            grad_exists = True
            print(f"✅ 层 [{name}] 梯度正常生成（非全零）")
            checked_layers += 1
            if checked_layers >= 3:  # 抽查3个层即可，无需全部检查
                break

if not grad_exists:
    print(f"⚠️  所有检查的层均未生成有效梯度（可能是反向传播流程异常）")
print("="*50)