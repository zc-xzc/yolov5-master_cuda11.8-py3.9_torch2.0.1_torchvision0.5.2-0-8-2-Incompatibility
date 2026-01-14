import torch
from ultralytics import YOLO
from models.yolo import Model
from utils.general import check_yaml
from utils.torch_utils import model_info  # 官方参数计算工具（与官网一致）

# 1. 加载YOLOv5s官方模型（用官网配置，确保参数准确）
yolov5s_cfg = check_yaml("models/yolov5s.yaml")  # 官网配置文件
yolov5s = Model(yolov5s_cfg).to("cpu")  # 仅加载结构，不依赖权重

# 2. 加载你的模型（替换为你的模型路径，如"./best.pt"）
your_model = YOLO("D:\yolov5-master/runs/train\exp23\weights/best.pt").model.to("cpu")  # 你的模型

# 3. 定义对比函数（只输出官网级核心参数）
def compare_params(model, model_name):
    print(f"\n===== {model_name} 核心参数（与官网一致） =====")
    # 输入尺寸640×640（官网默认），verbose=0只输出总览，不打印层细节
    model_info(model, imgsz=640, verbose=0)

# 4. 输出对比结果
compare_params(yolov5s, "YOLOv5s 官网模型")
compare_params(your_model, "你的模型")