# 先运行这个脚本检查权重格式
import torch

weight_path = '/gz-data/RTDETR-ultra/weights/pkinet_t_o-rcnn_dotav1-ss.pt'
weights = torch.load(weight_path, map_location='cpu')

print("权重文件类型:", type(weights))
print("权重文件键:", weights.keys() if isinstance(weights, dict) else "不是字典")

if isinstance(weights, dict):
    for key in weights.keys():
        print(f"键: {key}, 类型: {type(weights[key])}")
        if hasattr(weights[key], 'shape'):
            print(f"    形状: {weights[key].shape}")