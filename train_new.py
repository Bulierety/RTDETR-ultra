import warnings, os
import torch
import sys

# 添加项目根目录到Python路径
sys.path.insert(0, '/gz-data/RTDETR-ultra')

from ultralytics import RTDETR

def fix_weight_mapping(model, weight_path):
    """修复权重映射"""
    try:
        checkpoint = torch.load(weight_path, map_location='cpu')
        
        # 处理不同的权重格式
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        print("开始修复权重映射...")
        model_dict = model.model.state_dict()
        
        # 创建新的状态字典
        new_state_dict = {}
        loaded_count = 0
        
        for pk_key, pk_value in state_dict.items():
            # 关键修复：backbone. → model.0.
            new_key = pk_key.replace('backbone.', 'model.0.')
            
            # 对于新添加的HFP模块，如果没有预训练权重就跳过
            if any(x in new_key for x in ['hfp', 'enhancement']):
                if new_key not in model_dict:
                    print(f"⚠️  跳过新模块: {new_key}")
                    continue
            
            if new_key in model_dict and pk_value.shape == model_dict[new_key].shape:
                new_state_dict[new_key] = pk_value
                loaded_count += 1
                print(f"✅ 修复匹配: {pk_key} -> {new_key}")
            else:
                if new_key not in model_dict:
                    print(f"❌ 键不存在: {new_key}")
                else:
                    print(f"❌ 形状不匹配: {pk_key} -> {new_key} ({pk_value.shape} vs {model_dict[new_key].shape})")
        
        # 更新模型权重
        model_dict.update(new_state_dict)
        model.model.load_state_dict(model_dict, strict=False)
        
        print(f"\n🎉 权重修复完成: {loaded_count}/{len(state_dict)} 层")
        print("💡 注意：颈部权重不匹配是正常的，因为预训练权重来自不同的检测器架构")
        
        return model
        
    except Exception as e:
        print(f"❌ 权重加载失败: {e}") 
        print("⚠️  使用随机初始化权重继续训练...")
        return model

if __name__ == '__main__':
    print("🚀 开始PKINET-Light训练...")
    
    # 使用新的PKINET-Light轻量化配置
    model = RTDETR('/gz-data/RTDETR-ultra/ultralytics/cfg/models/rt-detr/rtdetr-pkinet-light.yaml')
    
    # 打印模型参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 模型参数统计:")
    print(f"   总参数: {total_params:,}")
    print(f"   可训练参数: {trainable_params:,}")
    
    # 检查预训练权重文件是否存在
    pretrain_path = '/gz-data/RTDETR-ultra/weights/pkinet_t_o-rcnn_dotav1-ss.pt'
    if os.path.exists(pretrain_path):
        print(f"🔍 找到预训练权重: {pretrain_path}")
        model = fix_weight_mapping(model, pretrain_path)
    else:
        print(f"⚠️  预训练权重不存在: {pretrain_path}")
        print("🚀 使用随机初始化权重开始训练")
    
    # 开始训练 - 优化训练参数
    model.train(data='/gz-data/RTDETR-ultra/VisDrone/data.yaml',
                cache=False,
                imgsz=640,
                epochs=400,  # 减少epochs，因为收敛更快
                batch=4,     # 增加batch_size，因为模型更轻量
                workers=4,
                project='runs/train',
                name='pkinet-light',
                patience=20,  # 早停参数
                lr0=0.0001,   # 学习率调整
                weight_decay=0.0001,
                warmup_epochs=5,
                )