import os
import numpy as np
import torch
import torchvision.models as models
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from tqdm import tqdm
import shutil

# 读取路径列表（调用阶段一生成的txt）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 结果路径定义
RET_OUT = os.path.join(PROJECT_ROOT, "result", "retrieval_out")
FEATURE_OUT = os.path.join(PROJECT_ROOT, "result", "feature")
CHART_OUT = os.path.join(PROJECT_ROOT, "result", "chart")

def load_path_list(txt_name):
    path_list = []
    txt_path = os.path.join(PROJECT_ROOT, txt_name)
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if line:
                path_list.append(line)
    return path_list

# 加载所有图片路径
base_paths = load_path_list("base_paths.txt")
query_paths = load_path_list("query_paths.txt")

# 跨文件导入预处理函数与全局配置
import sys
sys.path.append(os.path.join(PROJECT_ROOT, "code"))
from data_preprocess import preprocess_single_image, DEVICE

# 确保检索结果文件夹存在
os.makedirs(RET_OUT, exist_ok=True)

# ===================== 构建特征提取模型 =====================
def build_feature_extractor():
    """加载预训练ResNet50，仅作为特征提取器，不使用分类信息"""
    model = models.resnet50(pretrained=True).to(DEVICE)
    # 移除最后一层分类头
    feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval()  # 推理模式
    return feature_extractor

extractor = build_feature_extractor()
print("特征提取模型加载完成")

# ===================== 批量提取base图库特征，保存特征库 =====================
def build_base_feature_database():
    """遍历base图库，提取所有特征并保存"""
    feat_save_path = os.path.join(FEATURE_OUT, "base_features.npy")
    all_features = []

    print("开始提取 base 图库特征...")
    with torch.no_grad():
        for path in tqdm(base_paths):
            img_tensor = preprocess_single_image(path)
            feat = extractor(img_tensor)
            feat = feat.squeeze().cpu().detach().numpy()
            all_features.append(feat)

    all_features = np.array(all_features)
    np.save(feat_save_path, all_features)
    print(f"特征库保存完成，特征维度：{all_features.shape}")
    return all_features

# 执行特征提取
base_features = build_base_feature_database()

# ===================== 单图检索 + 相似度排序 + 保存结果图 =====================
def single_image_retrieval(q_img_path, top_k=60):
    """单张查询图检索，返回Top-K结果路径，并保存检索图片"""
    # 提取查询图特征
    q_tensor = preprocess_single_image(q_img_path)
    q_feat = extractor(q_tensor).squeeze().cpu().detach().numpy()

    # 计算余弦相似度
    sim_score = cosine_similarity([q_feat], base_features)[0]
    # 相似度从高到低排序
    sort_index = np.argsort(-sim_score)
    top_index = sort_index[:top_k]
    top_result_paths = [base_paths[i] for i in top_index]

    # 新增：将检索结果图片保存到 retrieval_out 目录
    q_file_name = os.path.splitext(os.path.basename(q_img_path))[0]
    for idx, img_path in enumerate(top_result_paths):
        save_name = f"{q_file_name}_top{idx+1}.jpg"
        save_full_path = os.path.join(RET_OUT, save_name)
        shutil.copy(img_path, save_full_path)

    return top_result_paths

# ===================== 批量检索 + 计算 P@20 / P@40 / P@60 =====================
def calculate_p_k():
    """批量检索并计算平均P@K"""
    k_list = [20, 40, 60]
    p_record = {k: [] for k in k_list}

    print("开始批量检索并计算指标...")
    for q_path in tqdm(query_paths):
        top60_paths = single_image_retrieval(q_path, top_k=60)
        # 判定规则：文件名包含 bjtu 视为交大相关图片
        for k in k_list:
            topk = top60_paths[:k]
            hit = 0
            for p in topk:
                if "bjtu" in os.path.basename(p).lower():
                    hit += 1
            precision = hit / k
            p_record[k].append(precision)

    # 计算平均值
    avg_p = {}
    for k in k_list:
        avg = np.mean(p_record[k])
        avg_p[k] = round(avg, 2)
        print(f"平均 P@{k} = {avg}")
    return avg_p, k_list

# 执行指标计算
avg_p_result, k_values = calculate_p_k()

# ===================== 绘制P@K曲线图 =====================
def draw_pk_curve(avg_p, k_list):
    """绘制P@K折线图"""
    y = [avg_p[20], avg_p[40], avg_p[60]]
    plt.figure(figsize=(7, 4))
    plt.plot(k_list, y, marker="o", color="red", linewidth=2)
    plt.title("Image Retrieval P@K Curve")
    plt.xlabel("Top-K")
    plt.ylabel("Precision")
    plt.xticks(k_list)
    plt.grid(True, alpha=0.3)

    save_path = os.path.join(CHART_OUT, "pk_total_curve.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"P@K 曲线图已保存至：{save_path}")

# 绘图
draw_pk_curve(avg_p_result, k_values)
print("===== 图像检索任务全部完成 =====")