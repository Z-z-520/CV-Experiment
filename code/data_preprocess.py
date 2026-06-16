import os
import cv2

# ========== 1. 全局路径配置 ==========
ROOT = os.path.dirname(os.path.abspath(__file__))  # code目录
PROJECT_ROOT = os.path.dirname(ROOT)

# 数据集路径
BASE_DIR = os.path.join(PROJECT_ROOT, "dataset", "base")
QUERY_DIR = os.path.join(PROJECT_ROOT, "dataset", "query")
DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "data")

# 结果路径
RET_OUT = os.path.join(PROJECT_ROOT, "result", "retrieval_out")
TEXT_OUT = os.path.join(PROJECT_ROOT, "result", "text_out")
CHART_OUT = os.path.join(PROJECT_ROOT, "result", "chart")
SAMPLE_OUT = os.path.join(PROJECT_ROOT, "result", "sample")
FEATURE_OUT = os.path.join(PROJECT_ROOT, "result", "feature")

# 批量创建文件夹
def make_dir():
    dir_list = [RET_OUT, TEXT_OUT, CHART_OUT, SAMPLE_OUT, FEATURE_OUT]
    for d in dir_list:
        os.makedirs(d, exist_ok=True)
    print("所有结果目录创建完成")

# ========== 2. 工具函数：获取有效图片路径（过滤损坏图） ==========
def get_valid_image_paths(folder):
    """遍历文件夹，返回可正常读取的图片完整路径"""
    suffix = (".jpg", ".jpeg", ".png", ".JPG", ".PNG")
    path_list = []
    for root, _, files in os.walk(folder):
        for name in files:
            if name.endswith(suffix):
                full_path = os.path.join(root, name)
                img = cv2.imread(full_path)
                if img is not None:  # 图片正常可读取
                    path_list.append(full_path)
    return path_list

# ========== 主入口 ==========
if __name__ == "__main__":
    make_dir()

    # 获取三类数据集路径
    base_paths = get_valid_image_paths(BASE_DIR)
    query_paths = get_valid_image_paths(QUERY_DIR)
    data_paths = get_valid_image_paths(DATA_DIR)

    print(f"base 有效图片数量：{len(base_paths)}")
    print(f"query 有效图片数量：{len(query_paths)}")
    print(f"data 有效图片数量：{len(data_paths)}")
    # 保存路径列表到文本文件
    def save_path_list(path_list, save_name):
        save_path = os.path.join(PROJECT_ROOT, f"{save_name}.txt")
        with open(save_path, "w", encoding="utf-8") as f:
            for p in path_list:
                f.write(p + "\n")
        print(f"{save_name} 路径列表已保存")

    save_path_list(base_paths, "base_paths")
    save_path_list(query_paths, "query_paths")
    save_path_list(data_paths, "data_paths")
import torch
import torchvision.transforms as transforms

# 图像标准化配置
IMG_W, IMG_H = 512, 512
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 预处理流水线：缩放、转张量、归一化
img_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_W, IMG_H)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def preprocess_single_image(img_path):
    """单张图片预处理，返回模型可用Tensor"""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR转RGB
    tensor = img_transform(img).unsqueeze(0).to(DEVICE)
    return tensor