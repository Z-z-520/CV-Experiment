import os
import cv2
import shutil
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RET_OUT = os.path.join(PROJECT_ROOT, "result", "retrieval_out")
TEXT_OUT = os.path.join(PROJECT_ROOT, "result", "text_out")
SAMPLE_OUT = os.path.join(PROJECT_ROOT, "result", "sample")

# 保证目录存在
os.makedirs(TEXT_OUT, exist_ok=True)
os.makedirs(SAMPLE_OUT, exist_ok=True)

# 获取检索结果图片路径
def get_retrieval_result_images():
    suffix = (".jpg", ".png")
    img_list = []
    for root, _, files in os.walk(RET_OUT):
        for name in files:
            if name.endswith(suffix):
                img_list.append(os.path.join(root, name))
    return img_list

ret_img_list = get_retrieval_result_images()
print(f"待检测图片数量：{len(ret_img_list)}")

# ===================== 优化后的文字检测函数 =====================
def detect_text_region(img):
    """优化版场景文字检测，大幅过滤背景纹理、减少误检"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 高斯模糊：降噪，弱化细碎纹理（关键！减少背景误检）
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 自适应二值化，适配光影变化
    bin_img = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=19,
        C=6
    )

    # 形态学操作：针对横向文字调整核大小
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (8, 2))
    dilate_img = cv2.dilate(bin_img, kernel, iterations=1)

    # 查找轮廓
    contours, _ = cv2.findContours(dilate_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []

    for cnt in contours:
        x, y, rect_w, rect_h = cv2.boundingRect(cnt)
        # 1. 面积过滤：过滤极小噪点、超大背景块
        area = rect_w * rect_h
        if area < 80 or area > w * h * 0.2:
            continue
        # 2. 长宽比过滤：文字一般偏长条，纹理多为方形/不规则
        ratio = rect_w / (rect_h + 1e-6)
        if 1.2 < ratio < 12:
            boxes.append([x, y, x+rect_w, y+rect_h])

    return boxes

def draw_text_box(img, boxes):
    """在图片上绘制红色文字框"""
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    return img

# 批量文字检测
def batch_text_detect():
    print("开始批量文字检测...")
    for img_path in tqdm(ret_img_list):
        img = cv2.imread(img_path)
        if img is None:
            continue
        boxes = detect_text_region(img)
        img_draw = draw_text_box(img, boxes)
        save_name = os.path.basename(img_path)
        save_path = os.path.join(TEXT_OUT, save_name)
        cv2.imwrite(save_path, img_draw)
    print("文字检测全部完成，结果已保存")

# 筛选24组可视化样本
def select_24_samples():
    """从检测结果中挑选24组样本，放入sample文件夹"""
    all_detect_imgs = []
    suffix = (".jpg", ".png", ".jpeg")
    for root, _, files in os.walk(TEXT_OUT):
        for name in files:
            if name.lower().endswith(suffix):
                all_detect_imgs.append(os.path.join(root, name))

    print(f"text_out 总图片数：{len(all_detect_imgs)}")
    select_num = 24
    select_list = all_detect_imgs[:select_num]

    for idx, src_path in enumerate(select_list):
        dst_name = f"sample_{idx+1}.jpg"
        dst_path = os.path.join(SAMPLE_OUT, dst_name)
        shutil.copy(src_path, dst_path)

    print(f"已完成 {len(select_list)} 组样本筛选，存放至 sample 目录")

# 执行
if __name__ == "__main__":
    batch_text_detect()
    select_24_samples()
    print("===== 文字检测任务全部完成 =====")