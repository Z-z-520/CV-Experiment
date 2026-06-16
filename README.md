# README.md
# 计算机视觉基础实验：图像检索 + 场景文字检测
课程：计算机视觉基础（M402013B）
实验内容：基于卷积神经网络的图像检索、基于传统图像处理的校园场景文字检测

## 一、项目简介
本项目完成两大计算机视觉实验任务：
1. **图像检索**：使用预训练 ResNet50 提取图像视觉特征，结合余弦相似度实现以图搜图，全程不使用类别标签，自动计算 P@20、P@40、P@60 检索精度并生成指标曲线。
2. **文字检测**：基于高斯模糊、自适应二值化、形态学运算与轮廓筛选，实现校园图片文字区域检测，自动筛选24组样本用于人工核验漏检、误检情况。

代码仅包含**推理测试逻辑**，无模型训练过程，符合实验演示视频录制要求。

## 二、运行环境
### 1. 基础环境
- Python 版本：3.8 / 3.9
- 操作系统：Windows / MacOS / Linux

### 2. 依赖库安装
打开终端，执行以下命令批量安装依赖：
```bash
pip install opencv-python numpy torch torchvision scikit-learn matplotlib tqdm
```

## 三、项目目录结构
```
CV_Lab/
├─ code/                    # 核心代码文件夹
│  ├─ data_preprocess.py    # 数据预处理、路径生成、图像标准化
│  ├─ image_retrieval.py    # 图像检索、特征提取、P@K计算、绘图、结果存图
│  └─ text_detection.py     # 文字检测、结果可视化、样本筛选
├─ dataset/                 # 实验数据集（base / query / data）
├─ result/                  # 程序自动生成的运行结果
│  ├─ retrieval_out/       # 图像检索结果图片
│  ├─ text_out/            # 文字检测标注图片
│  ├─ chart/               # P@K 曲线图
│  ├─ feature/             # 图像特征文件
│  └─ sample/              # 筛选后的24组标准可视化样本
├─ video/                  # 实验演示视频（MP4格式）
├─ .gitignore              # Git忽略配置（不上传数据集、结果等大文件）
└─ README.md               # 项目说明文档
```

## 四、数据集说明
数据集为交大视觉印象数据集，目录划分：
- `dataset/base`：检索基准图库（无关图片 + 交大主题图片）
- `dataset/query`：检索查询测试图库
- `dataset/data`：文字检测标注图库

> 注意：数据集文件较大，**本仓库不上传原始数据集**，请自行使用课程提供的数据集解压放置到对应目录。

## 五、运行步骤（严格按顺序执行）
1. 将课程数据集解压，放入 `CV_Lab/dataset/` 目录下
2. 打开终端/CMD，进入项目根目录 `CV_Lab`
3. 依次执行以下三条命令：

```bash
# 1. 数据预处理：校验图片、生成路径txt文件、初始化目录
python code/data_preprocess.py

# 2. 图像检索：构建特征库、相似度检索、计算P@K、保存检索图、生成曲线图
python code/image_retrieval.py

# 3. 文字检测：文字区域识别、绘制检测框、自动筛选24组实验样本
python code/text_detection.py
```

## 六、输出结果说明
1. 运行 `data_preprocess.py`
   - 根目录生成 `base_paths.txt`、`query_paths.txt`、`data_paths.txt` 路径文件
   - 自动创建所有结果文件夹

2. 运行 `image_retrieval.py`
   - `result/feature`：保存图像特征文件
   - `result/retrieval_out`：保存所有检索结果图片
   - `result/chart`：保存 P@K 精度曲线图
   - 终端输出平均 P@20、P@40、P@60 指标

3. 运行 `text_detection.py`
   - `result/text_out`：保存带红色文字检测框的图片
   - `result/sample`：自动筛选出24组可视化样本（实验要求样本）

## 七、实验效果与问题说明
1. 图像检索：采用ResNet50全局特征 + 余弦相似度匹配，K值越大检索精准度越高，符合预期。
2. 文字检测：基于传统图像处理实现，对清晰、大字文本识别效果较好；
   - 存在问题：复杂纹理背景易产生**误检**，小字体、遮挡文字易出现**漏检**；
   - 优化方向：后续可使用深度学习文本检测模型（EAST/DB/PaddleOCR）提升精度。

## 八、补充说明
1. 代码已适配 CPU/GPU 自动切换，无显卡设备会自动使用CPU运行。
2. 所有代码仅做推理演示，无训练逻辑，可直接用于录屏演示。
3. 仓库为课程作业代码，仅供学习参考。
