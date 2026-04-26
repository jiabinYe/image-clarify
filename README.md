# image-clarify

一个简单的“图片清晰化/增强”小工具：支持批量处理、去噪、锐化、对比度增强与可选放大。

## 环境

- Windows + Python 3.12（你当前环境 OK）

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 用法

### 处理单张图片

```bash
python clarify.py --input input.jpg --output out.jpg
```

### 批量处理一个文件夹

```bash
python clarify.py --input ./in --output ./out --recursive
```

### 常用参数示例

- 更强锐化：

```bash
python clarify.py --input input.jpg --output out.jpg --sharpen 1.2
```

- 更强去噪（会更“糊”一点，通常配合锐化）：

```bash
python clarify.py --input input.jpg --output out.jpg --denoise 15 --sharpen 1.0
```

- 放大 2 倍（传统插值，适合先跑通流程）：

```bash
python clarify.py --input input.jpg --output out.jpg --scale 2
```

## 说明

这个版本默认走“传统图像增强”路线（OpenCV）：对大多数拍糊/轻微噪点/对比度不够的图片会有明显改善。

如果你希望做“AI 超分辨率（真正放大还清晰）”，我已经把项目结构留好了，下一步可以加一个可选的 Real-ESRGAN 推理模块（需要 PyTorch，体积较大）。

