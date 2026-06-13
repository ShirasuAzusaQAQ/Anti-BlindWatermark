# Anti-BlindWatermark

一个用于干扰图片盲水印提取的项目，支持 PNG、JPG、JPEG 图片。

项目当前提供两种模式：

| 模式 | 名称 | 适用场景 |
| --- | --- | --- |
| 1 | 像素扰动 | 对每个像素做轻微近似扰动 |
| 2 | 频域扰乱 | 针对频域水印逻辑进行扰乱 |
| 3 | 低对比度空间域水印 | 针对拉色阶后显形的弱可见图案水印 |

> [!IMPORTANT]
> 本项目仅用于处理你拥有权利或已获得授权处理的图片。请不要将它用于绕过他人作品的版权声明、来源标识或平台规则。

## 效果示例

下面示例展示了原图、被 `blind_watermark` 打上水印后的图片，以及经过本工具处理后的图片。

| 原图 | 打上水印 | 处理后                        |
| --- | --- |----------------------------|
| ![原图](<DEV/原图 阿洛娜万岁！.png>) | ![打上水印](<DEV/打上水印的.png>) | ![水印被破坏](<DEV/水印被破坏的.png>) |

> [!NOTE]
> 盲水印通常肉眼不可见，因此示例图的视觉差异可能很小。判断是否生效应以水印提取结果为准。

## 安装

建议使用 Python 3.10 或更高版本。

```bash
pip install -r requirements.txt
```

频域扰乱使用与 `blind_watermark` 同款的 OpenCV DCT 和 PyWavelets Haar DWT；如果只处理像素扰动模式，仍然可以只安装 `numpy`。

## 快速开始

交互式运行：

```bash
python3 main.py
```

程序会依次询问：

1. 选择模式
2. 输入图片路径
3. 输入输出路径
4. 输入扰动范围百分比
5. 频域扰乱模式下，选择是否额外处理 `s[1]`

## 命令行用法

### 像素扰动

```bash
python3 main.py \
  --mode 像素扰动 \
  --input input.png \
  --output output.png \
  --percent 1
```

像素扰动会把百分比换算为 RGB 单通道最大色阶变化。例如 `--percent 1` 约等于单通道最大变化 `3/255`。

### 频域扰乱

```bash
python3 main.py \
  --mode 频域扰乱 \
  --input watermarked.png \
  --output destroyed.png \
  --percent 80 \
  --no-s1
```

如果知道或想指定 `blind_watermark` 的 `password_img` 候选值：

```bash
python3 main.py \
  --mode 频域扰乱 \
  --input watermarked.png \
  --output destroyed.png \
  --percent 80 \
  --seed 123 \
  --no-s1
```

> [!TIP]
> 针对 `blind_watermark` 字符串水印，建议从 `80% --no-s1` 开始。实测中额外处理 `s[1]` 不一定更强，可能抵消主要奇异值 `s[0]` 的破坏效果。

### 低对比度空间域水印

```bash
python3 main.py \
  --mode 低对比度空间域水印 \
  --input watermarked.png \
  --output destroyed.png \
  --percent 60
```

这个模式面向正常观看不明显、拉色阶或曲线后会显形的水印。它会把细微色值差异归并到更粗的色阶，并对平坦区域做中值吸附。

> [!TIP]
> 可以从 `40%` 或 `60%` 开始测试。如果拉色阶后仍能看到图案，再提高到 `80%`。

## 支持格式

| 格式 | 读取 | 写出 | 说明 |
| --- | --- | --- | --- |
| `.png` | 支持 | 支持 | 使用项目内置 PNG 读写逻辑 |
| `.jpg` | 支持 | 支持 | 使用 OpenCV |
| `.jpeg` | 支持 | 支持 | 使用 OpenCV |

> [!WARNING]
> JPEG 是有损格式。即使不做频域扰乱，仅重新保存也可能带来轻微压缩损失。需要最大限度保留图像质量时，优先使用 PNG 输出。

## 模式说明

### 像素扰动

像素扰动模式会在像素值附近做轻微变化。它适合快速破坏较脆弱的像素级或低强度水印，但对鲁棒频域盲水印不一定有效。

特点：

- 每个像素至少扰动一个可见通道
- 支持 PNG、JPG、JPEG
- 扰动较直观，参数容易理解

### 频域扰乱

频域扰乱模式针对 `盲水印` 的嵌入逻辑设计。

该库大致会执行：

```text
BGR/RGB -> YUV -> Haar DWT -> CA 低频块 -> 4x4 DCT -> SVD -> 奇异值量化
```

本工具会复刻同款 `cv2 + pywt` 频域链路，对主要判定位进行定向翻转，并加入轻量 block 对齐破坏，从而降低或破坏原水印的可提取性。

特点：

- 更适合处理盲水印
- 使用 OpenCV DCT 和 PyWavelets DWT 贴近 `blind_watermark` 源码
- 对图片有一定频域扰动
- 扰动百分比越高，破坏越强，画质变化也可能更明显

### 低对比度空间域水印

低对比度空间域水印通常直接存在于像素颜色里，只是色值差异很小。拉色阶后能显形，说明它不一定是频域盲水印，而更像弱可见图案叠加或颜色偏移。

本工具会执行：

```text
像素色阶归并 -> 平坦区域检测 -> 局部中值吸附
```

特点：

- 适合处理拉色阶后显形的文字、图案、块状水印
- 比随机像素扰动更针对低对比度空间域信息
- 百分比越高，色阶归并越强，也更容易出现色阶断层

## 使用 `blind_watermark` 验证

如果你安装了 `blind_watermark`，可以用下面流程验证。

加水印：

```bash
blind_watermark --embed --pwd 1 DEV/abc.png "watermark text" test_outputs/embedded.png
```

提取水印：

```bash
blind_watermark --extract --pwd 1 --wm_shape 111 test_outputs/embedded.png
```

使用本工具破坏：

```bash
python3 main.py \
  --mode 频域扰乱 \
  --input test_outputs/embedded.png \
  --output test_outputs/destroyed.png \
  --percent 80 \
  --no-s1
```

再次提取：

```bash
blind_watermark --extract --pwd 1 --wm_shape 111 test_outputs/destroyed.png
```

如果输出变成乱码或提取失败，就说明扰乱已经生效。

## 参数参考

```bash
python3 main.py --help
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--mode` | 选择模式：`像素扰动` 或 `频域扰乱` |
| `--input` | 输入图片路径 |
| `--output` | 输出图片路径 |
| `--percent` | 扰动范围百分比 |
| `--seed` | 像素扰动/低对比度模式下用于复现随机扰动；频域扰乱模式下作为 `password_img` 候选值 |
| `--no-s1` | 频域扰乱模式下不处理第二奇异值 |

## 项目结构

```text
.
├── main.py                    # 命令行入口
├── image_io.py                # PNG/JPG/JPEG 图片读写分发
├── png_io.py                  # 内置 PNG 读写逻辑
├── pixel_destroy.py           # 像素扰动模式
├── blind_watermark_destroy.py # 频域扰乱模式
├── low_contrast_spatial_destroy.py # 低对比度空间域水印模式
├── requirements.txt           # Python 依赖
├── DEV/                       # 示例图片
└── test_outputs/              # 测试输出
```

## 注意事项

> [!CAUTION]
> 频域扰乱不是图像修复算法。它的目标是干扰水印提取，而不是恢复原始无水印图片。

> [!IMPORTANT]
> 对强鲁棒水印，扰动越强越可能破坏提取，但也越可能引入可见颗粒、色块或压缩损失。建议从较低百分比开始逐步提高。

## 一点点碎碎念
我始终认为技术是不分好坏的，具体取决于是谁用它。技术到好人手里怎么用都是好的，到坏人手里怎么样都是坏的。我开发这个项目的初衷是能让有需要的人用上更好的技术，而不是用来破坏版权信息，盗绘画作品。如果出现了大量的破坏这些维权信息的负面新闻，请告诉我，我会认真考虑是否要关闭这个仓库。

---

## 还有一件事
我承认盲水印是一种非常强大的技术，为此，我思考了很长时间。我甚至在怀疑自己是否要开发反盲水印，但是，当我看到某个社交媒体平台的随便一张手机截图都带有盲水印，当我看到有人通过盲水印技术**实施网络攻击**，我不认可这种做法。所以我开发了**Anti-BlindWatermark**。

因为，**“隐私是一项基本人权”**。
![](<你才是挑战者.png>)