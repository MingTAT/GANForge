# GANForge · 机器习字帖

从 [2023 年的代码和权重](https://github.com/MingTAT/GANForge/tree/a96ec6d4035120ceda5b14aefca69a9fd317f6ee) 出发，看看一团固定的噪声在训练中如何长出笔画。直接打开 [docs/index.html](docs/index.html) 即可在本机运行，不需要安装 Python、使用显卡或填写 API 密钥。

## 哪些来自 2023 年？

[gan.py](gan.py) 和 [gan_model.py](gan_model.py) 实现的是 PyTorch 全连接 GAN。旧说明把它称为 DCGAN，但原网络没有卷积层。生成器把 100 个数依次送入 256、512、784 个单元，最后用 Tanh 输出 28 × 28 个灰度值。判别器沿反方向压缩输入，最后输出一个真伪分数。

[generator.pth](generator.pth) 和 [discriminator.pth](discriminator.pth) 保留了当时保存的参数。没有当年的逐轮记录，无法还原那次训练每一轮的笔迹。页面中标有「2023 原权重」的结果来自这两个文件。时间轴、四个补充模型及演示用的手写识别器都在 2026 年重新训练。

旧脚本和权重原样保留。**请用下文的新脚本复现。** 直接执行历史版本的 `gan.py` 会把新权重写到原文件名，`gan_model.py` 还需要自行准备 `test.png`。

## 五个可以自己验证的问题

### 1. 「3」在哪里变成「8」？

在[字形实验](https://mingtat.github.io/GANForge/?v=20261231-2#studio)中试着停在你第一次认出「8」的位置。在默认的 3 → 8 路径上，画面到 58% 时上圈第一次闭合，到 69% 时下圈也合上了。把亮度按 128 分界、沿上下左右检查连通性，只计至少 8 个像素且不通图像边缘的空白。改变测量方法，闭合时刻可能跟着改变。

浏览器在两个 100 维向量之间做线性插值，每一步都调用生成器。每套权重的十个端点从 5,000 个固定候选中按识别器分数选取。这个小型识别器用前 20,000 张真实训练图练习了 6 轮。编号是寻找的目标，有些端点很难辨认。旧模型默认按 `max(0, 2 × 灰度值 − 255)` 压低灰底。主图可切回原始灰底，测量仍用校正后的图像。

- **它会重复某一张训练图吗？** 对两套模型各 100 对有向端点，每对取 101 个位置，共 20,200 帧。将每帧与对应训练集逐张比较，按 784 个像素的均方根误差找最近原图，平局时取最小编号。原始模型的候选是旧脚本读取的完整 60,000 张 MNIST 训练图，调整组是前 4,096 张。页面自带最近样本、原编号、标签与索引，拖动时即时显示像素差。相似不能证明记忆，像素有差异也无法排除记忆。
- **哪一个输入影响笔画？** 对当前向量的每个坐标分别加减 1.5，找出两次结果中粗细或倾角差最大的一维。选中后可以自己在 −3 到 +3 之间微调。用两倍笔画面积除以四边周长估计粗细，用笔画横坐标对纵坐标回归估计倾角。改一个输入常会同时改变很多笔画。

### 2. 只挪一个像素会怎样？

[手写实验](https://mingtat.github.io/GANForge/?v=20261231-2#critic)实时运行 2023 年原始判别器。默认的真实样本向右移动一像素，分数从 0.98927 降为 0.00065。可以自己写一遍，也可以查看遮挡图。沿 7 × 7 网格依次遮去一个 4 × 4 区块，计算遮挡前后 sigmoid 之前的输出差。分数体现这个网络的判断，不能解释为一个数字来自人手的真实概率。

### 3. 训练每过一轮，笔画是怎么变的？

[回放](https://mingtat.github.io/GANForge/?v=20261231-2#time)可切换第 0、1、2、5、10、20、30、50、75、100 轮。每一列始终使用同一个输入，共 32 列。第 0 轮还没有更新权重。两次重训共保留 640 张固定样本，全部未筛选。下方秒表固定输入 03，另录初始化和其后全部 100 轮的图像、平均损失与累计训练时间。拖动时取最近已完成的一轮，不补帧。旧设置和调整组完成 100 轮的训练循环分别耗时 284.45 与 216.68 秒。

### 4. 你和判别器会同时看走眼吗？

[盲测](https://mingtat.github.io/GANForge/?v=20261231-2#challenge)每局随机打乱 8 张真迹和 8 张生成图。真迹从 MNIST 测试集的 128 张固定样本中抽取。2023 年留下的模型有 128 张生成图，两条重训轨迹各有 10 个阶段，每阶段从 32 列固定输出抽取。每一张都配有该阶段判别器对原始数值的打分，达到 0.5 判为真。答题者看压低灰底后按 128 切分的剪影，也知道真迹数量。机器读取原始输入，不知道每局配比。比较时请记住双方掌握的信息不同。

交卷后可以切回原图，查看双方的正确率，以及同一张生成图被双方误判为真的例子。个人记录用「被你当成真图的生成图数 ÷ 看到的生成图总数」比较已挑战的重训阶段，平局并列，2023 终点单列。只汇总当前页面内的作答，刷新或点清空就会重置。

### 5. 要求五种模型都写「7」，谁能听懂？

[五种模型对照](https://mingtat.github.io/GANForge/?v=20261231-2#compare)中，只有条件 GAN 接收 0–9 的标签。改数字时保持所有模型的输入噪声不变，再换一列比较结果。下方表格第一行取调整组的前 8 个固定输入，另四行各自保存五个轮次的 8 个样本。可继续观看扩散模型的 48 步去噪、DCGAN 中间特征图和 VAE 插值。测量数据与局限详见[对照记录](comparison.md)。

## 两条训练轨迹如何产生

两组都读取 MNIST 训练集的前 4,096 张图片，从同样的初始权重开始，训练 100 轮。模型种子为 2023，固定输入种子为 726。两组使用二元交叉熵、学习率 0.0002 和 Adam 优化器。

| 2026 年重训 | 真实图像输入范围 | 批量 | Adam β₁ | 每轮批数 |
| --- | --- | ---: | ---: | ---: |
| 旧设置 legacy | 0 到 1 | 32 | 0.9 | 128 |
| 调整组 aligned | −1 到 1 | 64 | 0.5 | 64 |

旧设置沿用原脚本的灰度范围，生成器的输出范围仍是 −1 到 1。调整组对齐了灰度范围，同时改变了批量、优化器设置和更新次数。不能据此断言某个单独改动改善了结果。样本量小，损失低也不保证数字清晰或多样。

## 复现与检查

从仓库根目录运行。当前导出使用 Python 3.12、PyTorch 2.8.0 CPU、NumPy 2.3.5，前端测试使用 Node.js 24。只验证浏览器逻辑时无需安装 Python 依赖。

```sh
node --test tests/*.cjs
```

[数据读取脚本](tools/dataset.py) 使用 `data/MNIST/raw/` 下四个标准 IDX 压缩文件，读取 60,000 张训练图和 10,000 张测试图及对应标签。本次使用的训练图压缩包来自 [torchvision 使用的 MNIST 镜像](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz)。如本地已有文件，先比对下表中的压缩包 MD5。

| 文件 | 本次读取的 MD5 |
| --- | --- |
| train-images-idx3-ubyte.gz | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| train-labels-idx1-ubyte.gz | `d53e105ee54ea40749a09fcbcd1e9432` |
| t10k-images-idx3-ubyte.gz | `9fb629c4189551a2d022fa330f9573f3` |
| t10k-labels-idx1-ubyte.gz | `ec29112dd5afa0611ce80d1b7f02629c` |

以下命令适用于 Linux x86-64 和 Bash。使用新的临时目录保存参数。导出脚本会更新工作副本中的网页数据文件。不同版本和硬件会造成计算误差，计时也会变化。

```sh
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install numpy==2.3.5
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python tools/replay.py --mode legacy --out "$work/legacy.pt"
python tools/replay.py --mode aligned --out "$work/aligned.pt"
python tools/export.py "$work/aligned.pt" "$work/legacy.pt"
python tools/export_critic.py discriminator.pth docs/critic.js
python tools/compare.py --check
for name in dcgan vae conditional diffusion; do
    python tools/compare.py --record "$name" --out "$work/$name.pt"
done
python tools/observations.py "$work"
node tools/interpolation.cjs > "$work/probes.bin"
python tools/nearest.py "$work/probes.bin"
node --test tests/*.cjs
python tools/offline.py "$work/GANForge.html"
```

- [replay.py](tools/replay.py) 的输出路径必须是新的。两组都完成第 100 轮后再导出。调整组会额外写出第 30 轮的 `aligned.pt.30`，用于公平比较同轮生成耗时。
- [export.py](tools/export.py) 按严格的参数名与形状加载两份历史权重，导出端点、模型和训练画面。单独运行时只更新原权重的演示数据。[export_critic.py](tools/export_critic.py) 保留原判别器的 32 位浮点权重。
- [compare.py](tools/compare.py) 的 `--check` 核对 160 张图的字节数并重算初始 32 张。`--record` 重训单个模型并保存参数。重新生成整个 `docs/comparison.js` 可用 `python tools/compare.py --workers 2`，会额外运行四次训练。
- [observations.py](tools/observations.py) 核对新训练与页面保存的全部输出，并导出秒表、盲测、条件模型、生成过程和对照数据。本次重跑的 640 张双轨样本和 160 张对照样本与原先 2026 年保存的画面逐字节一致。
- [interpolation.cjs](tools/interpolation.cjs) 用实际的 JavaScript 模型计算所有插值画面，[nearest.py](tools/nearest.py) 预先找到训练集近邻。[offline.py](tools/offline.py) 仅使用 Python 标准库，可单独运行，打包为一个全离线 HTML 文件。

## 前端精度与隐私

[浏览器代码](docs/engine.js)对三套生成器按输出通道量化成 8 位权重。在 0–255 灰度范围内，两套全连接生成器十个端点与浮点参考图的平均绝对误差分别为 0.892 和 0.057。条件 GAN 在所有 10 个标签、8 组噪声上的误差约 0.090。原判别器在 128 张真图上的分数与 PyTorch 参考值最大相差约 0.00000104。这些检查只量度导出偏差。

页面在本机计算插值、手写判断与成绩。实验不上传笔迹和选择，不请求外部推理服务。通过网站访问时浏览器会从托管方获取页面资源，点击项目链接会打开 GitHub。
