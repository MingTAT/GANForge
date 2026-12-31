# GANForge · 机器的练习簿

从 [2023 年的代码和权重](https://github.com/MingTAT/GANForge/tree/a96ec6d4035120ceda5b14aefca69a9fd317f6ee) 出发，看看一团固定的噪声在训练中如何长出笔画。直接打开 [docs/index.html](docs/index.html) 即可在本机运行，不需要安装 Python、使用显卡或填写 API 密钥。

## 哪些来自 2023 年？

[gan.py](gan.py) 和 [gan_model.py](gan_model.py) 实现的是 PyTorch 全连接 GAN。旧说明把它称为 DCGAN，但原网络没有卷积层。生成器把 100 个数依次送入 256、512、784 个单元，最后用 Tanh 输出 28 × 28 个灰度值。判别器沿反方向压缩输入，最后输出一个真伪分数。

[generator.pth](generator.pth) 和 [discriminator.pth](discriminator.pth) 保留了当时保存的参数。没有当年的逐轮记录，无法还原那次训练每一轮的笔迹。页面中标有「2023 原权重」的结果来自这两个文件。时间轴、四个补充模型及演示用的手写识别器都在 2026 年重新训练。

旧脚本和权重原样保留。**请用下文的新脚本复现。** 直接执行历史版本的 `gan.py` 会把新权重写到原文件名，`gan_model.py` 还需要自行准备 `test.png`。

## 四个入口

1. **潜空间**　任选两个数字，拖动滑块。浏览器在两个 100 维向量之间做线性插值，再让生成器计算中间的笔画。每套权重的十个端点都从 5,000 个固定候选中按识别器分数选取。识别器另用前 20,000 张真实训练图练习了 6 轮。编号代表想找的数字，有些端点仍然很难辨认。旧模型的「压低灰底」只改变显示。
2. **训练回放**　同一列始终使用同一个输入。在 32 个固定输入中每次看 8 个，来回切换第 0、1、2、5、10、20、30、50、75、100 轮。第 0 轮尚未更新参数。图像和每轮平均损失均取自实际运行，未用识别器筛选。
3. **真假挑战**　每套模型的题库有 128 张 MNIST 测试图和 128 张模型生成图。每局随机各取 8 张并打乱，选出 8 张真图。人与判别器对同一批 16 张图逐张计分。判别器按原始数值计算，分数达到 0.5 即判为真。旧权重组的真图也使用灰底显示，避免背景直接泄露答案。页面读取预先算好的分数。
4. **五种模型**　第一行取调整组的前 8 个固定输入。其他四行分别训练了 DCGAN、VAE、条件 GAN 和扩散模型，保留 5 个轮次的 160 个样本。详见[对照记录与失败样例](comparison.md)。跨模型的同一列没有共同的数字标签。

### 两条训练轨迹如何产生

两组都读取 MNIST 训练集的前 4,096 张图片，从同样的初始权重开始，训练 100 轮。模型种子为 2023，固定输入种子为 726。两组使用二元交叉熵、学习率 0.0002 和 Adam 优化器。

| 2026 年重训 | 真实图像输入范围 | 批量 | Adam β₁ | 每轮批数 |
| --- | --- | ---: | ---: | ---: |
| 旧设置 legacy | 0 到 1 | 32 | 0.9 | 128 |
| 调整组 aligned | −1 到 1 | 64 | 0.5 | 64 |

旧设置沿用原脚本的灰度范围，生成器的输出范围仍是 −1 到 1。调整组对齐了灰度范围，同时改变了批量、优化器设置和更新次数。不能据此断言某个单独改动改善了结果。样本量小，损失低也不保证数字清晰或多样。

## 复现与检查

从仓库根目录运行。当前导出使用 Python 3.12、PyTorch 2.8.0 CPU、NumPy 2.3.5，前端测试使用 Node.js 24。只验证浏览器逻辑时无需安装 Python 依赖。

```sh
node --test tests/forge.test.cjs
```

[数据读取脚本](tools/dataset.py) 使用 `data/MNIST/raw/` 下四个标准 IDX 压缩文件，读取 60,000 张训练图和 10,000 张测试图及对应标签。本次使用的训练图压缩包来自 [torchvision 使用的 MNIST 镜像](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz)。如本地已有文件，先比对下表中的压缩包 MD5。

| 文件 | 本次读取的 MD5 |
| --- | --- |
| train-images-idx3-ubyte.gz | `f68b3c2dcbeaaa9fbdd348bbdeb94873` |
| train-labels-idx1-ubyte.gz | `d53e105ee54ea40749a09fcbcd1e9432` |
| t10k-images-idx3-ubyte.gz | `9fb629c4189551a2d022fa330f9573f3` |
| t10k-labels-idx1-ubyte.gz | `ec29112dd5afa0611ce80d1b7f02629c` |

以下命令采用本次使用的 Linux x86-64 和 Bash 环境。使用全新的临时目录保存本轮参数。导出脚本会更新 `docs/` 下的四个数据文件，建议在工作副本里运行。

```sh
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install numpy==2.3.5
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python tools/replay.py --mode legacy --out "$work/legacy.pt"
python tools/replay.py --mode aligned --out "$work/aligned.pt"
python tools/export.py "$work/aligned.pt" "$work/legacy.pt"
python tools/compare.py --workers 2
python tools/compare.py --check
node --test tests/forge.test.cjs
```

- [replay.py](tools/replay.py) 要求输出路径不存在。每个文件保留最后一组网络权重，以及所有指定轮次的采样记录。等两组都完成第 100 轮再导出。
- [export.py](tools/export.py) 将原权重、调整组和训练记录分别写入 `docs/archive.js`、`docs/new.js` 和 `docs/timeline.js`。不传参数时只更新原权重的演示数据。
- [compare.py](tools/compare.py) 写入 `docs/comparison.js`。单独加 `--check` 会核对 160 个输出的字节数，并重新计算初始的 32 个样本。不同硬件和软件版本可能产生数值差异。

## 前端精度与隐私

[浏览器推理代码](docs/engine.js) 使用按输出通道量化的 8 位权重。以每套模型的十个端点和浮点参考图对照，在 0 至 255 灰度范围内，当前版本的平均绝对误差约为 0.89（原权重）和 0.06（调整组）。这项检查衡量量化偏差，不能说明数字是否像真人书写。

页面随附模型参数和样本，在本机完成插值、选题和计分。实验不上传选择、不保存成绩，也不请求外部推理服务。通过网站访问时，浏览器仍需向托管方获取页面资源。点击项目链接会打开 GitHub。
