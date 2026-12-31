# GANForge

[**Try it in the browser**](https://mingtat.github.io/GANForge/#studio) · [中文实验笔记](EXPERIMENTS.md) · [2023 archive](https://github.com/MingTAT/GANForge/tree/a96ec6d4035120ceda5b14aefca69a9fd317f6ee)

[![Watch a 3 turn into an 8 using the original GAN. Click to try the slider.](assets/ganforge.gif)](https://mingtat.github.io/GANForge/#studio)

What happens halfway between a handwritten 3 and an 8? Move the slider slowly. The two ends are points in a generator’s 100-dimensional input space. The model draws each step in between.

| Experiment | What to try |
| --- | --- |
| [Latent space](https://mingtat.github.io/GANForge/#studio) | Pick two digits. Compare the original generator with a small retrained model. Some endpoints are hard to read. |
| [Training replay](https://mingtat.github.io/GANForge/#time) | Follow one column from epoch 0 to 100. Keep the noise fixed and watch two training runs diverge. |
| [Real or generated?](https://mingtat.github.io/GANForge/#challenge) | Choose the eight real MNIST images out of sixteen. See where you disagree with the discriminator. |
| [Five models](https://mingtat.github.io/GANForge/#compare) | Step through the same five checkpoints for a fully connected GAN, DCGAN, VAE, conditional GAN and diffusion model. |

## July 2023 → December 2026

The original [training script](gan.py) and [model definitions](gan_model.py) use fully connected layers. The 2023 README called that network a DCGAN. A convolutional GAN is now included as a separate comparison. The original source, [generator](generator.pth), [discriminator](discriminator.pth) and MNIST files are unchanged.

The original weights survived, but intermediate checkpoints did not. The replay comes from two new 100-epoch runs on the first 4,096 MNIST training examples. The four additional models each trained for 30 epochs. The [experiment records](EXPERIMENTS.md) and [comparison notes](comparison.md) explain sampling, parameter choices, failed outputs and how to rerun the experiments.

## Run locally

Open [docs/index.html](docs/index.html) in a browser, or serve the folder with Python.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

The browser runs the digit generator locally with quantized weights. It reads saved frames and discriminator scores for the other experiments. No GPU, API key or account is required.

```sh
node --test tests/forge.test.cjs
```

For training, follow [the reproduction steps](EXPERIMENTS.md). The historical script writes to the original weight filenames, so use the new scripts in [tools](tools/) to keep those files intact.

## Reference

Goodfellow et al., *Generative Adversarial Nets* (2014). The [original README](https://github.com/MingTAT/GANForge/blob/a96ec6d4035120ceda5b14aefca69a9fd317f6ee/README.md) records the project’s MIT license notice.
