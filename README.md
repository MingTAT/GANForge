# GANForge — How Machines Learn to Create

[**Try it in the browser**](https://mingtat.github.io/GANForge/?v=20270101-1#studio) · [中文实验笔记](EXPERIMENTS.md) · [2023 archive](https://github.com/MingTAT/GANForge/tree/a96ec6d4035120ceda5b14aefca69a9fd317f6ee)

[![GANForge. When does a handwritten 3 become an 8? Open the interactive experiment.](assets/ganforge.gif)](https://mingtat.github.io/GANForge/?v=20270101-1#studio)

At what point does a **3** become an **8**? Drag the slider and stop when you see it. The 2023 generator draws every frame from a different point between two 100-dimensional inputs. Compare your answer with the moments when the strokes close.

| Open the experiment | What to try |
| --- | --- |
| [Latent Space Explorer](https://mingtat.github.io/GANForge/?v=20270101-1#studio) | Choose two digits. Change one of 100 coordinates to see how the stroke width and slant respond. Inspect the closest training image and the pixels that differ. |
| [Draw for the discriminator](https://mingtat.github.io/GANForge/?v=20270101-1#critic) | Shift a real sample one pixel to the right. Try your own handwriting, then hide a small patch to see how it affects the original network’s score. |
| [Training replay](https://mingtat.github.io/GANForge/?v=20270101-1#time) | Watch two runs diverge from the same initialization. Follow any of 32 fixed inputs through initialization and every one of 100 epochs, using the original training clock. |
| [Are you a better discriminator?](https://mingtat.github.io/GANForge/?v=20270101-1#challenge) | Pick the eight real digits out of sixteen. Give the model the same eight picks. Change its threshold, inspect false positives and missed real digits, and compare its ranking across 2,000 simulated rounds. |
| [Five ways to generate a digit](https://mingtat.github.io/GANForge/?v=20270101-1#compare) | Ask for a 7. Change the label and see which model can take the instruction. Inspect DCGAN feature maps, move through a VAE’s latent space and replay all 48 diffusion steps. Compare timing, image similarity and diversity. |
| [Change one variable](https://mingtat.github.io/GANForge/?v=20270101-1#controls) | Compare eight controlled runs to a common baseline. Follow a discriminator that becomes too confident and a generator that keeps writing almost the same digit. |
| [Train a small GAN](https://mingtat.github.io/GANForge/?v=20270101-1#train) | Pin a run. Change the learning rate, batch size, noise dimension, discriminator frequency, input range or data pool, and rerun in your browser. |
| [Explore the map](https://mingtat.github.io/GANForge/?v=20270101-1#atlas) | Pan and zoom across 768 unscreened inputs. Switch between two projections. Compare neighbours by map position, latent distance or image distance, then check the closest real training example. |
| [What I misunderstood in 2023](https://mingtat.github.io/GANForge/?v=20270101-1#notes) | Read the source with line-by-line notes. Run two checks on the saved weights and see what the old experiments actually measured. |

## July 2023 → December 2026 → January 2027

The [original script](gan.py) and [model definitions](gan_model.py) use fully connected layers. The first README referred to a DCGAN. A separate convolutional model now makes the distinction visible. The [generator](generator.pth), [discriminator](discriminator.pth), original Python files and MNIST archive are preserved.

The 2023 weights still run. Intermediate checkpoints were never saved. The playback comes from **two new 100-epoch runs** on the first 4,096 MNIST training images. One uses the original input range and optimizer settings. The second aligns the real and generated image ranges and changes the batch size and Adam settings. Four additional models trained for 30 epochs each on the same subset.

In January 2027, I reran both settings with the same seeds. All 640 saved checkpoint images match byte for byte. The expanded replay contains 6,464 images. The blind test now uses every epoch. For instance, on the adjusted model at epoch 1, a fixed 0.5 threshold scored **49.62%** while taking the eight highest scores reached **91.07%** on the same 2,000 draws. The samples repeat across rounds. This measures the effect of the rule on this small bank.

The replay includes every recorded output, including failures. Only the labelled endpoints in the latent explorer were chosen with a classifier. For example, inputs 03 and 04 of the adjusted GAN end up unusually close. Eight images per model make useful case studies and offer limited evidence of overall quality. See the [training notes](EXPERIMENTS.md) and [five-model comparison](comparison.md) for the measurements, caveats and full reproduction commands.

## Run locally

Open [docs/index.html](docs/index.html), or serve the folder with Python.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

To create a single offline file and run the verification suite, use Python 3 and Node.js 24 from the repository root.

```sh
python3 tools/offline.py GANForge.html
node --test tests/*.cjs
```

The browser runs the two latent generators, conditional generator and original discriminator locally. It reads training frames, challenge scores and nearest-neighbour records from bundled data. The smaller 14 × 14 training demo runs backpropagation and Adam on your device. Its weights, drawings and round scores stay in page memory. Visitors need no GPU, Python environment, API key or account.

For training, follow [the reproduction steps](EXPERIMENTS.md). The historical training script writes to the original weight filenames. The scripts in [tools](tools/) use separate output files to preserve those weights.

## Reference

Goodfellow et al., *Generative Adversarial Nets* (2014). The [original README](https://github.com/MingTAT/GANForge/blob/a96ec6d4035120ceda5b14aefca69a9fd317f6ee/README.md) records the project’s MIT license notice.
