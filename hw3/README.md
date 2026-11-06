# CIFAR-10 Classification, Denoising, and Iris Gradient Descent

## 1. Data preparation

CIFAR-10 contains 50,000 training images and 10,000 test images. Each image is 32 × 32 pixels with three RGB channels and belongs to one of ten classes. `dataset.py` reads the same Python batches used in `hw2`, reshapes each image into three 32 × 32 channels, and scales pixel values from [0, 255] to [−1, 1]. Both splits use the same fixed scaling. [Original CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)

## 2. CNN design

I used three convolution layers with 3 × 3 filters and one pixel of padding. Each layer is followed by ReLU and 2 × 2 max pooling. The pooling halves the width and height, and each convolution doubles the number of channels after the first one.

| Step | Output per image (channels × height × width) |
| --- | --- |
| RGB input | 3 × 32 × 32 |
| Convolution (16 filters), ReLU, max pool | 16 × 16 × 16 |
| Convolution (32 filters), ReLU, max pool | 32 × 8 × 8 |
| Convolution (64 filters), ReLU, max pool | 64 × 4 × 4 |
| Flatten | 1,024 values |
| Fully connected layer and ReLU | 64 values |
| Fully connected output layer | 10 class scores |

The network has 89,834 trainable parameters. Flattening happens after the convolutions so the filters can learn from neighboring pixels in the original images.

## 3. Training and testing

`cnn.py` defines the network. `training.py` trains it for six epochs with Adam, a learning rate of 0.001, batches of 128, and a random seed of 42. For each batch, the model predicts ten class scores, cross-entropy measures their fit to the correct labels, and backpropagation calculates gradients for the optimizer. Cross-entropy takes the raw scores directly. The training script saves the final weights to `cnn_weights.pt`.

`test.py` reloads those weights, predicts the class with the highest score for each test image, and reports the percentage of correct predictions overall and for each class. The 10,000 test images are held out until this step.

## 4. Measured test accuracy

After six epochs on CPU, the CNN correctly classified **6,817 of 10,000** held-out images for **68.17% test accuracy**. Training loss fell from 1.6068 in epoch 1 to 0.8651 in epoch 6.

| Class | Correct out of 1,000 | Accuracy |
| --- | ---: | ---: |
| Airplane | 792 | 79.2% |
| Automobile | 816 | 81.6% |
| Bird | 591 | 59.1% |
| Cat | 310 | 31.0% |
| Deer | 582 | 58.2% |
| Dog | 652 | 65.2% |
| Frog | 832 | 83.2% |
| Horse | 762 | 76.2% |
| Ship | 796 | 79.6% |
| Truck | 684 | 68.4% |

## 5. Run the code

From `ai26`:

```sh
python -m pip install torch numpy matplotlib
python hw3/training.py
python hw3/test.py
```

Change the number of epochs in the call at the bottom of `training.py`. If you already have the saved weights, just run `python hw3/test.py`.

## 6. Adding Gaussian noise

For denoising, the original RGB pixels are scaled to [0, 1]. For every pixel and color channel, the code draws a standard normal value, multiplies it by the noise standard deviation $\sigma$, adds it to the clean pixel, and clips the result to [0, 1]. During training, each image gets a new $\sigma$ drawn uniformly from 0 to 0.40 each time it is seen. The original image is the target.

## 7. Autoencoder design and loss

The encoder uses two stride-2 convolutions to shrink the image, followed by a convolution that reduces the number of channels in the bottleneck. The decoder uses two stride-2 transposed convolutions to bring the image back to its original size. The intermediate layers use ReLU and the last layer uses sigmoid to keep reconstructed pixels in [0, 1].

| Layer | Output (channels × height × width) |
| --- | --- |
| Noisy input | 3 × 32 × 32 |
| 3 × 3 convolution, stride 2 | 24 × 16 × 16 |
| 3 × 3 convolution, stride 2 | 32 × 8 × 8 |
| 3 × 3 convolution, stride 1 | 16 × 8 × 8 |
| 3 × 3 convolution, stride 1 | 32 × 8 × 8 |
| 4 × 4 transposed convolution, stride 2 | 24 × 16 × 16 |
| 4 × 4 transposed convolution, stride 2 | 12 × 32 × 32 |
| 3 × 3 convolution, stride 1 and sigmoid | 3 × 32 × 32 |

`autoencoder.py` trains one model for eight epochs with Adam, a learning rate of 0.001, and batches of 128. I used mean squared error (MSE) between the reconstructed and original RGB pixels.

## 8. Testing different noise strengths

`analyze.py` uses all 10,000 held-out images. It keeps the same random noise draws across strengths and scales them by the chosen $\sigma$. It reports MSE against the originals and calculates peak signal-to-noise ratio as $\mathrm{PSNR} = -10\log_{10}(\mathrm{MSE})$ for pixels in [0, 1]. Lower MSE and higher PSNR mean the pixels are closer to the original. It also passes noisy and restored images through the saved CNN from Part 1 to check how often each is classified correctly. The clean reference is **68.17%**.

Training MSE fell from 0.02270 in the first epoch to 0.00693 in the eighth.

| Noise $\sigma$ | Noisy MSE | Restored MSE | Noisy PSNR | Restored PSNR | Noisy CNN accuracy | Restored CNN accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.00242 | 0.00473 | 26.17 dB | 23.25 dB | 63.08% | 50.32% |
| 0.10 | 0.00931 | 0.00507 | 20.31 dB | 22.95 dB | 49.49% | 49.83% |
| 0.20 | 0.03331 | 0.00632 | 14.77 dB | 21.99 dB | 29.61% | 47.90% |
| 0.30 | 0.06424 | 0.00818 | 11.92 dB | 20.87 dB | 20.49% | 44.90% |
| 0.40 | 0.09512 | 0.01064 | 10.22 dB | 19.73 dB | 15.89% | 40.72% |

At $\sigma=0.05$, denoising increased pixel error and lowered accuracy. At $\sigma=0.10$, pixel error went down and accuracy barely moved. At the three higher strengths, both scores improved. The biggest gain in accuracy was 24.83 percentage points at $\sigma=0.40$. The examples below still look blurry after denoising.

![Six CIFAR-10 images before and after denoising](figures/denoising_examples.png)

```sh
python hw3/autoencoder.py
python hw3/analyze.py
```

The analysis uses `cnn_weights.pt` and `autoencoder_weights.pt`. Run `python hw3/training.py` first if you need to create the CNN weights.

## 9. Iris classification with gradient descent

The Iris dataset has 150 flowers, four measurements per flower, and three species. I used 40 flowers from each species for training and 10 from each for testing. The split uses a fixed seed. I standardized both sets using the training means and standard deviations. The included `iris.data` comes from UCI's `bezdekIris.data`. R. A. Fisher (1936), Iris, UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset and citation](https://archive.ics.uci.edu/dataset/53/iris)

`iris.py` fits one softmax regression model with each combination of learning rate and batch size. The model takes the four measurements and a bias term, then computes one score per species. Softmax turns those scores into probabilities. The loss is the mean negative log probability of the correct species. For a batch of size $B$, the gradient is $X_B^\top(P_B-Y_B)/B$, where $P_B$ holds the predicted probabilities and $Y_B$ holds the one-hot labels. The code computes this directly in NumPy.

In the first comparison, every run starts at zero and trains for 100 epochs. The data is reshuffled each epoch, with the same order across runs. Stochastic descent updates after each flower. Mini-batch descent updates after groups of 8 or 32. Full-batch descent updates once per epoch using all 120 training flowers. The last batch for size 32 contains 24 flowers and uses 24 in the gradient average.

### Convergence and test accuracy

The table shows the first **end of an epoch** with full training loss at or below 0.25. Updates are counted through that epoch. A dash means the run stayed above 0.25 for all 100 epochs.

| Batch size | Learning rate | Final loss | First epoch ≤ 0.25 (updates) | Test accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.001 | 0.3159 | — | 90.00% |
| 1 | 0.030 | 0.0798 | 7 (840) | 100.00% |
| 1 | 0.300 | 0.0540 | 1 (120) | 100.00% |
| 1 | 3.000 | 0.2695 | 3 (360) | 100.00% |
| 1 | 10.000 | 1.0723 | — | 100.00% |
| 8 | 0.001 | 0.5705 | — | 90.00% |
| 8 | 0.030 | 0.1923 | 54 (810) | 96.67% |
| 8 | 0.300 | 0.0743 | 6 (90) | 100.00% |
| 8 | 3.000 | 0.0557 | 1 (15) | 100.00% |
| 8 | 10.000 | 0.0948 | 3 (45) | 100.00% |
| 32 | 0.001 | 0.8251 | — | 90.00% |
| 32 | 0.030 | 0.3159 | — | 90.00% |
| 32 | 0.300 | 0.1228 | 20 (80) | 96.67% |
| 32 | 3.000 | 0.0582 | 2 (8) | 100.00% |
| 32 | 10.000 | 0.0509 | 2 (8) | 100.00% |
| 120 | 0.001 | 1.0101 | — | 90.00% |
| 120 | 0.030 | 0.4643 | — | 86.67% |
| 120 | 0.300 | 0.2282 | 80 (80) | 96.67% |
| 120 | 3.000 | 0.0839 | 6 (6) | 100.00% |
| 120 | 10.000 | 0.0571 | 4 (4) | 100.00% |

At a rate of 0.001, all four batch sizes stayed above the loss target. At 0.30, the target took 1, 6, 20, and 80 passes as the batch size grew. Smaller batches took fewer passes but made more updates per pass. At 3.0, full-batch descent reached the target in six smooth steps. Stochastic descent crossed it early and kept bouncing, with loss ranging from 0.0995 to 0.3144 over the last 20 epochs. Several runs got all 30 test flowers right, even though their training curves behaved differently.

![Iris training loss by learning rate and batch size](figures/iris_convergence.png)

Increasing the learning rate from 3.0 to 10.0 made the two smallest batches worse. With batch size 1, training loss never reached 0.25 and finished at 1.0723. With batch size 8, it took three epochs to reach the target instead of one and finished with higher loss. The larger batches finished with slightly lower loss at 10.0. All four runs at 10.0 still classified all 30 test flowers correctly, so the difference shows up in training loss on this split.

Run `python hw3/iris.py` for the table and both Iris plots.

### Full-batch descent from a warm start

To see what a large step can do near a low-loss point, I first trained for 5,000 full-batch updates at a learning rate of 1.0. This brought the training loss to 0.05002. I copied those same weights into four runs and made 50 more full-batch updates in each. The experiment uses only the training flowers.

| Learning rate | Highest loss after the warm start | Loss after 50 updates |
| ---: | ---: | ---: |
| 3.0 | 0.05002 | 0.04994 |
| 10.0 | 0.05001 | 0.04977 |
| 30.0 | 0.06332 | 0.06332 |
| 60.0 | 21.30177 | 0.14376 |

Rates of 3.0 and 10.0 kept improving from the same starting point. At 30.0, the loss fell at first and then rose above its starting value. At 60.0, the loss spiked to 21.30177 on update 16. A large step can amplify a small error near a low-loss point, even when each update uses the whole training set.

My guess is that the loss is steeper in some directions than others. At 30.0, the steps might go down the valley at first and then start overshooting its steeper sides. The bigger spike at 60.0 fits that idea.

![Full-batch Iris loss from the same warm start](figures/iris_warm_start.png)
