# Naive Bayes and Singular Value Decomposition

## 1. Naive Bayes Essentials

Gaussian Naive Bayes is a probabilistic classifier based on Bayes' theorem. For an input image, it predicts the digit with the highest probability based on the pixel values and how common each digit is in the training data:

$$P(y = k \mid \vec{x}) \propto P(\vec{x} \mid y = k)P(y = k)$$

The model uses:

- the inputs $\vec{x}$: MNIST grayscale images, each containing $28 \times 28$ pixels,
- the labels $y$: the digits $0$ through $9$,
- the **prior** $P(y = k)$: a categorical distribution estimated from the proportion of training images belonging to each digit,
- the **likelihood** $P(\vec{x} \mid y = k)$: a product of Gaussian distributions, one for each pixel, with means and variances learned separately for each digit.

The naive assumption is that the pixels are **conditionally independent given the digit**. In this classifier, that means calculating each pixel's likelihood separately and multiplying these likelihoods together. Nearby pixels are related in real images, but this assumption makes the model simple to train and use.

## 2. Preparation and Implementation

The MNIST images were flattened into vectors of 784 pixel values. For each digit, the training images were grouped together to calculate its frequency and the mean and variance of each pixel.

One practical issue was that some pixels have little or no variation. A small value was added to the variances to keep the probability calculations stable. The probabilities were also combined using logarithms to avoid working with extremely small numbers.

To classify an image, the model combines the pixel likelihoods with each digit's prior and selects the digit with the highest score. The implementation and analysis are in `naive_bayes.py` and `analyze.py`.

![Learned Gaussian Distributions](figures/nb_distributions.png)

## 3. Accuracy

The classifier achieved **77.46% accuracy** on the **MNIST test set**. Accuracy was calculated as the number of correctly classified images divided by the total number of images evaluated.

The confusion matrix shows which digits were recognized correctly and which were confused with one another. Similar shapes, such as $4$ and $9$ or $3$, $5$, and $8$, can be difficult to distinguish. These mistakes illustrate a limitation of treating pixels independently: the model does not directly learn how strokes connect to form a digit.

![Naive Bayes Confusion Matrix](figures/nb_confusion_matrix.png)

## 4. Singular Value Decomposition and CIFAR-10

Singular Value Decomposition (SVD) breaks a matrix into three parts:

$$X = U\Sigma V^T$$

The singular values in $\Sigma$ describe the strength of the corresponding components. Keeping only the largest $k$ singular values gives an approximation of the original data using fewer components.

For this assignment, the CIFAR-10 images were flattened and arranged as rows of a data matrix. SVD was applied to this matrix, and the images were reconstructed using different values of $k$ in `svd.py`.

- **$k = 10$:** The reconstructions mainly preserve broad colors and rough shapes, with much of the detail lost.
- **$k = 50$:** More of the object structure becomes visible, although the images remain blurry.
- **$k = 100$:** More edges and details are recovered, making the reconstructions closer to the originals.

Increasing $k$ improves reconstruction quality while retaining more information. Smaller values provide a more compact representation at the cost of image detail.

![CIFAR-10 SVD Reconstructions](figures/svd_reconstructions.png)

![SVD Reconstruction Metrics](figures/svd_metrics.png)

## 5. Usefulness for Classification

SVD could also be used to represent each image with a smaller set of features before classification. A classifier would then learn from those features instead of all the original pixel values. The components would be learned from the training data, and the same transformation would be applied to new images.

This could reduce memory use and computation, and it may remove some noise. However, keeping too few components could also discard details needed to distinguish classes. Choosing $k$ would therefore require checking classification accuracy. This extension is outlined here but was not implemented.
