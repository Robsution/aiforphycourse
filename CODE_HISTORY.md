# Code history

## 2026-12-11

- Added Homework 4. The fitter searches small polynomial subsets and learns one exponential decay rate per fit. Restricting the search this way keeps it short enough to implement directly, at the cost of limiting which equations it can recover.
- The exact hydrogen formulas generate samples in a separate file. The fitter compares equations on validation points and the analysis reports error on an independent test set.
- Added the LIGO extra credit. Using fixed linear spline knots keeps the KAN layer short enough to explain directly. I split by time before filtering and used eight-component PCA to check whether the KAN improved on linear compression at the same bottleneck size.
- Matched the Homework 4 README to Lectures 20 and 21. Named the PCA projection and made the symbolic fit selection easier to follow.
