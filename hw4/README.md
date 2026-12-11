# Hydrogen wavefunctions with symbolic regression

## 1. Wavefunctions and samples

I chose $2s$, $2p_z$, and $3d_{z^2}$ because their zeros look different. The $2s$ state changes sign at a fixed radius, $2p_z$ changes sign across the equator, and $3d_{z^2}$ changes sign at two angles. All three have $m=0$, so the azimuthal angle drops out. The two inputs in the code are `r` and `z`, both measured in Bohr radii. Since $z=r\cos\theta$, those two numbers capture the full spatial dependence of these states. The target is the signed amplitude in units of $a_0^{-3/2}$. [Hydrogen orbital formulas](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Supplemental_Modules_(Physical_and_Theoretical_Chemistry)/Quantum_Mechanics/09._The_Hydrogen_Atom/Chapter_7.__Hydrogen_Atom)

`wavefunctions.py` generates noiseless data from the normalized formulas. I sampled `r` uniformly from 0 to 24 and $\cos\theta$ uniformly from −1 to 1. Sampling radius directly gives the inner region more points than sampling uniformly by volume would. Sampling the cosine gives even coverage in solid angle. There are 400 training points, 200 validation points, and 1,000 test points, each drawn using a different fixed seed. The three states use the same coordinates.

## 2. Searching for an equation

I used a small enumerative symbolic regression search in `symbolic.py`. Every candidate is a polynomial times $e^{-kr}$. The exponential makes sense for bound states, and low-order polynomial terms give the amplitude room to change sign. I used the same six terms for every state, $1$, $r$, $z$, $r^2$, $rz$, and $z^2$. The fitter receives the sampled amplitudes and searches for the terms, coefficients, and decay rate without using the state label. The general idea of enumerating expressions comes from exhaustive symbolic regression. [Bartlett et al., *Exhaustive Symbolic Regression*](https://arxiv.org/abs/2211.11461)

1. **Pick terms.** Try every subset with one, two, or three terms. There are 41 choices.
2. **Fit the constants.** For each subset, try 49 decay rates from 0.05 to 1.25. At a fixed rate, each coefficient multiplies a known column, so least squares minimizes training mean squared error. Then use a bounded one-dimensional search around the best grid point to refine the rate.
3. **Choose the expression.** Compute the validation error for each fitted expression. Keep the shortest one within $10^{-6}$ of the best relative validation error, breaking ties by error.
4. **Check it on fresh points.** Use the test set once the expression is chosen. I reported both RMSE and relative RMSE, which divides RMSE by the RMS amplitude of the exact samples.

## 3. Results

`analyze.py` prints the equations and test errors. The table rounds the equations for display. The metrics use the fit.

| State | Fitted expression | Test RMSE | Relative RMSE |
| --- | --- | ---: | ---: |
| $2s$ | $(0.199471140 - 0.0997355701r)e^{-0.5r}$ | $5.77\times10^{-18}$ | $1.93\times10^{-16}$ |
| $2p_z$ | $0.0997355701z\,e^{-0.5r}$ | $3.39\times10^{-18}$ | $1.97\times10^{-16}$ |
| $3d_{z^2}$ | $(-0.00284357323r^2 + 0.00853071969z^2)e^{-0.333333333r}$ | $1.72\times10^{-11}$ | $2.40\times10^{-9}$ |

The fits recover the $2s$ node at `r = 2`, the $2p_z$ node at `z = 0`, and the $3d_{z^2}$ cones at $z/r\approx\pm1/\sqrt{3}$. The exact and fitted curves nearly overlap. The $n=2$ decay rate lands on the initial grid, while the $n=3$ rate is found by refinement.

![Exact and fitted orbitals along the positive z-axis and at four Bohr radii](figures/hydrogen_fits.png)

## 4. Run it

From `ai26`, run `python hw4/analyze.py` to fit the equations and save the figure. The scripts use NumPy, SciPy, and Matplotlib. `python hw4/test.py` checks the three fits and tries the search on a separate polynomial-exponential function.

## Extra credit. KAN autoencoder on LIGO strain

### Data and windows

I used the 32-second Hanford (H1) recording of GW150914 from GWOSC. The file starts at GPS 1126259447 and has 4,096 samples per second. The training interval is $[1,13)$ seconds and the test interval is $[14,30)$ seconds, measured from the start of the file. The event is 15.4 seconds into the file, in the test interval. [GWOSC event and data release](https://gwosc.org/events/GW150914/) · [Abbott et al., O1 and O2 open data](https://doi.org/10.1016/j.softx.2021.100658)

I applied a 35–250 Hz Butterworth band-pass filter to each interval separately to trim low-frequency drift and high-frequency content. Then I downsampled to 1,024 Hz and standardized both intervals using the training mean and standard deviation. Training uses 1,533 windows of 32 samples with an eight-sample step, so more alignments of the same stretch enter training. Testing uses 512 non-overlapping windows so every test sample is counted once.

### Model and loss

The encoder goes `32 → 16 → 8` and the decoder goes `8 → 16 → 32`. Each connection learns its own piecewise-linear curve, defined by nine trainable values at fixed knots from −4 to 4. Between knots, the layer interpolates between the two nearest values. Outside the knot range, it uses the nearest endpoint. Each output sums the curves applied to the incoming values. I implemented this layer in PyTorch using linear splines so the interpolation is visible in the code. [Liu et al., *KAN: Kolmogorov–Arnold Networks*](https://arxiv.org/abs/2404.19756)

The target is the input window itself. I used mean squared error on the scaled strain and trained for 30 epochs with Adam, learning rate 0.003, and batches of 64. The bottleneck keeps eight values for each 32-sample window. I compared it with PCA trained on the same windows and keeping eight components, plus a baseline that returns zero in the scaled coordinates.

### Results

| Method | Full test MSE | MSE within 0.2 s of GW150914 |
| --- | ---: | ---: |
| Zero baseline | 1.04685 | 0.83071 |
| 8-component PCA | 0.00884 | 0.02338 |
| KAN autoencoder | 0.17965 | 0.03827 |

The KAN training loss fell from 1.26018 in epoch 1 to 0.02440 in epoch 30. It beat the zero baseline but had higher reconstruction error than PCA, both for the full test interval and around the event. The KAN follows much of the filtered strain in the plot, although some of the sharper peaks are missed.

The target is filtered detector strain, which still contains detector noise. The errors measure how well each method reconstructs that strain. Assessing recovery of the underlying gravitational waveform would need a separate comparison.

![Training loss and held-out Hanford strain near GW150914](figures/ligo_reconstruction.png)

`python hw4/ligo.py` runs the experiment and saves the plot. The script also needs PyTorch and h5py. It downloads the public strain file to `hw4/data/` the first time. Run `python hw4/test_ligo.py` to check the spline interpolation, model shapes, and data split.

Data are from the Gravitational Wave Open Science Center, a service of the LIGO Scientific Collaboration, Virgo Collaboration, and KAGRA. The strain data are licensed under CC BY 4.0. [GWOSC data use and acknowledgements](https://gwosc.org/acknowledgement/)
