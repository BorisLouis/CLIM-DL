### Training runs

| run                        |   iterations |   hours |   s / iteration |   best val score |   at iteration |
|:---------------------------|-------------:|--------:|----------------:|-----------------:|---------------:|
| A raw stack, 1 h           |         2968 |       1 |            1.21 |            0.52  |           2968 |
| A + correlation input, 1 h |         2918 |       1 |            1.23 |            0.279 |           2918 |
| A + UNet decoder, 1 h      |         2962 |       1 |            1.22 |            0.327 |           2962 |
| B embedding, 1 h           |         2921 |       1 |            1.23 |            0.34  |           2921 |
| A final, 4 h               |        10662 |       4 |            1.35 |            0.617 |          10000 |
| B final, 4 h               |        10338 |       4 |            1.39 |            0.584 |          10338 |

### Fixed test set, 269 samples that contain domains (mean)

|                                        |   AP@0.5 |   AP@0.75 |   ARI |    PQ |   bF1@0.5px |   bF1@1px |   s / movie (median) |
|:---------------------------------------|---------:|----------:|------:|------:|------------:|----------:|---------------------:|
| classical CLIM (port)                  |    0.348 |     0.186 | 0.343 | 0.352 |       0.274 |   nan     |                2.526 |
| B0 (trace embedding)                   |    0.106 |     0.051 | 0.154 | 0.117 |       0.125 |   nan     |                0.19  |
| A raw stack, 1 h                       |    0.496 |     0.363 | 0.501 | 0.507 |       0.54  |     0.759 |                0.056 |
| A raw stack, 1 h + watershed           |    0.571 |     0.439 | 0.705 | 0.604 |       0.719 |     0.827 |              nan     |
| A + correlation input, 1 h             |    0.302 |     0.132 | 0.292 | 0.311 |       0.26  |     0.526 |                0.068 |
| A + correlation input, 1 h + watershed |    0.373 |     0.256 | 0.466 | 0.408 |       0.505 |     0.673 |              nan     |
| A + UNet decoder, 1 h                  |    0.306 |     0.164 | 0.323 | 0.33  |       0.333 |     0.597 |                0.058 |
| A + UNet decoder, 1 h + watershed      |    0.38  |     0.249 | 0.477 | 0.423 |       0.537 |     0.694 |              nan     |
| B embedding, 1 h                       |    0.233 |     0.117 | 0.493 | 0.26  |       0.425 |     0.658 |                0.053 |
| A final, 4 h                           |    0.6   |     0.465 | 0.554 | 0.589 |       0.665 |     0.862 |                0.097 |
| A final, 4 h + watershed               |    0.69  |     0.574 | 0.785 | 0.707 |       0.818 |     0.885 |              nan     |
| B final, 4 h                           |    0.478 |     0.345 | 0.665 | 0.52  |       0.631 |     0.798 |                0.09  |

### PQ per scenario

|                                        |   film_baseline |   film_uniform |   film_sparse |   film_irregular |   single_crystal |   shaped_emitters |   single_molecule |   high_snr |   low_snr |
|:---------------------------------------|----------------:|---------------:|--------------:|-----------------:|-----------------:|------------------:|------------------:|-----------:|----------:|
| classical CLIM (port)                  |            0.46 |           0.48 |          0.39 |             0.37 |             0.3  |              0.27 |              0.01 |       0.46 |      0.11 |
| B0 (trace embedding)                   |            0.06 |           0.06 |          0.15 |             0.09 |             0.34 |              0.24 |              0.01 |       0.05 |      0.2  |
| A raw stack, 1 h                       |            0.59 |           0.63 |          0.5  |             0.5  |             0.4  |              0.5  |              0.02 |       0.55 |      0.74 |
| A raw stack, 1 h + watershed           |            0.64 |           0.69 |          0.59 |             0.55 |             0.42 |              0.61 |              0.45 |       0.62 |      0.78 |
| A + correlation input, 1 h             |            0.33 |           0.35 |          0.39 |             0.27 |             0.25 |              0.36 |              0.06 |       0.35 |      0.4  |
| A + correlation input, 1 h + watershed |            0.4  |           0.43 |          0.49 |             0.32 |             0.27 |              0.51 |              0.35 |       0.43 |      0.46 |
| A + UNet decoder, 1 h                  |            0.36 |           0.43 |          0.4  |             0.29 |             0.32 |              0.27 |              0.02 |       0.38 |      0.44 |
| A + UNet decoder, 1 h + watershed      |            0.4  |           0.49 |          0.48 |             0.32 |             0.36 |              0.46 |              0.36 |       0.45 |      0.48 |
| B embedding, 1 h                       |            0.21 |           0.17 |          0.28 |             0.19 |             0.34 |              0.58 |              0.21 |       0.19 |      0.26 |
| A final, 4 h                           |            0.66 |           0.72 |          0.59 |             0.57 |             0.55 |              0.63 |              0.04 |       0.66 |      0.75 |
| A final, 4 h + watershed               |            0.73 |           0.79 |          0.69 |             0.62 |             0.58 |              0.75 |              0.61 |       0.75 |      0.81 |
| B final, 4 h                           |            0.52 |           0.49 |          0.6  |             0.47 |             0.48 |              0.68 |              0.3  |       0.48 |      0.64 |

### PQ by median fluctuation SNR of the sample

|                                        |   (0.0, 0.5] |   (0.5, 1.0] |   (1.0, 2.0] |   (2.0, 5.0] |   (5.0, 100.0] |
|:---------------------------------------|-------------:|-------------:|-------------:|-------------:|---------------:|
| classical CLIM (port)                  |         0.11 |         0.29 |         0.38 |         0.39 |           0.4  |
| B0 (trace embedding)                   |         0.14 |         0.18 |         0.13 |         0.09 |           0.1  |
| A raw stack, 1 h                       |         0.67 |         0.53 |         0.47 |         0.49 |           0.48 |
| A raw stack, 1 h + watershed           |         0.73 |         0.6  |         0.61 |         0.58 |           0.58 |
| A + correlation input, 1 h             |         0.37 |         0.3  |         0.33 |         0.31 |           0.28 |
| A + correlation input, 1 h + watershed |         0.44 |         0.39 |         0.46 |         0.4  |           0.37 |
| A + UNet decoder, 1 h                  |         0.44 |         0.31 |         0.3  |         0.32 |           0.33 |
| A + UNet decoder, 1 h + watershed      |         0.49 |         0.39 |         0.44 |         0.41 |           0.41 |
| B embedding, 1 h                       |         0.22 |         0.29 |         0.27 |         0.26 |           0.25 |
| A final, 4 h                           |         0.74 |         0.64 |         0.54 |         0.58 |           0.55 |
| A final, 4 h + watershed               |         0.8  |         0.73 |         0.7  |         0.68 |           0.7  |
| B final, 4 h                           |         0.6  |         0.57 |         0.52 |         0.5  |           0.48 |

### PQ by domain diameter (in PSF FWHM)

|                                        |   (0, 1] |   (1, 2] |   (2, 4] |   (4, 100] |
|:---------------------------------------|---------:|---------:|---------:|-----------:|
| classical CLIM (port)                  |     0.06 |     0.25 |     0.4  |       0.35 |
| B0 (trace embedding)                   |     0.04 |     0.03 |     0.12 |       0.15 |
| A raw stack, 1 h                       |     0.35 |     0.45 |     0.56 |       0.49 |
| A raw stack, 1 h + watershed           |     0.42 |     0.55 |     0.64 |       0.6  |
| A + correlation input, 1 h             |     0.16 |     0.27 |     0.33 |       0.31 |
| A + correlation input, 1 h + watershed |     0.17 |     0.36 |     0.43 |       0.42 |
| A + UNet decoder, 1 h                  |     0.23 |     0.29 |     0.36 |       0.33 |
| A + UNet decoder, 1 h + watershed      |     0.19 |     0.37 |     0.45 |       0.43 |
| B embedding, 1 h                       |     0.09 |     0.22 |     0.26 |       0.28 |
| A final, 4 h                           |     0.36 |     0.53 |     0.66 |       0.56 |
| A final, 4 h + watershed               |     0.48 |     0.66 |     0.75 |       0.69 |
| B final, 4 h                           |     0.27 |     0.49 |     0.56 |       0.51 |

### bF1@0.5px per scenario

|                                        |   film_baseline |   film_uniform |   film_sparse |   film_irregular |   single_crystal |   shaped_emitters |   single_molecule |   high_snr |   low_snr |
|:---------------------------------------|----------------:|---------------:|--------------:|-----------------:|-----------------:|------------------:|------------------:|-----------:|----------:|
| classical CLIM (port)                  |            0.34 |           0.42 |          0.31 |             0.3  |             0.23 |              0.13 |              0.04 |       0.39 |      0.07 |
| B0 (trace embedding)                   |            0.1  |           0.08 |          0.22 |             0.17 |             0.22 |              0.12 |              0.04 |       0.08 |      0.13 |
| A raw stack, 1 h                       |            0.66 |           0.71 |          0.46 |             0.62 |             0.54 |              0.36 |              0.07 |       0.7  |      0.49 |
| A raw stack, 1 h + watershed           |            0.78 |           0.82 |          0.69 |             0.68 |             0.69 |              0.62 |              0.64 |       0.82 |      0.59 |
| A + correlation input, 1 h             |            0.31 |           0.26 |          0.28 |             0.3  |             0.23 |              0.15 |              0.18 |       0.35 |      0.26 |
| A + correlation input, 1 h + watershed |            0.54 |           0.55 |          0.55 |             0.45 |             0.41 |              0.4  |              0.55 |       0.64 |      0.4  |
| A + UNet decoder, 1 h                  |            0.42 |           0.42 |          0.38 |             0.4  |             0.21 |              0.12 |              0.13 |       0.47 |      0.31 |
| A + UNet decoder, 1 h + watershed      |            0.59 |           0.64 |          0.55 |             0.49 |             0.47 |              0.31 |              0.58 |       0.7  |      0.39 |
| B embedding, 1 h                       |            0.45 |           0.4  |          0.49 |             0.43 |             0.43 |              0.42 |              0.32 |       0.49 |      0.35 |
| A final, 4 h                           |            0.75 |           0.8  |          0.6  |             0.69 |             0.65 |              0.54 |              0.41 |       0.78 |      0.59 |
| A final, 4 h + watershed               |            0.86 |           0.89 |          0.82 |             0.75 |             0.77 |              0.79 |              0.81 |       0.9  |      0.67 |
| B final, 4 h                           |            0.72 |           0.7  |          0.67 |             0.64 |             0.55 |              0.56 |              0.38 |       0.74 |      0.5  |

### bF1@0.5px by median fluctuation SNR of the sample

|                                        |   (0.0, 0.5] |   (0.5, 1.0] |   (1.0, 2.0] |   (2.0, 5.0] |   (5.0, 100.0] |
|:---------------------------------------|-------------:|-------------:|-------------:|-------------:|---------------:|
| classical CLIM (port)                  |         0.09 |         0.27 |         0.32 |         0.29 |           0.3  |
| B0 (trace embedding)                   |         0.13 |         0.23 |         0.18 |         0.09 |           0.08 |
| A raw stack, 1 h                       |         0.52 |         0.46 |         0.52 |         0.55 |           0.59 |
| A raw stack, 1 h + watershed           |         0.62 |         0.6  |         0.76 |         0.74 |           0.76 |
| A + correlation input, 1 h             |         0.3  |         0.25 |         0.27 |         0.25 |           0.26 |
| A + correlation input, 1 h + watershed |         0.43 |         0.41 |         0.58 |         0.52 |           0.51 |
| A + UNet decoder, 1 h                  |         0.36 |         0.33 |         0.31 |         0.32 |           0.36 |
| A + UNet decoder, 1 h + watershed      |         0.43 |         0.41 |         0.57 |         0.55 |           0.6  |
| B embedding, 1 h                       |         0.36 |         0.41 |         0.43 |         0.45 |           0.43 |
| A final, 4 h                           |         0.64 |         0.58 |         0.68 |         0.68 |           0.69 |
| A final, 4 h + watershed               |         0.72 |         0.74 |         0.85 |         0.84 |           0.85 |
| B final, 4 h                           |         0.54 |         0.58 |         0.64 |         0.65 |           0.66 |

### bF1@0.5px by domain diameter (in PSF FWHM)

|                                        |   (0, 1] |   (1, 2] |   (2, 4] |   (4, 100] |
|:---------------------------------------|---------:|---------:|---------:|-----------:|
| classical CLIM (port)                  |     0.27 |     0.3  |     0.29 |       0.25 |
| B0 (trace embedding)                   |     0.08 |     0.1  |     0.14 |       0.12 |
| A raw stack, 1 h                       |     0.45 |     0.49 |     0.57 |       0.54 |
| A raw stack, 1 h + watershed           |     0.45 |     0.66 |     0.74 |       0.73 |
| A + correlation input, 1 h             |     0.42 |     0.33 |     0.25 |       0.24 |
| A + correlation input, 1 h + watershed |     0.29 |     0.46 |     0.51 |       0.52 |
| A + UNet decoder, 1 h                  |     0.45 |     0.37 |     0.33 |       0.31 |
| A + UNet decoder, 1 h + watershed      |     0.3  |     0.5  |     0.55 |       0.55 |
| B embedding, 1 h                       |     0.47 |     0.48 |     0.44 |       0.39 |
| A final, 4 h                           |     0.43 |     0.56 |     0.7  |       0.68 |
| A final, 4 h + watershed               |     0.52 |     0.75 |     0.85 |       0.83 |
| B final, 4 h                           |     0.45 |     0.62 |     0.67 |       0.61 |

### Negatives (silent + noise-only, 30 samples)

|                                        |   false-positive area % |   samples with a false cluster % |
|:---------------------------------------|------------------------:|---------------------------------:|
| classical CLIM (port)                  |                     0.4 |                              3.3 |
| B0 (trace embedding)                   |                     1.2 |                              6.7 |
| A raw stack, 1 h                       |                     1   |                              6.7 |
| A raw stack, 1 h + watershed           |                     1.2 |                              6.7 |
| A + correlation input, 1 h             |                     2.3 |                             10   |
| A + correlation input, 1 h + watershed |                     2.7 |                             10   |
| A + UNet decoder, 1 h                  |                     1.1 |                              6.7 |
| A + UNet decoder, 1 h + watershed      |                     1.4 |                              6.7 |
| B embedding, 1 h                       |                     0.4 |                             10   |
| A final, 4 h                           |                     0   |                              0   |
| A final, 4 h + watershed               |                     0   |                              0   |
| B final, 4 h                           |                     0   |                              0   |

### Examples: the median-fSNR test sample of each scenario

![examples](examples_1.png)

![examples](examples_2.png)

### Bad examples: a low-fSNR test sample (10th percentile) of each scenario

![bad examples](examples_bad_1.png)

![bad examples](examples_bad_2.png)

Input movies of the examples above, in the same order:

![film_baseline.gif](film_baseline.gif) ![film_uniform.gif](film_uniform.gif) ![film_sparse.gif](film_sparse.gif) ![film_irregular.gif](film_irregular.gif) ![single_crystal.gif](single_crystal.gif) ![shaped_emitters.gif](shaped_emitters.gif) ![single_molecule.gif](single_molecule.gif) ![high_snr.gif](high_snr.gif) ![low_snr.gif](low_snr.gif) ![silent.gif](silent.gif)

### Failure gallery: the 5 lowest PQ of model A among test samples with fSNR > 2

![failures](failures.png)

| sample_id   | scenario        |   fsnr |   d_fwhm |    T |   pq |   bf1_05 |
|:------------|:----------------|-------:|---------:|-----:|-----:|---------:|
| test_00172  | single_crystal  |   4.61 |    26.06 | 1358 |    0 |     0.28 |
| test_00181  | single_crystal  |   2.9  |    25.63 |   64 |    0 |     1    |
| test_00208  | shaped_emitters |   4.38 |     2.9  |  879 |    0 |     0.02 |
| test_00190  | shaped_emitters |   5.45 |     1.28 |  150 |    0 |     0.08 |
| test_00238  | single_molecule |   7.59 |    15.27 |  323 |    0 |     0.01 |
