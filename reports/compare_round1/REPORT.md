# Model comparison on the val set (300 movies)

All numbers: mean ± standard error over movies (SE = std / sqrt(n)). Movies are the unit: per-domain or
per-molecule numbers are first averaged within each movie. `score` = mean of PQ and bF1@0.5 px over movies
with domains (the validation score of clim_dl/train.py).

## 0. Models and the validation decoder

Validation (config `predict: {}`) used the defaults of `inference.predict.instances_from_outputs` and
`inference.watershed.instances_from_boundary`: boundary threshold 0.5, no fill (boundary pixels stay 0),
min_size 4 hi-res px (= 0.25 native px²), no rescue; foreground = argmax of the semantic head upsampled
bilinearly to the hi-res grid. The table recomputes that score from the cached outputs.

| model | run | params_M | val_csv_best | default_decoder_300 |
|---|---|---|---|---|
| convlstm_small | 2026-12-21_a_small_A100_v1 | 0.58 | 0.6654 (n=300, iter 14000) | 0.6653 ± 0.0129 |
| convlstm_large | 2026-12-20_a_large_convs_A100_v1 | 2.91 | 0.6863 (n=300, iter 15950) | 0.6863 ± 0.0124 |
| unet3d_medium | 2026-12-21_u3d_large_v1 | 3.6 | 0.6866 (n=48, iter 29000) | 0.6571 ± 0.0125 |
| convlstm_a4h_prev | 2026-11-17_a_4h | 0.58 | 0.6170 (n=48, iter 10000) | 0.6019 ± 0.0135 |

## 1. Decoder sweep

Grid: threshold [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], fill none / watershed / seeded, min_size [1, 4, 16, 64, 128] hi-res px (thresholds < 0.2: watershed only). 'best' = the one setting per model with the highest score on
this same split, so it is optimistically biased; confirm it once on the test set.

| model | decoder | setting | score | pq | bf1_05 | ap50 |
|---|---|---|---|---|---|---|
| convlstm_small | default | thr=0.5|fill=none|min=4 | 0.665 ± 0.013 | 0.620 ± 0.016 | 0.711 ± 0.013 | 0.640 ± 0.017 |
| convlstm_small | best | thr=0.15|fill=watershed|min=4 | 0.807 ± 0.012 | 0.765 ± 0.012 | 0.850 ± 0.012 | 0.764 ± 0.014 |
| convlstm_large | default | thr=0.5|fill=none|min=4 | 0.686 ± 0.012 | 0.641 ± 0.015 | 0.731 ± 0.012 | 0.665 ± 0.017 |
| convlstm_large | best | thr=0.15|fill=watershed|min=4 | 0.821 ± 0.010 | 0.780 ± 0.011 | 0.861 ± 0.011 | 0.778 ± 0.013 |
| unet3d_medium | default | thr=0.5|fill=none|min=4 | 0.657 ± 0.013 | 0.612 ± 0.015 | 0.703 ± 0.012 | 0.625 ± 0.017 |
| unet3d_medium | best | thr=0.2|fill=watershed|min=4 | 0.804 ± 0.011 | 0.763 ± 0.012 | 0.844 ± 0.012 | 0.762 ± 0.014 |
| convlstm_a4h_prev | default | thr=0.5|fill=none|min=4 | 0.602 ± 0.014 | 0.564 ± 0.016 | 0.640 ± 0.013 | 0.569 ± 0.018 |
| convlstm_a4h_prev | best | thr=0.2|fill=watershed|min=4 | 0.752 ± 0.012 | 0.712 ± 0.014 | 0.793 ± 0.013 | 0.705 ± 0.015 |

Paired gain of the best setting over the default (same movies):

| model | d_score | d_pq | d_bf1 |
|---|---|---|---|
| convlstm_small | 0.142 ± 0.008 | 0.145 ± 0.010 | 0.139 ± 0.008 |
| convlstm_large | 0.134 ± 0.008 | 0.139 ± 0.010 | 0.130 ± 0.008 |
| unet3d_medium | 0.147 ± 0.008 | 0.151 ± 0.010 | 0.142 ± 0.008 |
| convlstm_a4h_prev | 0.150 ± 0.008 | 0.148 ± 0.010 | 0.152 ± 0.008 |

PQ per scenario, default decoder (silent / noise_only have no domains: PQ = 1 if nothing is predicted):

| scenario | n | convlstm_small | convlstm_large | unet3d_medium | convlstm_a4h_prev |
|---|---|---|---|---|---|
| film_baseline | 60 | 0.687 ± 0.020 | 0.716 ± 0.019 | 0.681 ± 0.019 | 0.634 ± 0.019 |
| film_irregular | 30 | 0.616 ± 0.025 | 0.660 ± 0.022 | 0.617 ± 0.025 | 0.580 ± 0.024 |
| film_sparse | 30 | 0.746 ± 0.030 | 0.744 ± 0.026 | 0.735 ± 0.026 | 0.659 ± 0.034 |
| film_uniform | 45 | 0.720 ± 0.033 | 0.754 ± 0.030 | 0.721 ± 0.029 | 0.723 ± 0.026 |
| high_snr | 15 | 0.652 ± 0.043 | 0.664 ± 0.036 | 0.650 ± 0.039 | 0.615 ± 0.040 |
| low_snr | 15 | 0.732 ± 0.030 | 0.783 ± 0.034 | 0.717 ± 0.025 | 0.734 ± 0.033 |
| shaped_emitters | 30 | 0.601 ± 0.044 | 0.576 ± 0.040 | 0.600 ± 0.046 | 0.500 ± 0.050 |
| single_crystal | 21 | 0.534 ± 0.077 | 0.604 ± 0.073 | 0.510 ± 0.071 | 0.410 ± 0.076 |
| single_molecule | 24 | 0.153 ± 0.046 | 0.133 ± 0.047 | 0.117 ± 0.046 | 0.060 ± 0.042 |
| silent | 15 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| noise_only | 15 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

PQ per scenario, best decoder (silent / noise_only have no domains: PQ = 1 if nothing is predicted):

| scenario | n | convlstm_small | convlstm_large | unet3d_medium | convlstm_a4h_prev |
|---|---|---|---|---|---|
| film_baseline | 60 | 0.808 ± 0.017 | 0.817 ± 0.015 | 0.805 ± 0.015 | 0.762 ± 0.017 |
| film_irregular | 30 | 0.722 ± 0.025 | 0.747 ± 0.021 | 0.732 ± 0.023 | 0.698 ± 0.023 |
| film_sparse | 30 | 0.832 ± 0.025 | 0.829 ± 0.021 | 0.827 ± 0.023 | 0.760 ± 0.031 |
| film_uniform | 45 | 0.822 ± 0.032 | 0.839 ± 0.028 | 0.831 ± 0.029 | 0.828 ± 0.026 |
| high_snr | 15 | 0.776 ± 0.030 | 0.782 ± 0.027 | 0.767 ± 0.029 | 0.742 ± 0.030 |
| low_snr | 15 | 0.846 ± 0.035 | 0.905 ± 0.024 | 0.807 ± 0.031 | 0.857 ± 0.026 |
| shaped_emitters | 30 | 0.770 ± 0.029 | 0.761 ± 0.029 | 0.768 ± 0.036 | 0.687 ± 0.036 |
| single_crystal | 21 | 0.562 ± 0.074 | 0.627 ± 0.071 | 0.552 ± 0.071 | 0.434 ± 0.073 |
| single_molecule | 24 | 0.654 ± 0.055 | 0.656 ± 0.054 | 0.654 ± 0.056 | 0.516 ± 0.063 |
| silent | 15 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| noise_only | 15 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

Best setting per scenario (thr|fill|min_size; diagnostic, tuned per scenario on val):

| scenario | convlstm_a4h_prev | convlstm_large | convlstm_small | unet3d_medium |
|---|---|---|---|---|
| film_baseline | 0.2|watershed|64 | 0.4|watershed|64 | 0.3|watershed|64 | 0.2|watershed|64 |
| film_irregular | 0.2|watershed|128 | 0.3|watershed|64 | 0.2|watershed|64 | 0.15|watershed|64 |
| film_sparse | 0.3|watershed|128 | 0.4|watershed|128 | 0.3|watershed|64 | 0.3|watershed|64 |
| film_uniform | 0.3|watershed|16 | 0.2|watershed|16 | 0.15|watershed|16 | 0.2|watershed|16 |
| high_snr | 0.2|watershed|16 | 0.5|watershed|64 | 0.3|watershed|16 | 0.4|watershed|16 |
| low_snr | 0.15|watershed|64 | 0.1|watershed|64 | 0.05|watershed|64 | 0.05|watershed|16 |
| shaped_emitters | 0.6|watershed|64 | 0.7|watershed|64 | 0.6|watershed|64 | 0.6|watershed|16 |
| single_crystal | 0.6|watershed|128 | 0.7|watershed|128 | 0.7|watershed|128 | 0.6|watershed|128 |
| single_molecule | 0.7|watershed|1 | 0.3|watershed|1 | 0.4|watershed|1 | 0.05|watershed|1 |

![sweep](sweep_score.png)

## 2. Decoder-free boundary metric

Boundary probability (sigmoid of the boundary head) thresholded at 0.05…0.95, thinned to 1 px
(skimage `thin`), compared with the GT boundary within 0.5 native px (2 hi-res px) on valid pixels.
AP = area under the pooled precision-recall curve of a scenario (SE by bootstrap over movies, 200 draws);
ODS = best F1 of the pooled curve (one threshold per scenario); OIS = mean over movies of each movie's best F1.

| model | scenario | AP | ODS_F1 | ODS_thr | ODS_F1_per_movie | OIS_F1 |
|---|---|---|---|---|---|---|
| convlstm_small | ALL | 0.886 ± 0.009 | 0.923 | 0.7 | 0.877 ± 0.010 | 0.890 ± 0.008 |
| convlstm_large | ALL | 0.902 ± 0.008 | 0.933 | 0.7 | 0.892 ± 0.009 | 0.905 ± 0.007 |
| unet3d_medium | ALL | 0.888 ± 0.010 | 0.923 | 0.7 | 0.877 ± 0.009 | 0.889 ± 0.008 |
| convlstm_a4h_prev | ALL | 0.847 ± 0.011 | 0.892 | 0.65 | 0.837 ± 0.010 | 0.852 ± 0.009 |

Per scenario (AP):

| scenario | convlstm_a4h_prev | convlstm_large | convlstm_small | unet3d_medium |
|---|---|---|---|---|
| ALL | 0.847 ± 0.011 | 0.902 ± 0.008 | 0.886 ± 0.009 | 0.888 ± 0.010 |
| film_baseline | 0.872 ± 0.019 | 0.918 ± 0.015 | 0.907 ± 0.015 | 0.906 ± 0.015 |
| film_irregular | 0.768 ± 0.034 | 0.835 ± 0.029 | 0.818 ± 0.030 | 0.826 ± 0.029 |
| film_sparse | 0.800 ± 0.034 | 0.902 ± 0.015 | 0.876 ± 0.020 | 0.874 ± 0.017 |
| film_uniform | 0.911 ± 0.013 | 0.939 ± 0.011 | 0.925 ± 0.014 | 0.933 ± 0.012 |
| high_snr | 0.913 ± 0.021 | 0.948 ± 0.013 | 0.936 ± 0.016 | 0.939 ± 0.015 |
| low_snr | 0.566 ± 0.056 | 0.650 ± 0.057 | 0.620 ± 0.057 | 0.584 ± 0.061 |
| shaped_emitters | 0.674 ± 0.058 | 0.819 ± 0.036 | 0.803 ± 0.040 | 0.778 ± 0.052 |
| single_crystal | 0.781 ± 0.038 | 0.862 ± 0.022 | 0.809 ± 0.037 | 0.836 ± 0.028 |
| single_molecule | 0.766 ± 0.038 | 0.875 ± 0.023 | 0.872 ± 0.031 | 0.867 ± 0.027 |

Per scenario (OIS F1, decoder-free upper bound for bF1):

| scenario | convlstm_a4h_prev | convlstm_large | convlstm_small | unet3d_medium |
|---|---|---|---|---|
| ALL | 0.852 ± 0.009 | 0.905 ± 0.007 | 0.890 ± 0.008 | 0.889 ± 0.008 |
| film_baseline | 0.898 ± 0.013 | 0.938 ± 0.010 | 0.927 ± 0.011 | 0.927 ± 0.010 |
| film_irregular | 0.798 ± 0.024 | 0.857 ± 0.020 | 0.849 ± 0.020 | 0.849 ± 0.020 |
| film_sparse | 0.860 ± 0.022 | 0.928 ± 0.012 | 0.901 ± 0.022 | 0.914 ± 0.012 |
| film_uniform | 0.907 ± 0.018 | 0.934 ± 0.016 | 0.919 ± 0.021 | 0.923 ± 0.018 |
| high_snr | 0.938 ± 0.015 | 0.963 ± 0.009 | 0.955 ± 0.011 | 0.958 ± 0.010 |
| low_snr | 0.682 ± 0.043 | 0.735 ± 0.041 | 0.727 ± 0.036 | 0.699 ± 0.041 |
| shaped_emitters | 0.775 ± 0.039 | 0.863 ± 0.029 | 0.856 ± 0.030 | 0.840 ± 0.037 |
| single_crystal | 0.834 ± 0.033 | 0.916 ± 0.023 | 0.875 ± 0.028 | 0.865 ± 0.032 |
| single_molecule | 0.849 ± 0.038 | 0.911 ± 0.030 | 0.902 ± 0.036 | 0.907 ± 0.027 |

![PR](boundary_pr.png)

## 3. Single molecules and shaped emitters

Single molecules (one row per true point emitter, averaged per movie first). hit_hr: the hi-res pixel
of the true position lies in a predicted domain; hit_native: the native pixel containing it is touched by
one. loc_err: distance from that domain's centroid to the true position (native px). area: that domain's
area (native px²); area_ratio: area / GT disc area (1 = same size as the GT label, smaller is tighter).
Lower area with hit_native ≈ 1 is what distinguishes a point from a sub-diffraction shaped object.

| model | decoder | n_mol | hit_hr | hit_native | loc_err | area | gt_area | area_ratio |
|---|---|---|---|---|---|---|---|---|
| convlstm_small | default | 270 | 0.787 ± 0.067 | 0.811 ± 0.068 | 0.238 ± 0.019 | 2.78 ± 0.47 | 5.98 ± 0.76 | 0.39 ± 0.03 |
| convlstm_small | best | 270 | 0.769 ± 0.071 | 0.773 ± 0.071 | 0.215 ± 0.020 | 6.56 ± 0.76 | 5.98 ± 0.76 | 1.02 ± 0.01 |
| convlstm_large | default | 270 | 0.794 ± 0.067 | 0.806 ± 0.068 | 0.237 ± 0.014 | 2.74 ± 0.46 | 5.98 ± 0.76 | 0.39 ± 0.02 |
| convlstm_large | best | 270 | 0.773 ± 0.069 | 0.777 ± 0.069 | 0.226 ± 0.032 | 6.37 ± 0.79 | 5.98 ± 0.76 | 1.06 ± 0.04 |
| unet3d_medium | default | 270 | 0.791 ± 0.066 | 0.821 ± 0.066 | 0.269 ± 0.024 | 2.66 ± 0.43 | 5.98 ± 0.76 | 0.39 ± 0.02 |
| unet3d_medium | best | 270 | 0.784 ± 0.069 | 0.784 ± 0.069 | 0.233 ± 0.027 | 6.50 ± 0.75 | 5.98 ± 0.76 | 1.02 ± 0.01 |
| convlstm_a4h_prev | default | 270 | 0.649 ± 0.077 | 0.699 ± 0.074 | 0.279 ± 0.020 | 2.16 ± 0.35 | 5.98 ± 0.76 | 0.32 ± 0.02 |
| convlstm_a4h_prev | best | 270 | 0.622 ± 0.084 | 0.628 ± 0.085 | 0.257 ± 0.027 | 6.53 ± 0.69 | 5.98 ± 0.76 | 1.08 ± 0.05 |

(area_ratio: per-movie median, then mean ± SE over movies.)

Shaped emitters: detection F1 at IoU > 0.5, mean IoU of matched objects, HD95 contour distance of matched
objects (native px).

| model | decoder | det_f1 | matched_iou | hd95_px | pq |
|---|---|---|---|---|---|
| convlstm_small | default | 0.754 ± 0.045 | 0.771 ± 0.020 | 0.947 ± 0.055 | 0.601 ± 0.044 |
| convlstm_small | best | 0.878 ± 0.026 | 0.873 ± 0.016 | 0.609 ± 0.058 | 0.770 ± 0.029 |
| convlstm_large | default | 0.729 ± 0.041 | 0.772 ± 0.020 | 0.919 ± 0.057 | 0.576 ± 0.040 |
| convlstm_large | best | 0.867 ± 0.025 | 0.872 ± 0.017 | 0.589 ± 0.055 | 0.761 ± 0.029 |
| unet3d_medium | default | 0.752 ± 0.047 | 0.777 ± 0.019 | 0.945 ± 0.047 | 0.600 ± 0.046 |
| unet3d_medium | best | 0.877 ± 0.035 | 0.872 ± 0.017 | 0.595 ± 0.052 | 0.768 ± 0.036 |
| convlstm_a4h_prev | default | 0.636 ± 0.056 | 0.756 ± 0.022 | 1.186 ± 0.071 | 0.500 ± 0.050 |
| convlstm_a4h_prev | best | 0.802 ± 0.037 | 0.844 ± 0.022 | 0.744 ± 0.063 | 0.687 ± 0.036 |

## 4. Error decomposition

Per movie, as a fraction of GT domains: matched (IoU > 0.5), split (≥ 2 predictions each cover ≥ 25 %),
merged (inside a prediction that covers ≥ 25 % of ≥ 2 GT domains), missed (none of these). extra: predictions
with < 50 % of their area on GT foreground, per predicted domain. Foreground vs separation: PQ when the
predicted foreground is replaced by the GT foreground (same boundary map and decoder) = pq_oracle_fg;
fg_loss = pq_oracle_fg − pq (PQ lost to the foreground), sep_loss = 1 − pq_oracle_fg (lost to separation).

default decoder:

| model | scenario | matched | missed | split | merged | extra | fg_loss | sep_loss |
|---|---|---|---|---|---|---|---|---|
| convlstm_small | film_baseline | 0.83 ± 0.02 | 0.09 ± 0.01 | 0.03 ± 0.01 | 0.10 ± 0.02 | 0.07 ± 0.01 | 0.04 ± 0.01 | 0.27 ± 0.02 |
| convlstm_small | film_irregular | 0.76 ± 0.02 | 0.12 ± 0.01 | 0.02 ± 0.01 | 0.17 ± 0.03 | 0.10 ± 0.02 | 0.06 ± 0.02 | 0.32 ± 0.02 |
| convlstm_small | film_sparse | 0.88 ± 0.02 | 0.10 ± 0.02 | 0.01 ± 0.00 | 0.03 ± 0.01 | 0.07 ± 0.02 | 0.03 ± 0.03 | 0.23 ± 0.02 |
| convlstm_small | film_uniform | 0.83 ± 0.04 | 0.09 ± 0.04 | 0.04 ± 0.01 | 0.08 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.26 ± 0.02 |
| convlstm_small | high_snr | 0.81 ± 0.04 | 0.10 ± 0.03 | 0.04 ± 0.01 | 0.09 ± 0.03 | 0.06 ± 0.01 | 0.05 ± 0.01 | 0.30 ± 0.04 |
| convlstm_small | low_snr | 0.80 ± 0.04 | 0.16 ± 0.04 | 0.00 ± 0.00 | 0.06 ± 0.02 | 0.05 ± 0.03 | 0.05 ± 0.03 | 0.22 ± 0.03 |
| convlstm_small | shaped_emitters | 0.78 ± 0.05 | 0.22 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.07 ± 0.02 | -0.00 ± 0.02 | 0.40 ± 0.04 |
| convlstm_small | single_crystal | 0.85 ± 0.07 | 0.06 ± 0.05 | 0.19 ± 0.08 | 0.03 ± 0.02 | 0.22 ± 0.08 | 0.13 ± 0.08 | 0.34 ± 0.07 |
| convlstm_small | single_molecule | 0.21 ± 0.06 | 0.79 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.05 | 0.03 ± 0.02 | 0.85 ± 0.03 |
| convlstm_small | ALL | 0.77 ± 0.02 | 0.17 ± 0.02 | 0.03 ± 0.01 | 0.07 ± 0.01 | 0.07 ± 0.01 | 0.04 ± 0.01 | 0.34 ± 0.01 |
| convlstm_large | film_baseline | 0.87 ± 0.02 | 0.08 ± 0.01 | 0.03 ± 0.01 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.04 ± 0.01 | 0.24 ± 0.02 |
| convlstm_large | film_irregular | 0.82 ± 0.02 | 0.10 ± 0.01 | 0.02 ± 0.01 | 0.12 ± 0.02 | 0.09 ± 0.02 | 0.04 ± 0.02 | 0.30 ± 0.02 |
| convlstm_large | film_sparse | 0.91 ± 0.02 | 0.07 ± 0.02 | 0.02 ± 0.01 | 0.01 ± 0.01 | 0.11 ± 0.03 | 0.02 ± 0.03 | 0.24 ± 0.03 |
| convlstm_large | film_uniform | 0.88 ± 0.03 | 0.08 ± 0.03 | 0.04 ± 0.01 | 0.03 ± 0.01 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.23 ± 0.02 |
| convlstm_large | high_snr | 0.84 ± 0.03 | 0.10 ± 0.02 | 0.05 ± 0.01 | 0.04 ± 0.01 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.28 ± 0.04 |
| convlstm_large | low_snr | 0.90 ± 0.04 | 0.09 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.05 ± 0.03 | -0.03 ± 0.04 | 0.25 ± 0.04 |
| convlstm_large | shaped_emitters | 0.77 ± 0.04 | 0.23 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.04 ± 0.02 | 0.39 ± 0.04 |
| convlstm_large | single_crystal | 0.81 ± 0.08 | 0.06 ± 0.05 | 0.21 ± 0.08 | 0.00 ± 0.00 | 0.21 ± 0.06 | 0.13 ± 0.05 | 0.27 ± 0.06 |
| convlstm_large | single_molecule | 0.18 ± 0.05 | 0.82 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.02 ± 0.01 | 0.04 ± 0.02 | 0.87 ± 0.03 |
| convlstm_large | ALL | 0.80 ± 0.02 | 0.16 ± 0.02 | 0.04 ± 0.01 | 0.03 ± 0.00 | 0.07 ± 0.01 | 0.04 ± 0.01 | 0.32 ± 0.01 |
| unet3d_medium | film_baseline | 0.83 ± 0.02 | 0.08 ± 0.01 | 0.03 ± 0.01 | 0.11 ± 0.02 | 0.08 ± 0.01 | 0.05 ± 0.01 | 0.27 ± 0.02 |
| unet3d_medium | film_irregular | 0.75 ± 0.03 | 0.11 ± 0.01 | 0.02 ± 0.01 | 0.20 ± 0.03 | 0.09 ± 0.03 | 0.06 ± 0.02 | 0.32 ± 0.02 |
| unet3d_medium | film_sparse | 0.89 ± 0.02 | 0.09 ± 0.02 | 0.01 ± 0.00 | 0.03 ± 0.01 | 0.10 ± 0.03 | -0.01 ± 0.03 | 0.29 ± 0.03 |
| unet3d_medium | film_uniform | 0.83 ± 0.03 | 0.10 ± 0.03 | 0.04 ± 0.01 | 0.08 ± 0.01 | 0.01 ± 0.00 | 0.03 ± 0.01 | 0.25 ± 0.02 |
| unet3d_medium | high_snr | 0.82 ± 0.03 | 0.10 ± 0.03 | 0.04 ± 0.01 | 0.08 ± 0.03 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.30 ± 0.04 |
| unet3d_medium | low_snr | 0.81 ± 0.04 | 0.16 ± 0.04 | 0.00 ± 0.00 | 0.04 ± 0.02 | 0.09 ± 0.04 | 0.05 ± 0.04 | 0.24 ± 0.03 |
| unet3d_medium | shaped_emitters | 0.76 ± 0.05 | 0.24 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.02 | -0.01 ± 0.02 | 0.41 ± 0.04 |
| unet3d_medium | single_crystal | 0.79 ± 0.08 | 0.11 ± 0.07 | 0.19 ± 0.08 | 0.04 ± 0.02 | 0.22 ± 0.06 | 0.16 ± 0.08 | 0.33 ± 0.06 |
| unet3d_medium | single_molecule | 0.15 ± 0.05 | 0.85 ± 0.05 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.05 ± 0.03 | 0.87 ± 0.04 |
| unet3d_medium | ALL | 0.76 ± 0.02 | 0.18 ± 0.02 | 0.03 ± 0.01 | 0.07 ± 0.01 | 0.07 ± 0.01 | 0.04 ± 0.01 | 0.35 ± 0.01 |
| convlstm_a4h_prev | film_baseline | 0.78 ± 0.02 | 0.08 ± 0.01 | 0.02 ± 0.00 | 0.18 ± 0.02 | 0.09 ± 0.02 | 0.05 ± 0.01 | 0.31 ± 0.02 |
| convlstm_a4h_prev | film_irregular | 0.71 ± 0.03 | 0.10 ± 0.02 | 0.02 ± 0.01 | 0.25 ± 0.03 | 0.12 ± 0.03 | 0.05 ± 0.02 | 0.37 ± 0.02 |
| convlstm_a4h_prev | film_sparse | 0.85 ± 0.02 | 0.11 ± 0.02 | 0.01 ± 0.00 | 0.05 ± 0.02 | 0.17 ± 0.04 | 0.06 ± 0.03 | 0.30 ± 0.03 |
| convlstm_a4h_prev | film_uniform | 0.83 ± 0.03 | 0.07 ± 0.03 | 0.04 ± 0.01 | 0.13 ± 0.02 | 0.01 ± 0.00 | 0.00 ± 0.01 | 0.27 ± 0.02 |
| convlstm_a4h_prev | high_snr | 0.77 ± 0.04 | 0.09 ± 0.03 | 0.04 ± 0.01 | 0.15 ± 0.03 | 0.06 ± 0.01 | 0.05 ± 0.01 | 0.33 ± 0.04 |
| convlstm_a4h_prev | low_snr | 0.86 ± 0.03 | 0.10 ± 0.03 | 0.00 ± 0.00 | 0.06 ± 0.03 | 0.06 ± 0.03 | -0.04 ± 0.04 | 0.31 ± 0.03 |
| convlstm_a4h_prev | shaped_emitters | 0.68 ± 0.06 | 0.32 ± 0.06 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.03 | -0.03 ± 0.03 | 0.53 ± 0.04 |
| convlstm_a4h_prev | single_crystal | 0.69 ± 0.09 | 0.21 ± 0.09 | 0.21 ± 0.08 | 0.03 ± 0.03 | 0.29 ± 0.07 | 0.16 ± 0.09 | 0.43 ± 0.06 |
| convlstm_a4h_prev | single_molecule | 0.04 ± 0.01 | 0.96 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.08 ± 0.04 | 0.08 ± 0.04 | 0.90 ± 0.04 |
| convlstm_a4h_prev | ALL | 0.71 ± 0.02 | 0.20 ± 0.02 | 0.03 ± 0.01 | 0.11 ± 0.01 | 0.10 ± 0.01 | 0.04 ± 0.01 | 0.40 ± 0.01 |

best decoder:

| model | scenario | matched | missed | split | merged | extra | fg_loss | sep_loss |
|---|---|---|---|---|---|---|---|---|
| convlstm_small | film_baseline | 0.90 ± 0.01 | 0.03 ± 0.00 | 0.04 ± 0.01 | 0.10 ± 0.02 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.14 ± 0.01 |
| convlstm_small | film_irregular | 0.85 ± 0.02 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.17 ± 0.02 | 0.09 ± 0.02 | 0.08 ± 0.02 | 0.20 ± 0.02 |
| convlstm_small | film_sparse | 0.90 ± 0.02 | 0.08 ± 0.02 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.06 ± 0.02 | 0.07 ± 0.02 | 0.10 ± 0.02 |
| convlstm_small | film_uniform | 0.89 ± 0.03 | 0.06 ± 0.03 | 0.05 ± 0.01 | 0.06 ± 0.02 | 0.01 ± 0.01 | 0.02 ± 0.01 | 0.16 ± 0.02 |
| convlstm_small | high_snr | 0.88 ± 0.02 | 0.03 ± 0.01 | 0.07 ± 0.02 | 0.12 ± 0.03 | 0.04 ± 0.01 | 0.06 ± 0.01 | 0.16 ± 0.03 |
| convlstm_small | low_snr | 0.91 ± 0.03 | 0.09 ± 0.03 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.07 ± 0.04 | 0.04 ± 0.04 | 0.11 ± 0.03 |
| convlstm_small | shaped_emitters | 0.88 ± 0.03 | 0.12 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.06 ± 0.02 | 0.11 ± 0.02 | 0.12 ± 0.02 |
| convlstm_small | single_crystal | 0.89 ± 0.05 | 0.07 ± 0.05 | 0.20 ± 0.08 | 0.03 ± 0.02 | 0.19 ± 0.07 | 0.13 ± 0.07 | 0.31 ± 0.06 |
| convlstm_small | single_molecule | 0.76 ± 0.07 | 0.23 ± 0.07 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.06 ± 0.05 | 0.22 ± 0.04 | 0.14 ± 0.06 |
| convlstm_small | ALL | 0.88 ± 0.01 | 0.08 ± 0.01 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.06 ± 0.01 | 0.08 ± 0.01 | 0.15 ± 0.01 |
| convlstm_large | film_baseline | 0.92 ± 0.01 | 0.03 ± 0.00 | 0.04 ± 0.01 | 0.08 ± 0.01 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.12 ± 0.01 |
| convlstm_large | film_irregular | 0.88 ± 0.02 | 0.04 ± 0.01 | 0.05 ± 0.01 | 0.14 ± 0.02 | 0.08 ± 0.02 | 0.07 ± 0.02 | 0.18 ± 0.02 |
| convlstm_large | film_sparse | 0.91 ± 0.02 | 0.06 ± 0.02 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.08 ± 0.02 | 0.08 ± 0.03 | 0.10 ± 0.02 |
| convlstm_large | film_uniform | 0.92 ± 0.03 | 0.04 ± 0.03 | 0.06 ± 0.01 | 0.06 ± 0.01 | 0.01 ± 0.00 | 0.03 ± 0.01 | 0.13 ± 0.02 |
| convlstm_large | high_snr | 0.89 ± 0.02 | 0.04 ± 0.01 | 0.07 ± 0.02 | 0.10 ± 0.02 | 0.04 ± 0.01 | 0.07 ± 0.01 | 0.15 ± 0.03 |
| convlstm_large | low_snr | 0.97 ± 0.01 | 0.03 ± 0.01 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.03 | -0.01 ± 0.02 | 0.10 ± 0.02 |
| convlstm_large | shaped_emitters | 0.89 ± 0.02 | 0.11 ± 0.02 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.10 ± 0.03 | 0.15 ± 0.03 | 0.09 ± 0.01 |
| convlstm_large | single_crystal | 0.88 ± 0.07 | 0.05 ± 0.05 | 0.21 ± 0.08 | 0.00 ± 0.00 | 0.23 ± 0.06 | 0.15 ± 0.03 | 0.22 ± 0.05 |
| convlstm_large | single_molecule | 0.76 ± 0.07 | 0.23 ± 0.07 | 0.00 ± 0.00 | 0.02 ± 0.02 | 0.02 ± 0.01 | 0.22 ± 0.04 | 0.14 ± 0.06 |
| convlstm_large | ALL | 0.89 ± 0.01 | 0.06 ± 0.01 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.07 ± 0.01 | 0.09 ± 0.01 | 0.13 ± 0.01 |
| unet3d_medium | film_baseline | 0.92 ± 0.01 | 0.03 ± 0.00 | 0.04 ± 0.01 | 0.08 ± 0.01 | 0.06 ± 0.01 | 0.06 ± 0.01 | 0.13 ± 0.01 |
| unet3d_medium | film_irregular | 0.86 ± 0.02 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.16 ± 0.03 | 0.08 ± 0.02 | 0.07 ± 0.02 | 0.20 ± 0.02 |
| unet3d_medium | film_sparse | 0.93 ± 0.02 | 0.07 ± 0.02 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.08 ± 0.02 | 0.06 ± 0.03 | 0.12 ± 0.02 |
| unet3d_medium | film_uniform | 0.91 ± 0.03 | 0.04 ± 0.03 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.15 ± 0.02 |
| unet3d_medium | high_snr | 0.89 ± 0.02 | 0.04 ± 0.01 | 0.06 ± 0.01 | 0.10 ± 0.02 | 0.04 ± 0.01 | 0.08 ± 0.02 | 0.16 ± 0.03 |
| unet3d_medium | low_snr | 0.88 ± 0.04 | 0.12 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.07 ± 0.04 | 0.06 ± 0.05 | 0.13 ± 0.03 |
| unet3d_medium | shaped_emitters | 0.87 ± 0.03 | 0.13 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.05 ± 0.02 | 0.11 ± 0.03 | 0.12 ± 0.02 |
| unet3d_medium | single_crystal | 0.87 ± 0.06 | 0.10 ± 0.07 | 0.21 ± 0.08 | 0.02 ± 0.02 | 0.20 ± 0.06 | 0.17 ± 0.07 | 0.28 ± 0.06 |
| unet3d_medium | single_molecule | 0.77 ± 0.07 | 0.23 ± 0.07 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.19 ± 0.02 | 0.17 ± 0.06 |
| unet3d_medium | ALL | 0.89 ± 0.01 | 0.08 ± 0.01 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.08 ± 0.01 | 0.16 ± 0.01 |
| convlstm_a4h_prev | film_baseline | 0.89 ± 0.01 | 0.04 ± 0.00 | 0.04 ± 0.01 | 0.10 ± 0.02 | 0.08 ± 0.01 | 0.08 ± 0.01 | 0.16 ± 0.01 |
| convlstm_a4h_prev | film_irregular | 0.85 ± 0.02 | 0.06 ± 0.01 | 0.05 ± 0.01 | 0.17 ± 0.03 | 0.11 ± 0.03 | 0.07 ± 0.02 | 0.24 ± 0.02 |
| convlstm_a4h_prev | film_sparse | 0.89 ± 0.02 | 0.09 ± 0.02 | 0.01 ± 0.00 | 0.02 ± 0.01 | 0.14 ± 0.04 | 0.11 ± 0.04 | 0.13 ± 0.02 |
| convlstm_a4h_prev | film_uniform | 0.91 ± 0.02 | 0.03 ± 0.02 | 0.05 ± 0.01 | 0.07 ± 0.02 | 0.01 ± 0.00 | 0.01 ± 0.01 | 0.16 ± 0.02 |
| convlstm_a4h_prev | high_snr | 0.87 ± 0.02 | 0.04 ± 0.01 | 0.07 ± 0.02 | 0.12 ± 0.03 | 0.06 ± 0.01 | 0.08 ± 0.01 | 0.18 ± 0.03 |
| convlstm_a4h_prev | low_snr | 0.96 ± 0.02 | 0.04 ± 0.02 | 0.02 ± 0.02 | 0.00 ± 0.00 | 0.06 ± 0.03 | -0.02 ± 0.04 | 0.17 ± 0.03 |
| convlstm_a4h_prev | shaped_emitters | 0.83 ± 0.04 | 0.17 ± 0.04 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.11 ± 0.03 | 0.11 ± 0.03 | 0.20 ± 0.02 |
| convlstm_a4h_prev | single_crystal | 0.72 ± 0.09 | 0.21 ± 0.09 | 0.21 ± 0.08 | 0.00 ± 0.00 | 0.29 ± 0.07 | 0.18 ± 0.06 | 0.39 ± 0.06 |
| convlstm_a4h_prev | single_molecule | 0.61 ± 0.08 | 0.38 ± 0.08 | 0.00 ± 0.00 | 0.01 ± 0.01 | 0.02 ± 0.02 | 0.24 ± 0.05 | 0.26 ± 0.07 |
| convlstm_a4h_prev | ALL | 0.85 ± 0.01 | 0.10 ± 0.01 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.09 ± 0.01 | 0.09 ± 0.01 | 0.20 ± 0.01 |

![loss](pq_loss.png)

Empty movies (silent + noise_only): predicted domains and false-positive area fraction.

| model | decoder | n_pred | fp_area |
|---|---|---|---|
| convlstm_small | default | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| convlstm_small | best | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| convlstm_large | default | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| convlstm_large | best | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| unet3d_medium | default | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| unet3d_medium | best | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| convlstm_a4h_prev | default | 0.00 ± 0.00 | 0.0000 ± 0.0000 |
| convlstm_a4h_prev | best | 0.00 ± 0.00 | 0.0000 ± 0.0000 |

## 5. Summary (best decoder of each model unless stated)

| model | params_M | score_default | score_best | pq | bf1_05 | boundary_AP | sm_hit_native | sm_loc_err_px | sm_area_ratio | shaped_det_f1 | fg_loss | sep_loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| convlstm_small | 0.58 | 0.665 ± 0.013 | 0.807 ± 0.012 | 0.765 ± 0.012 | 0.850 ± 0.012 | 0.886 ± 0.009 | 0.77 ± 0.07 | 0.22 ± 0.02 | 1.02 ± 0.01 | 0.878 ± 0.026 | 0.081 ± 0.009 | 0.154 ± 0.010 |
| convlstm_large | 2.91 | 0.686 ± 0.012 | 0.821 ± 0.010 | 0.780 ± 0.011 | 0.861 ± 0.011 | 0.902 ± 0.008 | 0.78 ± 0.07 | 0.23 ± 0.03 | 1.06 ± 0.04 | 0.867 ± 0.025 | 0.086 ± 0.008 | 0.133 ± 0.009 |
| unet3d_medium | 3.6 | 0.657 ± 0.013 | 0.804 ± 0.011 | 0.763 ± 0.012 | 0.844 ± 0.012 | 0.888 ± 0.010 | 0.78 ± 0.07 | 0.23 ± 0.03 | 1.02 ± 0.01 | 0.877 ± 0.035 | 0.081 ± 0.009 | 0.156 ± 0.010 |
| convlstm_a4h_prev | 0.58 | 0.602 ± 0.014 | 0.752 ± 0.012 | 0.712 ± 0.014 | 0.793 ± 0.013 | 0.847 ± 0.011 | 0.63 ± 0.08 | 0.26 ± 0.03 | 1.08 ± 0.05 | 0.802 ± 0.037 | 0.089 ± 0.010 | 0.199 ± 0.011 |

Paired differences of the per-movie score (row model − column model, best decoders, same movies);
|diff| > 2 SE is a reasonably clear difference:

| model | convlstm_small | convlstm_large | unet3d_medium | convlstm_a4h_prev |
|---|---|---|---|---|
| convlstm_small |  | -0.0136 ± 0.0043 | 0.0035 ± 0.0037 | 0.0549 ± 0.0065 |
| convlstm_large | 0.0136 ± 0.0043 |  | 0.0171 ± 0.0047 | 0.0685 ± 0.0070 |
| unet3d_medium | -0.0035 ± 0.0037 | -0.0171 ± 0.0047 |  | 0.0514 ± 0.0065 |
| convlstm_a4h_prev | -0.0549 ± 0.0065 | -0.0685 ± 0.0070 | -0.0514 ± 0.0065 |  |

Same per scenario (PQ, best decoders):

| scenario | convlstm_small − convlstm_large | convlstm_small − unet3d_medium | convlstm_small − convlstm_a4h_prev | convlstm_large − unet3d_medium | convlstm_large − convlstm_a4h_prev | unet3d_medium − convlstm_a4h_prev |
|---|---|---|---|---|---|---|
| film_baseline | -0.009 ± 0.005 | 0.003 ± 0.007 | 0.046 ± 0.009 | 0.012 ± 0.006 | 0.055 ± 0.008 | 0.043 ± 0.007 |
| film_irregular | -0.025 ± 0.010 | -0.011 ± 0.011 | 0.024 ± 0.016 | 0.015 ± 0.012 | 0.049 ± 0.011 | 0.035 ± 0.012 |
| film_sparse | 0.003 ± 0.016 | 0.005 ± 0.012 | 0.072 ± 0.022 | 0.002 ± 0.011 | 0.069 ± 0.017 | 0.067 ± 0.015 |
| film_uniform | -0.018 ± 0.008 | -0.010 ± 0.005 | -0.007 ± 0.012 | 0.008 ± 0.005 | 0.011 ± 0.008 | 0.003 ± 0.011 |
| high_snr | -0.006 ± 0.009 | 0.009 ± 0.009 | 0.034 ± 0.009 | 0.015 ± 0.010 | 0.039 ± 0.010 | 0.025 ± 0.010 |
| low_snr | -0.059 ± 0.034 | 0.039 ± 0.027 | -0.011 ± 0.027 | 0.098 ± 0.033 | 0.048 ± 0.020 | -0.049 ± 0.032 |
| shaped_emitters | 0.009 ± 0.025 | 0.002 ± 0.013 | 0.083 ± 0.020 | -0.007 ± 0.029 | 0.074 ± 0.036 | 0.080 ± 0.026 |
| single_crystal | -0.065 ± 0.051 | 0.009 ± 0.036 | 0.128 ± 0.041 | 0.074 ± 0.051 | 0.193 ± 0.059 | 0.119 ± 0.043 |
| single_molecule | -0.003 ± 0.005 | -0.000 ± 0.013 | 0.138 ± 0.037 | 0.002 ± 0.014 | 0.141 ± 0.038 | 0.138 ± 0.042 |
