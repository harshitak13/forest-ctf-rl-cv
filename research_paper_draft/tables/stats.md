# Key comparisons

| Claim | Stage | Mode | Seeds | P(X>Y) [95% CI] | IQM diff pp [95% CI] |
|---|---|---|---|---|---|
| Keypoint graph > CNN | s0_static | greedy | 5/5 | 0.76 [0.40, 1.00] | +12.3 [-3.7, +28.0] |
| Keypoint graph > detection | s0_static | greedy | 5/5 | 0.92 [0.68, 1.00] | +20.7 [+6.0, +73.0] |
| Blob-only > keypoint graph | s0_static | greedy | 5/5 | 0.80 [0.46, 1.00] | +4.0 [-0.3, +14.0] |
| Blob-only > CNN | s0_static | greedy | 5/5 | 0.98 [0.88, 1.00] | +16.3 [+3.7, +31.3] |
| Keypoint graph > SIFT-only | s0_static | greedy | 5/5 | 1.00 [1.00, 1.00] | +51.7 [+32.0, +75.3] |
| GAT > DeepSets | s0_static | greedy | 5/5 | 0.36 [0.00, 0.72] | -2.7 [-12.3, +3.7] |
| PPO CNN > DQN CNN | s0_static | greedy | 5/3 | 0.87 [0.47, 1.00] | +38.3 [+2.3, +71.3] |
| Privileged state > keypoint graph | s1_chase | stochastic | 5/5 | 1.00 [1.00, 1.00] | +38.3 [+26.3, +49.7] |
| Keypoint graph > CNN | s1_chase | stochastic | 5/5 | 0.90 [0.64, 1.00] | +12.0 [+1.3, +23.3] |
| Detection > CNN | s1_chase | stochastic | 5/5 | 1.00 [1.00, 1.00] | +13.3 [+6.7, +23.3] |
| Curriculum > scratch (privileged) | s1_chase | stochastic | 5/5 | 0.46 [0.08, 0.84] | -0.3 [-12.0, +10.0] |
| Curriculum > scratch (privileged) | s2_conceal | stochastic | 5/5 | 0.54 [0.16, 0.88] | -0.3 [-7.0, +8.7] |
| Keypoint graph > CNN, 600k | s0_static | greedy | 5/5 | 0.54 [0.18, 0.94] | +0.3 [-2.0, +3.0] |
| Aug.\ graph > graph (clean, 300k) | robust:clean | greedy | 5/5 | 0.00 [0.00, 0.00] | -49.7 [-83.7, -18.0] |
| Aug.\ graph 600k > aug.\ graph 300k (clean) | robust:clean | greedy | 5/5 | 1.00 [1.00, 1.00] | +45.7 [+15.0, +81.0] |
| Aug.\ graph > graph (hue $+10^\circ$, 600k) | robust:hue10 | greedy | 5/5 | 1.00 [1.00, 1.00] | +67.3 [+48.0, +81.0] |
| Aug.\ graph > graph (noise, 600k) | robust:noise10 | greedy | 5/5 | 1.00 [1.00, 1.00] | +88.3 [+63.7, +100.0] |
| Aug.\ CNN > aug.\ graph (sat.\ $\times0.6$, 600k) | robust:sat60 | greedy | 5/5 | 1.00 [1.00, 1.00] | +33.0 [+18.3, +49.7] |
| Aug.\ detection > detection (clean, 600k) | robust:clean | greedy | 5/5 | 0.00 [0.00, 0.00] | -48.3 [-73.0, -31.7] |
| Aug.\ blob-only > blob-only (dark, 600k) | robust:dark60 | greedy | 5/5 | 0.00 [0.00, 0.00] | -79.0 [-95.0, -31.3] |
| Fine-tuned > imitation only (5v5) | s3_full5v5 | stochastic | 5/5 | 0.52 [0.16, 0.88] | +0.7 [-4.0, +5.0] |
| Path-potential > original shaping, both + imitation term (5v5) | s3_full5v5 | stochastic | 5/5 | 0.54 [0.18, 0.88] | +0.3 [-4.7, +5.7] |
| Path-potential > original shaping (5v5) | s3_full5v5 | stochastic | 5/5 | 1.00 [1.00, 1.00] | +25.0 [+1.7, +40.7] |
| All opponents + path lengths > nearest only | s3_full1v1 | stochastic | 5/5 | 0.90 [0.64, 1.00] | +6.0 [+1.7, +11.0] |
