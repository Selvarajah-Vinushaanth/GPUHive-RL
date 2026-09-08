# GPUHive Evaluation Report

```
Table 4 -- key evaluation metrics
  backend=simulated (PREDICTED by the cost model), machine=hetero-4, 2 repetitions x 2 load levels, n=72 records

policy          time ms          95% CI  speedup   util   imbal   comm  opt gap  devs  single  1-dev acc  fallback   fail  decide ms
------------  ---------  --------------  -------  -----  ------  -----  -------  ----  ------  ---------  --------  -----  ---------
dynamic           4.624  [1.772,13.219]     1.56  48.7%   0.046  58.9%        -  4.00    0.0%          -      0.0%   0.0%      0.290
equal             4.990  [1.794,17.359]     1.45  50.7%   0.135  48.5%        -  4.00    0.0%          -      0.0%   0.0%      0.118
proportional      4.935  [1.756,15.032]     1.46  49.4%   0.076  56.5%        -  4.00    0.0%          -      0.0%   0.0%      0.109
regression        7.422  [1.656,27.215]     0.98  56.6%   0.000  64.2%        -  1.00  100.0%          -      0.0%   0.0%      0.062
rl                5.300  [1.683,18.759]     1.35  54.4%   0.014  60.3%        -  2.00    0.0%          -      0.0%   0.0%      0.880
single            7.122  [1.632,25.962]     1.02  56.6%   0.000  66.9%        -  1.00  100.0%          -      0.0%   0.0%      0.056
```

```
Comparison of 'rl' against the baselines (total_ms)
  backend=simulated (PREDICTED by the cost model), machine=hetero-4, 2 repetitions x 2 load levels, n=72 records
  Paired Wilcoxon signed-rank on matched (task, load, repetition); positive improvement = faster.
  Holm-Bonferroni correction applied across the family of comparisons.

vs baseline   improvement            95% CI  pairs         p  sig(Holm)  Cliff's d  effect    
------------  -----------  ----------------  -----  --------  ---------  ---------  ----------
dynamic            -14.6%  [-315.2,  +64.3]     12  2.07e-02  no            +0.167  small     
equal               -6.2%  [-285.2,  +70.3]     12  6.53e-02  no            +0.111  negligible
proportional        -7.4%  [-290.7,  +66.9]     12  4.55e-02  no            +0.111  negligible
regression         +28.6%  [-229.3,  +81.0]     12  2.07e-02  no            -0.153  small     
single             +25.6%  [-234.1,  +80.3]     12  2.54e-02  no            -0.111  negligible
```
