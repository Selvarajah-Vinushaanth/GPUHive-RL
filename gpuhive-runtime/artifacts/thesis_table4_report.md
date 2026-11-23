# GPUHive Final Year Project Evaluation Report

Generated according to Section 3.9 & Table 4 of the FYP Proposal.

```
Table 4 -- key evaluation metrics
  backend=simulated (PREDICTED by the cost model), machine=hetero-4, 3 repetitions x 2 load levels, n=180 records

policy          time ms         95% CI  speedup   util   imbal   comm  opt gap  devs  single  1-dev acc  fallback   fail  decide ms
------------  ---------  -------------  -------  -----  ------  -----  -------  ----  ------  ---------  --------  -----  ---------
dynamic           1.714  [1.689,1.756]     0.93   5.5%   0.002   2.1%    +7.0%  3.00   20.0%          -      0.0%   0.0%      0.065
equal             1.698  [1.678,1.732]     0.94   3.7%   0.000   2.1%    +6.2%  3.00   20.0%          -      0.0%   0.0%      0.039
proportional      1.722  [1.686,1.754]     0.93   3.7%   0.003   2.2%    +7.1%  3.00   20.0%          -      0.0%   0.0%      0.041
regression        1.616  [1.604,1.627]     1.00   4.3%   0.000   1.2%    +0.4%  1.00  100.0%          -      0.0%   0.0%      0.023
rl                1.647  [1.635,1.663]     0.98   4.1%   0.001   1.7%    +2.4%  1.80   20.0%          -      0.0%   0.0%      0.307
single            1.610  [1.585,1.621]     0.99   4.3%   0.000   1.2%    +0.7%  1.00  100.0%          -      0.0%   0.0%      0.023
```

```
Comparison of 'rl' against the baselines (total_ms)
  backend=simulated (PREDICTED by the cost model), machine=hetero-4, 3 repetitions x 2 load levels, n=180 records
  Paired Wilcoxon signed-rank on matched (task, load, repetition); positive improvement = faster.
  Holm-Bonferroni correction applied across the family of comparisons.

vs baseline   improvement            95% CI  pairs         p  sig(Holm)  Cliff's d  effect
------------  -----------  ----------------  -----  --------  ---------  ---------  ------
dynamic             +3.9%  [  +2.2,   +6.6]     30  2.14e-04  yes           -0.576  large 
equal               +3.0%  [  +1.5,   +5.1]     30  6.89e-04  yes           -0.504  large 
proportional        +4.4%  [  +1.8,   +6.3]     30  1.10e-04  yes           -0.484  large 
regression          -1.9%  [  -3.2,   -0.7]     30  3.98e-03  yes           +0.384  medium
single              -2.3%  [  -4.2,   -1.2]     30  5.49e-04  yes           +0.456  medium
```
