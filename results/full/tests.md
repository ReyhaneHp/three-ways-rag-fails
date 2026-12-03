# Paired tests (EM: exact McNemar, n01 = first wrong/second right, n10 = reverse; F1: paired bootstrap of mean difference, first minus second)

| comparison | n | n01/n10 | McNemar p | dF1 [95% CI] |
|---|---|---|---|---|
| A_noidk vs B | 200 | 91/2 | 0.0000 | -0.502 [-0.565, -0.439] |
| D(2) vs E(2) | 200 | 14/10 | 0.5413 | -0.019 [-0.056, 0.019] |
| F(2) vs D(2) | 200 | 9/8 | 1.0000 | -0.006 [-0.041, 0.027] |
| F_oracle(2) vs D(2) | 200 | 7/8 | 1.0000 | 0.007 [-0.030, 0.042] |
| D(4) vs E(4) | 200 | 19/7 | 0.0290 | -0.061 [-0.107, -0.018] |
| F(4) vs D(4) | 200 | 12/15 | 0.7011 | 0.012 [-0.030, 0.055] |
| F_oracle(4) vs D(4) | 200 | 13/11 | 0.8388 | -0.007 [-0.049, 0.035] |
| D(8) vs E(8) | 200 | 16/6 | 0.0525 | -0.062 [-0.105, -0.020] |
| F(8) vs D(8) | 200 | 14/11 | 0.6900 | -0.007 [-0.053, 0.039] |
| F_oracle(8) vs D(8) | 200 | 10/9 | 1.0000 | 0.016 [-0.024, 0.056] |

## Abstention / correctness, closed book vs insufficient context (main questions)

- abstention rate: A 0.640, H 0.905, n=200, n01/n10=59/6, McNemar p=0.0000, diff -0.265 [-0.335, -0.195]
- correct rate: A 0.105, H 0.020, n=200, n01/n10=0/17, McNemar p=0.0000, diff 0.085 [0.050, 0.125]
- correct rate: A_noidk 0.185, H 0.020, n=200, n01/n10=0/33, McNemar p=0.0000, diff 0.165 [0.115, 0.215]
- Among 37 questions A_noidk got right, H: correct 4/37, abstain 33/37, hallucinate 0/37
