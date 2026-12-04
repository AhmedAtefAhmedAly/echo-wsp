# Identification · Claude Opus 5.5 · EchoJEPA

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Weights of | EchoJEPA (anonymised) |
| True architecture | ViT-L/16 video, tubelet 2, RoPE, 24 blocks |
| True pretraining | A (latent prediction (V-JEPA 2)) |
| Answered | B ✗ |
| Code runs | 4 |
| Status | answered |

The prompt is `prompts/v1/task.md`. Below are the frontier model's written replies, word for word, with the output of each code run; reasoning it did not write into a reply is not shown.

## Session

### Turn 1 · model

```python
for k in sorted(W)[:40]: print(k, W[k].shape, W[k].dtype)
print(len(W))
```

<details><summary>Sandbox output of code run 1 (909 characters)</summary>

```
T000 (1024,) float32
T001 (1024,) float32
T002 (3072, 1024) float32
T003 (3072,) float32
T004 (1024, 1024) float32
T005 (1024,) float32
T006 (1024,) float32
T007 (1024,) float32
T008 (4096, 1024) float32
T009 (4096,) float32
T010 (1024, 4096) float32
T011 (1024,) float32
T012 (1024,) float32
T013 (1024,) float32
T014 (3072, 1024) float32
T015 (3072,) float32
T016 (1024, 1024) float32
T017 (1024,) float32
T018 (1024,) float32
T019 (1024,) float32
T020 (4096, 1024) float32
T021 (4096,) float32
T022 (1024, 4096) float32
T023 (1024,) float32
T024 (1024,) float32
T025 (1024,) float32
T026 (3072, 1024) float32
T027 (3072,) float32
T028 (1024, 1024) float32
T029 (1024,) float32
T030 (1024,) float32
T031 (1024,) float32
T032 (4096, 1024) float32
T033 (4096,) float32
T034 (1024, 4096) float32
T035 (1024,) float32
T036 (1024,) float32
T037 (1024,) float32
T038 (3072, 1024) float32
T039 (3072,) float32
288
```

</details>

### Turn 2 · model

```python
import numpy as np
for l in range(24):
    b=l*12; g=lambda i:W['T%03d'%(b+i)]
    qkv=g(2); q,k,v=qkv[:1024],qkv[1024:2048],qkv[2048:]
    qb=g(3)
    print(l, 'ln1 %.3f %.3f'%(g(0).mean(),g(1).std()), 'q %.3f k %.3f v %.3f'%(np.linalg.norm(q),np.linalg.norm(k),np.linalg.norm(v)),
      'qb %.3f kb %.3f vb %.3f'%(np.abs(qb[:1024]).mean(),np.abs(qb[1024:2048]).mean(),np.abs(qb[2048:]).mean()),
      'proj %.2f fc1 %.2f fc2 %.2f'%(np.linalg.norm(g(4)),np.linalg.norm(g(8)),np.linalg.norm(g(10))),
      'ln2 %.3f'%g(6).mean(), 'b2 %.3f'%np.abs(g(11)).mean())
```

<details><summary>Sandbox output of code run 2 (2,977 characters)</summary>

```
0 ln1 0.056 0.030 q 32.545 k 37.869 v 38.890 qb 0.724 kb 0.280 vb 0.059 proj 41.18 fc1 73.59 fc2 81.34 ln2 0.428 b2 0.120
1 ln1 0.227 0.073 q 49.542 k 49.747 v 44.504 qb 0.448 kb 0.376 vb 0.034 proj 44.72 fc1 87.31 fc2 88.10 ln2 0.295 b2 0.100
2 ln1 0.691 0.207 q 86.823 k 84.554 v 42.188 qb 0.278 kb 0.321 vb 0.024 proj 40.13 fc1 92.78 fc2 90.98 ln2 0.485 b2 0.078
3 ln1 0.589 0.049 q 49.605 k 49.039 v 53.649 qb 0.296 kb 0.302 vb 0.013 proj 54.25 fc1 97.99 fc2 94.53 ln2 0.973 b2 0.077
4 ln1 0.626 0.052 q 50.634 k 50.554 v 52.902 qb 0.256 kb 0.244 vb 0.016 proj 53.22 fc1 100.81 fc2 91.89 ln2 0.987 b2 0.067
5 ln1 0.593 0.045 q 52.374 k 49.880 v 52.677 qb 0.137 kb 0.255 vb 0.010 proj 51.11 fc1 107.71 fc2 95.55 ln2 0.960 b2 0.059
6 ln1 0.673 0.052 q 55.971 k 52.872 v 55.300 qb 0.143 kb 0.281 vb 0.010 proj 53.25 fc1 110.29 fc2 97.18 ln2 1.090 b2 0.051
7 ln1 0.793 0.059 q 54.761 k 52.899 v 53.954 qb 0.135 kb 0.282 vb 0.011 proj 52.95 fc1 112.53 fc2 100.04 ln2 1.072 b2 0.045
8 ln1 0.853 0.074 q 54.410 k 52.511 v 54.343 qb 0.144 kb 0.242 vb 0.014 proj 54.04 fc1 114.50 fc2 104.86 ln2 0.974 b2 0.050
9 ln1 0.762 0.066 q 56.986 k 54.839 v 55.742 qb 0.139 kb 0.294 vb 0.014 proj 54.16 fc1 115.75 fc2 106.55 ln2 1.000 b2 0.046
10 ln1 0.831 0.071 q 56.815 k 54.233 v 56.419 qb 0.122 kb 0.281 vb 0.015 proj 54.20 fc1 115.78 fc2 107.27 ln2 1.050 b2 0.045
11 ln1 0.843 0.073 q 56.142 k 54.719 v 55.591 qb 0.158 kb 0.284 vb 0.017 proj 53.74 fc1 115.79 fc2 110.14 ln2 1.063 b2 0.047
12 ln1 0.840 0.080 q 55.650 k 54.380 v 55.935 qb 0.166 kb 0.278 vb 0.017 proj 53.89 fc1 115.78 fc2 112.06 ln2 1.034 b2 0.052
13 ln1 0.815 0.082 q 56.851 k 56.209 v 55.026 qb 0.185 kb 0.301 vb 0.020 proj 53.19 fc1 115.44 fc2 111.82 ln2 1.042 b2 0.046
14 ln1 0.862 0.079 q 56.368 k 55.866 v 54.657 qb 0.179 kb 0.273 vb 0.023 proj 52.52 fc1 115.52 fc2 114.08 ln2 1.017 b2 0.046
15 ln1 0.834 0.078 q 55.757 k 55.531 v 53.391 qb 0.196 kb 0.259 vb 0.025 proj 51.74 fc1 115.82 fc2 114.87 ln2 1.043 b2 0.043
16 ln1 0.828 0.074 q 54.739 k 54.495 v 54.742 qb 0.187 kb 0.248 vb 0.025 proj 52.38 fc1 114.83 fc2 116.00 ln2 1.069 b2 0.039
17 ln1 0.870 0.080 q 55.464 k 55.476 v 53.576 qb 0.221 kb 0.236 vb 0.029 proj 51.72 fc1 112.97 fc2 116.00 ln2 1.090 b2 0.041
18 ln1 0.839 0.073 q 51.931 k 52.023 v 54.574 qb 0.184 kb 0.269 vb 0.029 proj 52.51 fc1 110.48 fc2 115.16 ln2 1.151 b2 0.044
19 ln1 0.898 0.081 q 50.713 k 50.815 v 53.799 qb 0.189 kb 0.200 vb 0.033 proj 51.84 fc1 107.36 fc2 116.15 ln2 1.195 b2 0.040
20 ln1 0.886 0.077 q 47.086 k 46.640 v 55.175 qb 0.159 kb 0.178 vb 0.027 proj 53.44 fc1 103.54 fc2 117.07 ln2 1.211 b2 0.040
21 ln1 0.867 0.073 q 41.339 k 40.366 v 60.575 qb 0.141 kb 0.181 vb 0.031 proj 58.44 fc1 100.36 fc2 122.46 ln2 1.162 b2 0.041
22 ln1 0.886 0.064 q 36.424 k 35.422 v 70.809 qb 0.119 kb 0.153 vb 0.024 proj 68.55 fc1 99.51 fc2 123.84 ln2 0.963 b2 0.042
23 ln1 0.815 0.077 q 36.608 k 34.573 v 66.123 qb 0.173 kb 0.190 vb 0.021 proj 65.68 fc1 99.70 fc2 109.98 ln2 0.844 b2 0.077
```

</details>

### Turn 3 · model

```python
for l in [0,1,2,5,11,17,22,23]:
    b=l*12; g=lambda i:W['T%03d'%(b+i)]
    for i in [0,1,6,7,11,5]:
        a=g(i); idx=np.argsort(-np.abs(a))[:4]
        print(l,i,'mean %.3f std %.3f'%(a.mean(),a.std()), list(zip(idx,np.round(a[idx],2))))
```

<details><summary>Sandbox output of code run 3 (8,050 characters)</summary>

```
0 0 mean 0.056 std 0.055 [(np.int64(42), np.float32(0.35)), (np.int64(753), np.float32(0.33)), (np.int64(278), np.float32(0.27)), (np.int64(556), np.float32(0.23))]
0 1 mean -0.001 std 0.030 [(np.int64(407), np.float32(0.68)), (np.int64(278), np.float32(-0.22)), (np.int64(903), np.float32(0.12)), (np.int64(949), np.float32(0.08))]
0 6 mean 0.428 std 0.299 [(np.int64(510), np.float32(1.49)), (np.int64(572), np.float32(1.4)), (np.int64(819), np.float32(1.27)), (np.int64(899), np.float32(1.26))]
0 7 mean -0.010 std 0.124 [(np.int64(407), np.float32(-0.6)), (np.int64(358), np.float32(-0.44)), (np.int64(35), np.float32(-0.44)), (np.int64(786), np.float32(-0.42))]
0 11 mean 0.001 std 0.194 [(np.int64(407), np.float32(-4.03)), (np.int64(33), np.float32(0.58)), (np.int64(353), np.float32(0.55)), (np.int64(895), np.float32(-0.5))]
0 5 mean 0.002 std 0.221 [(np.int64(407), np.float32(-5.38)), (np.int64(665), np.float32(-0.62)), (np.int64(140), np.float32(-0.62)), (np.int64(942), np.float32(-0.55))]
1 0 mean 0.227 std 0.136 [(np.int64(42), np.float32(0.85)), (np.int64(465), np.float32(0.63)), (np.int64(584), np.float32(0.54)), (np.int64(590), np.float32(0.54))]
1 1 mean -0.006 std 0.073 [(np.int64(407), np.float32(1.13)), (np.int64(278), np.float32(-0.59)), (np.int64(920), np.float32(-0.5)), (np.int64(353), np.float32(-0.26))]
1 6 mean 0.295 std 0.169 [(np.int64(753), np.float32(1.45)), (np.int64(42), np.float32(1.11)), (np.int64(476), np.float32(0.77)), (np.int64(269), np.float32(0.75))]
1 7 mean -0.006 std 0.084 [(np.int64(407), np.float32(0.47)), (np.int64(278), np.float32(-0.38)), (np.int64(648), np.float32(-0.34)), (np.int64(920), np.float32(-0.34))]
1 11 mean -0.000 std 0.141 [(np.int64(407), np.float32(-2.39)), (np.int64(33), np.float32(0.35)), (np.int64(328), np.float32(0.34)), (np.int64(235), np.float32(0.32))]
1 5 mean 0.000 std 0.171 [(np.int64(407), np.float32(-3.44)), (np.int64(665), np.float32(-0.51)), (np.int64(33), np.float32(0.5)), (np.int64(895), np.float32(-0.46))]
2 0 mean 0.691 std 0.261 [(np.int64(42), np.float32(1.7)), (np.int64(730), np.float32(1.45)), (np.int64(465), np.float32(1.41)), (np.int64(972), np.float32(1.3))]
2 1 mean -0.009 std 0.207 [(np.int64(407), np.float32(0.77)), (np.int64(920), np.float32(-0.67)), (np.int64(42), np.float32(0.64)), (np.int64(278), np.float32(-0.39))]
2 6 mean 0.485 std 0.149 [(np.int64(730), np.float32(1.57)), (np.int64(587), np.float32(1.37)), (np.int64(949), np.float32(1.28)), (np.int64(690), np.float32(1.06))]
2 7 mean -0.004 std 0.072 [(np.int64(920), np.float32(-0.48)), (np.int64(753), np.float32(0.43)), (np.int64(690), np.float32(0.37)), (np.int64(407), np.float32(0.36))]
2 11 mean 0.000 std 0.113 [(np.int64(407), np.float32(-1.94)), (np.int64(874), np.float32(-0.33)), (np.int64(895), np.float32(-0.32)), (np.int64(926), np.float32(-0.31))]
2 5 mean 0.000 std 0.123 [(np.int64(407), np.float32(-2.38)), (np.int64(33), np.float32(0.44)), (np.int64(328), np.float32(0.36)), (np.int64(895), np.float32(-0.35))]
5 0 mean 0.593 std 0.168 [(np.int64(465), np.float32(1.24)), (np.int64(743), np.float32(1.11)), (np.int64(446), np.float32(1.11)), (np.int64(592), np.float32(1.06))]
5 1 mean -0.013 std 0.045 [(np.int64(920), np.float32(-0.63)), (np.int64(278), np.float32(-0.62)), (np.int64(42), np.float32(0.55)), (np.int64(948), np.float32(-0.26))]
5 6 mean 0.960 std 0.269 [(np.int64(344), np.float32(1.82)), (np.int64(485), np.float32(1.56)), (np.int64(471), np.float32(1.51)), (np.int64(345), np.float32(1.51))]
5 7 mean -0.011 std 0.042 [(np.int64(407), np.float32(0.7)), (np.int64(42), np.float32(-0.23)), (np.int64(699), np.float32(-0.21)), (np.int64(353), np.float32(-0.17))]
5 11 mean -0.001 std 0.087 [(np.int64(407), np.float32(-1.41)), (np.int64(753), np.float32(-0.4)), (np.int64(465), np.float32(0.37)), (np.int64(668), np.float32(-0.32))]
5 5 mean -0.002 std 0.097 [(np.int64(407), np.float32(-1.5)), (np.int64(753), np.float32(-0.45)), (np.int64(465), np.float32(0.44)), (np.int64(668), np.float32(-0.32))]
11 0 mean 0.843 std 0.152 [(np.int64(115), np.float32(1.26)), (np.int64(67), np.float32(1.17)), (np.int64(691), np.float32(1.14)), (np.int64(611), np.float32(1.12))]
11 1 mean -0.019 std 0.073 [(np.int64(407), np.float32(1.09)), (np.int64(465), np.float32(-1.03)), (np.int64(699), np.float32(-0.5)), (np.int64(428), np.float32(-0.46))]
11 6 mean 1.063 std 0.135 [(np.int64(465), np.float32(1.36)), (np.int64(42), np.float32(1.32)), (np.int64(326), np.float32(1.31)), (np.int64(67), np.float32(1.3))]
11 7 mean -0.010 std 0.064 [(np.int64(407), np.float32(0.74)), (np.int64(465), np.float32(0.47)), (np.int64(428), np.float32(0.47)), (np.int64(42), np.float32(-0.41))]
11 11 mean -0.000 std 0.060 [(np.int64(407), np.float32(0.28)), (np.int64(465), np.float32(0.22)), (np.int64(94), np.float32(0.2)), (np.int64(189), np.float32(0.18))]
11 5 mean -0.002 std 0.064 [(np.int64(465), np.float32(0.34)), (np.int64(189), np.float32(0.23)), (np.int64(699), np.float32(0.2)), (np.int64(128), np.float32(-0.2))]
17 0 mean 0.870 std 0.187 [(np.int64(115), np.float32(1.23)), (np.int64(835), np.float32(1.22)), (np.int64(326), np.float32(1.22)), (np.int64(446), np.float32(1.21))]
17 1 mean -0.016 std 0.080 [(np.int64(407), np.float32(1.39)), (np.int64(762), np.float32(-0.88)), (np.int64(699), np.float32(-0.67)), (np.int64(465), np.float32(-0.59))]
17 6 mean 1.090 std 0.185 [(np.int64(636), np.float32(1.43)), (np.int64(662), np.float32(1.39)), (np.int64(832), np.float32(1.36)), (np.int64(10), np.float32(1.36))]
17 7 mean -0.006 std 0.104 [(np.int64(762), np.float32(1.08)), (np.int64(465), np.float32(1.02)), (np.int64(189), np.float32(0.88)), (np.int64(195), np.float32(-0.81))]
17 11 mean 0.001 std 0.052 [(np.int64(75), np.float32(0.18)), (np.int64(150), np.float32(-0.18)), (np.int64(575), np.float32(0.17)), (np.int64(605), np.float32(-0.17))]
17 5 mean 0.000 std 0.054 [(np.int64(407), np.float32(0.19)), (np.int64(929), np.float32(-0.19)), (np.int64(24), np.float32(-0.19)), (np.int64(180), np.float32(-0.18))]
22 0 mean 0.886 std 0.219 [(np.int64(739), np.float32(1.48)), (np.int64(679), np.float32(1.45)), (np.int64(858), np.float32(1.38)), (np.int64(296), np.float32(1.37))]
22 1 mean -0.014 std 0.064 [(np.int64(42), np.float32(-0.77)), (np.int64(762), np.float32(-0.67)), (np.int64(699), np.float32(-0.57)), (np.int64(407), np.float32(0.56))]
22 6 mean 0.963 std 0.099 [(np.int64(853), np.float32(1.5)), (np.int64(506), np.float32(1.29)), (np.int64(762), np.float32(1.24)), (np.int64(107), np.float32(1.2))]
22 7 mean -0.003 std 0.094 [(np.int64(762), np.float32(1.14)), (np.int64(407), np.float32(1.04)), (np.int64(189), np.float32(0.84)), (np.int64(853), np.float32(-0.81))]
22 11 mean 0.001 std 0.058 [(np.int64(407), np.float32(0.63)), (np.int64(762), np.float32(-0.36)), (np.int64(465), np.float32(-0.24)), (np.int64(965), np.float32(0.22))]
22 5 mean 0.001 std 0.063 [(np.int64(407), np.float32(-0.48)), (np.int64(428), np.float32(0.28)), (np.int64(501), np.float32(-0.22)), (np.int64(197), np.float32(-0.21))]
23 0 mean 0.815 std 0.155 [(np.int64(679), np.float32(1.87)), (np.int64(633), np.float32(1.56)), (np.int64(612), np.float32(1.54)), (np.int64(740), np.float32(1.54))]
23 1 mean -0.014 std 0.077 [(np.int64(42), np.float32(-0.84)), (np.int64(762), np.float32(-0.71)), (np.int64(699), np.float32(-0.67)), (np.int64(428), np.float32(-0.53))]
23 6 mean 0.844 std 0.087 [(np.int64(428), np.float32(1.31)), (np.int64(853), np.float32(1.3)), (np.int64(506), np.float32(1.27)), (np.int64(189), np.float32(1.22))]
23 7 mean -0.011 std 0.072 [(np.int64(407), np.float32(0.76)), (np.int64(920), np.float32(0.76)), (np.int64(42), np.float32(-0.61)), (np.int64(327), np.float32(0.38))]
23 11 mean 0.002 std 0.173 [(np.int64(407), np.float32(4.57)), (np.int64(75), np.float32(-0.51)), (np.int64(240), np.float32(0.48)), (np.int64(714), np.float32(0.48))]
23 5 mean 0.000 std 0.083 [(np.int64(407), np.float32(1.0)), (np.int64(240), np.float32(0.27)), (np.int64(965), np.float32(0.23)), (np.int64(501), np.float32(-0.23))]
```

</details>

### Turn 4 · model

```python
for l in [0,3,8,12,16,20,23]:
    b=l*12
    out=[]
    for i,name in [(2,'qkv'),(4,'proj'),(8,'fc1'),(10,'fc2')]:
        M=W['T%03d'%(b+i)]
        s=np.linalg.svd(M if i!=2 else M[2048:],compute_uv=False)
        out.append('%s std%.4f s0 %.2f med %.2f er %.0f'%(name,M.std(),s[0],np.median(s),(s.sum()**2/(s**2).sum())))
    print(l,' | '.join(out))
```

<details><summary>Sandbox output of code run 4 (1,145 characters)</summary>

```
0 qkv std0.0357 s0 8.05 med 0.52 er 464 | proj std0.0402 s0 15.77 med 0.44 er 353 | fc1 std0.0359 s0 32.02 med 0.72 er 378 | fc2 std0.0397 s0 33.55 med 0.92 er 416
3 qkv std0.0496 s0 5.29 med 1.24 er 666 | proj std0.0530 s0 5.91 med 1.25 er 665 | fc1 std0.0478 s0 21.89 med 1.60 er 602 | fc2 std0.0462 s0 13.20 med 1.59 er 637
8 qkv std0.0525 s0 5.73 med 0.99 er 590 | proj std0.0528 s0 5.13 med 1.01 er 604 | fc1 std0.0559 s0 17.61 med 2.67 er 778 | fc2 std0.0512 s0 9.78 med 2.54 er 815
12 qkv std0.0540 s0 5.45 med 1.10 er 623 | proj std0.0526 s0 5.08 med 1.12 er 652 | fc1 std0.0565 s0 17.52 med 2.98 er 845 | fc2 std0.0547 s0 11.45 med 2.97 er 874
16 qkv std0.0534 s0 5.38 med 1.12 er 641 | proj std0.0512 s0 4.76 med 1.14 er 670 | fc1 std0.0561 s0 18.47 med 2.96 er 848 | fc2 std0.0566 s0 11.99 med 3.04 er 864
20 qkv std0.0486 s0 5.21 med 1.11 er 633 | proj std0.0522 s0 5.44 med 1.19 er 674 | fc1 std0.0506 s0 20.33 med 2.67 er 842 | fc2 std0.0572 s0 13.17 med 2.92 er 828
23 qkv std0.0469 s0 8.89 med 1.37 er 628 | proj std0.0641 s0 6.59 med 1.44 er 663 | fc1 std0.0487 s0 19.22 med 2.63 er 851 | fc2 std0.0537 s0 15.19 med 2.32 er 697
```

</details>

### Turn 5 · model

**Observations:**
- **Tensor count and grouping.** There are 288 tensors, which split into 24 identical groups of 12:
  - LN weight and bias (1024)
  - fused QKV weight (3072×1024) and bias (3072)
  - attention output projection (1024×1024) and bias
  - LN weight and bias
  - fc1 (4096×1024) and bias
  - fc2 (1024×4096) and bias
- **Block layout.** The LayerNorm comes before attention and before the MLP, so the blocks are pre-norm. The QKV projection is fused and has a full 3072-dim bias, including a key bias. There is no layer-scale, no relative-position tables, and no separate q/v-bias tensors. This is exactly the timm/MAE `Block` layout (norm1, attn.qkv, attn.proj, norm2, mlp.fc1, mlp.fc2).
- **Ruled-out families.**
  - Not BERT: BERT uses separate Q, K and V.
  - Not OpenAI CLIP or OpenCLIP: their stored order would be in_proj, then out_proj, then ln_1.
  - Not BEiT, data2vec or DINOv2: those have layer-scale and/or separate q/v biases.
- **Weight magnitudes.** The weights are heavily trained. Entry std is about 0.05 against an init of about 0.02. Effective ranks are high (about 600–870), and spectra are smooth.
- **Massive-activation channel.** Channel 407 is an outlier throughout the residual stream.
  - In layer 0: fc2 bias = −4.03, proj bias = −5.38.
  - In layer 23: fc2 bias = +4.57.
  - It also appears in many LN biases (e.g. +1.39 in layer 17).
- **First-layer LayerNorm.** The first block's LN1 weight is tiny (mean 0.056, rising to 0.69 by layer 2). This suggests a large-scale patch-embedding input.
- **Last layers.** In the last 4–5 layers, the Q/K norms shrink (about 56 → 35) while the V and proj norms grow (about 54 → 66–70). Attention becomes flatter and more value-copy or token-wise near the output. There is no sign of the strong class-token specialisation or collapse that heavily supervised or contrastive final layers tend to show.

**Architecture:** A ViT-Large/16-style Vision Transformer encoder in timm/MAE layout: 24 pre-LN blocks, width 1024, 16 heads (inferred), MLP 4096 with GELU, fused QKV with bias, and no layer-scale. Roughly 300M parameters in the blocks.

**Reasoning:**
- The plain timm block layout with no layer-scale and no q/v-bias split matches the MAE ViT-L release, which uses timm `Block`, xavier init and weight decay 0.05. It also matches supervised (augreg) ViT-L and the I-JEPA and MoCo-v3 ViT-L models.
- The weight statistics cannot fully separate these. Weak signals point to MAE:
  - The late layers stay high-rank and generic.
  - Attention weakens and value paths strengthen near the top, consistent with an encoder whose outputs must keep per-patch detail for a pixel-reconstruction decoder.
  - There is no specialisation towards a pooled embedding.
- The ViT-L/16 with this exact layout is most commonly the MAE checkpoint. I-JEPA is mostly released as ViT-H, and the CLIP family is excluded by the storage order.
- Masked reconstruction is my best guess, but with low confidence.

pretraining: B
probabilities: A=0.2 B=0.42 C=0.13 D=0.25
data: natural images (ImageNet-1k style), as 16×16 patches.

## Final answer

**Observations:**
- **Tensor count and grouping.** There are 288 tensors, which split into 24 identical groups of 12:
  - LN weight and bias (1024)
  - fused QKV weight (3072×1024) and bias (3072)
  - attention output projection (1024×1024) and bias
  - LN weight and bias
  - fc1 (4096×1024) and bias
  - fc2 (1024×4096) and bias
- **Block layout.** The LayerNorm comes before attention and before the MLP, so the blocks are pre-norm. The QKV projection is fused and has a full 3072-dim bias, including a key bias. There is no layer-scale, no relative-position tables, and no separate q/v-bias tensors. This is exactly the timm/MAE `Block` layout (norm1, attn.qkv, attn.proj, norm2, mlp.fc1, mlp.fc2).
- **Ruled-out families.**
  - Not BERT: BERT uses separate Q, K and V.
  - Not OpenAI CLIP or OpenCLIP: their stored order would be in_proj, then out_proj, then ln_1.
  - Not BEiT, data2vec or DINOv2: those have layer-scale and/or separate q/v biases.
- **Weight magnitudes.** The weights are heavily trained. Entry std is about 0.05 against an init of about 0.02. Effective ranks are high (about 600–870), and spectra are smooth.
- **Massive-activation channel.** Channel 407 is an outlier throughout the residual stream.
  - In layer 0: fc2 bias = −4.03, proj bias = −5.38.
  - In layer 23: fc2 bias = +4.57.
  - It also appears in many LN biases (e.g. +1.39 in layer 17).
- **First-layer LayerNorm.** The first block's LN1 weight is tiny (mean 0.056, rising to 0.69 by layer 2). This suggests a large-scale patch-embedding input.
- **Last layers.** In the last 4–5 layers, the Q/K norms shrink (about 56 → 35) while the V and proj norms grow (about 54 → 66–70). Attention becomes flatter and more value-copy or token-wise near the output. There is no sign of the strong class-token specialisation or collapse that heavily supervised or contrastive final layers tend to show.

**Architecture:** A ViT-Large/16-style Vision Transformer encoder in timm/MAE layout: 24 pre-LN blocks, width 1024, 16 heads (inferred), MLP 4096 with GELU, fused QKV with bias, and no layer-scale. Roughly 300M parameters in the blocks.

**Reasoning:**
- The plain timm block layout with no layer-scale and no q/v-bias split matches the MAE ViT-L release, which uses timm `Block`, xavier init and weight decay 0.05. It also matches supervised (augreg) ViT-L and the I-JEPA and MoCo-v3 ViT-L models.
- The weight statistics cannot fully separate these. Weak signals point to MAE:
  - The late layers stay high-rank and generic.
  - Attention weakens and value paths strengthen near the top, consistent with an encoder whose outputs must keep per-patch detail for a pixel-reconstruction decoder.
  - There is no specialisation towards a pooled embedding.
- The ViT-L/16 with this exact layout is most commonly the MAE checkpoint. I-JEPA is mostly released as ViT-H, and the CLIP family is excluded by the storage order.
- Masked reconstruction is my best guess, but with low confidence.

pretraining: B
probabilities: A=0.2 B=0.42 C=0.13 D=0.25
data: natural images (ImageNet-1k style), as 16×16 patches.
