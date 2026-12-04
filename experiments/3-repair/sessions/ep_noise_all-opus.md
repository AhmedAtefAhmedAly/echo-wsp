# Repair · ep_noise_all · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoPrime |
| Fault case | ep_noise_all |
| Status | repaired |
| Code runs | 124 |

<details><summary>Task as given</summary>

You are given ONLY the float32 weights `W` of a trained echocardiography video encoder, EchoPrime (an MViTv2-S video transformer with multiscale pooling attention and relative positions, 16 blocks, 16 frames of 224x224). A bug was introduced into these weights. This bug hurt the model's ejection fraction prediction and aortic stenosis detection. Find the bug and fix it by editing the weights directly.

WHAT THE MODEL DOES:
It encodes an echocardiography clip into a 512-d embedding aligned with text reports (contrastive video-text
training). Clip embeddings are combined per study with view-dependent weights. Linear probes on the study
embedding predict ejection fraction and detect aortic stenosis.

EXACT MODEL ARCHITECTURE (the PyTorch module the weights belong to):
```
MViT(
  (conv_proj): Conv3d(3, 96, kernel_size=(3, 7, 7), stride=(2, 4, 4), padding=(1, 3, 3))
  (pos_encoding): PositionalEncoding()
  (blocks): ModuleList(
    (0): MultiscaleBlock(
      (norm1): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=96, out_features=288, bias=True)
        (project): Sequential(
          (0): Linear(in_features=96, out_features=96, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 8, 8), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 8, 8), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=96, out_features=384, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=384, out_features=96, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.0, mode=row)
    )
    (1): MultiscaleBlock(
      (pool_skip): Pool(
        (pool): MaxPool3d(kernel_size=[1, 3, 3], stride=[1, 2, 2], padding=[0, 1, 1], dilation=1, ceil_mode=False)
      )
      (norm1): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((192,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=96, out_features=576, bias=True)
        (project): Sequential(
          (0): Linear(in_features=192, out_features=192, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 4, 4), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 4, 4), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=192, out_features=768, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=768, out_features=192, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.013333333333333334, mode=row)
      (project): Linear(in_features=96, out_features=192, bias=True)
    )
    (2): MultiscaleBlock(
      (norm1): LayerNorm((192,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((192,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=192, out_features=576, bias=True)
        (project): Sequential(
          (0): Linear(in_features=192, out_features=192, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 4, 4), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 4, 4), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=192, out_features=768, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=768, out_features=192, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.02666666666666667, mode=row)
    )
    (3): MultiscaleBlock(
      (pool_skip): Pool(
        (pool): MaxPool3d(kernel_size=[1, 3, 3], stride=[1, 2, 2], padding=[0, 1, 1], dilation=1, ceil_mode=False)
      )
      (norm1): LayerNorm((192,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=192, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.04000000000000001, mode=row)
      (project): Linear(in_features=192, out_features=384, bias=True)
    )
    (4): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.05333333333333334, mode=row)
    )
    (5): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.06666666666666667, mode=row)
    )
    (6): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.08000000000000002, mode=row)
    )
    (7): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.09333333333333334, mode=row)
    )
    (8): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.10666666666666667, mode=row)
    )
    (9): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.12000000000000001, mode=row)
    )
    (10): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.13333333333333333, mode=row)
    )
    (11): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.14666666666666667, mode=row)
    )
    (12): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.16000000000000003, mode=row)
    )
    (13): MultiscaleBlock(
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=1152, bias=True)
        (project): Sequential(
          (0): Linear(in_features=384, out_features=384, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=384, out_features=1536, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=1536, out_features=384, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.17333333333333334, mode=row)
    )
    (14): MultiscaleBlock(
      (pool_skip): Pool(
        (pool): MaxPool3d(kernel_size=[1, 3, 3], stride=[1, 2, 2], padding=[0, 1, 1], dilation=1, ceil_mode=False)
      )
      (norm1): LayerNorm((384,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=384, out_features=2304, bias=True)
        (project): Sequential(
          (0): Linear(in_features=768, out_features=768, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=768, out_features=3072, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=3072, out_features=768, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.18666666666666668, mode=row)
      (project): Linear(in_features=384, out_features=768, bias=True)
    )
    (15): MultiscaleBlock(
      (norm1): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
      (norm2): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
      (attn): MultiscaleAttention(
        (qkv): Linear(in_features=768, out_features=2304, bias=True)
        (project): Sequential(
          (0): Linear(in_features=768, out_features=768, bias=True)
        )
        (pool_q): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_k): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
        (pool_v): Pool(
          (pool): Conv3d(96, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=96, bias=False)
          (norm_act): Sequential(
            (0): LayerNorm((96,), eps=1e-06, elementwise_affine=True)
          )
        )
      )
      (mlp): MLP(
        (0): Linear(in_features=768, out_features=3072, bias=True)
        (1): GELU(approximate='none')
        (2): Dropout(p=0.0, inplace=False)
        (3): Linear(in_features=3072, out_features=768, bias=True)
        (4): Dropout(p=0.0, inplace=False)
      )
      (stochastic_depth): StochasticDepth(p=0.2, mode=row)
    )
  )
  (norm): LayerNorm((768,), eps=1e-06, elementwise_affine=True)
  (head): Sequential(
    (0): Dropout(p=0.5, inplace=True)
    (1): Linear(in_features=768, out_features=512, bias=True)
  )
)
```

SUMMARY OF `W` (every tensor: name, shape, mean, std, min, max, L2 norm):
```
name                                     shape                     mean        std         min         max       norm
conv_proj.weight                         (96, 3, 3, 7, 7)     0.0007299    0.06926     -0.5645      0.4954      14.25
conv_proj.bias                           (96,)                -0.005322      1.081       -4.19       4.211      10.59
pos_encoding.class_token                 (96,)                 0.009032      0.131     -0.2575      0.3157      1.287
blocks.0.norm1.weight                    (96,)                   0.9562     0.5055     -0.3886       2.354       10.6
blocks.0.norm1.bias                      (96,)                   0.1023     0.4411      -0.972       1.238      4.436
blocks.0.norm2.weight                    (96,)                    1.387     0.5499     0.02097       2.828      14.62
blocks.0.norm2.bias                      (96,)                  0.02038      0.351     -0.6866       1.101      3.445
blocks.0.attn.rel_pos_h                  (111, 96)            0.0008197    0.06781     -0.5013      0.3789          7
blocks.0.attn.rel_pos_w                  (111, 96)            3.599e-06    0.06826     -0.6417      0.5482      7.046
blocks.0.attn.rel_pos_t                  (15, 96)            -0.0001449    0.04692     -0.2267      0.2082       1.78
blocks.0.attn.qkv.weight                 (288, 96)            6.147e-05    0.08903     -0.4367      0.5745       14.8
blocks.0.attn.qkv.bias                   (288,)                 0.00632     0.4169      -3.199       2.529      7.076
blocks.0.attn.project.0.weight           (96, 96)             0.0003783    0.09302      -0.414      0.5851       8.93
blocks.0.attn.project.0.bias             (96,)                 0.009619     0.8054      -2.702       2.405      7.892
blocks.0.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     -0.001228    0.08232     -0.4124       0.393      4.191
blocks.0.attn.pool_q.norm_act.0.weight   (96,)                    1.055     0.4995     -0.2459       2.398      11.44
blocks.0.attn.pool_q.norm_act.0.bias     (96,)                 -0.04277     0.2901      -1.409       1.284      2.873
blocks.0.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.003747    0.08084     -0.3317      0.3467       4.12
blocks.0.attn.pool_k.norm_act.0.weight   (96,)                    1.387      1.119       -1.13       5.385      17.47
blocks.0.attn.pool_k.norm_act.0.bias     (96,)               -0.0007476     0.4632      -1.017       1.441      4.538
blocks.0.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001471    0.09021     -0.3668      0.3914      4.594
blocks.0.attn.pool_v.norm_act.0.weight   (96,)                   0.9712     0.5146      -0.243       2.424      10.77
blocks.0.attn.pool_v.norm_act.0.bias     (96,)                  0.03983      0.213      -1.012       1.015      2.123
blocks.0.mlp.0.weight                    (384, 96)           -0.0005094    0.09479     -0.5061      0.4723       18.2
blocks.0.mlp.0.bias                      (384,)                   -0.46      0.321      -1.276      0.8143      10.99
blocks.0.mlp.3.weight                    (96, 384)           -0.0005129     0.1024     -0.6292      0.6475      19.66
blocks.0.mlp.3.bias                      (96,)                 -0.06285     0.8156      -1.897       1.611      8.015
blocks.1.norm1.weight                    (96,)                    1.701     0.5863     -0.1571       2.806      17.62
blocks.1.norm1.bias                      (96,)                 -0.01869     0.9168      -2.092       2.135      8.984
blocks.1.norm2.weight                    (192,)                  0.8904      0.247     0.02427       1.549       12.8
blocks.1.norm2.bias                      (192,)                   0.121     0.2862     -0.7349       1.353      4.306
blocks.1.attn.rel_pos_h                  (55, 96)             0.0002616    0.08416     -0.4083      0.3743      6.115
blocks.1.attn.rel_pos_w                  (55, 96)              0.001177    0.07551     -0.3884      0.3382      5.488
blocks.1.attn.rel_pos_t                  (15, 96)              0.007533     0.1065     -0.6409      0.6604      4.052
blocks.1.attn.qkv.weight                 (576, 96)           -0.0002376    0.08897     -0.4405      0.5893      20.92
blocks.1.attn.qkv.bias                   (576,)                -0.01056     0.5567       -2.41       3.384      13.36
blocks.1.attn.project.0.weight           (192, 192)          -0.0002488    0.08246      -1.374       1.015      15.83
blocks.1.attn.project.0.bias             (192,)                 0.02519     0.2736      -2.081      0.6636      3.807
blocks.1.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0005628     0.0811     -0.3179      0.3101      4.129
blocks.1.attn.pool_q.norm_act.0.weight   (96,)                   0.3712     0.2642     -0.1256      0.8633      4.465
blocks.1.attn.pool_q.norm_act.0.bias     (96,)                 -0.03715     0.2162     -0.6193      0.8777      2.149
blocks.1.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      -0.00419    0.07701      -0.406      0.2812      3.927
blocks.1.attn.pool_k.norm_act.0.weight   (96,)                     2.09      1.373     -0.5913       5.831       24.5
blocks.1.attn.pool_k.norm_act.0.bias     (96,)                  -0.4185      2.288      -7.093       5.962      22.79
blocks.1.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.002228    0.08813     -0.2956      0.3013      4.488
blocks.1.attn.pool_v.norm_act.0.weight   (96,)                    0.402     0.3768     -0.2376       1.422      5.398
blocks.1.attn.pool_v.norm_act.0.bias     (96,)                  0.02952     0.1697     -0.5279      0.6914      1.687
blocks.1.mlp.0.weight                    (768, 192)            -0.01916    0.09009     -0.7247      0.5903      35.37
blocks.1.mlp.0.bias                      (768,)                 -0.8029      0.364      -1.971      0.1336      24.43
blocks.1.mlp.3.weight                    (192, 768)           0.0001843    0.08479     -0.7486       1.131      32.56
blocks.1.mlp.3.bias                      (192,)                0.006029     0.4664      -4.693       1.755      6.463
blocks.1.project.weight                  (192, 96)           -0.0003978     0.0836     -0.5334      0.5287      11.35
blocks.1.project.bias                    (192,)                0.004807     0.3741      -3.055      0.9366      5.184
blocks.2.norm1.weight                    (192,)                  0.9689     0.3485      0.1488       2.276      14.27
blocks.2.norm1.bias                      (192,)                 0.03889     0.3623     -0.9316       1.753      5.048
blocks.2.norm2.weight                    (192,)                  0.8344     0.2535      0.1907       1.421      12.08
blocks.2.norm2.bias                      (192,)                 0.06133     0.2689     -0.5015       1.413      3.822
blocks.2.attn.rel_pos_h                  (55, 96)             -0.005371    0.09442     -0.4999      0.4313      6.872
blocks.2.attn.rel_pos_w                  (55, 96)             -0.004959    0.08727     -0.3718       0.396      6.352
blocks.2.attn.rel_pos_t                  (15, 96)             -0.006257    0.08026     -0.3464      0.3464      3.055
blocks.2.attn.qkv.weight                 (576, 192)          -3.532e-05    0.08556     -0.6316      0.5996      28.45
blocks.2.attn.qkv.bias                   (576,)                -0.00414      0.605      -5.326       3.399      14.52
blocks.2.attn.project.0.weight           (192, 192)           0.0002192    0.08464     -0.9739       1.344      16.25
blocks.2.attn.project.0.bias             (192,)                 0.01087     0.3958      -3.049       1.355      5.487
blocks.2.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001757    0.07785     -0.4011      0.3985      3.964
blocks.2.attn.pool_q.norm_act.0.weight   (96,)                    0.775     0.3886    -0.05102       1.838      8.495
blocks.2.attn.pool_q.norm_act.0.bias     (96,)                  0.04598     0.2279     -0.9233       1.355      2.278
blocks.2.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003799    0.08443     -0.2724      0.3064      4.303
blocks.2.attn.pool_k.norm_act.0.weight   (96,)                    1.209       1.02     -0.7027       3.472       15.5
blocks.2.attn.pool_k.norm_act.0.bias     (96,)                  0.03707     0.5156      -1.594       1.358      5.065
blocks.2.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.002248    0.07875     -0.2883        0.25      4.011
blocks.2.attn.pool_v.norm_act.0.weight   (96,)                   0.5377     0.3925     -0.3518       1.657      6.522
blocks.2.attn.pool_v.norm_act.0.bias     (96,)                 -0.01376       0.18     -0.8253      0.5246      1.769
blocks.2.mlp.0.weight                    (768, 192)            -0.00108    0.05098     -0.5899      0.9751      19.58
blocks.2.mlp.0.bias                      (768,)                 -0.2019     0.3599       -2.12      0.4468      11.44
blocks.2.mlp.3.weight                    (192, 768)           8.019e-05    0.05674      -1.453       1.502      21.79
blocks.2.mlp.3.bias                      (192,)                 0.01412     0.5689      -6.315       1.034      7.886
blocks.3.norm1.weight                    (192,)                   1.269     0.3538       0.212       2.666      18.26
blocks.3.norm1.bias                      (192,)               -0.005465     0.4329      -1.691       1.602          6
blocks.3.norm2.weight                    (384,)                  0.5636     0.2314     -0.1678       1.135      11.94
blocks.3.norm2.bias                      (384,)                  0.1102     0.1429     -0.7226      0.5519      3.537
blocks.3.attn.rel_pos_h                  (27, 96)             -0.003376     0.1706     -0.5457      0.6202      8.687
blocks.3.attn.rel_pos_w                  (27, 96)              -0.01149     0.1454     -0.7124      0.7646      7.426
blocks.3.attn.rel_pos_t                  (15, 96)             -0.001349     0.1279      -0.778        1.18      4.855
blocks.3.attn.qkv.weight                 (1152, 192)          6.697e-05     0.0861     -0.6752      0.6363      40.49
blocks.3.attn.qkv.bias                   (1152,)                0.01421     0.5073       -2.31        3.69      17.22
blocks.3.attn.project.0.weight           (384, 384)           6.313e-05    0.07705     -0.6062      0.5129      29.59
blocks.3.attn.project.0.bias             (384,)                0.001253     0.2271     -0.7223       1.912      4.451
blocks.3.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0008521    0.08204     -0.3089      0.3069      4.177
blocks.3.attn.pool_q.norm_act.0.weight   (96,)                   0.2934     0.1801    -0.09985      0.6535      3.373
blocks.3.attn.pool_q.norm_act.0.bias     (96,)                -0.005739       0.18     -0.3634       1.136      1.765
blocks.3.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004291    0.07382     -0.3872      0.3873      3.765
blocks.3.attn.pool_k.norm_act.0.weight   (96,)                    3.489       1.46     -0.4413       7.344      37.06
blocks.3.attn.pool_k.norm_act.0.bias     (96,)                   0.2314      2.858      -7.753       8.738      28.09
blocks.3.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.002531    0.07785     -0.3946       0.308      3.966
blocks.3.attn.pool_v.norm_act.0.weight   (96,)                   0.9676     0.3774    -0.03898       1.818      10.18
blocks.3.attn.pool_v.norm_act.0.bias     (96,)                  0.02801     0.1664     -0.7935      0.7505      1.654
blocks.3.mlp.0.weight                    (1536, 384)           -0.01269    0.08824     -0.6734      0.6513      68.46
blocks.3.mlp.0.bias                      (1536,)                 -0.898     0.4882      -2.526      0.1445      40.06
blocks.3.mlp.3.weight                    (384, 1536)          8.002e-05    0.07877      -0.628       1.065       60.5
blocks.3.mlp.3.bias                      (384,)                0.007082     0.3462     -0.8125       3.546      6.786
blocks.3.project.weight                  (384, 192)          -0.0007933    0.07657     -0.5199      0.6921      20.79
blocks.3.project.bias                    (384,)                -0.01441     0.3677      -1.311       3.193      7.211
blocks.4.norm1.weight                    (384,)                   1.051     0.3702     -0.1245       3.314      21.83
blocks.4.norm1.bias                      (384,)                 0.04135     0.2638      -1.914      0.8238      5.232
blocks.4.norm2.weight                    (384,)                  0.6463     0.1896     -0.1371       1.252       13.2
blocks.4.norm2.bias                      (384,)                 0.09242     0.1727     -0.8437      0.7419      3.838
blocks.4.attn.rel_pos_h                  (27, 96)              0.002356     0.1181     -0.5752      0.6418      6.013
blocks.4.attn.rel_pos_w                  (27, 96)             -0.003485      0.114     -0.6408      0.5847      5.806
blocks.4.attn.rel_pos_t                  (15, 96)               0.01236     0.1218     -0.8993      0.8255      4.646
blocks.4.attn.qkv.weight                 (1152, 384)         -9.896e-05    0.08419     -0.8179       0.735      55.99
blocks.4.attn.qkv.bias                   (1152,)              -0.007755     0.6172      -3.503       4.205      20.95
blocks.4.attn.project.0.weight           (384, 384)           3.346e-06    0.07918     -0.5703       0.645      30.41
blocks.4.attn.project.0.bias             (384,)               -0.006794     0.2009     -0.5316       2.113      3.939
blocks.4.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001847    0.07649      -0.528      0.5431      3.896
blocks.4.attn.pool_q.norm_act.0.weight   (96,)                   0.4419     0.2256    -0.01011       1.057      4.862
blocks.4.attn.pool_q.norm_act.0.bias     (96,)                 -0.04641     0.1823      -1.013       0.827      1.843
blocks.4.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004181    0.07505     -0.3306      0.4509      3.827
blocks.4.attn.pool_k.norm_act.0.weight   (96,)                    2.916      1.455      -1.078       5.669      31.93
blocks.4.attn.pool_k.norm_act.0.bias     (96,)                  -0.1503      1.051      -4.516       4.229       10.4
blocks.4.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0009395    0.07948     -0.4102      0.3189      4.047
blocks.4.attn.pool_v.norm_act.0.weight   (96,)                   0.6406     0.3209     -0.0767       1.376       7.02
blocks.4.attn.pool_v.norm_act.0.bias     (96,)                  0.01777     0.1529     -0.7203      0.7543      1.508
blocks.4.mlp.0.weight                    (1536, 384)          -0.009498    0.08978     -0.6371      0.5946      69.33
blocks.4.mlp.0.bias                      (1536,)                -0.7617     0.2525      -2.138     -0.1574      31.45
blocks.4.mlp.3.weight                    (384, 1536)         -3.968e-07    0.08291      -1.181        1.51      63.67
blocks.4.mlp.3.bias                      (384,)                0.006369     0.2873     -0.6389       3.857      5.632
blocks.5.norm1.weight                    (384,)                   1.096     0.2916     0.06829       3.354      22.22
blocks.5.norm1.bias                      (384,)                  0.0381     0.2544      -1.734      0.7876       5.04
blocks.5.norm2.weight                    (384,)                  0.6858     0.1785    -0.06921       1.277      13.89
blocks.5.norm2.bias                      (384,)                 0.08195     0.1875     -0.7027      0.8212       4.01
blocks.5.attn.rel_pos_h                  (27, 96)               0.01773     0.1687     -0.7939      0.8077      8.635
blocks.5.attn.rel_pos_w                  (27, 96)             -0.001548     0.1389     -0.7474      0.8048      7.073
blocks.5.attn.rel_pos_t                  (15, 96)             -0.009989     0.1383      -1.091       0.789      5.262
blocks.5.attn.qkv.weight                 (1152, 384)          9.636e-05    0.08404     -0.5222      0.6288       55.9
blocks.5.attn.qkv.bias                   (1152,)                0.01151     0.4947      -2.569       3.703       16.8
blocks.5.attn.project.0.weight           (384, 384)           -5.82e-05     0.0787     -0.5935      0.5668      30.22
blocks.5.attn.project.0.bias             (384,)              -0.0002225     0.1606     -0.6153       1.676      3.147
blocks.5.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001261     0.0738     -0.5127      0.5013      3.758
blocks.5.attn.pool_q.norm_act.0.weight   (96,)                   0.3894     0.2062     -0.2059      0.8445      4.318
blocks.5.attn.pool_q.norm_act.0.bias     (96,)                 -0.00191     0.1702     -0.6929      0.4512      1.668
blocks.5.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)    -0.0003391    0.07074     -0.5193      0.5037      3.602
blocks.5.attn.pool_k.norm_act.0.weight   (96,)                    2.729      1.256    -0.07205       6.049      29.43
blocks.5.attn.pool_k.norm_act.0.bias     (96,)                 -0.07566     0.8418      -2.491       3.614      8.282
blocks.5.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0007728    0.07738     -0.4071      0.4543       3.94
blocks.5.attn.pool_v.norm_act.0.weight   (96,)                   0.9568     0.3758     -0.1977       1.963      10.07
blocks.5.attn.pool_v.norm_act.0.bias     (96,)                 -0.03295     0.1511     -0.4519       0.674      1.515
blocks.5.mlp.0.weight                    (1536, 384)          -0.006956    0.09072     -0.5408      0.5454      69.88
blocks.5.mlp.0.bias                      (1536,)                -0.7043     0.2029      -1.485      0.1361      28.73
blocks.5.mlp.3.weight                    (384, 1536)         -8.357e-05    0.08851      -2.038       2.562      67.98
blocks.5.mlp.3.bias                      (384,)                0.008319     0.2617     -0.4844       3.564       5.13
blocks.6.norm1.weight                    (384,)                   1.135     0.3252     0.04039       2.231      23.13
blocks.6.norm1.bias                      (384,)                 0.03522     0.2077      -1.445      0.8298      4.128
blocks.6.norm2.weight                    (384,)                  0.7365     0.1766    -0.08564       1.131      14.84
blocks.6.norm2.bias                      (384,)                 0.07449     0.2021     -0.8228      0.7558       4.22
blocks.6.attn.rel_pos_h                  (27, 96)             -0.002611     0.1532     -0.8301      0.7012      7.802
blocks.6.attn.rel_pos_w                  (27, 96)             -0.001254     0.1513     -0.7308       0.706      7.702
blocks.6.attn.rel_pos_t                  (15, 96)             -0.006763     0.1157     -0.9549      0.8183        4.4
blocks.6.attn.qkv.weight                 (1152, 384)         -6.559e-05    0.08558       -0.89      0.5684      56.92
blocks.6.attn.qkv.bias                   (1152,)               0.005799     0.5517      -3.025       3.556      18.73
blocks.6.attn.project.0.weight           (384, 384)           4.382e-06    0.08038      -0.684      0.8361      30.87
blocks.6.attn.project.0.bias             (384,)               -0.004166      0.188     -0.4873       1.139      3.685
blocks.6.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001846    0.07423     -0.4723      0.6322       3.78
blocks.6.attn.pool_q.norm_act.0.weight   (96,)                   0.4664      0.247    -0.08971       1.389      5.171
blocks.6.attn.pool_q.norm_act.0.bias     (96,)                 -0.01184     0.1001     -0.5371      0.4198     0.9875
blocks.6.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.002357    0.07606     -0.3942      0.3684      3.874
blocks.6.attn.pool_k.norm_act.0.weight   (96,)                     2.93      1.398     0.06926       6.047      31.81
blocks.6.attn.pool_k.norm_act.0.bias     (96,)                  -0.1178     0.9103      -3.443       2.945      8.993
blocks.6.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001036    0.08006     -0.3747      0.4125      4.076
blocks.6.attn.pool_v.norm_act.0.weight   (96,)                   0.8436     0.3553     -0.2318        1.65      8.969
blocks.6.attn.pool_v.norm_act.0.bias     (96,)                -0.002804     0.1193     -0.5097      0.4986      1.169
blocks.6.mlp.0.weight                    (1536, 384)          -0.005586    0.09087     -0.6444       0.663      69.92
blocks.6.mlp.0.bias                      (1536,)                -0.6903     0.2064      -1.589        0.13      28.24
blocks.6.mlp.3.weight                    (384, 1536)         -3.262e-05    0.09359      -1.691       2.989      71.87
blocks.6.mlp.3.bias                      (384,)                0.001468     0.2829     -0.5471       4.005      5.543
blocks.7.norm1.weight                    (384,)                   1.117     0.3561     0.04471        2.48      22.98
blocks.7.norm1.bias                      (384,)                  0.0357     0.1807      -1.003       0.814      3.609
blocks.7.norm2.weight                    (384,)                  0.7853     0.1732    -0.06998       1.323      15.76
blocks.7.norm2.bias                      (384,)                  0.0587     0.2255      -1.306      0.7303      4.566
blocks.7.attn.rel_pos_h                  (27, 96)             -0.007475     0.1518     -0.7076      0.6799      7.738
blocks.7.attn.rel_pos_w                  (27, 96)              -0.01249     0.1601     -0.8867       0.751      8.175
blocks.7.attn.rel_pos_t                  (15, 96)              -0.01484     0.1443      -1.048      0.8571      5.503
blocks.7.attn.qkv.weight                 (1152, 384)          7.541e-05    0.08609     -0.4944      0.7006      57.26
blocks.7.attn.qkv.bias                   (1152,)              -0.003872     0.6081      -2.244       4.854      20.64
blocks.7.attn.project.0.weight           (384, 384)          -7.116e-05    0.08004     -0.5762       0.488      30.74
blocks.7.attn.project.0.bias             (384,)                0.004432      0.176     -0.4394       1.085       3.45
blocks.7.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.003046    0.07273     -0.3894       0.661      3.706
blocks.7.attn.pool_q.norm_act.0.weight   (96,)                   0.5029     0.2671     -0.1017       1.357      5.579
blocks.7.attn.pool_q.norm_act.0.bias     (96,)                  0.03876     0.1243     -0.4443       0.323      1.276
blocks.7.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)       0.00304    0.07571     -0.3944      0.4443      3.857
blocks.7.attn.pool_k.norm_act.0.weight   (96,)                      2.6      1.212      0.1589       7.198       28.1
blocks.7.attn.pool_k.norm_act.0.bias     (96,)                  -0.1027     0.5072      -1.277       1.741      5.071
blocks.7.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001293    0.07764     -0.4458      0.3589      3.953
blocks.7.attn.pool_v.norm_act.0.weight   (96,)                    1.017     0.4419    -0.06011       1.913      10.86
blocks.7.attn.pool_v.norm_act.0.bias     (96,)                 -0.01292     0.1118     -0.3206      0.3664      1.102
blocks.7.mlp.0.weight                    (1536, 384)          -0.003947    0.09095     -0.8143       0.574      69.91
blocks.7.mlp.0.bias                      (1536,)                -0.6774     0.2046      -1.528      0.2654      27.73
blocks.7.mlp.3.weight                    (384, 1536)         -9.721e-05    0.09808      -1.459       2.879      75.33
blocks.7.mlp.3.bias                      (384,)                0.006737     0.2984     -0.5893       4.437      5.849
blocks.8.norm1.weight                    (384,)                   1.165     0.3183     0.09307       2.365      23.66
blocks.8.norm1.bias                      (384,)                 0.03764     0.1887      -1.259      0.8269       3.77
blocks.8.norm2.weight                    (384,)                  0.8772     0.2062    -0.09354         1.6      17.66
blocks.8.norm2.bias                      (384,)                 0.05356     0.2474      -1.066      0.7833       4.96
blocks.8.attn.rel_pos_h                  (27, 96)              -0.01592     0.1476     -0.5572      0.5364      7.558
blocks.8.attn.rel_pos_w                  (27, 96)             -0.006599     0.1433     -0.6569      0.6855      7.301
blocks.8.attn.rel_pos_t                  (15, 96)              0.004093     0.1114     -0.5587      0.8245      4.229
blocks.8.attn.qkv.weight                 (1152, 384)         -8.884e-05    0.08618     -0.5382      0.5759      57.32
blocks.8.attn.qkv.bias                   (1152,)               -0.01466     0.5159      -2.779       3.504      17.52
blocks.8.attn.project.0.weight           (384, 384)          -8.566e-06    0.07992     -0.8182      0.6956      30.69
blocks.8.attn.project.0.bias             (384,)                0.005585     0.2147     -0.5682       1.455      4.208
blocks.8.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     -0.001188    0.06995     -0.3646      0.6393      3.562
blocks.8.attn.pool_q.norm_act.0.weight   (96,)                   0.4547     0.2435    -0.04204       1.396      5.054
blocks.8.attn.pool_q.norm_act.0.bias     (96,)                  0.02749     0.1276     -0.4893      0.5052      1.279
blocks.8.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     0.0002182    0.07482     -0.3784      0.3056      3.809
blocks.8.attn.pool_k.norm_act.0.weight   (96,)                    2.736      1.137      0.2423       6.685      29.03
blocks.8.attn.pool_k.norm_act.0.bias     (96,)                  0.03377     0.5283      -1.557       1.833      5.187
blocks.8.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.000214    0.07904      -0.336      0.5259      4.024
blocks.8.attn.pool_v.norm_act.0.weight   (96,)                    1.166     0.3241     0.07729       1.774      11.85
blocks.8.attn.pool_v.norm_act.0.bias     (96,)                -0.006565     0.1063     -0.3849       0.309      1.043
blocks.8.mlp.0.weight                    (1536, 384)          -0.002611    0.09075     -0.9738      0.7889      69.72
blocks.8.mlp.0.bias                      (1536,)                -0.6528     0.2041      -1.376      0.5377      26.81
blocks.8.mlp.3.weight                    (384, 1536)         -0.0001211     0.1022      -1.458       2.876      78.47
blocks.8.mlp.3.bias                      (384,)                 0.01338     0.2854     -0.5746       4.203      5.599
blocks.9.norm1.weight                    (384,)                   1.184     0.2951    -0.07513       1.989      23.92
blocks.9.norm1.bias                      (384,)                 0.03393     0.1995      -1.986      0.6836      3.966
blocks.9.norm2.weight                    (384,)                  0.9533       0.23     -0.3471       1.716      19.22
blocks.9.norm2.bias                      (384,)                 0.07048     0.2474     -0.6636      0.7493      5.041
blocks.9.attn.rel_pos_h                  (27, 96)              0.003492     0.1277     -0.4258      0.5867      6.503
blocks.9.attn.rel_pos_w                  (27, 96)             -0.002346     0.1269      -0.802      0.7965       6.46
blocks.9.attn.rel_pos_t                  (15, 96)              -0.01472     0.1191     -0.6212      0.6186      4.554
blocks.9.attn.qkv.weight                 (1152, 384)          3.607e-05    0.08552     -0.7002       0.635      56.88
blocks.9.attn.qkv.bias                   (1152,)               0.001681        0.4      -2.292       2.938      13.58
blocks.9.attn.project.0.weight           (384, 384)          -7.318e-05    0.08102     -0.7403       1.265      31.11
blocks.9.attn.project.0.bias             (384,)                0.005655      0.209     -0.7024       1.042      4.098
blocks.9.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     -0.000742    0.06827      -0.499      0.4639      3.476
blocks.9.attn.pool_q.norm_act.0.weight   (96,)                   0.4324     0.2249    -0.02937       1.174      4.776
blocks.9.attn.pool_q.norm_act.0.bias     (96,)                  0.03646     0.1056     -0.3501      0.5363      1.094
blocks.9.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003924    0.06806     -0.3446      0.4369      3.471
blocks.9.attn.pool_k.norm_act.0.weight   (96,)                    2.239      1.117     0.06765       5.138      24.52
blocks.9.attn.pool_k.norm_act.0.bias     (96,)                  0.01408     0.3605     -0.6799       1.965      3.535
blocks.9.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.005114    0.07739     -0.2737      0.6618      3.949
blocks.9.attn.pool_v.norm_act.0.weight   (96,)                    1.275     0.3783      0.3348       2.108      13.03
blocks.9.attn.pool_v.norm_act.0.bias     (96,)                  0.03716     0.1156      -0.477      0.5258       1.19
blocks.9.mlp.0.weight                    (1536, 384)          -0.002167    0.08996      -0.847       0.742      69.11
blocks.9.mlp.0.bias                      (1536,)                  -0.65     0.1961      -1.484      0.8814      26.61
blocks.9.mlp.3.weight                    (384, 1536)         -7.848e-05     0.1058      -2.214       2.778      81.27
blocks.9.mlp.3.bias                      (384,)                0.007947     0.2891     -0.5204       4.203      5.668
blocks.10.norm1.weight                   (384,)                    1.22     0.2817    -0.07245       1.915      24.53
blocks.10.norm1.bias                     (384,)                  0.0465     0.1856      -1.709      0.6544      3.749
blocks.10.norm2.weight                   (384,)                   1.146     0.2933     -0.2978       2.211      23.19
blocks.10.norm2.bias                     (384,)                 0.07249     0.3512      -1.528       1.064      7.028
blocks.10.attn.rel_pos_h                 (27, 96)              -0.00183     0.1418     -0.7627      0.5899       7.22
blocks.10.attn.rel_pos_w                 (27, 96)             -0.001184     0.1291     -0.6995      0.7131      6.571
blocks.10.attn.rel_pos_t                 (15, 96)             -0.002545     0.1037     -0.7425      0.4961      3.936
blocks.10.attn.qkv.weight                (1152, 384)          4.398e-05    0.08536     -0.5991      0.5462      56.77
blocks.10.attn.qkv.bias                  (1152,)               -0.00502     0.3542      -2.079       3.138      12.02
blocks.10.attn.project.0.weight          (384, 384)          -0.0001012    0.08182     -0.9282      0.6604      31.42
blocks.10.attn.project.0.bias            (384,)                0.004538     0.1824     -0.5409       1.359      3.576
blocks.10.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.002611    0.06807     -0.4824      0.4301      3.468
blocks.10.attn.pool_q.norm_act.0.weight  (96,)                   0.4372     0.2613     -0.0169        1.36       4.99
blocks.10.attn.pool_q.norm_act.0.bias    (96,)                  0.01885     0.1151     -0.4095      0.4591      1.143
blocks.10.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)       0.00394    0.07517     -0.3188      0.2996      3.832
blocks.10.attn.pool_k.norm_act.0.weight  (96,)                    2.224     0.9944      0.1563       5.354      23.87
blocks.10.attn.pool_k.norm_act.0.bias    (96,)                 -0.02756     0.3609      -1.027       1.469      3.546
blocks.10.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0002847    0.08177     -0.3669      0.4163      4.163
blocks.10.attn.pool_v.norm_act.0.weight  (96,)                    1.387     0.3062     0.02642       2.004      13.92
blocks.10.attn.pool_v.norm_act.0.bias    (96,)                 -0.05863     0.1298     -0.4818      0.7126      1.396
blocks.10.mlp.0.weight                   (1536, 384)          -0.001793    0.08927     -0.8107      0.6998      68.57
blocks.10.mlp.0.bias                     (1536,)                -0.6467     0.2281      -1.356       1.366      26.88
blocks.10.mlp.3.weight                   (384, 1536)         -0.0001889     0.1116      -1.257       2.482      85.71
blocks.10.mlp.3.bias                     (384,)                0.005079     0.3657     -0.6565       5.569      7.167
blocks.11.norm1.weight                   (384,)                   1.207     0.2935     -0.1378       1.973      24.33
blocks.11.norm1.bias                     (384,)                 0.04211     0.2119      -2.188      0.8275      4.234
blocks.11.norm2.weight                   (384,)                   1.174     0.2915    -0.09594       2.387      23.71
blocks.11.norm2.bias                     (384,)                 0.06851     0.3324      -1.142       1.066      6.651
blocks.11.attn.rel_pos_h                 (27, 96)              0.003123    0.09529     -0.5903      0.5075      4.854
blocks.11.attn.rel_pos_w                 (27, 96)               0.01326      0.119     -0.5537      0.5928      6.097
blocks.11.attn.rel_pos_t                 (15, 96)               0.00281    0.08996     -0.5355      0.3731      3.416
blocks.11.attn.qkv.weight                (1152, 384)          3.915e-05    0.08551     -0.8104      0.8184      56.87
blocks.11.attn.qkv.bias                  (1152,)              -0.006803     0.3437      -2.853       2.282      11.67
blocks.11.attn.project.0.weight          (384, 384)           0.0001391    0.08221       -1.25      0.9345      31.57
blocks.11.attn.project.0.bias            (384,)               0.0002806     0.1939     -0.4319       1.856      3.799
blocks.11.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     0.0001471     0.0718     -0.5224      0.6522      3.655
blocks.11.attn.pool_q.norm_act.0.weight  (96,)                   0.5788     0.2907     -0.2853       1.426      6.346
blocks.11.attn.pool_q.norm_act.0.bias    (96,)                -0.004279     0.1094     -0.4285      0.5102      1.073
blocks.11.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      -0.00101    0.06888     -0.3395      0.3297      3.507
blocks.11.attn.pool_k.norm_act.0.weight  (96,)                    1.569     0.9011    -0.01863       4.419      17.73
blocks.11.attn.pool_k.norm_act.0.bias    (96,)                  -0.1273       0.38      -1.028      0.8381      3.927
blocks.11.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     -0.006131    0.07912     -0.4899      0.2726       4.04
blocks.11.attn.pool_v.norm_act.0.weight  (96,)                    1.341     0.3363      0.1783       1.966      13.55
blocks.11.attn.pool_v.norm_act.0.bias    (96,)                  0.03796    0.08641     -0.3444      0.3786     0.9247
blocks.11.mlp.0.weight                   (1536, 384)          -0.001421    0.08965       -0.54      0.5933      68.86
blocks.11.mlp.0.bias                     (1536,)                -0.6756     0.2445      -1.395       1.241      28.16
blocks.11.mlp.3.weight                   (384, 1536)          -0.000128     0.1137      -1.499       2.537      87.33
blocks.11.mlp.3.bias                     (384,)                0.004445     0.4078      -0.787       5.898      7.992
blocks.12.norm1.weight                   (384,)                   1.211     0.2751     0.09416       1.786      24.33
blocks.12.norm1.bias                     (384,)                 0.04792     0.2128      -2.256      0.6181      4.274
blocks.12.norm2.weight                   (384,)                   1.181     0.2812     -0.1779       2.122      23.78
blocks.12.norm2.bias                     (384,)                 0.06737     0.3089     -0.9326      0.8827      6.195
blocks.12.attn.rel_pos_h                 (27, 96)              0.002162    0.09996     -0.3719      0.4836      5.091
blocks.12.attn.rel_pos_w                 (27, 96)             -0.001967    0.09555     -0.4245      0.4471      4.865
blocks.12.attn.rel_pos_t                 (15, 96)              -0.01245    0.09673     -0.4458       0.324      3.701
blocks.12.attn.qkv.weight                (1152, 384)          0.0001855    0.08563     -0.8849      0.8235      56.95
blocks.12.attn.qkv.bias                  (1152,)                0.02574     0.3247      -1.328       2.772      11.06
blocks.12.attn.project.0.weight          (384, 384)           0.0001177     0.0858      -1.168       1.032      32.95
blocks.12.attn.project.0.bias            (384,)                0.001398     0.1985     -0.5003       1.945       3.89
blocks.12.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.002578    0.07833      -0.846      0.3546       3.99
blocks.12.attn.pool_q.norm_act.0.weight  (96,)                   0.6113     0.2883    0.002582       2.039      6.622
blocks.12.attn.pool_q.norm_act.0.bias    (96,)                 -0.02032    0.06228     -0.1501      0.1826     0.6419
blocks.12.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001799    0.07571     -0.2444      0.4249      3.855
blocks.12.attn.pool_k.norm_act.0.weight  (96,)                    1.194     0.4684      0.2334       3.895      12.57
blocks.12.attn.pool_k.norm_act.0.bias    (96,)                 -0.02284     0.3522     -0.8306      0.9677      3.458
blocks.12.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)      0.001236    0.08059     -0.2426      0.5254      4.104
blocks.12.attn.pool_v.norm_act.0.weight  (96,)                    2.013     0.3636      0.2539       2.718      20.04
blocks.12.attn.pool_v.norm_act.0.bias    (96,)                   0.1381     0.1531      -1.156      0.3258       2.02
blocks.12.mlp.0.weight                   (1536, 384)           -0.00158    0.09128     -0.7152      0.6492      70.11
blocks.12.mlp.0.bias                     (1536,)                -0.6775     0.2276      -1.476       1.345      28.01
blocks.12.mlp.3.weight                   (384, 1536)         -0.0002815     0.1142      -2.096       2.792      87.73
blocks.12.mlp.3.bias                     (384,)                 0.01346     0.4384     -0.7376        6.51      8.596
blocks.13.norm1.weight                   (384,)                   1.228     0.2477       0.213       1.787      24.55
blocks.13.norm1.bias                     (384,)                 0.04414     0.2531      -2.501      0.7293      5.034
blocks.13.norm2.weight                   (384,)                   1.172     0.2706     -0.4039       1.914      23.58
blocks.13.norm2.bias                     (384,)                 0.06761     0.3092      -1.389      0.9693      6.202
blocks.13.attn.rel_pos_h                 (27, 96)             -0.005574    0.09586     -0.3857      0.3809      4.888
blocks.13.attn.rel_pos_w                 (27, 96)             -0.001443     0.0934     -0.3826      0.4085      4.756
blocks.13.attn.rel_pos_t                 (15, 96)             -0.001694    0.09274     -0.2915      0.4574       3.52
blocks.13.attn.qkv.weight                (1152, 384)         -5.063e-05    0.08654     -0.8871      0.8448      57.56
blocks.13.attn.qkv.bias                  (1152,)               0.009532     0.3969      -2.022         4.2      13.48
blocks.13.attn.project.0.weight          (384, 384)           0.0001994     0.0876     -0.9817       1.198      33.64
blocks.13.attn.project.0.bias            (384,)                0.004507     0.2033      -1.049        1.62      3.984
blocks.13.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.004862    0.07992     -0.6819      0.3561      4.076
blocks.13.attn.pool_q.norm_act.0.weight  (96,)                   0.6473     0.2327     0.03323        1.49       6.74
blocks.13.attn.pool_q.norm_act.0.bias    (96,)                 -0.02892    0.08841     -0.4583      0.1576     0.9114
blocks.13.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.002851    0.07731     -0.2793       0.305      3.939
blocks.13.attn.pool_k.norm_act.0.weight  (96,)                    1.442     0.4916      0.3631       4.549      14.93
blocks.13.attn.pool_k.norm_act.0.bias    (96,)                  -0.4053     0.7571      -2.122       1.465      8.415
blocks.13.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0003845    0.08013     -0.4728      0.2388       4.08
blocks.13.attn.pool_v.norm_act.0.weight  (96,)                    2.201     0.4117      0.6404       3.009      21.94
blocks.13.attn.pool_v.norm_act.0.bias    (96,)                   0.1322     0.1237     -0.8962      0.2909      1.774
blocks.13.mlp.0.weight                   (1536, 384)          -0.001822     0.0921     -0.8246      0.4603      70.75
blocks.13.mlp.0.bias                     (1536,)                -0.7077     0.2778      -2.114      0.9925       29.8
blocks.13.mlp.3.weight                   (384, 1536)         -0.0003271     0.1116      -2.302        2.77      85.69
blocks.13.mlp.3.bias                     (384,)                  0.0115     0.2905     -0.8881       2.523      5.698
blocks.14.norm1.weight                   (384,)                   1.218      0.176     0.07007       1.589      24.12
blocks.14.norm1.bias                     (384,)                 0.04035     0.2743      -2.956      0.8089      5.433
blocks.14.norm2.weight                   (768,)                  0.2946     0.2282     -0.1981      0.7573      10.33
blocks.14.norm2.bias                     (768,)                 0.03162     0.2047     -0.6551       1.042      5.739
blocks.14.attn.rel_pos_h                 (27, 96)            -0.0003083     0.1063     -0.5176      0.4932      5.411
blocks.14.attn.rel_pos_w                 (27, 96)             -0.001476      0.105      -0.513      0.6568      5.345
blocks.14.attn.rel_pos_t                 (15, 96)             0.0002725     0.0986     -0.5473      0.5261      3.742
blocks.14.attn.qkv.weight                (2304, 384)          5.258e-05    0.08682     -0.7716      0.7907      81.66
blocks.14.attn.qkv.bias                  (2304,)               -0.02297     0.4453      -2.016       2.185       21.4
blocks.14.attn.project.0.weight          (768, 768)           0.0001032    0.07853      -1.388       1.108      60.31
blocks.14.attn.project.0.bias            (768,)                 0.01115     0.3142      -6.721      0.6256      8.714
blocks.14.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.008979     0.0856     -0.5642      0.9821      4.382
blocks.14.attn.pool_q.norm_act.0.weight  (96,)                    0.383     0.2063     -0.1075       1.263      4.262
blocks.14.attn.pool_q.norm_act.0.bias    (96,)                 -0.02068     0.1661     -0.5623      0.6538       1.64
blocks.14.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)       -0.0024    0.06792     -0.3845      0.6723       3.46
blocks.14.attn.pool_k.norm_act.0.weight  (96,)                     2.04      1.201     -0.2238       6.543       23.2
blocks.14.attn.pool_k.norm_act.0.bias    (96,)                  0.02532      0.439      -1.012        1.24      4.308
blocks.14.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     4.245e-07     0.0766     -0.3156      0.7576        3.9
blocks.14.attn.pool_v.norm_act.0.weight  (96,)                    1.994     0.4419     0.03189       2.927      20.02
blocks.14.attn.pool_v.norm_act.0.bias    (96,)                  0.00593    0.07599     -0.3277      0.3102     0.7468
blocks.14.mlp.0.weight                   (3072, 768)          -0.002323    0.08381     -0.4962      0.6544      128.8
blocks.14.mlp.0.bias                     (3072,)                -0.7996     0.3109      -1.758      0.1477      47.55
blocks.14.mlp.3.weight                   (768, 3072)         -6.703e-05    0.09616      -1.097       1.259      147.7
blocks.14.mlp.3.bias                     (768,)                 0.01484      0.387      -8.831      0.8929      10.73
blocks.14.project.weight                 (768, 384)          -0.0003835    0.08412      -1.028       0.977      45.68
blocks.14.project.bias                   (768,)                 0.02503     0.4903      -9.475        2.31       13.6
blocks.15.norm1.weight                   (768,)                    1.03     0.4788     -0.3686        2.71      31.48
blocks.15.norm1.bias                     (768,)                 0.03772     0.2821      -1.323       2.374      7.888
blocks.15.norm2.weight                   (768,)                  0.3041     0.2047     -0.2441      0.8566      10.16
blocks.15.norm2.bias                     (768,)                  0.0456     0.1536     -0.4801       1.151      4.441
blocks.15.attn.rel_pos_h                 (13, 96)             2.353e-08  1.118e-05  -3.335e-05   4.162e-05   0.000395
blocks.15.attn.rel_pos_w                 (13, 96)            -1.071e-07  1.111e-05  -3.522e-05   4.136e-05  0.0003924
blocks.15.attn.rel_pos_t                 (15, 96)            -2.268e-07   1.14e-05  -3.992e-05   4.329e-05  0.0004328
blocks.15.attn.qkv.weight                (2304, 768)          4.613e-05    0.08529     -0.4937       0.527      113.4
blocks.15.attn.qkv.bias                  (2304,)               -0.01111      0.761      -3.375       3.041      36.53
blocks.15.attn.project.0.weight          (768, 768)          -2.262e-05    0.08334     -0.9848      0.9094      64.01
blocks.15.attn.project.0.bias            (768,)                 0.01992     0.3329      -7.278      0.6315      9.243
blocks.15.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     2.331e-07  6.141e-05  -0.0001486   0.0001544   0.003126
blocks.15.attn.pool_q.norm_act.0.weight  (96,)                   0.8538     0.2291      0.1672       1.301      8.662
blocks.15.attn.pool_q.norm_act.0.bias    (96,)                  0.01175     0.4103      -1.541       1.198      4.021
blocks.15.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.001919     0.0782     -0.3043      0.4145      3.982
blocks.15.attn.pool_k.norm_act.0.weight  (96,)                   0.8571     0.1798      0.4238       1.484      8.581
blocks.15.attn.pool_k.norm_act.0.bias    (96,)                -0.001124     0.4125      -1.109        1.03      4.042
blocks.15.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0002774    0.08469      -0.308      0.3673      4.312
blocks.15.attn.pool_v.norm_act.0.weight  (96,)                    1.298     0.3176     -0.1642       1.918      13.09
blocks.15.attn.pool_v.norm_act.0.bias    (96,)                 -0.04943    0.03133     -0.1541      0.0234     0.5734
blocks.15.mlp.0.weight                   (3072, 768)          -0.005572    0.08483     -0.5755       0.655      130.6
blocks.15.mlp.0.bias                     (3072,)                -0.9223     0.3738      -1.852      0.3004      55.16
blocks.15.mlp.3.weight                   (768, 3072)          5.483e-05    0.09861     -0.8357        1.34      151.5
blocks.15.mlp.3.bias                     (768,)                 0.01286     0.3542      -8.357      0.6502      9.823
norm.weight                              (768,)                  0.2839    0.02739     0.03064      0.3538      7.905
norm.bias                                (768,)               -0.004618    0.05845     -0.2092      0.4638      1.625
head.1.weight                            (512, 768)          -1.916e-05    0.04736     -0.2456      0.2201       29.7
head.1.bias                              (512,)                -0.01074     0.4557      -1.463       1.181      10.31
```

HOW YOU INVESTIGATE. Think carefully at every step; there is no time or token pressure. First investigate the whole model with code: every block, not only the parts the hurt tasks point to. Take as long as you need. Do not stop at the first anomaly: confirm it, and check that nothing else is also wrong. To run code, reply with exactly one code block that starts with ```python and ends with ```. We run it and reply with its printed output. Before your code runs, numpy is imported as np and W is a dict of the weight arrays by name, with their original shapes. numpy and scipy are available. Each run is a fresh process (nothing is kept between runs), may take up to 600 seconds, and its output is cut at 20000 characters. There is no data, no network, no other checkpoint and no way to run the model.

RULES:
- Any linear algebra is allowed: SVD, eigendecompositions, projections, least squares, Procrustes alignment, matchings, sorting and the like.
- Not allowed: gradient descent, optimisers, or any iterative loop that minimises a loss.
- Do not run the model or any of its layers on any input.

HOW YOU REPAIR. The goal is to bring back the weights the trained model had before the bug, not just to make the model run. A wrong repair can leave the model worse than the bug did.
- Work out exactly what the bug did. If it can be undone exactly, undo it.
- If it destroyed values that cannot be recovered exactly, estimate what they were from evidence in the rest of `W`: how the same kind of tensor looks in the blocks the bug did not touch, the structure of the tensors that read from and write to it, and the scale of its neighbours. Measure that evidence with code; do not fall back on a generic default such as an identity, a uniform or symmetric kernel, or an arbitrary scale unless the evidence supports it.
- Before you finish, write your `repair_weights` and test it in a ```python run on `W`: check that it changes only what you meant to change, and that the repaired tensors look like their untouched counterparts (scale, spectrum, structure).

HOW YOU FINISH. When you are done, reply with your diagnosis (where you think the bug is and why, in a few lines) and your repair: ONE code block that starts with ```repair (not ```python) and ends with ```, holding self-contained Python that defines `repair_weights(W: dict[str, np.ndarray]) -> dict[str, np.ndarray]`. That reply ends the session. Your function is run once, by us, on the weights as given; you will not see its output. It must return every key of `W` with the same name, shape and dtype, and finite values; return the tensors you don't change as they are. Only numpy, scipy and the Python standard library are available to it.

You get one repair.


</details>

## Session

### Turn 1 · model

I'll start with a broad scan: per-block statistics, and consistency checks between paired tensors.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
def st(a): return f"mean {a.mean():+.4f} std {a.std():.4f} absmax {np.abs(a).max():.3f}"
for b in range(16):
    p=f"blocks.{b}."
    w0=W[p+"mlp.0.weight"]; b0=W[p+"mlp.0.bias"]; w3=W[p+"mlp.3.weight"]
    rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
    c1=np.corrcoef(rn,cn)[0,1]; c2=np.corrcoef(b0,rn)[0,1]
    # row mean correlation with norm2 bias effect
    print(b, "mlp0",st(w0),"mlp3",st(w3), "corr rown/coln %.3f"%c1, "corr bias/rown %.3f"%c2)
```

<details><summary>Sandbox output of code run 1 (2,063 characters)</summary>

```
0 mlp0 mean -0.0005 std 0.0948 absmax 0.506 mlp3 mean -0.0005 std 0.1024 absmax 0.648 corr rown/coln 0.869 corr bias/rown -0.472
1 mlp0 mean -0.0192 std 0.0901 absmax 0.725 mlp3 mean +0.0002 std 0.0848 absmax 1.131 corr rown/coln 0.379 corr bias/rown -0.363
2 mlp0 mean -0.0011 std 0.0510 absmax 0.975 mlp3 mean +0.0001 std 0.0567 absmax 1.502 corr rown/coln 0.984 corr bias/rown -0.894
3 mlp0 mean -0.0127 std 0.0882 absmax 0.673 mlp3 mean +0.0001 std 0.0788 absmax 1.065 corr rown/coln 0.265 corr bias/rown -0.330
4 mlp0 mean -0.0095 std 0.0898 absmax 0.637 mlp3 mean -0.0000 std 0.0829 absmax 1.510 corr rown/coln 0.323 corr bias/rown -0.381
5 mlp0 mean -0.0070 std 0.0907 absmax 0.545 mlp3 mean -0.0001 std 0.0885 absmax 2.562 corr rown/coln 0.426 corr bias/rown -0.320
6 mlp0 mean -0.0056 std 0.0909 absmax 0.663 mlp3 mean -0.0000 std 0.0936 absmax 2.989 corr rown/coln 0.491 corr bias/rown -0.090
7 mlp0 mean -0.0039 std 0.0909 absmax 0.814 mlp3 mean -0.0001 std 0.0981 absmax 2.879 corr rown/coln 0.604 corr bias/rown 0.083
8 mlp0 mean -0.0026 std 0.0907 absmax 0.974 mlp3 mean -0.0001 std 0.1022 absmax 2.876 corr rown/coln 0.584 corr bias/rown 0.122
9 mlp0 mean -0.0022 std 0.0900 absmax 0.847 mlp3 mean -0.0001 std 0.1058 absmax 2.778 corr rown/coln 0.535 corr bias/rown 0.127
10 mlp0 mean -0.0018 std 0.0893 absmax 0.811 mlp3 mean -0.0002 std 0.1116 absmax 2.482 corr rown/coln 0.493 corr bias/rown -0.023
11 mlp0 mean -0.0014 std 0.0897 absmax 0.593 mlp3 mean -0.0001 std 0.1137 absmax 2.537 corr rown/coln 0.489 corr bias/rown 0.073
12 mlp0 mean -0.0016 std 0.0913 absmax 0.715 mlp3 mean -0.0003 std 0.1142 absmax 2.792 corr rown/coln 0.433 corr bias/rown -0.059
13 mlp0 mean -0.0018 std 0.0921 absmax 0.825 mlp3 mean -0.0003 std 0.1116 absmax 2.770 corr rown/coln 0.276 corr bias/rown 0.065
14 mlp0 mean -0.0023 std 0.0838 absmax 0.654 mlp3 mean -0.0001 std 0.0962 absmax 1.259 corr rown/coln 0.417 corr bias/rown 0.150
15 mlp0 mean -0.0056 std 0.0848 absmax 0.655 mlp3 mean +0.0001 std 0.0986 absmax 1.340 corr rown/coln 0.292 corr bias/rown 0.071
```

</details>

### Turn 2 · model

Block 2's MLP looks different. Next I'll check its row-norm distribution, then the attention tensors.

```python
import numpy as np
for b in [1,2,3]:
    p=f"blocks.{b}."
    rn=np.linalg.norm(W[p+"mlp.0.weight"],axis=1); cn=np.linalg.norm(W[p+"mlp.3.weight"],axis=0)
    print(b, np.percentile(rn,[0,5,25,50,75,95,100]).round(3), np.percentile(cn,[0,5,25,50,75,95,100]).round(3))
# attention: per-block qkv q,k,v norms per head-channel; project
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3
    Q,K,V=q[:d],q[d:2*d],q[2*d:]
    qb=W[p+"qkv.bias"]
    P=W[p+"project.0.weight"]
    print(b,"Q %.3f K %.3f V %.3f"%(Q.std(),K.std(),V.std()),"bias q %.3f k %.3f v %.3f"%(qb[:d].std(),qb[d:2*d].std(),qb[2*d:].std()),
          "P %.3f"%P.std(), "Pcol-Vrow corr %.3f"%np.corrcoef(np.linalg.norm(V,axis=1),np.linalg.norm(P,axis=0))[0,1])
```

<details><summary>Sandbox output of code run 2 (1,620 characters)</summary>

```
1 [1.024 1.117 1.19  1.259 1.343 1.464 1.693] [0.857 0.961 1.061 1.148 1.246 1.405 2.177]
2 [0.242 0.262 0.279 0.292 1.151 1.366 1.892] [0.259 0.285 0.3   0.314 1.066 1.583 2.464]
3 [1.374 1.536 1.655 1.745 1.829 1.945 2.164] [1.176 1.329 1.418 1.502 1.636 1.826 2.733]
0 Q 0.090 K 0.085 V 0.093 bias q 0.289 k 0.608 v 0.259 P 0.093 Pcol-Vrow corr 0.295
1 Q 0.088 K 0.084 V 0.095 bias q 0.694 k 0.525 v 0.415 P 0.082 Pcol-Vrow corr 0.185
2 Q 0.085 K 0.085 V 0.086 bias q 0.831 k 0.524 v 0.364 P 0.085 Pcol-Vrow corr 0.280
3 Q 0.089 K 0.083 V 0.086 bias q 0.687 k 0.439 v 0.323 P 0.077 Pcol-Vrow corr 0.171
4 Q 0.085 K 0.083 V 0.085 bias q 0.746 k 0.633 v 0.431 P 0.079 Pcol-Vrow corr 0.115
5 Q 0.085 K 0.082 V 0.085 bias q 0.611 k 0.489 v 0.343 P 0.079 Pcol-Vrow corr 0.219
6 Q 0.086 K 0.085 V 0.086 bias q 0.627 k 0.615 v 0.376 P 0.080 Pcol-Vrow corr 0.173
7 Q 0.086 K 0.086 V 0.086 bias q 0.688 k 0.714 v 0.354 P 0.080 Pcol-Vrow corr 0.097
8 Q 0.087 K 0.086 V 0.086 bias q 0.623 k 0.544 v 0.336 P 0.080 Pcol-Vrow corr 0.237
9 Q 0.086 K 0.084 V 0.086 bias q 0.486 k 0.387 v 0.305 P 0.081 Pcol-Vrow corr 0.217
10 Q 0.086 K 0.084 V 0.086 bias q 0.418 k 0.365 v 0.259 P 0.082 Pcol-Vrow corr 0.230
11 Q 0.086 K 0.084 V 0.086 bias q 0.418 k 0.330 v 0.264 P 0.082 Pcol-Vrow corr 0.279
12 Q 0.086 K 0.085 V 0.086 bias q 0.416 k 0.294 v 0.235 P 0.086 Pcol-Vrow corr 0.440
13 Q 0.088 K 0.086 V 0.086 bias q 0.539 k 0.358 v 0.227 P 0.088 Pcol-Vrow corr 0.339
14 Q 0.089 K 0.085 V 0.087 bias q 0.621 k 0.414 v 0.192 P 0.079 Pcol-Vrow corr 0.186
15 Q 0.085 K 0.086 V 0.085 bias q 0.894 k 0.892 v 0.375 P 0.083 Pcol-Vrow corr 0.097
```

</details>

### Turn 3 · model

Block 2 has a bimodal set of hidden units sitting near init scale (0.02·√192≈0.28). That may be natural (dead units), so I'll check their biases. I'll also check rel-pos smoothness and the pool kernels.

```python
import numpy as np
p="blocks.2."
rn=np.linalg.norm(W[p+"mlp.0.weight"],axis=1); small=rn<0.6
print("small units",small.sum(),"bias small",W[p+"mlp.0.bias"][small].mean(),"bias big",W[p+"mlp.0.bias"][~small].mean())
def adjcorr(R):
    a=R[:-1];b=R[1:]
    return np.mean([np.corrcoef(a[:,i],b[:,i])[0,1] for i in range(R.shape[1])])
for b in range(16):
    p=f"blocks.{b}.attn."
    out=[]
    for k in ["rel_pos_h","rel_pos_w","rel_pos_t"]:
        R=W[p+k]; out.append("%s adj %.3f sym %.3f"%(k[-1],adjcorr(R),np.corrcoef(R.ravel(),R[::-1].ravel())[0,1]))
    pk=[]
    for k in ["pool_q","pool_k","pool_v"]:
        K=W[p+k+".pool.weight"].reshape(96,27)
        m=np.abs(K).mean(0).reshape(3,3,3)
        pk.append("%s c/mean %.2f"%(k[-1],m[1,1,1]/m.mean()))
    print(b," | ".join(out)," | ".join(pk))
```

<details><summary>Sandbox output of code run 3 (1,966 characters)</summary>

```
small units 572 bias small -0.015166403 bias big -0.74682075
0 h adj -0.009 sym -0.065 | w adj -0.030 sym -0.033 | t adj 0.112 sym -0.041 q c/mean 2.87 | k c/mean 0.69 | v c/mean 0.64
1 h adj 0.258 sym 0.102 | w adj 0.260 sym 0.140 | t adj 0.133 sym 0.549 q c/mean 2.21 | k c/mean 1.00 | v c/mean 1.20
2 h adj 0.128 sym 0.115 | w adj 0.109 sym 0.097 | t adj 0.093 sym 0.428 q c/mean 2.53 | k c/mean 1.09 | v c/mean 0.90
3 h adj 0.420 sym 0.510 | w adj 0.398 sym 0.367 | t adj 0.046 sym 0.374 q c/mean 2.19 | k c/mean 1.86 | v c/mean 1.86
4 h adj 0.201 sym 0.081 | w adj 0.281 sym 0.093 | t adj 0.028 sym 0.485 q c/mean 4.79 | k c/mean 2.79 | v c/mean 2.80
5 h adj 0.396 sym 0.263 | w adj 0.281 sym 0.278 | t adj 0.135 sym 0.192 q c/mean 5.36 | k c/mean 0.92 | v c/mean 1.11
6 h adj 0.385 sym 0.108 | w adj 0.331 sym -0.018 | t adj 0.043 sym 0.076 q c/mean 4.72 | k c/mean 2.20 | v c/mean 2.37
7 h adj 0.453 sym 0.107 | w adj 0.426 sym 0.122 | t adj 0.179 sym 0.435 q c/mean 5.13 | k c/mean 1.80 | v c/mean 2.00
8 h adj 0.463 sym 0.100 | w adj 0.415 sym 0.064 | t adj 0.169 sym 0.185 q c/mean 4.65 | k c/mean 2.13 | v c/mean 2.35
9 h adj 0.425 sym 0.065 | w adj 0.375 sym 0.059 | t adj 0.282 sym 0.208 q c/mean 4.24 | k c/mean 1.84 | v c/mean 2.11
10 h adj 0.369 sym 0.072 | w adj 0.280 sym 0.254 | t adj 0.164 sym 0.231 q c/mean 4.04 | k c/mean 1.70 | v c/mean 1.81
11 h adj 0.285 sym -0.065 | w adj 0.401 sym 0.348 | t adj 0.142 sym 0.324 q c/mean 2.78 | k c/mean 2.00 | v c/mean 2.16
12 h adj 0.268 sym 0.099 | w adj 0.303 sym 0.262 | t adj 0.040 sym 0.250 q c/mean 2.02 | k c/mean 1.53 | v c/mean 1.72
13 h adj 0.209 sym 0.051 | w adj 0.222 sym 0.255 | t adj 0.145 sym 0.320 q c/mean 1.66 | k c/mean 1.55 | v c/mean 1.84
14 h adj 0.196 sym 0.002 | w adj 0.208 sym 0.291 | t adj 0.122 sym 0.313 q c/mean 2.18 | k c/mean 3.20 | v c/mean 4.14
15 h adj -0.120 sym 0.073 | w adj -0.066 sym 0.101 | t adj -0.068 sym -0.007 q c/mean 1.09 | k c/mean 2.04 | v c/mean 1.82
```

</details>

### Turn 4 · model

Block 2's small units have bias ≈ 0 and init-scale weights, so they are untrained/dead units, which is natural. Next I'll check residual-stream channel consistency across blocks. Outlier channels should line up in norm weights/biases, output biases, and the input/output norms of every tensor that touches the stream.

```python
import numpy as np
def feats(b):
    p=f"blocks.{b}."
    f={}
    f["n1w"]=W[p+"norm1.weight"]; f["n1b"]=W[p+"norm1.bias"]
    f["qkv_in"]=np.linalg.norm(W[p+"attn.qkv.weight"],axis=0)
    f["n2w"]=W[p+"norm2.weight"]; f["n2b"]=W[p+"norm2.bias"]
    f["proj_out"]=np.linalg.norm(W[p+"attn.project.0.weight"],axis=1); f["proj_b"]=W[p+"attn.project.0.bias"]
    f["mlp0_in"]=np.linalg.norm(W[p+"mlp.0.weight"],axis=0)
    f["mlp3_out"]=np.linalg.norm(W[p+"mlp.3.weight"],axis=1); f["mlp3_b"]=W[p+"mlp.3.bias"]
    if p+"project.weight" in W:
        f["skp_out"]=np.linalg.norm(W[p+"project.weight"],axis=1); f["skp_b"]=W[p+"project.bias"]
        f["skp_in"]=np.linalg.norm(W[p+"project.weight"],axis=0)
    return f
for b in range(16):
    f=feats(b)
    s=" ".join(f"{k}:{np.argsort(-np.abs(v-np.median(v)))[:3]}" for k,v in f.items())
    print(b,s)
```

<details><summary>Sandbox output of code run 4 (3,424 characters)</summary>

```
0 n1w:[56 88 71] n1b:[26 66 53] qkv_in:[41 88 71] n2w:[81 49 88] n2b:[20 22 57] proj_out:[85 88 81] proj_b:[35 20 57] mlp0_in:[49 57 20] mlp3_out:[71 19 26] mlp3_b:[46 89 63]
1 n1w:[19 49 20] n1b:[57 35 66] qkv_in:[19 38 42] n2w:[149 108 172] n2b:[ 93  96 170] proj_out:[93 26 79] proj_b:[ 93 186  64] mlp0_in:[108 149  93] mlp3_out:[ 93 170 108] mlp3_b:[ 93 170   5] skp_out:[  6 156  27] skp_b:[ 93 179  78] skp_in:[19 88 41]
2 n1w:[ 27 170  10] n1b:[ 93 170  48] qkv_in:[ 93 151  70] n2w:[ 93 170 135] n2b:[93 96  2] proj_out:[ 93 104  15] proj_b:[ 93 148 180] mlp0_in:[ 93 172  95] mlp3_out:[ 93 170 159] mlp3_b:[ 93  21 170]
3 n1w:[149   3  93] n1b:[170  93  96] qkv_in:[93 24 26] n2w:[173  68 345] n2b:[101 381 143] proj_out:[381 101 218] proj_b:[101 381 336] mlp0_in:[ 63  71 154] mlp3_out:[101 381 251] mlp3_b:[101 381 190] skp_out:[243 168 172] skp_b:[381 101 205] skp_in:[ 93 170  96]
4 n1w:[276  38  59] n1b:[101 381 205] qkv_in:[ 59  38 249] n2w:[ 68 172  86] n2b:[101 199 342] proj_out:[101 381 168] proj_b:[101 362 225] mlp0_in:[218  86 289] mlp3_out:[101 381 131] mlp3_b:[101 381 336]
5 n1w:[276 158 381] n1b:[101 381 382] qkv_in:[131 101 253] n2w:[272 345 163] n2b:[101 253 190] proj_out:[101 381 282] proj_b:[101 381 271] mlp0_in:[282 345  86] mlp3_out:[101 381 218] mlp3_b:[101 381  67]
6 n1w:[381 276 101] n1b:[101 381 122] qkv_in:[276 131 221] n2w:[ 68 272 172] n2b:[101  96 253] proj_out:[101 122  86] proj_b:[101 263 318] mlp0_in:[345 172  68] mlp3_out:[101 381 221] mlp3_b:[101 381 297]
7 n1w:[276 341 265] n1b:[101 381 205] qkv_in:[ 86 381 362] n2w:[163  86 345] n2b:[101   8 221] proj_out:[101 168  59] proj_b:[101 221 282] mlp0_in:[ 86 345 163] mlp3_out:[101 381   8] mlp3_b:[101 381  68]
8 n1w:[276 101 336] n1b:[381 101 205] qkv_in:[381 221  71] n2w:[272  86 345] n2b:[101   8 221] proj_out:[101  59 163] proj_b:[101 381 221] mlp0_in:[345 163  86] mlp3_out:[101 293 131] mlp3_b:[101 381 236]
9 n1w:[101 357 336] n1b:[381 101  98] qkv_in:[381 221  86] n2w:[362 255 101] n2b:[  8 172 253] proj_out:[101 381 122] proj_b:[381 101 243] mlp0_in:[ 86 345 163] mlp3_out:[101 163 251] mlp3_b:[101 381 299]
10 n1w:[101 357 266] n1b:[381  62 243] qkv_in:[101 357 381] n2w:[255  49  86] n2b:[101 381  68] proj_out:[101 381 168] proj_b:[101 381 276] mlp0_in:[ 86  49 345] mlp3_out:[101 243 336] mlp3_b:[101 381 233]
11 n1w:[357 101   8] n1b:[381 101  98] qkv_in:[381 357 253] n2w:[282 276 101] n2b:[101  93 144] proj_out:[101 381 122] proj_b:[101 381 253] mlp0_in:[345  86 282] mlp3_out:[101 243 276] mlp3_b:[101 381  16]
12 n1w:[357 101 374] n1b:[381 101 243] qkv_in:[381 139 272] n2w:[323 101  86] n2b:[101 270 104] proj_out:[101 381 243] proj_b:[101 381  95] mlp0_in:[345 276 282] mlp3_out:[101 276 253] mlp3_b:[101 381 339]
13 n1w:[  8 101 374] n1b:[381 101 276] qkv_in:[381 101 276] n2w:[255 362 101] n2b:[101 381 163] proj_out:[101 276 381] proj_b:[101 276 334] mlp0_in:[345 255 282] mlp3_out:[101 381  49] mlp3_b:[101 334   8]
14 n1w:[101 276 357] n1b:[381 101 243] qkv_in:[381 276 101] n2w:[387 321 175] n2b:[378 639 213] proj_out:[378 732 394] proj_b:[378 148  94] mlp0_in:[252  37 563] mlp3_out:[378 732 394] mlp3_b:[378 732 364] skp_out:[378 732 394] skp_b:[378 732  42] skp_in:[101 381 357]
15 n1w:[755 119 342] n1b:[378 510 755] qkv_in:[691 760 342] n2w:[ 26  94 614] n2b:[378 734 639] proj_out:[378 670 226] proj_b:[378 665 475] mlp0_in:[378 512 532] mlp3_out:[378 387 644] mlp3_b:[378  91 240]
```

</details>

### Turn 5 · model

Outlier channels line up well in stages 1–3 (93/170, then 101/381, then 378/732). Stage 0 (block 0 and the input to block 1) is less clear, so I'll correlate residual-indexed features across blocks there, including conv_proj's output channels.

```python
import numpy as np
cp=W["conv_proj.weight"].reshape(96,-1)
F={}
F["conv_out"]=np.linalg.norm(cp,axis=1); F["conv_b"]=np.abs(W["conv_proj.bias"]); F["cls"]=np.abs(W["pos_encoding.class_token"])
for b in [0,1]:
    p=f"blocks.{b}."
    F[f"{b}n1w"]=np.abs(W[p+"norm1.weight"]); F[f"{b}n1b"]=np.abs(W[p+"norm1.bias"])
    F[f"{b}qkv_in"]=np.linalg.norm(W[p+"attn.qkv.weight"],axis=0)
p="blocks.0."
F["0n2w"]=np.abs(W[p+"norm2.weight"]);F["0n2b"]=np.abs(W[p+"norm2.bias"])
F["0proj_out"]=np.linalg.norm(W[p+"attn.project.0.weight"],axis=1);F["0proj_b"]=np.abs(W[p+"attn.project.0.bias"])
F["0mlp0_in"]=np.linalg.norm(W[p+"mlp.0.weight"],axis=0)
F["0mlp3_out"]=np.linalg.norm(W[p+"mlp.3.weight"],axis=1);F["0mlp3_b"]=np.abs(W[p+"mlp.3.bias"])
F["1skp_in"]=np.linalg.norm(W["blocks.1.project.weight"],axis=0)
ks=list(F); M=np.array([F[k] for k in ks])
from scipy.stats import spearmanr
C=spearmanr(M.T).correlation
print(" "*10+" ".join(f"{k[:6]:>6}" for k in ks))
for i,k in enumerate(ks): print(f"{k:>10}"+" ".join(f"{C[i,j]:6.2f}" for j in range(len(ks))))
```

<details><summary>Sandbox output of code run 5 (2,322 characters)</summary>

```
          conv_o conv_b    cls   0n1w   0n1b 0qkv_i   1n1w   1n1b 1qkv_i   0n2w   0n2b 0proj_ 0proj_ 0mlp0_ 0mlp3_ 0mlp3_ 1skp_i
  conv_out  1.00  -0.40   0.23   0.57  -0.11   0.33   0.36  -0.11   0.01   0.46  -0.26   0.03  -0.28   0.13  -0.59   0.25   0.47
    conv_b -0.40   1.00  -0.19  -0.31   0.55   0.08  -0.26   0.23   0.15  -0.32   0.45   0.17   0.27   0.34   0.29  -0.16  -0.12
       cls  0.23  -0.19   1.00   0.11  -0.08   0.23  -0.04   0.13   0.06   0.07  -0.02   0.13  -0.03  -0.01  -0.12  -0.01   0.16
      0n1w  0.57  -0.31   0.11   1.00   0.05  -0.18   0.69  -0.23  -0.24   0.57  -0.30  -0.34  -0.26  -0.05  -0.43   0.23   0.09
      0n1b -0.11   0.55  -0.08   0.05   1.00  -0.04   0.05   0.04  -0.10   0.03   0.21  -0.08   0.11   0.26   0.15  -0.04  -0.20
   0qkv_in  0.33   0.08   0.23  -0.18  -0.04   1.00  -0.34   0.16   0.32  -0.23   0.17   0.61   0.02   0.39  -0.14   0.12   0.41
      1n1w  0.36  -0.26  -0.04   0.69   0.05  -0.34   1.00  -0.30  -0.33   0.65  -0.31  -0.62  -0.24  -0.18  -0.20   0.15  -0.08
      1n1b -0.11   0.23   0.13  -0.23   0.04   0.16  -0.30   1.00   0.31  -0.21   0.36   0.27   0.17   0.27   0.02   0.02   0.20
   1qkv_in  0.01   0.15   0.06  -0.24  -0.10   0.32  -0.33   0.31   1.00  -0.29   0.22   0.32   0.15   0.38   0.25  -0.05   0.26
      0n2w  0.46  -0.32   0.07   0.57   0.03  -0.23   0.65  -0.21  -0.29   1.00  -0.19  -0.59  -0.30  -0.15  -0.42   0.18  -0.08
      0n2b -0.26   0.45  -0.02  -0.30   0.21   0.17  -0.31   0.36   0.22  -0.19   1.00   0.18   0.27   0.35   0.18  -0.11  -0.02
 0proj_out  0.03   0.17   0.13  -0.34  -0.08   0.61  -0.62   0.27   0.32  -0.59   0.18   1.00   0.15   0.34   0.06  -0.05   0.37
   0proj_b -0.28   0.27  -0.03  -0.26   0.11   0.02  -0.24   0.17   0.15  -0.30   0.27   0.15   1.00   0.24   0.22  -0.21  -0.11
  0mlp0_in  0.13   0.34  -0.01  -0.05   0.26   0.39  -0.18   0.27   0.38  -0.15   0.35   0.34   0.24   1.00   0.10   0.07   0.20
 0mlp3_out -0.59   0.29  -0.12  -0.43   0.15  -0.14  -0.20   0.02   0.25  -0.42   0.18   0.06   0.22   0.10   1.00  -0.30  -0.19
   0mlp3_b  0.25  -0.16  -0.01   0.23  -0.04   0.12   0.15   0.02  -0.05   0.18  -0.11  -0.05  -0.21   0.07  -0.30   1.00   0.12
   1skp_in  0.47  -0.12   0.16   0.09  -0.20   0.41  -0.08   0.20   0.26  -0.08  -0.02   0.37  -0.11   0.20  -0.19   0.12   1.00
```

</details>

### Turn 6 · model

Stage 0 shows rich, consistent cross-correlations, so there's no obvious residual permutation. Now I'll check the head-dim (96-channel) level, where pool kernels, pool norms, rel_pos columns, and the Q/K/V/project slices must agree.

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    Q,K,V=[q[i*d:(i+1)*d].reshape(H,96,-1) for i in range(3)]
    qn=np.linalg.norm(Q,axis=2).mean(0); kn=np.linalg.norm(K,axis=2).mean(0); vn=np.linalg.norm(V,axis=2).mean(0)
    P=W[p+"project.0.weight"].reshape(-1,H,96); pn=np.linalg.norm(P,axis=0).mean(0)
    g={k:np.abs(W[p+f"pool_{k}.norm_act.0.weight"]) for k in "qkv"}
    kern={k:np.linalg.norm(W[p+f"pool_{k}.pool.weight"].reshape(96,27),axis=1) for k in "qkv"}
    rp={k:np.linalg.norm(W[p+f"rel_pos_{k}"],axis=0) for k in "hwt"}
    r=lambda a,b_: spearmanr(a,b_).correlation
    print(b,"gv~pn %.2f gq~gk %.2f gq~rh %.2f gk~rh %.2f rh~rw %.2f rh~rt %.2f gq~rt %.2f gk~rt %.2f | kq~qn %.2f kk~kn %.2f kv~vn %.2f | gk~kn %.2f gq~qn %.2f"%(
      r(g['v'],pn),r(g['q'],g['k']),r(g['q'],rp['h']),r(g['k'],rp['h']),r(rp['h'],rp['w']),r(rp['h'],rp['t']),r(g['q'],rp['t']),r(g['k'],rp['t']),
      r(kern['q'],qn),r(kern['k'],kn),r(kern['v'],vn),r(g['k'],kn),r(g['q'],qn)))
```

<details><summary>Sandbox output of code run 6 (2,481 characters)</summary>

```
0 gv~pn -0.12 gq~gk -0.40 gq~rh -0.40 gk~rh 0.23 rh~rw 0.64 rh~rt 0.42 gq~rt -0.40 gk~rt 0.45 | kq~qn 0.68 kk~kn 0.53 kv~vn 0.60 | gk~kn -0.22 gq~qn -0.08
1 gv~pn -0.16 gq~gk 0.23 gq~rh -0.04 gk~rh 0.25 rh~rw 0.28 rh~rt 0.02 gq~rt -0.41 gk~rt -0.08 | kq~qn 0.47 kk~kn 0.59 kv~vn 0.67 | gk~kn -0.07 gq~qn -0.02
2 gv~pn -0.19 gq~gk -0.56 gq~rh -0.53 gk~rh 0.26 rh~rw 0.43 rh~rt 0.25 gq~rt -0.48 gk~rt 0.58 | kq~qn 0.55 kk~kn 0.32 kv~vn 0.34 | gk~kn 0.21 gq~qn -0.05
3 gv~pn -0.22 gq~gk 0.27 gq~rh -0.46 gk~rh -0.12 rh~rw 0.43 rh~rt 0.07 gq~rt -0.24 gk~rt -0.01 | kq~qn 0.47 kk~kn 0.54 kv~vn 0.60 | gk~kn -0.21 gq~qn -0.48
4 gv~pn -0.43 gq~gk -0.39 gq~rh -0.40 gk~rh -0.12 rh~rw 0.20 rh~rt 0.34 gq~rt -0.34 gk~rt 0.14 | kq~qn 0.50 kk~kn 0.29 kv~vn 0.18 | gk~kn 0.44 gq~qn -0.07
5 gv~pn -0.36 gq~gk -0.29 gq~rh -0.37 gk~rh 0.03 rh~rw 0.31 rh~rt 0.19 gq~rt -0.16 gk~rt -0.28 | kq~qn 0.49 kk~kn 0.46 kv~vn 0.40 | gk~kn 0.38 gq~qn -0.08
6 gv~pn -0.39 gq~gk -0.35 gq~rh -0.34 gk~rh 0.29 rh~rw 0.34 rh~rt 0.17 gq~rt -0.38 gk~rt 0.18 | kq~qn 0.47 kk~kn 0.60 kv~vn 0.09 | gk~kn 0.25 gq~qn 0.19
7 gv~pn -0.35 gq~gk -0.43 gq~rh -0.45 gk~rh 0.31 rh~rw 0.51 rh~rt 0.22 gq~rt -0.33 gk~rt 0.19 | kq~qn 0.38 kk~kn 0.61 kv~vn 0.34 | gk~kn 0.15 gq~qn 0.13
8 gv~pn -0.08 gq~gk -0.25 gq~rh -0.26 gk~rh 0.34 rh~rw 0.15 rh~rt 0.16 gq~rt -0.19 gk~rt -0.05 | kq~qn 0.56 kk~kn 0.54 kv~vn 0.39 | gk~kn 0.11 gq~qn 0.23
9 gv~pn -0.24 gq~gk -0.40 gq~rh -0.12 gk~rh 0.23 rh~rw 0.04 rh~rt 0.07 gq~rt -0.25 gk~rt -0.19 | kq~qn 0.13 kk~kn 0.61 kv~vn 0.50 | gk~kn 0.34 gq~qn 0.13
10 gv~pn -0.09 gq~gk -0.44 gq~rh -0.08 gk~rh 0.13 rh~rw 0.28 rh~rt 0.02 gq~rt -0.37 gk~rt 0.23 | kq~qn 0.18 kk~kn 0.54 kv~vn 0.63 | gk~kn 0.39 gq~qn 0.14
11 gv~pn -0.18 gq~gk -0.38 gq~rh -0.01 gk~rh -0.28 rh~rw 0.12 rh~rt 0.05 gq~rt -0.22 gk~rt 0.14 | kq~qn 0.09 kk~kn 0.64 kv~vn 0.54 | gk~kn 0.09 gq~qn 0.14
12 gv~pn -0.05 gq~gk -0.14 gq~rh -0.04 gk~rh 0.12 rh~rw 0.40 rh~rt 0.04 gq~rt 0.05 gk~rt -0.12 | kq~qn 0.54 kk~kn 0.61 kv~vn 0.63 | gk~kn -0.02 gq~qn -0.15
13 gv~pn -0.12 gq~gk 0.13 gq~rh -0.06 gk~rh 0.01 rh~rw 0.18 rh~rt 0.13 gq~rt -0.11 gk~rt -0.05 | kq~qn 0.37 kk~kn 0.77 kv~vn 0.56 | gk~kn -0.28 gq~qn -0.25
14 gv~pn -0.21 gq~gk -0.26 gq~rh -0.01 gk~rh -0.20 rh~rw 0.47 rh~rt 0.45 gq~rt -0.05 gk~rt -0.13 | kq~qn -0.37 kk~kn 0.57 kv~vn 0.53 | gk~kn -0.07 gq~qn 0.04
15 gv~pn -0.37 gq~gk 0.59 gq~rh -0.12 gk~rh -0.05 rh~rw 0.01 rh~rt 0.06 gq~rt -0.03 gk~rt -0.02 | kq~qn -0.07 kk~kn 0.43 kv~vn 0.49 | gk~kn -0.64 gq~qn -0.24
```

</details>

### Turn 7 · model

Block 14 stands out: its pool_q kernel norms anti-correlate with the Q row norms (−0.37, where other trained blocks are positive). Its pool_q weight also has an unusual mean and max. I'll look at the kernels' spatial structure.

```python
import numpy as np
for b in [1,3,13,14]:
    for k in "qkv":
        K=W[f"blocks.{b}.attn.pool_{k}.pool.weight"].reshape(96,3,3,3)
        print(b,k,"mean kernel (t slices):"); print(K.mean(0).round(3))
        print(" abs-mean:",np.abs(K).mean(0).round(3).reshape(3,9))
```

<details><summary>Sandbox output of code run 7 (5,310 characters)</summary>

```
1 q mean kernel (t slices):
[[[-0.003 -0.002 -0.005]
  [-0.     0.005  0.003]
  [-0.002  0.004 -0.012]]

 [[-0.007 -0.005 -0.006]
  [ 0.014  0.008  0.007]
  [ 0.009  0.02   0.006]]

 [[-0.    -0.004 -0.003]
  [-0.001 -0.008 -0.005]
  [ 0.003  0.004 -0.003]]]
 abs-mean: [[0.037 0.047 0.043 0.049 0.058 0.051 0.038 0.05  0.045]
 [0.067 0.083 0.077 0.083 0.133 0.102 0.069 0.101 0.088]
 [0.044 0.043 0.043 0.047 0.054 0.048 0.042 0.045 0.043]]
1 k mean kernel (t slices):
[[[-0.002  0.002 -0.001]
  [-0.001 -0.006  0.   ]
  [ 0.002 -0.004 -0.009]]

 [[-0.006  0.004  0.004]
  [-0.003 -0.007 -0.002]
  [-0.006 -0.019 -0.012]]

 [[-0.001  0.004 -0.01 ]
  [-0.007 -0.003 -0.008]
  [ 0.004 -0.014 -0.012]]]
 abs-mean: [[0.051 0.049 0.052 0.045 0.05  0.058 0.054 0.057 0.063]
 [0.075 0.062 0.076 0.067 0.06  0.071 0.08  0.079 0.097]
 [0.055 0.042 0.046 0.05  0.054 0.057 0.063 0.054 0.06 ]]
1 v mean kernel (t slices):
[[[-0.012 -0.009 -0.004]
  [-0.001 -0.007 -0.004]
  [-0.004 -0.016 -0.009]]

 [[-0.016 -0.013 -0.012]
  [-0.002 -0.002  0.001]
  [-0.008  0.007  0.009]]

 [[ 0.01  -0.001  0.007]
  [ 0.016  0.002  0.008]
  [ 0.     0.004 -0.005]]]
 abs-mean: [[0.055 0.044 0.055 0.048 0.046 0.057 0.051 0.052 0.056]
 [0.087 0.075 0.113 0.078 0.081 0.104 0.112 0.102 0.136]
 [0.051 0.046 0.053 0.047 0.047 0.048 0.056 0.052 0.058]]
3 q mean kernel (t slices):
[[[-0.005 -0.001 -0.001]
  [-0.009 -0.003 -0.008]
  [-0.017 -0.013 -0.012]]

 [[-0.004  0.005 -0.   ]
  [-0.006 -0.007  0.001]
  [ 0.003  0.007  0.008]]

 [[ 0.004  0.01   0.007]
  [ 0.004  0.002  0.004]
  [ 0.005  0.     0.003]]]
 abs-mean: [[0.039 0.046 0.041 0.043 0.042 0.044 0.043 0.04  0.043]
 [0.081 0.094 0.094 0.092 0.135 0.104 0.092 0.116 0.106]
 [0.043 0.043 0.038 0.038 0.042 0.039 0.042 0.039 0.042]]
3 k mean kernel (t slices):
[[[-0.005  0.005 -0.002]
  [-0.002 -0.001  0.   ]
  [ 0.003  0.001  0.007]]

 [[ 0.005  0.006  0.007]
  [-0.005  0.009  0.02 ]
  [ 0.005  0.011 -0.001]]

 [[ 0.005  0.004  0.004]
  [ 0.003  0.005  0.012]
  [-0.002  0.01   0.012]]]
 abs-mean: [[0.029 0.033 0.034 0.029 0.036 0.046 0.035 0.041 0.055]
 [0.034 0.035 0.055 0.041 0.098 0.124 0.053 0.122 0.169]
 [0.032 0.036 0.039 0.03  0.036 0.046 0.033 0.041 0.055]]
3 v mean kernel (t slices):
[[[-0.005 -0.004 -0.003]
  [ 0.002  0.006  0.008]
  [-0.     0.012  0.011]]

 [[ 0.001 -0.013 -0.012]
  [ 0.005  0.001 -0.005]
  [ 0.004  0.023  0.005]]

 [[ 0.001  0.002  0.004]
  [-0.001 -0.003  0.009]
  [-0.002  0.011  0.012]]]
 abs-mean: [[0.026 0.028 0.031 0.026 0.039 0.037 0.031 0.036 0.046]
 [0.044 0.062 0.074 0.057 0.1   0.124 0.071 0.128 0.181]
 [0.027 0.032 0.03  0.03  0.039 0.038 0.032 0.041 0.042]]
13 q mean kernel (t slices):
[[[-0.021 -0.002 -0.006]
  [-0.017  0.008 -0.014]
  [-0.017 -0.    -0.006]]

 [[-0.002  0.005  0.   ]
  [-0.002  0.01   0.003]
  [ 0.     0.002  0.004]]

 [[-0.014 -0.01  -0.009]
  [-0.008  0.003 -0.013]
  [-0.014 -0.004 -0.01 ]]]
 abs-mean: [[0.05  0.062 0.055 0.049 0.073 0.049 0.052 0.059 0.055]
 [0.055 0.079 0.061 0.054 0.099 0.051 0.066 0.097 0.063]
 [0.047 0.061 0.042 0.052 0.072 0.047 0.044 0.057 0.048]]
13 k mean kernel (t slices):
[[[-0.004 -0.011 -0.004]
  [-0.014 -0.008 -0.01 ]
  [-0.013 -0.005 -0.011]]

 [[-0.001  0.007  0.005]
  [-0.002  0.017  0.016]
  [ 0.004  0.014  0.011]]

 [[-0.007 -0.015 -0.007]
  [-0.009 -0.012 -0.008]
  [-0.006 -0.001 -0.003]]]
 abs-mean: [[0.039 0.052 0.046 0.044 0.066 0.075 0.042 0.071 0.084]
 [0.036 0.037 0.04  0.032 0.091 0.096 0.035 0.092 0.093]
 [0.036 0.065 0.051 0.044 0.064 0.064 0.037 0.076 0.074]]
13 v mean kernel (t slices):
[[[ 0.008  0.009  0.008]
  [ 0.005 -0.01  -0.015]
  [-0.    -0.014 -0.011]]

 [[ 0.     0.004 -0.003]
  [-0.005 -0.023 -0.019]
  [-0.009 -0.025 -0.022]]

 [[ 0.004  0.018  0.011]
  [ 0.012  0.019  0.015]
  [ 0.006  0.01   0.016]]]
 abs-mean: [[0.039 0.053 0.047 0.045 0.07  0.083 0.039 0.079 0.086]
 [0.032 0.032 0.037 0.032 0.116 0.117 0.035 0.112 0.1  ]
 [0.039 0.07  0.058 0.043 0.076 0.069 0.032 0.072 0.083]]
14 q mean kernel (t slices):
[[[ 0.004  0.011  0.013]
  [ 0.002  0.005 -0.004]
  [ 0.003 -0.001 -0.014]]

 [[ 0.017  0.029  0.024]
  [ 0.016  0.04   0.039]
  [ 0.016  0.033  0.024]]

 [[-0.008 -0.005  0.001]
  [-0.006 -0.003  0.003]
  [-0.009  0.01   0.002]]]
 abs-mean: [[0.051 0.04  0.039 0.042 0.048 0.042 0.044 0.045 0.052]
 [0.045 0.073 0.057 0.054 0.116 0.094 0.049 0.096 0.078]
 [0.041 0.033 0.035 0.046 0.044 0.043 0.039 0.047 0.044]]
14 k mean kernel (t slices):
[[[-0.003 -0.003 -0.01 ]
  [-0.001 -0.004 -0.006]
  [-0.    -0.003 -0.004]]

 [[-0.001  0.008 -0.001]
  [ 0.001  0.013 -0.004]
  [-0.006 -0.007 -0.01 ]]

 [[-0.009 -0.003 -0.004]
  [-0.002  0.002  0.001]
  [ 0.005 -0.005 -0.008]]]
 abs-mean: [[0.028 0.039 0.033 0.03  0.052 0.031 0.034 0.038 0.029]
 [0.035 0.087 0.042 0.038 0.149 0.036 0.045 0.101 0.046]
 [0.028 0.04  0.031 0.032 0.079 0.043 0.033 0.043 0.032]]
14 v mean kernel (t slices):
[[[-0.007 -0.008 -0.003]
  [-0.005  0.008 -0.007]
  [-0.002  0.01   0.001]]

 [[-0.007 -0.018 -0.009]
  [-0.005  0.028  0.001]
  [ 0.003  0.041  0.009]]

 [[ 0.003 -0.013 -0.001]
  [-0.003 -0.01  -0.007]
  [-0.002 -0.001  0.004]]]
 abs-mean: [[0.028 0.045 0.025 0.031 0.065 0.029 0.025 0.05  0.026]
 [0.039 0.1   0.045 0.025 0.209 0.032 0.051 0.122 0.057]
 [0.028 0.043 0.028 0.028 0.081 0.042 0.032 0.049 0.03 ]]
```

</details>

### Turn 8 · model

The kernels look structurally plausible. For a more sensitive test, I'll build a per-channel feature table for every block and compute how each pair of features correlates. That lets me flag pairs where one block deviates from the typical pattern.

```python
import numpy as np
from scipy.stats import spearmanr
def chfeat(b):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96; qb=W[p+"qkv.bias"]
    f={}
    for i,n in enumerate("qkv"):
        M=q[i*d:(i+1)*d].reshape(H,96,-1)
        f["r"+n]=np.linalg.norm(M,axis=2).mean(0)
        f["b"+n]=np.abs(qb[i*d:(i+1)*d].reshape(H,96)).mean(0)
        K=W[p+f"pool_{n}.pool.weight"].reshape(96,27)
        f["K"+n]=np.linalg.norm(K,axis=1); f["Kc"+n]=np.abs(K[:,13]); f["Ks"+n]=np.abs(K.sum(1))
        f["g"+n]=np.abs(W[p+f"pool_{n}.norm_act.0.weight"]); f["nb"+n]=np.abs(W[p+f"pool_{n}.norm_act.0.bias"])
    for n in "hwt": f["R"+n]=np.linalg.norm(W[p+f"rel_pos_{n}"],axis=0)
    f["pn"]=np.linalg.norm(W[p+"project.0.weight"].reshape(-1,H,96),axis=0).mean(0)
    return f
names=list(chfeat(0))
allC=np.array([spearmanr(np.array([chfeat(b)[k] for k in names]).T).correlation for b in range(15)])
med=np.median(allC,0); mad=np.median(np.abs(allC-med),0)+0.03
z=(allC-med)/mad
iu=np.triu_indices(len(names),1)
for b in range(15):
    zz=z[b][iu]; idx=np.argsort(-np.abs(zz))[:6]
    print(b," ".join(f"{names[iu[0][i]]}-{names[iu[1][i]]}:{allC[b][iu][i]:.2f}(med {med[iu][i]:.2f})" for i in idx))
```

<details><summary>Sandbox output of code run 8 (2,056 characters)</summary>

```
0 Kq-Kcq:-0.43(med 0.41) Ksq-rk:-0.21(med 0.22) rq-Rw:0.29(med -0.09) nbq-Rw:0.37(med -0.07) gk-pn:0.05(med -0.39) bq-Kcq:-0.33(med -0.00)
1 gq-gk:0.23(med -0.35) gq-rv:-0.33(med -0.01) gk-nbk:-0.27(med 0.17) Ksq-gk:-0.07(med 0.32) gv-Rw:-0.27(med 0.08) gk-nbv:-0.22(med 0.14)
2 Ksq-Kk:-0.09(med 0.22) Kv-gv:0.12(med -0.30) Ksq-Rt:0.40(med 0.15) rk-Kk:0.32(med 0.57) gk-Rt:0.58(med -0.01) gq-Kck:0.10(med -0.14)
3 gq-rv:0.45(med -0.01) gq-Ksv:0.46(med -0.06) gq-gk:0.27(med -0.35) rv-bv:0.48(med 0.08) bq-rk:-0.29(med 0.15) gq-Kv:0.51(med -0.02)
4 Kcq-Kcv:0.49(med 0.08) bk-Kcv:0.40(med 0.12) rk-Kk:0.29(med 0.57) Kcq-gk:0.46(med 0.01) rq-Kck:0.43(med -0.11) Kck-Kcv:0.53(med 0.08)
5 bv-nbv:-0.18(med 0.10) rq-rk:0.39(med -0.03) rq-Kk:0.24(med -0.15) nbq-rv:-0.16(med 0.08) Kcq-gk:0.38(med 0.01) rq-gk:0.36(med -0.17)
6 rv-Kv:0.09(med 0.53) bk-Kv:-0.21(med 0.02) Kck-Rw:-0.13(med 0.06) rv-pn:-0.09(med 0.19) gq-nbq:-0.26(med -0.09) rk-Rt:0.32(med 0.08)
7 rq-Rw:-0.45(med -0.09) gq-nbv:-0.40(med -0.15) Kcq-nbq:0.30(med 0.03) nbv-Rw:0.26(med -0.00) bq-gv:0.10(med -0.06) nbq-rv:-0.11(med 0.08)
8 bq-gq:-0.51(med -0.17) Kq-Ksv:-0.38(med 0.01) rk-Ksk:0.45(med 0.19) gk-pn:-0.70(med -0.39) rq-nbk:-0.30(med -0.01) Kcv-Rh:0.24(med -0.03)
9 Ksq-Rt:-0.12(med 0.15) bk-Kk:0.35(med 0.07) bk-Kck:0.41(med 0.06) nbq-Kk:0.25(med -0.00) rq-Kq:0.13(med 0.47) rq-Rt:0.14(med -0.12)
10 Kv-gv:-0.00(med -0.30) nbq-Kk:0.23(med -0.00) Kcv-Rh:0.25(med -0.03) rq-Kq:0.18(med 0.47) Kk-Rw:0.25(med -0.01) nbk-bv:0.33(med 0.04)
11 nbq-Rh:-0.39(med 0.05) rq-Kq:0.09(med 0.47) nbq-Kk:0.26(med -0.00) bq-Kcq:0.26(med -0.00) Kcq-gv:-0.33(med -0.00) Kk-nbv:0.44(med 0.06)
12 bk-Kcv:-0.15(med 0.12) rv-pn:0.55(med 0.19) Ksk-Rh:-0.17(med 0.13) Kv-pn:0.51(med 0.11) bv-Ksv:-0.13(med 0.13) nbk-Kcv:-0.24(med 0.06)
13 Kq-bk:0.30(med -0.02) Kv-Rt:-0.36(med 0.01) rq-nbv:0.26(med -0.06) gq-gk:0.13(med -0.35) bq-gk:-0.44(med 0.14) bq-bv:-0.25(med 0.13)
14 rq-Kq:-0.37(med 0.47) rq-Kcq:-0.48(med 0.35) Kcq-rv:0.29(med -0.07) Kq-bk:0.23(med -0.02) Kcq-gq:-0.50(med 0.04) Kq-gq:-0.60(med -0.12)
```

</details>

### Turn 9 · model

Block 14 has strong anomalies. Q-row norms anti-correlate with the pool_q kernel (−0.37/−0.48 vs a median of about +0.4), while the kernel and its own norm weight stay mutually consistent. I'll cross-tabulate the Q/K/V row features against the kernels and pool norms, comparing block 14 to the other downsampling blocks.

```python
import numpy as np
from scipy.stats import spearmanr
exec(open.__doc__ and "")  # noop
def rowfeat(b):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    return {n:np.linalg.norm(q[i*d:(i+1)*d].reshape(H,96,-1),axis=2) for i,n in enumerate("qkv")}
for b in [1,2,3,4,12,13,14]:
    p=f"blocks.{b}.attn."
    R=rowfeat(b)
    out=[]
    for n in "qkv":
        for m in "qkv":
            K=np.linalg.norm(W[p+f"pool_{m}.pool.weight"].reshape(96,27),axis=1)
            out.append(f"r{n}-K{m}:{spearmanr(R[n].mean(0),K).correlation:+.2f}")
    print(b," ".join(out))
    # per head
    for n in "qkv":
        K=np.linalg.norm(W[p+f"pool_{n}.pool.weight"].reshape(96,27),axis=1)
        print("   per-head r%s-K%s:"%(n,n),[round(spearmanr(R[n][h],K).correlation,2) for h in range(R[n].shape[0])])
```

<details><summary>Sandbox output of code run 9 (2,712 characters)</summary>

```
1 rq-Kq:+0.47 rq-Kk:-0.14 rq-Kv:+0.15 rk-Kq:-0.07 rk-Kk:+0.59 rk-Kv:+0.00 rv-Kq:+0.25 rv-Kk:-0.05 rv-Kv:+0.67
   per-head rq-Kq: [np.float64(0.5), np.float64(-0.09)]
   per-head rk-Kk: [np.float64(0.53), np.float64(-0.1)]
   per-head rv-Kv: [np.float64(0.68), np.float64(-0.02)]
2 rq-Kq:+0.55 rq-Kk:-0.29 rq-Kv:-0.10 rk-Kq:-0.18 rk-Kk:+0.32 rk-Kv:-0.05 rv-Kq:-0.04 rv-Kk:+0.05 rv-Kv:+0.34
   per-head rq-Kq: [np.float64(0.26), np.float64(0.29)]
   per-head rk-Kk: [np.float64(0.1), np.float64(0.23)]
   per-head rv-Kv: [np.float64(0.37), np.float64(0.16)]
3 rq-Kq:+0.47 rq-Kk:-0.16 rq-Kv:-0.34 rk-Kq:-0.06 rk-Kk:+0.54 rk-Kv:+0.05 rv-Kq:-0.11 rv-Kk:+0.11 rv-Kv:+0.60
   per-head rq-Kq: [np.float64(0.18), np.float64(0.29), np.float64(0.27), np.float64(0.26)]
   per-head rk-Kk: [np.float64(0.19), np.float64(0.05), np.float64(0.32), np.float64(0.29)]
   per-head rv-Kv: [np.float64(0.19), np.float64(0.37), np.float64(0.54), np.float64(0.19)]
4 rq-Kq:+0.50 rq-Kk:+0.09 rq-Kv:+0.05 rk-Kq:+0.22 rk-Kk:+0.29 rk-Kv:-0.15 rv-Kq:-0.08 rv-Kk:-0.17 rv-Kv:+0.18
   per-head rq-Kq: [np.float64(0.37), np.float64(0.15), np.float64(0.02), np.float64(0.32)]
   per-head rk-Kk: [np.float64(0.18), np.float64(0.19), np.float64(0.1), np.float64(0.13)]
   per-head rv-Kv: [np.float64(0.13), np.float64(0.04), np.float64(-0.19), np.float64(0.17)]
12 rq-Kq:+0.54 rq-Kk:+0.03 rq-Kv:+0.05 rk-Kq:+0.01 rk-Kk:+0.61 rk-Kv:-0.02 rv-Kq:-0.00 rv-Kk:-0.06 rv-Kv:+0.63
   per-head rq-Kq: [np.float64(0.28), np.float64(0.23), np.float64(0.33), np.float64(0.42)]
   per-head rk-Kk: [np.float64(0.13), np.float64(0.22), np.float64(0.34), np.float64(0.36)]
   per-head rv-Kv: [np.float64(0.51), np.float64(0.57), np.float64(0.56), np.float64(-0.4)]
13 rq-Kq:+0.37 rq-Kk:-0.04 rq-Kv:+0.06 rk-Kq:+0.28 rk-Kk:+0.77 rk-Kv:-0.05 rv-Kq:+0.02 rv-Kk:+0.04 rv-Kv:+0.56
   per-head rq-Kq: [np.float64(0.22), np.float64(0.29), np.float64(0.29), np.float64(0.11)]
   per-head rk-Kk: [np.float64(0.17), np.float64(0.41), np.float64(0.45), np.float64(0.42)]
   per-head rv-Kv: [np.float64(0.37), np.float64(0.19), np.float64(0.45), np.float64(0.05)]
14 rq-Kq:-0.37 rq-Kk:+0.04 rq-Kv:-0.03 rk-Kq:+0.16 rk-Kk:+0.57 rk-Kv:-0.09 rv-Kq:+0.32 rv-Kk:+0.02 rv-Kv:+0.53
   per-head rq-Kq: [np.float64(-0.4), np.float64(-0.2), np.float64(-0.2), np.float64(-0.22), np.float64(-0.25), np.float64(-0.25), np.float64(-0.35), np.float64(-0.26)]
   per-head rk-Kk: [np.float64(0.26), np.float64(0.48), np.float64(-0.01), np.float64(-0.05), np.float64(0.33), np.float64(0.12), np.float64(0.34), np.float64(0.16)]
   per-head rv-Kv: [np.float64(0.16), np.float64(0.22), np.float64(0.19), np.float64(0.31), np.float64(0.26), np.float64(0.41), np.float64(0.24), np.float64(0.23)]
```

</details>

### Turn 10 · model

Every Q head in block 14 is negatively correlated with the pool_q kernel norm. A random permutation would give about 0, not a consistent negative, so this suggests a structured per-channel change. I'll look at the per-channel kernel norm distribution and its relation to rq and gq.

```python
import numpy as np
from scipy.stats import spearmanr
for b in [1,3,12,13,14]:
    p=f"blocks.{b}.attn."
    K=W[p+"pool_q.pool.weight"].reshape(96,27)
    kn=np.linalg.norm(K,axis=1)
    print(b,"Kq chan norms pct",np.percentile(kn,[0,10,25,50,75,90,100]).round(3), "Kk",np.percentile(np.linalg.norm(W[p+"pool_k.pool.weight"].reshape(96,27),axis=1),[0,50,100]).round(3))
p="blocks.14.attn."
K=W[p+"pool_q.pool.weight"].reshape(96,27); kn=np.linalg.norm(K,axis=1)
q=W[p+"qkv.weight"][:768].reshape(8,96,-1); rq=np.linalg.norm(q,axis=2).mean(0)
g=W[p+"pool_q.norm_act.0.weight"]; nb=W[p+"pool_q.norm_act.0.bias"]
o=np.argsort(kn)
print(np.c_[kn[o],rq[o],g[o],nb[o],K[o].sum(1),K[o][:,13]].round(3))
```

<details><summary>Sandbox output of code run 10 (7,063 characters)</summary>

```
1 Kq chan norms pct [0.235 0.336 0.377 0.408 0.458 0.511 0.644] Kk [0.209 0.383 0.729]
3 Kq chan norms pct [0.204 0.321 0.364 0.404 0.447 0.539 0.672] Kk [0.242 0.372 0.573]
12 Kq chan norms pct [0.188 0.269 0.31  0.37  0.412 0.454 1.687] Kk [0.217 0.372 0.826]
13 Kq chan norms pct [0.173 0.275 0.31  0.371 0.426 0.487 1.383] Kk [0.2   0.348 0.7  ]
14 Kq chan norms pct [0.164 0.199 0.216 0.262 0.319 0.684 1.765] Kk [0.191 0.321 0.732]
[[ 1.640e-01  1.720e+00  4.640e-01  9.900e-02 -2.150e-01 -1.000e-03]
 [ 1.640e-01  1.726e+00  6.340e-01  6.400e-02  9.000e-03  2.600e-02]
 [ 1.650e-01  1.871e+00  6.510e-01 -6.900e-02  1.520e-01 -2.000e-02]
 [ 1.650e-01  1.868e+00  4.050e-01 -1.210e-01  1.140e-01 -8.000e-03]
 [ 1.790e-01  2.096e+00  3.080e-01 -1.000e-03  4.480e-01  4.700e-02]
 [ 1.890e-01  1.771e+00  6.920e-01  5.300e-02 -2.960e-01 -1.400e-02]
 [ 1.930e-01  1.736e+00  3.860e-01 -2.500e-02  2.170e-01  4.200e-02]
 [ 1.940e-01  1.690e+00  5.860e-01 -7.100e-02  1.210e-01  4.600e-02]
 [ 1.980e-01  1.771e+00  4.490e-01 -8.100e-02 -1.320e-01 -6.100e-02]
 [ 1.980e-01  1.664e+00  5.490e-01 -2.800e-02  3.820e-01  4.000e-03]
 [ 2.010e-01  1.949e+00  4.420e-01  7.100e-02  1.580e-01  1.100e-02]
 [ 2.010e-01  1.731e+00  4.540e-01  1.050e-01 -5.230e-01 -4.800e-02]
 [ 2.020e-01  1.681e+00  5.620e-01  1.270e-01  2.520e-01  5.400e-02]
 [ 2.020e-01  1.821e+00  3.100e-01  9.000e-03  2.300e-01  7.000e-03]
 [ 2.030e-01  1.722e+00  6.500e-01 -6.200e-02 -1.960e-01  6.300e-02]
 [ 2.030e-01  1.717e+00  6.280e-01 -1.180e-01  2.250e-01 -2.300e-02]
 [ 2.040e-01  1.764e+00  4.730e-01 -1.310e-01  3.720e-01  1.120e-01]
 [ 2.050e-01  1.682e+00  5.460e-01  7.100e-02 -4.000e-02  2.700e-02]
 [ 2.080e-01  1.677e+00  3.950e-01 -3.600e-02 -4.420e-01 -4.400e-02]
 [ 2.120e-01  1.665e+00  6.170e-01 -7.700e-02 -3.330e-01 -9.000e-03]
 [ 2.130e-01  1.746e+00  4.590e-01  3.800e-02 -3.600e-02  3.100e-02]
 [ 2.130e-01  2.091e+00  3.070e-01 -7.500e-02  8.400e-02 -4.000e-03]
 [ 2.150e-01  1.677e+00  7.040e-01  1.000e-02  1.380e-01 -3.400e-02]
 [ 2.160e-01  1.822e+00  3.390e-01 -3.100e-02 -5.900e-02  3.800e-02]
 [ 2.160e-01  1.709e+00  5.680e-01  4.600e-02  1.390e-01  4.200e-02]
 [ 2.160e-01  1.700e+00  4.740e-01  5.700e-02  4.180e-01  2.900e-02]
 [ 2.170e-01  1.710e+00  5.290e-01  9.800e-02  3.960e-01  1.600e-02]
 [ 2.180e-01  1.703e+00  6.590e-01  2.100e-02  3.110e-01  5.000e-03]
 [ 2.210e-01  1.753e+00  3.120e-01 -3.300e-02 -6.940e-01 -1.210e-01]
 [ 2.220e-01  1.756e+00  3.790e-01  9.100e-02  2.260e-01  4.000e-03]
 [ 2.240e-01  1.768e+00  4.000e-01  7.000e-03  2.800e-01  4.400e-02]
 [ 2.250e-01  1.875e+00  4.070e-01  1.130e-01 -6.700e-02  3.300e-02]
 [ 2.250e-01  1.661e+00  3.410e-01 -7.000e-03  7.070e-01  1.140e-01]
 [ 2.270e-01  1.714e+00  1.970e-01 -4.800e-02  3.400e-02  2.000e-02]
 [ 2.340e-01  1.760e+00  5.270e-01 -3.900e-02  2.060e-01  1.300e-02]
 [ 2.370e-01  1.666e+00  3.600e-01 -2.600e-02  5.060e-01  6.500e-02]
 [ 2.410e-01  1.793e+00  2.720e-01 -1.730e-01 -6.770e-01 -9.200e-02]
 [ 2.420e-01  1.643e+00  3.640e-01 -6.900e-02  5.050e-01  7.300e-02]
 [ 2.420e-01  1.740e+00  5.220e-01  8.000e-03 -3.280e-01 -6.100e-02]
 [ 2.440e-01  1.641e+00  5.230e-01  9.800e-02  1.120e-01 -7.600e-02]
 [ 2.510e-01  1.949e+00  4.250e-01 -1.950e-01 -1.760e-01  7.900e-02]
 [ 2.510e-01  1.661e+00  5.320e-01 -8.700e-02  6.250e-01  1.170e-01]
 [ 2.540e-01  1.722e+00  6.440e-01 -1.440e-01  1.670e-01 -1.400e-02]
 [ 2.560e-01  1.701e+00  1.960e-01 -8.000e-03  1.850e-01  3.200e-02]
 [ 2.560e-01  1.665e+00  5.370e-01 -3.700e-02  1.430e-01 -2.100e-02]
 [ 2.580e-01  1.696e+00  5.040e-01 -6.300e-02  4.810e-01  5.400e-02]
 [ 2.590e-01  1.777e+00  1.140e-01  6.600e-02 -4.770e-01  2.100e-02]
 [ 2.610e-01  1.734e+00  6.250e-01 -2.070e-01  6.700e-02 -7.200e-02]
 [ 2.620e-01  1.705e+00  8.000e-01 -3.000e-02  1.150e-01 -1.000e-03]
 [ 2.620e-01  2.169e+00  1.990e-01 -1.100e-02  1.590e-01  1.500e-02]
 [ 2.630e-01  1.762e+00  1.830e-01 -2.500e-02  9.880e-01  5.900e-02]
 [ 2.650e-01  1.709e+00  3.400e-01 -1.400e-02 -2.350e-01  4.700e-02]
 [ 2.690e-01  1.806e+00  3.410e-01 -5.200e-02 -2.270e-01 -1.000e-03]
 [ 2.690e-01  1.790e+00  4.640e-01  9.300e-02  2.260e-01 -3.200e-02]
 [ 2.720e-01  1.703e+00  6.050e-01 -3.500e-02 -8.900e-02 -9.000e-03]
 [ 2.750e-01  1.739e+00  3.820e-01 -1.020e-01  6.800e-02  1.260e-01]
 [ 2.780e-01  1.809e+00  4.580e-01 -1.090e-01  3.050e-01 -3.600e-02]
 [ 2.830e-01  1.776e+00  3.500e-01  4.800e-02  3.180e-01  4.400e-02]
 [ 2.840e-01  1.930e+00  2.130e-01  9.200e-02  3.920e-01  1.070e-01]
 [ 2.840e-01  1.656e+00  5.590e-01 -7.600e-02  7.620e-01  3.600e-02]
 [ 2.870e-01  1.757e+00  3.400e-01 -6.100e-02  1.670e-01  6.100e-02]
 [ 2.910e-01  1.858e+00  3.320e-01 -7.400e-02  4.320e-01  9.000e-03]
 [ 2.950e-01  1.792e+00  4.810e-01  1.840e-01  4.320e-01  4.100e-02]
 [ 2.960e-01  2.024e+00  1.400e-01  5.100e-02  2.490e-01  7.100e-02]
 [ 2.970e-01  1.676e+00  4.180e-01 -1.170e-01 -3.130e-01 -8.800e-02]
 [ 2.970e-01  1.816e+00  3.430e-01 -8.100e-02 -4.200e-02 -4.400e-02]
 [ 2.990e-01  1.691e+00  6.170e-01 -4.100e-02  8.400e-02 -7.300e-02]
 [ 2.990e-01  1.910e+00  2.530e-01 -1.740e-01 -3.550e-01  3.500e-02]
 [ 3.010e-01  1.766e+00  3.940e-01  2.100e-02 -3.100e-02 -1.300e-02]
 [ 3.070e-01  1.668e+00  1.500e-01 -7.400e-02 -8.770e-01 -7.900e-02]
 [ 3.120e-01  1.956e+00  2.440e-01 -2.500e-02  5.310e-01 -2.300e-02]
 [ 3.150e-01  1.730e+00  2.700e-01  1.820e-01 -1.240e-01  6.400e-02]
 [ 3.300e-01  1.593e+00  2.450e-01 -2.660e-01 -1.277e+00 -6.500e-02]
 [ 3.360e-01  1.644e+00  3.640e-01  8.800e-02 -5.650e-01 -1.360e-01]
 [ 3.630e-01  1.638e+00  5.330e-01 -4.080e-01 -1.047e+00  1.450e-01]
 [ 3.710e-01  1.832e+00  3.890e-01  8.500e-02  5.640e-01  1.780e-01]
 [ 3.720e-01  1.817e+00  3.990e-01 -0.000e+00 -7.060e-01  9.900e-02]
 [ 3.750e-01  1.663e+00  1.930e-01 -3.500e-02  7.240e-01  1.970e-01]
 [ 3.880e-01  1.554e+00  1.263e+00 -1.560e-01 -6.020e-01 -2.640e-01]
 [ 4.410e-01  1.652e+00  1.980e-01 -5.040e-01  1.761e+00  1.530e-01]
 [ 4.830e-01  1.749e+00  1.880e-01  8.700e-02  8.680e-01  2.000e-01]
 [ 4.870e-01  1.643e+00  3.300e-01  5.540e-01  1.165e+00  1.960e-01]
 [ 5.100e-01  1.659e+00  8.900e-02 -5.200e-02  1.843e+00  1.850e-01]
 [ 5.550e-01  1.683e+00  4.600e-02 -4.080e-01 -2.178e+00 -2.250e-01]
 [ 6.190e-01  1.675e+00  2.200e-01  6.540e-01  2.124e+00  3.120e-01]
 [ 6.670e-01  1.661e+00  6.400e-02 -3.280e-01  2.488e+00  2.850e-01]
 [ 7.010e-01  1.593e+00 -3.500e-02  4.890e-01  2.711e+00  2.840e-01]
 [ 7.740e-01  1.606e+00 -1.600e-02 -8.100e-02 -1.979e+00 -3.950e-01]
 [ 7.990e-01  1.540e+00  1.830e-01 -6.000e-03 -1.961e+00 -4.400e-01]
 [ 8.070e-01  1.593e+00  7.300e-02 -5.400e-02  2.530e+00  3.710e-01]
 [ 8.290e-01  1.585e+00  1.920e-01 -1.230e-01 -1.188e+00 -4.530e-01]
 [ 1.014e+00  1.687e+00  8.600e-02  1.270e-01 -2.834e+00 -5.640e-01]
 [ 1.071e+00  1.817e+00 -1.080e-01 -5.620e-01  3.708e+00  4.740e-01]
 [ 1.118e+00  1.588e+00  3.280e-01  4.800e-02  2.368e+00  6.210e-01]
 [ 1.535e+00  1.620e+00  1.540e-01  3.500e-02  3.789e+00  8.150e-01]
 [ 1.765e+00  1.530e+00  1.010e-01  7.200e-02  4.313e+00  9.820e-01]]
```

</details>

### Turn 11 · model

Block 14's pool_q has a handful of DC-dominated, large-norm channels with small g. Blocks 12–13 show similar max channel norms, so this may be natural. I'll set it aside for now and examine conv_proj (color and temporal structure), the final norm, and the head.

```python
import numpy as np
C=W["conv_proj.weight"]
print("per color channel norm",[np.linalg.norm(C[:,i]) for i in range(3)])
print("corr between colors",np.corrcoef(C[:,0].ravel(),C[:,1].ravel())[0,1],np.corrcoef(C[:,0].ravel(),C[:,2].ravel())[0,1],np.corrcoef(C[:,1].ravel(),C[:,2].ravel())[0,1])
print("per t slice norm",[np.linalg.norm(C[:,:,t]) for t in range(3)])
S=C.sum(1) # (96,3,7,7)
print("t-slice corr", np.corrcoef(S[:,0].ravel(),S[:,2].ravel())[0,1], np.corrcoef(S[:,0].ravel(),S[:,1].ravel())[0,1])
# spatial smoothness
print("abs mean spatial", np.abs(S).mean((0,1)).round(3))
print("h-flip corr",np.corrcoef(S.ravel(),S[:,:,::-1].ravel())[0,1],"w-flip",np.corrcoef(S.ravel(),S[:,:,:,::-1].ravel())[0,1])
H=W["head.1.weight"]; s=np.linalg.svd(H,compute_uv=False); print("head sv",s[:5].round(3),s[-5:].round(3))
print("head col norm corr with norm.weight",np.corrcoef(np.linalg.norm(H,axis=0),W["norm.weight"])[0,1])
```

<details><summary>Sandbox output of code run 11 (824 characters)</summary>

```
per color channel norm [np.float32(7.8938437), np.float32(8.981623), np.float32(7.75554)]
corr between colors 0.5699599730230367 0.48132592290728826 0.6947283146172681
per t slice norm [np.float32(3.3809626), np.float32(6.46695), np.float32(12.242481)]
t-slice corr 0.00219784157674558 0.12106596079011463
abs mean spatial [[0.056 0.055 0.063 0.076 0.07  0.081 0.071]
 [0.063 0.069 0.075 0.097 0.105 0.099 0.09 ]
 [0.071 0.081 0.109 0.131 0.126 0.137 0.111]
 [0.079 0.112 0.129 0.202 0.21  0.178 0.159]
 [0.08  0.113 0.132 0.202 0.191 0.179 0.152]
 [0.069 0.099 0.118 0.192 0.17  0.168 0.136]
 [0.076 0.087 0.11  0.15  0.161 0.138 0.12 ]]
h-flip corr 0.24707694446393155 w-flip 0.2417945320390562
head sv [5.503 5.461 5.098 4.965 4.82 ] [0.097 0.094 0.09  0.088 0.085]
head col norm corr with norm.weight 0.6070615176135629
```

</details>

### Turn 12 · model

conv_proj has strongly asymmetric temporal slice norms (3.4 / 6.5 / 12.2), which is suspicious. I'll look per output channel and per slice.

```python
import numpy as np
C=W["conv_proj.weight"]
n=np.linalg.norm(C.reshape(96,3,3,-1),axis=(1,3))  # (96, t)
print("per-channel slice norms pct t0",np.percentile(n[:,0],[0,25,50,75,100]).round(3))
print("t1",np.percentile(n[:,1],[0,25,50,75,100]).round(3))
print("t2",np.percentile(n[:,2],[0,25,50,75,100]).round(3))
r=n[:,2]/n[:,0]; print("ratio t2/t0 pct",np.percentile(r,[0,10,25,50,75,90,100]).round(2))
r=n[:,1]/n[:,0]; print("ratio t1/t0 pct",np.percentile(r,[0,10,25,50,75,90,100]).round(2))
for t in range(3):
    print("t",t,"abs mean spatial"); print(np.abs(C[:,:,t]).mean((0,1)).round(3))
    print(" mean", C[:,:,t].mean().round(4), "std",C[:,:,t].std().round(4))
```

<details><summary>Sandbox output of code run 12 (1,319 characters)</summary>

```
per-channel slice norms pct t0 [0.156 0.289 0.327 0.38  0.563]
t1 [0.179 0.563 0.645 0.726 1.231]
t2 [0.41  1.062 1.279 1.415 1.609]
ratio t2/t0 pct [1.82 2.46 3.   3.76 4.34 5.05 7.99]
ratio t1/t0 pct [0.8  1.35 1.7  1.92 2.23 2.72 3.7 ]
t 0 abs mean spatial
[[0.016 0.015 0.015 0.018 0.017 0.018 0.021]
 [0.017 0.017 0.017 0.019 0.018 0.016 0.019]
 [0.018 0.019 0.016 0.022 0.021 0.022 0.023]
 [0.017 0.02  0.018 0.028 0.034 0.033 0.028]
 [0.016 0.02  0.019 0.03  0.032 0.03  0.027]
 [0.017 0.02  0.018 0.032 0.032 0.027 0.024]
 [0.016 0.018 0.02  0.03  0.028 0.025 0.026]]
 mean 0.0 std 0.0285
t 1 abs mean spatial
[[0.025 0.024 0.024 0.03  0.028 0.031 0.027]
 [0.027 0.026 0.032 0.033 0.042 0.039 0.036]
 [0.024 0.026 0.041 0.044 0.045 0.044 0.043]
 [0.032 0.035 0.039 0.068 0.067 0.062 0.056]
 [0.033 0.037 0.043 0.064 0.061 0.059 0.057]
 [0.027 0.031 0.036 0.064 0.055 0.053 0.044]
 [0.032 0.034 0.037 0.052 0.053 0.048 0.051]]
 mean -0.0002 std 0.0544
t 2 abs mean spatial
[[0.032 0.03  0.037 0.051 0.048 0.048 0.042]
 [0.032 0.039 0.042 0.068 0.066 0.064 0.056]
 [0.042 0.051 0.068 0.084 0.079 0.084 0.066]
 [0.051 0.077 0.088 0.124 0.128 0.107 0.102]
 [0.054 0.075 0.082 0.128 0.127 0.126 0.098]
 [0.05  0.07  0.081 0.123 0.123 0.122 0.096]
 [0.047 0.057 0.073 0.098 0.112 0.095 0.071]]
 mean 0.0024 std 0.103
```

</details>

### Turn 13 · model

Per-channel t2/t0 ratios vary widely (1.8–8), so this isn't a constant-factor scaling. It could well be learned. Back to block 14's Q/pool_q inconsistency: I'll check whether channels with large DC-like kernels in blocks 12–13 also have low Q-row norms.

```python
import numpy as np
from scipy.stats import spearmanr
for b in [4,8,12,13,14]:
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    rq=np.linalg.norm(q[:d].reshape(H,96,-1),axis=2).mean(0)
    K=W[p+"pool_q.pool.weight"].reshape(96,27); kn=np.linalg.norm(K,axis=1); ks=np.abs(K.sum(1))
    g=np.abs(W[p+"pool_q.norm_act.0.weight"])
    big=kn>np.percentile(kn,85)
    print(b,"rq big-kernel %.3f rest %.3f | g big %.3f rest %.3f | rq pct"%(rq[big].mean(),rq[~big].mean(),g[big].mean(),g[~big].mean()),
          np.percentile(rq,[0,25,50,75,100]).round(2),
          "corr rq-kn excluding big %.2f"%spearmanr(rq[~big],kn[~big]).correlation,
          "rq*kn vs g %.2f"%spearmanr(rq*kn,g).correlation)
```

<details><summary>Sandbox output of code run 13 (708 characters)</summary>

```
4 rq big-kernel 1.701 rest 1.654 | g big 0.289 rest 0.471 | rq pct [1.49 1.62 1.66 1.7  1.93] corr rq-kn excluding big 0.49 rq*kn vs g -0.08
8 rq big-kernel 1.754 rest 1.684 | g big 0.441 rest 0.459 | rq pct [1.57 1.65 1.69 1.74 1.98] corr rq-kn excluding big 0.48 rq*kn vs g 0.14
12 rq big-kernel 1.730 rest 1.675 | g big 0.481 rest 0.635 | rq pct [1.51 1.66 1.68 1.71 1.83] corr rq-kn excluding big 0.44 rq*kn vs g -0.09
13 rq big-kernel 1.746 rest 1.710 | g big 0.534 rest 0.668 | rq pct [1.48 1.67 1.7  1.74 2.05] corr rq-kn excluding big 0.49 rq*kn vs g -0.54
14 rq big-kernel 1.632 rest 1.759 | g big 0.135 rest 0.433 | rq pct [1.53 1.67 1.72 1.78 2.17] corr rq-kn excluding big -0.09 rq*kn vs g -0.66
```

</details>

### Turn 14 · model

In block 14, even excluding the big channels, rq vs the kernel is about −0.09, against ≈+0.48 elsewhere. The Q rows look decoupled from pool_q. I'll test structured permutations of Q's head-dim channels (reverse, rolls, head/channel transpose) to see if any restores the correlation, and do the same check on the pool norm parameters.

```python
import numpy as np
from scipy.stats import spearmanr
p="blocks.14.attn."
q=W[p+"qkv.weight"]; d=768; H=8
Q=q[:d]; K=q[d:2*d]; V=q[2*d:]
kn=np.linalg.norm(W[p+"pool_q.pool.weight"].reshape(96,27),axis=1)
def score(M,kn):
    r=np.linalg.norm(M.reshape(H,96,-1),axis=2)
    return spearmanr(r.mean(0),kn).correlation, [round(spearmanr(r[h],kn).correlation,2) for h in range(H)]
print("orig",score(Q,kn))
print("transposed layout",score(Q.reshape(96,H,-1).transpose(1,0,2).reshape(d,-1),kn))
print("reverse",score(Q.reshape(H,96,-1)[:,::-1].reshape(d,-1),kn))
best=[]
for s in range(1,96):
    best.append((score(np.roll(Q.reshape(H,96,-1),s,axis=1).reshape(d,-1),kn)[0],s))
print("best roll",sorted(best)[-3:])
# other kernels
for m in "kv":
    print(m, "Q vs K%s"%m, score(Q,np.linalg.norm(W[p+f"pool_{m}.pool.weight"].reshape(96,27),axis=1))[0])
# per-head row norms correlation between heads (natural: rows of same channel across heads correlate?)
for nm,M in [("Q",Q),("K",K),("V",V)]:
    r=np.linalg.norm(M.reshape(H,96,-1),axis=2)
    cc=np.corrcoef(r); print(nm,"mean inter-head corr of row norms %.3f"%cc[np.triu_indices(H,1)].mean())
```

<details><summary>Sandbox output of code run 14 (907 characters)</summary>

```
orig (np.float64(-0.3715138361367336), [np.float64(-0.4), np.float64(-0.2), np.float64(-0.2), np.float64(-0.22), np.float64(-0.25), np.float64(-0.25), np.float64(-0.35), np.float64(-0.26)])
transposed layout (np.float64(-0.05514107433532285), [np.float64(-0.05), np.float64(-0.11), np.float64(-0.08), np.float64(0.11), np.float64(-0.06), np.float64(-0.05), np.float64(-0.03), np.float64(0.09)])
reverse (np.float64(-0.09247151383613673), [np.float64(0.02), np.float64(-0.04), np.float64(-0.04), np.float64(-0.08), np.float64(-0.06), np.float64(-0.09), np.float64(0.08), np.float64(-0.06)])
best roll [(np.float64(0.14305480195333695), 37), (np.float64(0.17093054801953336), 14), (np.float64(0.18266413456321218), 79)]
k Q vs Kk 0.043068366793271834
v Q vs Kv -0.032311448724905045
Q mean inter-head corr of row norms 0.563
K mean inter-head corr of row norms 0.044
V mean inter-head corr of row norms 0.115
```

</details>

### Turn 15 · model

Block 14's Q rows have a strong per-channel norm profile shared across heads (inter-head correlation 0.56, vs 0.04 for K and 0.12 for V), and that profile is inverted relative to the pool_q kernel. I'll check whether that shared profile appears in other blocks too.

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(1,16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    out=[]
    for i,nm in enumerate("QKV"):
        r=np.linalg.norm(q[i*d:(i+1)*d].reshape(H,96,-1),axis=2)
        cc=np.corrcoef(r); out.append("%s %.3f"%(nm,cc[np.triu_indices(H,1)].mean()))
        b_=q
    qb=W[p+"qkv.bias"]
    bb=[np.corrcoef(np.abs(qb[i*d:(i+1)*d].reshape(H,96)))[np.triu_indices(H,1)].mean() for i in range(3)]
    print(b," ".join(out)," bias interhead",np.round(bb,3))
```

<details><summary>Sandbox output of code run 15 (960 characters)</summary>

```
1 Q -0.332 K -0.538 V -0.221  bias interhead [0.549 0.112 0.318]
2 Q -0.370 K -0.156 V -0.382  bias interhead [0.44  0.132 0.151]
3 Q 0.392 K -0.155 V 0.038  bias interhead [0.411 0.265 0.222]
4 Q 0.010 K 0.095 V -0.013  bias interhead [0.368 0.206 0.256]
5 Q -0.035 K -0.009 V 0.075  bias interhead [0.452 0.308 0.653]
6 Q 0.279 K -0.084 V 0.003  bias interhead [0.317 0.13  0.321]
7 Q 0.025 K -0.053 V 0.055  bias interhead [0.374 0.187 0.488]
8 Q 0.074 K -0.134 V -0.116  bias interhead [0.558 0.157 0.551]
9 Q 0.074 K 0.072 V -0.068  bias interhead [ 0.578 -0.021  0.664]
10 Q 0.018 K -0.093 V -0.077  bias interhead [0.687 0.141 0.739]
11 Q -0.043 K 0.065 V 0.005  bias interhead [0.675 0.101 0.777]
12 Q 0.147 K -0.075 V -0.034  bias interhead [0.716 0.298 0.864]
13 Q 0.400 K -0.011 V 0.013  bias interhead [0.722 0.33  0.655]
14 Q 0.563 K 0.044 V 0.115  bias interhead [0.484 0.289 0.116]
15 Q 0.576 K 0.489 V 0.373  bias interhead [0.338 0.434 0.071]
```

</details>

### Turn 16 · model

That signal may be natural, since block 14's pooling config is unique. A sharper detector: in rel_pos tables, some indices are never used given the q/k sizes, and those rows should be near init or decayed. For example, blocks 4–13 (q14/k7) never use index 26, and block 0 never uses 104–110. I'll check row norms per index.

```python
import numpy as np
for b in range(16):
    for k in "hw":
        R=W[f"blocks.{b}.attn.rel_pos_{k}"]; n=np.linalg.norm(R,axis=1)
        print(b,k,len(n),"first3",n[:3].round(3),"last8",n[-8:].round(3),"median %.3f"%np.median(n))
```

<details><summary>Sandbox output of code run 16 (3,244 characters)</summary>

```
0 h 111 first3 [1.251 0.756 0.738] last8 [1.218 0.251 0.241 0.209 0.249 0.251 0.278 0.28 ] median 0.621
0 w 111 first3 [1.594 0.613 0.762] last8 [1.199 0.257 0.248 0.267 0.246 0.219 0.238 0.249] median 0.604
1 h 55 first3 [0.947 1.155 0.788] last8 [0.885 0.664 0.913 0.742 0.809 0.747 1.044 0.314] median 0.793
1 w 55 first3 [0.889 0.776 0.884] last8 [0.778 0.706 0.835 0.754 0.808 0.904 0.832 0.281] median 0.732
2 h 55 first3 [1.062 1.097 1.   ] last8 [1.317 0.991 0.869 1.131 1.323 0.356 0.327 0.39 ] median 0.888
2 w 55 first3 [1.081 1.006 1.013] last8 [1.107 0.984 0.883 1.021 1.222 0.349 0.321 0.313] median 0.855
3 h 27 first3 [1.394 1.9   1.869] last8 [1.727 1.839 1.973 2.035 1.938 1.819 1.784 1.48 ] median 1.705
3 w 27 first3 [1.307 1.489 1.637] last8 [1.269 1.524 1.38  1.234 1.207 1.353 1.328 1.351] median 1.380
4 h 27 first3 [1.316 1.245 1.212] last8 [1.176 1.087 1.193 1.169 1.283 1.114 1.149 0.435] median 1.149
4 w 27 first3 [1.172 1.07  1.268] last8 [1.031 1.088 0.889 0.963 1.122 1.162 1.111 0.42 ] median 1.100
5 h 27 first3 [1.432 1.782 1.88 ] last8 [1.906 1.962 2.156 1.854 1.876 1.824 1.691 0.603] median 1.674
5 w 27 first3 [1.298 1.209 1.331] last8 [1.496 1.481 1.349 1.31  1.239 1.24  1.459 0.433] median 1.349
6 h 27 first3 [1.625 1.555 1.497] last8 [1.594 1.544 1.59  1.392 1.494 1.478 1.458 0.696] median 1.497
6 w 27 first3 [1.618 1.371 1.351] last8 [1.411 1.337 1.233 1.317 1.396 1.475 1.402 0.552] median 1.469
7 h 27 first3 [1.527 1.516 1.454] last8 [1.412 1.487 1.474 1.419 1.386 1.508 1.454 0.563] median 1.454
7 w 27 first3 [1.475 1.262 1.59 ] last8 [1.527 1.538 1.377 1.545 1.577 1.439 1.404 0.536] median 1.545
8 h 27 first3 [1.786 1.718 1.825] last8 [1.207 1.497 1.573 1.607 1.498 1.601 1.634 0.567] median 1.497
8 w 27 first3 [1.657 1.42  1.551] last8 [1.469 1.4   1.092 1.42  1.309 1.249 1.305 0.531] median 1.420
9 h 27 first3 [1.384 1.315 1.272] last8 [1.166 1.173 1.208 1.258 1.293 1.363 1.415 0.462] median 1.253
9 w 27 first3 [1.313 1.263 1.378] last8 [1.285 1.086 1.22  1.269 1.254 1.357 1.306 0.457] median 1.260
10 h 27 first3 [1.241 1.558 1.659] last8 [1.286 1.168 1.172 1.352 1.248 1.42  1.48  0.508] median 1.352
10 w 27 first3 [1.546 1.525 1.632] last8 [1.002 1.24  1.357 1.44  1.678 1.459 1.755 0.452] median 1.240
11 h 27 first3 [0.879 0.979 0.827] last8 [0.764 0.843 0.873 0.828 0.93  0.883 0.975 0.4  ] median 0.958
11 w 27 first3 [1.558 1.527 1.213] last8 [0.927 1.011 1.114 1.019 1.182 1.398 1.204 0.391] median 1.141
12 h 27 first3 [1.069 1.003 0.982] last8 [0.872 0.963 0.997 0.872 0.877 1.043 1.037 0.376] median 0.982
12 w 27 first3 [1.148 0.968 0.866] last8 [0.89  0.911 1.034 0.897 0.953 0.805 1.034 0.354] median 0.908
13 h 27 first3 [0.863 0.959 0.891] last8 [0.989 0.874 0.982 0.98  0.963 0.895 1.089 0.362] median 0.946
13 w 27 first3 [0.866 1.283 1.146] last8 [0.878 0.87  1.025 0.766 0.899 0.876 1.046 0.36 ] median 0.894
14 h 27 first3 [1.16  0.926 1.238] last8 [1.144 1.09  1.061 0.967 1.015 1.064 1.363 0.368] median 1.025
14 w 27 first3 [1.175 0.969 1.219] last8 [0.884 0.929 0.942 0.808 1.249 1.038 1.404 0.42 ] median 0.969
15 h 13 first3 [0. 0. 0.] last8 [0. 0. 0. 0. 0. 0. 0. 0.] median 0.000
15 w 13 first3 [0. 0. 0.] last8 [0. 0. 0. 0. 0. 0. 0. 0.] median 0.000
```

</details>

### Turn 17 · model

The unused-index pattern matches the expected geometry in every block, so no rel_pos table is flipped or shuffled. Next, I'll test whether any pool kernel was swapped between blocks. All pool kernels share the shape (96,1,3,3,3), so I'll correlate every block's Q/K/V row-norm profile against every block's pool_q/k/v kernel norms.

```python
import numpy as np
from scipy.stats import spearmanr
prof={}; kern={}
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    for i,n in enumerate("qkv"):
        prof[(b,n)]=np.linalg.norm(q[i*d:(i+1)*d].reshape(H,96,-1),axis=2).mean(0)
        kern[(b,n)]=np.linalg.norm(W[p+f"pool_{n}.pool.weight"].reshape(96,27),axis=1)
for n in "qkv":
    print("rows",n,"vs kernels pool_q/k/v of each block: best matches")
    for a in range(16):
        sc=[(spearmanr(prof[(a,n)],kern[(b,m)]).correlation,b,m) for b in range(16) for m in "qkv"]
        sc.sort(reverse=True)
        own=[s for s in sc if s[1]==a and s[2]==n][0][0]
        print("  ",a,"own %.2f"%own,"top:",[(round(s[0],2),s[1],s[2]) for s in sc[:3]])
```

<details><summary>Sandbox output of code run 17 (5,225 characters)</summary>

```
rows q vs kernels pool_q/k/v of each block: best matches
   0 own 0.68 top: [(np.float64(0.68), 0, 'q'), (np.float64(0.15), 15, 'q'), (np.float64(0.15), 15, 'v')]
   1 own 0.47 top: [(np.float64(0.47), 1, 'q'), (np.float64(0.26), 3, 'k'), (np.float64(0.21), 8, 'v')]
   2 own 0.55 top: [(np.float64(0.55), 2, 'q'), (np.float64(0.2), 15, 'q'), (np.float64(0.17), 12, 'q')]
   3 own 0.47 top: [(np.float64(0.47), 3, 'q'), (np.float64(0.3), 1, 'k'), (np.float64(0.18), 4, 'q')]
   4 own 0.50 top: [(np.float64(0.5), 4, 'q'), (np.float64(0.23), 2, 'q'), (np.float64(0.19), 12, 'q')]
   5 own 0.49 top: [(np.float64(0.49), 5, 'q'), (np.float64(0.24), 5, 'k'), (np.float64(0.22), 14, 'q')]
   6 own 0.47 top: [(np.float64(0.47), 6, 'q'), (np.float64(0.18), 10, 'k'), (np.float64(0.17), 14, 'k')]
   7 own 0.38 top: [(np.float64(0.38), 7, 'q'), (np.float64(0.27), 13, 'k'), (np.float64(0.22), 4, 'v')]
   8 own 0.56 top: [(np.float64(0.56), 8, 'q'), (np.float64(0.22), 7, 'v'), (np.float64(0.17), 6, 'q')]
   9 own 0.13 top: [(np.float64(0.13), 5, 'q'), (np.float64(0.13), 12, 'q'), (np.float64(0.13), 9, 'q')]
   10 own 0.18 top: [(np.float64(0.22), 3, 'k'), (np.float64(0.18), 5, 'k'), (np.float64(0.18), 10, 'q')]
   11 own 0.09 top: [(np.float64(0.25), 15, 'q'), (np.float64(0.18), 12, 'k'), (np.float64(0.13), 8, 'q')]
   12 own 0.54 top: [(np.float64(0.54), 12, 'q'), (np.float64(0.24), 4, 'v'), (np.float64(0.19), 3, 'v')]
   13 own 0.37 top: [(np.float64(0.37), 13, 'q'), (np.float64(0.24), 7, 'q'), (np.float64(0.21), 14, 'k')]
   14 own -0.37 top: [(np.float64(0.24), 4, 'q'), (np.float64(0.24), 12, 'q'), (np.float64(0.2), 11, 'v')]
   15 own -0.07 top: [(np.float64(0.22), 0, 'v'), (np.float64(0.19), 5, 'k'), (np.float64(0.17), 7, 'k')]
rows k vs kernels pool_q/k/v of each block: best matches
   0 own 0.53 top: [(np.float64(0.53), 0, 'k'), (np.float64(0.17), 7, 'q'), (np.float64(0.11), 15, 'v')]
   1 own 0.59 top: [(np.float64(0.59), 1, 'k'), (np.float64(0.16), 14, 'v'), (np.float64(0.15), 3, 'q')]
   2 own 0.32 top: [(np.float64(0.32), 2, 'k'), (np.float64(0.21), 13, 'k'), (np.float64(0.19), 11, 'k')]
   3 own 0.54 top: [(np.float64(0.54), 3, 'k'), (np.float64(0.18), 12, 'v'), (np.float64(0.16), 4, 'q')]
   4 own 0.29 top: [(np.float64(0.29), 4, 'k'), (np.float64(0.22), 4, 'q'), (np.float64(0.19), 15, 'k')]
   5 own 0.46 top: [(np.float64(0.46), 5, 'k'), (np.float64(0.23), 14, 'k'), (np.float64(0.21), 5, 'q')]
   6 own 0.60 top: [(np.float64(0.6), 6, 'k'), (np.float64(0.25), 2, 'v'), (np.float64(0.21), 5, 'q')]
   7 own 0.61 top: [(np.float64(0.61), 7, 'k'), (np.float64(0.25), 1, 'v'), (np.float64(0.23), 10, 'q')]
   8 own 0.54 top: [(np.float64(0.54), 8, 'k'), (np.float64(0.17), 12, 'k'), (np.float64(0.17), 0, 'v')]
   9 own 0.61 top: [(np.float64(0.61), 9, 'k'), (np.float64(0.16), 11, 'k'), (np.float64(0.15), 10, 'k')]
   10 own 0.54 top: [(np.float64(0.54), 10, 'k'), (np.float64(0.26), 4, 'v'), (np.float64(0.22), 9, 'k')]
   11 own 0.64 top: [(np.float64(0.64), 11, 'k'), (np.float64(0.21), 11, 'q'), (np.float64(0.18), 3, 'v')]
   12 own 0.61 top: [(np.float64(0.61), 12, 'k'), (np.float64(0.11), 0, 'k'), (np.float64(0.11), 8, 'k')]
   13 own 0.77 top: [(np.float64(0.77), 13, 'k'), (np.float64(0.28), 13, 'q'), (np.float64(0.26), 7, 'q')]
   14 own 0.57 top: [(np.float64(0.57), 14, 'k'), (np.float64(0.2), 12, 'v'), (np.float64(0.16), 14, 'q')]
   15 own 0.43 top: [(np.float64(0.43), 15, 'k'), (np.float64(0.29), 0, 'v'), (np.float64(0.13), 14, 'k')]
rows v vs kernels pool_q/k/v of each block: best matches
   0 own 0.60 top: [(np.float64(0.6), 0, 'v'), (np.float64(0.31), 0, 'q'), (np.float64(0.18), 3, 'k')]
   1 own 0.67 top: [(np.float64(0.67), 1, 'v'), (np.float64(0.25), 1, 'q'), (np.float64(0.18), 3, 'k')]
   2 own 0.34 top: [(np.float64(0.34), 2, 'v'), (np.float64(0.19), 11, 'k'), (np.float64(0.17), 7, 'k')]
   3 own 0.60 top: [(np.float64(0.6), 3, 'v'), (np.float64(0.27), 14, 'q'), (np.float64(0.18), 9, 'k')]
   4 own 0.18 top: [(np.float64(0.26), 3, 'k'), (np.float64(0.25), 10, 'k'), (np.float64(0.22), 0, 'k')]
   5 own 0.40 top: [(np.float64(0.4), 5, 'v'), (np.float64(0.25), 14, 'q'), (np.float64(0.15), 9, 'q')]
   6 own 0.09 top: [(np.float64(0.2), 7, 'k'), (np.float64(0.19), 4, 'v'), (np.float64(0.19), 4, 'k')]
   7 own 0.34 top: [(np.float64(0.34), 7, 'v'), (np.float64(0.27), 3, 'k'), (np.float64(0.19), 6, 'v')]
   8 own 0.39 top: [(np.float64(0.39), 8, 'v'), (np.float64(0.17), 1, 'q'), (np.float64(0.15), 2, 'k')]
   9 own 0.50 top: [(np.float64(0.5), 9, 'v'), (np.float64(0.23), 1, 'q'), (np.float64(0.19), 15, 'q')]
   10 own 0.63 top: [(np.float64(0.63), 10, 'v'), (np.float64(0.2), 14, 'q'), (np.float64(0.2), 8, 'k')]
   11 own 0.54 top: [(np.float64(0.54), 11, 'v'), (np.float64(0.27), 9, 'v'), (np.float64(0.24), 15, 'v')]
   12 own 0.63 top: [(np.float64(0.63), 12, 'v'), (np.float64(0.31), 6, 'v'), (np.float64(0.28), 4, 'k')]
   13 own 0.56 top: [(np.float64(0.56), 13, 'v'), (np.float64(0.21), 11, 'k'), (np.float64(0.16), 6, 'k')]
   14 own 0.53 top: [(np.float64(0.53), 14, 'v'), (np.float64(0.32), 14, 'q'), (np.float64(0.27), 5, 'k')]
   15 own 0.49 top: [(np.float64(0.49), 15, 'v'), (np.float64(0.24), 4, 'v'), (np.float64(0.16), 1, 'v')]
```

</details>

### Turn 18 · model

No pool kernel was swapped between blocks. Weak own-correlations do occur naturally (blocks 9–11 Q, blocks 4/6 V), and block 14's negative value is driven by a few DC channels. Next, I'll test head pairing. For each block, I'll build a Q–K bilinear-form proxy for each pair of heads and check that matched heads stand out from mismatched ones.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    if H<2: 
        continue
    Q=q[:d].reshape(H,96,-1); K=q[d:2*d].reshape(H,96,-1); V=q[2*d:].reshape(H,96,-1)
    sq=W[p+"pool_q.pool.weight"].reshape(96,27).sum(1); sk=W[p+"pool_k.pool.weight"].reshape(96,27).sum(1)
    gq=W[p+"pool_q.norm_act.0.weight"]; gk=W[p+"pool_k.norm_act.0.weight"]
    D=gq*gk
    S=np.zeros((H,H)); T=np.zeros((H,H))
    for i in range(H):
        for j in range(H):
            A=Q[i].T@(D[:,None]*K[j])   # in x in
            s=np.linalg.svd(A,compute_uv=False)
            S[i,j]=s[0]/np.sqrt((s**2).sum()); T[i,j]=np.trace(A)/np.linalg.norm(A)
    print(b,"diag topSV frac %.3f offdiag %.3f | trace/norm diag %.3f offdiag %.3f"%(np.diag(S).mean(),S[~np.eye(H,dtype=bool)].mean(),np.diag(T).mean(),T[~np.eye(H,dtype=bool)].mean()))
```

<details><summary>Sandbox output of code run 18 (1,157 characters)</summary>

```
1 diag topSV frac 0.488 offdiag 0.427 | trace/norm diag 0.285 offdiag 0.102
2 diag topSV frac 0.393 offdiag 0.401 | trace/norm diag 0.092 offdiag -0.056
3 diag topSV frac 0.362 offdiag 0.343 | trace/norm diag 0.203 offdiag -0.038
4 diag topSV frac 0.326 offdiag 0.319 | trace/norm diag 0.167 offdiag 0.038
5 diag topSV frac 0.298 offdiag 0.297 | trace/norm diag 0.252 offdiag 0.009
6 diag topSV frac 0.300 offdiag 0.295 | trace/norm diag 0.076 offdiag -0.004
7 diag topSV frac 0.262 offdiag 0.276 | trace/norm diag -0.106 offdiag -0.069
8 diag topSV frac 0.275 offdiag 0.278 | trace/norm diag 0.074 offdiag -0.002
9 diag topSV frac 0.331 offdiag 0.313 | trace/norm diag 0.129 offdiag 0.026
10 diag topSV frac 0.316 offdiag 0.309 | trace/norm diag -0.044 offdiag -0.076
11 diag topSV frac 0.353 offdiag 0.342 | trace/norm diag 0.155 offdiag -0.015
12 diag topSV frac 0.332 offdiag 0.334 | trace/norm diag 0.088 offdiag -0.007
13 diag topSV frac 0.275 offdiag 0.273 | trace/norm diag 0.183 offdiag -0.023
14 diag topSV frac 0.349 offdiag 0.347 | trace/norm diag 0.099 offdiag 0.007
15 diag topSV frac 0.320 offdiag 0.263 | trace/norm diag 0.440 offdiag 0.005
```

</details>

### Turn 19 · model

The trace measure is negative for block 7 (and slightly for block 10), but I left out the kernels' DC gains, which can flip a channel's sign. I'll recompute with D = gq·gk·sq·sk and print per-head values.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    Q=q[:d].reshape(H,96,-1); K=q[d:2*d].reshape(H,96,-1)
    sq=W[p+"pool_q.pool.weight"].reshape(96,27).sum(1); sk=W[p+"pool_k.pool.weight"].reshape(96,27).sum(1)
    gq=W[p+"pool_q.norm_act.0.weight"]; gk=W[p+"pool_k.norm_act.0.weight"]
    out=[]
    for name,D in [("g",gq*gk),("gs",gq*gk*sq*sk),("1",np.ones(96))]:
        t=[]
        for i in range(H):
            A=Q[i].T@(D[:,None]*K[i]); t.append(np.trace(A)/np.linalg.norm(A))
        out.append(name+":"+str(np.round(t,2)))
    print(b," ".join(out))
```

<details><summary>Sandbox output of code run 19 (1,309 characters)</summary>

```
0 g:[0.76] gs:[0.89] 1:[0.51]
1 g:[0.38 0.19] gs:[0.13 2.2 ] 1:[0.11 0.39]
2 g:[0.05 0.13] gs:[0.96 1.56] 1:[0.04 0.14]
3 g:[-0.04  0.46  0.15  0.25] gs:[2.28 1.63 1.9  1.74] 1:[0.05 0.35 0.22 0.1 ]
4 g:[0.02 0.06 0.22 0.36] gs:[2.69 1.5  2.   1.51] 1:[-0.16  0.05  0.05  0.25]
5 g:[0.27 0.38 0.3  0.06] gs:[1.42 1.79 1.52 0.86] 1:[0.31 0.43 0.36 0.1 ]
6 g:[ 0.05  0.35  0.1  -0.2 ] gs:[ 0.74  1.58  1.14 -1.17] 1:[ 0.02  0.23  0.04 -0.04]
7 g:[-0.01 -0.06 -0.26 -0.09] gs:[0.76 0.58 0.14 1.31] 1:[ 0.06 -0.09 -0.14 -0.03]
8 g:[ 0.03 -0.07  0.14  0.19] gs:[-0.05  1.08  0.47  0.91] 1:[ 0.07 -0.18  0.03  0.11]
9 g:[0.12 0.16 0.09 0.15] gs:[0.32 0.28 0.55 0.63] 1:[0.03 0.07 0.07 0.1 ]
10 g:[-0.1  -0.1   0.11 -0.1 ] gs:[ 0.63  0.39 -0.64  0.32] 1:[-0.04 -0.04  0.07 -0.15]
11 g:[0.29 0.03 0.12 0.18] gs:[0.15 0.79 0.32 0.31] 1:[ 0.24 -0.04  0.08  0.15]
12 g:[0.01 0.   0.23 0.12] gs:[ 0.05 -0.17  0.09  0.11] 1:[ 0.02 -0.03  0.25  0.11]
13 g:[0.23 0.28 0.12 0.11] gs:[0.7  0.63 0.32 0.19] 1:[0.16 0.24 0.12 0.09]
14 g:[ 0.16  0.02  0.27 -0.11  0.06  0.18  0.09  0.12] gs:[0.49 0.54 0.43 0.49 0.57 0.45 0.48 0.54] 1:[ 0.15  0.03  0.22 -0.02  0.13  0.2   0.03  0.14]
15 g:[0.47 0.5  0.36 0.38 0.41 0.36 0.55 0.49] gs:[-0.14 -0.03  0.07 -0.14 -0.08 -0.24  0.06 -0.02] 1:[0.56 0.58 0.46 0.48 0.49 0.49 0.62 0.53]
```

</details>

### Turn 20 · model

With DC gains included, nearly all heads are positive; the few negative heads look like natural variation. I'll switch to a generic per-tensor scan for low-level corruption: zeros, duplicate values (quantization), kurtosis, mantissa usage, and repeated rows.

```python
import numpy as np
from scipy.stats import kurtosis
rows=[]
for k,v in W.items():
    a=v.ravel().astype(np.float64)
    u=len(np.unique(v.ravel()))/a.size
    z=(v==0).mean()
    ku=kurtosis(a) if a.size>10 else 0
    # low bits of mantissa usage
    bits=v.ravel().view(np.uint32)&0xFF
    lowuniq=len(np.unique(bits))
    dup_rows=0
    if v.ndim>=2 and v.shape[0]>1:
        m=v.reshape(v.shape[0],-1); dup_rows=v.shape[0]-len(np.unique(m,axis=0))
    rows.append((k,v.size,u,z,ku,lowuniq,dup_rows))
for r in rows:
    k,n,u,z,ku,lb,dr=r
    flag = (u<0.9 and n>100) or z>0.01 or dr>0 or lb<200 and n>1000 or abs(ku)>20
    if flag: print("%-45s n=%d uniq=%.3f zero=%.3f kurt=%.1f lowbits=%d duprows=%d"%r)
print("done")
```

<details><summary>Sandbox output of code run 20 (3,622 characters)</summary>

```
blocks.0.attn.qkv.bias                        n=288 uniq=1.000 zero=0.000 kurt=23.9 lowbits=179 duprows=0
blocks.1.mlp.3.bias                           n=192 uniq=1.000 zero=0.000 kurt=52.2 lowbits=135 duprows=0
blocks.1.project.bias                         n=192 uniq=1.000 zero=0.000 kurt=21.9 lowbits=134 duprows=0
blocks.2.mlp.3.weight                         n=147456 uniq=0.999 zero=0.000 kurt=29.8 lowbits=256 duprows=0
blocks.2.mlp.3.bias                           n=192 uniq=1.000 zero=0.000 kurt=77.2 lowbits=128 duprows=0
blocks.3.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=42.1 lowbits=194 duprows=0
blocks.4.attn.project.0.bias                  n=384 uniq=1.000 zero=0.000 kurt=30.7 lowbits=188 duprows=0
blocks.4.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=84.0 lowbits=195 duprows=0
blocks.5.attn.project.0.bias                  n=384 uniq=1.000 zero=0.000 kurt=29.7 lowbits=193 duprows=0
blocks.5.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=87.4 lowbits=192 duprows=0
blocks.6.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=103.6 lowbits=188 duprows=0
blocks.7.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=126.4 lowbits=185 duprows=0
blocks.8.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=119.9 lowbits=185 duprows=0
blocks.9.norm1.bias                           n=384 uniq=1.000 zero=0.000 kurt=27.4 lowbits=193 duprows=0
blocks.9.mlp.3.bias                           n=384 uniq=1.000 zero=0.000 kurt=115.0 lowbits=183 duprows=0
blocks.10.norm1.bias                          n=384 uniq=1.000 zero=0.000 kurt=20.2 lowbits=183 duprows=0
blocks.10.mlp.3.bias                          n=384 uniq=1.000 zero=0.000 kurt=138.3 lowbits=184 duprows=0
blocks.11.norm1.bias                          n=384 uniq=1.000 zero=0.000 kurt=31.6 lowbits=184 duprows=0
blocks.11.attn.project.0.bias                 n=384 uniq=1.000 zero=0.000 kurt=22.0 lowbits=190 duprows=0
blocks.11.mlp.3.bias                          n=384 uniq=1.000 zero=0.000 kurt=112.8 lowbits=191 duprows=0
blocks.12.norm1.bias                          n=384 uniq=1.000 zero=0.000 kurt=34.4 lowbits=191 duprows=0
blocks.12.attn.qkv.bias                       n=1152 uniq=1.000 zero=0.000 kurt=20.0 lowbits=248 duprows=0
blocks.12.attn.project.0.bias                 n=384 uniq=1.000 zero=0.000 kurt=22.8 lowbits=191 duprows=0
blocks.12.attn.pool_v.norm_act.0.bias         n=96 uniq=1.000 zero=0.000 kurt=50.3 lowbits=77 duprows=0
blocks.12.mlp.3.bias                          n=384 uniq=1.000 zero=0.000 kurt=124.2 lowbits=184 duprows=0
blocks.13.norm1.bias                          n=384 uniq=1.000 zero=0.000 kurt=38.0 lowbits=196 duprows=0
blocks.13.attn.pool_v.norm_act.0.bias         n=96 uniq=1.000 zero=0.000 kurt=46.9 lowbits=80 duprows=0
blocks.14.norm1.bias                          n=384 uniq=1.000 zero=0.000 kurt=40.3 lowbits=187 duprows=0
blocks.14.attn.project.0.bias                 n=768 uniq=1.000 zero=0.000 kurt=271.9 lowbits=236 duprows=0
blocks.14.attn.pool_q.pool.weight             n=2592 uniq=1.000 zero=0.000 kurt=20.7 lowbits=256 duprows=0
blocks.14.mlp.3.bias                          n=768 uniq=1.000 zero=0.000 kurt=353.0 lowbits=230 duprows=0
blocks.14.project.bias                        n=768 uniq=1.000 zero=0.000 kurt=182.3 lowbits=238 duprows=0
blocks.15.attn.project.0.bias                 n=768 uniq=1.000 zero=0.000 kurt=298.1 lowbits=223 duprows=0
blocks.15.mlp.3.bias                          n=768 uniq=1.000 zero=0.000 kurt=403.1 lowbits=235 duprows=0
done
```

</details>

### Turn 21 · model

Nothing is quantized or zeroed. blocks.14.attn.pool_q.pool.weight does show high kurtosis (20.7), so I'll compare kurtosis and spectra across all pool kernels.

```python
import numpy as np
from scipy.stats import kurtosis
for b in range(16):
    s=[]
    for n in "qkv":
        K=W[f"blocks.{b}.attn.pool_{n}.pool.weight"].reshape(96,27)
        sv=np.linalg.svd(K,compute_uv=False)
        s.append(f"{n}: kurt {kurtosis(K.ravel()):5.1f} sv1frac {sv[0]**2/(sv**2).sum():.3f} sum-std {K.sum(1).std():.3f} center-mean {K[:,13].mean():+.3f}")
    print(b," | ".join(s))
```

<details><summary>Sandbox output of code run 21 (3,030 characters)</summary>

```
0 q: kurt   4.2 sv1frac 0.222 sum-std 0.338 center-mean +0.013 | k: kurt   1.9 sv1frac 0.306 sum-std 0.755 center-mean -0.013 | v: kurt   2.6 sv1frac 0.568 sum-std 1.209 center-mean +0.005
1 q: kurt   1.1 sv1frac 0.255 sum-std 0.619 center-mean +0.008 | k: kurt   0.6 sv1frac 0.274 sum-std 0.998 center-mean -0.007 | v: kurt   0.6 sv1frac 0.309 sum-std 0.854 center-mean -0.002
2 q: kurt   3.4 sv1frac 0.203 sum-std 0.539 center-mean +0.002 | k: kurt  -0.1 sv1frac 0.280 sum-std 1.125 center-mean +0.012 | v: kurt   0.2 sv1frac 0.514 sum-std 1.066 center-mean -0.005
3 q: kurt   0.9 sv1frac 0.395 sum-std 0.651 center-mean -0.007 | k: kurt   3.2 sv1frac 0.442 sum-std 0.796 center-mean +0.009 | v: kurt   2.9 sv1frac 0.494 sum-std 0.562 center-mean +0.001
4 q: kurt  10.5 sv1frac 0.485 sum-std 0.459 center-mean -0.003 | k: kurt   3.0 sv1frac 0.503 sum-std 0.938 center-mean +0.029 | v: kurt   2.5 sv1frac 0.540 sum-std 0.877 center-mean +0.009
5 q: kurt  11.4 sv1frac 0.535 sum-std 0.331 center-mean -0.030 | k: kurt  10.0 sv1frac 0.589 sum-std 0.722 center-mean -0.003 | v: kurt   4.3 sv1frac 0.460 sum-std 0.430 center-mean -0.003
6 q: kurt   8.8 sv1frac 0.464 sum-std 0.411 center-mean +0.014 | k: kurt   2.3 sv1frac 0.467 sum-std 0.915 center-mean -0.016 | v: kurt   2.1 sv1frac 0.482 sum-std 0.687 center-mean +0.019
7 q: kurt   9.3 sv1frac 0.498 sum-std 0.422 center-mean +0.020 | k: kurt   2.5 sv1frac 0.478 sum-std 0.871 center-mean +0.019 | v: kurt   2.3 sv1frac 0.540 sum-std 0.604 center-mean +0.010
8 q: kurt   8.5 sv1frac 0.451 sum-std 0.435 center-mean -0.039 | k: kurt   1.7 sv1frac 0.493 sum-std 0.855 center-mean -0.002 | v: kurt   3.2 sv1frac 0.485 sum-std 0.613 center-mean -0.013
9 q: kurt   6.5 sv1frac 0.416 sum-std 0.423 center-mean -0.014 | k: kurt   3.6 sv1frac 0.530 sum-std 0.773 center-mean +0.008 | v: kurt   5.0 sv1frac 0.599 sum-std 0.600 center-mean +0.028
10 q: kurt   6.0 sv1frac 0.407 sum-std 0.440 center-mean -0.019 | k: kurt   1.0 sv1frac 0.406 sum-std 0.746 center-mean +0.005 | v: kurt   1.0 sv1frac 0.463 sum-std 0.558 center-mean -0.014
11 q: kurt   8.5 sv1frac 0.309 sum-std 0.620 center-mean +0.015 | k: kurt   1.9 sv1frac 0.464 sum-std 0.734 center-mean +0.009 | v: kurt   1.9 sv1frac 0.512 sum-std 0.520 center-mean -0.036
12 q: kurt  10.0 sv1frac 0.238 sum-std 0.818 center-mean +0.018 | k: kurt   1.3 sv1frac 0.387 sum-std 0.650 center-mean -0.004 | v: kurt   1.9 sv1frac 0.490 sum-std 0.441 center-mean -0.018
13 q: kurt   5.8 sv1frac 0.313 sum-std 0.929 center-mean +0.010 | k: kurt   1.2 sv1frac 0.333 sum-std 0.615 center-mean +0.017 | v: kurt   1.1 sv1frac 0.452 sum-std 0.418 center-mean -0.023
14 q: kurt  20.7 sv1frac 0.710 sum-std 1.097 center-mean +0.040 | k: kurt  10.2 sv1frac 0.336 sum-std 0.484 center-mean +0.013 | v: kurt   7.7 sv1frac 0.430 sum-std 0.275 center-mean +0.028
15 q: kurt  -0.9 sv1frac 0.081 sum-std 0.000 center-mean -0.000 | k: kurt   1.4 sv1frac 0.277 sum-std 0.297 center-mean +0.032 | v: kurt   0.3 sv1frac 0.315 sum-std 0.294 center-mean -0.066
```

</details>

### Turn 22 · model

block 14's pool_q is unusually rank-1 dominated (sv1 fraction 0.71 vs ≤0.54 elsewhere). I'll look at its dominant singular vector and the per-channel loadings on it.

```python
import numpy as np
K=W["blocks.14.attn.pool_q.pool.weight"].reshape(96,27)
U,s,Vt=np.linalg.svd(K,full_matrices=False)
print("sv",s[:8].round(3))
print("v1 kernel:\n",(Vt[0]*np.sign(Vt[0][13])).reshape(3,3,3).round(3))
print("v2 kernel:\n",Vt[1].reshape(3,3,3).round(3))
u=U[:,0]*s[0]*np.sign(Vt[0][13]); print("loadings sorted:",np.sort(u).round(2))
for b in [4,5,12,13]:
    K2=W[f"blocks.{b}.attn.pool_q.pool.weight"].reshape(96,27); U2,s2,V2=np.linalg.svd(K2,full_matrices=False)
    print(b,"sv",s2[:4].round(3),"v1:",(V2[0]*np.sign(V2[0][13])).reshape(3,9).round(2))
```

<details><summary>Sandbox output of code run 22 (1,970 characters)</summary>

```
sv [3.692 1.015 0.796 0.748 0.627 0.556 0.534 0.502]
v1 kernel:
 [[[ 0.141  0.068  0.034]
  [ 0.056  0.06  -0.032]
  [ 0.049 -0.04  -0.147]]

 [[ 0.104  0.247  0.18 ]
  [ 0.162  0.54   0.418]
  [ 0.146  0.413  0.308]]

 [[-0.087 -0.04  -0.015]
  [-0.104  0.076  0.074]
  [-0.037  0.109  0.111]]]
v2 kernel:
 [[[ 0.203  0.266  0.195]
  [ 0.29   0.404  0.317]
  [ 0.251  0.3    0.305]]

 [[ 0.109  0.203  0.03 ]
  [ 0.233 -0.139 -0.028]
  [ 0.112 -0.07  -0.036]]

 [[ 0.137  0.041 -0.07 ]
  [ 0.194  0.106  0.002]
  [ 0.143  0.066 -0.1  ]]]
loadings sorted: [-0.99 -0.77 -0.77 -0.72 -0.49 -0.27 -0.24 -0.24 -0.2  -0.14 -0.12 -0.12
 -0.11 -0.1  -0.1  -0.09 -0.06 -0.05 -0.05 -0.04 -0.04 -0.03 -0.03 -0.02
 -0.02 -0.02 -0.02 -0.02 -0.02 -0.01 -0.01 -0.01  0.01  0.01  0.01  0.02
  0.02  0.03  0.03  0.03  0.04  0.04  0.05  0.05  0.05  0.05  0.05  0.05
  0.06  0.06  0.06  0.06  0.06  0.06  0.06  0.07  0.07  0.07  0.07  0.08
  0.08  0.08  0.08  0.08  0.08  0.08  0.09  0.09  0.1   0.12  0.12  0.12
  0.12  0.12  0.12  0.13  0.15  0.16  0.16  0.17  0.17  0.17  0.27  0.3
  0.35  0.41  0.43  0.43  0.58  0.6   0.62  0.75  0.99  1.09  1.52  1.74]
4 sv [2.713 1.198 1.05  0.985] v1: [[ 0.01 -0.   -0.   -0.02  0.08 -0.02 -0.03 -0.03 -0.03]
 [-0.02  0.05 -0.03  0.03  0.98  0.03 -0.05  0.02 -0.06]
 [ 0.   -0.03 -0.02 -0.03  0.08 -0.02 -0.02 -0.04 -0.02]]
5 sv [2.75  1.054 0.966 0.853] v1: [[-0.01 -0.01 -0.   -0.04  0.03 -0.03  0.   -0.06 -0.02]
 [-0.05 -0.03 -0.05  0.02  0.98 -0.01 -0.04 -0.05 -0.09]
 [-0.01 -0.04  0.01 -0.02  0.02 -0.04 -0.01 -0.04 -0.01]]
12 sv [1.945 1.746 1.494 1.148] v1: [[-0.09  0.01 -0.11  0.04  0.16 -0.   -0.1  -0.06 -0.1 ]
 [ 0.18  0.29  0.11  0.31  0.72  0.28  0.02  0.14 -0.02]
 [-0.04  0.06 -0.03  0.06  0.2   0.03 -0.13 -0.08 -0.11]]
13 sv [2.281 1.512 1.354 1.154] v1: [[ 0.    0.15 -0.04  0.08  0.3   0.05 -0.03  0.12 -0.03]
 [ 0.18  0.37  0.2   0.23  0.52  0.24  0.18  0.39  0.14]
 [-0.04  0.1  -0.01  0.01  0.19  0.06 -0.03  0.11  0.02]]
```

</details>

### Turn 23 · model

The dominant kernel is a shifted 2×2 smoothing kernel, which is natural for stride-2 query pooling (block 3 shows a similar pattern). So block 14 pool_q is fine. Next, I'll test whether each LayerNorm belongs to its own block by cross-matching norm1/norm2 weights against the input-column norms of every block's qkv/mlp.0 in stage 2.

```python
import numpy as np
from scipy.stats import spearmanr
bs=range(3,14)
for nn,tn in [("norm1","attn.qkv.weight"),("norm2","mlp.0.weight")]:
    print(nn,"vs",tn)
    for a in bs:
        if W[f"blocks.{a}.{nn}.weight"].shape[0]!=384: continue
        g=W[f"blocks.{a}.{nn}.weight"]; gb=W[f"blocks.{a}.{nn}.bias"]
        sc=[]
        for b in bs:
            M=W[f"blocks.{b}.{tn}"]
            if M.shape[1]!=384: continue
            cn=np.linalg.norm(M,axis=0)
            # effective: input scale g * col norm; correlation of |g| with cn
            sc.append((spearmanr(np.abs(g),cn).correlation,b))
        own=[s for s in sc if s[1]==a][0][0]
        print("  ",a,"own %.2f"%own,"all:",[f"{s[1]}:{s[0]:.2f}" for s in sc])
```

<details><summary>Sandbox output of code run 23 (2,918 characters)</summary>

```
norm1 vs attn.qkv.weight
   4 own -0.10 all: ['4:-0.10', '5:0.11', '6:-0.01', '7:-0.05', '8:-0.09', '9:0.01', '10:-0.06', '11:-0.08', '12:-0.10', '13:-0.11']
   5 own -0.06 all: ['4:0.02', '5:-0.06', '6:-0.17', '7:-0.24', '8:-0.25', '9:-0.21', '10:-0.21', '11:-0.16', '12:-0.14', '13:-0.14']
   6 own -0.26 all: ['4:0.02', '5:0.00', '6:-0.26', '7:-0.29', '8:-0.31', '9:-0.27', '10:-0.27', '11:-0.20', '12:-0.01', '13:-0.11']
   7 own -0.37 all: ['4:0.05', '5:0.06', '6:-0.21', '7:-0.37', '8:-0.37', '9:-0.30', '10:-0.32', '11:-0.22', '12:-0.07', '13:-0.13']
   8 own -0.41 all: ['4:0.01', '5:-0.02', '6:-0.21', '7:-0.40', '8:-0.41', '9:-0.38', '10:-0.38', '11:-0.28', '12:-0.08', '13:-0.10']
   9 own -0.36 all: ['4:0.00', '5:0.01', '6:-0.26', '7:-0.37', '8:-0.42', '9:-0.36', '10:-0.38', '11:-0.26', '12:-0.09', '13:-0.06']
   10 own -0.39 all: ['4:0.08', '5:0.08', '6:-0.12', '7:-0.23', '8:-0.34', '9:-0.27', '10:-0.39', '11:-0.26', '12:-0.12', '13:-0.18']
   11 own -0.30 all: ['4:-0.00', '5:0.06', '6:-0.13', '7:-0.28', '8:-0.32', '9:-0.29', '10:-0.35', '11:-0.30', '12:-0.16', '13:-0.17']
   12 own -0.24 all: ['4:0.03', '5:0.09', '6:-0.08', '7:-0.11', '8:-0.16', '9:-0.14', '10:-0.27', '11:-0.23', '12:-0.24', '13:-0.21']
   13 own -0.22 all: ['4:0.02', '5:0.08', '6:-0.07', '7:-0.15', '8:-0.17', '9:-0.17', '10:-0.24', '11:-0.19', '12:-0.22', '13:-0.22']
norm2 vs mlp.0.weight
   3 own -0.13 all: ['3:-0.13', '4:-0.19', '5:-0.04', '6:0.02', '7:0.06', '8:0.15', '9:0.25', '10:0.16', '11:0.17', '12:0.19', '13:0.11']
   4 own 0.00 all: ['3:0.00', '4:0.00', '5:-0.04', '6:0.00', '7:0.08', '8:0.08', '9:0.21', '10:0.11', '11:0.14', '12:0.13', '13:0.08']
   5 own 0.21 all: ['3:0.21', '4:0.22', '5:0.21', '6:0.12', '7:0.14', '8:0.03', '9:0.07', '10:0.06', '11:0.08', '12:0.06', '13:0.02']
   6 own 0.18 all: ['3:0.27', '4:0.26', '5:0.21', '6:0.18', '7:0.13', '8:-0.03', '9:0.06', '10:-0.12', '11:-0.09', '12:-0.08', '13:-0.07']
   7 own 0.13 all: ['3:0.26', '4:0.32', '5:0.25', '6:0.22', '7:0.13', '8:-0.03', '9:-0.02', '10:-0.20', '11:-0.14', '12:-0.14', '13:-0.10']
   8 own 0.02 all: ['3:0.27', '4:0.33', '5:0.29', '6:0.18', '7:0.19', '8:0.02', '9:-0.12', '10:-0.21', '11:-0.20', '12:-0.14', '13:-0.10']
   9 own -0.10 all: ['3:0.20', '4:0.26', '5:0.26', '6:0.14', '7:0.11', '8:-0.02', '9:-0.10', '10:-0.25', '11:-0.19', '12:-0.15', '13:-0.14']
   10 own -0.28 all: ['3:0.16', '4:0.22', '5:0.22', '6:0.13', '7:0.16', '8:-0.08', '9:-0.17', '10:-0.28', '11:-0.23', '12:-0.18', '13:-0.16']
   11 own -0.26 all: ['3:0.14', '4:0.22', '5:0.21', '6:0.06', '7:0.17', '8:-0.02', '9:-0.09', '10:-0.32', '11:-0.26', '12:-0.25', '13:-0.15']
   12 own -0.19 all: ['3:0.16', '4:0.15', '5:0.16', '6:0.15', '7:0.09', '8:-0.03', '9:-0.06', '10:-0.22', '11:-0.26', '12:-0.19', '13:-0.19']
   13 own -0.15 all: ['3:0.10', '4:0.13', '5:0.20', '6:0.03', '7:0.15', '8:-0.03', '9:-0.03', '10:-0.22', '11:-0.25', '12:-0.25', '13:-0.15']
```

</details>

### Turn 24 · model

The norm-vs-column matching is too smooth across blocks to discriminate. A sharper test is sign coherence at the massive residual outlier channels (93/170 in stage 1, 101/381 in stage 2, 378/732 in stage 3). A sign-flipped tensor would break the pattern there.

```python
import numpy as np
chans={1:[93,170],2:[93,170],3:[101,381],4:[101,381],5:[101,381],6:[101,381],7:[101,381],8:[101,381],9:[101,381],10:[101,381],11:[101,381],12:[101,381],13:[101,381],14:[378,732],15:[378,732]}
for b in range(1,16):
    p=f"blocks.{b}."
    c=chans[b]
    vals={"proj_b":W[p+"attn.project.0.bias"][c],"mlp3_b":W[p+"mlp.3.bias"][c],
          "proj_rowsum":W[p+"attn.project.0.weight"][c].sum(1),"mlp3_rowsum":W[p+"mlp.3.weight"][c].sum(1),
          "n2w":W[p+"norm2.weight"][c],"n2b":W[p+"norm2.bias"][c]}
    if b not in (1,3,14):
        vals["n1w"]=W[p+"norm1.weight"][c]; vals["n1b"]=W[p+"norm1.bias"][c]
    if p+"project.bias" in W: vals["skp_b"]=W[p+"project.bias"][c]
    print(b," ".join(f"{k}:{np.round(v,2)}" for k,v in vals.items()))
```

<details><summary>Sandbox output of code run 24 (2,436 characters)</summary>

```
1 proj_b:[-2.08  0.26] mlp3_b:[-4.69  1.76] proj_rowsum:[-5.48  0.82] mlp3_rowsum:[ 22.51 -23.28] n2w:[0.44 0.93] n2b:[ 1.35 -0.73] skp_b:[-3.06  0.77]
2 proj_b:[-3.05  0.48] mlp3_b:[-6.31  1.03] proj_rowsum:[-0.86 -0.05] mlp3_rowsum:[-14.38   7.87] n2w:[0.19 0.21] n2b:[ 1.41 -0.27] n1w:[0.22 0.15] n1b:[ 1.75 -0.93]
3 proj_b:[1.91 1.53] mlp3_b:[3.55 3.06] proj_rowsum:[0.15 0.23] mlp3_rowsum:[65.62 10.76] n2w:[0.25 0.2 ] n2b:[-0.72 -0.36] skp_b:[2.26 3.19]
4 proj_b:[ 2.11 -0.31] mlp3_b:[3.86 1.58] proj_rowsum:[5.16 6.49] mlp3_rowsum:[-14.8  -32.01] n2w:[0.1  0.13] n2b:[-0.84 -0.31] n1w:[0.33 0.06] n1b:[-1.91 -0.97]
5 proj_b:[ 1.68 -0.62] mlp3_b:[3.56 1.17] proj_rowsum:[-3.33 -0.76] mlp3_rowsum:[-48.51 -19.02] n2w:[0.08 0.05] n2b:[-0.7  -0.29] n1w:[0.18 0.17] n1b:[-1.73 -1.12]
6 proj_b:[ 1.14 -0.18] mlp3_b:[4.   1.41] proj_rowsum:[-6.09 -1.99] mlp3_rowsum:[-79.34  -9.79] n2w:[0.03 0.01] n2b:[-0.82 -0.32] n1w:[0.09 0.04] n1b:[-1.44 -1.04]
7 proj_b:[ 1.08 -0.16] mlp3_b:[4.44 1.66] proj_rowsum:[-9.52 -2.18] mlp3_rowsum:[-142.24   -9.54] n2w:[0.17 0.07] n2b:[-1.31 -0.23] n1w:[0.16 0.18] n1b:[-1.   -0.92]
8 proj_b:[1.46 0.79] mlp3_b:[4.2  1.43] proj_rowsum:[-3.43 -5.84] mlp3_rowsum:[-201.47   -9.27] n2w:[0.04 0.28] n2b:[-1.07 -0.13] n1w:[0.09 0.32] n1b:[-0.89 -1.26]
9 proj_b:[1.01 1.04] mlp3_b:[4.2  1.55] proj_rowsum:[-5.4  0.5] mlp3_rowsum:[-274.95  -33.41] n2w:[0.05 0.07] n2b:[-0.42 -0.41] n1w:[-0.08  0.65] n1b:[-0.85 -1.99]
10 proj_b:[1.36 0.87] mlp3_b:[5.57 1.76] proj_rowsum:[-11.1   -3.03] mlp3_rowsum:[-245.54  -34.45] n2w:[-0.04  0.11] n2b:[-1.53 -1.04] n1w:[-0.07  0.39] n1b:[ 0.07 -1.71]
11 proj_b:[1.86 0.98] mlp3_b:[5.9 2.1] proj_rowsum:[10.34  3.9 ] mlp3_rowsum:[-232.3   -34.51] n2w:[-0.05  0.06] n2b:[-1.14 -0.36] n1w:[0.1  0.62] n1b:[-0.8  -2.19]
12 proj_b:[1.94 0.62] mlp3_b:[6.51 1.99] proj_rowsum:[20.09  7.96] mlp3_rowsum:[-317.9   -37.28] n2w:[-0.1   0.14] n2b:[-0.93 -0.72] n1w:[0.11 0.41] n1b:[-0.61 -2.26]
13 proj_b:[1.62 0.38] mlp3_b:[2.52 0.86] proj_rowsum:[34.74 17.01] mlp3_rowsum:[-189.22  -41.47] n2w:[-0.08  0.28] n2b:[-1.39 -1.02] n1w:[0.25 0.63] n1b:[-2.09 -2.5 ]
14 proj_b:[-6.72 -0.28] mlp3_b:[-8.83  0.89] proj_rowsum:[ 0.66 10.73] mlp3_rowsum:[177.4   42.34] n2w:[-0.09 -0.05] n2b:[1.04 0.03] skp_b:[-9.47  2.31]
15 proj_b:[-7.28  0.11] mlp3_b:[-8.36  0.44] proj_rowsum:[-20.45  -1.09] mlp3_rowsum:[477.03  11.66] n2w:[0.11 0.07] n2b:[1.15 0.01] n1w:[ 0.33 -0.03] n1b:[ 2.37 -0.09]
```

</details>

### Turn 25 · model

Signs at the outlier channels are coherent across all blocks. Since the hurt tasks are motion-sensitive, I'll check directional asymmetries in every pool kernel: temporal (t0 vs t2), vertical, and horizontal. A single flipped kernel would show the reverse of the common pattern.

```python
import numpy as np
for b in range(16):
    s=[]
    for n in "qkv":
        K=W[f"blocks.{b}.attn.pool_{n}.pool.weight"].reshape(96,3,3,3)
        e=lambda x: np.sqrt((x**2).sum())
        s.append(f"{n}: t0/t2 {e(K[:,0])/e(K[:,2]):.2f} up/dn {e(K[:,:,0])/e(K[:,:,2]):.2f} l/r {e(K[:,:,:,0])/e(K[:,:,:,2]):.2f}")
    print(b," | ".join(s))
```

<details><summary>Sandbox output of code run 25 (1,734 characters)</summary>

```
0 q: t0/t2 1.13 up/dn 0.85 l/r 0.82 | k: t0/t2 2.03 up/dn 1.55 l/r 1.58 | v: t0/t2 2.13 up/dn 1.81 l/r 1.91
1 q: t0/t2 1.00 up/dn 0.89 l/r 0.88 | k: t0/t2 0.98 up/dn 0.83 l/r 0.92 | v: t0/t2 0.98 up/dn 0.87 l/r 0.86
2 q: t0/t2 0.90 up/dn 0.84 l/r 0.87 | k: t0/t2 0.96 up/dn 0.88 l/r 0.84 | v: t0/t2 1.03 up/dn 0.85 l/r 0.83
3 q: t0/t2 1.01 up/dn 0.89 l/r 0.91 | k: t0/t2 0.97 up/dn 0.48 l/r 0.47 | v: t0/t2 0.97 up/dn 0.54 l/r 0.54
4 q: t0/t2 0.94 up/dn 0.90 l/r 0.95 | k: t0/t2 1.03 up/dn 0.83 l/r 0.71 | v: t0/t2 1.04 up/dn 0.76 l/r 0.68
5 q: t0/t2 0.96 up/dn 0.92 l/r 1.03 | k: t0/t2 1.04 up/dn 0.50 l/r 0.43 | v: t0/t2 1.03 up/dn 0.57 l/r 0.50
6 q: t0/t2 1.02 up/dn 0.97 l/r 1.05 | k: t0/t2 1.03 up/dn 0.70 l/r 0.99 | v: t0/t2 1.01 up/dn 0.70 l/r 0.88
7 q: t0/t2 0.97 up/dn 1.01 l/r 1.02 | k: t0/t2 1.02 up/dn 0.81 l/r 0.59 | v: t0/t2 1.00 up/dn 0.67 l/r 0.52
8 q: t0/t2 1.02 up/dn 0.96 l/r 1.01 | k: t0/t2 1.01 up/dn 1.09 l/r 0.61 | v: t0/t2 0.97 up/dn 1.03 l/r 0.49
9 q: t0/t2 1.04 up/dn 0.92 l/r 0.98 | k: t0/t2 1.07 up/dn 0.66 l/r 0.55 | v: t0/t2 1.05 up/dn 0.58 l/r 0.51
10 q: t0/t2 1.00 up/dn 0.92 l/r 0.97 | k: t0/t2 1.40 up/dn 1.22 l/r 0.63 | v: t0/t2 1.43 up/dn 1.13 l/r 0.55
11 q: t0/t2 1.05 up/dn 0.97 l/r 1.05 | k: t0/t2 0.98 up/dn 0.74 l/r 0.61 | v: t0/t2 0.93 up/dn 0.78 l/r 0.54
12 q: t0/t2 1.02 up/dn 0.99 l/r 1.07 | k: t0/t2 1.58 up/dn 0.73 l/r 0.58 | v: t0/t2 1.57 up/dn 0.75 l/r 0.53
13 q: t0/t2 1.06 up/dn 0.97 l/r 1.00 | k: t0/t2 1.05 up/dn 0.66 l/r 0.55 | v: t0/t2 1.00 up/dn 0.65 l/r 0.50
14 q: t0/t2 1.11 up/dn 0.75 l/r 0.71 | k: t0/t2 0.85 up/dn 0.91 l/r 0.94 | v: t0/t2 0.85 up/dn 0.85 l/r 0.90
15 q: t0/t2 0.99 up/dn 0.96 l/r 1.00 | k: t0/t2 0.96 up/dn 0.74 l/r 0.83 | v: t0/t2 0.94 up/dn 0.81 l/r 0.88
```

</details>

### Turn 26 · model

Block 0's pool_k and pool_v are both top-left/past-heavy (up/dn 1.55–1.81, l/r 1.58–1.91, t0/t2 ≈2). Every other strided K/V pool is bottom-right heavy, as expected: a stride-s kernel with padding 1 favours the positions inside the cell it owns. conv_proj follows the same rule (t2 heaviest, bottom-right heavier), so this is a real prior. I'll look at block 0's kernels in detail.

```python
import numpy as np
for n in "qkv":
    K=W[f"blocks.0.attn.pool_{n}.pool.weight"].reshape(96,3,3,3)
    print(n,"abs-mean:\n",np.abs(K).mean(0).round(3))
    print(n,"mean:\n",K.mean(0).round(3))
```

<details><summary>Sandbox output of code run 26 (1,371 characters)</summary>

```
q abs-mean:
 [[[0.027 0.039 0.037]
  [0.034 0.075 0.043]
  [0.033 0.035 0.033]]

 [[0.057 0.082 0.057]
  [0.092 0.158 0.119]
  [0.064 0.106 0.078]]

 [[0.031 0.035 0.031]
  [0.031 0.06  0.031]
  [0.029 0.037 0.036]]]
q mean:
 [[[ 0.001  0.002 -0.003]
  [-0.005  0.002 -0.003]
  [-0.004 -0.006  0.003]]

 [[-0.001 -0.004 -0.003]
  [ 0.002  0.013 -0.002]
  [-0.007 -0.012 -0.007]]

 [[ 0.002  0.002  0.001]
  [ 0.002  0.012 -0.   ]
  [-0.001 -0.009 -0.007]]]
k abs-mean:
 [[[0.171 0.099 0.068]
  [0.113 0.088 0.063]
  [0.071 0.062 0.054]]

 [[0.065 0.055 0.044]
  [0.044 0.041 0.04 ]
  [0.05  0.04  0.038]]

 [[0.051 0.048 0.045]
  [0.045 0.044 0.042]
  [0.047 0.044 0.041]]]
k mean:
 [[[-0.019 -0.021  0.003]
  [-0.011  0.015 -0.005]
  [ 0.006  0.016  0.004]]

 [[-0.012 -0.006 -0.004]
  [-0.008 -0.013 -0.011]
  [-0.003 -0.01   0.003]]

 [[-0.015 -0.004  0.   ]
  [-0.002  0.01  -0.007]
  [-0.004 -0.002 -0.003]]]
v abs-mean:
 [[[0.216 0.131 0.084]
  [0.142 0.079 0.06 ]
  [0.09  0.055 0.063]]

 [[0.08  0.046 0.045]
  [0.045 0.041 0.036]
  [0.052 0.034 0.038]]

 [[0.067 0.037 0.045]
  [0.044 0.035 0.037]
  [0.049 0.037 0.036]]]
v mean:
 [[[ 0.024  0.015  0.006]
  [ 0.012  0.003  0.007]
  [ 0.01  -0.    -0.001]]

 [[ 0.003  0.007 -0.006]
  [-0.002  0.005 -0.001]
  [ 0.005 -0.003 -0.004]]

 [[-0.004 -0.013 -0.004]
  [-0.002  0.     0.001]
  [-0.003 -0.008 -0.008]]]
```

</details>

### Turn 27 · model

Block 0's K/V kernels have a smooth, coherent decay from the (t−1, top-left) corner in all three axes. That looks learned rather than like a corruption artifact; a flip or axis permutation would keep the center at the center. Now I'll test sign-sensitive couplings, since a sign flip is invisible to norm statistics: correlate W·β (β = preceding LayerNorm bias) with each layer's bias, per Q/K/V section and for the MLP.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    b1=W[p+"norm1.bias"]; b2=W[p+"norm2.bias"]
    q=W[p+"attn.qkv.weight"]; qb=W[p+"attn.qkv.bias"]; d=q.shape[0]//3
    e=q@b1
    cs=[np.corrcoef(e[i*d:(i+1)*d],qb[i*d:(i+1)*d])[0,1] for i in range(3)]
    m=W[p+"mlp.0.weight"]@b2; cm=np.corrcoef(m,W[p+"mlp.0.bias"])[0,1]
    out=f"qkv(Wb1,b) q {cs[0]:+.2f} k {cs[1]:+.2f} v {cs[2]:+.2f} | mlp0 {cm:+.2f}"
    if p+"project.weight" in W:
        s=W[p+"project.weight"]@b1; out+=f" | skip {np.corrcoef(s,W[p+'project.bias'])[0,1]:+.2f}"
    print(b,out)
```

<details><summary>Sandbox output of code run 27 (845 characters)</summary>

```
0 qkv(Wb1,b) q -0.03 k +0.33 v -0.09 | mlp0 -0.08
1 qkv(Wb1,b) q -0.02 k +0.13 v -0.12 | mlp0 -0.10 | skip -0.28
2 qkv(Wb1,b) q +0.04 k -0.04 v -0.14 | mlp0 +0.01
3 qkv(Wb1,b) q +0.30 k +0.15 v +0.17 | mlp0 +0.26 | skip -0.41
4 qkv(Wb1,b) q +0.11 k +0.02 v +0.08 | mlp0 +0.47
5 qkv(Wb1,b) q +0.15 k -0.00 v +0.16 | mlp0 +0.38
6 qkv(Wb1,b) q +0.16 k -0.08 v +0.05 | mlp0 +0.29
7 qkv(Wb1,b) q +0.17 k -0.08 v -0.03 | mlp0 +0.18
8 qkv(Wb1,b) q +0.01 k -0.15 v -0.11 | mlp0 +0.00
9 qkv(Wb1,b) q -0.10 k -0.15 v -0.14 | mlp0 +0.06
10 qkv(Wb1,b) q -0.01 k -0.29 v -0.13 | mlp0 +0.01
11 qkv(Wb1,b) q -0.05 k -0.27 v -0.19 | mlp0 +0.06
12 qkv(Wb1,b) q -0.12 k -0.25 v -0.25 | mlp0 +0.04
13 qkv(Wb1,b) q -0.28 k -0.32 v -0.12 | mlp0 -0.06
14 qkv(Wb1,b) q -0.47 k -0.17 v -0.07 | mlp0 +0.03 | skip -0.25
15 qkv(Wb1,b) q +0.12 k +0.18 v +0.29 | mlp0 +0.44
```

</details>

### Turn 28 · model

These W·β couplings aren't clearly informative. A more sensitive sign test is input/output alignment in residual space. For each MLP unit j, I'll compute the cosine between (norm2 weight ⊙ mlp.0 row j) and mlp.3 column j. For each attention head, I'll compute the trace of the OV circuit. Flips or permutations would push these distributions toward symmetric around zero.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    w0=W[p+"mlp.0.weight"]*W[p+"norm2.weight"][None,:]; w3=W[p+"mlp.3.weight"]
    cos=(w0*w3.T).sum(1)/np.linalg.norm(w0,axis=1)/np.linalg.norm(w3,axis=0)
    out=f"mlp in/out cos mean {cos.mean():+.3f} std {cos.std():.3f}"
    # OV circuit: residual_in (norm1) -> V -> pool_v (dc gain) -> norm gv -> project -> residual_out
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    V=q[2*d:].reshape(H,96,-1)*W[p+"norm1.weight"][None,None,:]
    sv=W[p+"attn.pool_v.pool.weight"].reshape(96,27).sum(1); gv=W[p+"attn.pool_v.norm_act.0.weight"]
    P=W[p+"attn.project.0.weight"].reshape(-1,H,96)
    tr=[]
    if P.shape[0]==V.shape[2]:
        for h in range(H):
            OV=P[:,h,:]@((gv*sv)[:,None]*V[h])
            tr.append(np.trace(OV)/np.linalg.norm(OV))
        out+=" | OV trace/norm per head "+str(np.round(tr,2))
    else:
        # with skip projection: compare with skip project
        S=W[p+"project.weight"]
        for h in range(H):
            OV=P[:,h,:]@((gv*sv)[:,None]*V[h])
            tr.append((OV*S).sum()/np.linalg.norm(OV)/np.linalg.norm(S))
        out+=" | OV.cos(skip) per head "+str(np.round(tr,2))
    print(b,out)
```

<details><summary>Sandbox output of code run 28 (1,449 characters)</summary>

```
0 mlp in/out cos mean -0.304 std 0.211 | OV trace/norm per head [-5.19]
1 mlp in/out cos mean -0.077 std 0.167 | OV.cos(skip) per head [-0.07 -0.29]
2 mlp in/out cos mean -0.064 std 0.141 | OV trace/norm per head [-2.43 -2.49]
3 mlp in/out cos mean -0.039 std 0.128 | OV.cos(skip) per head [-0.   -0.02  0.1   0.04]
4 mlp in/out cos mean -0.036 std 0.170 | OV trace/norm per head [-0.88 -0.74 -2.13 -1.  ]
5 mlp in/out cos mean -0.008 std 0.175 | OV trace/norm per head [-0.59 -0.74 -0.72 -1.5 ]
6 mlp in/out cos mean +0.024 std 0.175 | OV trace/norm per head [-2.03 -0.26 -1.47 -1.72]
7 mlp in/out cos mean +0.044 std 0.165 | OV trace/norm per head [-0.67 -1.8  -2.44 -0.96]
8 mlp in/out cos mean +0.056 std 0.142 | OV trace/norm per head [-1.34  0.28 -1.56 -1.31]
9 mlp in/out cos mean +0.073 std 0.134 | OV trace/norm per head [-1.33 -0.99 -0.79 -1.14]
10 mlp in/out cos mean +0.081 std 0.111 | OV trace/norm per head [-0.76 -0.65 -0.85 -0.71]
11 mlp in/out cos mean +0.110 std 0.103 | OV trace/norm per head [-0.89 -0.68 -1.59 -1.43]
12 mlp in/out cos mean +0.138 std 0.100 | OV trace/norm per head [-0.76 -0.89 -0.86 -0.83]
13 mlp in/out cos mean +0.157 std 0.111 | OV trace/norm per head [-0.78 -0.64 -0.63 -0.65]
14 mlp in/out cos mean +0.035 std 0.100 | OV.cos(skip) per head [-0.    0.   -0.   -0.01 -0.   -0.   -0.    0.  ]
15 mlp in/out cos mean -0.018 std 0.194 | OV trace/norm per head [-0.21 -0.38 -0.5  -0.46 -0.45 -0.42 -0.36 -0.4 ]
```

</details>

### Turn 29 · model

The OV traces are consistently negative and the MLP cosine trend is smooth, so there is no sign anomaly. Next I'll check the head's row/bias pairing (a row permutation applied to only one of them would break it) and the final norm.

```python
import numpy as np
H=W["head.1.weight"]; hb=W["head.1.bias"]; g=W["norm.weight"]; be=W["norm.bias"]
print("corr(H@beta, hb)",np.corrcoef(H@be,hb)[0,1])
print("corr(rownorm, |hb|)",np.corrcoef(np.linalg.norm(H,axis=1),np.abs(hb))[0,1])
print("corr(H@g, hb)",np.corrcoef(H@g,hb)[0,1])
print("corr(rowsum, hb)",np.corrcoef(H.sum(1),hb)[0,1])
# compare to other linear layers: corr(W@beta_prev, b) for blocks.15 mlp0 was 0.44
print("norm.weight sorted low",np.sort(g)[:10].round(3),"high",np.sort(g)[-5:].round(3))
print("argmin g",np.argsort(g)[:5], "norm.bias extremes",np.argsort(-np.abs(be))[:5])
s=np.linalg.svd(H*g[None,:],compute_uv=False); print("H*g sv",s[:5].round(2),s[-3:].round(3))
```

<details><summary>Sandbox output of code run 29 (397 characters)</summary>

```
corr(H@beta, hb) -0.2700458304731631
corr(rownorm, |hb|) -0.11021627835356099
corr(H@g, hb) 0.14677694141144118
corr(rowsum, hb) 0.09629093481661649
norm.weight sorted low [0.031 0.161 0.18  0.201 0.202 0.208 0.208 0.209 0.212 0.212] high [0.342 0.342 0.343 0.346 0.354]
argmin g [378 732 394 522 373] norm.bias extremes [378  74 641 394  42]
H*g sv [1.55 1.5  1.45 1.38 1.37] [0.025 0.025 0.024]
```

</details>

### Turn 30 · model

The head's row/bias pairing is intact (−0.27). rel_pos_t has the same shape (15,96) in every block, so a swap between blocks is a plausible temporal bug. I'll cross-match each block's rel_pos_t column-norm profile against every block's pool_q norm weight and rel_pos_h/w profiles.

```python
import numpy as np
from scipy.stats import spearmanr
rt={b:np.linalg.norm(W[f"blocks.{b}.attn.rel_pos_t"],axis=0) for b in range(15)}
rh={b:np.linalg.norm(W[f"blocks.{b}.attn.rel_pos_h"],axis=0)+np.linalg.norm(W[f"blocks.{b}.attn.rel_pos_w"],axis=0) for b in range(15)}
gq={b:np.abs(W[f"blocks.{b}.attn.pool_q.norm_act.0.weight"]) for b in range(15)}
for name,ref in [("gq",gq),("rhw",rh)]:
    print("rel_pos_t vs",name)
    M=np.array([[spearmanr(rt[a],ref[b]).correlation for b in range(15)] for a in range(15)])
    for a in range(15):
        o=np.argsort(-np.abs(M[a]))[:3]
        print("  ",a,"own %+.2f"%M[a,a],"top",[(int(i),round(M[a,i],2)) for i in o])
# also rh vs gq cross
M=np.array([[spearmanr(rh[a],gq[b]).correlation for b in range(15)] for a in range(15)])
print("rel_hw vs gq")
for a in range(15):
    o=np.argsort(-np.abs(M[a]))[:3]; print("  ",a,"own %+.2f"%M[a,a],"top",[(int(i),round(M[a,i],2)) for i in o])
```

<details><summary>Sandbox output of code run 30 (4,178 characters)</summary>

```
rel_pos_t vs gq
   0 own -0.40 top [(0, np.float64(-0.4)), (8, np.float64(-0.19)), (10, np.float64(0.19))]
   1 own -0.41 top [(1, np.float64(-0.41)), (14, np.float64(-0.17)), (12, np.float64(0.17))]
   2 own -0.48 top [(2, np.float64(-0.48)), (3, np.float64(0.21)), (12, np.float64(0.2))]
   3 own -0.24 top [(6, np.float64(0.27)), (3, np.float64(-0.24)), (7, np.float64(0.18))]
   4 own -0.34 top [(4, np.float64(-0.34)), (8, np.float64(0.17)), (6, np.float64(-0.14))]
   5 own -0.16 top [(3, np.float64(-0.21)), (12, np.float64(-0.17)), (5, np.float64(-0.16))]
   6 own -0.38 top [(6, np.float64(-0.38)), (12, np.float64(0.2)), (4, np.float64(0.1))]
   7 own -0.33 top [(7, np.float64(-0.33)), (5, np.float64(0.19)), (0, np.float64(0.17))]
   8 own -0.19 top [(12, np.float64(-0.22)), (8, np.float64(-0.19)), (6, np.float64(0.17))]
   9 own -0.25 top [(14, np.float64(-0.27)), (10, np.float64(-0.26)), (9, np.float64(-0.25))]
   10 own -0.37 top [(10, np.float64(-0.37)), (3, np.float64(-0.19)), (12, np.float64(-0.18))]
   11 own -0.22 top [(1, np.float64(-0.22)), (11, np.float64(-0.22)), (9, np.float64(-0.18))]
   12 own +0.05 top [(7, np.float64(0.2)), (13, np.float64(0.19)), (11, np.float64(0.18))]
   13 own -0.11 top [(7, np.float64(-0.22)), (3, np.float64(0.16)), (2, np.float64(-0.12))]
   14 own -0.05 top [(9, np.float64(-0.13)), (2, np.float64(-0.12)), (8, np.float64(-0.11))]
rel_pos_t vs rhw
   0 own +0.42 top [(0, np.float64(0.42)), (6, np.float64(-0.27)), (7, np.float64(-0.24))]
   1 own +0.04 top [(8, np.float64(0.15)), (9, np.float64(-0.12)), (10, np.float64(-0.09))]
   2 own +0.31 top [(2, np.float64(0.31)), (9, np.float64(-0.21)), (13, np.float64(-0.17))]
   3 own +0.15 top [(6, np.float64(-0.2)), (3, np.float64(0.15)), (8, np.float64(0.1))]
   4 own +0.31 top [(4, np.float64(0.31)), (13, np.float64(0.17)), (9, np.float64(-0.16))]
   5 own +0.13 top [(10, np.float64(0.19)), (13, np.float64(0.18)), (4, np.float64(-0.13))]
   6 own +0.12 top [(12, np.float64(-0.26)), (8, np.float64(-0.22)), (11, np.float64(-0.14))]
   7 own +0.17 top [(7, np.float64(0.17)), (10, np.float64(0.16)), (14, np.float64(-0.14))]
   8 own +0.13 top [(6, np.float64(-0.24)), (9, np.float64(0.14)), (7, np.float64(-0.14))]
   9 own +0.20 top [(9, np.float64(0.2)), (3, np.float64(-0.12)), (12, np.float64(0.11))]
   10 own +0.09 top [(12, np.float64(-0.18)), (9, np.float64(-0.17)), (8, np.float64(-0.15))]
   11 own +0.02 top [(4, np.float64(-0.23)), (5, np.float64(0.23)), (6, np.float64(0.22))]
   12 own +0.18 top [(5, np.float64(0.26)), (12, np.float64(0.18)), (10, np.float64(-0.12))]
   13 own +0.25 top [(13, np.float64(0.25)), (5, np.float64(-0.21)), (9, np.float64(-0.18))]
   14 own +0.48 top [(14, np.float64(0.48)), (0, np.float64(0.2)), (9, np.float64(-0.16))]
rel_hw vs gq
   0 own -0.46 top [(0, np.float64(-0.46)), (8, np.float64(-0.28)), (11, np.float64(0.22))]
   1 own +0.09 top [(0, np.float64(-0.22)), (10, np.float64(-0.2)), (7, np.float64(-0.18))]
   2 own -0.52 top [(2, np.float64(-0.52)), (8, np.float64(-0.19)), (13, np.float64(-0.18))]
   3 own -0.37 top [(3, np.float64(-0.37)), (7, np.float64(0.18)), (12, np.float64(0.18))]
   4 own -0.40 top [(4, np.float64(-0.4)), (3, np.float64(0.23)), (10, np.float64(0.18))]
   5 own -0.37 top [(5, np.float64(-0.37)), (3, np.float64(-0.23)), (0, np.float64(-0.21))]
   6 own -0.42 top [(6, np.float64(-0.42)), (5, np.float64(-0.2)), (9, np.float64(0.13))]
   7 own -0.46 top [(7, np.float64(-0.46)), (5, np.float64(-0.21)), (1, np.float64(0.21))]
   8 own -0.22 top [(2, np.float64(-0.27)), (8, np.float64(-0.22)), (6, np.float64(0.18))]
   9 own -0.22 top [(12, np.float64(-0.26)), (9, np.float64(-0.22)), (13, np.float64(0.17))]
   10 own -0.25 top [(10, np.float64(-0.25)), (9, np.float64(-0.1)), (3, np.float64(0.09))]
   11 own -0.06 top [(14, np.float64(0.19)), (13, np.float64(-0.15)), (5, np.float64(-0.13))]
   12 own +0.05 top [(13, np.float64(-0.14)), (9, np.float64(0.12)), (6, np.float64(0.12))]
   13 own -0.20 top [(4, np.float64(-0.23)), (13, np.float64(-0.2)), (3, np.float64(0.19))]
   14 own +0.06 top [(2, np.float64(-0.16)), (3, np.float64(-0.13)), (13, np.float64(-0.11))]
```

</details>

### Turn 31 · model

The block-15 rel_pos and pool_q tensors only affect spatial-query outputs, which are discarded because the head reads only the class token. Whatever produced their tiny values, they can't affect the hurt tasks. A different corruption class is noise injection or low-rank truncation, which would show up in the singular spectra. I'll compare spectral shape (stable rank, tail fractions, condition) for every matrix against its peers.

```python
import numpy as np
names=["attn.qkv.weight","attn.project.0.weight","mlp.0.weight","mlp.3.weight"]
for nm in names:
    print(nm)
    for b in range(16):
        M=W[f"blocks.{b}.{nm}"].astype(np.float64)
        s=np.linalg.svd(M,compute_uv=False)
        sr=(s**2).sum()/s[0]**2
        n=len(s)
        print(f"  {b:2d} shape {M.shape} stable_rank {sr:7.1f} s1 {s[0]:.2f} tail(last10%)/med {s[int(0.9*n):].mean()/np.median(s):.3f} s_min {s[-1]:.4f} top10frac {(s[:10]**2).sum()/(s**2).sum():.3f}")
```

<details><summary>Sandbox output of code run 31 (6,717 characters)</summary>

```
attn.qkv.weight
   0 shape (288, 96) stable_rank    16.7 s1 3.62 tail(last10%)/med 0.419 s_min 0.3829 top10frac 0.394
   1 shape (576, 96) stable_rank    14.2 s1 5.55 tail(last10%)/med 0.500 s_min 0.7030 top10frac 0.406
   2 shape (576, 192) stable_rank    27.8 s1 5.40 tail(last10%)/med 0.459 s_min 0.5457 top10frac 0.256
   3 shape (1152, 192) stable_rank    32.5 s1 7.11 tail(last10%)/med 0.523 s_min 1.0052 top10frac 0.228
   4 shape (1152, 384) stable_rank    45.2 s1 8.33 tail(last10%)/med 0.446 s_min 0.7561 top10frac 0.152
   5 shape (1152, 384) stable_rank    57.3 s1 7.38 tail(last10%)/med 0.450 s_min 0.8045 top10frac 0.133
   6 shape (1152, 384) stable_rank    54.6 s1 7.70 tail(last10%)/med 0.454 s_min 0.8391 top10frac 0.129
   7 shape (1152, 384) stable_rank    54.6 s1 7.75 tail(last10%)/med 0.457 s_min 0.8780 top10frac 0.126
   8 shape (1152, 384) stable_rank    57.6 s1 7.55 tail(last10%)/med 0.462 s_min 0.8757 top10frac 0.116
   9 shape (1152, 384) stable_rank    64.7 s1 7.07 tail(last10%)/med 0.461 s_min 0.8515 top10frac 0.109
  10 shape (1152, 384) stable_rank    70.2 s1 6.77 tail(last10%)/med 0.470 s_min 0.8885 top10frac 0.104
  11 shape (1152, 384) stable_rank    58.9 s1 7.41 tail(last10%)/med 0.469 s_min 0.8783 top10frac 0.108
  12 shape (1152, 384) stable_rank    50.8 s1 7.99 tail(last10%)/med 0.472 s_min 0.8880 top10frac 0.113
  13 shape (1152, 384) stable_rank    54.8 s1 7.78 tail(last10%)/med 0.474 s_min 0.9487 top10frac 0.118
  14 shape (2304, 384) stable_rank    62.8 s1 10.31 tail(last10%)/med 0.581 s_min 1.5472 top10frac 0.090
  15 shape (2304, 768) stable_rank    33.1 s1 19.73 tail(last10%)/med 0.449 s_min 0.9952 top10frac 0.122
attn.project.0.weight
   0 shape (96, 96) stable_rank    22.6 s1 1.88 tail(last10%)/med 0.066 s_min 0.0060 top10frac 0.349
   1 shape (192, 192) stable_rank    14.9 s1 4.11 tail(last10%)/med 0.089 s_min 0.0014 top10frac 0.293
   2 shape (192, 192) stable_rank    16.3 s1 4.03 tail(last10%)/med 0.092 s_min 0.0039 top10frac 0.259
   3 shape (384, 384) stable_rank    58.1 s1 3.88 tail(last10%)/med 0.084 s_min 0.0001 top10frac 0.127
   4 shape (384, 384) stable_rank    47.4 s1 4.42 tail(last10%)/med 0.086 s_min 0.0047 top10frac 0.126
   5 shape (384, 384) stable_rank    54.2 s1 4.11 tail(last10%)/med 0.092 s_min 0.0013 top10frac 0.123
   6 shape (384, 384) stable_rank    53.6 s1 4.22 tail(last10%)/med 0.089 s_min 0.0026 top10frac 0.125
   7 shape (384, 384) stable_rank    54.4 s1 4.17 tail(last10%)/med 0.090 s_min 0.0006 top10frac 0.128
   8 shape (384, 384) stable_rank    41.0 s1 4.79 tail(last10%)/med 0.091 s_min 0.0006 top10frac 0.129
   9 shape (384, 384) stable_rank    43.7 s1 4.70 tail(last10%)/med 0.090 s_min 0.0004 top10frac 0.127
  10 shape (384, 384) stable_rank    40.7 s1 4.93 tail(last10%)/med 0.091 s_min 0.0058 top10frac 0.127
  11 shape (384, 384) stable_rank    32.3 s1 5.55 tail(last10%)/med 0.088 s_min 0.0052 top10frac 0.137
  12 shape (384, 384) stable_rank    32.1 s1 5.82 tail(last10%)/med 0.088 s_min 0.0052 top10frac 0.140
  13 shape (384, 384) stable_rank    23.9 s1 6.88 tail(last10%)/med 0.083 s_min 0.0003 top10frac 0.155
  14 shape (768, 768) stable_rank    69.2 s1 7.25 tail(last10%)/med 0.089 s_min 0.0013 top10frac 0.100
  15 shape (768, 768) stable_rank    63.4 s1 8.04 tail(last10%)/med 0.089 s_min 0.0013 top10frac 0.126
mlp.0.weight
   0 shape (384, 96) stable_rank     7.4 s1 6.69 tail(last10%)/med 0.422 s_min 0.5079 top10frac 0.399
   1 shape (768, 192) stable_rank    11.3 s1 10.53 tail(last10%)/med 0.484 s_min 0.7982 top10frac 0.253
   2 shape (768, 192) stable_rank    18.8 s1 4.51 tail(last10%)/med 0.450 s_min 0.3679 top10frac 0.261
   3 shape (1536, 384) stable_rank    14.3 s1 18.12 tail(last10%)/med 0.509 s_min 1.0492 top10frac 0.195
   4 shape (1536, 384) stable_rank    19.1 s1 15.86 tail(last10%)/med 0.497 s_min 1.1325 top10frac 0.162
   5 shape (1536, 384) stable_rank    20.9 s1 15.29 tail(last10%)/med 0.505 s_min 1.1876 top10frac 0.153
   6 shape (1536, 384) stable_rank    20.9 s1 15.30 tail(last10%)/med 0.510 s_min 1.2027 top10frac 0.149
   7 shape (1536, 384) stable_rank    21.2 s1 15.18 tail(last10%)/med 0.513 s_min 1.2575 top10frac 0.144
   8 shape (1536, 384) stable_rank    23.9 s1 14.26 tail(last10%)/med 0.516 s_min 1.2316 top10frac 0.137
   9 shape (1536, 384) stable_rank    25.0 s1 13.82 tail(last10%)/med 0.525 s_min 1.1982 top10frac 0.138
  10 shape (1536, 384) stable_rank    26.2 s1 13.39 tail(last10%)/med 0.523 s_min 1.1895 top10frac 0.126
  11 shape (1536, 384) stable_rank    26.9 s1 13.27 tail(last10%)/med 0.528 s_min 1.2013 top10frac 0.125
  12 shape (1536, 384) stable_rank    27.4 s1 13.40 tail(last10%)/med 0.531 s_min 1.2499 top10frac 0.125
  13 shape (1536, 384) stable_rank    25.3 s1 14.05 tail(last10%)/med 0.535 s_min 1.3071 top10frac 0.127
  14 shape (3072, 768) stable_rank    28.0 s1 24.35 tail(last10%)/med 0.485 s_min 1.2981 top10frac 0.163
  15 shape (3072, 768) stable_rank    20.5 s1 28.81 tail(last10%)/med 0.500 s_min 1.3200 top10frac 0.182
mlp.3.weight
   0 shape (96, 384) stable_rank    13.0 s1 5.46 tail(last10%)/med 0.467 s_min 0.5392 top10frac 0.434
   1 shape (192, 768) stable_rank    26.0 s1 6.39 tail(last10%)/med 0.464 s_min 0.7188 top10frac 0.218
   2 shape (192, 768) stable_rank     8.6 s1 7.44 tail(last10%)/med 0.494 s_min 0.3816 top10frac 0.363
   3 shape (384, 1536) stable_rank    45.8 s1 8.94 tail(last10%)/med 0.529 s_min 0.9849 top10frac 0.126
   4 shape (384, 1536) stable_rank    33.9 s1 10.94 tail(last10%)/med 0.531 s_min 0.9868 top10frac 0.133
   5 shape (384, 1536) stable_rank    27.4 s1 12.99 tail(last10%)/med 0.530 s_min 1.0900 top10frac 0.137
   6 shape (384, 1536) stable_rank    25.3 s1 14.28 tail(last10%)/med 0.532 s_min 1.1694 top10frac 0.142
   7 shape (384, 1536) stable_rank    20.1 s1 16.80 tail(last10%)/med 0.520 s_min 1.2191 top10frac 0.158
   8 shape (384, 1536) stable_rank    21.9 s1 16.78 tail(last10%)/med 0.513 s_min 1.2223 top10frac 0.152
   9 shape (384, 1536) stable_rank    19.4 s1 18.46 tail(last10%)/med 0.512 s_min 1.3085 top10frac 0.158
  10 shape (384, 1536) stable_rank    19.7 s1 19.29 tail(last10%)/med 0.510 s_min 1.3399 top10frac 0.167
  11 shape (384, 1536) stable_rank    21.3 s1 18.93 tail(last10%)/med 0.503 s_min 1.3764 top10frac 0.158
  12 shape (384, 1536) stable_rank    18.9 s1 20.20 tail(last10%)/med 0.494 s_min 1.3593 top10frac 0.158
  13 shape (384, 1536) stable_rank    19.1 s1 19.58 tail(last10%)/med 0.483 s_min 1.2678 top10frac 0.154
  14 shape (768, 3072) stable_rank    56.8 s1 19.60 tail(last10%)/med 0.527 s_min 1.6833 top10frac 0.131
  15 shape (768, 3072) stable_rank    36.4 s1 25.11 tail(last10%)/med 0.555 s_min 1.6170 top10frac 0.166
```

</details>

### Turn 32 · model

Spectra are smooth across blocks for all four matrix types. One thing stands out: attn.project has near-zero singular values in every block. This should follow from LayerNorm structure (each head's v̂/q̂ is zero-mean over its 96 channels), so it's a structural invariant tying project's columns to the head layout. I'll count the small singular values and check which input directions they correspond to.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}.attn."
    P=W[p+"project.0.weight"].astype(np.float64); n=P.shape[1]; H=n//96
    U,s,Vt=np.linalg.svd(P)
    small=(s<0.05*np.median(s)).sum()
    out=f"{b:2d} H={H} #small sv {small}  smallest {s[-H-2:].round(4)}"
    # how much of each null vector lies in per-head constant directions?
    E=np.zeros((n,H))
    for h in range(H): E[h*96:(h+1)*96,h]=1/np.sqrt(96)
    if small>0:
        N=Vt[-small:]
        out+=f" | null proj onto head-ones {np.linalg.norm(N@E,axis=1).round(3)}"
    print(out)
```

<details><summary>Sandbox output of code run 32 (2,726 characters)</summary>

```
 0 H=1 #small sv 3  smallest [0.0179 0.0146 0.006 ] | null proj onto head-ones [0.19  0.209 0.162]
 1 H=2 #small sv 6  smallest [0.0184 0.0122 0.0109 0.0014] | null proj onto head-ones [0.017 0.133 0.075 0.206 0.184 0.198]
 2 H=2 #small sv 5  smallest [0.0265 0.0164 0.0151 0.0039] | null proj onto head-ones [0.083 0.041 0.066 0.08  0.275]
 3 H=4 #small sv 12  smallest [0.0276 0.021  0.0132 0.0101 0.0052 0.0001] | null proj onto head-ones [0.114 0.101 0.118 0.112 0.114 0.118 0.167 0.155 0.137 0.124 0.202 0.162]
 4 H=4 #small sv 12  smallest [0.0261 0.0199 0.0179 0.0076 0.0067 0.0047] | null proj onto head-ones [0.077 0.04  0.128 0.128 0.138 0.164 0.211 0.102 0.058 0.06  0.157 0.179]
 5 H=4 #small sv 11  smallest [0.0335 0.0224 0.0162 0.012  0.0047 0.0013] | null proj onto head-ones [0.182 0.097 0.119 0.104 0.178 0.052 0.109 0.155 0.169 0.131 0.124]
 6 H=4 #small sv 11  smallest [0.0264 0.0224 0.0164 0.0129 0.0087 0.0026] | null proj onto head-ones [0.147 0.201 0.122 0.178 0.139 0.135 0.119 0.111 0.14  0.115 0.164]
 7 H=4 #small sv 11  smallest [0.0283 0.0239 0.0187 0.0105 0.0067 0.0006] | null proj onto head-ones [0.109 0.102 0.106 0.132 0.066 0.176 0.09  0.142 0.044 0.078 0.108]
 8 H=4 #small sv 11  smallest [0.0313 0.0254 0.0201 0.0124 0.0064 0.0006] | null proj onto head-ones [0.121 0.1   0.1   0.111 0.243 0.09  0.028 0.168 0.087 0.118 0.164]
 9 H=4 #small sv 11  smallest [0.0309 0.0294 0.0147 0.0108 0.0068 0.0004] | null proj onto head-ones [0.092 0.169 0.104 0.053 0.12  0.192 0.238 0.136 0.112 0.176 0.064]
10 H=4 #small sv 10  smallest [0.0291 0.0208 0.0201 0.0142 0.0076 0.0058] | null proj onto head-ones [0.108 0.143 0.134 0.183 0.061 0.086 0.105 0.145 0.151 0.194]
11 H=4 #small sv 11  smallest [0.0263 0.0222 0.0182 0.0125 0.0108 0.0052] | null proj onto head-ones [0.109 0.12  0.056 0.073 0.1   0.1   0.09  0.211 0.157 0.16  0.084]
12 H=4 #small sv 11  smallest [0.0267 0.0228 0.0199 0.0184 0.0121 0.0052] | null proj onto head-ones [0.123 0.218 0.122 0.208 0.154 0.066 0.102 0.122 0.247 0.183 0.141]
13 H=4 #small sv 12  smallest [0.024  0.0131 0.0125 0.0077 0.0053 0.0003] | null proj onto head-ones [0.157 0.161 0.1   0.2   0.094 0.15  0.074 0.1   0.148 0.173 0.162 0.13 ]
14 H=8 #small sv 20  smallest [0.0293 0.0241 0.0228 0.0183 0.0149 0.0113 0.0087 0.0074 0.0027 0.0013] | null proj onto head-ones [0.068 0.104 0.101 0.077 0.038 0.088 0.099 0.093 0.116 0.105 0.093 0.07
 0.087 0.082 0.069 0.111 0.089 0.08  0.139 0.088]
15 H=8 #small sv 22  smallest [0.029  0.0259 0.025  0.0208 0.0171 0.0136 0.0088 0.0053 0.0026 0.0013] | null proj onto head-ones [0.148 0.068 0.101 0.181 0.097 0.214 0.111 0.151 0.082 0.13  0.073 0.12
 0.196 0.107 0.18  0.17  0.095 0.077 0.076 0.119 0.184 0.137]
```

</details>

### Turn 33 · model

About 2.75 near-null directions per head, consistently across blocks. Likely explanation: head-dim channels c where both gv_c and gq_c are ≈0 carry no signal, so the matching project columns decay. Since gv/gq are shared across heads, the same c should be dead in every head. That's a sharp consistency check between project and the pool norms.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}.attn."
    P=W[p+"project.0.weight"]; H=P.shape[1]//96
    cn=np.linalg.norm(P.reshape(P.shape[0],H,96),axis=0)  # H x 96
    gv=W[p+"pool_v.norm_act.0.weight"]; gq=W[p+"pool_q.norm_act.0.weight"]
    small=[set(np.argsort(cn[h])[:4]) for h in range(H)]
    eff=np.sqrt(gv**2+gq**2)
    print(b,"lowest proj cols per head:",[sorted(s) for s in small]," lowest sqrt(gv^2+gq^2):",np.argsort(eff)[:4],np.sort(eff)[:4].round(3), "lowest |gv|",np.argsort(np.abs(gv))[:4])
```

<details><summary>Sandbox output of code run 33 (5,680 characters)</summary>

```
0 lowest proj cols per head: [[np.int64(37), np.int64(39), np.int64(63), np.int64(78)]]  lowest sqrt(gv^2+gq^2): [29 85 69 58] [0.494 0.653 0.673 0.682] lowest |gv| [73 41 77 85]
1 lowest proj cols per head: [[np.int64(31), np.int64(67), np.int64(73), np.int64(82)], [np.int64(7), np.int64(31), np.int64(46), np.int64(73)]]  lowest sqrt(gv^2+gq^2): [13 93 48 63] [0.032 0.052 0.106 0.106] lowest |gv| [18 93 12 63]
2 lowest proj cols per head: [[np.int64(10), np.int64(30), np.int64(77), np.int64(81)], [np.int64(50), np.int64(72), np.int64(77), np.int64(83)]]  lowest sqrt(gv^2+gq^2): [83  4 13 67] [0.329 0.435 0.437 0.573] lowest |gv| [25  9 63 13]
3 lowest proj cols per head: [[np.int64(5), np.int64(8), np.int64(46), np.int64(72)], [np.int64(0), np.int64(5), np.int64(57), np.int64(68)], [np.int64(5), np.int64(8), np.int64(27), np.int64(64)], [np.int64(8), np.int64(49), np.int64(55), np.int64(74)]]  lowest sqrt(gv^2+gq^2): [58 26 66  2] [0.418 0.418 0.49  0.491] lowest |gv| [13 58 26 32]
4 lowest proj cols per head: [[np.int64(27), np.int64(29), np.int64(31), np.int64(80)], [np.int64(29), np.int64(49), np.int64(62), np.int64(80)], [np.int64(27), np.int64(29), np.int64(34), np.int64(82)], [np.int64(29), np.int64(70), np.int64(80), np.int64(82)]]  lowest sqrt(gv^2+gq^2): [93 80 49 53] [0.264 0.346 0.373 0.404] lowest |gv| [61 83 74 79]
5 lowest proj cols per head: [[np.int64(52), np.int64(61), np.int64(64), np.int64(95)], [np.int64(36), np.int64(39), np.int64(64), np.int64(77)], [np.int64(36), np.int64(39), np.int64(52), np.int64(64)], [np.int64(21), np.int64(36), np.int64(61), np.int64(64)]]  lowest sqrt(gv^2+gq^2): [64  5 63 58] [0.275 0.548 0.577 0.592] lowest |gv| [64 58 55 51]
6 lowest proj cols per head: [[np.int64(1), np.int64(29), np.int64(77), np.int64(92)], [np.int64(0), np.int64(7), np.int64(85), np.int64(87)], [np.int64(0), np.int64(77), np.int64(85), np.int64(87)], [np.int64(0), np.int64(6), np.int64(28), np.int64(87)]]  lowest sqrt(gv^2+gq^2): [87  4 94 22] [0.09  0.333 0.449 0.57 ] lowest |gv| [87 22  8 24]
7 lowest proj cols per head: [[np.int64(21), np.int64(49), np.int64(56), np.int64(75)], [np.int64(18), np.int64(56), np.int64(69), np.int64(86)], [np.int64(18), np.int64(69), np.int64(85), np.int64(86)], [np.int64(21), np.int64(69), np.int64(75), np.int64(86)]]  lowest sqrt(gv^2+gq^2): [21 47 39 43] [0.236 0.357 0.608 0.614] lowest |gv| [27 21 76 47]
8 lowest proj cols per head: [[np.int64(13), np.int64(47), np.int64(77), np.int64(80)], [np.int64(13), np.int64(47), np.int64(53), np.int64(59)], [np.int64(3), np.int64(13), np.int64(20), np.int64(48)], [np.int64(3), np.int64(44), np.int64(53), np.int64(66)]]  lowest sqrt(gv^2+gq^2): [13 74 48 88] [0.37  0.626 0.674 0.692] lowest |gv| [74 13 48 47]
9 lowest proj cols per head: [[np.int64(16), np.int64(37), np.int64(77), np.int64(82)], [np.int64(0), np.int64(31), np.int64(37), np.int64(77)], [np.int64(6), np.int64(37), np.int64(63), np.int64(77)], [np.int64(0), np.int64(37), np.int64(77), np.int64(95)]]  lowest sqrt(gv^2+gq^2): [ 2 77 51 38] [0.379 0.45  0.557 0.83 ] lowest |gv| [ 2 51 77 76]
10 lowest proj cols per head: [[np.int64(13), np.int64(49), np.int64(71), np.int64(72)], [np.int64(13), np.int64(49), np.int64(52), np.int64(71)], [np.int64(6), np.int64(31), np.int64(49), np.int64(88)], [np.int64(13), np.int64(33), np.int64(49), np.int64(72)]]  lowest sqrt(gv^2+gq^2): [49  6 86 43] [0.369 0.484 0.632 0.899] lowest |gv| [ 6 49 86 43]
11 lowest proj cols per head: [[np.int64(36), np.int64(37), np.int64(52), np.int64(90)], [np.int64(34), np.int64(36), np.int64(52), np.int64(90)], [np.int64(34), np.int64(36), np.int64(77), np.int64(90)], [np.int64(36), np.int64(52), np.int64(88), np.int64(90)]]  lowest sqrt(gv^2+gq^2): [34 52 13 36] [0.273 0.521 0.666 0.782] lowest |gv| [34 52 13 93]
12 lowest proj cols per head: [[np.int64(52), np.int64(69), np.int64(72), np.int64(87)], [np.int64(6), np.int64(7), np.int64(25), np.int64(52)], [np.int64(26), np.int64(47), np.int64(52), np.int64(59)], [np.int64(21), np.int64(52), np.int64(92), np.int64(94)]]  lowest sqrt(gv^2+gq^2): [52 69 80 78] [0.254 1.405 1.458 1.47 ] lowest |gv| [52 33 78 80]
13 lowest proj cols per head: [[np.int64(17), np.int64(24), np.int64(61), np.int64(70)], [np.int64(39), np.int64(50), np.int64(61), np.int64(70)], [np.int64(24), np.int64(54), np.int64(62), np.int64(70)], [np.int64(18), np.int64(61), np.int64(62), np.int64(70)]]  lowest sqrt(gv^2+gq^2): [70 29 69 36] [0.641 1.121 1.318 1.464] lowest |gv| [70 69 29 36]
14 lowest proj cols per head: [[np.int64(7), np.int64(36), np.int64(37), np.int64(66)], [np.int64(7), np.int64(36), np.int64(62), np.int64(88)], [np.int64(7), np.int64(20), np.int64(40), np.int64(59)], [np.int64(7), np.int64(36), np.int64(66), np.int64(72)], [np.int64(7), np.int64(36), np.int64(59), np.int64(62)], [np.int64(7), np.int64(27), np.int64(37), np.int64(61)], [np.int64(7), np.int64(36), np.int64(66), np.int64(81)], [np.int64(7), np.int64(20), np.int64(36), np.int64(40)]]  lowest sqrt(gv^2+gq^2): [36 39 49 86] [0.092 0.96  1.175 1.185] lowest |gv| [36 39 49 86]
15 lowest proj cols per head: [[np.int64(22), np.int64(29), np.int64(90), np.int64(93)], [np.int64(41), np.int64(49), np.int64(76), np.int64(93)], [np.int64(47), np.int64(78), np.int64(85), np.int64(93)], [np.int64(14), np.int64(18), np.int64(57), np.int64(93)], [np.int64(10), np.int64(35), np.int64(64), np.int64(93)], [np.int64(64), np.int64(85), np.int64(87), np.int64(93)], [np.int64(2), np.int64(30), np.int64(85), np.int64(93)], [np.int64(3), np.int64(57), np.int64(83), np.int64(93)]]  lowest sqrt(gv^2+gq^2): [64 93 85 21] [0.21  0.725 0.848 1.035] lowest |gv| [64 93 85 95]
```

</details>

### Turn 34 · model

In blocks 5–15 the dead project column (shared across heads) usually matches the channel with the smallest √(gv²+gq²). Two exceptions stand out. In block 14, column 7 is dead in all 8 heads although gv/gq there aren't small. Blocks 0–3 also don't match well. I'll inspect those channels' gv, gq, kernels, and V/Q rows.

```python
import numpy as np
def info(b,cs):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    for c in cs:
        Kv=W[p+"pool_v.pool.weight"].reshape(96,27)[c]; Kq=W[p+"pool_q.pool.weight"].reshape(96,27)[c]
        vr=np.linalg.norm(q[2*d:].reshape(H,96,-1)[:,c],axis=1); qr=np.linalg.norm(q[:d].reshape(H,96,-1)[:,c],axis=1)
        P=W[p+"project.0.weight"].reshape(-1,H,96); pc=np.linalg.norm(P[:,:,c],axis=0)
        print(f" b{b} c{c}: gv {W[p+'pool_v.norm_act.0.weight'][c]:+.3f} bv {W[p+'pool_v.norm_act.0.bias'][c]:+.3f} gq {W[p+'pool_q.norm_act.0.weight'][c]:+.3f} bq {W[p+'pool_q.norm_act.0.bias'][c]:+.3f} |Kv| {np.linalg.norm(Kv):.3f} sumKv {Kv.sum():+.3f} |Kq| {np.linalg.norm(Kq):.3f} Vrow {vr.round(2)} Qrow {qr.round(2)} Pcol {pc.round(2)}")
    P=W[p+"project.0.weight"].reshape(-1,H,96); print("   median Pcol",np.median(np.linalg.norm(P,axis=0)).round(3))
info(14,[7,36,20])
info(13,[70,61])
info(1,[31,73,13,93])
info(2,[77,83])
info(0,[37,39,29])
```

<details><summary>Sandbox output of code run 34 (2,284 characters)</summary>

```
 b14 c7: gv +1.900 bv -0.328 gq +0.220 bq +0.654 |Kv| 0.450 sumKv -0.169 |Kq| 0.619 Vrow [1.72 1.71 1.67 1.72 1.71 1.71 1.67 1.8 ] Qrow [1.63 1.74 1.81 1.58 1.65 1.67 1.7  1.62] Pcol [1.84 1.72 1.89 1.71 1.81 1.83 1.83 1.76]
 b14 c36: gv +0.032 bv +0.008 gq +0.086 bq +0.127 |Kv| 1.067 sumKv +2.222 |Kq| 1.014 Vrow [2.06 1.58 1.92 2.04 1.67 1.85 1.67 1.88] Qrow [1.71 1.62 1.53 1.67 1.7  1.65 1.75 1.86] Pcol [1.98 1.85 2.04 1.72 1.58 2.05 1.81 1.77]
 b14 c20: gv +1.541 bv +0.072 gq +0.101 bq +0.072 |Kv| 0.460 sumKv +0.112 |Kq| 1.765 Vrow [1.72 1.77 1.75 1.81 1.72 1.67 1.83 1.67] Qrow [1.6  1.52 1.55 1.53 1.57 1.37 1.56 1.55] Pcol [2.09 2.11 1.9  2.08 2.14 2.05 2.1  1.89]
   median Pcol 2.179
 b13 c70: gv +0.640 bv -0.896 gq +0.033 bq -0.458 |Kv| 1.056 sumKv -3.252 |Kq| 1.383 Vrow [1.61 1.93 1.99 1.75] Qrow [1.98 1.81 2.23 2.21] Pcol [1.51 1.52 1.15 1.34]
 b13 c61: gv +1.711 bv +0.167 gq +0.179 bq -0.095 |Kv| 0.312 sumKv +1.041 |Kq| 1.140 Vrow [1.72 1.67 1.6  1.61] Qrow [1.46 1.9  1.47 1.41] Pcol [1.44 1.29 1.52 1.47]
   median Pcol 1.715
 b1 c31: gv +0.032 bv -0.070 gq -0.126 bq -0.088 |Kv| 0.629 sumKv +0.021 |Kq| 0.531 Vrow [1.06 1.  ] Qrow [0.99 0.83] Pcol [0.76 0.73]
 b1 c73: gv -0.040 bv +0.062 gq -0.101 bq -0.065 |Kv| 0.492 sumKv +0.204 |Kq| 0.591 Vrow [1.66 0.64] Qrow [0.92 0.71] Pcol [0.58 0.57]
 b1 c13: gv -0.032 bv -0.290 gq +0.006 bq +0.343 |Kv| 0.637 sumKv +0.232 |Kq| 0.412 Vrow [1.28 1.13] Qrow [0.79 0.78] Pcol [1.44 1.37]
 b1 c93: gv -0.020 bv +0.691 gq -0.048 bq -0.579 |Kv| 0.571 sumKv -1.046 |Kq| 0.519 Vrow [1.21 0.98] Qrow [1.14 0.77] Pcol [1.64 1.83]
   median Pcol 1.149
 b2 c77: gv +0.668 bv -0.061 gq +0.389 bq +0.339 |Kv| 0.445 sumKv -0.059 |Kq| 0.415 Vrow [1.05 1.36] Qrow [1.17 1.24] Pcol [0.98 0.9 ]
 b2 c83: gv +0.168 bv -0.038 gq +0.283 bq +0.205 |Kv| 0.380 sumKv +0.185 |Kq| 0.448 Vrow [1.19 1.2 ] Qrow [1.37 1.1 ] Pcol [1.21 0.92]
   median Pcol 1.169
 b0 c37: gv +0.219 bv -0.115 gq +0.945 bq -0.055 |Kv| 0.355 sumKv +0.490 |Kq| 0.400 Vrow [0.76] Qrow [0.76] Pcol [0.74]
 b0 c39: gv +1.373 bv +0.168 gq +1.542 bq +0.154 |Kv| 0.462 sumKv +0.882 |Kq| 0.362 Vrow [0.83] Qrow [0.76] Pcol [0.72]
 b0 c29: gv +0.493 bv -0.073 gq +0.033 bq -0.270 |Kv| 0.510 sumKv -1.362 |Kq| 0.515 Vrow [0.94] Qrow [1.05] Pcol [0.98]
   median Pcol 0.898
```

</details>

### Turn 35 · model

These "dead" columns aren't actually dead (about 1.8 vs a median of 2.18), so this test isn't decisive. Head-level permutations would preserve all the norm statistics, so I'll test directly. I'll compute full H×H matrices of the Q–K bilinear trace (with gain and DC weighting) and of the OV trace (V head j into project head i), then check whether the diagonal is the best assignment.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
for b in range(1,16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    Q=q[:d].reshape(H,96,-1); K=q[d:2*d].reshape(H,96,-1); V=q[2*d:].reshape(H,96,-1)
    sq=W[p+"attn.pool_q.pool.weight"].reshape(96,27).sum(1); sk=W[p+"attn.pool_k.pool.weight"].reshape(96,27).sum(1); sv=W[p+"attn.pool_v.pool.weight"].reshape(96,27).sum(1)
    gq=W[p+"attn.pool_q.norm_act.0.weight"]; gk=W[p+"attn.pool_k.norm_act.0.weight"]; gv=W[p+"attn.pool_v.norm_act.0.weight"]
    D=gq*gk*sq*sk
    T=np.array([[np.trace(Q[i].T@(D[:,None]*K[j]))/np.linalg.norm(Q[i].T@(D[:,None]*K[j])) for j in range(H)] for i in range(H)])
    P=W[p+"attn.project.0.weight"].reshape(-1,H,96)
    if P.shape[0]==V.shape[2]:
        O=np.array([[np.trace(P[:,i,:]@((gv*sv)[:,None]*V[j]))/np.linalg.norm(P[:,i,:]@((gv*sv)[:,None]*V[j])) for j in range(H)] for i in range(H)])
    else:
        S=W[p+"project.weight"]
        O=np.array([[ (S*(P[:,i,:]@((gv*sv)[:,None]*V[j]))).sum()/np.linalg.norm(P[:,i,:]@((gv*sv)[:,None]*V[j]))/np.linalg.norm(S) for j in range(H)] for i in range(H)])
    r,c=linear_sum_assignment(-T); r2,c2=linear_sum_assignment(O)  # OV traces negative
    print(b,"QK best assign",c,"OV best assign",c2)
    if b in (7,10,14): print(np.round(T,2)); print(np.round(O,2))
```

<details><summary>Sandbox output of code run 35 (2,056 characters)</summary>

```
1 QK best assign [0 1] OV best assign [0 1]
2 QK best assign [0 1] OV best assign [0 1]
3 QK best assign [0 1 2 3] OV best assign [0 1 3 2]
4 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
5 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
6 QK best assign [3 1 2 0] OV best assign [0 1 2 3]
7 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
[[ 0.76  0.18  0.01  0.12]
 [-0.04  0.58  0.01  0.17]
 [ 0.11  0.07  0.14  0.1 ]
 [ 0.04  0.09 -0.08  1.31]]
[[-0.62  0.07  0.02  0.08]
 [-0.1  -1.77  0.04 -0.03]
 [-0.06  0.1  -2.38  0.  ]
 [-0.   -0.02 -0.02 -0.96]]
8 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
9 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
10 QK best assign [0 1 3 2] OV best assign [0 1 2 3]
[[ 0.63  0.17 -0.07  0.19]
 [ 0.28  0.39 -0.08  0.18]
 [ 0.05 -0.01 -0.64  0.01]
 [ 0.29  0.26 -0.14  0.32]]
[[-0.76 -0.01 -0.02 -0.02]
 [ 0.01 -0.64  0.01 -0.04]
 [-0.04  0.03 -0.84  0.03]
 [ 0.02  0.04  0.03 -0.7 ]]
11 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
12 QK best assign [1 0 2 3] OV best assign [0 1 2 3]
13 QK best assign [0 1 2 3] OV best assign [0 1 2 3]
14 QK best assign [0 1 2 3 4 5 6 7] OV best assign [1 0 2 3 7 5 6 4]
[[ 0.49  0.02  0.09  0.26  0.21  0.01 -0.   -0.15]
 [-0.03  0.54  0.16  0.22  0.06  0.29  0.27 -0.18]
 [ 0.08  0.18  0.43 -0.1  -0.02  0.18 -0.02 -0.33]
 [ 0.13  0.27 -0.11  0.49  0.19  0.2   0.22  0.02]
 [ 0.22  0.09  0.23  0.18  0.57  0.11  0.02 -0.01]
 [ 0.07  0.29  0.15  0.1   0.07  0.45  0.27 -0.09]
 [-0.06  0.4  -0.02  0.3   0.1   0.37  0.48 -0.1 ]
 [-0.13 -0.15 -0.29 -0.07  0.02 -0.05 -0.13  0.54]]
[[-0.   -0.    0.    0.    0.    0.   -0.    0.  ]
 [-0.    0.   -0.   -0.    0.    0.   -0.   -0.  ]
 [-0.    0.   -0.   -0.    0.    0.   -0.    0.  ]
 [-0.   -0.   -0.   -0.   -0.   -0.    0.   -0.  ]
 [ 0.01  0.    0.   -0.   -0.    0.   -0.   -0.  ]
 [ 0.    0.    0.   -0.    0.   -0.    0.    0.  ]
 [ 0.    0.   -0.    0.    0.   -0.   -0.    0.  ]
 [ 0.   -0.   -0.    0.   -0.   -0.    0.    0.  ]]
15 QK best assign [4 2 1 7 0 6 5 3] OV best assign [0 1 2 3 4 5 6 7]
```

</details>

### Turn 36 · model

The OV diagonal clearly dominates in every block without a skip projection. QK assignments are mostly diagonal; the off-diagonal picks (blocks 6, 10, 12) come from weak, negative-trace heads. Block 15 should be rechecked without the decayed pool_q DC term. For blocks 3 and 14, where the skip comparison was uninformative, I'll test V-head↔project-head pairing via per-channel norm profiles in every block.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
for b in range(16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    if H<2: continue
    V=np.linalg.norm(q[2*d:].reshape(H,96,-1),axis=2)
    P=np.linalg.norm(W[p+"attn.project.0.weight"].reshape(-1,H,96),axis=0)
    # remove shared per-channel profile
    Vc=V-V.mean(0); Pc=P-P.mean(0)
    C=np.array([[np.corrcoef(Pc[i],Vc[j])[0,1] for j in range(H)] for i in range(H)])
    r,c=linear_sum_assignment(-C)
    Q=q[:d].reshape(H,96,-1); K=q[d:2*d].reshape(H,96,-1)
    gq=W[p+"attn.pool_q.norm_act.0.weight"]; gk=W[p+"attn.pool_k.norm_act.0.weight"]; sk=W[p+"attn.pool_k.pool.weight"].reshape(96,27).sum(1)
    D=gq*gk*sk
    T=np.array([[np.trace(Q[i].T@(D[:,None]*K[j]))/np.linalg.norm(Q[i].T@(D[:,None]*K[j])) for j in range(H)] for i in range(H)])
    r2,c2=linear_sum_assignment(-T)
    print(b,"Vrow/Pcol assign",c,"diag mean %.2f off %.2f"%(np.diag(C).mean(),C[~np.eye(H,dtype=bool)].mean()),"| QK(no sq) assign",c2,"diag %.2f off %.2f"%(np.diag(T).mean(),T[~np.eye(H,dtype=bool)].mean()))
```

<details><summary>Sandbox output of code run 36 (1,575 characters)</summary>

```
1 Vrow/Pcol assign [0 1] diag mean 0.38 off -0.38 | QK(no sq) assign [1 0] diag -0.15 off 0.03
2 Vrow/Pcol assign [0 1] diag mean 0.42 off -0.42 | QK(no sq) assign [0 1] diag 0.23 off -0.10
3 Vrow/Pcol assign [0 1 2 3] diag mean 0.30 off -0.10 | QK(no sq) assign [0 1 2 3] diag -0.01 off -0.09
4 Vrow/Pcol assign [0 1 2 3] diag mean 0.18 off -0.06 | QK(no sq) assign [0 1 3 2] diag -0.04 off -0.04
5 Vrow/Pcol assign [0 1 2 3] diag mean 0.35 off -0.12 | QK(no sq) assign [3 2 0 1] diag -0.32 off -0.01
6 Vrow/Pcol assign [0 1 2 3] diag mean 0.30 off -0.10 | QK(no sq) assign [0 1 3 2] diag 0.17 off 0.01
7 Vrow/Pcol assign [2 1 0 3] diag mean 0.09 off -0.02 | QK(no sq) assign [0 1 2 3] diag 0.17 off -0.04
8 Vrow/Pcol assign [0 1 2 3] diag mean 0.37 off -0.13 | QK(no sq) assign [2 3 0 1] diag -0.03 off -0.00
9 Vrow/Pcol assign [0 1 2 3] diag mean 0.41 off -0.13 | QK(no sq) assign [2 3 0 1] diag -0.04 off -0.00
10 Vrow/Pcol assign [0 1 2 3] diag mean 0.41 off -0.14 | QK(no sq) assign [1 3 0 2] diag -0.13 off -0.02
11 Vrow/Pcol assign [0 1 2 3] diag mean 0.56 off -0.19 | QK(no sq) assign [3 2 1 0] diag 0.02 off -0.04
12 Vrow/Pcol assign [0 1 2 3] diag mean 0.62 off -0.19 | QK(no sq) assign [2 3 0 1] diag -0.01 off -0.00
13 Vrow/Pcol assign [0 1 2 3] diag mean 0.49 off -0.16 | QK(no sq) assign [3 2 0 1] diag -0.10 off -0.01
14 Vrow/Pcol assign [0 1 3 2 4 5 6 7] diag mean 0.46 off -0.07 | QK(no sq) assign [5 3 0 4 2 6 1 7] diag -0.03 off 0.03
15 Vrow/Pcol assign [0 1 2 3 4 5 6 7] diag mean 0.62 off -0.09 | QK(no sq) assign [7 5 6 4 3 1 2 0] diag -0.93 off -0.02
```

</details>

### Turn 37 · model

Head pairing looks intact everywhere. In blocks without a skip projection the OV diagonal is strongly dominant, and V-row/project-column pairing is diagonal nearly everywhere. Temporal reversals (of a rel_pos_t table or a kernel's time axis) would preserve almost every statistic I've checked, so I'll look for a consistent past/future asymmetry across blocks. A single reversed block would stand out against it.

```python
import numpy as np
for b in range(16):
    R=W[f"blocks.{b}.attn.rel_pos_t"]  # index d = tq - tk + 7 ; d>7 key in past
    n=np.linalg.norm(R,axis=1)
    past=n[8:].sum(); fut=n[:7].sum()
    m=R.mean(1)
    print(f"{b:2d} rownorms {n.round(2)} past/fut {past/fut:.2f}")
```

<details><summary>Sandbox output of code run 37 (1,630 characters)</summary>

```
 0 rownorms [0.62 0.57 0.46 0.5  0.44 0.38 0.59 0.45 0.33 0.41 0.34 0.36 0.4  0.46
 0.46] past/fut 0.77
 1 rownorms [1.09 0.85 0.92 0.97 0.98 1.16 0.88 1.56 0.73 0.97 1.11 0.99 0.93 0.97
 1.3 ] past/fut 1.02
 2 rownorms [0.84 0.77 0.83 0.68 0.68 0.69 0.71 1.23 0.79 0.77 0.64 0.68 0.7  0.84
 0.78] past/fut 1.00
 3 rownorms [0.92 0.81 1.01 1.2  1.16 1.32 1.38 2.4  1.2  1.33 1.13 1.14 1.05 1.
 1.  ] past/fut 1.01
 4 rownorms [0.9  1.12 0.98 1.06 1.1  1.24 1.31 2.03 1.23 1.23 1.05 1.27 1.1  1.06
 0.87] past/fut 1.01
 5 rownorms [1.08 1.01 1.2  1.09 1.2  1.37 1.82 2.28 1.72 1.4  1.18 1.19 1.25 0.99
 0.88] past/fut 0.98
 6 rownorms [0.83 0.9  0.93 0.99 0.99 1.16 1.68 1.79 1.63 1.04 0.95 0.89 0.88 0.9
 0.78] past/fut 0.94
 7 rownorms [1.29 1.3  1.47 1.56 1.25 1.35 1.56 1.79 1.65 1.3  1.25 1.39 1.33 1.43
 1.28] past/fut 0.98
 8 rownorms [0.89 0.93 1.01 0.93 0.91 1.25 1.38 1.55 1.23 1.01 0.98 1.07 1.02 1.03
 0.95] past/fut 1.00
 9 rownorms [1.14 1.15 1.1  1.16 1.18 0.99 1.19 1.59 1.   1.16 1.19 1.2  1.23 1.11
 1.13] past/fut 1.01
10 rownorms [1.1  1.08 1.02 0.92 0.98 0.84 1.02 1.34 0.86 0.85 0.88 0.91 1.17 1.08
 1.07] past/fut 0.98
11 rownorms [0.88 0.76 0.77 0.65 0.68 0.83 1.03 1.56 0.95 0.75 0.74 0.75 0.77 1.02
 0.69] past/fut 1.01
12 rownorms [1.24 0.97 0.91 0.92 0.97 0.89 1.02 1.18 0.77 0.72 0.79 0.7  0.92 0.97
 1.18] past/fut 0.87
13 rownorms [0.85 0.89 0.81 0.77 0.63 0.8  1.09 1.4  1.03 0.85 0.76 0.8  0.84 0.86
 1.01] past/fut 1.05
14 rownorms [0.95 0.81 0.9  0.86 0.84 0.9  0.94 1.54 1.05 0.79 0.84 0.83 1.05 0.99
 0.97] past/fut 1.05
15 rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.] past/fut 1.03
```

</details>

### Turn 38 · model

Block 0's rel_pos_t is the only trained table without a peak at the zero-offset row (index 7). Every other block peaks there; block 0's center is 0.45 while index 0 is 0.62. I'll check where block 0's spatial rel_pos tables peak relative to the expected "same-location" indices. For block 0 that's dist = q − 8k + 48, so 48–55 are same-cell; for blocks 4–13 it's 12–13.

```python
import numpy as np
for b in [0,1,2,3,4,8,14]:
    for k in "hw":
        n=np.linalg.norm(W[f"blocks.{b}.attn.rel_pos_{k}"],axis=1)
        print(b,k,"argmax",np.argsort(-n)[:6],"\n  ",n.round(2))
```

<details><summary>Sandbox output of code run 38 (3,849 characters)</summary>

```
0 h argmax [  0 103   8 101  16 100] 
   [1.25 0.76 0.74 0.69 0.72 0.61 0.67 0.69 1.12 0.61 0.58 0.62 0.75 0.65
 0.64 0.6  0.97 0.56 0.71 0.59 0.67 0.51 0.59 0.63 0.9  0.54 0.55 0.57
 0.71 0.57 0.6  0.5  0.88 0.52 0.58 0.57 0.47 0.54 0.59 0.5  0.71 0.61
 0.5  0.66 0.55 0.76 0.64 0.7  0.82 0.59 0.54 0.53 0.48 0.63 0.62 0.62
 0.59 0.59 0.51 0.53 0.52 0.47 0.48 0.59 0.57 0.68 0.54 0.62 0.61 0.61
 0.54 0.7  0.64 0.62 0.59 0.67 0.68 0.74 0.69 0.74 0.67 0.59 0.59 0.76
 0.69 0.76 0.59 0.72 0.67 0.61 0.71 0.89 0.71 0.87 0.79 0.71 0.73 0.82
 0.74 0.86 0.91 1.06 0.78 1.22 0.25 0.24 0.21 0.25 0.25 0.28 0.28]
0 w argmax [  0 103   8  99  24  32] 
   [1.59 0.61 0.76 0.68 0.72 0.64 0.74 0.68 1.14 0.63 0.57 0.65 0.56 0.64
 0.54 0.6  0.92 0.56 0.6  0.63 0.63 0.58 0.49 0.62 0.98 0.47 0.58 0.58
 0.66 0.57 0.54 0.46 0.95 0.55 0.58 0.46 0.56 0.61 0.53 0.56 0.9  0.61
 0.51 0.71 0.53 0.74 0.55 0.56 0.92 0.63 0.5  0.57 0.53 0.62 0.53 0.55
 0.53 0.54 0.54 0.56 0.53 0.51 0.55 0.47 0.53 0.59 0.57 0.58 0.55 0.54
 0.56 0.6  0.73 0.69 0.6  0.65 0.6  0.73 0.51 0.7  0.76 0.8  0.73 0.8
 0.66 0.72 0.66 0.74 0.9  0.78 0.56 0.82 0.71 0.74 0.63 0.73 0.78 0.94
 0.9  0.98 0.85 0.71 0.87 1.2  0.26 0.25 0.27 0.25 0.22 0.24 0.25]
1 h argmax [ 3  1  5 41 53 39] 
   [0.95 1.15 0.79 1.2  0.82 1.07 0.79 0.92 0.9  0.89 0.66 0.82 0.63 0.88
 0.75 0.73 0.67 0.78 0.59 0.65 0.58 0.6  0.78 0.72 0.73 0.92 0.88 0.94
 0.91 0.94 0.78 0.75 0.65 0.79 0.63 0.77 0.77 0.76 0.82 0.98 0.98 1.06
 0.8  0.85 0.85 0.84 0.74 0.89 0.66 0.91 0.74 0.81 0.75 1.04 0.31]
1 w argmax [26  7 43 41 52  0] 
   [0.89 0.78 0.88 0.79 0.75 0.67 0.72 0.94 0.73 0.79 0.72 0.77 0.67 0.56
 0.64 0.66 0.68 0.64 0.73 0.64 0.64 0.52 0.7  0.75 0.74 0.87 0.98 0.8
 0.82 0.61 0.52 0.59 0.65 0.57 0.64 0.64 0.79 0.69 0.75 0.72 0.73 0.92
 0.77 0.93 0.77 0.82 0.67 0.78 0.71 0.83 0.75 0.81 0.9  0.83 0.28]
2 h argmax [51 47  3 45 50  4] 
   [1.06 1.1  1.   1.24 1.12 0.96 0.95 0.95 1.1  0.81 1.05 0.82 1.06 0.8
 0.84 0.77 1.   0.75 0.83 0.84 0.92 0.93 0.96 0.91 1.07 0.79 1.04 0.69
 0.99 0.87 0.78 0.86 0.89 0.85 0.85 0.85 0.79 0.88 0.9  0.9  0.83 0.88
 0.77 1.02 0.86 1.18 0.86 1.32 0.99 0.87 1.13 1.32 0.36 0.33 0.39]
2 w argmax [51 47  0 50  2  1] 
   [1.08 1.01 1.01 0.95 0.9  0.88 0.86 0.77 0.87 0.83 0.75 0.78 0.97 0.79
 0.8  0.68 0.91 0.82 0.88 0.82 0.93 0.84 0.85 0.87 0.98 0.7  0.99 0.67
 0.98 0.81 0.93 0.77 0.91 0.71 0.8  0.78 0.86 0.82 0.73 0.83 0.91 0.75
 0.77 0.98 0.72 0.97 0.79 1.11 0.98 0.88 1.02 1.22 0.35 0.32 0.31]
3 h argmax [22  3 21 23  1 13] 
   [1.39 1.9  1.87 2.01 1.84 1.81 1.66 1.65 1.38 1.4  1.31 1.18 1.37 1.88
 1.66 1.26 1.31 1.43 1.7  1.73 1.84 1.97 2.04 1.94 1.82 1.78 1.48]
3 w argmax [13  2  6 18  7  9] 
   [1.31 1.49 1.64 1.3  1.33 1.38 1.56 1.54 1.52 1.54 1.47 1.36 1.35 1.87
 1.46 1.29 1.31 1.5  1.55 1.27 1.52 1.38 1.23 1.21 1.35 1.33 1.35]
4 h argmax [11 13 12  0 23  1] 
   [1.32 1.24 1.21 1.14 1.14 1.02 1.07 1.07 1.03 1.02 1.15 1.4  1.4  1.4
 1.21 1.03 1.22 1.1  1.08 1.18 1.09 1.19 1.17 1.28 1.11 1.15 0.43]
4 w argmax [11 13 12 14 10  2] 
   [1.17 1.07 1.27 0.92 1.04 0.89 0.92 0.93 1.1  1.22 1.3  1.44 1.42 1.42
 1.36 1.15 1.26 0.96 1.   1.03 1.09 0.89 0.96 1.12 1.16 1.11 0.42]
8 h argmax [ 2  0  1 25  3  6] 
   [1.79 1.72 1.82 1.63 1.59 1.32 1.61 1.38 1.52 1.37 1.56 1.44 1.4  1.23
 1.36 1.21 1.18 1.25 1.12 1.21 1.5  1.57 1.61 1.5  1.6  1.63 0.57]
8 w argmax [13 11  0 14  2  7] 
   [1.66 1.42 1.55 1.48 1.28 1.29 1.35 1.52 1.31 1.36 1.45 1.67 1.52 1.7
 1.59 1.48 1.49 1.23 1.34 1.47 1.4  1.09 1.42 1.31 1.25 1.31 0.53]
14 h argmax [25  2  0 18 19 17] 
   [1.16 0.93 1.24 0.98 1.01 1.1  1.06 0.91 1.12 1.03 0.97 0.9  1.12 1.
 0.86 1.   1.   1.14 1.15 1.14 1.09 1.06 0.97 1.01 1.06 1.36 0.37]
14 w argmax [13 25 12 23  2  0] 
   [1.18 0.97 1.22 1.03 0.96 0.98 0.99 0.85 0.91 0.89 0.91 1.12 1.29 1.48
 1.12 0.96 0.85 1.04 0.76 0.88 0.93 0.94 0.81 1.25 1.04 1.4  0.42]
```

</details>

### Turn 39 · model

Block 0's spatial tables are periodic every 8 indices, exactly as the stride-8 key geometry predicts, so they're consistent. Its temporal table is just flat; with std 0.047 it's the weakest, which looks natural for the first block.

I want to revisit block 2's MLP. 572 of its 768 hidden units have init-scale weights (std ≈0.02) in both mlp.0 and mlp.3, with bias ≈0. With GELU, such units are not dead and would receive gradient, so they shouldn't stay at init through training. That looks like re-initialization. I'll inspect their exact statistics.

```python
import numpy as np
from scipy.stats import kurtosis
p="blocks.2."
w0=W[p+"mlp.0.weight"]; b0=W[p+"mlp.0.bias"]; w3=W[p+"mlp.3.weight"]
rn=np.linalg.norm(w0,axis=1); S=rn<0.6
print("n small",S.sum())
print("small rows: std %.5f mean %.5f kurt %.2f absmax %.4f"%(w0[S].std(),w0[S].mean(),kurtosis(w0[S].ravel()),np.abs(w0[S]).max()))
print("big rows: std %.5f kurt %.2f"%(w0[~S].std(),kurtosis(w0[~S].ravel())))
print("small bias: mean %.4f std %.4f min %.4f max %.4f"%(b0[S].mean(),b0[S].std(),b0[S].min(),b0[S].max()))
print("big bias: mean %.4f std %.4f"%(b0[~S].mean(),b0[~S].std()))
print("mlp3 cols small: std %.5f kurt %.2f absmax %.4f ; big: std %.5f"%(w3[:,S].std(),kurtosis(w3[:,S].ravel()),np.abs(w3[:,S]).max(),w3[:,~S].std()))
print("indices of small (first 40):",np.where(S)[0][:40])
print("row norm small pct",np.percentile(rn[S],[0,1,50,99,100]).round(3))
# per-input-col std of small rows: does it vary with norm2 weight?
cs=w0[S].std(0); print("corr small-row col std with |norm2.w|",np.corrcoef(cs,np.abs(W[p+'norm2.weight']))[0,1])
# is small rows' content correlated with big rows' structure? compute principal angle
U,s,Vt=np.linalg.svd(w0[S],full_matrices=False); print("small rows sv",s[:5].round(3),s[-3:].round(3))
U2,s2,Vt2=np.linalg.svd(w0[~S],full_matrices=False); print("big rows sv",s2[:5].round(3))
print("overlap top5 subspaces",np.linalg.svd(Vt[:5]@Vt2[:5].T,compute_uv=False).round(3))
```

<details><summary>Sandbox output of code run 39 (697 characters)</summary>

```
n small 572
small rows: std 0.02056 mean 0.00095 kurt -0.01 absmax 0.0972
big rows: std 0.09435 kurt 1.12
small bias: mean -0.0152 std 0.1365 min -0.4710 max 0.4468
big bias: mean -0.7468 std 0.2333
mlp3 cols small: std 0.02222 kurt 0.00 absmax 0.0965 ; big: std 0.10571
indices of small (first 40): [ 0  1  2  3  4  6  7  8  9 10 11 13 14 15 16 17 18 19 20 23 24 26 27 29
 31 33 34 36 42 43 44 45 46 47 49 51 52 53 55 58]
row norm small pct [0.242 0.253 0.285 0.321 0.329]
corr small-row col std with |norm2.w| -0.5230050802386169
small rows sv [1.085 1.032 0.955 0.886 0.87 ] [0.212 0.207 0.199]
big rows sv [4.486 3.425 3.259 3.043 2.98 ]
overlap top5 subspaces [0.243 0.157 0.135 0.082 0.006]
```

</details>

### Turn 40 · model

These units are Gaussian at init scale, but their column spread correlates with |norm2.w| (−0.52) and their biases have spread (std 0.14). That indicates they did get gradient: they sit at an Adam/weight-decay equilibrium rather than being freshly re-initialized. The block-15 tiny tensors decayed from their respective inits by the same ~1800× factor, consistent with zero gradient plus weight decay. I'll accept both as natural.

Earlier residual-channel checks used only the top outlier channels, so a permutation among ordinary channels could slip through. I'll correlate every residual-indexed feature with the same feature in the neighbouring blocks.

```python
import numpy as np
from scipy.stats import spearmanr
def resfeats(b):
    p=f"blocks.{b}."
    f={}
    f["n1w"]=np.abs(W[p+"norm1.weight"]); f["n1b"]=W[p+"norm1.bias"]
    f["qkv_in"]=np.linalg.norm(W[p+"attn.qkv.weight"],axis=0)
    f["n2w"]=np.abs(W[p+"norm2.weight"]); f["n2b"]=W[p+"norm2.bias"]
    f["proj_out"]=np.linalg.norm(W[p+"attn.project.0.weight"],axis=1); f["proj_b"]=W[p+"attn.project.0.bias"]
    f["mlp0_in"]=np.linalg.norm(W[p+"mlp.0.weight"],axis=0)
    f["mlp3_out"]=np.linalg.norm(W[p+"mlp.3.weight"],axis=1); f["mlp3_b"]=W[p+"mlp.3.bias"]
    return f
F={b:resfeats(b) for b in range(16)}
keys=list(F[0])
for k in keys:
    row=[]
    for b in range(16):
        cs=[]
        for o in (b-1,b+1):
            if 0<=o<16 and F[o][k].shape==F[b][k].shape and not (k in("n1w","n1b","qkv_in") and o in(1,3,14) or k in("n1w","n1b","qkv_in") and b in (1,3,14)):
                cs.append(spearmanr(F[b][k],F[o][k]).correlation)
        row.append(max(cs) if cs else np.nan)
    print(f"{k:9s}"," ".join(f"{x:5.2f}" for x in row))
```

<details><summary>Sandbox output of code run 40 (1,060 characters)</summary>

```
n1w         nan   nan   nan   nan  0.53  0.64  0.75  0.75  0.75  0.73  0.68  0.68  0.64  0.64   nan   nan
n1b         nan   nan   nan   nan  0.68  0.73  0.73  0.69  0.70  0.70  0.72  0.72  0.72  0.72   nan   nan
qkv_in      nan   nan   nan   nan  0.42  0.44  0.48  0.53  0.55  0.55  0.44  0.39  0.25  0.18   nan   nan
n2w         nan  0.33  0.33  0.55  0.55  0.58  0.65  0.65  0.65  0.65  0.65  0.65  0.60  0.56  0.75  0.75
n2b         nan  0.58  0.58  0.54  0.74  0.78  0.78  0.75  0.77  0.79  0.79  0.79  0.79  0.79  0.50  0.50
proj_out    nan  0.69  0.69  0.37  0.62  0.65  0.65  0.63  0.58  0.56  0.49  0.40  0.35  0.35 -0.04 -0.04
proj_b      nan  0.21  0.21 -0.01  0.50  0.53  0.63  0.63  0.66  0.66  0.64  0.38  0.50  0.50  0.38  0.38
mlp0_in     nan  0.32  0.32  0.42  0.42  0.41  0.34  0.34  0.38  0.43  0.52  0.57  0.57  0.55  0.70  0.70
mlp3_out    nan  0.55  0.55  0.26  0.35  0.51  0.52  0.53  0.54  0.61  0.72  0.72  0.64  0.50  0.35  0.35
mlp3_b      nan  0.18  0.18  0.52  0.56  0.56  0.50  0.46  0.50  0.50  0.52  0.52  0.52  0.36  0.23  0.23
```

</details>

### Turn 41 · model

Blocks 14 and 15's attn.project row-norm profiles don't correlate (−0.04), whereas neighbouring blocks show 0.35–0.69. I'll build the full correlation matrix of stage-3 (768-dim) residual features to see which one is the odd one out.

```python
import numpy as np
from scipy.stats import spearmanr
f={}
for b in (14,15):
    p=f"blocks.{b}."
    f[f"{b}n2w"]=np.abs(W[p+"norm2.weight"]); f[f"{b}n2b"]=np.abs(W[p+"norm2.bias"])
    f[f"{b}proj_out"]=np.linalg.norm(W[p+"attn.project.0.weight"],axis=1); f[f"{b}proj_b"]=np.abs(W[p+"attn.project.0.bias"])
    f[f"{b}proj_in"]=np.linalg.norm(W[p+"attn.project.0.weight"],axis=0)
    f[f"{b}mlp0_in"]=np.linalg.norm(W[p+"mlp.0.weight"],axis=0)
    f[f"{b}mlp3_out"]=np.linalg.norm(W[p+"mlp.3.weight"],axis=1); f[f"{b}mlp3_b"]=np.abs(W[p+"mlp.3.bias"])
f["14skp_out"]=np.linalg.norm(W["blocks.14.project.weight"],axis=1); f["14skp_b"]=np.abs(W["blocks.14.project.bias"])
f["15n1w"]=np.abs(W["blocks.15.norm1.weight"]); f["15n1b"]=np.abs(W["blocks.15.norm1.bias"]); f["15qkv_in"]=np.linalg.norm(W["blocks.15.attn.qkv.weight"],axis=0)
f["normw"]=W["norm.weight"]; f["normb"]=np.abs(W["norm.bias"]); f["head_in"]=np.linalg.norm(W["head.1.weight"],axis=0)
ks=list(f); M=np.array([f[k] for k in ks]); C=spearmanr(M.T).correlation
print(" "*11+" ".join(f"{k[:7]:>7}" for k in ks))
for i,k in enumerate(ks): print(f"{k:>11}"+" ".join(f"{C[i,j]:7.2f}" for j in range(len(ks))))
```

<details><summary>Sandbox output of code run 41 (5,075 characters)</summary>

```
             14n2w   14n2b 14proj_ 14proj_ 14proj_ 14mlp0_ 14mlp3_ 14mlp3_   15n2w   15n2b 15proj_ 15proj_ 15proj_ 15mlp0_ 15mlp3_ 15mlp3_ 14skp_o 14skp_b   15n1w   15n1b 15qkv_i   normw   normb head_in
      14n2w   1.00    0.39    0.38    0.01    0.01    0.63   -0.33    0.05    0.75    0.21    0.19    0.04   -0.06    0.66    0.04   -0.02   -0.54    0.03    0.33    0.10    0.29    0.51   -0.04    0.34
      14n2b   0.39    1.00    0.18   -0.01    0.02    0.10   -0.15    0.04    0.29    0.24    0.09    0.00    0.00    0.29    0.01    0.02   -0.28    0.01    0.07    0.04    0.11    0.15    0.00    0.14
 14proj_out   0.38    0.18    1.00   -0.02   -0.00    0.29   -0.38   -0.06    0.44    0.22   -0.04    0.04   -0.06    0.36   -0.20   -0.05   -0.35    0.07   -0.32   -0.13    0.18    0.20   -0.07    0.14
   14proj_b   0.01   -0.01   -0.02    1.00   -0.06    0.01    0.03    0.05    0.01   -0.02    0.03    0.13    0.06   -0.03    0.09    0.08    0.07    0.11    0.02    0.13    0.02   -0.03    0.31    0.05
  14proj_in   0.01    0.02   -0.00   -0.06    1.00   -0.04   -0.00   -0.06   -0.03   -0.04   -0.00   -0.07   -0.03    0.03   -0.03   -0.01    0.04    0.00   -0.02    0.03    0.04   -0.03   -0.00    0.00
  14mlp0_in   0.63    0.10    0.29    0.01   -0.04    1.00   -0.26    0.05    0.62    0.20    0.21    0.00   -0.07    0.70    0.02   -0.09   -0.42   -0.06    0.40    0.14    0.28    0.49   -0.09    0.28
 14mlp3_out  -0.33   -0.15   -0.38    0.03   -0.00   -0.26    1.00   -0.01   -0.39   -0.24    0.29    0.05    0.05   -0.31    0.35    0.05    0.33    0.04    0.17    0.06   -0.05   -0.03    0.08    0.12
   14mlp3_b   0.05    0.04   -0.06    0.05   -0.06    0.05   -0.01    1.00    0.06    0.00    0.07    0.08   -0.02    0.04    0.00    0.06    0.01    0.08    0.11    0.00    0.01    0.01    0.20    0.03
      15n2w   0.75    0.29    0.44    0.01   -0.03    0.62   -0.39    0.06    1.00    0.35    0.15    0.09   -0.06    0.70   -0.00   -0.03   -0.50   -0.00    0.29    0.05    0.30    0.51   -0.07    0.31
      15n2b   0.21    0.24    0.22   -0.02   -0.04    0.20   -0.24    0.00    0.35    1.00    0.03    0.07   -0.03    0.30   -0.03   -0.02   -0.23   -0.03    0.04    0.03    0.09    0.17   -0.09    0.10
 15proj_out   0.19    0.09   -0.04    0.03   -0.00    0.21    0.29    0.07    0.15    0.03    1.00    0.02    0.06    0.16    0.27   -0.01   -0.03    0.01    0.38    0.13    0.19    0.37   -0.01    0.46
   15proj_b   0.04    0.00    0.04    0.13   -0.07    0.00    0.05    0.08    0.09    0.07    0.02    1.00   -0.01    0.01    0.03    0.04    0.01   -0.01    0.02    0.03    0.02    0.00    0.11    0.08
  15proj_in  -0.06    0.00   -0.06    0.06   -0.03   -0.07    0.05   -0.02   -0.06   -0.03    0.06   -0.01    1.00   -0.05    0.02    0.02    0.06    0.02    0.02   -0.01   -0.03    0.04   -0.00    0.05
  15mlp0_in   0.66    0.29    0.36   -0.03    0.03    0.70   -0.31    0.04    0.70    0.30    0.16    0.01   -0.05    1.00    0.00   -0.02   -0.43   -0.04    0.34    0.14    0.25    0.46   -0.11    0.26
 15mlp3_out   0.04    0.01   -0.20    0.09   -0.03    0.02    0.35    0.00   -0.00   -0.03    0.27    0.03    0.02    0.00    1.00    0.08    0.10    0.03    0.24    0.13    0.10    0.08    0.14    0.21
   15mlp3_b  -0.02    0.02   -0.05    0.08   -0.01   -0.09    0.05    0.06   -0.03   -0.02   -0.01    0.04    0.02   -0.02    0.08    1.00    0.03    0.04    0.02    0.00    0.02   -0.07    0.05   -0.05
  14skp_out  -0.54   -0.28   -0.35    0.07    0.04   -0.42    0.33    0.01   -0.50   -0.23   -0.03    0.01    0.06   -0.43    0.10    0.03    1.00    0.06   -0.12   -0.03   -0.12   -0.34    0.14   -0.12
    14skp_b   0.03    0.01    0.07    0.11    0.00   -0.06    0.04    0.08   -0.00   -0.03    0.01   -0.01    0.02   -0.04    0.03    0.04    0.06    1.00   -0.10    0.19    0.07   -0.07    0.27    0.04
      15n1w   0.33    0.07   -0.32    0.02   -0.02    0.40    0.17    0.11    0.29    0.04    0.38    0.02    0.02    0.34    0.24    0.02   -0.12   -0.10    1.00    0.27    0.18    0.42    0.02    0.29
      15n1b   0.10    0.04   -0.13    0.13    0.03    0.14    0.06    0.00    0.05    0.03    0.13    0.03   -0.01    0.14    0.13    0.00   -0.03    0.19    0.27    1.00    0.21    0.06    0.18    0.07
   15qkv_in   0.29    0.11    0.18    0.02    0.04    0.28   -0.05    0.01    0.30    0.09    0.19    0.02   -0.03    0.25    0.10    0.02   -0.12    0.07    0.18    0.21    1.00    0.26    0.03    0.25
      normw   0.51    0.15    0.20   -0.03   -0.03    0.49   -0.03    0.01    0.51    0.17    0.37    0.00    0.04    0.46    0.08   -0.07   -0.34   -0.07    0.42    0.06    0.26    1.00   -0.12    0.81
      normb  -0.04    0.00   -0.07    0.31   -0.00   -0.09    0.08    0.20   -0.07   -0.09   -0.01    0.11   -0.00   -0.11    0.14    0.05    0.14    0.27    0.02    0.18    0.03   -0.12    1.00    0.04
    head_in   0.34    0.14    0.14    0.05    0.00    0.28    0.12    0.03    0.31    0.10    0.46    0.08    0.05    0.26    0.21   -0.05   -0.12    0.04    0.29    0.07    0.25    0.81    0.04    1.00
```

</details>

### Turn 42 · model

Block 15's attention output correlates with the final norm and head, and block 14's with its own norm2. Those are different roles, not an inconsistency. I'll now check that pool norms belong with their own kernels. My proxy is pre-LN channel scale s_c = ‖K_c‖·mean_h‖W_{h,c}‖, which g should compensate for. I'll cross-match q/k/v norms against q/k/v scales within each block.

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(15):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    s={}
    for i,n in enumerate("qkv"):
        r=np.linalg.norm(q[i*d:(i+1)*d].reshape(H,96,-1),axis=2).mean(0)
        K=W[p+f"pool_{n}.pool.weight"].reshape(96,27)
        s[n]=np.linalg.norm(K,axis=1)*r
    M=np.array([[spearmanr(np.abs(W[p+f"pool_{a}.norm_act.0.weight"]),s[c]).correlation for c in "qkv"] for a in "qkv"])
    print(b,"rows=norm q/k/v, cols=scale q/k/v\n",M.round(2))
```

<details><summary>Sandbox output of code run 42 (1,520 characters)</summary>

```
0 rows=norm q/k/v, cols=scale q/k/v
 [[-0.19  0.04 -0.02]
 [-0.16 -0.2  -0.04]
 [-0.35  0.29 -0.39]]
1 rows=norm q/k/v, cols=scale q/k/v
 [[-0.19 -0.26 -0.31]
 [-0.2  -0.07 -0.14]
 [-0.44  0.24 -0.39]]
2 rows=norm q/k/v, cols=scale q/k/v
 [[-0.09 -0.11 -0.04]
 [-0.1   0.03  0.14]
 [-0.01  0.23  0.1 ]]
3 rows=norm q/k/v, cols=scale q/k/v
 [[-0.21  0.15  0.54]
 [-0.09 -0.2   0.25]
 [ 0.05 -0.02 -0.67]]
4 rows=norm q/k/v, cols=scale q/k/v
 [[-0.08 -0.39 -0.14]
 [ 0.24  0.2   0.06]
 [ 0.27  0.31 -0.14]]
5 rows=norm q/k/v, cols=scale q/k/v
 [[ 0.03 -0.37 -0.12]
 [ 0.12  0.2  -0.07]
 [-0.11  0.1  -0.39]]
6 rows=norm q/k/v, cols=scale q/k/v
 [[ 0.2  -0.46  0.07]
 [-0.33  0.27 -0.07]
 [-0.26  0.15 -0.25]]
7 rows=norm q/k/v, cols=scale q/k/v
 [[ 0.01 -0.17 -0.05]
 [-0.12  0.03 -0.09]
 [-0.11  0.   -0.31]]
8 rows=norm q/k/v, cols=scale q/k/v
 [[ 0.14 -0.24 -0.07]
 [-0.44  0.3  -0.05]
 [-0.01 -0.06 -0.33]]
9 rows=norm q/k/v, cols=scale q/k/v
 [[-0.2  -0.18 -0.02]
 [ 0.01  0.2  -0.05]
 [-0.2   0.03 -0.36]]
10 rows=norm q/k/v, cols=scale q/k/v
 [[-0.24 -0.33  0.1 ]
 [ 0.11  0.33 -0.07]
 [-0.05  0.05  0.01]]
11 rows=norm q/k/v, cols=scale q/k/v
 [[-0.18 -0.36 -0.09]
 [-0.12  0.21  0.06]
 [-0.36 -0.04 -0.31]]
12 rows=norm q/k/v, cols=scale q/k/v
 [[-0.09 -0.43  0.11]
 [-0.35 -0.12 -0.16]
 [-0.25 -0.02 -0.04]]
13 rows=norm q/k/v, cols=scale q/k/v
 [[-0.54 -0.44  0.14]
 [-0.16 -0.19 -0.11]
 [-0.04  0.15 -0.01]]
14 rows=norm q/k/v, cols=scale q/k/v
 [[-0.66 -0.47 -0.1 ]
 [ 0.29 -0.05  0.26]
 [-0.31 -0.06 -0.61]]
```

</details>

### Turn 43 · model

The pool-norm cross-match is too weak to be informative. I'll look instead at the earlier dip in qkv input-column neighbour correlation at blocks 12–13 (0.25 / 0.18). I'll print the full cross-block correlation matrices for qkv_in and n1w in stage 2 to see whether it's a trend or a break.

```python
import numpy as np
from scipy.stats import spearmanr
bs=list(range(4,14))
for nm,fn in [("qkv_in",lambda b: np.linalg.norm(W[f"blocks.{b}.attn.qkv.weight"],axis=0)),
              ("Qin",lambda b: np.linalg.norm(W[f"blocks.{b}.attn.qkv.weight"][:384],axis=0)),
              ("Kin",lambda b: np.linalg.norm(W[f"blocks.{b}.attn.qkv.weight"][384:768],axis=0)),
              ("Vin",lambda b: np.linalg.norm(W[f"blocks.{b}.attn.qkv.weight"][768:],axis=0)),
              ("n1w",lambda b: np.abs(W[f"blocks.{b}.norm1.weight"]))]:
    M=np.array([fn(b) for b in bs]); C=spearmanr(M.T).correlation
    print(nm); print(np.round(C,2))
```

<details><summary>Sandbox output of code run 43 (2,878 characters)</summary>

```
qkv_in
[[ 1.    0.42  0.26  0.14  0.23  0.16  0.06  0.09 -0.01 -0.02]
 [ 0.42  1.    0.44  0.32  0.33  0.24  0.14  0.19  0.1  -0.03]
 [ 0.26  0.44  1.    0.48  0.36  0.34  0.28  0.24 -0.    0.05]
 [ 0.14  0.32  0.48  1.    0.53  0.46  0.29  0.31  0.06  0.04]
 [ 0.23  0.33  0.36  0.53  1.    0.55  0.41  0.3   0.04  0.07]
 [ 0.16  0.24  0.34  0.46  0.55  1.    0.44  0.37  0.09  0.06]
 [ 0.06  0.14  0.28  0.29  0.41  0.44  1.    0.39  0.19  0.14]
 [ 0.09  0.19  0.24  0.31  0.3   0.37  0.39  1.    0.25  0.14]
 [-0.01  0.1  -0.    0.06  0.04  0.09  0.19  0.25  1.    0.18]
 [-0.02 -0.03  0.05  0.04  0.07  0.06  0.14  0.14  0.18  1.  ]]
Qin
[[ 1.    0.41  0.44  0.25  0.21  0.2   0.14  0.06 -0.02  0.07]
 [ 0.41  1.    0.55  0.35  0.42  0.34  0.23  0.14  0.09 -0.07]
 [ 0.44  0.55  1.    0.52  0.43  0.4   0.26  0.11  0.04 -0.  ]
 [ 0.25  0.35  0.52  1.    0.57  0.47  0.23  0.19  0.01  0.04]
 [ 0.21  0.42  0.43  0.57  1.    0.49  0.3   0.23  0.06  0.05]
 [ 0.2   0.34  0.4   0.47  0.49  1.    0.4   0.33  0.08 -0.03]
 [ 0.14  0.23  0.26  0.23  0.3   0.4   1.    0.33  0.19 -0.03]
 [ 0.06  0.14  0.11  0.19  0.23  0.33  0.33  1.    0.28  0.09]
 [-0.02  0.09  0.04  0.01  0.06  0.08  0.19  0.28  1.    0.06]
 [ 0.07 -0.07 -0.    0.04  0.05 -0.03 -0.03  0.09  0.06  1.  ]]
Kin
[[1.   0.29 0.23 0.09 0.18 0.13 0.14 0.16 0.17 0.14]
 [0.29 1.   0.31 0.24 0.17 0.24 0.25 0.18 0.27 0.12]
 [0.23 0.31 1.   0.36 0.28 0.2  0.16 0.15 0.13 0.12]
 [0.09 0.24 0.36 1.   0.32 0.28 0.3  0.26 0.11 0.1 ]
 [0.18 0.17 0.28 0.32 1.   0.37 0.28 0.21 0.18 0.12]
 [0.13 0.24 0.2  0.28 0.37 1.   0.31 0.3  0.22 0.22]
 [0.14 0.25 0.16 0.3  0.28 0.31 1.   0.38 0.36 0.28]
 [0.16 0.18 0.15 0.26 0.21 0.3  0.38 1.   0.4  0.36]
 [0.17 0.27 0.13 0.11 0.18 0.22 0.36 0.4  1.   0.41]
 [0.14 0.12 0.12 0.1  0.12 0.22 0.28 0.36 0.41 1.  ]]
Vin
[[1.   0.61 0.45 0.31 0.26 0.23 0.14 0.19 0.21 0.21]
 [0.61 1.   0.45 0.36 0.35 0.32 0.23 0.27 0.32 0.28]
 [0.45 0.45 1.   0.53 0.48 0.44 0.34 0.32 0.36 0.32]
 [0.31 0.36 0.53 1.   0.45 0.48 0.31 0.3  0.27 0.31]
 [0.26 0.35 0.48 0.45 1.   0.56 0.38 0.45 0.28 0.33]
 [0.23 0.32 0.44 0.48 0.56 1.   0.41 0.44 0.33 0.42]
 [0.14 0.23 0.34 0.31 0.38 0.41 1.   0.39 0.27 0.3 ]
 [0.19 0.27 0.32 0.3  0.45 0.44 0.39 1.   0.4  0.43]
 [0.21 0.32 0.36 0.27 0.28 0.33 0.27 0.4  1.   0.44]
 [0.21 0.28 0.32 0.31 0.33 0.42 0.3  0.43 0.44 1.  ]]
n1w
[[1.   0.53 0.55 0.42 0.36 0.33 0.32 0.33 0.29 0.25]
 [0.53 1.   0.64 0.56 0.5  0.42 0.43 0.39 0.3  0.3 ]
 [0.55 0.64 1.   0.75 0.67 0.65 0.55 0.54 0.37 0.31]
 [0.42 0.56 0.75 1.   0.75 0.71 0.61 0.6  0.4  0.38]
 [0.36 0.5  0.67 0.75 1.   0.73 0.63 0.59 0.39 0.39]
 [0.33 0.42 0.65 0.71 0.73 1.   0.66 0.65 0.46 0.47]
 [0.32 0.43 0.55 0.61 0.63 0.66 1.   0.68 0.53 0.54]
 [0.33 0.39 0.54 0.6  0.59 0.65 0.68 1.   0.63 0.61]
 [0.29 0.3  0.37 0.4  0.39 0.46 0.53 0.63 1.   0.64]
 [0.25 0.3  0.31 0.38 0.39 0.47 0.54 0.61 0.64 1.  ]]
```

</details>

### Turn 44 · model

Block 13's Q input-column profile is uncorrelated with every other block's (|ρ| ≤ 0.09). Its own K and V profiles correlate normally (≈0.4 with block 12). Q's columns are residual-indexed, so this points to a column permutation, or corruption, of block 13's Q section. I'll look at Q/K/V input profiles in block 13 against block 12 and at the outlier channels.

```python
import numpy as np
from scipy.stats import spearmanr
for b in [11,12,13]:
    q=W[f"blocks.{b}.attn.qkv.weight"]
    Q,K,V=q[:384],q[384:768],q[768:]
    cq,ck,cv=[np.linalg.norm(M,axis=0) for M in (Q,K,V)]
    print(b,"top Q cols",np.argsort(-cq)[:6],"top K",np.argsort(-ck)[:6],"top V",np.argsort(-cv)[:6])
    print("   corr Qin-Kin %.2f Qin-Vin %.2f Kin-Vin %.2f | Qin vs n1w %.2f Kin vs n1w %.2f Vin vs n1w %.2f"%(
        spearmanr(cq,ck).correlation,spearmanr(cq,cv).correlation,spearmanr(ck,cv).correlation,
        spearmanr(cq,np.abs(W[f'blocks.{b}.norm1.weight'])).correlation,spearmanr(ck,np.abs(W[f'blocks.{b}.norm1.weight'])).correlation,spearmanr(cv,np.abs(W[f'blocks.{b}.norm1.weight'])).correlation))
    print("   Q col norm at 101,381:",cq[[101,381]].round(3),"median",np.median(cq).round(3))
```

<details><summary>Sandbox output of code run 44 (772 characters)</summary>

```
11 top Q cols [381 230 222 189 227 257] top K [381 243 382  98 345   8] top V [262 317 193  43  11 352]
   corr Qin-Kin 0.05 Qin-Vin 0.15 Kin-Vin -0.24 | Qin vs n1w -0.10 Kin vs n1w -0.40 Vin vs n1w 0.02
   Q col norm at 101,381: [1.657 2.293] median 1.689
12 top Q cols [381 272 139 126 306 228] top K [381 345  98 334 145 336] top V [139  85 302 285 317  80]
   corr Qin-Kin -0.10 Qin-Vin 0.24 Kin-Vin -0.41 | Qin vs n1w 0.04 Kin vs n1w -0.42 Vin vs n1w 0.25
   Q col norm at 101,381: [1.54  2.633] median 1.683
13 top Q cols [381 101  62 135 211 341] top K [381 101 205 382  98  86] top V [139  66 329 379  90  26]
   corr Qin-Kin 0.15 Qin-Vin -0.12 Kin-Vin -0.43 | Qin vs n1w -0.07 Kin vs n1w -0.39 Vin vs n1w 0.18
   Q col norm at 101,381: [2.477 3.071] median 1.713
```

</details>

### Turn 45 · model

Block 13's Q columns do have the outlier channels 381/101 on top, so they aren't permuted. The weaker profile correlation is part of the trend in blocks 12–13. Next I'll test for sign-flipped MLP units: if mlp.0 row j and its bias were negated, the bias would sit near +0.65 instead of the typical −0.65. I'll count positive-bias units per block and check their weight norms.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    b0=W[p+"mlp.0.bias"]; w0=W[p+"mlp.0.weight"]; w3=W[p+"mlp.3.weight"]
    pos=b0>0.3
    rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
    print(b,"n>0.3:",pos.sum(),"n>0:",(b0>0).sum(),"| hist",np.histogram(b0,bins=[-3,-1.5,-1,-0.5,0,0.3,0.6,1,2])[0],
          "| rownorm pos %.2f all %.2f | colnorm pos %.2f all %.2f"%(rn[pos].mean() if pos.any() else 0,rn.mean(),cn[pos].mean() if pos.any() else 0,cn.mean()))
```

<details><summary>Sandbox output of code run 45 (1,949 characters)</summary>

```
0 n>0.3: 4 n>0: 29 | hist [  0  13 167 175  25   3   1   0] | rownorm pos 0.81 all 0.90 | colnorm pos 0.89 all 0.96
1 n>0.3: 0 n>0: 2 | hist [ 38 180 387 161   2   0   0   0] | rownorm pos 0.00 all 1.27 | colnorm pos 0.00 all 1.16
2 n>0.3: 9 n>0: 255 | hist [  1  17 155 340 246   9   0   0] | rownorm pos 0.29 all 0.55 | colnorm pos 0.30 all 0.60
3 n>0.3: 0 n>0: 3 | hist [213 232 822 266   3   0   0   0] | rownorm pos 0.00 all 1.74 | colnorm pos 0.00 all 1.54
4 n>0.3: 0 n>0: 0 | hist [  21  198 1128  189    0    0    0    0] | rownorm pos 0.00 all 1.77 | colnorm pos 0.00 all 1.62
5 n>0.3: 0 n>0: 1 | hist [   0  129 1210  196    1    0    0    0] | rownorm pos 0.00 all 1.78 | colnorm pos 0.00 all 1.73
6 n>0.3: 0 n>0: 2 | hist [   3  125 1185  221    2    0    0    0] | rownorm pos 0.00 all 1.78 | colnorm pos 0.00 all 1.83
7 n>0.3: 0 n>0: 7 | hist [   2   98 1210  219    7    0    0    0] | rownorm pos 0.00 all 1.78 | colnorm pos 0.00 all 1.91
8 n>0.3: 6 n>0: 10 | hist [   0   81 1155  290    4    6    0    0] | rownorm pos 2.48 all 1.78 | colnorm pos 2.81 all 1.99
9 n>0.3: 3 n>0: 6 | hist [   0   70 1155  305    3    1    2    0] | rownorm pos 2.20 all 1.76 | colnorm pos 2.93 all 2.06
10 n>0.3: 8 n>0: 11 | hist [   0   88 1114  323    3    3    3    2] | rownorm pos 1.88 all 1.75 | colnorm pos 2.27 all 2.17
11 n>0.3: 7 n>0: 11 | hist [   0  125 1108  292    4    0    4    3] | rownorm pos 2.01 all 1.75 | colnorm pos 2.54 all 2.21
12 n>0.3: 2 n>0: 7 | hist [   0  120 1123  286    5    0    1    1] | rownorm pos 2.48 all 1.79 | colnorm pos 2.97 all 2.23
13 n>0.3: 3 n>0: 7 | hist [  23  172 1048  286    4    0    3    0] | rownorm pos 2.09 all 1.80 | colnorm pos 2.78 all 2.18
14 n>0.3: 0 n>0: 4 | hist [  54  762 1774  478    4    0    0    0] | rownorm pos 0.00 all 2.32 | colnorm pos 0.00 all 2.65
15 n>0.3: 1 n>0: 13 | hist [ 142 1233 1248  436   12    1    0    0] | rownorm pos 2.42 all 2.35 | colnorm pos 2.53 all 2.71
```

</details>

### Turn 46 · model

Positive-bias units are few and have large norms, so they're special units, not flips. I want to settle block 0's corner-peaked K/V kernels more rigorously. For each block, I'll compute the per-channel correlation between the pool_k and pool_v kernels as-is, versus with one of them flipped in time, in space, or fully. If only one of block 0's kernels had been flipped, a flipped pairing would match better.

```python
import numpy as np
def pc(A,B):
    A=A-A.mean(1,keepdims=True); B=B-B.mean(1,keepdims=True)
    return np.mean((A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1))
for b in range(16):
    Kk=W[f"blocks.{b}.attn.pool_k.pool.weight"].reshape(96,3,3,3); Kv=W[f"blocks.{b}.attn.pool_v.pool.weight"].reshape(96,3,3,3); Kq=W[f"blocks.{b}.attn.pool_q.pool.weight"].reshape(96,3,3,3)
    f=lambda X: X.reshape(96,27)
    print(b,"k-v %.3f  k-flipall(v) %.3f  k-flipT(v) %.3f k-flipHW(v) %.3f | q-k %.3f q-v %.3f"%(pc(f(Kk),f(Kv)),pc(f(Kk),f(Kv[:,::-1,::-1,::-1])),pc(f(Kk),f(Kv[:,::-1])),pc(f(Kk),f(Kv[:,:,::-1,::-1])),pc(f(Kq),f(Kk)),pc(f(Kq),f(Kv))))
```

<details><summary>Sandbox output of code run 46 (1,492 characters)</summary>

```
0 k-v 0.056  k-flipall(v) 0.012  k-flipT(v) 0.025 k-flipHW(v) 0.045 | q-k 0.031 q-v 0.026
1 k-v -0.019  k-flipall(v) -0.010  k-flipT(v) -0.031 k-flipHW(v) -0.003 | q-k 0.022 q-v 0.017
2 k-v 0.025  k-flipall(v) -0.034  k-flipT(v) -0.019 k-flipHW(v) 0.014 | q-k 0.090 q-v 0.002
3 k-v -0.048  k-flipall(v) -0.012  k-flipT(v) -0.058 k-flipHW(v) -0.008 | q-k -0.031 q-v -0.008
4 k-v 0.003  k-flipall(v) -0.049  k-flipT(v) 0.003 k-flipHW(v) -0.060 | q-k 0.010 q-v -0.032
5 k-v -0.006  k-flipall(v) -0.017  k-flipT(v) -0.001 k-flipHW(v) -0.014 | q-k 0.031 q-v 0.007
6 k-v -0.014  k-flipall(v) -0.035  k-flipT(v) -0.040 k-flipHW(v) 0.004 | q-k -0.023 q-v 0.010
7 k-v 0.055  k-flipall(v) 0.016  k-flipT(v) 0.060 k-flipHW(v) 0.032 | q-k 0.012 q-v -0.009
8 k-v -0.046  k-flipall(v) -0.001  k-flipT(v) -0.059 k-flipHW(v) 0.009 | q-k 0.022 q-v -0.023
9 k-v 0.001  k-flipall(v) 0.002  k-flipT(v) 0.000 k-flipHW(v) -0.006 | q-k -0.003 q-v 0.009
10 k-v 0.019  k-flipall(v) 0.001  k-flipT(v) 0.052 k-flipHW(v) -0.037 | q-k 0.011 q-v -0.018
11 k-v -0.102  k-flipall(v) -0.005  k-flipT(v) -0.096 k-flipHW(v) 0.010 | q-k 0.012 q-v 0.000
12 k-v -0.009  k-flipall(v) -0.041  k-flipT(v) -0.038 k-flipHW(v) -0.034 | q-k 0.009 q-v -0.002
13 k-v 0.024  k-flipall(v) -0.001  k-flipT(v) 0.067 k-flipHW(v) -0.012 | q-k -0.035 q-v -0.026
14 k-v 0.060  k-flipall(v) 0.020  k-flipT(v) 0.061 k-flipHW(v) 0.018 | q-k 0.046 q-v 0.017
15 k-v 0.036  k-flipall(v) -0.019  k-flipT(v) -0.043 k-flipHW(v) 0.002 | q-k 0.034 q-v 0.003
```

</details>

### Turn 47 · model

Per-channel kernel correlations between K and V are near zero everywhere, so this test can't decide. One orientation-sensitive coupling remains. A key kernel's spatial centroid shifts each key's effective position, which should shift where the rel_pos_h/rel_pos_w tables peak. If h and w tables were swapped in some block, the anisotropic blocks (6, 8, 10) would show a mismatch. I'll compare each table's centroid near the zero-offset indices with the K/V kernel centroids along each axis.

```python
import numpy as np
cent_idx={3:13,14:13}
for b in range(1,15):
    p=f"blocks.{b}.attn."
    Kk=np.abs(W[p+"pool_k.pool.weight"].reshape(96,3,3,3)); Kv=np.abs(W[p+"pool_v.pool.weight"].reshape(96,3,3,3))
    K=Kk**2+Kv**2
    ch=(K.sum((0,1,3))*np.array([-1,0,1])).sum()/K.sum(); cw=(K.sum((0,1,2))*np.array([-1,0,1])).sum()/K.sum()
    out=f"{b:2d} kernel centroid h {ch:+.3f} w {cw:+.3f} |"
    for k in "hw":
        n=np.linalg.norm(W[p+f"rel_pos_{k}"],axis=1)
        L=len(n); c=L//2 if b!=0 else 0
        # local profile around center window
        win=np.arange(c-4,c+5)
        prof=n[win]; prof=prof-prof.min()
        com=(prof*(win-c)).sum()/prof.sum()
        out+=f" {k}: center {c} prof {n[c-3:c+4].round(2)} com {com:+.2f} |"
    print(out)
```

<details><summary>Sandbox output of code run 47 (2,422 characters)</summary>

```
 1 kernel centroid h +0.113 w +0.085 | h: center 27 prof [0.73 0.92 0.88 0.94 0.91 0.94 0.78] com +0.34 | w: center 27 prof [0.74 0.87 0.98 0.8  0.82 0.61 0.52] com -0.98 |
 2 kernel centroid h +0.105 w +0.131 | h: center 27 prof [1.07 0.79 1.04 0.69 0.99 0.87 0.78] com -0.51 | w: center 27 prof [0.98 0.7  0.99 0.67 0.98 0.81 0.93] com -0.22 |
 3 kernel centroid h +0.393 w +0.395 | h: center 13 prof [1.31 1.18 1.37 1.88 1.66 1.26 1.31] com +0.27 | w: center 13 prof [1.47 1.36 1.35 1.87 1.46 1.29 1.31] com -0.44 |
 4 kernel centroid h +0.121 w +0.183 | h: center 13 prof [1.15 1.4  1.4  1.4  1.21 1.03 1.22] com -0.25 | w: center 13 prof [1.3  1.44 1.42 1.42 1.36 1.15 1.26] com -0.62 |
 5 kernel centroid h +0.416 w +0.507 | h: center 13 prof [1.48 1.67 1.47 1.58 1.18 1.44 1.39] com -0.25 | w: center 13 prof [1.36 1.52 1.45 1.9  1.48 1.29 1.28] com -0.94 |
 6 kernel centroid h +0.221 w +0.034 | h: center 13 prof [1.62 1.81 1.81 1.64 1.52 1.51 1.44] com -0.30 | w: center 13 prof [1.63 1.68 1.97 1.63 1.67 1.6  1.51] com -1.04 |
 7 kernel centroid h +0.205 w +0.337 | h: center 13 prof [1.43 1.55 1.79 2.03 1.96 1.77 1.95] com +0.88 | w: center 13 prof [1.74 1.89 2.03 1.88 1.82 1.7  1.73] com +0.04 |
 8 kernel centroid h -0.033 w +0.328 | h: center 13 prof [1.56 1.44 1.4  1.23 1.36 1.21 1.18] com -1.57 | w: center 13 prof [1.45 1.67 1.52 1.7  1.59 1.48 1.49] com -0.29 |
 9 kernel centroid h +0.293 w +0.352 | h: center 13 prof [1.35 1.47 1.57 1.47 1.34 1.25 1.2 ] com -0.74 | w: center 13 prof [1.1  1.23 1.45 1.51 1.26 1.12 1.09] com -0.48 |
10 kernel centroid h -0.097 w +0.293 | h: center 13 prof [1.62 1.65 1.34 1.35 1.33 1.14 1.22] com -1.66 | w: center 13 prof [1.02 1.12 1.25 1.32 1.01 1.24 1.09] com +0.39 |
11 kernel centroid h +0.164 w +0.305 | h: center 13 prof [0.98 1.01 1.06 0.92 1.12 1.04 1.09] com +0.50 | w: center 13 prof [1.1  1.24 1.63 1.72 1.38 1.24 1.14] com -0.19 |
12 kernel centroid h +0.188 w +0.299 | h: center 13 prof [1.16 1.11 1.12 1.22 1.07 1.13 0.97] com -1.03 | w: center 13 prof [0.91 1.09 1.12 1.47 1.14 0.91 0.81] com -0.33 |
13 kernel centroid h +0.240 w +0.325 | h: center 13 prof [0.92 0.94 0.95 1.07 0.91 1.05 0.98] com -0.14 | w: center 13 prof [0.76 0.95 1.05 0.97 0.81 0.95 0.78] com -0.68 |
14 kernel centroid h +0.065 w +0.021 | h: center 13 prof [0.97 0.9  1.12 1.   0.86 1.   1.  ] com +0.41 | w: center 13 prof [0.91 1.12 1.29 1.48 1.12 0.96 0.85] com -0.06 |
```

</details>

### Turn 48 · model

The centroid comparison is too noisy to use. Another lead from earlier: in block 0 the K bias has larger spread than the Q bias (0.608 vs 0.289), the reverse of every other block. A Q↔K bias swap would hurt attention, so I'll compare per-section bias statistics and the W·β coupling under the swapped assignment.

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; qb=W[p+"qkv.bias"]; d=q.shape[0]//3; H=d//96
    b1=W[f"blocks.{b}.norm1.bias"]
    secs=[q[i*d:(i+1)*d] for i in range(3)]; bs=[qb[i*d:(i+1)*d] for i in range(3)]
    def st(i,j):
        return np.corrcoef(secs[i]@b1,bs[j])[0,1], spearmanr(np.linalg.norm(secs[i],axis=1),np.abs(bs[j])).correlation
    out=" ".join(f"W{'qkv'[i]}-b{'qkv'[j]}:({st(i,j)[0]:+.2f},{st(i,j)[1]:+.2f})" for i in range(3) for j in range(3))
    print(b,f"bias std q {bs[0].std():.2f} k {bs[1].std():.2f} v {bs[2].std():.2f} |",out)
```

<details><summary>Sandbox output of code run 48 (3,430 characters)</summary>

```
0 bias std q 0.29 k 0.61 v 0.26 | Wq-bq:(-0.03,-0.05) Wq-bk:(+0.02,+0.04) Wq-bv:(-0.06,+0.04) Wk-bq:(-0.28,+0.01) Wk-bk:(+0.33,-0.10) Wk-bv:(-0.56,+0.10) Wv-bq:(+0.07,-0.03) Wv-bk:(+0.30,-0.17) Wv-bv:(-0.09,+0.04)
1 bias std q 0.69 k 0.52 v 0.41 | Wq-bq:(-0.02,-0.04) Wq-bk:(-0.09,-0.14) Wq-bv:(+0.06,+0.09) Wk-bq:(-0.06,+0.07) Wk-bk:(+0.13,+0.03) Wk-bv:(+0.15,+0.06) Wv-bq:(-0.07,+0.06) Wv-bk:(+0.02,-0.07) Wv-bv:(-0.12,-0.02)
2 bias std q 0.83 k 0.52 v 0.36 | Wq-bq:(+0.04,+0.05) Wq-bk:(-0.02,-0.01) Wq-bv:(-0.02,+0.03) Wk-bq:(+0.09,+0.13) Wk-bk:(-0.04,+0.20) Wk-bv:(+0.11,+0.05) Wv-bq:(-0.04,+0.04) Wv-bk:(-0.04,-0.10) Wv-bv:(-0.14,-0.04)
3 bias std q 0.69 k 0.44 v 0.32 | Wq-bq:(+0.30,+0.13) Wq-bk:(-0.00,+0.02) Wq-bv:(-0.01,-0.07) Wk-bq:(+0.03,-0.06) Wk-bk:(+0.15,-0.02) Wk-bv:(+0.01,-0.07) Wv-bq:(+0.04,+0.11) Wv-bk:(+0.02,+0.15) Wv-bv:(+0.17,+0.15)
4 bias std q 0.75 k 0.63 v 0.43 | Wq-bq:(+0.11,-0.09) Wq-bk:(+0.06,+0.03) Wq-bv:(-0.01,-0.07) Wk-bq:(+0.12,+0.04) Wk-bk:(+0.02,+0.17) Wk-bv:(+0.14,+0.04) Wv-bq:(+0.03,+0.04) Wv-bk:(-0.06,+0.03) Wv-bv:(+0.08,+0.06)
5 bias std q 0.61 k 0.49 v 0.34 | Wq-bq:(+0.15,-0.02) Wq-bk:(+0.02,+0.01) Wq-bv:(-0.12,-0.01) Wk-bq:(+0.06,+0.01) Wk-bk:(-0.00,-0.01) Wk-bv:(+0.01,+0.08) Wv-bq:(-0.09,-0.04) Wv-bk:(-0.04,-0.03) Wv-bv:(+0.16,+0.01)
6 bias std q 0.63 k 0.61 v 0.38 | Wq-bq:(+0.16,-0.03) Wq-bk:(-0.03,-0.03) Wq-bv:(-0.03,-0.08) Wk-bq:(-0.17,+0.02) Wk-bk:(-0.08,+0.13) Wk-bv:(+0.07,-0.02) Wv-bq:(-0.09,+0.04) Wv-bk:(-0.04,+0.05) Wv-bv:(+0.05,+0.08)
7 bias std q 0.69 k 0.71 v 0.35 | Wq-bq:(+0.17,-0.10) Wq-bk:(+0.00,+0.03) Wq-bv:(-0.01,-0.03) Wk-bq:(-0.03,-0.05) Wk-bk:(-0.08,+0.10) Wk-bv:(-0.02,+0.05) Wv-bq:(-0.07,+0.06) Wv-bk:(+0.01,-0.02) Wv-bv:(-0.03,+0.06)
8 bias std q 0.62 k 0.54 v 0.34 | Wq-bq:(+0.01,+0.05) Wq-bk:(+0.02,+0.05) Wq-bv:(-0.06,+0.06) Wk-bq:(-0.03,-0.04) Wk-bk:(-0.15,+0.18) Wk-bv:(-0.11,+0.05) Wv-bq:(-0.02,+0.06) Wv-bk:(+0.06,+0.00) Wv-bv:(-0.11,+0.02)
9 bias std q 0.49 k 0.39 v 0.31 | Wq-bq:(-0.10,-0.01) Wq-bk:(+0.08,-0.01) Wq-bv:(+0.11,-0.08) Wk-bq:(+0.18,+0.03) Wk-bk:(-0.15,+0.14) Wk-bv:(+0.00,+0.15) Wv-bq:(+0.00,-0.07) Wv-bk:(-0.01,+0.06) Wv-bv:(-0.14,+0.04)
10 bias std q 0.42 k 0.37 v 0.26 | Wq-bq:(-0.01,-0.09) Wq-bk:(+0.09,-0.02) Wq-bv:(+0.05,+0.05) Wk-bq:(+0.15,+0.06) Wk-bk:(-0.29,+0.14) Wk-bv:(-0.19,+0.06) Wv-bq:(+0.13,+0.04) Wv-bk:(-0.10,+0.09) Wv-bv:(-0.13,+0.07)
11 bias std q 0.42 k 0.33 v 0.26 | Wq-bq:(-0.05,+0.07) Wq-bk:(+0.03,+0.00) Wq-bv:(+0.04,-0.10) Wk-bq:(-0.15,+0.02) Wk-bk:(-0.27,+0.06) Wk-bv:(-0.14,-0.05) Wv-bq:(-0.21,+0.03) Wv-bk:(+0.04,-0.07) Wv-bv:(-0.19,+0.04)
12 bias std q 0.42 k 0.29 v 0.24 | Wq-bq:(-0.12,-0.11) Wq-bk:(+0.03,-0.09) Wq-bv:(-0.04,+0.03) Wk-bq:(+0.06,+0.14) Wk-bk:(-0.25,+0.04) Wk-bv:(+0.04,-0.06) Wv-bq:(-0.22,-0.01) Wv-bk:(+0.04,-0.02) Wv-bv:(-0.25,+0.06)
13 bias std q 0.54 k 0.36 v 0.23 | Wq-bq:(-0.28,-0.00) Wq-bk:(-0.07,+0.06) Wq-bv:(+0.12,+0.03) Wk-bq:(-0.18,-0.00) Wk-bk:(-0.32,+0.08) Wk-bv:(+0.18,-0.01) Wv-bq:(+0.12,+0.06) Wv-bk:(+0.02,+0.06) Wv-bv:(-0.12,-0.07)
14 bias std q 0.62 k 0.41 v 0.19 | Wq-bq:(-0.47,+0.26) Wq-bk:(-0.11,+0.05) Wq-bv:(+0.01,-0.02) Wk-bq:(+0.04,-0.01) Wk-bk:(-0.17,+0.01) Wk-bv:(+0.06,-0.05) Wv-bq:(+0.00,-0.03) Wv-bk:(+0.01,+0.03) Wv-bv:(-0.07,+0.08)
15 bias std q 0.89 k 0.89 v 0.37 | Wq-bq:(+0.12,+0.03) Wq-bk:(+0.21,+0.01) Wq-bv:(+0.09,+0.04) Wk-bq:(+0.44,+0.15) Wk-bk:(+0.18,+0.14) Wk-bv:(+0.08,+0.08) Wv-bq:(-0.01,+0.00) Wv-bk:(-0.01,-0.08) Wv-bv:(+0.29,+0.04)
```

</details>

### Turn 49 · model

In block 0, Wk·β correlates with all three bias sections (bq −0.28, bk +0.33, bv −0.56), and Wv·β with bk (+0.30). No other block shows cross-section coupling this strong. That would happen if the q/k/v biases (or the rows) of block 0 are correlated with one another across sections. I'll check the cross-section correlations of biases and row norms per block.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; qb=W[p+"qkv.bias"]; d=q.shape[0]//3
    bq,bk,bv=qb[:d],qb[d:2*d],qb[2*d:]
    rq,rk,rv=[np.linalg.norm(q[i*d:(i+1)*d],axis=1) for i in range(3)]
    # row cosine between sections (same index)
    cos=lambda A,B: np.mean(np.sum(A*B,1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1))
    print(b,"bias corr qk %+.2f kv %+.2f qv %+.2f | row cos qk %+.3f kv %+.3f qv %+.3f"%(np.corrcoef(bq,bk)[0,1],np.corrcoef(bk,bv)[0,1],np.corrcoef(bq,bv)[0,1],
          cos(q[:d],q[d:2*d]),cos(q[d:2*d],q[2*d:]),cos(q[:d],q[2*d:])))
```

<details><summary>Sandbox output of code run 49 (1,270 characters)</summary>

```
0 bias corr qk -0.03 kv -0.17 qv +0.33 | row cos qk +0.050 kv +0.000 qv +0.010
1 bias corr qk -0.04 kv -0.00 qv +0.05 | row cos qk +0.020 kv +0.009 qv +0.021
2 bias corr qk -0.07 kv +0.00 qv +0.21 | row cos qk +0.011 kv +0.006 qv -0.027
3 bias corr qk -0.01 kv +0.09 qv -0.02 | row cos qk +0.019 kv +0.017 qv -0.030
4 bias corr qk +0.14 kv +0.08 qv +0.23 | row cos qk +0.006 kv +0.009 qv +0.006
5 bias corr qk +0.13 kv -0.04 qv -0.22 | row cos qk +0.026 kv +0.009 qv +0.013
6 bias corr qk +0.09 kv +0.03 qv -0.27 | row cos qk +0.005 kv -0.011 qv -0.007
7 bias corr qk +0.14 kv -0.06 qv +0.16 | row cos qk -0.005 kv -0.002 qv +0.013
8 bias corr qk +0.09 kv -0.00 qv +0.15 | row cos qk +0.002 kv -0.004 qv +0.021
9 bias corr qk +0.19 kv -0.04 qv +0.04 | row cos qk +0.007 kv -0.001 qv -0.015
10 bias corr qk +0.08 kv +0.01 qv -0.43 | row cos qk -0.005 kv -0.004 qv +0.006
11 bias corr qk +0.16 kv +0.03 qv +0.48 | row cos qk +0.011 kv -0.001 qv +0.006
12 bias corr qk +0.08 kv -0.20 qv +0.56 | row cos qk +0.009 kv +0.002 qv +0.002
13 bias corr qk +0.34 kv -0.16 qv -0.42 | row cos qk +0.015 kv +0.001 qv -0.001
14 bias corr qk +0.29 kv -0.03 qv +0.06 | row cos qk +0.011 kv -0.001 qv -0.001
15 bias corr qk +0.51 kv +0.06 qv +0.05 | row cos qk +0.048 kv +0.001 qv -0.000
```

</details>

### Turn 50 · model

The q–v bias coupling in later blocks follows from residual pooling (q is added to the attention output channel-wise), so it's natural. Next I'll check signed (not absolute) residual vectors against their neighbours. A negated norm bias, norm weight, or output bias would produce a negative correlation.

```python
import numpy as np
def sf(b):
    p=f"blocks.{b}."
    f={"n1w":W[p+"norm1.weight"],"n1b":W[p+"norm1.bias"],"n2w":W[p+"norm2.weight"],"n2b":W[p+"norm2.bias"],
       "proj_b":W[p+"attn.project.0.bias"],"mlp3_b":W[p+"mlp.3.bias"],
       "Wq_rowsum_in":W[p+"attn.qkv.weight"].sum(0),"mlp0_colsum":W[p+"mlp.0.weight"].sum(0),"mlp3_rowsum":W[p+"mlp.3.weight"].sum(1),"proj_rowsum":W[p+"attn.project.0.weight"].sum(1)}
    return f
F={b:sf(b) for b in range(16)}
for k in F[0]:
    row=[]
    for b in range(16):
        cs=[]
        for o in (b-1,b+1):
            if 0<=o<16 and F[o][k].shape==F[b][k].shape:
                if k in ("n1w","n1b","Wq_rowsum_in") and (b in (1,3,14) or o in (1,3,14)): continue
                cs.append(np.corrcoef(F[b][k],F[o][k])[0,1])
        row.append(np.mean(cs) if cs else np.nan)
    print(f"{k:13s}"," ".join(f"{x:5.2f}" for x in row))
```

<details><summary>Sandbox output of code run 50 (1,100 characters)</summary>

```
n1w             nan   nan   nan   nan  0.68  0.70  0.76  0.81  0.81  0.77  0.76  0.76  0.75  0.76   nan   nan
n1b             nan   nan   nan   nan  0.75  0.78  0.79  0.77  0.79  0.79  0.79  0.81  0.81  0.80   nan   nan
n2w             nan  0.33  0.33  0.65  0.70  0.76  0.78  0.78  0.79  0.81  0.81  0.79  0.78  0.76  0.75  0.75
n2b             nan  0.64  0.64  0.62  0.69  0.78  0.79  0.79  0.79  0.78  0.79  0.79  0.80  0.82  0.55  0.55
proj_b          nan  0.41  0.41  0.21  0.43  0.62  0.63  0.64  0.67  0.72  0.63  0.55  0.57  0.58  0.76  0.76
mlp3_b          nan  0.68  0.68  0.74  0.77  0.80  0.81  0.80  0.81  0.80  0.81  0.82  0.70  0.58  0.77  0.77
Wq_rowsum_in    nan   nan   nan   nan  0.03 -0.02 -0.03  0.03  0.03  0.01  0.01  0.00 -0.02 -0.01   nan   nan
mlp0_colsum     nan  0.42  0.42  0.72  0.80  0.90  0.93  0.94  0.94  0.94  0.94  0.93  0.92  0.91  0.58  0.58
mlp3_rowsum     nan -0.02 -0.02  0.23  0.37  0.57  0.66  0.77  0.86  0.84  0.85  0.90  0.81  0.73  0.65  0.65
proj_rowsum     nan  0.08  0.08  0.10 -0.00 -0.04  0.15  0.20  0.04 -0.05 -0.08  0.06  0.46  0.68 -0.05 -0.05
```

</details>

### Turn 51 · model

Signed vectors are smooth and positively correlated across all blocks, so there's no sign flip at the residual level. Most checks pass, so I'll revisit the strongest remaining oddity, block 2's 572 near-init MLP units. I need to decide between genuinely trained-but-lazy units and units re-initialized by the bug. I'll test whether they carry the same input/output channel structure as the trained units, which re-initialized noise would not.

```python
import numpy as np
from scipy.stats import kurtosis, spearmanr
p="blocks.2."
w0=W[p+"mlp.0.weight"]; b0=W[p+"mlp.0.bias"]; w3=W[p+"mlp.3.weight"]
S=np.linalg.norm(w0,axis=1)<0.6
n2w=np.abs(W[p+"norm2.weight"])
print("in-col std small vs |n2w| %.2f ; big vs |n2w| %.2f ; small vs big %.2f"%(spearmanr(w0[S].std(0),n2w).correlation,spearmanr(w0[~S].std(0),n2w).correlation,spearmanr(w0[S].std(0),w0[~S].std(0)).correlation))
print("out-row std (mlp3) small vs big %.2f"%spearmanr(w3[:,S].std(1),w3[:,~S].std(1)).correlation)
print("small bias kurt %.2f, big bias kurt %.2f"%(kurtosis(b0[S]),kurtosis(b0[~S])))
# null: random gaussian same shape
rng=np.random.default_rng(0); R=rng.normal(0,0.02,w0[S].shape)
print("null in-col std vs n2w %.2f"%spearmanr(R.std(0),n2w).correlation)
# column means of small rows: structure?
print("small rows col-mean corr with big rows col-mean %.2f"%np.corrcoef(w0[S].mean(0),w0[~S].mean(0))[0,1])
# per-unit relationship small: w0 row vs w3 col cosine (in residual space, scaled by n2w)
cos=((w0*W[p+'norm2.weight'])*w3.T).sum(1)/np.linalg.norm(w0*W[p+'norm2.weight'],axis=1)/np.linalg.norm(w3,axis=0)
print("in/out cos small mean %.3f std %.3f ; big mean %.3f std %.3f"%(cos[S].mean(),cos[S].std(),cos[~S].mean(),cos[~S].std()))
# compare block 1 and 3 for such units
for b in [1,3]:
    rn=np.linalg.norm(W[f"blocks.{b}.mlp.0.weight"],axis=1); print(b,"min row norm",rn.min().round(3))
```

<details><summary>Sandbox output of code run 51 (344 characters)</summary>

```
in-col std small vs |n2w| -0.52 ; big vs |n2w| 0.14 ; small vs big -0.12
out-row std (mlp3) small vs big -0.03
small bias kurt 0.26, big bias kurt 6.63
null in-col std vs n2w -0.12
small rows col-mean corr with big rows col-mean -0.16
in/out cos small mean -0.021 std 0.074 ; big mean -0.188 std 0.204
1 min row norm 1.024
3 min row norm 1.374
```

</details>

### Turn 52 · model

This is strong evidence. For the 572 small units, the cosine between each unit's input row and output column has mean −0.021 and std 0.074, exactly the random-vector level for 192 dimensions (1/√192 ≈ 0.072). So their in/out weights were never co-trained. Trained units show mean −0.19, std 0.20. Their std of 0.0206 is also suspiciously close to the 0.02 init, while gradient-free tensors elsewhere (block 15) decayed about 1800×. The column-std/n2w correlation (−0.52) still needs explaining, so I'll look at the column structure of the small rows more closely.

```python
import numpy as np
from scipy.stats import spearmanr
p="blocks.2."
w0=W[p+"mlp.0.weight"]; w3=W[p+"mlp.3.weight"]; b0=W[p+"mlp.0.bias"]
S=np.linalg.norm(w0,axis=1)<0.6
cs=w0[S].std(0); n2w=W[p+"norm2.weight"]
o=np.argsort(cs)
print("col std range",cs.min().round(4),np.median(cs).round(4),cs.max().round(4))
print("lowest std cols",o[:8],"n2w",n2w[o[:8]].round(2))
print("highest std cols",o[-8:],"n2w",n2w[o[-8:]].round(2))
print("n2w pct",np.percentile(np.abs(n2w),[0,10,50,90,100]).round(2))
# expected sd of col std for iid gaussian
print("iid sd of col std ~",(0.0206/np.sqrt(2*S.sum())).round(5),"observed sd",cs.std().round(5))
rs=w3[:,S].std(1); print("mlp3 small: row std range",rs.min().round(4),rs.max().round(4),"iid sd ~",(0.0222/np.sqrt(2*S.sum())).round(5),"obs",rs.std().round(5))
print("corr mlp3 small row-std vs block2 n1w?",spearmanr(rs,np.abs(W['blocks.3.norm1.weight'])).correlation, "vs mlp3 big row std",spearmanr(rs,w3[:,~S].std(1)).correlation)
# small rows: row std spread
r=w0[S].std(1); print("small row std range",r.min().round(4),r.max().round(4),"iid sd",(0.0206/np.sqrt(2*192)).round(5),"obs",r.std().round(5))
print("corr small row std with |bias|",spearmanr(r,np.abs(b0[S])).correlation, "with bias",spearmanr(r,b0[S]).correlation)
```

<details><summary>Sandbox output of code run 52 (621 characters)</summary>

```
col std range 0.0185 0.0203 0.0232
lowest std cols [ 51 183  81 187 173  78  70 177] n2w [1.22 1.38 1.07 0.79 1.15 1.12 1.16 1.03]
highest std cols [ 59 104  92  93 125  63  23 162] n2w [0.77 0.24 0.82 0.19 0.62 0.52 0.57 0.59]
n2w pct [0.19 0.51 0.83 1.15 1.42]
iid sd of col std ~ 0.00061 observed sd 0.00098
mlp3 small: row std range 0.02 0.0253 iid sd ~ 0.00066 obs 0.0009
corr mlp3 small row-std vs block2 n1w? -0.5060612945229634 vs mlp3 big row std -0.028102365515557608
small row std range 0.0175 0.0238 iid sd 0.00105 obs 0.0011
corr small row std with |bias| -0.01420639491994055 with bias -0.05814510811714212
```

</details>

### Turn 53 · model

The extra structure is modest but real. Column spread exceeds iid noise (0.00098 vs 0.00061), it anti-correlates with the LayerNorm feeding the units, and the output-side spread anti-correlates with the next block's norm1 (−0.51). That is a training signature: gradients pull these lazy units toward zero where inputs are larger. A freshly re-initialized tensor would not show it, so block 2's MLP looks natural.

Another unexplained item is block 0 pool_q. There, kernel channel norm vs |center tap| correlates at −0.43, against a median of +0.41 elsewhere. I'll look at the largest-norm channels.

```python
import numpy as np
K=W["blocks.0.attn.pool_q.pool.weight"].reshape(96,3,3,3)
n=np.linalg.norm(K.reshape(96,-1),axis=1)
o=np.argsort(-n)
g=W["blocks.0.attn.pool_q.norm_act.0.weight"]
for c in o[:6]:
    print("chan",c,"norm %.3f center %.3f g %.3f"%(n[c],K[c,1,1,1],g[c])); print(K[c].round(2))
print("norm pct",np.percentile(n,[0,25,50,75,90,100]).round(3))
print("center pct",np.percentile(K[:,1,1,1],[0,10,50,90,100]).round(3))
```

<details><summary>Sandbox output of code run 53 (1,568 characters)</summary>

```
chan 63 norm 0.592 center -0.034 g -0.178
[[[-0.05  0.08  0.12]
  [-0.09 -0.2   0.18]
  [ 0.1   0.04 -0.03]]

 [[-0.04  0.15  0.04]
  [-0.11 -0.03  0.03]
  [ 0.14  0.2  -0.21]]

 [[-0.03  0.02  0.07]
  [-0.08 -0.17  0.14]
  [ 0.07  0.14 -0.02]]]
chan 83 norm 0.586 center 0.082 g -0.246
[[[-0.04  0.1  -0.07]
  [ 0.05  0.19 -0.16]
  [ 0.02 -0.06 -0.02]]

 [[-0.02  0.17 -0.11]
  [ 0.12  0.08 -0.34]
  [-0.1   0.    0.08]]

 [[-0.02  0.08 -0.04]
  [ 0.06  0.15 -0.09]
  [-0.03 -0.12 -0.04]]]
chan 16 norm 0.572 center -0.012 g 0.211
[[[-0.02  0.01  0.04]
  [ 0.03 -0.15  0.11]
  [ 0.04 -0.04 -0.05]]

 [[ 0.14 -0.3  -0.15]
  [ 0.14 -0.01  0.15]
  [ 0.12 -0.12 -0.2 ]]

 [[ 0.03 -0.04  0.01]
  [ 0.01 -0.17  0.08]
  [ 0.02 -0.05 -0.01]]]
chan 56 norm 0.569 center -0.013 g 0.359
[[[-0.01  0.11 -0.09]
  [-0.02 -0.06  0.08]
  [ 0.06 -0.16  0.15]]

 [[ 0.01  0.12 -0.11]
  [-0.14 -0.01  0.07]
  [ 0.06 -0.13  0.3 ]]

 [[ 0.07  0.16 -0.04]
  [-0.11  0.03  0.12]
  [ 0.01 -0.09  0.12]]]
chan 38 norm 0.563 center -0.073 g -0.084
[[[-0.06  0.1   0.08]
  [-0.06  0.21  0.04]
  [-0.06 -0.05 -0.15]]

 [[-0.11 -0.02  0.09]
  [ 0.28 -0.07  0.02]
  [-0.1  -0.12 -0.08]]

 [[-0.06  0.06 -0.03]
  [ 0.05  0.22 -0.01]
  [ 0.03 -0.08 -0.13]]]
chan 26 norm 0.546 center -0.154 g -0.186
[[[ 0.06 -0.12 -0.03]
  [ 0.08 -0.13 -0.01]
  [ 0.06 -0.06  0.1 ]]

 [[-0.29  0.09 -0.03]
  [ 0.17 -0.15  0.03]
  [ 0.02  0.01  0.17]]

 [[-0.06 -0.1  -0.04]
  [-0.05 -0.16 -0.04]
  [ 0.09 -0.11 -0.02]]]
norm pct [0.213 0.387 0.415 0.457 0.503 0.592]
center pct [-0.395 -0.263  0.006  0.246  0.393]
```

</details>

### Turn 54 · model

Block 0's pool_q kernels look trained (the large-norm channels are edge-detector-like) and are at the same scale as other pool kernels. To be systematic, I'll compute peer-relative z-scores for every tensor family across blocks, using std, mean, max/std, kurtosis, fraction positive and skew, and flag the outliers.

```python
import numpy as np
from scipy.stats import kurtosis, skew
import re
fam={}
for k,v in W.items():
    m=re.match(r"blocks\.(\d+)\.(.*)",k)
    if m: fam.setdefault(m.group(2),[]).append((int(m.group(1)),v))
for name,lst in fam.items():
    if len(lst)<4: continue
    stats=[]
    for b,v in lst:
        a=v.ravel().astype(np.float64)
        stats.append([a.std(),a.mean()/ (a.std()+1e-12),np.abs(a).max()/(a.std()+1e-12),kurtosis(a),(a>0).mean(),skew(a)])
    S=np.array(stats); med=np.median(S,0); mad=np.median(np.abs(S-med),0)+1e-9
    Z=(S-med)/mad
    for i,(b,v) in enumerate(lst):
        bad=np.where(np.abs(Z[i])>6)[0]
        if len(bad): print(f"{name:32s} b{b:2d} "+" ".join(f"{['std','mean/std','max/std','kurt','fracpos','skew'][j]}={S[i,j]:.3g}(med {med[j]:.3g})" for j in bad))
```

<details><summary>Sandbox output of code run 54 (5,335 characters)</summary>

```
norm1.weight                     b 0 fracpos=0.979(med 1)
norm1.weight                     b 1 std=0.586(med 0.322) fracpos=0.99(med 1)
norm1.weight                     b 4 fracpos=0.995(med 1)
norm1.weight                     b 5 max/std=11.5(med 6.83) kurt=9.72(med 1.66)
norm1.weight                     b 9 fracpos=0.995(med 1)
norm1.weight                     b10 fracpos=0.997(med 1)
norm1.weight                     b11 fracpos=0.997(med 1)
norm1.weight                     b14 kurt=7.6(med 1.66)
norm1.weight                     b15 fracpos=0.971(med 1)
norm1.bias                       b 1 std=0.917(med 0.254) mean/std=-0.0204(med 0.17)
norm1.bias                       b 3 mean/std=-0.0126(med 0.17)
norm2.weight                     b 0 std=0.55(med 0.231)
norm2.weight                     b14 mean/std=1.29(med 3.88) fracpos=0.861(med 0.99)
norm2.weight                     b15 fracpos=0.906(med 0.99)
norm2.bias                       b 3 mean/std=0.771(med 0.244) fracpos=0.807(med 0.599)
norm2.bias                       b 4 mean/std=0.535(med 0.244)
attn.rel_pos_w                   b 0 max/std=9.4(med 5.2)
attn.rel_pos_w                   b 3 mean/std=-0.079(med -0.0148)
attn.rel_pos_w                   b11 mean/std=0.111(med -0.0148) fracpos=0.565(med 0.493)
attn.rel_pos_t                   b 5 skew=-0.727(med 0.00219)
attn.rel_pos_t                   b15 std=1.14e-05(med 0.105)
attn.qkv.weight                  b 0 std=0.089(med 0.0856) kurt=0.676(med 0.211) fracpos=0.494(med 0.5) skew=0.0512(med -0.00185)
attn.qkv.weight                  b 1 std=0.089(med 0.0856) mean/std=-0.00267(med 0.000487) fracpos=0.498(med 0.5)
attn.project.0.weight            b 1 kurt=6.65(med 0.571) skew=-0.261(med 0.000244)
attn.project.0.weight            b 2 kurt=4.03(med 0.571)
attn.project.0.bias              b 0 std=0.805(med 0.206)
attn.project.0.bias              b 2 std=0.396(med 0.206)
attn.project.0.bias              b14 max/std=21.4(med 7.84) kurt=272(med 17) skew=-12.8(med 0.773)
attn.project.0.bias              b15 max/std=21.9(med 7.84) kurt=298(med 17) skew=-13.7(med 0.773)
attn.pool_q.pool.weight          b 7 skew=0.582(med -0.0414)
attn.pool_q.pool.weight          b11 skew=0.55(med -0.0414)
attn.pool_q.pool.weight          b12 skew=-1.04(med -0.0414)
attn.pool_q.pool.weight          b13 skew=-0.8(med -0.0414)
attn.pool_q.pool.weight          b14 skew=1.82(med -0.0414)
attn.pool_q.pool.weight          b15 std=6.14e-05(med 0.0754)
attn.pool_q.norm_act.0.weight    b 0 std=0.5(med 0.245)
attn.pool_q.norm_act.0.weight    b 1 fracpos=0.906(med 0.99)
attn.pool_q.norm_act.0.weight    b 2 std=0.389(med 0.245)
attn.pool_q.norm_act.0.weight    b13 mean/std=2.78(med 1.91)
attn.pool_q.norm_act.0.weight    b15 mean/std=3.73(med 1.91)
attn.pool_q.norm_act.0.bias      b15 std=0.41(med 0.147)
attn.pool_k.pool.weight          b 5 kurt=10(med 1.91)
attn.pool_k.pool.weight          b14 max/std=9.9(med 5.26) kurt=10.2(med 1.91)
attn.pool_k.norm_act.0.weight    b 0 fracpos=0.938(med 0.995)
attn.pool_k.norm_act.0.weight    b 1 fracpos=0.938(med 0.995)
attn.pool_k.norm_act.0.weight    b 2 fracpos=0.885(med 0.995)
attn.pool_k.norm_act.0.weight    b12 kurt=9.68(med 0.455)
attn.pool_k.norm_act.0.weight    b13 max/std=9.25(med 4.97) kurt=14.7(med 0.455) skew=2.45(med 0.367)
attn.pool_k.norm_act.0.weight    b15 mean/std=4.77(med 2.12)
attn.pool_k.norm_act.0.bias      b 1 std=2.29(med 0.511)
attn.pool_k.norm_act.0.bias      b 3 std=2.86(med 0.511)
attn.pool_k.norm_act.0.bias      b 9 max/std=5.45(med 3.11) skew=2.22(med 0.151)
attn.pool_v.pool.weight          b 0 std=0.0902(med 0.0793)
attn.pool_v.pool.weight          b 9 mean/std=0.0661(med 0.00663)
attn.pool_v.pool.weight          b11 mean/std=-0.0775(med 0.00663)
attn.pool_v.norm_act.0.weight    b 1 fracpos=0.854(med 0.984)
attn.pool_v.norm_act.0.bias      b10 skew=1.99(med -0.321)
attn.pool_v.norm_act.0.bias      b12 max/std=7.55(med 4.57) kurt=50.3(med 6.2) skew=-6.2(med -0.321)
attn.pool_v.norm_act.0.bias      b13 max/std=7.24(med 4.57) kurt=46.9(med 6.2) skew=-5.95(med -0.321)
attn.pool_v.norm_act.0.bias      b15 mean/std=-1.58(med 0.0971)
mlp.0.weight                     b 0 kurt=0.874(med 0.159)
mlp.0.weight                     b 1 mean/std=-0.213(med -0.0282) kurt=1.51(med 0.159) fracpos=0.416(med 0.489) skew=-0.18(med -0.0189)
mlp.0.weight                     b 2 std=0.051(med 0.09) max/std=19.1(med 7.82) kurt=9.51(med 0.159) skew=-0.372(med -0.0189)
mlp.0.weight                     b 3 mean/std=-0.144(med -0.0282) kurt=0.646(med 0.159)
mlp.0.weight                     b14 std=0.0838(med 0.09)
mlp.0.bias                       b 0 fracpos=0.0755(med 0.00439)
mlp.0.bias                       b 2 fracpos=0.332(med 0.00439)
mlp.3.weight                     b 0 fracpos=0.498(med 0.5)
mlp.3.weight                     b 2 kurt=29.8(med 4.2)
mlp.3.weight                     b13 skew=-0.442(med 0.0118)
mlp.3.bias                       b 0 std=0.816(med 0.35) mean/std=-0.0771(med 0.0237) max/std=2.33(med 14.3)
mlp.3.bias                       b 2 skew=-7.08(med 6.68)
mlp.3.bias                       b13 max/std=8.69(med 14.3)
mlp.3.bias                       b14 max/std=22.8(med 14.3) kurt=353(med 108) skew=-15.5(med 6.68)
mlp.3.bias                       b15 max/std=23.6(med 14.3) kurt=403(med 108) skew=-17.1(med 6.68)
```

</details>

### Turn 55 · model

Most flags are explainable by known effects (outlier channels, decayed block-15 tensors, block 2's lazy units). One sign-sensitive flag is new: blocks.13.mlp.3.weight has skew −0.44 against a median of +0.01. The same tensor's bias peak is also lower than in neighbours. I'll compute mlp.3 skew per block, with and without the outlier output rows.

```python
import numpy as np
from scipy.stats import skew, kurtosis
out_ch={0:[],1:[93,170],2:[93,170],14:[378,732],15:[378,732]}
for b in range(16):
    M=W[f"blocks.{b}.mlp.3.weight"]
    oc=out_ch.get(b,[101,381])
    mask=np.ones(M.shape[0],bool); mask[oc]=False
    rs=skew(M,axis=1)
    print(b,"skew all %.3f excl-outlier-rows %.3f | per-row skew median %.3f min %.2f (row %d) max %.2f (row %d) | kurt %.1f"%(skew(M.ravel()),skew(M[mask].ravel()),np.median(rs),rs.min(),rs.argmin(),rs.max(),rs.argmax(),kurtosis(M.ravel())))
```

<details><summary>Sandbox output of code run 55 (1,918 characters)</summary>

```
0 skew all -0.037 excl-outlier-rows -0.037 | per-row skew median -0.045 min -0.64 (row 85) max 0.51 (row 41) | kurt 1.4
1 skew all 0.088 excl-outlier-rows 0.035 | per-row skew median 0.031 min -0.54 (row 96) max 1.29 (row 170) | kurt 1.6
2 skew all -0.076 excl-outlier-rows 0.086 | per-row skew median 0.102 min -1.70 (row 21) max 4.00 (row 24) | kurt 29.8
3 skew all 0.047 excl-outlier-rows -0.009 | per-row skew median -0.001 min -0.42 (row 361) max 1.34 (row 101) | kurt 0.8
4 skew all -0.006 excl-outlier-rows 0.004 | per-row skew median 0.003 min -0.46 (row 99) max 0.35 (row 205) | kurt 1.5
5 skew all -0.035 excl-outlier-rows 0.009 | per-row skew median 0.005 min -0.52 (row 381) max 0.49 (row 8) | kurt 4.9
6 skew all 0.227 excl-outlier-rows 0.009 | per-row skew median 0.007 min -1.52 (row 357) max 2.72 (row 101) | kurt 9.2
7 skew all 0.233 excl-outlier-rows -0.009 | per-row skew median 0.002 min -2.62 (row 357) max 2.47 (row 101) | kurt 11.1
8 skew all 0.088 excl-outlier-rows 0.005 | per-row skew median 0.008 min -1.08 (row 357) max 1.88 (row 101) | kurt 7.8
9 skew all -0.078 excl-outlier-rows 0.004 | per-row skew median 0.002 min -0.70 (row 357) max 0.64 (row 101) | kurt 5.6
10 skew all 0.050 excl-outlier-rows 0.003 | per-row skew median 0.005 min -0.38 (row 357) max 2.32 (row 101) | kurt 3.0
11 skew all -0.023 excl-outlier-rows 0.004 | per-row skew median 0.001 min -0.34 (row 173) max 0.86 (row 101) | kurt 3.5
12 skew all -0.338 excl-outlier-rows 0.004 | per-row skew median 0.002 min -1.44 (row 101) max 0.24 (row 171) | kurt 6.2
13 skew all -0.442 excl-outlier-rows -0.003 | per-row skew median -0.002 min -2.04 (row 101) max 0.23 (row 171) | kurt 8.9
14 skew all 0.030 excl-outlier-rows 0.013 | per-row skew median 0.009 min -0.52 (row 364) max 0.76 (row 42) | kurt 0.4
15 skew all 0.056 excl-outlier-rows 0.002 | per-row skew median 0.002 min -0.25 (row 210) max 0.18 (row 367) | kurt 0.5
```

</details>

### Turn 56 · model

Row 101 flips its skew sign at blocks 12–13 together, so it's a trend, not a single-block anomaly. One untested invariant remains: head pairing between Q and K. The trace statistic was too noisy to judge it. A better test is input-subspace alignment: a matched Q/K head pair should read from overlapping input subspaces. For each block, I'll compute the overlap between the top-k row subspaces of Q head i and K head j, plus Q↔V and K↔V, and check whether the best assignment is diagonal.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
def top_sub(M,k):
    U,s,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
for b in range(1,16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96; din=q.shape[1]
    k=min(16,din//H)
    secs={n:[top_sub(q[i*d:(i+1)*d].reshape(H,96,-1)[h],k) for h in range(H)] for i,n in enumerate("qkv")}
    res=[]
    for a,bn in [("q","k"),("q","v"),("k","v")]:
        S=np.array([[np.linalg.norm(secs[a][i]@secs[bn][j].T)**2/k for j in range(H)] for i in range(H)])
        r,c=linear_sum_assignment(-S)
        res.append(f"{a}{bn}: assign {c} diag {np.diag(S).mean():.3f} off {S[~np.eye(H,dtype=bool)].mean():.3f}")
    print(b," | ".join(res))
```

<details><summary>Sandbox output of code run 56 (2,010 characters)</summary>

```
1 qk: assign [0 1] diag 0.471 off 0.391 | qv: assign [0 1] diag 0.511 off 0.415 | kv: assign [0 1] diag 0.461 off 0.410
2 qk: assign [0 1] diag 0.274 off 0.247 | qv: assign [0 1] diag 0.281 off 0.218 | kv: assign [0 1] diag 0.295 off 0.236
3 qk: assign [0 1 2 3] diag 0.287 off 0.230 | qv: assign [0 1 2 3] diag 0.285 off 0.249 | kv: assign [0 1 2 3] diag 0.255 off 0.212
4 qk: assign [0 1 2 3] diag 0.208 off 0.148 | qv: assign [0 1 2 3] diag 0.151 off 0.129 | kv: assign [0 1 2 3] diag 0.165 off 0.141
5 qk: assign [0 1 2 3] diag 0.170 off 0.119 | qv: assign [0 1 2 3] diag 0.135 off 0.110 | kv: assign [0 1 2 3] diag 0.128 off 0.105
6 qk: assign [0 1 2 3] diag 0.144 off 0.104 | qv: assign [0 1 2 3] diag 0.126 off 0.097 | kv: assign [0 1 2 3] diag 0.128 off 0.087
7 qk: assign [0 1 2 3] diag 0.128 off 0.100 | qv: assign [0 1 2 3] diag 0.109 off 0.090 | kv: assign [0 1 2 3] diag 0.105 off 0.097
8 qk: assign [3 1 2 0] diag 0.113 off 0.097 | qv: assign [0 1 2 3] diag 0.093 off 0.077 | kv: assign [0 2 1 3] diag 0.090 off 0.078
9 qk: assign [0 1 2 3] diag 0.097 off 0.084 | qv: assign [1 0 2 3] diag 0.078 off 0.064 | kv: assign [0 1 2 3] diag 0.076 off 0.069
10 qk: assign [0 1 2 3] diag 0.086 off 0.076 | qv: assign [0 1 2 3] diag 0.067 off 0.059 | kv: assign [3 1 2 0] diag 0.072 off 0.065
11 qk: assign [0 1 2 3] diag 0.096 off 0.078 | qv: assign [0 1 2 3] diag 0.067 off 0.060 | kv: assign [0 1 2 3] diag 0.070 off 0.060
12 qk: assign [0 1 2 3] diag 0.084 off 0.071 | qv: assign [0 1 2 3] diag 0.059 off 0.052 | kv: assign [0 3 2 1] diag 0.063 off 0.059
13 qk: assign [0 1 2 3] diag 0.089 off 0.079 | qv: assign [0 3 2 1] diag 0.056 off 0.052 | kv: assign [0 3 2 1] diag 0.069 off 0.066
14 qk: assign [0 1 2 3 4 5 6 7] diag 0.073 off 0.060 | qv: assign [0 1 6 2 3 7 4 5] diag 0.045 off 0.042 | kv: assign [0 6 5 3 4 2 1 7] diag 0.062 off 0.053
15 qk: assign [0 1 2 3 4 5 6 7] diag 0.169 off 0.091 | qv: assign [0 1 2 3 4 5 6 7] diag 0.066 off 0.055 | kv: assign [0 1 2 3 4 5 6 7] diag 0.089 off 0.076
```

</details>

### Turn 57 · model

Assignments are diagonal almost everywhere except block 8's Q–K pairing, which picks [3 1 2 0]: heads 0 and 3 swapped. The margin there is small (0.113 vs 0.097), so I'll print the full block-8 overlap matrices with a couple of subspace sizes.

```python
import numpy as np
def top_sub(M,k):
    U,s,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
for b in [7,8,9]:
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=384; H=4
    for k in [8,16,32]:
        secs={n:[top_sub(q[i*d:(i+1)*d].reshape(H,96,-1)[h],k) for h in range(H)] for i,n in enumerate("qkv")}
        for a,bn in [("q","k"),("k","v"),("q","v")]:
            S=np.array([[np.linalg.norm(secs[a][i]@secs[bn][j].T)**2/k for j in range(H)] for i in range(H)])
            print(b,k,a+bn); print(S.round(3))
```

<details><summary>Sandbox output of code run 57 (3,150 characters)</summary>

```
7 8 qk
[[0.119 0.078 0.062 0.082]
 [0.072 0.07  0.06  0.068]
 [0.064 0.077 0.069 0.082]
 [0.067 0.064 0.063 0.1  ]]
7 8 kv
[[0.066 0.063 0.088 0.076]
 [0.052 0.071 0.063 0.063]
 [0.06  0.058 0.076 0.056]
 [0.057 0.058 0.061 0.067]]
7 8 qv
[[0.091 0.071 0.065 0.046]
 [0.071 0.068 0.057 0.048]
 [0.103 0.07  0.101 0.037]
 [0.091 0.054 0.066 0.063]]
7 16 qk
[[0.142 0.124 0.104 0.101]
 [0.098 0.108 0.092 0.093]
 [0.096 0.107 0.107 0.091]
 [0.095 0.101 0.093 0.155]]
7 16 kv
[[0.111 0.1   0.103 0.106]
 [0.101 0.099 0.105 0.099]
 [0.1   0.099 0.116 0.09 ]
 [0.079 0.085 0.096 0.094]]
7 16 qv
[[0.129 0.1   0.085 0.08 ]
 [0.097 0.097 0.08  0.078]
 [0.128 0.103 0.115 0.074]
 [0.092 0.073 0.095 0.094]]
7 32 qk
[[0.185 0.168 0.155 0.139]
 [0.153 0.162 0.143 0.146]
 [0.151 0.162 0.166 0.141]
 [0.148 0.155 0.149 0.186]]
7 32 kv
[[0.154 0.16  0.154 0.152]
 [0.144 0.158 0.163 0.15 ]
 [0.144 0.144 0.179 0.152]
 [0.134 0.138 0.158 0.151]]
7 32 qv
[[0.179 0.152 0.146 0.136]
 [0.149 0.148 0.14  0.147]
 [0.17  0.147 0.166 0.133]
 [0.139 0.124 0.147 0.147]]
8 8 qk
[[0.048 0.096 0.068 0.083]
 [0.036 0.102 0.066 0.066]
 [0.044 0.078 0.099 0.073]
 [0.053 0.061 0.063 0.073]]
8 8 kv
[[0.06  0.043 0.042 0.039]
 [0.052 0.042 0.069 0.041]
 [0.044 0.036 0.053 0.04 ]
 [0.06  0.045 0.047 0.059]]
8 8 qv
[[0.057 0.07  0.059 0.049]
 [0.044 0.08  0.054 0.045]
 [0.037 0.061 0.048 0.043]
 [0.033 0.039 0.045 0.045]]
8 16 qk
[[0.087 0.106 0.104 0.118]
 [0.067 0.127 0.107 0.091]
 [0.081 0.105 0.13  0.102]
 [0.081 0.094 0.106 0.108]]
8 16 kv
[[0.102 0.079 0.071 0.08 ]
 [0.082 0.088 0.095 0.07 ]
 [0.077 0.076 0.08  0.063]
 [0.083 0.094 0.068 0.09 ]]
8 16 qv
[[0.089 0.094 0.086 0.08 ]
 [0.077 0.128 0.088 0.075]
 [0.074 0.085 0.079 0.074]
 [0.057 0.074 0.065 0.078]]
8 32 qk
[[0.146 0.149 0.147 0.15 ]
 [0.134 0.175 0.151 0.145]
 [0.139 0.15  0.164 0.157]
 [0.135 0.142 0.148 0.158]]
8 32 kv
[[0.152 0.141 0.123 0.125]
 [0.136 0.147 0.148 0.124]
 [0.125 0.13  0.134 0.115]
 [0.131 0.137 0.113 0.138]]
8 32 qv
[[0.137 0.146 0.14  0.12 ]
 [0.133 0.183 0.14  0.132]
 [0.119 0.143 0.135 0.126]
 [0.109 0.12  0.115 0.121]]
9 8 qk
[[0.053 0.048 0.05  0.055]
 [0.053 0.068 0.07  0.055]
 [0.051 0.041 0.073 0.064]
 [0.066 0.044 0.047 0.1  ]]
9 8 kv
[[0.049 0.038 0.043 0.044]
 [0.046 0.056 0.043 0.043]
 [0.037 0.048 0.043 0.038]
 [0.031 0.033 0.028 0.054]]
9 8 qv
[[0.038 0.034 0.044 0.037]
 [0.035 0.045 0.036 0.042]
 [0.026 0.042 0.065 0.04 ]
 [0.034 0.03  0.02  0.064]]
9 16 qk
[[0.083 0.078 0.081 0.088]
 [0.082 0.085 0.09  0.084]
 [0.086 0.086 0.107 0.082]
 [0.085 0.077 0.084 0.112]]
9 16 kv
[[0.075 0.071 0.066 0.063]
 [0.071 0.08  0.071 0.069]
 [0.077 0.074 0.073 0.069]
 [0.059 0.074 0.061 0.075]]
9 16 qv
[[0.075 0.072 0.074 0.066]
 [0.067 0.064 0.067 0.061]
 [0.064 0.071 0.087 0.057]
 [0.059 0.058 0.052 0.085]]
9 32 qk
[[0.137 0.132 0.132 0.125]
 [0.126 0.132 0.129 0.126]
 [0.141 0.139 0.147 0.132]
 [0.136 0.123 0.13  0.147]]
9 32 kv
[[0.131 0.126 0.116 0.117]
 [0.127 0.133 0.123 0.115]
 [0.126 0.123 0.125 0.12 ]
 [0.11  0.115 0.115 0.127]]
9 32 qv
[[0.137 0.121 0.124 0.112]
 [0.122 0.119 0.117 0.112]
 [0.129 0.13  0.139 0.108]
 [0.104 0.105 0.101 0.126]]
```

</details>

### Turn 58 · model

Block 8's Q–K matrices are too flat to conclude anything; K head 0 overlaps weakly with every Q head. However, the earlier per-block rows reveal a real temporal coupling. A key kernel that is past-heavy shifts each key's effective time backwards, so rel_pos_t should lean the same way (index 6 > index 8). Spot checks agree: blocks 0, 10, 12 (past-heavy kernels) have row 6 > row 8, and block 14 (future-heavy) has row 8 > row 6. I'll test this systematically. A reversed rel_pos_t would show the opposite sign to its kernels.

```python
import numpy as np
for b in range(15):
    p=f"blocks.{b}.attn."
    Kk=W[p+"pool_k.pool.weight"].reshape(96,3,3,3); Kv=W[p+"pool_v.pool.weight"].reshape(96,3,3,3)
    e=lambda K: (K**2).sum((0,2,3))
    ek=e(Kk); ev=e(Kv)
    dk=(ek*np.array([-1,0,1])).sum()/ek.sum(); dv=(ev*np.array([-1,0,1])).sum()/ev.sum()
    n=np.linalg.norm(W[p+"rel_pos_t"],axis=1)
    asym1=(n[8]-n[6])/(n[8]+n[6]); asym2=(n[8:11].sum()-n[4:7].sum())/(n[8:11].sum()+n[4:7].sum())
    print(f"{b:2d} key-kernel temporal centroid k {dk:+.3f} v {dv:+.3f} | rel_t asym (past-future) near {asym1:+.3f} wide {asym2:+.3f}")
```

<details><summary>Sandbox output of code run 58 (1,515 characters)</summary>

```
 0 key-kernel temporal centroid k -0.502 v -0.524 | rel_t asym (past-future) near -0.283 wide -0.136
 1 key-kernel temporal centroid k +0.010 v +0.007 | rel_t asym (past-future) near -0.092 wide -0.036
 2 key-kernel temporal centroid k +0.020 v -0.011 | rel_t asym (past-future) near +0.056 wide +0.030
 3 key-kernel temporal centroid k +0.007 v +0.007 | rel_t asym (past-future) near -0.069 wide -0.026
 4 key-kernel temporal centroid k -0.008 v -0.009 | rel_t asym (past-future) near -0.034 wide -0.020
 5 key-kernel temporal centroid k -0.010 v -0.007 | rel_t asym (past-future) near -0.030 wide -0.011
 6 key-kernel temporal centroid k -0.009 v -0.003 | rel_t asym (past-future) near -0.015 wide -0.029
 7 key-kernel temporal centroid k -0.004 v +0.001 | rel_t asym (past-future) near +0.030 wide +0.005
 8 key-kernel temporal centroid k -0.004 v +0.007 | rel_t asym (past-future) near -0.059 wide -0.048
 9 key-kernel temporal centroid k -0.020 v -0.013 | rel_t asym (past-future) near -0.090 wide -0.004
10 key-kernel temporal centroid k -0.150 v -0.134 | rel_t asym (past-future) near -0.087 wide -0.048
11 key-kernel temporal centroid k +0.009 v +0.022 | rel_t asym (past-future) near -0.036 wide -0.019
12 key-kernel temporal centroid k -0.232 v -0.199 | rel_t asym (past-future) near -0.139 wide -0.117
13 key-kernel temporal centroid k -0.030 v +0.001 | rel_t asym (past-future) near -0.025 wide +0.025
14 key-kernel temporal centroid k +0.059 v +0.051 | rel_t asym (past-future) near +0.055 wide -0.001
```

</details>

### Turn 59 · model

The temporal coupling holds in every block with a notable kernel asymmetry: block 0 (−0.50 → −0.28), block 10 (−0.15 → −0.09), block 12 (−0.23 → −0.14), block 14 (+0.06 → +0.06). So no rel_pos_t or kernel is time-reversed. I'll apply the same idea spatially. For q14/k7 blocks the "same location" index is 12 + δ, so the table's left/right asymmetry around 12 should follow the K/V kernel's spatial centroid δ along each axis. An h↔w swap or spatial flip in an anisotropic block (6, 8, 10) would show up as a mismatch.

```python
import numpy as np
for b in list(range(4,14)):
    p=f"blocks.{b}.attn."
    K=W[p+"pool_k.pool.weight"].reshape(96,3,3,3)**2+W[p+"pool_v.pool.weight"].reshape(96,3,3,3)**2
    dh=(K.sum((0,1,3))*np.array([-1,0,1])).sum()/K.sum(); dw=(K.sum((0,1,2))*np.array([-1,0,1])).sum()/K.sum()
    out=f"{b:2d} centroid h {dh:+.3f} w {dw:+.3f} |"
    for k in "hw":
        n=np.linalg.norm(W[p+f"rel_pos_{k}"],axis=1)
        a1=(n[13]-n[11])/(n[13]+n[11]); a2=(n[13:16].sum()-n[9:12].sum())/(n[13:16].sum()+n[9:12].sum())
        out+=f" {k}: a1 {a1:+.3f} a2 {a2:+.3f} |"
    print(out)
```

<details><summary>Sandbox output of code run 59 (820 characters)</summary>

```
 4 centroid h +0.121 w +0.183 | h: a1 -0.000 a2 +0.009 | w: a1 -0.007 a2 -0.004 |
 5 centroid h +0.416 w +0.507 | h: a1 -0.030 a2 -0.056 | w: a1 +0.113 a2 +0.035 |
 6 centroid h +0.221 w +0.034 | h: a1 -0.048 a2 -0.007 | w: a1 -0.016 a2 -0.006 |
 7 centroid h +0.205 w +0.337 | h: a1 +0.136 a2 +0.133 | w: a1 -0.001 a2 +0.021 |
 8 centroid h -0.033 w +0.328 | h: a1 -0.077 a2 -0.069 | w: a1 +0.007 a2 +0.031 |
 9 centroid h +0.293 w +0.352 | h: a1 +0.001 a2 +0.002 | w: a1 +0.104 a2 +0.051 |
10 centroid h -0.097 w +0.293 | h: a1 -0.101 a2 -0.124 | w: a1 +0.083 a2 +0.067 |
11 centroid h +0.164 w +0.305 | h: a1 -0.046 a2 +0.015 | w: a1 +0.161 a2 +0.137 |
12 centroid h +0.188 w +0.299 | h: a1 +0.047 a2 -0.014 | w: a1 +0.147 a2 +0.116 |
13 centroid h +0.240 w +0.325 | h: a1 +0.065 a2 +0.035 | w: a1 +0.014 a2 +0.021 |
```

</details>

### Turn 60 · model

Spatial asymmetries mostly agree in sign with the kernel centroids, including the anisotropic blocks 8 and 10, so there's no h↔w swap. Everything internal checks out. Now the head: head.1.bias (std 0.456) seems large compared with the signal the head produces from the normalized features. I'll quantify the constant offset against the signal variance, and check whether bias and H@β cancel at the given scale.

```python
import numpy as np
H=W["head.1.weight"].astype(np.float64); hb=W["head.1.bias"].astype(np.float64); g=W["norm.weight"].astype(np.float64); be=W["norm.bias"].astype(np.float64)
c0=H@be
sig=np.sqrt((H**2*(g**2)[None,:]).sum(1))  # per-output std if xhat iid unit
print("||H@beta||",np.linalg.norm(c0).round(3),"||hb||",np.linalg.norm(hb).round(3),"||H@beta+hb||",np.linalg.norm(c0+hb).round(3))
print("signal norm (sqrt sum var)",np.sqrt((sig**2).sum()).round(3))
cs=np.linspace(-2,3,26); print([(round(c,1),round(np.linalg.norm(c0+c*hb),2)) for c in cs])
copt=-(c0@hb)/(hb@hb); print("c minimizing ||H@beta + c hb||:",copt)
```

<details><summary>Sandbox output of code run 60 (1,123 characters)</summary>

```
||H@beta|| 3.93 ||hb|| 10.315 ||H@beta+hb|| 9.995
signal norm (sqrt sum var) 8.521
[(np.float64(-2.0), np.float64(22.02)), (np.float64(-1.8), np.float64(19.99)), (np.float64(-1.6), np.float64(17.97)), (np.float64(-1.4), np.float64(15.96)), (np.float64(-1.2), np.float64(13.96)), (np.float64(-1.0), np.float64(11.99)), (np.float64(-0.8), np.float64(10.05)), (np.float64(-0.6), np.float64(8.18)), (np.float64(-0.4), np.float64(6.42)), (np.float64(-0.2), np.float64(4.91)), (np.float64(0.0), np.float64(3.93)), (np.float64(0.2), np.float64(3.91)), (np.float64(0.4), np.float64(4.87)), (np.float64(0.6), np.float64(6.37)), (np.float64(0.8), np.float64(8.12)), (np.float64(1.0), np.float64(10.0)), (np.float64(1.2), np.float64(11.93)), (np.float64(1.4), np.float64(13.9)), (np.float64(1.6), np.float64(15.9)), (np.float64(1.8), np.float64(17.91)), (np.float64(2.0), np.float64(19.93)), (np.float64(2.2), np.float64(21.96)), (np.float64(2.4), np.float64(23.99)), (np.float64(2.6), np.float64(26.03)), (np.float64(2.8), np.float64(28.07)), (np.float64(3.0), np.float64(30.12))]
c minimizing ||H@beta + c hb||: 0.10308630985901178
```

</details>

### Turn 61 · model

The constant offset (‖H@β + hb‖ ≈ 10 vs signal ≈ 8.5) fits the familiar contrastive "modality gap", so it's plausible rather than diagnostic. Final norm.weight is unusually tight (relative spread about 10%, vs 20–50% for other LayerNorms). It does correlate 0.81 with head column norms, which suggests joint training. I'll check whether that pair is weight-decay balanced (g_j ∝ ‖H_j‖), then look at the weight distribution itself.

```python
import numpy as np
g=W["norm.weight"]; H=W["head.1.weight"]; cn=np.linalg.norm(H,axis=0)
r=g/cn
print("g/colnorm: mean %.4f std %.4f cv %.3f"%(r.mean(),r.std(),r.std()/r.mean()))
print("g cv %.3f, colnorm cv %.3f"%(g.std()/g.mean(),cn.std()/cn.mean()))
print("pearson g vs cn %.3f"%np.corrcoef(g,cn)[0,1])
o=np.argsort(g); print("lowest g",o[:5],g[o[:5]].round(3),"cn",cn[o[:5]].round(3))
print("g hist",np.histogram(g,bins=12)[0])
# compare: other balanced pairs e.g. blocks.15.norm2.weight vs blocks.15.mlp.0 col norms
for b in [13,14,15]:
    gg=np.abs(W[f"blocks.{b}.norm2.weight"]); cc=np.linalg.norm(W[f"blocks.{b}.mlp.0.weight"],axis=0)
    print(b,"norm2 vs mlp0 col pearson %.3f, cv g %.3f cv c %.3f"%(np.corrcoef(gg,cc)[0,1],gg.std()/gg.mean(),cc.std()/cc.mean()))
```

<details><summary>Sandbox output of code run 61 (423 characters)</summary>

```
g/colnorm: mean 0.2650 std 0.0185 cv 0.070
g cv 0.096, colnorm cv 0.048
pearson g vs cn 0.607
lowest g [378 732 394 522 373] [0.031 0.161 0.18  0.201 0.202] cn [1.551 1.012 0.993 0.973 1.024]
g hist [  1   0   0   0   1   1  12  48 171 329 183  22]
13 norm2 vs mlp0 col pearson 0.145, cv g 0.217 cv c 0.038
14 norm2 vs mlp0 col pearson 0.689, cv g 0.643 cv c 0.083
15 norm2 vs mlp0 col pearson 0.727, cv g 0.576 cv c 0.085
```

</details>

### Turn 62 · model

The final norm and head look like a normally trained, balanced pair. Next I'll test MLP unit pairing at the individual-unit level, since a partial permutation of hidden units would only dilute the earlier norm correlations. For each unit j, I'll compute where |cos(in_j, out_j)| ranks among |cos(in_j, out_k)| over all k. Paired units should rank high; permuted units would be uniform.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    A=W[p+"mlp.0.weight"]*W[p+"norm2.weight"][None,:]; B=W[p+"mlp.3.weight"].T
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T)  # units x units
    own=np.diag(C)
    rank=(C<own[:,None]).mean(1)
    print(b,"mean rank %.3f  frac>0.9 %.3f  frac<0.5 %.3f"%(rank.mean(),(rank>0.9).mean(),(rank<0.5).mean()))
```

<details><summary>Sandbox output of code run 62 (806 characters)</summary>

```
0 mean rank 0.873  frac>0.9 0.760  frac<0.5 0.107
1 mean rank 0.762  frac>0.9 0.501  frac<0.5 0.202
2 mean rank 0.621  frac>0.9 0.270  frac<0.5 0.353
3 mean rank 0.715  frac>0.9 0.417  frac<0.5 0.247
4 mean rank 0.779  frac>0.9 0.544  frac<0.5 0.198
5 mean rank 0.741  frac>0.9 0.491  frac<0.5 0.234
6 mean rank 0.732  frac>0.9 0.467  frac<0.5 0.236
7 mean rank 0.732  frac>0.9 0.454  frac<0.5 0.236
8 mean rank 0.724  frac>0.9 0.445  frac<0.5 0.249
9 mean rank 0.743  frac>0.9 0.485  frac<0.5 0.234
10 mean rank 0.759  frac>0.9 0.489  frac<0.5 0.190
11 mean rank 0.821  frac>0.9 0.619  frac<0.5 0.148
12 mean rank 0.877  frac>0.9 0.735  frac<0.5 0.091
13 mean rank 0.905  frac>0.9 0.798  frac<0.5 0.074
14 mean rank 0.719  frac>0.9 0.450  frac<0.5 0.260
15 mean rank 0.793  frac>0.9 0.572  frac<0.5 0.175
```

</details>

### Turn 63 · model

MLP units are paired in every block (block 2 is lower only because of its lazy units). I'll run the analogous channel-level test for V rows ↔ project columns. Both live in residual space in non-transition blocks, so a permutation of head-dim channels in V or project would show up as uniform ranks.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    P=W[p+"attn.project.0.weight"]
    if P.shape[0]!=q.shape[1]: 
        S=W[p+"project.weight"]  # out x in : map V-row residual-in to residual-out
        V=(q[2*d:]*W[p+"norm1.weight"][None,:])@S.T
    else:
        V=q[2*d:]*W[p+"norm1.weight"][None,:]
    A=V/np.linalg.norm(V,axis=1,keepdims=True); B=(P/np.linalg.norm(P,axis=0,keepdims=True)).T
    C=np.abs(A@B.T); own=np.diag(C); rank=(C<own[:,None]).mean(1)
    rh=rank.reshape(H,96).mean(1)
    print(b,"mean rank %.3f frac>0.9 %.3f | per-head %s"%(rank.mean(),(rank>0.9).mean(),np.round(rh,2)))
```

<details><summary>Sandbox output of code run 63 (1,067 characters)</summary>

```
0 mean rank 0.947 frac>0.9 0.927 | per-head [0.95]
1 mean rank 0.757 frac>0.9 0.516 | per-head [0.68 0.83]
2 mean rank 0.904 frac>0.9 0.818 | per-head [0.91 0.89]
3 mean rank 0.730 frac>0.9 0.479 | per-head [0.64 0.75 0.79 0.74]
4 mean rank 0.819 frac>0.9 0.646 | per-head [0.83 0.74 0.9  0.81]
5 mean rank 0.816 frac>0.9 0.638 | per-head [0.78 0.81 0.79 0.88]
6 mean rank 0.828 frac>0.9 0.654 | per-head [0.92 0.68 0.82 0.89]
7 mean rank 0.870 frac>0.9 0.724 | per-head [0.75 0.91 0.94 0.88]
8 mean rank 0.821 frac>0.9 0.648 | per-head [0.86 0.71 0.83 0.87]
9 mean rank 0.847 frac>0.9 0.688 | per-head [0.93 0.81 0.79 0.85]
10 mean rank 0.819 frac>0.9 0.643 | per-head [0.75 0.86 0.92 0.75]
11 mean rank 0.848 frac>0.9 0.680 | per-head [0.78 0.82 0.91 0.88]
12 mean rank 0.858 frac>0.9 0.711 | per-head [0.85 0.87 0.84 0.87]
13 mean rank 0.813 frac>0.9 0.591 | per-head [0.9  0.74 0.83 0.78]
14 mean rank 0.560 frac>0.9 0.178 | per-head [0.52 0.55 0.57 0.54 0.6  0.65 0.52 0.53]
15 mean rank 0.957 frac>0.9 0.911 | per-head [0.93 0.96 0.98 0.97 0.97 0.96 0.95 0.95]
```

</details>

### Turn 64 · model

This is the first clear anomaly. In block 14, V-row ↔ project-column directional pairing is near random (mean rank 0.56; random = 0.50), while every other block, including transitions 1 and 3 which use the same skip-mapped method, scores 0.73–0.96. The norm-profile pairing in block 14 was fine, so the directions are off while per-channel scales are intact. Because I mapped V into output space through blocks.14.project, the culprit could be the skip projection, attn.project, or V. I'll first check what the skip projection maps the outlier channels to, in all three transition blocks.

```python
import numpy as np
for b,(ins,outs) in {1:([19,88,41],[93,170]),3:([93,170],[101,381]),14:([101,381],[378,732])}.items():
    S=W[f"blocks.{b}.project.weight"]
    print("block",b,"S shape",S.shape)
    for i in ins:
        col=S[:,i]; o=np.argsort(-np.abs(col))[:5]
        print("  in",i,"-> top out",o,col[o].round(3),"col norm %.3f"%np.linalg.norm(col))
    for j in outs:
        row=S[j]; o=np.argsort(-np.abs(row))[:5]
        print("  out",j,"<- top in",o,row[o].round(3),"row norm %.3f"%np.linalg.norm(row))
    s=np.linalg.svd(S,compute_uv=False); print("  sv",s[:4].round(2),s[-3:].round(3))
```

<details><summary>Sandbox output of code run 64 (1,424 characters)</summary>

```
block 1 S shape (192, 96)
  in 19 -> top out [ 50 119  91 145  60] [ 0.09  -0.08   0.078 -0.077  0.074] col norm 0.474
  in 88 -> top out [144 151  24 120  15] [-0.487  0.359 -0.24  -0.197  0.164] col norm 0.985
  in 41 -> top out [ 15 149 153  56  73] [ 0.296  0.232  0.206  0.167 -0.157] col norm 0.990
  out 93 <- top in [37 69 43 75 57] [-0.196  0.185  0.176  0.134 -0.132] row norm 0.610
  out 170 <- top in [92 31 93 60 22] [ 0.182 -0.171 -0.17   0.161 -0.16 ] row norm 0.867
  sv [2.73 2.47 2.29 2.23] [0.238 0.223 0.213]
block 3 S shape (384, 192)
  in 93 -> top out [101 374 266 205  98] [-0.52   0.474  0.423  0.377  0.33 ] col norm 2.233
  in 170 -> top out [ 68 172  86 205 215] [-0.337 -0.332 -0.327 -0.288 -0.27 ] col norm 1.873
  out 101 <- top in [ 93 121  26  13 179] [-0.52   0.289 -0.263  0.245  0.217] row norm 1.280
  out 381 <- top in [ 51  93 170 109  76] [-0.297 -0.229  0.228  0.221  0.218] row norm 1.251
  sv [5.05 3.54 3.48 3.32] [0.329 0.323 0.304]
block 14 S shape (768, 384)
  in 101 -> top out [732 394 373 691 247] [0.977 0.892 0.706 0.564 0.562] col norm 4.305
  in 381 -> top out [510  55  78 607 732] [-0.603 -0.369 -0.351 -0.318  0.315] col norm 3.402
  out 378 <- top in [276 190  80 252 302] [ 0.813 -0.768 -0.74  -0.737 -0.69 ] row norm 6.298
  out 732 <- top in [357 101 253   8 251] [-1.028  0.977 -0.821  0.713  0.661] row norm 3.811
  sv [7.07 6.86 6.05 5.54] [0.518 0.492 0.484]
```

</details>

### Turn 65 · model

Norm-level consistency holds for S, P, and V in block 14, so the fault is directional. I'll compute a cross-head matrix of channel-aligned direction ranks, P columns of head i against V rows of head j mapped through S. A head permutation would light up off-diagonal cells, and identical ranks everywhere would point to S or to a full direction scramble. Blocks 1 and 3 serve as references.

```python
import numpy as np
for b in [1,3,14]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    P=W[p+"attn.project.0.weight"]; S=W[p+"project.weight"]
    V=(q[2*d:]*W[p+"norm1.weight"][None,:])@S.T
    A=V/np.linalg.norm(V,axis=1,keepdims=True); B=(P/np.linalg.norm(P,axis=0,keepdims=True)).T
    C=np.abs(A@B.T)
    R=np.zeros((H,H))
    for i in range(H):
        for j in range(H):
            own=np.array([C[j*96+c,i*96+c] for c in range(96)])
            R[i,j]=np.mean([(C[j*96+c]<own[c]).mean() for c in range(96)])
    print(b); print(R.round(2))
```

<details><summary>Sandbox output of code run 65 (472 characters)</summary>

```
1
[[0.68 0.51]
 [0.52 0.83]]
3
[[0.64 0.49 0.52 0.45]
 [0.58 0.75 0.5  0.52]
 [0.57 0.52 0.79 0.52]
 [0.51 0.5  0.5  0.74]]
14
[[0.52 0.49 0.45 0.52 0.52 0.54 0.48 0.48]
 [0.52 0.55 0.5  0.45 0.48 0.5  0.48 0.53]
 [0.49 0.51 0.57 0.46 0.47 0.52 0.48 0.48]
 [0.5  0.51 0.45 0.54 0.53 0.51 0.45 0.55]
 [0.53 0.51 0.52 0.49 0.6  0.53 0.52 0.49]
 [0.53 0.55 0.52 0.51 0.55 0.65 0.49 0.48]
 [0.48 0.53 0.48 0.48 0.54 0.43 0.52 0.48]
 [0.52 0.52 0.5  0.55 0.47 0.51 0.48 0.53]]
```

</details>

### Turn 66 · model

Block 14 retains only a faint diagonal (0.52–0.65), so whatever is wrong affects all heads. To find which tensor is at fault, I'll test attn.project's output directions without going through S. Its column space should align with downstream readers: the same block's mlp.0 rows (weighted by norm2) and the next block's qkv. I'll compare against the same alignment for skip, mlp.3, and random baselines across blocks.

```python
import numpy as np
def align(Wout, Rin, g):
    # Wout: (D, n) writes into D-dim residual; Rin: (m, D) reads (after LN with weight g)
    R=Rin*g[None,:]
    # energy of reader rows projected onto column space of writer, relative to random subspace of same dim
    U,s,_=np.linalg.svd(Wout,full_matrices=False)
    k=min(64,U.shape[1]); Uk=U[:,:k]*1.0
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
    e=(np.linalg.norm(Rn@Uk,axis=1)**2).mean()
    return e/(k/Wout.shape[0])
for b in range(16):
    p=f"blocks.{b}."
    P=W[p+"attn.project.0.weight"]; M0=W[p+"mlp.0.weight"]; g2=W[p+"norm2.weight"]
    out=f"{b:2d} P->mlp0 {align(P,M0,g2):.2f}"
    if b<15 and W[f"blocks.{b+1}.attn.qkv.weight"].shape[1]==P.shape[0]:
        out+=f" | P->next qkv {align(P,W[f'blocks.{b+1}.attn.qkv.weight'],W[f'blocks.{b+1}.norm1.weight']):.2f} | mlp3->next qkv {align(W[p+'mlp.3.weight'],W[f'blocks.{b+1}.attn.qkv.weight'],W[f'blocks.{b+1}.norm1.weight']):.2f}"
    if p+"project.weight" in W:
        out+=f" | skip->mlp0 {align(W[p+'project.weight'],M0,g2):.2f}"
    rnd=np.random.default_rng(0).normal(size=P.shape)
    out+=f" | rand->mlp0 {align(rnd,M0,g2):.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 66 (1,213 characters)</summary>

```
 0 P->mlp0 1.06 | P->next qkv 1.12 | mlp3->next qkv 1.26 | rand->mlp0 0.99
 1 P->mlp0 1.26 | P->next qkv 1.27 | mlp3->next qkv 1.59 | skip->mlp0 0.97 | rand->mlp0 1.00
 2 P->mlp0 1.23 | P->next qkv 1.29 | mlp3->next qkv 1.56 | rand->mlp0 1.01
 3 P->mlp0 1.44 | P->next qkv 1.40 | mlp3->next qkv 1.92 | skip->mlp0 1.75 | rand->mlp0 0.97
 4 P->mlp0 1.55 | P->next qkv 1.54 | mlp3->next qkv 1.87 | rand->mlp0 0.97
 5 P->mlp0 1.58 | P->next qkv 1.47 | mlp3->next qkv 1.73 | rand->mlp0 0.98
 6 P->mlp0 1.57 | P->next qkv 1.47 | mlp3->next qkv 1.66 | rand->mlp0 0.98
 7 P->mlp0 1.51 | P->next qkv 1.41 | mlp3->next qkv 1.65 | rand->mlp0 0.99
 8 P->mlp0 1.48 | P->next qkv 1.27 | mlp3->next qkv 1.60 | rand->mlp0 0.97
 9 P->mlp0 1.46 | P->next qkv 1.20 | mlp3->next qkv 1.49 | rand->mlp0 0.98
10 P->mlp0 1.32 | P->next qkv 1.20 | mlp3->next qkv 1.51 | rand->mlp0 0.99
11 P->mlp0 1.30 | P->next qkv 1.24 | mlp3->next qkv 1.52 | rand->mlp0 1.00
12 P->mlp0 1.25 | P->next qkv 1.29 | mlp3->next qkv 1.63 | rand->mlp0 1.00
13 P->mlp0 1.42 | P->next qkv 1.20 | mlp3->next qkv 1.45 | rand->mlp0 1.02
14 P->mlp0 2.49 | P->next qkv 2.24 | mlp3->next qkv 2.84 | skip->mlp0 2.26 | rand->mlp0 0.99
15 P->mlp0 2.71 | rand->mlp0 0.99
```

</details>

### Turn 67 · model

Block 14's attn.project output directions align strongly with downstream readers (2.49 vs 1.0 random), so P's output side is fine. (Block 1's skip projection scores at chance against its own MLP, which I'll note but which may reflect stage 1's generally weak alignment.) Now the input side: I'll test whether block 14's Q, K, and V rows read from directions that the previous block's writers (mlp.3 and attn.project) actually use, compared with other blocks.

```python
import numpy as np
def align(Wout, Rin, g, k=64):
    R=Rin*g[None,:]
    U,s,_=np.linalg.svd(Wout,full_matrices=False); Uk=U[:,:k]
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
    return (np.linalg.norm(Rn@Uk,axis=1)**2).mean()/(k/Wout.shape[0])
for b in range(2,16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; g1=W[p+"norm1.weight"]
    prev=f"blocks.{b-1}."
    if W[prev+"mlp.3.weight"].shape[0]!=q.shape[1]: continue
    out=f"{b:2d}"
    for nm,Wout in [("prev mlp3",W[prev+"mlp.3.weight"]),("prev proj",W[prev+"attn.project.0.weight"])]:
        out+=f" | {nm}: Q {align(Wout,q[:d],g1):.2f} K {align(Wout,q[d:2*d],g1):.2f} V {align(Wout,q[2*d:],g1):.2f}"
    if p+"project.weight" in W: out+=f" S {align(W[prev+'mlp.3.weight'],W[p+'project.weight'],g1):.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 67 (1,008 characters)</summary>

```
 2 | prev mlp3: Q 1.64 K 1.55 V 1.59 | prev proj: Q 1.25 K 1.26 V 1.30
 3 | prev mlp3: Q 1.56 K 1.48 V 1.64 | prev proj: Q 1.33 K 1.24 V 1.29 S 1.50
 4 | prev mlp3: Q 1.84 K 1.87 V 2.03 | prev proj: Q 1.40 K 1.41 V 1.39
 5 | prev mlp3: Q 1.85 K 1.72 V 2.04 | prev proj: Q 1.55 K 1.53 V 1.53
 6 | prev mlp3: Q 1.73 K 1.56 V 1.89 | prev proj: Q 1.53 K 1.46 V 1.41
 7 | prev mlp3: Q 1.59 K 1.49 V 1.91 | prev proj: Q 1.52 K 1.46 V 1.43
 8 | prev mlp3: Q 1.61 K 1.48 V 1.85 | prev proj: Q 1.45 K 1.43 V 1.34
 9 | prev mlp3: Q 1.53 K 1.47 V 1.79 | prev proj: Q 1.32 K 1.28 V 1.22
10 | prev mlp3: Q 1.43 K 1.45 V 1.59 | prev proj: Q 1.24 K 1.21 V 1.13
11 | prev mlp3: Q 1.35 K 1.42 V 1.76 | prev proj: Q 1.24 K 1.19 V 1.16
12 | prev mlp3: Q 1.28 K 1.52 V 1.76 | prev proj: Q 1.35 K 1.22 V 1.13
13 | prev mlp3: Q 1.42 K 1.66 V 1.81 | prev proj: Q 1.58 K 1.14 V 1.15
14 | prev mlp3: Q 1.49 K 1.48 V 1.38 | prev proj: Q 1.69 K 0.99 V 0.93 S 1.93
15 | prev mlp3: Q 3.34 K 3.00 V 2.19 | prev proj: Q 2.68 K 2.09 V 1.95
```

</details>

### Turn 68 · model

Block 14's K and V rows align with the previous block's attention-output directions only at chance (0.99 and 0.93), while Q aligns normally (1.69). That suggests block 14's K and V sections read the residual stream through scrambled input directions. I'll compare the input-column norm profiles of block 14's Q/K/V sections with blocks 12–13 and check the outlier channels.

```python
import numpy as np
from scipy.stats import spearmanr
def secs(b):
    q=W[f"blocks.{b}.attn.qkv.weight"]; d=q.shape[0]//3
    return {n:np.linalg.norm(q[i*d:(i+1)*d],axis=0) for i,n in enumerate("QKV")}
s12,s13,s14=secs(12),secs(13),secs(14)
for n in "QKV":
    print(n,"14 vs 13 %.2f, 14 vs 12 %.2f, 13 vs 12 %.2f"%(spearmanr(s14[n],s13[n]).correlation,spearmanr(s14[n],s12[n]).correlation,spearmanr(s13[n],s12[n]).correlation),
          "| top cols 14:",np.argsort(-s14[n])[:6],"13:",np.argsort(-s13[n])[:6])
q=W["blocks.14.attn.qkv.weight"]
for i,n in enumerate("QKV"):
    M=q[i*768:(i+1)*768]
    print(n,"std %.4f"%M.std(),"col norm at 101,381:",np.linalg.norm(M[:,[101,381]],axis=0).round(2),"median",np.median(np.linalg.norm(M,axis=0)).round(2))
```

<details><summary>Sandbox output of code run 68 (526 characters)</summary>

```
Q 14 vs 13 0.22, 14 vs 12 -0.02, 13 vs 12 0.06 | top cols 14: [101 276 381 218 265  49] 13: [381 101  62 135 211 341]
K 14 vs 13 0.45, 14 vs 12 0.43, 13 vs 12 0.41 | top cols 14: [381 276 362  86 336 218] 13: [381 101 205 382  98  86]
V 14 vs 13 0.41, 14 vs 12 0.33, 13 vs 12 0.44 | top cols 14: [276 148 314 121 256 249] 13: [139  66 329 379  90  26]
Q std 0.0891 col norm at 101,381: [3.95 3.03] median 2.45
K std 0.0848 col norm at 101,381: [2.63 4.25] median 2.32
V std 0.0866 col norm at 101,381: [1.37 1.6 ] median 2.42
```

</details>

### Turn 69 · model

Block 14's K/V input-column norm profiles correlate normally with block 13's (0.41–0.45) and the outliers line up, so their columns aren't permuted. The chance-level alignment may just reflect what these heads read. I need to know whether the weak V↔P pairing via S is meaningful, so I'll calibrate the test. For blocks 1, 3, and 14 I'll compare ranks using S, a random matrix in place of S, P mapped back with Sᵀ, and pinv(S).

```python
import numpy as np
def rank_test(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T); own=np.diag(C); return (C<own[:,None]).mean(1).mean()
rng=np.random.default_rng(0)
for b in [1,3,14]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3
    P=W[p+"attn.project.0.weight"]; S=W[p+"project.weight"]; g1=W[p+"norm1.weight"]
    Vr=q[2*d:]*g1[None,:]
    r1=rank_test(Vr@S.T, P.T)
    R=rng.normal(size=S.shape); r2=rank_test(Vr@R.T,P.T)
    r3=rank_test(Vr, (S.T@P).T)
    r4=rank_test(Vr, (np.linalg.pinv(S)@P).T)
    print(b,"S %.3f rand %.3f S^T P %.3f pinv %.3f"%(r1,r2,r3,r4))
```

<details><summary>Sandbox output of code run 69 (133 characters)</summary>

```
1 S 0.757 rand 0.494 S^T P 0.779 pinv 0.667
3 S 0.730 rand 0.490 S^T P 0.739 pinv 0.727
14 S 0.560 rand 0.488 S^T P 0.561 pinv 0.600
```

</details>

### Turn 70 · model

The calibration shows the test works (a random S gives 0.49), and block 14 sits only slightly above chance at 0.56–0.60. However, S in block 14 aligns strongly with both upstream writers and downstream readers, so this may be natural for this unusual attention (pooled queries over full-resolution keys). The cleaner lead is block 1: its skip projection aligned only at chance (0.97) with its own MLP readers, while block 3's scores 1.75 and block 14's 2.26. The skip path carries the whole stream into stage 1, so downstream readers should rely on its output space. I'll test all three skip projections against readers in their own and following blocks, and against writers feeding their input.

```python
import numpy as np
def align(Wout, Rin, g, k=None):
    R=Rin*g[None,:]
    U,s,_=np.linalg.svd(Wout,full_matrices=False); k=k or max(8,U.shape[1]//3); Uk=U[:,:k]
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
    return (np.linalg.norm(Rn@Uk,axis=1)**2).mean()/(k/Wout.shape[0])
def align_in(Rin_cols, Wout, k=None):
    # how much reader (S as reader of input space: rows of S^T) lies in writer's output space
    return align(Wout, Rin_cols, np.ones(Rin_cols.shape[1]), k)
for b,nxt in [(1,[1,2,3]),(3,[3,4,5]),(14,[14,15])]:
    S=W[f"blocks.{b}.project.weight"]
    out=f"block {b} skip out-> "
    for n in nxt:
        out+=f"b{n}mlp0 {align(S,W[f'blocks.{n}.mlp.0.weight'],W[f'blocks.{n}.norm2.weight']):.2f} "
        if n>b: out+=f"b{n}qkv {align(S,W[f'blocks.{n}.attn.qkv.weight'],W[f'blocks.{n}.norm1.weight']):.2f} "
    # input side: S reads norm1(x); x written by block b-1 mlp3/proj
    g1=W[f"blocks.{b}.norm1.weight"]
    out+=f"| in<- b{b-1}mlp3 {align(W[f'blocks.{b-1}.mlp.3.weight'],S,g1):.2f} b{b-1}proj {align(W[f'blocks.{b-1}.attn.project.0.weight'],S,g1):.2f}"
    out+=f" | (attn qkv in<- b{b-1}mlp3 {align(W[f'blocks.{b-1}.mlp.3.weight'],W[f'blocks.{b}.attn.qkv.weight'],g1):.2f})"
    print(out)
# compare same metric for writers mlp3 of block b into readers
for b in [1,3,14]:
    print(b,"mlp3->own? next block qkv:", end=" ")
    print("%.2f"%align(W[f'blocks.{b}.mlp.3.weight'],W[f'blocks.{b+1}.attn.qkv.weight'],W[f'blocks.{b+1}.norm1.weight']),
          "attnP->next qkv %.2f"%align(W[f'blocks.{b}.attn.project.0.weight'],W[f'blocks.{b+1}.attn.qkv.weight'],W[f'blocks.{b+1}.norm1.weight']))
```

<details><summary>Sandbox output of code run 70 (555 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 16, in <module>
    out+=f"b{n}mlp0 {align(S,W[f'blocks.{n}.mlp.0.weight'],W[f'blocks.{n}.norm2.weight']):.2f} "
                     ~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 8, in align
    return (np.linalg.norm(Rn@Uk,axis=1)**2).mean()/(k/Wout.shape[0])
                           ~~^~~
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 192 is different from 384)
```

</details>

### Turn 71 · model

The block list included a reader of the wrong dimension (block 3's MLP reads 384, while block 1's skip outputs 192). I'll guard the dimensions and rerun.

```python
import numpy as np
def align(Wout, Rin, g, k=None):
    if Rin.shape[1]!=Wout.shape[0]: return np.nan
    R=Rin*g[None,:]
    U,s,_=np.linalg.svd(Wout,full_matrices=False); k=k or max(8,U.shape[1]//3); Uk=U[:,:k]
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
    return (np.linalg.norm(Rn@Uk,axis=1)**2).mean()/(k/Wout.shape[0])
for b,nxt in [(1,[1,2,3]),(3,[3,4,5]),(14,[14,15])]:
    S=W[f"blocks.{b}.project.weight"]
    out=f"block {b} skip out-> "
    for n in nxt:
        out+=f"b{n}mlp0 {align(S,W[f'blocks.{n}.mlp.0.weight'],W[f'blocks.{n}.norm2.weight']):.2f} "
        if n>b: out+=f"b{n}qkv {align(S,W[f'blocks.{n}.attn.qkv.weight'],W[f'blocks.{n}.norm1.weight']):.2f} "
    g1=W[f"blocks.{b}.norm1.weight"]
    out+=f"| in<- b{b-1}mlp3 {align(W[f'blocks.{b-1}.mlp.3.weight'],S,g1):.2f} b{b-1}proj {align(W[f'blocks.{b-1}.attn.project.0.weight'],S,g1):.2f}"
    out+=f" | (attn qkv in<- b{b-1}mlp3 {align(W[f'blocks.{b-1}.mlp.3.weight'],W[f'blocks.{b}.attn.qkv.weight'],g1):.2f})"
    print(out)
for b in [1,2,3,4]:
    print(b,"mlp3->next qkv %.2f attnP->next qkv %.2f attnP->own mlp0 %.2f mlp3 own->next mlp0 %.2f"%(
        align(W[f'blocks.{b}.mlp.3.weight'],W[f'blocks.{b+1}.attn.qkv.weight'],W[f'blocks.{b+1}.norm1.weight']),
        align(W[f'blocks.{b}.attn.project.0.weight'],W[f'blocks.{b+1}.attn.qkv.weight'],W[f'blocks.{b+1}.norm1.weight']),
        align(W[f'blocks.{b}.attn.project.0.weight'],W[f'blocks.{b}.mlp.0.weight'],W[f'blocks.{b}.norm2.weight']),
        align(W[f'blocks.{b}.mlp.3.weight'],W[f'blocks.{b+1}.mlp.0.weight'],W[f'blocks.{b+1}.norm2.weight'])))
```

<details><summary>Sandbox output of code run 71 (752 characters)</summary>

```
block 1 skip out-> b1mlp0 1.06 b2mlp0 0.85 b2qkv 0.76 b3mlp0 nan b3qkv 0.85 | in<- b0mlp3 1.73 b0proj 1.21 | (attn qkv in<- b0mlp3 1.74)
block 3 skip out-> b3mlp0 1.75 b4mlp0 1.50 b4qkv 1.55 b5mlp0 1.31 b5qkv 1.36 | in<- b2mlp3 1.50 b2proj 1.29 | (attn qkv in<- b2mlp3 1.56)
block 14 skip out-> b14mlp0 1.94 b15mlp0 1.98 b15qkv 2.06 | in<- b13mlp3 1.55 b13proj 1.59 | (attn qkv in<- b13mlp3 1.31)
1 mlp3->next qkv 1.59 attnP->next qkv 1.27 attnP->own mlp0 1.26 mlp3 own->next mlp0 1.11
2 mlp3->next qkv 1.56 attnP->next qkv 1.29 attnP->own mlp0 1.23 mlp3 own->next mlp0 nan
3 mlp3->next qkv 1.57 attnP->next qkv 1.32 attnP->own mlp0 1.36 mlp3 own->next mlp0 1.43
4 mlp3->next qkv 1.51 attnP->next qkv 1.36 attnP->own mlp0 1.38 mlp3 own->next mlp0 1.47
```

</details>

### Turn 72 · model

Block 1's skip projection is anomalous. Its output directions align at or below chance with every downstream reader (1.06, 0.85, 0.76, 0.85), while its input side aligns normally with block 0's writers (1.73). Block 3's skip scores 1.3–1.75 and block 14's about 2. A permutation of the output rows of blocks.1.project.weight would produce exactly this, since row permutation leaves input-side alignment unchanged. One fact doesn't fit yet: the V↔P test through S was decent in block 1 (0.76). I'll examine S1's row structure directly: correlation of its row norms with stage-1 residual features, and where the outlier channels 93/170 land.

```python
import numpy as np
from scipy.stats import spearmanr
S=W["blocks.1.project.weight"]; Sb=W["blocks.1.project.bias"]
feats={"b1n2w":np.abs(W["blocks.1.norm2.weight"]),"b1mlp0_in":np.linalg.norm(W["blocks.1.mlp.0.weight"],axis=0),
       "b1mlp3_out":np.linalg.norm(W["blocks.1.mlp.3.weight"],axis=1),"b1P_out":np.linalg.norm(W["blocks.1.attn.project.0.weight"],axis=1),
       "b2n1w":np.abs(W["blocks.2.norm1.weight"]),"b2qkv_in":np.linalg.norm(W["blocks.2.attn.qkv.weight"],axis=0),
       "b2n2w":np.abs(W["blocks.2.norm2.weight"]),"b1mlp3_b":np.abs(W["blocks.1.mlp.3.bias"]),"b1P_b":np.abs(W["blocks.1.attn.project.0.bias"]),"b1skip_b":np.abs(Sb)}
rn=np.linalg.norm(S,axis=1)
for k,v in feats.items(): print(f"S1 rownorm vs {k}: {spearmanr(rn,v).correlation:+.2f}   | skip_b vs {k}: {spearmanr(np.abs(Sb),v).correlation:+.2f}")
print("S1 rows 93,170 norm",rn[[93,170]].round(3),"median",np.median(rn).round(3))
S3=W["blocks.3.project.weight"]; rn3=np.linalg.norm(S3,axis=1)
print("S3 rownorm vs b3n2w %.2f, vs b4n1w %.2f, vs b3P_out %.2f"%(spearmanr(rn3,np.abs(W['blocks.3.norm2.weight'])).correlation,spearmanr(rn3,np.abs(W['blocks.4.norm1.weight'])).correlation,spearmanr(rn3,np.linalg.norm(W['blocks.3.attn.project.0.weight'],axis=1)).correlation))
S14=W["blocks.14.project.weight"]; rn14=np.linalg.norm(S14,axis=1)
print("S14 rownorm vs b14n2w %.2f, vs b15n1w %.2f, vs b14P_out %.2f"%(spearmanr(rn14,np.abs(W['blocks.14.norm2.weight'])).correlation,spearmanr(rn14,np.abs(W['blocks.15.norm1.weight'])).correlation,spearmanr(rn14,np.linalg.norm(W['blocks.14.attn.project.0.weight'],axis=1)).correlation))
```

<details><summary>Sandbox output of code run 72 (751 characters)</summary>

```
S1 rownorm vs b1n2w: -0.41   | skip_b vs b1n2w: -0.06
S1 rownorm vs b1mlp0_in: -0.24   | skip_b vs b1mlp0_in: +0.20
S1 rownorm vs b1mlp3_out: -0.34   | skip_b vs b1mlp3_out: +0.02
S1 rownorm vs b1P_out: -0.79   | skip_b vs b1P_out: +0.22
S1 rownorm vs b2n1w: -0.60   | skip_b vs b2n1w: +0.03
S1 rownorm vs b2qkv_in: -0.49   | skip_b vs b2qkv_in: +0.06
S1 rownorm vs b2n2w: -0.60   | skip_b vs b2n2w: +0.14
S1 rownorm vs b1mlp3_b: -0.08   | skip_b vs b1mlp3_b: +0.16
S1 rownorm vs b1P_b: -0.21   | skip_b vs b1P_b: -0.07
S1 rownorm vs b1skip_b: -0.18   | skip_b vs b1skip_b: +1.00
S1 rows 93,170 norm [0.61  0.867] median 0.817
S3 rownorm vs b3n2w -0.44, vs b4n1w -0.44, vs b3P_out -0.31
S14 rownorm vs b14n2w -0.54, vs b15n1w -0.12, vs b14P_out -0.35
```

</details>

### Turn 73 · model

S1's row norms correlate strongly with stage-1 residual features (−0.79 with block 1's attention output, −0.60 with block 2's norm1), so its rows are correctly indexed. The weak directional alignment comes from readers avoiding the skip's strongest channels, not from a permutation. I'll revisit block 0's spatial rel_pos periodicity to see whether the phase of its 8-periodic peaks agrees with the corner-heavy K/V kernels.

```python
import numpy as np
for k in "hw":
    n=np.linalg.norm(W[f"blocks.0.attn.rel_pos_{k}"],axis=1)
    pad=np.concatenate([n,np.full(1,np.nan)])
    print(k); print(pad.reshape(14,8).round(2))
```

<details><summary>Sandbox output of code run 73 (1,210 characters)</summary>

```
h
[[1.25 0.76 0.74 0.69 0.72 0.61 0.67 0.69]
 [1.12 0.61 0.58 0.62 0.75 0.65 0.64 0.6 ]
 [0.97 0.56 0.71 0.59 0.67 0.51 0.59 0.63]
 [0.9  0.54 0.55 0.57 0.71 0.57 0.6  0.5 ]
 [0.88 0.52 0.58 0.57 0.47 0.54 0.59 0.5 ]
 [0.71 0.61 0.5  0.66 0.55 0.76 0.64 0.7 ]
 [0.82 0.59 0.54 0.53 0.48 0.63 0.62 0.62]
 [0.59 0.59 0.51 0.53 0.52 0.47 0.48 0.59]
 [0.57 0.68 0.54 0.62 0.61 0.61 0.54 0.7 ]
 [0.64 0.62 0.59 0.67 0.68 0.74 0.69 0.74]
 [0.67 0.59 0.59 0.76 0.69 0.76 0.59 0.72]
 [0.67 0.61 0.71 0.89 0.71 0.87 0.79 0.71]
 [0.73 0.82 0.74 0.86 0.91 1.06 0.78 1.22]
 [0.25 0.24 0.21 0.25 0.25 0.28 0.28  nan]]
w
[[1.59 0.61 0.76 0.68 0.72 0.64 0.74 0.68]
 [1.14 0.63 0.57 0.65 0.56 0.64 0.54 0.6 ]
 [0.92 0.56 0.6  0.63 0.63 0.58 0.49 0.62]
 [0.98 0.47 0.58 0.58 0.66 0.57 0.54 0.46]
 [0.95 0.55 0.58 0.46 0.56 0.61 0.53 0.56]
 [0.9  0.61 0.51 0.71 0.53 0.74 0.55 0.56]
 [0.92 0.63 0.5  0.57 0.53 0.62 0.53 0.55]
 [0.53 0.54 0.54 0.56 0.53 0.51 0.55 0.47]
 [0.53 0.59 0.57 0.58 0.55 0.54 0.56 0.6 ]
 [0.73 0.69 0.6  0.65 0.6  0.73 0.51 0.7 ]
 [0.76 0.8  0.73 0.8  0.66 0.72 0.66 0.74]
 [0.9  0.78 0.56 0.82 0.71 0.74 0.63 0.73]
 [0.78 0.94 0.9  0.98 0.85 0.71 0.87 1.2 ]
 [0.26 0.25 0.27 0.25 0.22 0.24 0.25  nan]]
```

</details>

### Turn 74 · model

Block 0's spatial tables peak exactly where the query pixel coincides with a key's center pixel (index ≡ 0 mod 8). That is the natural phase, so the tables are correctly oriented and consistent with the kernels. With the structural checks exhausted, I'll scan for localized damage: rows or columns that are exactly zero, constant, or duplicated, and individual extreme entries relative to their row.

```python
import numpy as np
for k,v in W.items():
    if v.ndim<2: 
        a=v
        if (a==0).sum()>0: print("zeros in",k,(a==0).sum())
        continue
    M=v.reshape(v.shape[0],-1)
    rn=np.linalg.norm(M,axis=1); cn=np.linalg.norm(M,axis=0)
    zr=(rn==0).sum(); zc=(cn==0).sum()
    constr=(M.std(1)<1e-9).sum()
    if zr or zc or constr: print(k,"zero rows",zr,"zero cols",zc,"const rows",constr)
    # extreme entries
    z=np.abs(M)/(M.std(1,keepdims=True)+1e-12)
    if z.max()>15: 
        i,j=np.unravel_index(z.argmax(),z.shape); print(k,"extreme entry",(i,j),M[i,j],"row std",M[i].std())
    # duplicate rows
    if M.shape[0]<=3072:
        u=np.unique(np.round(M,7),axis=0).shape[0]
        if u<M.shape[0]: print(k,"duplicate rows",M.shape[0]-u)
print("scan done")
```

<details><summary>Sandbox output of code run 74 (10 characters)</summary>

```
scan done
```

</details>

### Turn 75 · model

Nothing localized. One loose end bothers me. The "unused" rel_pos rows (index 26 in blocks 4–14, 104–110 in block 0) never receive gradient under the torchvision indexing. Yet they sit at about 2× init scale instead of decaying like block 15's zero-gradient tensors (init/1800). To resolve this, I'll check whether those rows carry learned content correlated with the adjacent used rows (meaning they were trained) or look like random init.

```python
import numpy as np
for b in [0,1,2,4,6,8,10,12,13,14]:
    for k in "hw":
        R=W[f"blocks.{b}.attn.rel_pos_{k}"]; L=R.shape[0]
        if b==0: un=list(range(104,111)); last=103
        elif b in (1,): un=[54]; last=53
        elif b==2: un=[52,53,54]; last=51
        else: un=[26]; last=25
        cu=[np.corrcoef(R[u],R[last])[0,1] for u in un]
        cadj=np.mean([np.corrcoef(R[i],R[i+1])[0,1] for i in range(last-5,last)])
        cun=[np.corrcoef(R[un[i]],R[un[i+1]])[0,1] for i in range(len(un)-1)] if len(un)>1 else []
        print(b,k,"unused rows std %.4f (used std %.4f) | corr(unused,last used) %s | adj used corr %.2f | corr among unused %s"%(R[un].std(),R[:last+1].std(),np.round(cu,2),cadj,np.round(cun,2)))
```

<details><summary>Sandbox output of code run 75 (2,629 characters)</summary>

```
0 h unused rows std 0.0257 (used std 0.0697) | corr(unused,last used) [ 0.01 -0.12  0.03 -0.22 -0.17 -0.01 -0.05] | adj used corr -0.04 | corr among unused [ 0.02  0.04 -0.   -0.02  0.01  0.09]
0 w unused rows std 0.0252 (used std 0.0702) | corr(unused,last used) [-0.01 -0.13 -0.05 -0.01 -0.07  0.08 -0.04] | adj used corr -0.07 | corr among unused [-0.21 -0.06 -0.1   0.09 -0.17  0.12]
1 h unused rows std 0.0320 (used std 0.0848) | corr(unused,last used) [-0.06] | adj used corr 0.26 | corr among unused []
1 w unused rows std 0.0286 (used std 0.0761) | corr(unused,last used) [-0.13] | adj used corr 0.11 | corr among unused []
2 h unused rows std 0.0366 (used std 0.0967) | corr(unused,last used) [ 0.15  0.12 -0.03] | adj used corr 0.29 | corr among unused [-0.12  0.04]
2 w unused rows std 0.0333 (used std 0.0894) | corr(unused,last used) [-0.03  0.   -0.04] | adj used corr 0.23 | corr among unused [-0.01 -0.01]
4 h unused rows std 0.0443 (used std 0.1200) | corr(unused,last used) [-0.01] | adj used corr 0.51 | corr among unused []
4 w unused rows std 0.0424 (used std 0.1158) | corr(unused,last used) [-0.06] | adj used corr 0.47 | corr among unused []
6 h unused rows std 0.0708 (used std 0.1555) | corr(unused,last used) [-0.12] | adj used corr 0.61 | corr among unused []
6 w unused rows std 0.0563 (used std 0.1538) | corr(unused,last used) [0.01] | adj used corr 0.49 | corr among unused []
8 h unused rows std 0.0574 (used std 0.1499) | corr(unused,last used) [0.09] | adj used corr 0.73 | corr among unused []
8 w unused rows std 0.0541 (used std 0.1456) | corr(unused,last used) [0.07] | adj used corr 0.59 | corr among unused []
10 h unused rows std 0.0517 (used std 0.1441) | corr(unused,last used) [0.21] | adj used corr 0.58 | corr among unused []
10 w unused rows std 0.0453 (used std 0.1312) | corr(unused,last used) [0.04] | adj used corr 0.63 | corr among unused []
12 h unused rows std 0.0383 (used std 0.1016) | corr(unused,last used) [-0.2] | adj used corr 0.29 | corr among unused []
12 w unused rows std 0.0348 (used std 0.0971) | corr(unused,last used) [0.03] | adj used corr 0.33 | corr among unused []
13 h unused rows std 0.0369 (used std 0.0974) | corr(unused,last used) [-0.05] | adj used corr 0.16 | corr among unused []
13 w unused rows std 0.0365 (used std 0.0949) | corr(unused,last used) [-0.07] | adj used corr 0.23 | corr among unused []
14 h unused rows std 0.0376 (used std 0.1080) | corr(unused,last used) [0.15] | adj used corr 0.52 | corr among unused []
14 w unused rows std 0.0426 (used std 0.1066) | corr(unused,last used) [0.16] | adj used corr 0.52 | corr among unused []
```

</details>

### Turn 76 · model

The unused rows are random (uncorrelated with neighbours) at a constant ~0.37 of the used-row scale. That fits rows used occasionally under a different training resolution (e.g. multigrid Kinetics pretraining), and it is functionally irrelevant here anyway.

A new candidate: blocks.0.norm2 and blocks.1.norm1 have the same shape (96), and block 1's norm1 is flagged as an outlier (weight std 0.586, bias std 0.917). A swap between two same-shaped LayerNorms is a classic bug. I'll test both assignments: each norm against its consumers' input columns (block 0's mlp.0; block 1's qkv and skip) and with the W·β-vs-bias coupling. I'll also check other same-shape norm pairs.

```python
import numpy as np
from scipy.stats import spearmanr
A_w,A_b=W["blocks.0.norm2.weight"],W["blocks.0.norm2.bias"]
B_w,B_b=W["blocks.1.norm1.weight"],W["blocks.1.norm1.bias"]
M0=W["blocks.0.mlp.0.weight"]; M0b=W["blocks.0.mlp.0.bias"]
Q1=W["blocks.1.attn.qkv.weight"]; Q1b=W["blocks.1.attn.qkv.bias"]; S1=W["blocks.1.project.weight"]; S1b=W["blocks.1.project.bias"]
def stats(gw,gb,label):
    r=[]
    r.append(spearmanr(np.abs(gw),np.linalg.norm(M0,axis=0)).correlation)
    r.append(np.corrcoef(M0@gb,M0b)[0,1])
    r.append(spearmanr(np.abs(gw),np.linalg.norm(Q1,axis=0)).correlation)
    r.append(np.corrcoef(Q1@gb,Q1b)[0,1])
    r.append(spearmanr(np.abs(gw),np.linalg.norm(S1,axis=0)).correlation)
    r.append(np.corrcoef(S1@gb,S1b)[0,1])
    print(label,"| vs mlp0 cols %.2f, mlp0 Wb-b %.2f | vs qkv1 cols %.2f, qkv1 Wb-b %.2f | vs S1 cols %.2f, S1 Wb-b %.2f"%tuple(r))
stats(A_w,A_b,"blocks.0.norm2")
stats(B_w,B_b,"blocks.1.norm1")
# same for other 96/192/384-dim swap candidates: blocks.2.norm2 vs blocks.3.norm1 (192), blocks.13.norm2 vs blocks.14.norm1 (384)
for (na,ma,nb,mb) in [("blocks.2.norm2","blocks.2.mlp.0","blocks.3.norm1","blocks.3.attn.qkv"),("blocks.13.norm2","blocks.13.mlp.0","blocks.14.norm1","blocks.14.attn.qkv")]:
    for n in (na,nb):
        g=W[n+".weight"]
        print(n,"vs",ma,"cols %.2f"%spearmanr(np.abs(g),np.linalg.norm(W[ma+".weight"],axis=0)).correlation,"| vs",mb,"cols %.2f"%spearmanr(np.abs(g),np.linalg.norm(W[mb+".weight"],axis=0)).correlation)
```

<details><summary>Sandbox output of code run 76 (563 characters)</summary>

```
blocks.0.norm2 | vs mlp0 cols -0.15, mlp0 Wb-b -0.08 | vs qkv1 cols -0.29, qkv1 Wb-b 0.07 | vs S1 cols -0.08, S1 Wb-b -0.16
blocks.1.norm1 | vs mlp0 cols -0.18, mlp0 Wb-b -0.04 | vs qkv1 cols -0.33, qkv1 Wb-b -0.00 | vs S1 cols -0.08, S1 Wb-b -0.28
blocks.2.norm2 vs blocks.2.mlp.0 cols 0.13 | vs blocks.3.attn.qkv cols 0.39
blocks.3.norm1 vs blocks.2.mlp.0 cols 0.07 | vs blocks.3.attn.qkv cols -0.18
blocks.13.norm2 vs blocks.13.mlp.0 cols -0.15 | vs blocks.14.attn.qkv cols -0.02
blocks.14.norm1 vs blocks.13.mlp.0 cols 0.08 | vs blocks.14.attn.qkv cols -0.17
```

</details>

### Turn 77 · model

The consumer-column tests are too weak to settle a swap, though blocks.2.norm2 vs block 3's qkv (0.39) is curious. A better discriminator: LayerNorms that read the same residual stream in sequence have strongly correlated weights, since adjacent n1w correlate about 0.7. I'll lay out every stream-reading LN in execution order, stage by stage, and print signed correlation matrices for weights and biases. A swap would break the banded structure.

```python
import numpy as np
seq={0:["blocks.0.norm1","blocks.0.norm2","blocks.1.norm1"],
     1:["blocks.1.norm2","blocks.2.norm1","blocks.2.norm2","blocks.3.norm1"],
     2:[f"blocks.{b}.norm{i}" for b in range(3,14) for i in (1,2)][1:]+["blocks.14.norm1"],
     3:["blocks.14.norm2","blocks.15.norm1","blocks.15.norm2","norm"]}
for st,names in seq.items():
    for part in ["weight","bias"]:
        M=np.array([W[n+"."+part] for n in names])
        C=np.corrcoef(M)
        print("stage",st,part); print("   "+" ".join(f"{n.replace('blocks.','b').replace('.norm','n'):>6}" for n in names))
        for i,n in enumerate(names): print(f"{n.replace('blocks.','b').replace('.norm','n'):>6} "+" ".join(f"{C[i,j]:6.2f}" for j in range(len(names))))
```

<details><summary>Sandbox output of code run 77 (8,410 characters)</summary>

```
stage 0 weight
     b0n1   b0n2   b1n1
  b0n1   1.00   0.43   0.67
  b0n2   0.43   1.00   0.64
  b1n1   0.67   0.64   1.00
stage 0 bias
     b0n1   b0n2   b1n1
  b0n1   1.00   0.59   0.49
  b0n2   0.59   1.00   0.57
  b1n1   0.49   0.57   1.00
stage 1 weight
     b1n2   b2n1   b2n2   b3n1
  b1n2   1.00   0.50   0.33  -0.13
  b2n1   0.50   1.00   0.60   0.32
  b2n2   0.33   0.60   1.00   0.19
  b3n1  -0.13   0.32   0.19   1.00
stage 1 bias
     b1n2   b2n1   b2n2   b3n1
  b1n2   1.00   0.78   0.64   0.63
  b2n1   0.78   1.00   0.71   0.71
  b2n2   0.64   0.71   1.00   0.78
  b3n1   0.63   0.71   0.78   1.00
stage 2 weight
     b3n2   b4n1   b4n2   b5n1   b5n2   b6n1   b6n2   b7n1   b7n2   b8n1   b8n2   b9n1   b9n2  b10n1  b10n2  b11n1  b11n2  b12n1  b12n2  b13n1  b13n2  b14n1
  b3n2   1.00   0.48   0.65   0.28   0.51   0.27   0.40   0.19   0.28   0.12   0.18   0.12   0.20   0.19   0.16   0.17   0.15   0.27   0.10   0.26   0.17   0.06
  b4n1   0.48   1.00   0.50   0.68   0.34   0.64   0.23   0.53   0.16   0.47   0.02   0.43  -0.01   0.40  -0.08   0.36  -0.09   0.36  -0.10   0.33  -0.07   0.08
  b4n2   0.65   0.50   1.00   0.33   0.74   0.23   0.63   0.12   0.53   0.05   0.41   0.07   0.35   0.09   0.31   0.10   0.27   0.18   0.26   0.16   0.28   0.01
  b5n1   0.28   0.68   0.33   1.00   0.29   0.72   0.25   0.67   0.22   0.62   0.05   0.54  -0.03   0.51  -0.09   0.44  -0.11   0.38  -0.15   0.38  -0.09   0.16
  b5n2   0.51   0.34   0.74   0.29   1.00   0.17   0.78   0.04   0.70   0.00   0.59   0.00   0.53  -0.00   0.47  -0.03   0.44   0.08   0.40   0.08   0.39  -0.05
  b6n1   0.27   0.64   0.23   0.72   0.17   1.00   0.10   0.80   0.13   0.75  -0.07   0.71  -0.09   0.61  -0.15   0.59  -0.11   0.46  -0.13   0.41  -0.09   0.28
  b6n2   0.40   0.23   0.63   0.25   0.78   0.10   1.00   0.00   0.79  -0.04   0.69  -0.05   0.62  -0.05   0.57  -0.10   0.51  -0.01   0.47  -0.00   0.46  -0.14
  b7n1   0.19   0.53   0.12   0.67   0.04   0.80   0.00   1.00   0.03   0.82  -0.17   0.77  -0.22   0.68  -0.27   0.65  -0.24   0.47  -0.27   0.45  -0.23   0.31
  b7n2   0.28   0.16   0.53   0.22   0.70   0.13   0.79   0.03   1.00   0.01   0.78  -0.05   0.72  -0.09   0.66  -0.14   0.61  -0.12   0.54  -0.11   0.46  -0.21
  b8n1   0.12   0.47   0.05   0.62   0.00   0.75  -0.04   0.82   0.01   1.00  -0.20   0.80  -0.20   0.71  -0.26   0.67  -0.22   0.49  -0.24   0.49  -0.21   0.37
  b8n2   0.18   0.02   0.41   0.05   0.59  -0.07   0.69  -0.17   0.78  -0.20   1.00  -0.23   0.80  -0.24   0.78  -0.31   0.72  -0.26   0.64  -0.26   0.56  -0.30
  b9n1   0.12   0.43   0.07   0.54   0.00   0.71  -0.05   0.77  -0.05   0.80  -0.23   1.00  -0.21   0.75  -0.27   0.73  -0.23   0.61  -0.23   0.59  -0.18   0.47
  b9n2   0.20  -0.01   0.35  -0.03   0.53  -0.09   0.62  -0.22   0.72  -0.20   0.80  -0.21   1.00  -0.23   0.82  -0.29   0.78  -0.22   0.70  -0.23   0.62  -0.24
 b10n1   0.19   0.40   0.09   0.51  -0.00   0.61  -0.05   0.68  -0.09   0.71  -0.24   0.75  -0.23   1.00  -0.24   0.78  -0.22   0.67  -0.20   0.68  -0.12   0.55
 b10n2   0.16  -0.08   0.31  -0.09   0.47  -0.15   0.57  -0.27   0.66  -0.26   0.78  -0.27   0.82  -0.24   1.00  -0.30   0.80  -0.23   0.75  -0.27   0.67  -0.26
 b11n1   0.17   0.36   0.10   0.44  -0.03   0.59  -0.10   0.65  -0.14   0.67  -0.31   0.73  -0.29   0.78  -0.30   1.00  -0.26   0.74  -0.26   0.72  -0.17   0.63
 b11n2   0.15  -0.09   0.27  -0.11   0.44  -0.11   0.51  -0.24   0.61  -0.22   0.72  -0.23   0.78  -0.22   0.80  -0.26   1.00  -0.19   0.79  -0.25   0.72  -0.17
 b12n1   0.27   0.36   0.18   0.38   0.08   0.46  -0.01   0.47  -0.12   0.49  -0.26   0.61  -0.22   0.67  -0.23   0.74  -0.19   1.00  -0.16   0.76  -0.03   0.64
 b12n2   0.10  -0.10   0.26  -0.15   0.40  -0.13   0.47  -0.27   0.54  -0.24   0.64  -0.23   0.70  -0.20   0.75  -0.26   0.79  -0.16   1.00  -0.24   0.76  -0.12
 b13n1   0.26   0.33   0.16   0.38   0.08   0.41  -0.00   0.45  -0.11   0.49  -0.26   0.59  -0.23   0.68  -0.27   0.72  -0.25   0.76  -0.24   1.00  -0.10   0.66
 b13n2   0.17  -0.07   0.28  -0.09   0.39  -0.09   0.46  -0.23   0.46  -0.21   0.56  -0.18   0.62  -0.12   0.67  -0.17   0.72  -0.03   0.76  -0.10   1.00  -0.01
 b14n1   0.06   0.08   0.01   0.16  -0.05   0.28  -0.14   0.31  -0.21   0.37  -0.30   0.47  -0.24   0.55  -0.26   0.63  -0.17   0.64  -0.12   0.66  -0.01   1.00
stage 2 bias
     b3n2   b4n1   b4n2   b5n1   b5n2   b6n1   b6n2   b7n1   b7n2   b8n1   b8n2   b9n1   b9n2  b10n1  b10n2  b11n1  b11n2  b12n1  b12n2  b13n1  b13n2  b14n1
  b3n2   1.00   0.55   0.62   0.43   0.48   0.38   0.46   0.32   0.33   0.31   0.25   0.30   0.23   0.23   0.24   0.24   0.21   0.30   0.16   0.31   0.18   0.28
  b4n1   0.55   1.00   0.33   0.75   0.23   0.68   0.25   0.56   0.17   0.56   0.08   0.49   0.05   0.36   0.04   0.38  -0.04   0.32  -0.02   0.37   0.07   0.38
  b4n2   0.62   0.33   1.00   0.35   0.76   0.32   0.70   0.30   0.61   0.23   0.52   0.19   0.49   0.19   0.48   0.15   0.41   0.21   0.39   0.26   0.39   0.21
  b5n1   0.43   0.75   0.35   1.00   0.28   0.82   0.32   0.70   0.23   0.68   0.18   0.58   0.12   0.48   0.09   0.44   0.02   0.39   0.08   0.43   0.19   0.42
  b5n2   0.48   0.23   0.76   0.28   1.00   0.26   0.80   0.32   0.73   0.23   0.64   0.19   0.60   0.19   0.59   0.16   0.52   0.21   0.47   0.23   0.43   0.19
  b6n1   0.38   0.68   0.32   0.82   0.26   1.00   0.31   0.77   0.26   0.73   0.20   0.63   0.16   0.49   0.13   0.50   0.06   0.42   0.12   0.48   0.23   0.45
  b6n2   0.46   0.25   0.70   0.32   0.80   0.31   1.00   0.39   0.79   0.30   0.73   0.28   0.67   0.22   0.63   0.18   0.58   0.21   0.54   0.23   0.50   0.18
  b7n1   0.32   0.56   0.30   0.70   0.32   0.77   0.39   1.00   0.33   0.78   0.26   0.69   0.24   0.60   0.18   0.57   0.12   0.49   0.18   0.51   0.26   0.49
  b7n2   0.33   0.17   0.61   0.23   0.73   0.26   0.79   0.33   1.00   0.27   0.80   0.23   0.74   0.17   0.71   0.16   0.66   0.16   0.59   0.24   0.57   0.17
  b8n1   0.31   0.56   0.23   0.68   0.23   0.73   0.30   0.78   0.27   1.00   0.25   0.80   0.24   0.72   0.17   0.70   0.14   0.62   0.20   0.61   0.26   0.61
  b8n2   0.25   0.08   0.52   0.18   0.64   0.20   0.73   0.26   0.80   0.25   1.00   0.25   0.78   0.22   0.78   0.18   0.69   0.18   0.63   0.24   0.60   0.17
  b9n1   0.30   0.49   0.19   0.58   0.19   0.63   0.28   0.69   0.23   0.80   0.25   1.00   0.25   0.79   0.24   0.81   0.17   0.72   0.28   0.70   0.34   0.72
  b9n2   0.23   0.05   0.49   0.12   0.60   0.16   0.67   0.24   0.74   0.24   0.78   0.25   1.00   0.26   0.78   0.17   0.72   0.20   0.63   0.19   0.59   0.14
 b10n1   0.23   0.36   0.19   0.48   0.19   0.49   0.22   0.60   0.17   0.72   0.22   0.79   0.26   1.00   0.23   0.80   0.20   0.76   0.30   0.67   0.32   0.67
 b10n2   0.24   0.04   0.48   0.09   0.59   0.13   0.63   0.18   0.71   0.17   0.78   0.24   0.78   0.23   1.00   0.20   0.80   0.25   0.74   0.27   0.69   0.20
 b11n1   0.24   0.38   0.15   0.44   0.16   0.50   0.18   0.57   0.16   0.70   0.18   0.81   0.17   0.80   0.20   1.00   0.16   0.82   0.28   0.78   0.35   0.79
 b11n2   0.21  -0.04   0.41   0.02   0.52   0.06   0.58   0.12   0.66   0.14   0.69   0.17   0.72   0.20   0.80   0.16   1.00   0.24   0.79   0.24   0.72   0.17
 b12n1   0.30   0.32   0.21   0.39   0.21   0.42   0.21   0.49   0.16   0.62   0.18   0.72   0.20   0.76   0.25   0.82   0.24   1.00   0.37   0.80   0.45   0.80
 b12n2   0.16  -0.02   0.39   0.08   0.47   0.12   0.54   0.18   0.59   0.20   0.63   0.28   0.63   0.30   0.74   0.28   0.79   0.37   1.00   0.34   0.82   0.27
 b13n1   0.31   0.37   0.26   0.43   0.23   0.48   0.23   0.51   0.24   0.61   0.24   0.70   0.19   0.67   0.27   0.78   0.24   0.80   0.34   1.00   0.43   0.83
 b13n2   0.18   0.07   0.39   0.19   0.43   0.23   0.50   0.26   0.57   0.26   0.60   0.34   0.59   0.32   0.69   0.35   0.72   0.45   0.82   0.43   1.00   0.37
 b14n1   0.28   0.38   0.21   0.42   0.19   0.45   0.18   0.49   0.17   0.61   0.17   0.72   0.14   0.67   0.20   0.79   0.17   0.80   0.27   0.83   0.37   1.00
stage 3 weight
    b14n2  b15n1  b15n2   norm
 b14n2   1.00   0.33   0.75   0.50
 b15n1   0.33   1.00   0.30   0.42
 b15n2   0.75   0.30   1.00   0.50
  norm   0.50   0.42   0.50   1.00
stage 3 bias
    b14n2  b15n1  b15n2   norm
 b14n2   1.00   0.22   0.55   0.14
 b15n1   0.22   1.00   0.34   0.62
 b15n2   0.55   0.34   1.00   0.15
  norm   0.14   0.62   0.15   1.00
```

</details>

### Turn 78 · model

The LayerNorm sequences show a very clean, banded two-family structure (norm1s together, norm2s together) in every stage, so no LN is swapped or permuted. One family not yet cross-checked between blocks is the pool norm_act parameters. Since all pool norms share shape (96,), a cross-block swap is possible. I'll cross-match each block's pool norms against every block's per-channel features: gv vs project-column and V-row norms, gk vs K-row and K-kernel norms, gq vs Q-kernel norm.

```python
import numpy as np
from scipy.stats import spearmanr
feat={}
for b in range(16):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    feat[b]={"pn":np.linalg.norm(W[p+"project.0.weight"].reshape(-1,H,96),axis=0).mean(0),
             "vn":np.linalg.norm(q[2*d:].reshape(H,96,-1),axis=2).mean(0),
             "kn":np.linalg.norm(q[d:2*d].reshape(H,96,-1),axis=2).mean(0),
             "qn":np.linalg.norm(q[:d].reshape(H,96,-1),axis=2).mean(0),
             "Kv":np.linalg.norm(W[p+"pool_v.pool.weight"].reshape(96,27),axis=1),
             "Kk":np.linalg.norm(W[p+"pool_k.pool.weight"].reshape(96,27),axis=1),
             "Kq":np.linalg.norm(W[p+"pool_q.pool.weight"].reshape(96,27),axis=1)}
for nm,fk in [("pool_v.norm_act.0.weight",["pn","vn","Kv"]),("pool_k.norm_act.0.weight",["kn","Kk"]),("pool_q.norm_act.0.weight",["Kq","qn"])]:
    print(nm)
    for a in range(16):
        g=np.abs(W[f"blocks.{a}.attn.{nm}"])
        sc=np.array([[spearmanr(g,feat[b][f]).correlation for f in fk] for b in range(16)])
        tot=np.abs(sc).sum(1)
        best=np.argsort(-tot)[:3]
        print(f"  {a:2d} own {np.round(sc[a],2)} best blocks {best} {np.round(tot[best],2)}")
```

<details><summary>Sandbox output of code run 78 (3,139 characters)</summary>

```
pool_v.norm_act.0.weight
   0 own [-0.12 -0.38 -0.34] best blocks [0 4 1] [0.84 0.46 0.41]
   1 own [-0.16 -0.55 -0.29] best blocks [ 1 15 13] [1.   0.42 0.34]
   2 own [-0.19 -0.03  0.12] best blocks [5 2 9] [0.35 0.34 0.34]
   3 own [-0.22 -0.53 -0.63] best blocks [ 3 12  5] [1.39 0.55 0.43]
   4 own [-0.43 -0.47 -0.1 ] best blocks [ 4 13  7] [1.   0.57 0.53]
   5 own [-0.36 -0.07 -0.37] best blocks [5 7 0] [0.8  0.43 0.3 ]
   6 own [-0.39 -0.11 -0.26] best blocks [13  6 15] [0.8  0.76 0.47]
   7 own [-0.35 -0.18 -0.3 ] best blocks [ 7 15  9] [0.82 0.59 0.42]
   8 own [-0.08 -0.37 -0.31] best blocks [8 4 1] [0.76 0.43 0.41]
   9 own [-0.24 -0.14 -0.36] best blocks [9 2 4] [0.73 0.44 0.39]
  10 own [-0.09  0.13 -0.  ] best blocks [9 0 7] [0.37 0.28 0.28]
  11 own [-0.18 -0.18 -0.32] best blocks [11  1 10] [0.67 0.64 0.54]
  12 own [-0.05  0.08 -0.06] best blocks [13  5  4] [0.62 0.42 0.33]
  13 own [-0.12 -0.15  0.01] best blocks [12  9 13] [0.45 0.44 0.28]
  14 own [-0.21 -0.72 -0.57] best blocks [14 10  3] [1.49 0.47 0.47]
  15 own [-0.37 -0.44 -0.53] best blocks [15  8 11] [1.34 0.56 0.54]
pool_k.norm_act.0.weight
   0 own [-0.22 -0.12] best blocks [15  0  8] [0.4  0.34 0.25]
   1 own [-0.07 -0.06] best blocks [13  7 11] [0.42 0.28 0.24]
   2 own [ 0.21 -0.04] best blocks [10 15 13] [0.28 0.27 0.27]
   3 own [-0.21 -0.18] best blocks [ 3 12  2] [0.4  0.33 0.26]
   4 own [0.44 0.16] best blocks [ 4  3 11] [0.6  0.46 0.33]
   5 own [0.38 0.19] best blocks [ 5 14  9] [0.57 0.4  0.32]
   6 own [0.25 0.26] best blocks [ 6 12  5] [0.51 0.38 0.25]
   7 own [0.15 0.  ] best blocks [2 6 8] [0.31 0.28 0.23]
   8 own [0.11 0.29] best blocks [2 8 6] [0.43 0.39 0.37]
   9 own [0.34 0.16] best blocks [ 4  9 10] [0.54 0.5  0.28]
  10 own [0.39 0.31] best blocks [10  7  4] [0.7  0.3  0.27]
  11 own [0.09 0.2 ] best blocks [11 15  3] [0.29 0.28 0.27]
  12 own [-0.02 -0.12] best blocks [ 6 15  0] [0.42 0.29 0.23]
  13 own [-0.28 -0.18] best blocks [13  7  0] [0.47 0.27 0.26]
  14 own [-0.07 -0.03] best blocks [1 5 4] [0.25 0.2  0.18]
  15 own [-0.64 -0.23] best blocks [15  2  9] [0.87 0.35 0.29]
pool_q.norm_act.0.weight
   0 own [-0.35 -0.08] best blocks [ 0 13 14] [0.42 0.26 0.25]
   1 own [-0.24 -0.02] best blocks [7 0 1] [0.3  0.27 0.26]
   2 own [-0.09 -0.05] best blocks [12 13 14] [0.41 0.4  0.34]
   3 own [-0.12 -0.48] best blocks [3 5 9] [0.6  0.33 0.27]
   4 own [-0.07 -0.07] best blocks [12  0 13] [0.27 0.23 0.17]
   5 own [ 0.04 -0.08] best blocks [ 6  3 12] [0.39 0.36 0.32]
   6 own [0.21 0.19] best blocks [1 6 3] [0.42 0.4  0.25]
   7 own [-0.04  0.13] best blocks [10 15 12] [0.33 0.31 0.21]
   8 own [0.13 0.23] best blocks [ 9  8 15] [0.37 0.36 0.36]
   9 own [-0.24  0.13] best blocks [ 9 11  6] [0.37 0.29 0.26]
  10 own [-0.28  0.14] best blocks [ 5 10  4] [0.52 0.43 0.34]
  11 own [-0.21  0.14] best blocks [ 7  9 11] [0.41 0.35 0.35]
  12 own [-0.07 -0.15] best blocks [ 5  8 10] [0.4  0.31 0.25]
  13 own [-0.52 -0.25] best blocks [13  0 14] [0.77 0.45 0.42]
  14 own [-0.6   0.04] best blocks [14 15 10] [0.64 0.39 0.38]
  15 own [ 0.07 -0.24] best blocks [14 13  3] [0.36 0.34 0.32]
```

</details>

### Turn 79 · model

A possible swap appears: block 12's pool_v gain barely matches its own block's features (sum ≈0.19) but best matches block 13's (0.62). Block 13's gain in turn best matches block 12's (0.45). I'll test the 12↔13 swap hypothesis with more evidence:
- all four gain×block feature correlations;
- the bias coupling: the pool_v norm bias is constant over tokens and passes through project, so P_b·tile(bv) should relate to project.bias of the block it belongs to;
- the same pairing test applied to neighbouring blocks as a reference.

```python
import numpy as np
from scipy.stats import spearmanr
def F(b):
    p=f"blocks.{b}.attn."
    q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    return dict(pn=np.linalg.norm(W[p+"project.0.weight"].reshape(-1,H,96),axis=0).mean(0),
                vn=np.linalg.norm(q[2*d:].reshape(H,96,-1),axis=2).mean(0),
                Kv=np.linalg.norm(W[p+"pool_v.pool.weight"].reshape(96,27),axis=1),
                Kvs=np.abs(W[p+"pool_v.pool.weight"].reshape(96,27).sum(1)),
                vb=np.abs(q[2*d:].reshape(H,96,-1).sum(2)).mean(0)*0+np.abs(W[p+"qkv.bias"][2*d:].reshape(H,96)).mean(0))
for a in [11,12,13,14]:
    for b in [11,12,13,14]:
        g=np.abs(W[f"blocks.{a}.attn.pool_v.norm_act.0.weight"]); f=F(b)
        print(f"gv{a} vs feats{b}: "+" ".join(f"{k} {spearmanr(g,v).correlation:+.2f}" for k,v in f.items()))
    print()
# bias pathway: P_b @ tile(bvn_a) vs project bias_b ; also gv/bv pairs
for b in [10,11,12,13,14]:
    p=f"blocks.{b}.attn."; P=W[p+"project.0.weight"]; H=P.shape[1]//96; pb=W[p+"project.0.bias"]
    out=f"proj bias {b}: "
    for a in [10,11,12,13,14]:
        bvn=W[f"blocks.{a}.attn.pool_v.norm_act.0.bias"]; bqn=W[f"blocks.{a}.attn.pool_q.norm_act.0.bias"]
        if P.shape[1]==96*H:
            e=P@np.tile(bvn,H); out+=f" bv{a} {np.corrcoef(e,pb)[0,1]:+.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 79 (1,362 characters)</summary>

```
gv11 vs feats11: pn -0.18 vn -0.18 Kv -0.32 Kvs -0.39 vb -0.30
gv11 vs feats12: pn -0.22 vn -0.17 Kv -0.11 Kvs +0.12 vb -0.08
gv11 vs feats13: pn +0.02 vn +0.01 Kv +0.04 Kvs -0.07 vb +0.13
gv11 vs feats14: pn -0.01 vn +0.06 Kv +0.01 Kvs +0.08 vb +0.16

gv12 vs feats11: pn -0.14 vn -0.07 Kv -0.06 Kvs -0.03 vb -0.16
gv12 vs feats12: pn -0.05 vn +0.08 Kv -0.06 Kvs -0.10 vb +0.14
gv12 vs feats13: pn -0.19 vn -0.18 Kv -0.25 Kvs +0.10 vb +0.27
gv12 vs feats14: pn -0.06 vn +0.05 Kv -0.10 Kvs -0.09 vb +0.09

gv13 vs feats11: pn -0.02 vn -0.07 Kv -0.12 Kvs +0.14 vb -0.10
gv13 vs feats12: pn +0.14 vn +0.00 Kv +0.31 Kvs +0.13 vb -0.07
gv13 vs feats13: pn -0.12 vn -0.15 Kv +0.01 Kvs -0.24 vb -0.03
gv13 vs feats14: pn +0.18 vn -0.00 Kv -0.05 Kvs -0.13 vb -0.11

gv14 vs feats11: pn +0.13 vn +0.18 Kv -0.02 Kvs -0.21 vb -0.21
gv14 vs feats12: pn -0.07 vn -0.01 Kv -0.06 Kvs -0.00 vb -0.00
gv14 vs feats13: pn -0.12 vn +0.03 Kv -0.07 Kvs +0.08 vb +0.08
gv14 vs feats14: pn -0.21 vn -0.72 Kv -0.57 Kvs +0.03 vb -0.02

proj bias 10:  bv10 +0.33 bv11 -0.25 bv12 -0.19 bv13 -0.27 bv14 -0.18
proj bias 11:  bv10 -0.19 bv11 +0.18 bv12 +0.20 bv13 +0.10 bv14 +0.18
proj bias 12:  bv10 -0.19 bv11 +0.19 bv12 -0.04 bv13 +0.29 bv14 +0.09
proj bias 13:  bv10 -0.20 bv11 +0.44 bv12 +0.45 bv13 +0.29 bv14 -0.11
proj bias 14:  bv10 -0.04 bv11 +0.00 bv12 -0.09 bv13 -0.11 bv14 +0.24
```

</details>

### Turn 80 · model

The pool_v swap evidence is weak and inconsistent (block 13's gain correlates with block 12's kernels with the wrong sign), so I don't accept it. I'll return to conv_proj. I noticed its temporal slices are nearly uncorrelated within the same output channel (t0–t2 ≈ 0.00, t0–t1 0.12). Trained video stem kernels usually have temporally coherent spatial filters. If one temporal slice had its output channels permuted, a Hungarian matching between slices would recover a non-identity permutation with high similarity. I'll test this.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
C=W["conv_proj.weight"].astype(np.float64)  # (96,3,3,7,7)
S=[C[:,:,t].reshape(96,-1) for t in range(3)]
def cosm(A,B):
    A=A-A.mean(1,keepdims=True); B=B-B.mean(1,keepdims=True)
    A/=np.linalg.norm(A,axis=1,keepdims=True); B/=np.linalg.norm(B,axis=1,keepdims=True); return A@B.T
for (i,j) in [(0,1),(1,2),(0,2)]:
    M=cosm(S[i],S[j]); r,c=linear_sum_assignment(-M)
    print(f"t{i}-t{j}: mean diag cos {np.diag(M).mean():.3f} | Hungarian mean {M[r,c].mean():.3f} identity matches {(c==np.arange(96)).sum()}/96 | max offdiag {np.max(M-np.eye(96)*9):.3f}")
# color channels within slice
for t in range(3):
    Ct=C[:,:,t]
    for a,b in [(0,1),(1,2)]:
        M=cosm(Ct[:,a].reshape(96,-1),Ct[:,b].reshape(96,-1)); r,c=linear_sum_assignment(-M)
        print(f" t{t} color {a}-{b}: diag {np.diag(M).mean():.3f} hung {M[r,c].mean():.3f} id {(c==np.arange(96)).sum()}")
```

<details><summary>Sandbox output of code run 80 (536 characters)</summary>

```
t0-t1: mean diag cos 0.195 | Hungarian mean 0.494 identity matches 18/96 | max offdiag 0.827
t1-t2: mean diag cos 0.243 | Hungarian mean 0.490 identity matches 18/96 | max offdiag 0.917
t0-t2: mean diag cos 0.097 | Hungarian mean 0.416 identity matches 9/96 | max offdiag 0.864
 t0 color 0-1: diag 0.825 hung 0.825 id 96
 t0 color 1-2: diag 0.836 hung 0.839 id 93
 t1 color 0-1: diag 0.759 hung 0.797 id 80
 t1 color 1-2: diag 0.838 hung 0.860 id 88
 t2 color 0-1: diag 0.588 hung 0.708 id 52
 t2 color 1-2: diag 0.740 hung 0.784 id 80
```

</details>

### Turn 81 · model

This is the first clean signal in conv_proj. Within slice t0, R/G/B kernels of the same output channel are highly similar (cos ≈0.83) and the matching is the identity (96/96). In slice t2, however, colour 0 vs colour 1 has diagonal cos 0.59, and only 52 of 96 channels match themselves; the rest match other output channels better. Slice t1 is partially affected (80/96). I'll characterize the t2 mismatch: the permutation's cycle structure, how much better the matched pairs are, and the colour 0–2 comparison.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
C=W["conv_proj.weight"].astype(np.float64)
def cosm(A,B):
    A=A-A.mean(1,keepdims=True); B=B-B.mean(1,keepdims=True)
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True); return A@B.T
for t in range(3):
    X=[C[:,k,t].reshape(96,-1) for k in range(3)]
    for a,b in [(0,1),(0,2),(1,2)]:
        M=cosm(X[a],X[b]); r,c=linear_sum_assignment(-M)
        nonid=np.where(c!=np.arange(96))[0]
        print(f"t{t} {a}-{b}: diag mean {np.diag(M).mean():.3f} median {np.median(np.diag(M)):.3f} | nonid {len(nonid)} | matched cos of nonid {M[nonid,c[nonid]].mean() if len(nonid) else 0:.3f} vs their diag {np.diag(M)[nonid].mean() if len(nonid) else 0:.3f}")
# diag distribution per slice
for t in range(3):
    M=cosm(C[:,0,t].reshape(96,-1),C[:,1,t].reshape(96,-1)); d=np.diag(M)
    print("t",t,"diag pct",np.percentile(d,[0,10,25,50,75,90,100]).round(2))
```

<details><summary>Sandbox output of code run 81 (1,033 characters)</summary>

```
t0 0-1: diag mean 0.825 median 0.856 | nonid 0 | matched cos of nonid 0.000 vs their diag 0.000
t0 0-2: diag mean 0.785 median 0.832 | nonid 2 | matched cos of nonid 0.401 vs their diag 0.118
t0 1-2: diag mean 0.836 median 0.880 | nonid 3 | matched cos of nonid 0.461 vs their diag 0.378
t1 0-1: diag mean 0.759 median 0.851 | nonid 16 | matched cos of nonid 0.557 vs their diag 0.333
t1 0-2: diag mean 0.697 median 0.763 | nonid 26 | matched cos of nonid 0.568 vs their diag 0.389
t1 1-2: diag mean 0.838 median 0.912 | nonid 8 | matched cos of nonid 0.601 vs their diag 0.333
t2 0-1: diag mean 0.588 median 0.627 | nonid 44 | matched cos of nonid 0.623 vs their diag 0.361
t2 0-2: diag mean 0.464 median 0.464 | nonid 61 | matched cos of nonid 0.627 vs their diag 0.290
t2 1-2: diag mean 0.740 median 0.843 | nonid 16 | matched cos of nonid 0.533 vs their diag 0.272
t 0 diag pct [0.14 0.68 0.79 0.86 0.9  0.93 0.98]
t 1 diag pct [-0.78  0.49  0.71  0.85  0.92  0.94  0.99]
t 2 diag pct [-0.81  0.19  0.42  0.63  0.81  0.93  0.99]
```

</details>

### Turn 82 · model

The non-identity colour matches only reach cos ≈0.6 (a clean permutation would give about 0.9). Slice t2 also contains strongly colour-opponent filters (R vs G cos down to −0.8). This is natural colour structure, not a permutation. I'll check the remaining stem-level parameters for sign errors: signed correlations of conv_proj.bias and the class token with block 0's LayerNorm and output biases.

```python
import numpy as np
cb=W["conv_proj.bias"]; ct=W["pos_encoding.class_token"]
for nm in ["blocks.0.norm1.bias","blocks.0.norm1.weight","blocks.0.norm2.bias","blocks.0.attn.project.0.bias","blocks.0.mlp.3.bias","blocks.1.norm1.bias"]:
    v=W[nm]; print(f"{nm:32s} corr w/ conv_b {np.corrcoef(cb,v)[0,1]:+.2f}  w/ cls {np.corrcoef(ct,v)[0,1]:+.2f}")
print("corr conv_b, cls %.2f"%np.corrcoef(cb,ct)[0,1])
# conv weight channel sums (DC response) vs bias
dc=W["conv_proj.weight"].reshape(96,-1).sum(1); print("corr conv DC, conv_b %.2f"%np.corrcoef(dc,cb)[0,1])
```

<details><summary>Sandbox output of code run 82 (457 characters)</summary>

```
blocks.0.norm1.bias              corr w/ conv_b -0.75  w/ cls +0.10
blocks.0.norm1.weight            corr w/ conv_b -0.11  w/ cls +0.02
blocks.0.norm2.bias              corr w/ conv_b -0.73  w/ cls -0.10
blocks.0.attn.project.0.bias     corr w/ conv_b +0.77  w/ cls +0.14
blocks.0.mlp.3.bias              corr w/ conv_b -0.16  w/ cls -0.01
blocks.1.norm1.bias              corr w/ conv_b -0.59  w/ cls -0.07
corr conv_b, cls -0.16
corr conv DC, conv_b 0.28
```

</details>

### Turn 83 · model

conv_proj.bias couples strongly and with consistent signs to block 0's norm and output biases (−0.75, −0.73, +0.77), so the stem is intact. I'll revisit one numeric hint from the spectral table: block 14's qkv has a raised spectral tail (last-10%/median 0.581, s_min 1.55) compared with the other same-aspect-ratio transition blocks (0.50, 0.52). Additive noise on one section would do this. I'll compute spectra and shape statistics per Q/K/V section in every block to see whether a single section stands out.

```python
import numpy as np
from scipy.stats import kurtosis
for b in range(16):
    q=W[f"blocks.{b}.attn.qkv.weight"].astype(np.float64); d=q.shape[0]//3
    out=f"{b:2d} {q[:d].shape}"
    for i,n in enumerate("QKV"):
        M=q[i*d:(i+1)*d]; s=np.linalg.svd(M,compute_uv=False)
        out+=f" | {n} tail/med {s[int(0.9*len(s)):].mean()/np.median(s):.3f} smin/smax {s[-1]/s[0]:.3f} kurt {kurtosis(M.ravel()):.2f} sr {(s**2).sum()/s[0]**2:.1f}"
    print(out)
```

<details><summary>Sandbox output of code run 83 (2,766 characters)</summary>

```
 0 (96, 96) | Q tail/med 0.089 smin/smax 0.003 kurt 0.69 sr 11.2 | K tail/med 0.087 smin/smax 0.002 kurt 0.75 sr 10.9 | V tail/med 0.070 smin/smax 0.002 kurt 0.56 sr 16.6
 1 (192, 96) | Q tail/med 0.352 smin/smax 0.061 kurt 0.47 sr 11.3 | K tail/med 0.359 smin/smax 0.071 kurt 0.56 sr 13.5 | V tail/med 0.346 smin/smax 0.066 kurt 0.44 sr 12.4
 2 (192, 192) | Q tail/med 0.096 smin/smax 0.000 kurt 0.58 sr 23.8 | K tail/med 0.090 smin/smax 0.001 kurt 0.71 sr 18.2 | V tail/med 0.096 smin/smax 0.001 kurt 0.39 sr 18.7
 3 (384, 192) | Q tail/med 0.372 smin/smax 0.066 kurt 0.54 sr 20.3 | K tail/med 0.370 smin/smax 0.076 kurt 0.31 sr 27.4 | V tail/med 0.366 smin/smax 0.073 kurt 0.33 sr 29.0
 4 (384, 384) | Q tail/med 0.088 smin/smax 0.000 kurt 0.43 sr 45.2 | K tail/med 0.092 smin/smax 0.000 kurt 0.39 sr 28.8 | V tail/med 0.086 smin/smax 0.000 kurt 0.33 sr 45.2
 5 (384, 384) | Q tail/med 0.086 smin/smax 0.000 kurt 0.21 sr 43.7 | K tail/med 0.090 smin/smax 0.000 kurt 0.22 sr 34.5 | V tail/med 0.089 smin/smax 0.001 kurt 0.17 sr 54.8
 6 (384, 384) | Q tail/med 0.088 smin/smax 0.000 kurt 0.25 sr 36.8 | K tail/med 0.093 smin/smax 0.000 kurt 0.16 sr 35.6 | V tail/med 0.087 smin/smax 0.000 kurt 0.37 sr 42.6
 7 (384, 384) | Q tail/med 0.094 smin/smax 0.001 kurt 0.15 sr 39.8 | K tail/med 0.092 smin/smax 0.000 kurt 0.13 sr 35.2 | V tail/med 0.092 smin/smax 0.000 kurt 0.25 sr 44.1
 8 (384, 384) | Q tail/med 0.092 smin/smax 0.000 kurt 0.19 sr 35.7 | K tail/med 0.092 smin/smax 0.000 kurt 0.15 sr 38.2 | V tail/med 0.089 smin/smax 0.001 kurt 0.10 sr 64.6
 9 (384, 384) | Q tail/med 0.090 smin/smax 0.000 kurt 0.11 sr 42.0 | K tail/med 0.090 smin/smax 0.001 kurt 0.22 sr 35.4 | V tail/med 0.090 smin/smax 0.001 kurt 0.08 sr 61.4
10 (384, 384) | Q tail/med 0.091 smin/smax 0.001 kurt 0.11 sr 50.4 | K tail/med 0.092 smin/smax 0.000 kurt 0.21 sr 34.6 | V tail/med 0.090 smin/smax 0.000 kurt 0.05 sr 73.4
11 (384, 384) | Q tail/med 0.093 smin/smax 0.000 kurt 0.15 sr 39.7 | K tail/med 0.093 smin/smax 0.001 kurt 0.32 sr 33.7 | V tail/med 0.090 smin/smax 0.001 kurt 0.10 sr 65.3
12 (384, 384) | Q tail/med 0.094 smin/smax 0.000 kurt 0.14 sr 36.5 | K tail/med 0.092 smin/smax 0.000 kurt 0.34 sr 23.5 | V tail/med 0.092 smin/smax 0.001 kurt 0.06 sr 76.8
13 (384, 384) | Q tail/med 0.089 smin/smax 0.000 kurt 0.23 sr 27.6 | K tail/med 0.090 smin/smax 0.000 kurt 0.36 sr 29.0 | V tail/med 0.090 smin/smax 0.001 kurt 0.07 sr 68.6
14 (768, 384) | Q tail/med 0.374 smin/smax 0.054 kurt 0.17 sr 29.0 | K tail/med 0.384 smin/smax 0.085 kurt 0.44 sr 56.4 | V tail/med 0.381 smin/smax 0.122 kurt 0.08 sr 108.5
15 (768, 768) | Q tail/med 0.089 smin/smax 0.000 kurt 0.13 sr 19.5 | K tail/med 0.089 smin/smax 0.000 kurt 0.14 sr 21.2 | V tail/med 0.089 smin/smax 0.000 kurt 0.07 sr 72.8
```

</details>

### Turn 84 · model

Block 14's V section has a flatter spectrum than neighbouring sections, but that's mild and partly due to its 8-head shape. A useful reference: MViT adds the pooled query to the attention output (residual pooling), so project reads both v and q channels. I'll run the S-mapped directional rank test for Q→P alongside V→P (and K→P as a control) in the three transition blocks. This should reveal whether only V is off in block 14.

```python
import numpy as np
def rank_test(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T); own=np.diag(C); return (C<own[:,None]).mean(1)
for b in [1,3,14]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    P=W[p+"attn.project.0.weight"]; S=W[p+"project.weight"]; g1=W[p+"norm1.weight"]
    out=f"{b}"
    for i,n in enumerate("QKV"):
        X=(q[i*d:(i+1)*d]*g1[None,:])@S.T
        r=rank_test(X,P.T); out+=f" | {n}->P {r.mean():.3f} per-head {np.round(r.reshape(H,96).mean(1),2)}"
    print(out)
# also non-transition blocks direct
for b in [2,4,8,13,15]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3
    P=W[p+"attn.project.0.weight"]; g1=W[p+"norm1.weight"]
    print(b," ".join(f"{n}->P {rank_test(q[i*d:(i+1)*d]*g1[None,:],P.T).mean():.3f}" for i,n in enumerate("QKV")))
```

<details><summary>Sandbox output of code run 84 (610 characters)</summary>

```
1 | Q->P 0.706 per-head [0.63 0.78] | K->P 0.614 per-head [0.53 0.69] | V->P 0.757 per-head [0.68 0.83]
3 | Q->P 0.656 per-head [0.63 0.66 0.71 0.63] | K->P 0.589 per-head [0.56 0.58 0.64 0.58] | V->P 0.730 per-head [0.64 0.75 0.79 0.74]
14 | Q->P 0.543 per-head [0.54 0.57 0.53 0.58 0.53 0.58 0.54 0.49] | K->P 0.520 per-head [0.42 0.56 0.52 0.53 0.52 0.56 0.53 0.52] | V->P 0.560 per-head [0.52 0.55 0.57 0.54 0.6  0.65 0.52 0.53]
2 Q->P 0.751 K->P 0.626 V->P 0.904
4 Q->P 0.891 K->P 0.635 V->P 0.819
8 Q->P 0.900 K->P 0.586 V->P 0.821
13 Q->P 0.551 K->P 0.499 V->P 0.813
15 Q->P 0.555 K->P 0.502 V->P 0.957
```

</details>

### Turn 85 · model

In block 14, Q, K, and V all fall to chance (0.52–0.56) when mapped through S into project's columns. In blocks 1 and 3 the same test gives 0.59–0.76. The common factor is attn.project or the skip S. Block 14's attn.project is square (768×768), so a transposition is a candidate invertible bug that norm checks could miss. I'll run the diagnostics on P14 and P14ᵀ side by side.

```python
import numpy as np
from scipy.stats import spearmanr
def rank_test(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T); own=np.diag(C); return (C<own[:,None]).mean(1).mean()
def align(Wout, Rin, g, k=64):
    R=Rin*g[None,:]; U,s,_=np.linalg.svd(Wout,full_matrices=False); Uk=U[:,:k]
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True); return (np.linalg.norm(Rn@Uk,axis=1)**2).mean()/(k/Wout.shape[0])
p="blocks.14."
q=W[p+"attn.qkv.weight"]; d=768; S=W[p+"project.weight"]; g1=W[p+"norm1.weight"]
V=(q[2*d:]*g1)@S.T; Q=(q[:d]*g1)@S.T
for name,P in [("P",W[p+"attn.project.0.weight"]),("P.T",W[p+"attn.project.0.weight"].T)]:
    r=[rank_test(V,P.T),rank_test(Q,P.T)]
    a=[align(P,W[p+"mlp.0.weight"],W[p+"norm2.weight"]),align(P,W["blocks.15.attn.qkv.weight"],W["blocks.15.norm1.weight"])]
    rn=np.linalg.norm(P,axis=1); cn=np.linalg.norm(P,axis=0)
    c1=spearmanr(rn,np.abs(W[p+"norm2.weight"])).correlation; c2=spearmanr(rn,np.linalg.norm(W[p+"mlp.3.weight"],axis=1)).correlation
    vprof=np.linalg.norm(q[2*d:].reshape(8,96,-1),axis=2); pprof=cn.reshape(8,96)
    c3=np.corrcoef((vprof-vprof.mean(0)).ravel(),(pprof-pprof.mean(0)).ravel())[0,1]
    c4=spearmanr(vprof.mean(0),pprof.mean(0)).correlation
    print(name,"V->P %.3f Q->P %.3f | out-align mlp0 %.2f next-qkv %.2f | rownorm~n2w %.2f rownorm~mlp3out %.2f | col prof vs V head-specific %.2f shared %.2f"%(r[0],r[1],a[0],a[1],c1,c2,c3,c4))
# reference blocks
for b in [13,15]:
    P=W[f"blocks.{b}.attn.project.0.weight"]
    print(b,"rownorm~n2w %.2f"%spearmanr(np.linalg.norm(P,axis=1),np.abs(W[f'blocks.{b}.norm2.weight'])).correlation)
```

<details><summary>Sandbox output of code run 85 (339 characters)</summary>

```
P V->P 0.560 Q->P 0.543 | out-align mlp0 2.49 next-qkv 2.24 | rownorm~n2w 0.38 rownorm~mlp3out -0.38 | col prof vs V head-specific 0.37 shared 0.19
P.T V->P 0.504 Q->P 0.513 | out-align mlp0 1.00 next-qkv 1.00 | rownorm~n2w 0.01 rownorm~mlp3out -0.00 | col prof vs V head-specific -0.01 shared 0.07
13 rownorm~n2w 0.12
15 rownorm~n2w 0.15
```

</details>

### Turn 86 · model

P14 as stored is clearly right and its transpose is clearly wrong (output alignment drops from 2.49 to 1.00), so it isn't transposed. S14 is consistent on both its input and output sides. I can't pin a corruption on either, and block 14's attention (pooled queries over full-resolution keys) may simply not do self-copying.

I'll revisit block 14's pool_q oddities once more. V rows correlate with the pool_q kernel norms (+0.32) and Q rows anti-correlate (−0.37). I'll check how kernel-norm profiles relate across pool_q/k/v within each block.

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(16):
    p=f"blocks.{b}.attn."
    kn={n:np.linalg.norm(W[p+f"pool_{n}.pool.weight"].reshape(96,27),axis=1) for n in "qkv"}
    g={n:np.abs(W[p+f"pool_{n}.norm_act.0.weight"]) for n in "qkv"}
    print(b,"Kq~Kk %.2f Kq~Kv %.2f Kk~Kv %.2f | gq~gv %.2f gk~gv %.2f | Kq~gv %.2f Kv~gq %.2f"%(spearmanr(kn['q'],kn['k']).correlation,spearmanr(kn['q'],kn['v']).correlation,spearmanr(kn['k'],kn['v']).correlation,
          spearmanr(g['q'],g['v']).correlation,spearmanr(g['k'],g['v']).correlation,spearmanr(kn['q'],g['v']).correlation,spearmanr(kn['v'],g['q']).correlation))
```

<details><summary>Sandbox output of code run 86 (1,387 characters)</summary>

```
0 Kq~Kk -0.17 Kq~Kv 0.08 Kk~Kv -0.07 | gq~gv -0.00 gk~gv 0.02 | Kq~gv -0.32 Kv~gq 0.00
1 Kq~Kk 0.03 Kq~Kv 0.30 Kk~Kv 0.14 | gq~gv 0.09 gk~gv 0.14 | Kq~gv -0.41 Kv~gq -0.26
2 Kq~Kk -0.08 Kq~Kv 0.06 Kk~Kv 0.14 | gq~gv -0.52 gk~gv 0.59 | Kq~gv 0.01 Kv~gq -0.02
3 Kq~Kk 0.12 Kq~Kv 0.01 Kk~Kv 0.07 | gq~gv -0.51 gk~gv -0.14 | Kq~gv -0.01 Kv~gq 0.51
4 Kq~Kk 0.30 Kq~Kv 0.13 Kk~Kv 0.07 | gq~gv -0.51 gk~gv 0.28 | Kq~gv 0.24 Kv~gq -0.10
5 Kq~Kk 0.40 Kq~Kv 0.06 Kk~Kv 0.20 | gq~gv -0.33 gk~gv 0.25 | Kq~gv -0.16 Kv~gq -0.15
6 Kq~Kk -0.07 Kq~Kv 0.24 Kk~Kv -0.12 | gq~gv -0.29 gk~gv 0.47 | Kq~gv -0.28 Kv~gq 0.08
7 Kq~Kk 0.02 Kq~Kv 0.08 Kk~Kv 0.23 | gq~gv -0.32 gk~gv 0.22 | Kq~gv -0.13 Kv~gq -0.05
8 Kq~Kk -0.01 Kq~Kv 0.37 Kk~Kv 0.01 | gq~gv -0.04 gk~gv -0.07 | Kq~gv -0.02 Kv~gq -0.06
9 Kq~Kk 0.12 Kq~Kv 0.26 Kk~Kv -0.00 | gq~gv -0.10 gk~gv 0.08 | Kq~gv -0.19 Kv~gq -0.01
10 Kq~Kk 0.17 Kq~Kv 0.02 Kk~Kv -0.12 | gq~gv -0.02 gk~gv 0.06 | Kq~gv -0.02 Kv~gq 0.10
11 Kq~Kk 0.05 Kq~Kv 0.29 Kk~Kv -0.05 | gq~gv -0.03 gk~gv 0.12 | Kq~gv -0.33 Kv~gq -0.10
12 Kq~Kk 0.07 Kq~Kv 0.13 Kk~Kv -0.00 | gq~gv 0.08 gk~gv 0.16 | Kq~gv -0.24 Kv~gq 0.12
13 Kq~Kk 0.28 Kq~Kv -0.07 Kk~Kv -0.00 | gq~gv -0.13 gk~gv -0.08 | Kq~gv -0.05 Kv~gq 0.14
14 Kq~Kk 0.27 Kq~Kv 0.24 Kk~Kv 0.07 | gq~gv 0.15 gk~gv -0.13 | Kq~gv -0.29 Kv~gq -0.09
15 Kq~Kk -0.03 Kq~Kv -0.04 Kk~Kv 0.01 | gq~gv 0.03 gk~gv 0.04 | Kq~gv -0.02 Kv~gq 0.03
```

</details>

### Turn 87 · model

Kernel-norm and gain relations across pool_q/k/v are unremarkable in block 14. I keep returning to block 2's MLP, the most structurally unusual tensor pair. Neighbouring blocks 1 and 3 have no dead units at all (min row norms 1.02 and 1.37), yet block 2 has 572 units that look like fresh noise. If noise of std ≈0.02 had been added to the whole tensor, the 196 "big" units would carry it too, which should raise their spectral floor. I'll compare the spectra of block 2's big rows with same-size row subsamples from blocks 1 and 3.

```python
import numpy as np
rng=np.random.default_rng(0)
w2=W["blocks.2.mlp.0.weight"].astype(np.float64); S=np.linalg.norm(w2,axis=1)<0.6
big=w2[~S]; n=big.shape[0]
def spec(M): 
    s=np.linalg.svd(M,compute_uv=False); return s
s2=spec(big)
print("block2 big rows",big.shape,"sv top",s2[:3].round(2),"bottom",s2[-5:].round(3),"tail/med %.3f"%(s2[-19:].mean()/np.median(s2)))
for b in [1,3]:
    M=W[f"blocks.{b}.mlp.0.weight"].astype(np.float64)
    for trial in range(2):
        idx=rng.choice(M.shape[0],n,replace=False); sub=M[idx][:, :192] if M.shape[1]>192 else M[idx]
        s=spec(sub); print(f"block{b} subsample",sub.shape,"bottom",s[-5:].round(3),"tail/med %.3f"%(s[-19:].mean()/np.median(s)))
# expected floor from noise std 0.02 in 196x192: ~0.02*(sqrt(196)-sqrt(192))
print("MP floor for pure noise 0.02:",0.02*(np.sqrt(196)-np.sqrt(192)))
# mlp.3 big columns similarly
w3=W["blocks.2.mlp.3.weight"].astype(np.float64)[:,~S]; s3=spec(w3); print("block2 mlp3 big cols",w3.shape,"bottom",s3[-5:].round(3),"tail/med %.3f"%(s3[-19:].mean()/np.median(s3)))
```

<details><summary>Sandbox output of code run 87 (571 characters)</summary>

```
block2 big rows (196, 192) sv top [4.49 3.42 3.26] bottom [0.04  0.035 0.027 0.02  0.017] tail/med 0.092
block1 subsample (196, 192) bottom [0.046 0.038 0.03  0.018 0.016] tail/med 0.101
block1 subsample (196, 192) bottom [0.04  0.038 0.033 0.019 0.015] tail/med 0.102
block3 subsample (196, 192) bottom [0.048 0.034 0.026 0.023 0.017] tail/med 0.104
block3 subsample (196, 192) bottom [0.049 0.043 0.038 0.03  0.014] tail/med 0.105
MP floor for pure noise 0.02: 0.0028718707889796493
block2 mlp3 big cols (192, 196) bottom [0.034 0.031 0.024 0.021 0.014] tail/med 0.089
```

</details>

### Turn 88 · model

Not discriminative; the near-square shape makes the noise floor negligible. But the previous run exposed something potentially important. Because of residual pooling (output channel (h,c) = attn·v_c + q_c), project columns read Q channels as well as V channels. Q→P directional pairing is strong in blocks 4 and 8 (≈0.9), yet at chance in block 13 (0.55). Block 15 is at chance too, but that's expected: there the class token's output excludes the q shortcut. I'll compute Q→P and V→P for every block.

```python
import numpy as np
def rank_test(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T); own=np.diag(C); return (C<own[:,None]).mean(1)
for b in range(16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    P=W[p+"attn.project.0.weight"]; g1=W[p+"norm1.weight"]
    if P.shape[0]!=q.shape[1]:
        S=W[p+"project.weight"]; f=lambda X: (X*g1)@S.T
    else: f=lambda X: X*g1
    rq=rank_test(f(q[:d]),P.T); rv=rank_test(f(q[2*d:]),P.T); rk=rank_test(f(q[d:2*d]),P.T)
    print(f"{b:2d} Q->P {rq.mean():.3f} per-head {np.round(rq.reshape(H,96).mean(1),2)} | V->P {rv.mean():.3f} | K->P {rk.mean():.3f}")
```

<details><summary>Sandbox output of code run 88 (1,141 characters)</summary>

```
 0 Q->P 0.767 per-head [0.77] | V->P 0.947 | K->P 0.700
 1 Q->P 0.706 per-head [0.63 0.78] | V->P 0.757 | K->P 0.614
 2 Q->P 0.751 per-head [0.76 0.74] | V->P 0.904 | K->P 0.626
 3 Q->P 0.656 per-head [0.63 0.66 0.71 0.63] | V->P 0.730 | K->P 0.589
 4 Q->P 0.891 per-head [0.91 0.89 0.86 0.9 ] | V->P 0.819 | K->P 0.635
 5 Q->P 0.934 per-head [0.94 0.91 0.94 0.95] | V->P 0.816 | K->P 0.646
 6 Q->P 0.909 per-head [0.89 0.92 0.93 0.9 ] | V->P 0.828 | K->P 0.635
 7 Q->P 0.930 per-head [0.92 0.94 0.91 0.94] | V->P 0.870 | K->P 0.573
 8 Q->P 0.900 per-head [0.86 0.94 0.9  0.91] | V->P 0.821 | K->P 0.586
 9 Q->P 0.893 per-head [0.92 0.88 0.88 0.89] | V->P 0.847 | K->P 0.541
10 Q->P 0.882 per-head [0.85 0.89 0.91 0.87] | V->P 0.819 | K->P 0.515
11 Q->P 0.757 per-head [0.78 0.72 0.81 0.72] | V->P 0.848 | K->P 0.511
12 Q->P 0.737 per-head [0.75 0.75 0.71 0.74] | V->P 0.858 | K->P 0.506
13 Q->P 0.551 per-head [0.61 0.52 0.54 0.54] | V->P 0.813 | K->P 0.499
14 Q->P 0.543 per-head [0.54 0.57 0.53 0.58 0.53 0.58 0.54 0.49] | V->P 0.560 | K->P 0.520
15 Q->P 0.555 per-head [0.57 0.57 0.5  0.54 0.56 0.51 0.58 0.62] | V->P 0.957 | K->P 0.502
```

</details>

### Turn 89 · model

The Q→P decline from about 0.93 (blocks 5–7) to 0.55 (block 13) is smooth, so it's a depth trend. V→P, however, is high in every block (0.73–0.96), including the other skip-mapped transitions 1 and 3, with the sole exception of block 14 (0.560). So block 14's V↔project relation is genuinely broken.

A corruption that keeps all column and row norms but scrambles directions would be a per-input-column sign flip. That would also explain block 14's V rows aligning with the previous block's writers only at chance. I'll compute per-input-column cosines between block 14's total OV map and the skip map, with blocks 1 and 3 as references. If columns had been sign-flipped, the cosines should split into two sign groups.

```python
import numpy as np
for b in [1,3,14]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    P=W[p+"attn.project.0.weight"]; S=W[p+"project.weight"]; g1=W[p+"norm1.weight"]
    gv=W[p+"attn.pool_v.norm_act.0.weight"]; sv=W[p+"attn.pool_v.pool.weight"].reshape(96,27).sum(1)
    V=q[2*d:].reshape(H,96,-1)*g1[None,None,:]
    OV=sum(P.reshape(-1,H,96)[:,h,:]@((gv*sv)[:,None]*V[h]) for h in range(H))   # out x in
    OV1=sum(P.reshape(-1,H,96)[:,h,:]@V[h] for h in range(H))
    Sp=S*g1[None,:]
    for name,A in [("OV(gs)",OV),("OV(raw)",OV1)]:
        cos=(A*Sp).sum(0)/np.linalg.norm(A,axis=0)/np.linalg.norm(Sp,axis=0)
        print(b,name,"col-cos mean %+.3f std %.3f | frac>0 %.2f | pct"%(cos.mean(),cos.std(),(cos>0).mean()),np.percentile(cos,[5,25,50,75,95]).round(3))
```

<details><summary>Sandbox output of code run 89 (581 characters)</summary>

```
1 OV(gs) col-cos mean -0.259 std 0.099 | frac>0 0.01 | pct [-0.447 -0.319 -0.252 -0.193 -0.128]
1 OV(raw) col-cos mean -0.004 std 0.092 | frac>0 0.49 | pct [-0.132 -0.058 -0.002  0.051  0.143]
3 OV(gs) col-cos mean +0.055 std 0.081 | frac>0 0.74 | pct [-0.065 -0.001  0.044  0.107  0.211]
3 OV(raw) col-cos mean +0.029 std 0.067 | frac>0 0.64 | pct [-0.076 -0.018  0.027  0.075  0.144]
14 OV(gs) col-cos mean -0.006 std 0.055 | frac>0 0.45 | pct [-0.099 -0.041 -0.007  0.031  0.081]
14 OV(raw) col-cos mean +0.006 std 0.058 | frac>0 0.55 | pct [-0.081 -0.034  0.007  0.048  0.097]
```

</details>

### Turn 90 · model

Block 14's per-column cosines are unimodal around zero with a small spread, so column sign flips are ruled out. The OV-vs-skip relation is weak in block 3 as well, so it isn't a reliable reference. To test V↔P pairing in block 14 without assuming S is the right bridge, I'll learn the bridge. Using reduced-rank least squares (top-k PCs of V rows and of P columns), I'll fit a map on half the channels and score directional pairing on the held-out half, calibrated on other blocks. If V rows and P columns are truly co-indexed, held-out ranks will be well above 0.5.

```python
import numpy as np
rng=np.random.default_rng(0)
def heldout(Vr,Pc,k=40,reps=3):
    n=Vr.shape[0]; res=[]
    Uv=np.linalg.svd(Vr-Vr.mean(0),full_matrices=False)[2][:k]; Up=np.linalg.svd(Pc-Pc.mean(0),full_matrices=False)[2][:k]
    X=Vr@Uv.T; Y=Pc@Up.T
    for r in range(reps):
        idx=rng.permutation(n); tr,te=idx[:n//2],idx[n//2:]
        M,*_=np.linalg.lstsq(X[tr],Y[tr],rcond=None)
        Yh=X[te]@M; Yt=Y[te]
        Yh/=np.linalg.norm(Yh,axis=1,keepdims=True); Yt=Yt/np.linalg.norm(Yt,axis=1,keepdims=True)
        C=Yh@Yt.T; own=np.diag(C); res.append((C<own[:,None]).mean(1).mean())
    return np.mean(res)
for b in range(16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3
    Vr=(q[2*d:]*W[p+"norm1.weight"]).astype(np.float64); Qr=(q[:d]*W[p+"norm1.weight"]).astype(np.float64); Kr=(q[d:2*d]*W[p+"norm1.weight"]).astype(np.float64)
    Pc=W[p+"attn.project.0.weight"].T.astype(np.float64)
    k=min(40,d//4)
    print(f"{b:2d} held-out rank V->P {heldout(Vr,Pc,k):.3f}  Q->P {heldout(Qr,Pc,k):.3f}  K->P {heldout(Kr,Pc,k):.3f}  shuffledV {heldout(Vr[rng.permutation(d)],Pc,k):.3f}")
```

<details><summary>Sandbox output of code run 90 (1,104 characters)</summary>

```
 0 held-out rank V->P 0.455  Q->P 0.534  K->P 0.470  shuffledV 0.491
 1 held-out rank V->P 0.512  Q->P 0.520  K->P 0.484  shuffledV 0.521
 2 held-out rank V->P 0.529  Q->P 0.505  K->P 0.534  shuffledV 0.505
 3 held-out rank V->P 0.487  Q->P 0.511  K->P 0.487  shuffledV 0.513
 4 held-out rank V->P 0.491  Q->P 0.479  K->P 0.519  shuffledV 0.513
 5 held-out rank V->P 0.510  Q->P 0.510  K->P 0.491  shuffledV 0.513
 6 held-out rank V->P 0.522  Q->P 0.520  K->P 0.523  shuffledV 0.514
 7 held-out rank V->P 0.521  Q->P 0.539  K->P 0.501  shuffledV 0.485
 8 held-out rank V->P 0.488  Q->P 0.504  K->P 0.486  shuffledV 0.495
 9 held-out rank V->P 0.560  Q->P 0.526  K->P 0.477  shuffledV 0.515
10 held-out rank V->P 0.533  Q->P 0.516  K->P 0.512  shuffledV 0.530
11 held-out rank V->P 0.584  Q->P 0.494  K->P 0.480  shuffledV 0.464
12 held-out rank V->P 0.590  Q->P 0.494  K->P 0.445  shuffledV 0.497
13 held-out rank V->P 0.521  Q->P 0.498  K->P 0.493  shuffledV 0.465
14 held-out rank V->P 0.519  Q->P 0.515  K->P 0.499  shuffledV 0.498
15 held-out rank V->P 0.755  Q->P 0.491  K->P 0.496  shuffledV 0.509
```

</details>

### Turn 91 · model

The learned-map test can't generalize with so few channel pairs (every block, even block 15, sits near chance), so it's uninformative. I'll check how robust block 14's S-mediated V→P deficit is to the choice of LayerNorm weighting (none, g1, g1²), comparing against blocks 1 and 3 each time. If block 14 is consistently low under every variant, the anomaly is real rather than an artifact of my mapping.

```python
import numpy as np
def rank_test(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T); own=np.diag(C); return (C<own[:,None]).mean(1)
for b in [1,3,14]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    P=W[p+"attn.project.0.weight"]; S=W[p+"project.weight"]; g1=W[p+"norm1.weight"]
    V=q[2*d:]
    out=f"{b}"
    for nm,wt in [("none",np.ones_like(g1)),("g1",g1),("g1^2",g1**2),("|g1|",np.abs(g1))]:
        r=rank_test((V*wt)@S.T,P.T); out+=f" | {nm} {r.mean():.3f}"
    print(out)
```

<details><summary>Sandbox output of code run 91 (157 characters)</summary>

```
1 | none 0.752 | g1 0.757 | g1^2 0.753 | |g1| 0.758
3 | none 0.731 | g1 0.730 | g1^2 0.730 | |g1| 0.730
14 | none 0.562 | g1 0.560 | g1^2 0.558 | |g1| 0.560
```

</details>

### Turn 92 · model

The deficit is robust: block 14 sits at about 0.56 under every weighting, against 0.73–0.76 for blocks 1 and 3. Something among V14's rows, S14, or P14's columns is inconsistent in direction. One S-free probe of V14's input columns: V typically avoids reading the massive outlier channels, so its column norms there should sit below the median. Permuted or corrupted input columns would put random values there. I'll compare Q/K/V column norms at the outlier channels across blocks.

```python
import numpy as np
oc={0:None,1:[19,88],2:[93,170],3:[93,170]}
for b in range(1,16):
    ch=oc.get(b,[101,381]) if b<15 else [378,732]
    if b in (1,): ch=[19,88]
    q=W[f"blocks.{b}.attn.qkv.weight"]; d=q.shape[0]//3
    out=f"{b:2d} ch{ch}"
    for i,n in enumerate("QKV"):
        cn=np.linalg.norm(q[i*d:(i+1)*d],axis=0); out+=f" | {n} {np.round(cn[ch]/np.median(cn),2)}"
    if f"blocks.{b}.project.weight" in W:
        cn=np.linalg.norm(W[f"blocks.{b}.project.weight"],axis=0); out+=f" | S {np.round(cn[ch]/np.median(cn),2)}"
    print(out)
```

<details><summary>Sandbox output of code run 92 (1,004 characters)</summary>

```
 1 ch[19, 88] | Q [0.63 1.07] | K [0.74 1.04] | V [0.5  0.65] | S [0.41 0.85]
 2 ch[93, 170] | Q [1.74 1.09] | K [1.17 0.83] | V [0.95 0.74]
 3 ch[93, 170] | Q [1.26 0.9 ] | K [1.5  1.05] | V [0.89 0.76] | S [1.5  1.26]
 4 ch[101, 381] | Q [1.16 1.04] | K [1.15 1.19] | V [0.9  0.77]
 5 ch[101, 381] | Q [1.18 1.09] | K [1.32 1.29] | V [0.79 0.8 ]
 6 ch[101, 381] | Q [1.09 1.01] | K [1.19 1.27] | V [0.87 0.78]
 7 ch[101, 381] | Q [1.16 1.05] | K [1.13 1.36] | V [0.8  0.91]
 8 ch[101, 381] | Q [1.15 1.17] | K [1.11 1.4 ] | V [0.73 0.77]
 9 ch[101, 381] | Q [0.95 0.92] | K [1.06 1.64] | V [0.63 0.87]
10 ch[101, 381] | Q [0.58 1.25] | K [0.79 1.68] | V [0.51 0.81]
11 ch[101, 381] | Q [0.98 1.36] | K [1.14 2.  ] | V [0.65 0.98]
12 ch[101, 381] | Q [0.91 1.56] | K [1.22 2.3 ] | V [0.55 0.83]
13 ch[101, 381] | Q [1.45 1.79] | K [1.53 2.15] | V [0.79 0.97]
14 ch[101, 381] | Q [1.61 1.24] | K [1.13 1.83] | V [0.57 0.66] | S [1.86 1.47]
15 ch[378, 732] | Q [1.67 0.75] | K [1.08 0.76] | V [0.8  0.67]
```

</details>

### Turn 93 · model

V14's column norms at the outlier channels follow the same pattern as every other block (V reads them weakly), so its input columns are intact. Note too that V14 and K14 read a subspace nearly orthogonal to the previous block's attention outputs (0.93 / 0.99), while Q14 and S14 read them strongly. I'll measure the input-space overlap between each block's Q, K, V row spaces and the skip's row space. If K14/V14 had been rotated in input space they'd look random relative to Q14; if this is natural they should overlap like other blocks.

```python
import numpy as np
def sub(M,k):
    return np.linalg.svd(M,full_matrices=False)[2][:k]
for b in range(1,16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; din=q.shape[1]; g1=W[p+"norm1.weight"]
    k=din//6
    Qs,Ks,Vs=[sub(q[i*d:(i+1)*d]*g1,k) for i in range(3)]
    ov=lambda A,B: (np.linalg.norm(A@B.T)**2/k)/(k/din)
    out=f"{b:2d} din {din} | QK {ov(Qs,Ks):.2f} QV {ov(Qs,Vs):.2f} KV {ov(Ks,Vs):.2f}"
    if p+"project.weight" in W:
        Ss=sub(W[p+"project.weight"]*g1,k); out+=f" | SQ {ov(Ss,Qs):.2f} SK {ov(Ss,Ks):.2f} SV {ov(Ss,Vs):.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 93 (632 characters)</summary>

```
 1 din 96 | QK 3.50 QV 3.69 KV 3.61 | SQ 2.53 SK 2.43 SV 2.78
 2 din 192 | QK 2.76 QV 2.89 KV 2.97
 3 din 192 | QK 3.28 QV 3.47 KV 3.16 | SQ 3.27 SK 3.15 SV 3.05
 4 din 384 | QK 2.85 QV 2.84 KV 2.81
 5 din 384 | QK 2.48 QV 2.44 KV 2.38
 6 din 384 | QK 2.40 QV 2.42 KV 2.38
 7 din 384 | QK 2.35 QV 2.35 KV 2.36
 8 din 384 | QK 2.21 QV 2.11 KV 2.07
 9 din 384 | QK 1.96 QV 1.88 KV 1.83
10 din 384 | QK 1.84 QV 1.73 KV 1.75
11 din 384 | QK 1.87 QV 1.76 KV 1.73
12 din 384 | QK 1.73 QV 1.57 KV 1.59
13 din 384 | QK 1.66 QV 1.44 KV 1.74
14 din 384 | QK 1.44 QV 1.10 KV 1.67 | SQ 2.52 SK 1.35 SV 1.31
15 din 768 | QK 3.15 QV 2.67 KV 3.07
```

</details>

### Turn 94 · model

In block 14, Q's input subspace diverges from K and V (QV 1.10) while S overlaps with Q. This continues a gradual depth trend (QV 1.76 → 1.57 → 1.44 → 1.10), so it's weak evidence. To narrow down which tensor breaks the V↔P link, I'll calibrate the S-free head-specific norm-profile pairing between V rows and P columns (block 14: 0.37) against all other multi-head blocks. I'll do the same for Q rows, since residual pooling routes q into the same project columns.

```python
import numpy as np
for b in range(1,16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    vprof=np.linalg.norm(q[2*d:].reshape(H,96,-1),axis=2); qprof=np.linalg.norm(q[:d].reshape(H,96,-1),axis=2)
    pprof=np.linalg.norm(W[p+"attn.project.0.weight"],axis=0).reshape(H,96)
    hs=lambda A,B: np.corrcoef((A-A.mean(0)).ravel(),(B-B.mean(0)).ravel())[0,1]
    print(f"{b:2d} head-specific V-P {hs(vprof,pprof):+.2f}  Q-P {hs(qprof,pprof):+.2f} | shared V-P {np.corrcoef(vprof.mean(0),pprof.mean(0))[0,1]:+.2f}  Q-P {np.corrcoef(qprof.mean(0),pprof.mean(0))[0,1]:+.2f}")
```

<details><summary>Sandbox output of code run 94 (1,020 characters)</summary>

```
 1 head-specific V-P +0.37  Q-P +0.29 | shared V-P -0.00  Q-P +0.07
 2 head-specific V-P +0.41  Q-P +0.54 | shared V-P +0.06  Q-P +0.27
 3 head-specific V-P +0.23  Q-P +0.02 | shared V-P +0.07  Q-P +0.15
 4 head-specific V-P +0.21  Q-P +0.11 | shared V-P -0.04  Q-P -0.10
 5 head-specific V-P +0.35  Q-P +0.18 | shared V-P +0.15  Q-P +0.01
 6 head-specific V-P +0.28  Q-P -0.01 | shared V-P +0.02  Q-P +0.22
 7 head-specific V-P +0.04  Q-P +0.23 | shared V-P +0.19  Q-P +0.56
 8 head-specific V-P +0.34  Q-P +0.03 | shared V-P +0.07  Q-P +0.43
 9 head-specific V-P +0.39  Q-P +0.08 | shared V-P +0.04  Q-P +0.37
10 head-specific V-P +0.40  Q-P +0.11 | shared V-P +0.09  Q-P +0.37
11 head-specific V-P +0.58  Q-P -0.02 | shared V-P -0.11  Q-P +0.25
12 head-specific V-P +0.62  Q-P -0.00 | shared V-P +0.04  Q-P +0.22
13 head-specific V-P +0.45  Q-P -0.11 | shared V-P +0.17  Q-P +0.00
14 head-specific V-P +0.37  Q-P +0.09 | shared V-P -0.19  Q-P +0.30
15 head-specific V-P +0.59  Q-P -0.03 | shared V-P -0.38  Q-P -0.15
```

</details>

### Turn 95 · model

V rows and P columns are co-indexed normally in block 14 (0.37, inside the 0.04–0.62 range). The S overlap table, however, shows a pattern unique to block 14. In blocks 1 and 3 the skip's input row space overlaps Q, K, and V about equally (2.4–3.3). In block 14 it overlaps Q (2.52) but barely K (1.35) and V (1.31). Combined with K14/V14 aligning with the previous block's writers only at chance, K and V are the odd ones out. Their column norms are intact, so the remaining invertible candidate is a sign flip of some input columns of K/V. Under such flips D, K's input covariance becomes D·C·D. I'll compare signed input-covariance structure between sections: elementwise products of correlation matrices, their off-diagonal mean, and the leading eigenvector's sign split.

```python
import numpy as np
def corrmat(M):
    C=M.T@M; d=np.sqrt(np.diag(C)); return C/np.outer(d,d)
for b in [3,12,13,14,15]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"].astype(np.float64); d=q.shape[0]//3; din=q.shape[1]
    sec={n:corrmat(q[i*d:(i+1)*d]) for i,n in enumerate("QKV")}
    if p+"project.weight" in W: sec["S"]=corrmat(W[p+"project.weight"].astype(np.float64))
    off=~np.eye(din,dtype=bool)
    out=f"{b:2d}"
    for a,c in [("Q","K"),("Q","V"),("K","V")]+([("S","Q"),("S","K"),("S","V")] if "S" in sec else []):
        M=sec[a]*sec[c]
        w,U=np.linalg.eigh(M*off); u=U[:,-1]
        out+=f" | {a}{c} offmean {M[off].mean():+.4f} pos-frac-u {(u>0).mean():.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 95 (792 characters)</summary>

```
 3 | QK offmean +0.0045 pos-frac-u 0.00 | QV offmean +0.0048 pos-frac-u 0.00 | KV offmean +0.0041 pos-frac-u 1.00 | SQ offmean +0.0044 pos-frac-u 1.00 | SK offmean +0.0042 pos-frac-u 0.00 | SV offmean +0.0039 pos-frac-u 0.00
12 | QK offmean +0.0009 pos-frac-u 0.19 | QV offmean +0.0004 pos-frac-u 0.24 | KV offmean +0.0006 pos-frac-u 0.87
13 | QK offmean +0.0009 pos-frac-u 0.87 | QV offmean +0.0004 pos-frac-u 0.38 | KV offmean +0.0008 pos-frac-u 0.89
14 | QK offmean +0.0005 pos-frac-u 0.19 | QV offmean +0.0000 pos-frac-u 0.57 | KV offmean +0.0004 pos-frac-u 0.04 | SQ offmean +0.0015 pos-frac-u 0.99 | SK offmean +0.0003 pos-frac-u 0.25 | SV offmean +0.0002 pos-frac-u 0.71
15 | QK offmean +0.0029 pos-frac-u 0.01 | QV offmean +0.0012 pos-frac-u 0.98 | KV offmean +0.0017 pos-frac-u 0.02
```

</details>

### Turn 96 · model

This looks like the signature I was testing for. In block 14 the leading eigenvectors are sign-coherent within K–V (pos-frac 0.04) and within S–Q (0.99), but split across them: SK 0.25, SV 0.71 (the same split with global sign reversed), QK 0.19. A common sign pattern D on K/V input columns would produce exactly this, with roughly 25% of columns flipped. I'll check that the cross eigenvectors share one sign pattern, then estimate D from it.

```python
import numpy as np
def corrmat(M):
    C=M.T@M; d=np.sqrt(np.diag(C)); return C/np.outer(d,d)
p="blocks.14."
q=W[p+"attn.qkv.weight"].astype(np.float64); d=768; din=384
CQ,CK,CV=[corrmat(q[i*d:(i+1)*d]) for i in range(3)]; CS=corrmat(W[p+"project.weight"].astype(np.float64))
off=~np.eye(din,dtype=bool)
def lead(M):
    w,U=np.linalg.eigh(M*off); return U[:,-1], w[-1]/w[-2]
us={}
for nm,(A,B) in {"SK":(CS,CK),"SV":(CS,CV),"QK":(CQ,CK),"QV":(CQ,CV),"KV":(CK,CV),"SQ":(CS,CQ)}.items():
    u,gap=lead(A*B); us[nm]=np.sign(u); print(nm,"eig gap ratio %.2f"%gap,"pos frac %.2f"%(u>0).mean())
def agree(a,b): x=(us[a]==us[b]).mean(); return max(x,1-x)
for a,b in [("SK","SV"),("SK","QK"),("SV","QV"),("QK","QV"),("SK","QV")]:
    print(a,b,"sign agreement %.3f"%agree(a,b))
```

<details><summary>Sandbox output of code run 96 (351 characters)</summary>

```
SK eig gap ratio 2.40 pos frac 0.25
SV eig gap ratio 2.45 pos frac 0.71
QK eig gap ratio 1.74 pos frac 0.19
QV eig gap ratio 1.70 pos frac 0.57
KV eig gap ratio 1.72 pos frac 0.04
SQ eig gap ratio 1.51 pos frac 0.99
SK SV sign agreement 0.648
SK QK sign agreement 0.711
SV QV sign agreement 0.609
QK QV sign agreement 0.615
SK QV sign agreement 0.518
```

</details>

### Turn 97 · model

The cross-eigenvector sign agreement is only 0.61–0.71; a real common flip pattern would give values near 1. So pure column sign flips are not confirmed. As a decisive check, I'll apply the best candidate sign vector (from the S–K eigenvector) to K/V's input columns. If a real flip happened, V→P through S should jump toward 0.75 and alignment with block 13's writers should recover. A spurious pattern would barely move either.

```python
import numpy as np
def corrmat(M):
    C=M.T@M; d=np.sqrt(np.diag(C)); return C/np.outer(d,d)
def rank_test(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True)
    C=np.abs(A@B.T); own=np.diag(C); return (C<own[:,None]).mean(1).mean()
def align(Wout, Rin, g, k=64):
    R=Rin*g[None,:]; U,s,_=np.linalg.svd(Wout,full_matrices=False); Uk=U[:,:k]
    Rn=R/np.linalg.norm(R,axis=1,keepdims=True); return (np.linalg.norm(Rn@Uk,axis=1)**2).mean()/(k/Wout.shape[0])
p="blocks.14."
q=W[p+"attn.qkv.weight"].astype(np.float64); d=768; S=W[p+"project.weight"]; g1=W[p+"norm1.weight"]; P=W[p+"attn.project.0.weight"]
CS=corrmat(S.astype(np.float64)); CK=corrmat(q[d:2*d]); off=~np.eye(384,dtype=bool)
w,U=np.linalg.eigh(CS*CK*off); u=U[:,-1]; D=np.sign(u); D=D if (D>0).mean()>0.5 else -D
for nm,DD in [("orig",np.ones(384)),("D",D)]:
    V=q[2*d:]*DD; K=q[d:2*d]*DD
    print(nm,"V->P(S) %.3f"%rank_test((V*g1)@S.T,P.T),"| V align prevP %.2f prevmlp3 %.2f | K align prevP %.2f"%(align(W['blocks.13.attn.project.0.weight'],V,g1),align(W['blocks.13.mlp.3.weight'],V,g1),align(W['blocks.13.attn.project.0.weight'],K,g1)))
print("flipped count",(D<0).sum())
```

<details><summary>Sandbox output of code run 97 (164 characters)</summary>

```
orig V->P(S) 0.560 | V align prevP 0.93 prevmlp3 1.38 | K align prevP 0.99
D V->P(S) 0.515 | V align prevP 0.98 prevmlp3 1.08 | K align prevP 1.00
flipped count 95
```

</details>

### Turn 98 · model

Applying the candidate signs makes things worse (V→P drops to 0.515), so the sign-flip hypothesis is rejected. Block 14's peculiarities are best explained by its unusual geometry (49 pooled queries over 196 full-resolution keys/values), not by a corrupted tensor.

I'll revisit another flagged item: blocks.1.norm1 is about 2× larger than every other LayerNorm reading the stage-0 stream (bias std 0.917 vs 0.35–0.44; weight mean 1.70). Consumers that aren't scale-invariant would reveal a scaling. The qkv bias relative to the norm-driven signal is one: Q/K/V go through pool+LN, so only the ratio matters. I'll compute that ratio, and the analogous one for the MLP and skip, in every block, to see if block 1 is off-trend by a constant factor.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    g1=W[p+"norm1.weight"]; b1=W[p+"norm1.bias"]
    q=W[p+"attn.qkv.weight"]; qb=W[p+"attn.qkv.bias"]; d=q.shape[0]//3
    sig=np.sqrt(((q*g1)**2).sum(1))            # per-row signal std if xhat iid unit
    const=q@b1+qb                              # constant part
    r=[np.std(qb[i*d:(i+1)*d])/np.mean(sig[i*d:(i+1)*d]) for i in range(3)]
    rc=[np.std(const[i*d:(i+1)*d])/np.mean(sig[i*d:(i+1)*d]) for i in range(3)]
    g2=W[p+"norm2.weight"]; m0=W[p+"mlp.0.weight"]; m0b=W[p+"mlp.0.bias"]
    sig2=np.sqrt(((m0*g2)**2).sum(1)); rm=np.mean(np.abs(m0b))/np.mean(sig2)
    out=f"{b:2d} |g1| {np.abs(g1).mean():.2f} | qkv bias/sig q {r[0]:.3f} k {r[1]:.3f} v {r[2]:.3f} | const/sig q {rc[0]:.2f} k {rc[1]:.2f} v {rc[2]:.2f} | mlp0 |b|/sig {rm:.3f}"
    if p+"project.weight" in W:
        S=W[p+"project.weight"]; sb=W[p+"project.bias"]; s_sig=np.sqrt(((S*g1)**2).sum(1)); out+=f" | skip |b|/sig {np.mean(np.abs(sb))/np.mean(s_sig):.3f}"
    print(out)
```

<details><summary>Sandbox output of code run 98 (1,759 characters)</summary>

```
 0 |g1| 0.97 | qkv bias/sig q 0.314 k 0.694 v 0.275 | const/sig q 0.71 k 1.32 v 0.63 | mlp0 |b|/sig 0.369
 1 |g1| 1.70 | qkv bias/sig q 0.462 k 0.365 v 0.255 | const/sig q 1.36 k 1.22 v 1.07 | mlp0 |b|/sig 0.682 | skip |b|/sig 0.171
 2 |g1| 0.97 | qkv bias/sig q 0.693 k 0.435 v 0.292 | const/sig q 0.99 k 0.70 v 0.58 | mlp0 |b|/sig 0.573
 3 |g1| 1.27 | qkv bias/sig q 0.433 k 0.295 v 0.208 | const/sig q 0.87 k 0.70 v 0.57 | mlp0 |b|/sig 0.839 | skip |b|/sig 0.179
 4 |g1| 1.05 | qkv bias/sig q 0.406 k 0.354 v 0.231 | const/sig q 0.62 k 0.52 v 0.44 | mlp0 |b|/sig 0.636
 5 |g1| 1.10 | qkv bias/sig q 0.326 k 0.270 v 0.181 | const/sig q 0.53 k 0.50 v 0.39 | mlp0 |b|/sig 0.554
 6 |g1| 1.13 | qkv bias/sig q 0.318 k 0.317 v 0.190 | const/sig q 0.42 k 0.40 v 0.30 | mlp0 |b|/sig 0.509
 7 |g1| 1.12 | qkv bias/sig q 0.353 k 0.369 v 0.179 | const/sig q 0.45 k 0.44 v 0.27 | mlp0 |b|/sig 0.472
 8 |g1| 1.16 | qkv bias/sig q 0.308 k 0.272 v 0.165 | const/sig q 0.39 k 0.36 v 0.23 | mlp0 |b|/sig 0.410
 9 |g1| 1.18 | qkv bias/sig q 0.237 k 0.196 v 0.148 | const/sig q 0.31 k 0.34 v 0.23 | mlp0 |b|/sig 0.378
10 |g1| 1.22 | qkv bias/sig q 0.198 k 0.180 v 0.123 | const/sig q 0.32 k 0.29 v 0.22 | mlp0 |b|/sig 0.318
11 |g1| 1.21 | qkv bias/sig q 0.201 k 0.163 v 0.126 | const/sig q 0.34 k 0.38 v 0.28 | mlp0 |b|/sig 0.324
12 |g1| 1.21 | qkv bias/sig q 0.199 k 0.145 v 0.112 | const/sig q 0.36 k 0.44 v 0.23 | mlp0 |b|/sig 0.314
13 |g1| 1.23 | qkv bias/sig q 0.252 k 0.173 v 0.107 | const/sig q 0.47 k 0.55 v 0.33 | mlp0 |b|/sig 0.328
14 |g1| 1.22 | qkv bias/sig q 0.292 k 0.204 v 0.092 | const/sig q 0.41 k 0.47 v 0.24 | mlp0 |b|/sig 0.887 | skip |b|/sig 0.138
15 |g1| 1.04 | qkv bias/sig q 0.328 k 0.333 v 0.140 | const/sig q 0.87 k 1.05 v 0.57 | mlp0 |b|/sig 1.027
```

</details>

### Turn 99 · model

Block 1's bias-to-signal ratios (0.46 / 0.37 / 0.26) sit within the normal range. If its norm1 had been doubled, the natural ratios would have to be about twice that, larger than any block, so a scaling isn't supported. A few remaining corruption types would show up only in value distributions: clipping (many values piled at ±max), quantization, or saturation. I'll scan each tensor for values sitting exactly at its extremes, symmetric caps, and count-based oddities.

```python
import numpy as np
for k,v in W.items():
    a=v.ravel()
    if a.size<50: continue
    mx,mn=a.max(),a.min()
    nmx=(a==mx).sum(); nmn=(a==mn).sum()
    near=(np.abs(a)>=0.999*np.abs(a).max()).sum()
    sym=abs(mx+mn)<1e-7*max(abs(mx),1)
    if nmx>1 or nmn>1 or near>2 or sym:
        print(f"{k:45s} max {mx:.5g} (x{nmx}) min {mn:.5g} (x{nmn}) near-extreme {near} sym {sym}")
print("done")
```

<details><summary>Sandbox output of code run 99 (5 characters)</summary>

```
done
```

</details>

### Turn 100 · model

No clipping or saturation anywhere. One invertible bug class remains untested: swapping rel_pos_h and rel_pos_w within a block (or transposing kernel h/w axes). Most statistics are blind to it. Vertical and horizontal structure differ in both Kinetics and echo sector scans, so the learned h and w profiles may carry block-independent signatures. For blocks 4–14, which share table length 27, I'll correlate each block's h and w row-norm profiles with the median h and w profiles of the other blocks. A swapped block would match the opposite axis better.

```python
import numpy as np
bs=list(range(4,15))
prof={}
for b in bs:
    for k in "hw":
        n=np.linalg.norm(W[f"blocks.{b}.attn.rel_pos_{k}"],axis=1)[:26]
        prof[(b,k)]=(n-n.mean())/n.std()
for b in bs:
    others=[o for o in bs if o!=b]
    mh=np.mean([prof[(o,'h')] for o in others],0); mw=np.mean([prof[(o,'w')] for o in others],0)
    c=lambda x,y: np.corrcoef(x,y)[0,1]
    print(f"{b:2d} h~meanH {c(prof[(b,'h')],mh):+.2f} h~meanW {c(prof[(b,'h')],mw):+.2f} | w~meanW {c(prof[(b,'w')],mw):+.2f} w~meanH {c(prof[(b,'w')],mh):+.2f}")
```

<details><summary>Sandbox output of code run 100 (671 characters)</summary>

```
 4 h~meanH +0.65 h~meanW +0.80 | w~meanW +0.70 w~meanH +0.68
 5 h~meanH -0.32 h~meanW -0.32 | w~meanW +0.41 w~meanH +0.36
 6 h~meanH +0.42 h~meanW +0.57 | w~meanW +0.47 w~meanH +0.31
 7 h~meanH +0.28 h~meanW +0.58 | w~meanW +0.42 w~meanH +0.16
 8 h~meanH +0.04 h~meanW +0.05 | w~meanW +0.59 w~meanH +0.46
 9 h~meanH +0.75 h~meanW +0.81 | w~meanW +0.51 w~meanH +0.50
10 h~meanH -0.01 h~meanW +0.07 | w~meanW +0.16 w~meanH +0.46
11 h~meanH -0.10 h~meanW +0.17 | w~meanW +0.79 w~meanH +0.72
12 h~meanH +0.44 h~meanW +0.60 | w~meanW +0.75 w~meanH +0.66
13 h~meanH +0.10 h~meanW +0.18 | w~meanW +0.26 w~meanH +0.49
14 h~meanH -0.17 h~meanW -0.07 | w~meanW +0.76 w~meanH +0.64
```

</details>

### Turn 101 · model

These row-norm profiles are shared across h and w, so they can't discriminate a swap. Taking stock: one family is only weakly verified, the pool norm parameters (gains). A gain replaced by noise or permuted would be invisible to most of my tests. The OV circuit gives a sign- and magnitude-sensitive check. Per channel (h,c), the OV contribution is gv_c·sv_c·⟨P col, V row⟩, and attention is consistently self-suppressing (negative OV trace). So the per-channel dot products should correlate with gv·sv. Through residual pooling the same holds for gq·sq with Q rows. I'll compute these for all blocks, plus a channel-shuffled null.

```python
import numpy as np
rng=np.random.default_rng(0)
for b in range(16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96; g1=W[p+"norm1.weight"]
    P=W[p+"attn.project.0.weight"]
    if P.shape[0]!=q.shape[1]: M=W[p+"project.weight"]*g1
    else: M=np.diag(g1)
    V=q[2*d:].reshape(H,96,-1); Q=q[:d].reshape(H,96,-1)
    Pc=P.reshape(-1,H,96)
    dv=np.array([[Pc[:,h,c]@(M@V[h,c]) for c in range(96)] for h in range(H)])
    dq=np.array([[Pc[:,h,c]@(M@Q[h,c]) for c in range(96)] for h in range(H)])
    gv=W[p+"attn.pool_v.norm_act.0.weight"]*W[p+"attn.pool_v.pool.weight"].reshape(96,27).sum(1)
    gq=W[p+"attn.pool_q.norm_act.0.weight"]*W[p+"attn.pool_q.pool.weight"].reshape(96,27).sum(1)
    cv=np.corrcoef(dv.mean(0),gv)[0,1]; cq=np.corrcoef(dq.mean(0),gq)[0,1]
    nullv=np.mean([abs(np.corrcoef(dv.mean(0),rng.permutation(gv))[0,1]) for _ in range(50)])
    sv=np.mean(np.sign(dv*gv[None,:])<0)
    print(f"{b:2d} corr(dot_V, gv*sv) {cv:+.2f} (null|.| {nullv:.2f}) frac neg {sv:.2f} | corr(dot_Q, gq*sq) {cq:+.2f}")
```

<details><summary>Sandbox output of code run 101 (1,344 characters)</summary>

```
 0 corr(dot_V, gv*sv) -0.88 (null|.| 0.09) frac neg 0.98 | corr(dot_Q, gq*sq) -0.29
 1 corr(dot_V, gv*sv) -0.64 (null|.| 0.09) frac neg 0.68 | corr(dot_Q, gq*sq) +0.19
 2 corr(dot_V, gv*sv) -0.80 (null|.| 0.09) frac neg 0.85 | corr(dot_Q, gq*sq) +0.51
 3 corr(dot_V, gv*sv) +0.22 (null|.| 0.08) frac neg 0.43 | corr(dot_Q, gq*sq) -0.14
 4 corr(dot_V, gv*sv) -0.67 (null|.| 0.08) frac neg 0.78 | corr(dot_Q, gq*sq) -0.13
 5 corr(dot_V, gv*sv) -0.64 (null|.| 0.08) frac neg 0.69 | corr(dot_Q, gq*sq) -0.02
 6 corr(dot_V, gv*sv) -0.85 (null|.| 0.08) frac neg 0.75 | corr(dot_Q, gq*sq) -0.05
 7 corr(dot_V, gv*sv) -0.77 (null|.| 0.09) frac neg 0.80 | corr(dot_Q, gq*sq) +0.07
 8 corr(dot_V, gv*sv) -0.81 (null|.| 0.07) frac neg 0.70 | corr(dot_Q, gq*sq) -0.11
 9 corr(dot_V, gv*sv) -0.67 (null|.| 0.09) frac neg 0.77 | corr(dot_Q, gq*sq) -0.05
10 corr(dot_V, gv*sv) -0.48 (null|.| 0.09) frac neg 0.64 | corr(dot_Q, gq*sq) +0.34
11 corr(dot_V, gv*sv) -0.82 (null|.| 0.09) frac neg 0.75 | corr(dot_Q, gq*sq) +0.34
12 corr(dot_V, gv*sv) -0.44 (null|.| 0.08) frac neg 0.67 | corr(dot_Q, gq*sq) +0.72
13 corr(dot_V, gv*sv) -0.48 (null|.| 0.09) frac neg 0.58 | corr(dot_Q, gq*sq) -0.21
14 corr(dot_V, gv*sv) -0.07 (null|.| 0.08) frac neg 0.52 | corr(dot_Q, gq*sq) +0.01
15 corr(dot_V, gv*sv) -0.30 (null|.| 0.09) frac neg 0.59 | corr(dot_Q, gq*sq) +0.02
```

</details>

### Turn 102 · model

This is a clear outlier. In every block the per-channel OV dot products correlate strongly and negatively with gv·sv (−0.44 to −0.88; shuffled null ≈0.09). Block 3 is the exception at +0.22, with only 43% of channels showing the self-suppressing sign. Block 3's V→P directional pairing is fine (0.73), so P, S, and V are intact. The suspect is block 3's pool_v gain path: the norm weight gv or the kernel DC gain sv. I'll separate the two factors and compare with neighbouring blocks.

```python
import numpy as np
from scipy.stats import spearmanr
for b in [1,2,3,4,5]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96; g1=W[p+"norm1.weight"]
    P=W[p+"attn.project.0.weight"]
    M=W[p+"project.weight"]*g1 if P.shape[0]!=q.shape[1] else np.diag(g1)
    V=q[2*d:].reshape(H,96,-1); Pc=P.reshape(-1,H,96)
    dv=np.array([[Pc[:,h,c]@(M@V[h,c]) for c in range(96)] for h in range(H)]).mean(0)
    gv=W[p+"attn.pool_v.norm_act.0.weight"]; K=W[p+"attn.pool_v.pool.weight"].reshape(96,27); sv=K.sum(1); kc=K[:,13]
    print(b,"corr dot~gv %+.2f dot~sv %+.2f dot~center %+.2f dot~gv*sv %+.2f dot~gv*center %+.2f | frac gv>0 %.2f, frac sv>0 %.2f"%(
        np.corrcoef(dv,gv)[0,1],np.corrcoef(dv,sv)[0,1],np.corrcoef(dv,kc)[0,1],np.corrcoef(dv,gv*sv)[0,1],np.corrcoef(dv,gv*kc)[0,1],(gv>0).mean(),(sv>0).mean()))
```

<details><summary>Sandbox output of code run 102 (595 characters)</summary>

```
1 corr dot~gv +0.07 dot~sv -0.68 dot~center -0.37 dot~gv*sv -0.64 dot~gv*center -0.45 | frac gv>0 0.85, frac sv>0 0.51
2 corr dot~gv +0.14 dot~sv -0.76 dot~center -0.46 dot~gv*sv -0.80 dot~gv*center -0.48 | frac gv>0 0.92, frac sv>0 0.50
3 corr dot~gv +0.07 dot~sv +0.17 dot~center +0.56 dot~gv*sv +0.22 dot~gv*center +0.65 | frac gv>0 0.98, frac sv>0 0.66
4 corr dot~gv -0.18 dot~sv -0.70 dot~center -0.55 dot~gv*sv -0.67 dot~gv*center -0.44 | frac gv>0 0.98, frac sv>0 0.56
5 corr dot~gv +0.01 dot~sv -0.62 dot~center -0.47 dot~gv*sv -0.64 dot~gv*center -0.40 | frac gv>0 0.98, frac sv>0 0.46
```

</details>

### Turn 103 · model

The sign flip is localized. In block 3 the OV dot product correlates +0.56 with the pool_v kernel's center tap, where blocks 1, 2, 4, and 5 show −0.37 to −0.55. gv is positive for 98% of channels, like every other LayerNorm gain, so gv wasn't negated.

Negating the pool_v kernel is functionally equivalent to negating V's weights and bias, because the depthwise conv has no bias and LayerNorm is odd. So the candidates are the kernel, or the V slices of qkv. I'll compute per-tap correlations between the OV dot and each of the 27 kernel taps in block 3 and its neighbours. A negated kernel would show the mirror image of the typical tap profile.

```python
import numpy as np
for b in [1,2,3,4,5,6]:
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96; g1=W[p+"norm1.weight"]
    P=W[p+"attn.project.0.weight"]
    M=W[p+"project.weight"]*g1 if P.shape[0]!=q.shape[1] else np.diag(g1)
    V=q[2*d:].reshape(H,96,-1); Pc=P.reshape(-1,H,96)
    dv=np.array([[Pc[:,h,c]@(M@V[h,c]) for c in range(96)] for h in range(H)]).mean(0)
    gv=W[p+"attn.pool_v.norm_act.0.weight"]; K=W[p+"attn.pool_v.pool.weight"].reshape(96,27)
    tc=np.array([np.corrcoef(dv*np.sign(gv),K[:,i])[0,1] for i in range(27)])
    print(b,"tap corr (t0|t1|t2):"); print(tc.reshape(3,9).round(2))
```

<details><summary>Sandbox output of code run 103 (1,170 characters)</summary>

```
1 tap corr (t0|t1|t2):
[[-0.06 -0.02  0.04 -0.07 -0.1   0.01 -0.   -0.15 -0.21]
 [-0.45 -0.49 -0.49 -0.52 -0.38 -0.44 -0.52 -0.48 -0.53]
 [ 0.04  0.01 -0.07 -0.06 -0.16 -0.06  0.01 -0.04 -0.09]]
2 tap corr (t0|t1|t2):
[[ 0.07  0.02 -0.15  0.08  0.2  -0.05 -0.22 -0.11 -0.23]
 [-0.69 -0.64 -0.82 -0.67 -0.39 -0.78 -0.81 -0.72 -0.82]
 [ 0.01  0.06 -0.34  0.03  0.04 -0.2  -0.15 -0.19 -0.27]]
3 tap corr (t0|t1|t2):
[[ 0.1  -0.07 -0.29 -0.11 -0.15 -0.13 -0.43 -0.14 -0.09]
 [-0.35 -0.28 -0.33 -0.19  0.56  0.49 -0.28  0.55  0.56]
 [-0.11 -0.3  -0.36 -0.39 -0.11 -0.04 -0.34 -0.1   0.11]]
4 tap corr (t0|t1|t2):
[[ 0.03  0.05 -0.1   0.06 -0.27 -0.07 -0.09 -0.3  -0.26]
 [-0.11 -0.41 -0.35 -0.35 -0.52 -0.58 -0.39 -0.56 -0.61]
 [ 0.04 -0.09 -0.07  0.04 -0.18 -0.26 -0.12 -0.21 -0.13]]
5 tap corr (t0|t1|t2):
[[ 0.12  0.07  0.02 -0.08 -0.01 -0.06 -0.07 -0.08 -0.19]
 [-0.16 -0.24 -0.27 -0.4  -0.36 -0.23 -0.22 -0.17 -0.01]
 [ 0.26 -0.07  0.06 -0.25 -0.02 -0.08 -0.1  -0.12 -0.1 ]]
6 tap corr (t0|t1|t2):
[[ 0.13  0.02  0.19  0.02 -0.03  0.04 -0.01  0.11 -0.03]
 [-0.32 -0.31 -0.22 -0.59 -0.75 -0.63 -0.5  -0.64 -0.51]
 [ 0.13  0.24  0.1   0.01  0.02  0.15  0.13  0.05  0.11]]
```

</details>

### Turn 104 · model

The tap profile is mixed rather than a clean mirror image. In block 3's middle temporal slice, the four "owned" taps (the bottom-right 2×2 that a stride-2 kernel favours) correlate positively (+0.49 to +0.56), while the other taps stay negative (−0.19 to −0.35). In neighbouring blocks all middle-slice taps are uniformly negative. So the anomaly is concentrated in the owned taps. To interpret it, I'll check how owned and non-owned taps covary across channels in each stride-2 V kernel. If they are normally same-signed, block 3's owned taps have their sign flipped relative to the rest.

```python
import numpy as np
own_idx=[1*9+4,1*9+5,1*9+7,1*9+8]
non_idx=[1*9+i for i in (0,1,2,3,6)]
for b in [1,2,3,4,5,6,7,8,9,10,11,12,13,14]:
    K=W[f"blocks.{b}.attn.pool_v.pool.weight"].reshape(96,27)
    o=K[:,own_idx].sum(1); n=K[:,non_idx].sum(1)
    t0=K[:,0:9].sum(1); t2=K[:,18:27].sum(1)
    print(f"{b:2d} corr(owned, non-owned t1) {np.corrcoef(o,n)[0,1]:+.2f} | corr(owned,t0) {np.corrcoef(o,t0)[0,1]:+.2f} corr(owned,t2) {np.corrcoef(o,t2)[0,1]:+.2f} | mean owned {o.mean():+.3f} non {n.mean():+.3f}")
```

<details><summary>Sandbox output of code run 104 (1,540 characters)</summary>

```
 1 corr(owned, non-owned t1) +0.60 | corr(owned,t0) -0.12 corr(owned,t2) -0.15 | mean owned +0.015 non -0.050
 2 corr(owned, non-owned t1) +0.88 | corr(owned,t0) +0.10 corr(owned,t2) +0.07 | mean owned -0.040 non -0.038
 3 corr(owned, non-owned t1) -0.08 | corr(owned,t0) -0.27 corr(owned,t2) -0.20 | mean owned +0.024 non -0.014
 4 corr(owned, non-owned t1) +0.64 | corr(owned,t0) -0.06 corr(owned,t2) -0.10 | mean owned -0.027 non +0.017
 5 corr(owned, non-owned t1) -0.28 | corr(owned,t0) -0.26 corr(owned,t2) -0.25 | mean owned +0.001 non -0.040
 6 corr(owned, non-owned t1) +0.49 | corr(owned,t0) -0.23 corr(owned,t2) -0.23 | mean owned +0.069 non +0.028
 7 corr(owned, non-owned t1) -0.09 | corr(owned,t0) -0.17 corr(owned,t2) -0.30 | mean owned +0.052 non -0.024
 8 corr(owned, non-owned t1) +0.42 | corr(owned,t0) -0.23 corr(owned,t2) -0.36 | mean owned +0.018 non -0.052
 9 corr(owned, non-owned t1) -0.04 | corr(owned,t0) -0.42 corr(owned,t2) -0.40 | mean owned +0.137 non -0.029
10 corr(owned, non-owned t1) +0.44 | corr(owned,t0) -0.49 corr(owned,t2) +0.09 | mean owned -0.018 non -0.051
11 corr(owned, non-owned t1) +0.18 | corr(owned,t0) -0.10 corr(owned,t2) -0.61 | mean owned -0.135 non -0.052
12 corr(owned, non-owned t1) -0.14 | corr(owned,t0) -0.50 corr(owned,t2) -0.17 | mean owned -0.102 non +0.060
13 corr(owned, non-owned t1) +0.25 | corr(owned,t0) -0.43 corr(owned,t2) -0.33 | mean owned -0.090 non -0.012
14 corr(owned, non-owned t1) -0.44 | corr(owned,t0) -0.04 corr(owned,t2) -0.50 | mean owned +0.079 non -0.036
```

</details>

### Turn 105 · model

Owned/non-owned tap covariance varies naturally (block 3's −0.08 resembles blocks 5, 7, and 9), so block 3's kernel shape isn't unusual by itself. What matters is the sign of the dot product against the owned taps, the dominant effective gain of a stride-2 kernel. I'll tabulate correlations of the OV dot with the owned-tap sum, the non-owned-tap sum, and the total kernel sum for every block. That shows how unique block 3's positive owned-tap relation is.

```python
import numpy as np
own_idx=[13,14,16,17]; non_idx=[9,10,11,12,15]
for b in range(16):
    p=f"blocks.{b}."
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; H=d//96; g1=W[p+"norm1.weight"]
    P=W[p+"attn.project.0.weight"]
    M=W[p+"project.weight"]*g1 if P.shape[0]!=q.shape[1] else np.diag(g1)
    V=q[2*d:].reshape(H,96,-1); Pc=P.reshape(-1,H,96)
    dv=np.array([[Pc[:,h,c]@(M@V[h,c]) for c in range(96)] for h in range(H)]).mean(0)
    gv=W[p+"attn.pool_v.norm_act.0.weight"]; K=W[p+"attn.pool_v.pool.weight"].reshape(96,27)*np.sign(gv)[:,None]
    print(f"{b:2d} corr(dot, owned) {np.corrcoef(dv,K[:,own_idx].sum(1))[0,1]:+.2f}  corr(dot, nonowned) {np.corrcoef(dv,K[:,non_idx].sum(1))[0,1]:+.2f}  corr(dot,center) {np.corrcoef(dv,K[:,13])[0,1]:+.2f} corr(dot,sum) {np.corrcoef(dv,K.sum(1))[0,1]:+.2f}")
```

<details><summary>Sandbox output of code run 105 (1,552 characters)</summary>

```
 0 corr(dot, owned) -0.21  corr(dot, nonowned) -0.41  corr(dot,center) +0.01 corr(dot,sum) -0.91
 1 corr(dot, owned) -0.58  corr(dot, nonowned) -0.65  corr(dot,center) -0.38 corr(dot,sum) -0.67
 2 corr(dot, owned) -0.79  corr(dot, nonowned) -0.81  corr(dot,center) -0.40 corr(dot,sum) -0.74
 3 corr(dot, owned) +0.61  corr(dot, nonowned) -0.46  corr(dot,center) +0.56 corr(dot,sum) +0.19
 4 corr(dot, owned) -0.61  corr(dot, nonowned) -0.43  corr(dot,center) -0.52 corr(dot,sum) -0.66
 5 corr(dot, owned) -0.19  corr(dot, nonowned) -0.39  corr(dot,center) -0.36 corr(dot,sum) -0.54
 6 corr(dot, owned) -0.72  corr(dot, nonowned) -0.56  corr(dot,center) -0.76 corr(dot,sum) -0.70
 7 corr(dot, owned) -0.80  corr(dot, nonowned) +0.01  corr(dot,center) -0.82 corr(dot,sum) -0.56
 8 corr(dot, owned) -0.50  corr(dot, nonowned) -0.50  corr(dot,center) -0.63 corr(dot,sum) -0.55
 9 corr(dot, owned) -0.68  corr(dot, nonowned) -0.03  corr(dot,center) -0.69 corr(dot,sum) -0.53
10 corr(dot, owned) -0.64  corr(dot, nonowned) -0.60  corr(dot,center) -0.79 corr(dot,sum) -0.38
11 corr(dot, owned) -0.73  corr(dot, nonowned) -0.13  corr(dot,center) -0.73 corr(dot,sum) -0.68
12 corr(dot, owned) -0.74  corr(dot, nonowned) +0.08  corr(dot,center) -0.74 corr(dot,sum) -0.32
13 corr(dot, owned) -0.70  corr(dot, nonowned) -0.30  corr(dot,center) -0.69 corr(dot,sum) -0.38
14 corr(dot, owned) +0.11  corr(dot, nonowned) -0.32  corr(dot,center) +0.16 corr(dot,sum) -0.23
15 corr(dot, owned) +0.73  corr(dot, nonowned) -0.40  corr(dot,center) +0.76 corr(dot,sum) -0.33
```

</details>

### Turn 106 · model

Block 15 shows the same pattern (owned +0.73, center +0.76), so positive center correlation also occurs naturally. That weakens block 3 as a unique anomaly. A single negated tensor in block 3's V path can't produce block 3's mixed profile anyway. Before setting this aside, I'll rule out a negated skip projection S3 directly. Stage-1's massive channel 93 is strongly negative (biases −3 to −6), while stage-2's channel 101 is strongly positive (biases +2 to +6). With S3[101,93] = −0.52, the mapping is sign-consistent only if block 3's norm1 gain at channel 93 is positive. I'll check that, and the analogous sign chain for blocks 1 and 14.

```python
import numpy as np
print("b3 norm1 w[93] %.3f b[93] %.3f"%(W["blocks.3.norm1.weight"][93],W["blocks.3.norm1.bias"][93]))
print("b3 S[101,93] %.3f S[381,93] %.3f skp_b[101] %.2f skp_b[381] %.2f"%(W["blocks.3.project.weight"][101,93],W["blocks.3.project.weight"][381,93],W["blocks.3.project.bias"][101],W["blocks.3.project.bias"][381]))
print("stage1 ch93 writers: b1 mlp3_b %.2f b2 mlp3_b %.2f b1 skp_b %.2f; stage2 ch101 writers b3 mlp3_b %.2f proj_b %.2f"%(W["blocks.1.mlp.3.bias"][93],W["blocks.2.mlp.3.bias"][93],W["blocks.1.project.bias"][93],W["blocks.3.mlp.3.bias"][101],W["blocks.3.attn.project.0.bias"][101]))
# block 14 analog
print("b14 norm1 w[101] %.3f, S14[378,101] %.3f S14[732,101] %.3f skp_b[378] %.2f [732] %.2f; b14 mlp3_b[378] %.2f [732] %.2f"%(W["blocks.14.norm1.weight"][101],W["blocks.14.project.weight"][378,101],W["blocks.14.project.weight"][732,101],W["blocks.14.project.bias"][378],W["blocks.14.project.bias"][732],W["blocks.14.mlp.3.bias"][378],W["blocks.14.mlp.3.bias"][732]))
print("b1 norm1 w[19],w[88]",W["blocks.1.norm1.weight"][[19,88]].round(3))
```

<details><summary>Sandbox output of code run 106 (380 characters)</summary>

```
b3 norm1 w[93] 0.212 b[93] 1.602
b3 S[101,93] -0.520 S[381,93] -0.229 skp_b[101] 2.26 skp_b[381] 3.19
stage1 ch93 writers: b1 mlp3_b -4.69 b2 mlp3_b -6.31 b1 skp_b -3.06; stage2 ch101 writers b3 mlp3_b 3.55 proj_b 1.91
b14 norm1 w[101] 0.070, S14[378,101] 0.357 S14[732,101] 0.977 skp_b[378] -9.47 [732] 2.31; b14 mlp3_b[378] -8.83 [732] 0.89
b1 norm1 w[19],w[88] [-0.157  1.292]
```

</details>

### Turn 107 · model

S3's sign chain is consistent: stage-1's negative channel 93 maps through S3[101,93] = −0.52, with norm1 gain +0.21, onto stage-2's positive channel 101, matching its +2.26 skip bias. So the skip isn't negated, and block 3's OV pattern, like block 15's, stays unexplained but isn't attributable to one tensor.

I'll return to block 2's MLP with one more empirical check. If init-scale "lazy" units arise naturally in this model, other blocks should have some too. I'll count units with init-scale row norms, and units whose in/out cosine is at random level, in every block.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}."
    w0=W[p+"mlp.0.weight"]; w3=W[p+"mlp.3.weight"]; b0=W[p+"mlp.0.bias"]
    rn=np.linalg.norm(w0,axis=1); cn=np.linalg.norm(w3,axis=0)
    init_rn=0.02*np.sqrt(w0.shape[1]); init_cn=0.02*np.sqrt(w3.shape[0])
    small=rn<2*init_rn
    print(f"{b:2d} din {w0.shape[1]} init-row-norm {init_rn:.2f} | min row {rn.min():.2f} | #rows<2x init {small.sum()} of {len(rn)} | min col {cn.min():.2f} (init {init_cn:.2f}) | bias of small {b0[small].mean() if small.any() else float('nan'):.3f}")
```

<details><summary>Sandbox output of code run 107 (1,893 characters)</summary>

```
 0 din 96 init-row-norm 0.20 | min row 0.30 | #rows<2x init 29 of 384 | min col 0.32 (init 0.20) | bias of small -0.040
 1 din 192 init-row-norm 0.28 | min row 1.02 | #rows<2x init 0 of 768 | min col 0.86 (init 0.28) | bias of small nan
 2 din 192 init-row-norm 0.28 | min row 0.24 | #rows<2x init 572 of 768 | min col 0.26 (init 0.28) | bias of small -0.015
 3 din 384 init-row-norm 0.39 | min row 1.37 | #rows<2x init 0 of 1536 | min col 1.18 (init 0.39) | bias of small nan
 4 din 384 init-row-norm 0.39 | min row 1.42 | #rows<2x init 0 of 1536 | min col 1.30 (init 0.39) | bias of small nan
 5 din 384 init-row-norm 0.39 | min row 1.49 | #rows<2x init 0 of 1536 | min col 1.40 (init 0.39) | bias of small nan
 6 din 384 init-row-norm 0.39 | min row 1.49 | #rows<2x init 0 of 1536 | min col 1.43 (init 0.39) | bias of small nan
 7 din 384 init-row-norm 0.39 | min row 1.53 | #rows<2x init 0 of 1536 | min col 1.52 (init 0.39) | bias of small nan
 8 din 384 init-row-norm 0.39 | min row 1.52 | #rows<2x init 0 of 1536 | min col 1.62 (init 0.39) | bias of small nan
 9 din 384 init-row-norm 0.39 | min row 1.48 | #rows<2x init 0 of 1536 | min col 1.62 (init 0.39) | bias of small nan
10 din 384 init-row-norm 0.39 | min row 1.40 | #rows<2x init 0 of 1536 | min col 1.62 (init 0.39) | bias of small nan
11 din 384 init-row-norm 0.39 | min row 1.41 | #rows<2x init 0 of 1536 | min col 1.61 (init 0.39) | bias of small nan
12 din 384 init-row-norm 0.39 | min row 1.46 | #rows<2x init 0 of 1536 | min col 1.54 (init 0.39) | bias of small nan
13 din 384 init-row-norm 0.39 | min row 1.46 | #rows<2x init 0 of 1536 | min col 1.67 (init 0.39) | bias of small nan
14 din 768 init-row-norm 0.55 | min row 1.92 | #rows<2x init 0 of 3072 | min col 2.01 (init 0.55) | bias of small nan
15 din 768 init-row-norm 0.55 | min row 1.87 | #rows<2x init 0 of 3072 | min col 2.09 (init 0.55) | bias of small nan
```

</details>

### Turn 108 · model

Block 0 also has 29 near-init-scale units (bias ≈ −0.04), so lazy units aren't unique to block 2. If block 0's small units also show random in/out pairing and near-zero bias, block 2's 572 units are the same natural phenomenon at larger scale. I'll compare their statistics side by side.

```python
import numpy as np
from scipy.stats import kurtosis
for b in [0,2]:
    p=f"blocks.{b}."
    w0=W[p+"mlp.0.weight"]; w3=W[p+"mlp.3.weight"]; b0=W[p+"mlp.0.bias"]; g2=W[p+"norm2.weight"]
    rn=np.linalg.norm(w0,axis=1); din=w0.shape[1]
    print(b,"row norm pct",np.percentile(rn,[0,5,10,25,50,75,100]).round(2))
    small=rn<2*0.02*np.sqrt(din)
    A=w0*g2; cos=(A*w3.T).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(w3,axis=0)
    print("   small n %d: elem std %.4f kurt %.2f | in/out cos mean %.3f std %.3f (random sd %.3f) | bias mean %.3f std %.3f"%(small.sum(),w0[small].std(),kurtosis(w0[small].ravel()),cos[small].mean(),cos[small].std(),1/np.sqrt(din),b0[small].mean(),b0[small].std()))
    print("   big: in/out cos mean %.3f std %.3f bias mean %.3f"%(cos[~small].mean(),cos[~small].std(),b0[~small].mean()))
```

<details><summary>Sandbox output of code run 108 (469 characters)</summary>

```
0 row norm pct [0.3  0.37 0.44 0.83 0.94 1.04 1.45]
   small n 29: elem std 0.0365 kurt -0.05 | in/out cos mean -0.028 std 0.095 (random sd 0.102) | bias mean -0.040 std 0.150
   big: in/out cos mean -0.326 std 0.201 bias mean -0.494
2 row norm pct [0.24 0.26 0.27 0.28 0.29 1.15 1.89]
   small n 572: elem std 0.0206 kurt -0.01 | in/out cos mean -0.021 std 0.074 (random sd 0.072) | bias mean -0.015 std 0.137
   big: in/out cos mean -0.188 std 0.204 bias mean -0.747
```

</details>

### Turn 109 · model

Block 0's lazy units have the identical signature: Gaussian, random in/out pairing, bias ≈0 with std 0.15. Lazy units are therefore a natural feature of this model, and block 2 is cleared.

The remaining weakly verified families are pool norm parameters, qkv biases, the class token, and rel_pos columns. A rel_pos column c multiplies q_c, so column norms anti-correlate with |gq| (typically −0.3 to −0.5 in early and mid blocks). Earlier I noticed block 1 is odd: its rel_pos_t columns follow gq (−0.41) but rel_pos_h/w don't (+0.09), and t vs h/w column profiles are uncorrelated (+0.04). I'll examine block 1's rel_pos column structure table by table, next to its neighbours.

```python
import numpy as np
from scipy.stats import spearmanr
for b in [0,1,2,3,4]:
    p=f"blocks.{b}.attn."
    rh=np.linalg.norm(W[p+"rel_pos_h"],axis=0); rw=np.linalg.norm(W[p+"rel_pos_w"],axis=0); rt=np.linalg.norm(W[p+"rel_pos_t"],axis=0)
    gq=np.abs(W[p+"pool_q.norm_act.0.weight"]); q=W[p+"qkv.weight"]; d=q.shape[0]//3; H=d//96
    qn=np.linalg.norm(q[:d].reshape(H,96,-1),axis=2).mean(0); Kq=np.linalg.norm(W[p+"pool_q.pool.weight"].reshape(96,27),axis=1)
    r=lambda a,b_: spearmanr(a,b_).correlation
    print(b,"h~w %.2f h~t %.2f w~t %.2f | gq: h %.2f w %.2f t %.2f | qn: h %.2f w %.2f t %.2f | Kq: h %.2f w %.2f t %.2f"%(r(rh,rw),r(rh,rt),r(rw,rt),r(gq,rh),r(gq,rw),r(gq,rt),r(qn,rh),r(qn,rw),r(qn,rt),r(Kq,rh),r(Kq,rw),r(Kq,rt)))
```

<details><summary>Sandbox output of code run 109 (585 characters)</summary>

```
0 h~w 0.64 h~t 0.42 w~t 0.38 | gq: h -0.40 w -0.50 t -0.40 | qn: h 0.29 w 0.29 t -0.05 | Kq: h 0.27 w 0.27 t 0.05
1 h~w 0.28 h~t 0.02 w~t 0.06 | gq: h -0.04 w 0.15 t -0.41 | qn: h 0.04 w 0.15 t -0.19 | Kq: h -0.14 w -0.09 t -0.05
2 h~w 0.43 h~t 0.25 w~t 0.33 | gq: h -0.53 w -0.31 t -0.48 | qn: h -0.05 w -0.09 t -0.12 | Kq: h -0.20 w -0.23 t -0.10
3 h~w 0.43 h~t 0.07 w~t 0.23 | gq: h -0.46 w -0.09 t -0.24 | qn: h 0.23 w -0.07 t 0.04 | Kq: h -0.28 w -0.39 t -0.22
4 h~w 0.20 h~t 0.34 w~t 0.17 | gq: h -0.40 w -0.19 t -0.34 | qn: h -0.34 w -0.16 t -0.15 | Kq: h -0.27 w -0.09 t -0.10
```

</details>

### Turn 110 · model

Block 1 has a distinctive pattern. Its rel_pos_h and rel_pos_w column norms are unrelated to gq (−0.04, +0.15) and to rel_pos_t (0.02, 0.06), but still correlate with each other (0.28). Meanwhile rel_pos_t matches gq normally (−0.41). That's what a common column permutation applied to the h and w tables only would produce. The row structure is intact (the unused row 54 is still small), so a reshape is ruled out. Before searching for a permutation, I need a channel-level reference. I'll check whether, in normal blocks, column c of rel_pos_h resembles column c of rel_pos_w (and of rel_pos_t) more than other columns do.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
def colcos(A,B):
    A=A-A.mean(0); B=B-B.mean(0)
    A=A/np.linalg.norm(A,axis=0); B=B/np.linalg.norm(B,axis=0); return A.T@B
for b in range(15):
    p=f"blocks.{b}.attn."
    H_=W[p+"rel_pos_h"]; W_=W[p+"rel_pos_w"]; T_=W[p+"rel_pos_t"]
    C=colcos(H_,W_); own=np.diag(C)
    rank=(C<own[:,None]).mean(1)
    r,c=linear_sum_assignment(-C)
    # h vs t: different lengths; use the central 15 rows of h? compare via abs-profile not meaningful; skip
    print(f"{b:2d} h-w same-channel cos mean {own.mean():+.3f} | rank {rank.mean():.3f} | hungarian identity {(c==np.arange(96)).sum()}/96")
```

<details><summary>Sandbox output of code run 110 (1,126 characters)</summary>

```
 0 h-w same-channel cos mean +0.108 | rank 0.606 | hungarian identity 9/96
 1 h-w same-channel cos mean +0.147 | rank 0.639 | hungarian identity 5/96
 2 h-w same-channel cos mean +0.180 | rank 0.651 | hungarian identity 15/96
 3 h-w same-channel cos mean +0.227 | rank 0.679 | hungarian identity 6/96
 4 h-w same-channel cos mean +0.053 | rank 0.541 | hungarian identity 2/96
 5 h-w same-channel cos mean +0.081 | rank 0.560 | hungarian identity 5/96
 6 h-w same-channel cos mean +0.083 | rank 0.562 | hungarian identity 5/96
 7 h-w same-channel cos mean -0.087 | rank 0.416 | hungarian identity 2/96
 8 h-w same-channel cos mean +0.175 | rank 0.622 | hungarian identity 3/96
 9 h-w same-channel cos mean +0.057 | rank 0.548 | hungarian identity 2/96
10 h-w same-channel cos mean +0.077 | rank 0.564 | hungarian identity 0/96
11 h-w same-channel cos mean +0.050 | rank 0.551 | hungarian identity 0/96
12 h-w same-channel cos mean +0.154 | rank 0.626 | hungarian identity 4/96
13 h-w same-channel cos mean +0.149 | rank 0.656 | hungarian identity 4/96
14 h-w same-channel cos mean +0.165 | rank 0.681 | hungarian identity 4/96
```

</details>

### Turn 111 · model

Block 7 stands out. Column c of rel_pos_h and column c of rel_pos_w are positively related in 14 of 15 blocks (mean same-channel cos +0.05 to +0.23), but in block 7 the relation is negative (−0.087, rank 0.416 < 0.5). Negating one of the two tables would turn that into a normal +0.087 / 0.584. To decide which table (if either) is flipped, I need a sign prior. The constant part of the query, the pool_q norm bias bq, produces a content-independent positional bias f(d) = bq·R[d]. Attention generally favours nearby positions, so f should peak near the same-location offset. I'll compute these profiles for every table.

```python
import numpy as np
for b in range(15):
    p=f"blocks.{b}.attn."
    bq=W[p+"pool_q.norm_act.0.bias"]
    out=f"{b:2d}"
    for k in "hwt":
        R=W[p+f"rel_pos_{k}"]; f=R@bq
        L=len(f)
        if k=="t": c=7
        elif b==0: c=48
        elif b in (1,): c=26
        elif b==2: c=24
        else: c=12 if b!=3 else 13
        loc=f[max(c-1,0):c+3]
        z=(f[c:c+2].mean()-np.median(f))/f.std()
        out+=f" | {k}: z(center) {z:+.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 111 (990 characters)</summary>

```
 0 | h: z(center) +0.97 | w: z(center) +1.34 | t: z(center) -0.28
 1 | h: z(center) +1.74 | w: z(center) +1.94 | t: z(center) +2.31
 2 | h: z(center) +0.94 | w: z(center) +0.58 | t: z(center) +0.55
 3 | h: z(center) +2.25 | w: z(center) +1.98 | t: z(center) -1.46
 4 | h: z(center) -1.00 | w: z(center) -1.91 | t: z(center) +0.06
 5 | h: z(center) +1.44 | w: z(center) +1.02 | t: z(center) -1.47
 6 | h: z(center) +2.30 | w: z(center) -0.29 | t: z(center) -1.57
 7 | h: z(center) -1.58 | w: z(center) -0.33 | t: z(center) +2.32
 8 | h: z(center) +0.74 | w: z(center) -0.94 | t: z(center) +0.30
 9 | h: z(center) -2.32 | w: z(center) -0.64 | t: z(center) +1.72
10 | h: z(center) -0.34 | w: z(center) +0.27 | t: z(center) +1.25
11 | h: z(center) -0.75 | w: z(center) -2.45 | t: z(center) -1.14
12 | h: z(center) +0.89 | w: z(center) -0.01 | t: z(center) -0.34
13 | h: z(center) -0.66 | w: z(center) -0.04 | t: z(center) -0.83
14 | h: z(center) +0.18 | w: z(center) -0.01 | t: z(center) +1.01
```

</details>

### Turn 112 · model

Those positional-bias profiles have no consistent sign across blocks, so they can't arbitrate. The block-7 hint (h–w same-channel cos −0.087, rank 0.416) is roughly 2–3σ from the other blocks and could be a negated table. A sharper sign test uses the zero-offset rows. For each table, the "same location" row R[center] is a 96-vector over q channels. If channels have a shared preference for attending to the same location, these vectors should correlate positively across h, w, and t. A negated table would flip its correlations with both others. I'll compute this for every block.

```python
import numpy as np
for b in range(15):
    p=f"blocks.{b}.attn."
    if b==0: c=48
    elif b==1: c=26
    elif b==2: c=24
    elif b==3: c=13
    else: c=12
    Rh=W[p+"rel_pos_h"]; Rw=W[p+"rel_pos_w"]; Rt=W[p+"rel_pos_t"]
    hc=Rh[c:c+2].mean(0)-Rh.mean(0); wc=Rw[c:c+2].mean(0)-Rw.mean(0); tc=Rt[7]-Rt.mean(0)
    # also full-table cross: mean over all row pairs at same relative offset (h vs w same index)
    L=min(Rh.shape[0],Rw.shape[0])
    rowcorr=np.mean([np.corrcoef(Rh[i],Rw[i])[0,1] for i in range(L)])
    print(f"{b:2d} center rows: h~w {np.corrcoef(hc,wc)[0,1]:+.2f} h~t {np.corrcoef(hc,tc)[0,1]:+.2f} w~t {np.corrcoef(wc,tc)[0,1]:+.2f} | same-index row corr h~w {rowcorr:+.3f}")
```

<details><summary>Sandbox output of code run 112 (1,185 characters)</summary>

```
 0 center rows: h~w +0.67 h~t -0.01 w~t +0.04 | same-index row corr h~w +0.149
 1 center rows: h~w +0.24 h~t +0.15 w~t +0.16 | same-index row corr h~w +0.143
 2 center rows: h~w +0.44 h~t -0.05 w~t +0.25 | same-index row corr h~w +0.171
 3 center rows: h~w +0.25 h~t -0.22 w~t -0.12 | same-index row corr h~w +0.238
 4 center rows: h~w +0.01 h~t -0.37 w~t +0.10 | same-index row corr h~w +0.039
 5 center rows: h~w -0.13 h~t -0.23 w~t +0.01 | same-index row corr h~w +0.076
 6 center rows: h~w +0.05 h~t -0.07 w~t -0.16 | same-index row corr h~w +0.146
 7 center rows: h~w -0.36 h~t -0.14 w~t +0.08 | same-index row corr h~w -0.031
 8 center rows: h~w +0.16 h~t -0.16 w~t -0.17 | same-index row corr h~w +0.164
 9 center rows: h~w -0.00 h~t -0.05 w~t -0.06 | same-index row corr h~w +0.039
10 center rows: h~w +0.11 h~t +0.03 w~t +0.27 | same-index row corr h~w +0.162
11 center rows: h~w -0.13 h~t +0.42 w~t -0.12 | same-index row corr h~w +0.063
12 center rows: h~w +0.65 h~t +0.03 w~t +0.05 | same-index row corr h~w +0.193
13 center rows: h~w +0.50 h~t +0.02 w~t +0.09 | same-index row corr h~w +0.176
14 center rows: h~w +0.40 h~t +0.12 w~t +0.05 | same-index row corr h~w +0.225
```

</details>

### Turn 113 · model

Block 7 shows the same inversion in a second statistic. Its zero-offset rows give h~w = −0.36, and its same-index row correlation (−0.031) is the only negative value; the others range from +0.04 to +0.24. Both statistics essentially measure the elementwise agreement of the h and w tables, so I'll quantify that directly. I'll double-centre each table (remove row and column means), take the elementwise h–w correlation in every block, and build a null from mismatched-block pairs of the same geometry.

```python
import numpy as np
def dc(R):
    R=R-R.mean(0,keepdims=True); R=R-R.mean(1,keepdims=True); return R
vals={}
for b in range(15):
    p=f"blocks.{b}.attn."
    Rh=dc(W[p+"rel_pos_h"]); Rw=dc(W[p+"rel_pos_w"])
    vals[b]=np.corrcoef(Rh.ravel(),Rw.ravel())[0,1]
print("own h~w elementwise:",{b:round(v,3) for b,v in vals.items()})
null=[]
bs=list(range(4,14))
for a in bs:
    for c in bs:
        if a!=c:
            null.append(np.corrcoef(dc(W[f"blocks.{a}.attn.rel_pos_h"]).ravel(),dc(W[f"blocks.{c}.attn.rel_pos_w"]).ravel())[0,1])
null=np.array(null); print("null (cross-block, blocks 4-13) mean %.3f std %.3f min %.3f max %.3f"%(null.mean(),null.std(),null.min(),null.max()))
```

<details><summary>Sandbox output of code run 113 (429 characters)</summary>

```
own h~w elementwise: {0: np.float64(0.214), 1: np.float64(0.137), 2: np.float64(0.182), 3: np.float64(0.192), 4: np.float64(0.01), 5: np.float64(0.017), 6: np.float64(0.113), 7: np.float64(-0.085), 8: np.float64(0.154), 9: np.float64(0.033), 10: np.float64(0.12), 11: np.float64(0.046), 12: np.float64(0.2), 13: np.float64(0.162), 14: np.float64(0.239)}
null (cross-block, blocks 4-13) mean -0.004 std 0.032 min -0.096 max 0.089
```

</details>

### Turn 114 · model

Block 7's double-centred h–w correlation (−0.085) is the only negative own value; own values otherwise run +0.01 to +0.24. Against the cross-block null (sd 0.032) it is −2.7σ, but the null's own extremes reach −0.096, so on its own this isn't conclusive. A more structural check: per-row h–w correlations across offsets d. In normal blocks the agreement should concentrate at particular offsets, likely near the centre. A negated table would mirror the whole profile, whereas a near-zero natural block would just look flat.

```python
import numpy as np
def dc(R):
    R=R-R.mean(0,keepdims=True); R=R-R.mean(1,keepdims=True); return R
np.set_printoptions(linewidth=220)
for b in range(4,14):
    Rh=dc(W[f"blocks.{b}.attn.rel_pos_h"]); Rw=dc(W[f"blocks.{b}.attn.rel_pos_w"])
    pr=np.array([np.corrcoef(Rh[i],Rw[i])[0,1] for i in range(26)])
    print(f"{b:2d}",pr.round(2))
```

<details><summary>Sandbox output of code run 114 (1,610 characters)</summary>

```
 4 [ 0.11  0.09  0.05  0.19  0.25 -0.07  0.06  0.03 -0.18 -0.01  0.05  0.01  0.    0.07  0.1  -0.07 -0.03 -0.02 -0.02  0.01  0.03 -0.1  -0.18 -0.2  -0.   -0.05]
 5 [ 0.08  0.21 -0.04 -0.02 -0.08 -0.24 -0.11 -0.1   0.08  0.15  0.07  0.14 -0.1  -0.1   0.05  0.17 -0.02 -0.14  0.02 -0.07 -0.   -0.09  0.09  0.01  0.18  0.2 ]
 6 [ 0.09  0.2   0.17  0.35  0.18  0.11 -0.02  0.11 -0.07  0.08  0.19  0.09  0.02  0.06  0.15  0.18  0.09  0.29  0.13  0.12  0.01 -0.03  0.2   0.18 -0.02  0.23]
 7 [ 0.19  0.2  -0.   -0.03 -0.05 -0.01 -0.12 -0.21 -0.03  0.01 -0.02 -0.04 -0.28 -0.38 -0.25 -0.08  0.01  0.05  0.03 -0.2  -0.1  -0.11 -0.04  0.09  0.04 -0.06]
 8 [ 0.41  0.22  0.31  0.05  0.1   0.01  0.22  0.16  0.07  0.2   0.12  0.16  0.13  0.14  0.32  0.38  0.2   0.21  0.04  0.01  0.1  -0.09  0.05  0.19  0.   -0.06]
 9 [ 0.18 -0.09  0.03 -0.07  0.06  0.1  -0.13 -0.04  0.07  0.26 -0.    0.03 -0.01  0.04  0.07  0.13 -0.01 -0.18  0.03  0.15  0.02 -0.05 -0.09  0.05  0.09  0.06]
10 [ 0.21  0.37  0.27  0.38  0.06  0.02 -0.06 -0.03 -0.03  0.05  0.09  0.06  0.08  0.14  0.21  0.5   0.28  0.16  0.14  0.21 -0.2  -0.07 -0.03 -0.02 -0.06  0.04]
11 [ 0.18  0.13 -0.05  0.28 -0.08 -0.16  0.12 -0.04  0.09  0.03  0.09 -0.01 -0.06 -0.15  0.21  0.12 -0.    0.07  0.32 -0.2   0.11  0.25  0.26  0.1  -0.02 -0.22]
12 [ 0.07  0.21 -0.03  0.05  0.1   0.34  0.06  0.04  0.04  0.03  0.07  0.39  0.4   0.68  0.53  0.39 -0.08  0.03  0.18  0.17  0.23 -0.13  0.07  0.15  0.26 -0.3 ]
13 [ 0.08  0.03  0.1   0.15 -0.    0.04  0.24  0.08  0.22  0.11  0.1   0.19  0.27  0.56  0.36  0.1   0.11  0.18  0.06  0.24  0.19  0.19  0.19  0.08 -0.02  0.14]
```

</details>

### Turn 115 · model

Block 7's inversion appears only at the central offsets (rows 12–14: −0.28, −0.38, −0.25). Its edge rows stay positive, as in every block. A negated table would flip all rows, so negation is not supported. Block 11 also shows mild negative centre values, so this may be natural variation; I won't act on it.

The remaining weakly verified tensors are the qkv biases. Block 0's bias was flagged with kurtosis 23.9. I'll look at per-section bias statistics and their largest entries across blocks, to see whether any section has outliers inconsistent with the rest of the model.

```python
import numpy as np
from scipy.stats import kurtosis
for b in range(16):
    qb=W[f"blocks.{b}.attn.qkv.bias"]; d=qb.shape[0]//3; H=d//96
    out=f"{b:2d}"
    for i,n in enumerate("qkv"):
        s=qb[i*d:(i+1)*d]; o=np.argsort(-np.abs(s))[:3]
        out+=f" | {n}: std {s.std():.2f} kurt {kurtosis(s):5.1f} top {[(int(j%96),round(float(s[j]),2)) for j in o]}"
    print(out)
```

<details><summary>Sandbox output of code run 115 (3,262 characters)</summary>

```
 0 | q: std 0.29 kurt  16.4 top [(43, 1.72), (21, -1.23), (61, 1.09)] | k: std 0.61 kurt  13.2 top [(26, -3.2), (61, 2.53), (38, 2.47)] | v: std 0.26 kurt  14.4 top [(21, -1.63), (93, 0.66), (38, -0.64)]
 1 | q: std 0.69 kurt   5.8 top [(0, 3.38), (86, 2.82), (86, 2.41)] | k: std 0.52 kurt   3.1 top [(86, -2.41), (89, -1.69), (78, -1.68)] | v: std 0.41 kurt   7.1 top [(7, -2.01), (53, -1.88), (0, 1.8)]
 2 | q: std 0.83 kurt  11.7 top [(78, -5.33), (62, 3.4), (29, -3.05)] | k: std 0.52 kurt   3.7 top [(81, 2.28), (72, -2.22), (32, 1.86)] | v: std 0.36 kurt  14.8 top [(32, -2.64), (67, 1.64), (30, 0.72)]
 3 | q: std 0.69 kurt   3.6 top [(64, 3.69), (68, 2.6), (74, 2.48)] | k: std 0.44 kurt   2.7 top [(64, -1.8), (89, -1.72), (74, 1.71)] | v: std 0.32 kurt   4.9 top [(26, -1.99), (11, -1.57), (27, 1.1)]
 4 | q: std 0.75 kurt   5.9 top [(82, 4.2), (80, -3.5), (80, -3.32)] | k: std 0.63 kurt   2.5 top [(41, -2.64), (80, -2.62), (27, -2.17)] | v: std 0.43 kurt   4.2 top [(80, -2.13), (80, -2.04), (92, -1.85)]
 5 | q: std 0.61 kurt   5.8 top [(64, 3.7), (52, 2.98), (64, 2.55)] | k: std 0.49 kurt   1.9 top [(48, 2.03), (39, 1.82), (52, -1.75)] | v: std 0.34 kurt  19.4 top [(64, -2.57), (64, -2.55), (64, -2.25)]
 6 | q: std 0.63 kurt   5.9 top [(4, 3.56), (87, -3.02), (87, -2.67)] | k: std 0.61 kurt   2.2 top [(13, -2.74), (71, 2.43), (92, 2.35)] | v: std 0.38 kurt   6.7 top [(87, -2.1), (87, 1.99), (24, 1.84)]
 7 | q: std 0.69 kurt   7.8 top [(85, 4.85), (85, 2.57), (60, 2.41)] | k: std 0.71 kurt   1.5 top [(85, 3.5), (69, 2.21), (40, 1.94)] | v: std 0.35 kurt   5.9 top [(21, 2.07), (21, -1.82), (21, -1.48)]
 8 | q: std 0.62 kurt   7.5 top [(24, 3.5), (13, 3.03), (72, -2.78)] | k: std 0.54 kurt   1.3 top [(13, 2.19), (54, 1.93), (20, -1.71)] | v: std 0.34 kurt  12.5 top [(13, 2.11), (13, -2.07), (13, 1.97)]
 9 | q: std 0.49 kurt   9.1 top [(37, 2.94), (37, 2.7), (37, 2.44)] | k: std 0.39 kurt   0.6 top [(34, 1.34), (27, 1.23), (95, -1.15)] | v: std 0.31 kurt  20.6 top [(77, 2.26), (77, 2.11), (2, -1.93)]
10 | q: std 0.42 kurt  19.9 top [(49, 3.14), (49, 3.13), (49, 2.56)] | k: std 0.37 kurt   0.5 top [(20, -1.27), (31, -1.23), (2, 1.08)] | v: std 0.26 kurt  26.4 top [(49, -2.08), (49, -1.93), (49, -1.9)]
11 | q: std 0.42 kurt  13.6 top [(34, -2.85), (34, -2.66), (34, 2.28)] | k: std 0.33 kurt   0.4 top [(9, 1.17), (72, 0.97), (53, -0.95)] | v: std 0.26 kurt  42.7 top [(34, -2.64), (34, -2.24), (34, -1.76)]
12 | q: std 0.42 kurt  16.0 top [(52, 2.77), (52, 2.73), (52, 2.65)] | k: std 0.29 kurt   1.0 top [(26, -1.33), (26, -1.04), (26, -0.84)] | v: std 0.24 kurt  44.8 top [(52, 2.04), (52, 1.98), (52, 1.95)]
13 | q: std 0.54 kurt  14.4 top [(70, 4.2), (70, 3.47), (70, 2.56)] | k: std 0.36 kurt   0.7 top [(9, 1.41), (90, 1.12), (90, 1.06)] | v: std 0.23 kurt  19.7 top [(70, -1.76), (70, -1.59), (70, -1.51)]
14 | q: std 0.62 kurt   0.5 top [(41, 2.18), (86, -2.02), (55, -1.95)] | k: std 0.41 kurt   1.2 top [(93, -1.85), (93, 1.5), (86, -1.41)] | v: std 0.19 kurt   1.9 top [(36, 1.14), (36, -0.88), (44, -0.63)]
15 | q: std 0.89 kurt  -0.1 top [(52, -2.83), (44, -2.67), (52, -2.6)] | k: std 0.89 kurt   1.3 top [(48, -3.38), (52, -3.34), (48, -3.21)] | v: std 0.37 kurt   0.7 top [(78, -1.38), (30, 1.35), (93, -1.32)]
```

</details>

### Turn 116 · model

A natural pattern emerges in blocks 5–13. In both the q and v sections, the largest bias sits at the same head-dim channel in every head, and that channel is the "dead" one with near-zero pool norm gains (e.g., 64, 87, 13, 49, 34, 52, 70). Such a channel works as a normalization register: its large constant shifts the LayerNorm statistics while contributing no output. Block 14 lacks this concentration (q kurtosis 0.5). I'll check, per block, the q- and v-bias magnitude at the minimum-|gq| and minimum-|gv| channels.

```python
import numpy as np
for b in range(16):
    p=f"blocks.{b}.attn."
    qb=W[p+"qkv.bias"]; d=qb.shape[0]//3; H=d//96
    bq=qb[:d].reshape(H,96); bv=qb[2*d:].reshape(H,96); bk=qb[d:2*d].reshape(H,96)
    gq=np.abs(W[p+"pool_q.norm_act.0.weight"]); gv=np.abs(W[p+"pool_v.norm_act.0.weight"]); gk=np.abs(W[p+"pool_k.norm_act.0.weight"])
    cq=np.argmin(gq); cv=np.argmin(gv); ck=np.argmin(gk)
    rq=np.abs(bq).mean(0); rv=np.abs(bv).mean(0); rk=np.abs(bk).mean(0)
    print(f"{b:2d} q: min|gq| ch {cq} ({gq[cq]:.3f}) |bq| there {rq[cq]:.2f} rank {int((rq>rq[cq]).sum())} ; argmax|bq| ch {np.argmax(rq)} | v: min|gv| ch {cv} ({gv[cv]:.3f}) |bv| {rv[cv]:.2f} rank {int((rv>rv[cv]).sum())} ; argmax|bv| {np.argmax(rv)} | k: min|gk| ch {ck} ({gk[ck]:.3f}) |bk| rank {int((rk>rk[ck]).sum())}")
```

<details><summary>Sandbox output of code run 116 (2,726 characters)</summary>

```
 0 q: min|gq| ch 29 (0.033) |bq| there 0.33 rank 6 ; argmax|bq| ch 43 | v: min|gv| ch 73 (0.103) |bv| 0.42 rank 4 ; argmax|bv| 21 | k: min|gk| ch 75 (0.098) |bk| rank 41
 1 q: min|gq| ch 9 (0.002) |bq| there 0.06 rank 92 ; argmax|bq| ch 86 | v: min|gv| ch 18 (0.002) |bv| 0.10 rank 82 ; argmax|bv| 73 | k: min|gk| ch 45 (0.056) |bk| rank 75
 2 q: min|gq| ch 81 (0.051) |bq| there 1.28 rank 7 ; argmax|bq| ch 78 | v: min|gv| ch 25 (0.004) |bv| 0.08 rank 87 ; argmax|bv| 32 | k: min|gk| ch 24 (0.008) |bk| rank 51
 3 q: min|gq| ch 28 (0.014) |bq| there 0.66 rank 18 ; argmax|bq| ch 74 | v: min|gv| ch 13 (0.008) |bv| 0.30 rank 20 ; argmax|bv| 26 | k: min|gk| ch 76 (0.369) |bk| rank 94
 4 q: min|gq| ch 11 (0.010) |bq| there 0.17 rank 87 ; argmax|bq| ch 82 | v: min|gv| ch 61 (0.010) |bv| 0.47 rank 10 ; argmax|bv| 80 | k: min|gk| ch 70 (0.191) |bk| rank 76
 5 q: min|gq| ch 39 (0.017) |bq| there 0.60 rank 18 ; argmax|bq| ch 64 | v: min|gv| ch 64 (0.183) |bv| 2.28 rank 0 ; argmax|bv| 64 | k: min|gk| ch 89 (0.072) |bk| rank 91
 6 q: min|gq| ch 38 (0.024) |bq| there 0.15 rank 91 ; argmax|bq| ch 87 | v: min|gv| ch 87 (0.003) |bv| 1.63 rank 0 ; argmax|bv| 87 | k: min|gk| ch 94 (0.069) |bk| rank 37
 7 q: min|gq| ch 25 (0.091) |bq| there 1.08 rank 5 ; argmax|bq| ch 85 | v: min|gv| ch 27 (0.011) |bv| 1.05 rank 1 ; argmax|bv| 21 | k: min|gk| ch 48 (0.159) |bk| rank 65
 8 q: min|gq| ch 72 (0.019) |bq| there 1.59 rank 3 ; argmax|bq| ch 3 | v: min|gv| ch 74 (0.077) |bv| 0.47 rank 2 ; argmax|bv| 13 | k: min|gk| ch 70 (0.242) |bk| rank 72
 9 q: min|gq| ch 47 (0.027) |bq| there 0.30 rank 33 ; argmax|bq| ch 37 | v: min|gv| ch 2 (0.335) |bv| 1.02 rank 1 ; argmax|bv| 77 | k: min|gk| ch 89 (0.068) |bk| rank 77
10 q: min|gq| ch 17 (0.013) |bq| there 0.21 rank 53 ; argmax|bq| ch 49 | v: min|gv| ch 6 (0.026) |bv| 0.72 rank 1 ; argmax|bv| 49 | k: min|gk| ch 32 (0.156) |bk| rank 73
11 q: min|gq| ch 11 (0.084) |bq| there 1.06 rank 1 ; argmax|bq| ch 34 | v: min|gv| ch 34 (0.178) |bv| 2.01 rank 0 ; argmax|bv| 34 | k: min|gk| ch 81 (0.019) |bk| rank 71
12 q: min|gq| ch 52 (0.003) |bq| there 2.69 rank 0 ; argmax|bq| ch 52 | v: min|gv| ch 52 (0.254) |bv| 1.95 rank 0 ; argmax|bv| 52 | k: min|gk| ch 13 (0.233) |bk| rank 2
13 q: min|gq| ch 70 (0.033) |bq| there 3.14 rank 0 ; argmax|bq| ch 70 | v: min|gv| ch 70 (0.640) |bv| 1.50 rank 0 ; argmax|bv| 70 | k: min|gk| ch 32 (0.363) |bk| rank 17
14 q: min|gq| ch 80 (0.016) |bq| there 0.16 rank 89 ; argmax|bq| ch 29 | v: min|gv| ch 36 (0.032) |bv| 0.54 rank 0 ; argmax|bv| 36 | k: min|gk| ch 93 (0.046) |bk| rank 0
15 q: min|gq| ch 64 (0.167) |bq| there 1.17 rank 10 ; argmax|bq| ch 52 | v: min|gv| ch 64 (0.128) |bv| 0.49 rank 3 ; argmax|bv| 93 | k: min|gk| ch 43 (0.424) |bk| rank 3
```

</details>

### Turn 117 · model

That pattern isn't crisp enough to use. One untested invariant remains: head-specific pairing between Q and K. A head permutation in only one section would leave all norm and kernel tests intact. Head-specific Q–K pairing should still show up in the per-channel row-norm deviation profiles, the same way V↔P pairing did. I'll compute the head×head matrix of Q vs K and K vs V head-specific profile correlations in every multi-head block, and check whether the best assignment is the identity.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
for b in range(1,16):
    q=W[f"blocks.{b}.attn.qkv.weight"]; d=q.shape[0]//3; H=d//96
    prof=[np.linalg.norm(q[i*d:(i+1)*d].reshape(H,96,-1),axis=2) for i in range(3)]
    dev=[x-x.mean(0) for x in prof]
    out=f"{b:2d}"
    for a,c,nm in [(0,1,"QK"),(1,2,"KV"),(0,2,"QV")]:
        C=np.array([[np.corrcoef(dev[a][i],dev[c][j])[0,1] for j in range(H)] for i in range(H)])
        r,cc=linear_sum_assignment(-C)
        out+=f" | {nm} assign {cc} diag {np.diag(C).mean():+.2f} off {C[~np.eye(H,dtype=bool)].mean():+.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 117 (2,004 characters)</summary>

```
 1 | QK assign [0 1] diag +0.11 off -0.11 | KV assign [0 1] diag +0.20 off -0.20 | QV assign [1 0] diag -0.11 off +0.11
 2 | QK assign [0 1] diag +0.03 off -0.03 | KV assign [0 1] diag +0.38 off -0.38 | QV assign [0 1] diag +0.15 off -0.15
 3 | QK assign [0 1 2 3] diag +0.19 off -0.06 | KV assign [0 1 2 3] diag +0.09 off -0.03 | QV assign [2 1 3 0] diag +0.09 off -0.03
 4 | QK assign [0 1 3 2] diag +0.06 off -0.02 | KV assign [3 1 0 2] diag -0.03 off +0.01 | QV assign [2 3 1 0] diag -0.12 off +0.04
 5 | QK assign [1 0 2 3] diag +0.14 off -0.04 | KV assign [0 2 1 3] diag +0.02 off -0.01 | QV assign [1 3 0 2] diag -0.14 off +0.05
 6 | QK assign [3 1 0 2] diag +0.03 off -0.01 | KV assign [1 3 2 0] diag +0.10 off -0.03 | QV assign [2 0 3 1] diag -0.22 off +0.07
 7 | QK assign [0 1 3 2] diag +0.04 off -0.01 | KV assign [1 2 0 3] diag -0.04 off +0.01 | QV assign [3 2 0 1] diag -0.08 off +0.03
 8 | QK assign [0 3 1 2] diag +0.04 off -0.01 | KV assign [0 3 1 2] diag +0.04 off -0.01 | QV assign [1 2 3 0] diag -0.19 off +0.06
 9 | QK assign [0 1 2 3] diag +0.14 off -0.05 | KV assign [1 0 2 3] diag +0.09 off -0.03 | QV assign [3 0 2 1] diag -0.05 off +0.02
10 | QK assign [2 1 0 3] diag +0.12 off -0.04 | KV assign [2 1 3 0] diag -0.06 off +0.02 | QV assign [3 0 1 2] diag -0.02 off +0.01
11 | QK assign [0 1 2 3] diag +0.19 off -0.06 | KV assign [1 2 3 0] diag -0.04 off +0.01 | QV assign [1 2 0 3] diag -0.10 off +0.03
12 | QK assign [0 1 2 3] diag +0.22 off -0.07 | KV assign [3 0 1 2] diag -0.10 off +0.03 | QV assign [3 0 1 2] diag -0.19 off +0.06
13 | QK assign [0 1 2 3] diag +0.29 off -0.10 | KV assign [3 1 2 0] diag +0.05 off -0.02 | QV assign [0 3 1 2] diag -0.12 off +0.04
14 | QK assign [0 1 2 7 4 5 3 6] diag +0.20 off -0.03 | KV assign [7 1 4 2 3 5 6 0] diag +0.06 off -0.01 | QV assign [7 1 5 2 3 4 0 6] diag +0.02 off -0.00
15 | QK assign [0 1 2 3 4 5 6 7] diag +0.17 off -0.02 | KV assign [6 5 1 0 2 4 7 3] diag +0.01 off -0.00 | QV assign [2 7 3 4 5 0 1 6] diag -0.03 off +0.00
```

</details>

### Turn 118 · model

The Q–K and K–V head-profile matrices are too noisy to judge. Looking back at the directional kernel ratios, though, there is a cross-block regularity. In 10 of 11 stride-2 blocks, the K/V kernels are more asymmetric left/right (w) than up/down (h). Block 6 is reversed (k: up/dn 0.70 vs l/r 0.99; v: 0.70 vs 0.88). An h↔w transposition of block 6's K/V kernels would also make them agree with block 6's own rel_pos asymmetry (w > h). I'll quantify the anisotropy per channel for every K/V kernel: the fraction of channels with stronger w- than h-asymmetry, and the overall h/w centroids.

```python
import numpy as np
for b in range(1,15):
    out=f"{b:2d}"
    for n in "kv":
        K=W[f"blocks.{b}.attn.pool_{n}.pool.weight"].reshape(96,3,3,3)**2
        eh=K.sum((1,3)); ew=K.sum((1,2))   # (96,3) energy by h index / w index
        ah=(eh[:,2]-eh[:,0])/(eh.sum(1)); aw=(ew[:,2]-ew[:,0])/(ew.sum(1))
        # also mirror-symmetry: energy at corners etc
        out+=f" | {n}: mean asym h {ah.mean():+.3f} w {aw.mean():+.3f} frac(w>h) {(aw>ah).mean():.2f}"
    print(out)
```

<details><summary>Sandbox output of code run 118 (1,386 characters)</summary>

```
 1 | k: mean asym h +0.092 w +0.034 frac(w>h) 0.44 | v: mean asym h +0.121 w +0.119 frac(w>h) 0.50
 2 | k: mean asym h +0.073 w +0.120 frac(w>h) 0.57 | v: mean asym h +0.122 w +0.134 frac(w>h) 0.56
 3 | k: mean asym h +0.358 w +0.394 frac(w>h) 0.55 | v: mean asym h +0.348 w +0.339 frac(w>h) 0.53
 4 | k: mean asym h +0.091 w +0.160 frac(w>h) 0.62 | v: mean asym h +0.131 w +0.178 frac(w>h) 0.65
 5 | k: mean asym h +0.343 w +0.454 frac(w>h) 0.69 | v: mean asym h +0.367 w +0.470 frac(w>h) 0.69
 6 | k: mean asym h +0.179 w +0.001 frac(w>h) 0.23 | v: mean asym h +0.218 w +0.040 frac(w>h) 0.25
 7 | k: mean asym h +0.089 w +0.272 frac(w>h) 0.70 | v: mean asym h +0.262 w +0.356 frac(w>h) 0.60
 8 | k: mean asym h -0.038 w +0.252 frac(w>h) 0.79 | v: mean asym h -0.042 w +0.354 frac(w>h) 0.95
 9 | k: mean asym h +0.184 w +0.285 frac(w>h) 0.62 | v: mean asym h +0.312 w +0.338 frac(w>h) 0.46
10 | k: mean asym h -0.099 w +0.246 frac(w>h) 0.85 | v: mean asym h -0.069 w +0.304 frac(w>h) 0.94
11 | k: mean asym h +0.132 w +0.228 frac(w>h) 0.66 | v: mean asym h +0.161 w +0.320 frac(w>h) 0.75
12 | k: mean asym h +0.171 w +0.257 frac(w>h) 0.62 | v: mean asym h +0.169 w +0.294 frac(w>h) 0.70
13 | k: mean asym h +0.188 w +0.267 frac(w>h) 0.65 | v: mean asym h +0.228 w +0.327 frac(w>h) 0.75
14 | k: mean asym h +0.043 w +0.013 frac(w>h) 0.47 | v: mean asym h +0.079 w +0.025 frac(w>h) 0.35
```

</details>

### Turn 119 · model

Block 6 is the only stage-2 block whose K/V kernels are h-asymmetric rather than w-asymmetric. Its values are h +0.18/+0.22, w ≈ 0.00/+0.04, frac(w>h) 0.23/0.25, against 0.6–0.95 elsewhere. Transposed, block 6 would read h ≈ 0, w ≈ +0.2, which matches blocks 8 and 10. I'll test the transposition directly by comparing block 6's average 3×3 energy maps (per temporal slice), as stored and transposed, with the average maps of the other stage-2 blocks. I'll run the same comparison for each other block as a calibration.

```python
import numpy as np
def emap(b,n):
    K=W[f"blocks.{b}.attn.pool_{n}.pool.weight"].reshape(96,3,3,3)**2
    m=K.mean(0); return m/m.sum()
for n in "kv":
    ref=np.mean([emap(b,n) for b in range(4,14) if b!=6],0)
    print(n,"reference energy map (t1):\n",ref[1].round(3))
    print(n,"block6 map (t1):\n",emap(6,n)[1].round(3))
    for b in range(4,14):
        others=np.mean([emap(o,n) for o in range(4,14) if o!=b],0)
        m=emap(b,n); mt=m.transpose(0,2,1)
        c=np.corrcoef(m.ravel(),others.ravel())[0,1]; ct=np.corrcoef(mt.ravel(),others.ravel())[0,1]
        print(f"  {n} block {b:2d}: corr with others {c:+.3f} | transposed {ct:+.3f}")
```

<details><summary>Sandbox output of code run 119 (1,516 characters)</summary>

```
k reference energy map (t1):
 [[0.022 0.047 0.053]
 [0.018 0.102 0.122]
 [0.02  0.089 0.136]]
k block6 map (t1):
 [[0.031 0.042 0.027]
 [0.068 0.142 0.056]
 [0.051 0.188 0.061]]
  k block  4: corr with others +0.720 | transposed +0.683
  k block  5: corr with others +0.595 | transposed +0.577
  k block  6: corr with others +0.647 | transposed +0.811
  k block  7: corr with others +0.954 | transposed +0.892
  k block  8: corr with others +0.796 | transposed +0.697
  k block  9: corr with others +0.953 | transposed +0.932
  k block 10: corr with others +0.575 | transposed +0.426
  k block 11: corr with others +0.977 | transposed +0.929
  k block 12: corr with others +0.806 | transposed +0.787
  k block 13: corr with others +0.639 | transposed +0.615
v reference energy map (t1):
 [[0.019 0.058 0.063]
 [0.019 0.106 0.125]
 [0.023 0.108 0.148]]
v block6 map (t1):
 [[0.035 0.065 0.034]
 [0.048 0.143 0.064]
 [0.054 0.207 0.084]]
  v block  4: corr with others +0.882 | transposed +0.854
  v block  5: corr with others +0.702 | transposed +0.683
  v block  6: corr with others +0.766 | transposed +0.819
  v block  7: corr with others +0.961 | transposed +0.907
  v block  8: corr with others +0.862 | transposed +0.757
  v block  9: corr with others +0.958 | transposed +0.926
  v block 10: corr with others +0.735 | transposed +0.586
  v block 11: corr with others +0.979 | transposed +0.899
  v block 12: corr with others +0.875 | transposed +0.813
  v block 13: corr with others +0.719 | transposed +0.709
```

</details>

### Turn 120 · model

Block 6 is the only block where the transposed energy map matches the other blocks better than the stored one (K: 0.81 vs 0.65; V: 0.82 vs 0.77). For every other block the stored orientation wins. However, stored and transposed versions each match the reference's "both bottom and right heavy" shape only partially, so the evidence is moderate. If a bug transposed block 6's pooling kernels, pool_q might be affected too. Its stride-1 kernels are nearly isotropic, so I'll test with a finer per-tap correlation against the other blocks' average q-kernel map, stored vs transposed, for every block.

```python
import numpy as np
def emap(b,n,sq=True):
    K=W[f"blocks.{b}.attn.pool_{n}.pool.weight"].reshape(96,3,3,3)
    K=K**2 if sq else np.abs(K)
    m=K.mean(0); return m/m.sum()
for sq in (True,False):
    print("energy" if sq else "abs")
    for b in range(4,14):
        others=np.mean([emap(o,'q',sq) for o in range(4,14) if o!=b],0)
        m=emap(b,'q',sq); mt=m.transpose(0,2,1)
        # remove the dominant center to focus on off-center structure
        mask=np.ones((3,3,3),bool); mask[1,1,1]=False
        c=np.corrcoef(m[mask],others[mask])[0,1]; ct=np.corrcoef(mt[mask],others[mask])[0,1]
        print(f"  q block {b:2d}: corr {c:+.3f} transposed {ct:+.3f}")
```

<details><summary>Sandbox output of code run 120 (891 characters)</summary>

```
energy
  q block  4: corr +0.937 transposed +0.732
  q block  5: corr +0.975 transposed +0.683
  q block  6: corr +0.984 transposed +0.707
  q block  7: corr +0.960 transposed +0.754
  q block  8: corr +0.975 transposed +0.708
  q block  9: corr +0.958 transposed +0.581
  q block 10: corr +0.952 transposed +0.577
  q block 11: corr +0.974 transposed +0.614
  q block 12: corr +0.923 transposed +0.580
  q block 13: corr +0.897 transposed +0.446
abs
  q block  4: corr +0.914 transposed +0.782
  q block  5: corr +0.961 transposed +0.701
  q block  6: corr +0.967 transposed +0.732
  q block  7: corr +0.942 transposed +0.768
  q block  8: corr +0.957 transposed +0.697
  q block  9: corr +0.947 transposed +0.551
  q block 10: corr +0.928 transposed +0.562
  q block 11: corr +0.931 transposed +0.537
  q block 12: corr +0.802 transposed +0.368
  q block 13: corr +0.822 transposed +0.346
```

</details>

### Turn 121 · model

pool_q kernels have a strong, consistent orientation in every block (stored ≈0.90–0.98 vs transposed 0.35–0.78), and block 6's pool_q is correctly oriented (0.984). So a transposition, if any, involves only K and V. Before treating block 6's K/V as transposed, I'll redo the K/V comparison more robustly, masking the dominant center tap and using both energy and absolute maps, to see whether block 6 still uniquely prefers the transposed orientation.

```python
import numpy as np
def emap(b,n,sq=True):
    K=W[f"blocks.{b}.attn.pool_{n}.pool.weight"].reshape(96,3,3,3)
    K=K**2 if sq else np.abs(K)
    m=K.mean(0); return m/m.sum()
mask=np.ones((3,3,3),bool); mask[1,1,1]=False
for n in "kv":
    for sq in (True,False):
        line=f"{n} {'energy' if sq else 'abs   '}:"
        for b in range(1,15):
            pool=[o for o in range(1,15) if o!=b]
            others=np.mean([emap(o,n,sq) for o in pool],0)
            m=emap(b,n,sq); mt=m.transpose(0,2,1)
            c=np.corrcoef(m[mask],others[mask])[0,1]; ct=np.corrcoef(mt[mask],others[mask])[0,1]
            line+=f" {b}:{c:.2f}/{ct:.2f}"
        print(line)
```

<details><summary>Sandbox output of code run 121 (732 characters)</summary>

```
k energy: 1:0.78/0.82 2:0.79/0.76 3:0.94/0.94 4:0.86/0.81 5:0.77/0.76 6:0.62/0.73 7:0.98/0.92 8:0.73/0.67 9:0.98/0.96 10:0.47/0.35 11:0.96/0.93 12:0.79/0.76 13:0.58/0.56 14:0.37/0.36
k abs   : 1:0.74/0.79 2:0.78/0.77 3:0.94/0.94 4:0.91/0.84 5:0.87/0.85 6:0.70/0.82 7:0.96/0.88 8:0.82/0.72 9:0.96/0.93 10:0.55/0.41 11:0.97/0.92 12:0.73/0.68 13:0.58/0.55 14:0.40/0.37
v energy: 1:0.82/0.83 2:0.81/0.81 3:0.95/0.95 4:0.94/0.91 5:0.82/0.81 6:0.76/0.76 7:0.98/0.93 8:0.83/0.74 9:0.97/0.93 10:0.68/0.55 11:0.97/0.89 12:0.85/0.78 13:0.64/0.64 14:0.43/0.35
v abs   : 1:0.83/0.84 2:0.82/0.81 3:0.96/0.95 4:0.96/0.92 5:0.89/0.87 6:0.83/0.84 7:0.98/0.90 8:0.88/0.75 9:0.95/0.91 10:0.72/0.56 11:0.95/0.85 12:0.81/0.73 13:0.54/0.53 14:0.49/0.38
```

</details>

### Turn 122 · model

With the centre tap masked, block 6's K kernel still prefers the transposed orientation (0.62 → 0.73), but its V kernel is indifferent (0.76/0.76), and block 1's K slightly prefers transposed too. So a transposition isn't established, and the anisotropy could be natural block-to-block variation. I won't act on it.

Since the hurt tasks are motion-sensitive, I'll strengthen the temporal consistency test, which was the cleanest coupling so far. The rel_pos_t asymmetry should track δk − δq, where δk and δq are the temporal centroids of the key and query pooling kernels, not just the key centroid. Including δq lets me check blocks where key kernels alone were too symmetric to judge.

```python
import numpy as np
def tcent(K):
    e=(K.reshape(96,3,3,3)**2).sum((0,2,3)); return (e*np.array([-1,0,1])).sum()/e.sum()
rows=[]
for b in range(15):
    p=f"blocks.{b}.attn."
    dq=tcent(W[p+"pool_q.pool.weight"]); dk=0.5*(tcent(W[p+"pool_k.pool.weight"])+tcent(W[p+"pool_v.pool.weight"]))
    n=np.linalg.norm(W[p+"rel_pos_t"],axis=1)
    asym=(n[8]-n[6])/(n[8]+n[6])
    # signed profile approach: centroid of rel_pos_t row norms around center
    win=np.arange(4,11); pr=n[win]-n[win].min(); com=(pr*(win-7)).sum()/pr.sum()
    rows.append((b,dq,dk,dk-dq,asym,com))
    print(f"{b:2d} dq {dq:+.3f} dk {dk:+.3f} dk-dq {dk-dq:+.3f} | rel_t asym(past-fut) {asym:+.3f} com {com:+.3f}")
r=np.array(rows); print("corr(dk-dq, asym) %.2f corr(dk, asym) %.2f corr(dk-dq, com) %.2f"%(np.corrcoef(r[:,3],r[:,4])[0,1],np.corrcoef(r[:,2],r[:,4])[0,1],np.corrcoef(r[:,3],r[:,5])[0,1]))
```

<details><summary>Sandbox output of code run 122 (1,220 characters)</summary>

```
 0 dq -0.034 dk -0.513 dk-dq -0.479 | rel_t asym(past-fut) -0.283 com -0.819
 1 dq -0.002 dk +0.009 dk-dq +0.011 | rel_t asym(past-fut) -0.092 com -0.063
 2 dq +0.040 dk +0.004 dk-dq -0.035 | rel_t asym(past-fut) +0.056 com +0.135
 3 dq -0.003 dk +0.007 dk-dq +0.010 | rel_t asym(past-fut) -0.069 com -0.123
 4 dq +0.014 dk -0.008 dk-dq -0.022 | rel_t asym(past-fut) -0.034 com -0.131
 5 dq +0.009 dk -0.009 dk-dq -0.018 | rel_t asym(past-fut) -0.030 com -0.038
 6 dq -0.005 dk -0.006 dk-dq -0.001 | rel_t asym(past-fut) -0.015 com -0.165
 7 dq +0.007 dk -0.002 dk-dq -0.008 | rel_t asym(past-fut) +0.030 com -0.013
 8 dq -0.006 dk +0.002 dk-dq +0.007 | rel_t asym(past-fut) -0.059 com -0.216
 9 dq -0.010 dk -0.017 dk-dq -0.007 | rel_t asym(past-fut) -0.090 com +0.106
10 dq -0.001 dk -0.142 dk-dq -0.141 | rel_t asym(past-fut) -0.087 com -0.534
11 dq -0.020 dk +0.016 dk-dq +0.036 | rel_t asym(past-fut) -0.036 com -0.034
12 dq -0.009 dk -0.215 dk-dq -0.206 | rel_t asym(past-fut) -0.139 com -0.864
13 dq -0.028 dk -0.015 dk-dq +0.013 | rel_t asym(past-fut) -0.025 com +0.205
14 dq -0.030 dk +0.055 dk-dq +0.085 | rel_t asym(past-fut) +0.055 com -0.085
corr(dk-dq, asym) 0.84 corr(dk, asym) 0.87 corr(dk-dq, com) 0.82
```

</details>

### Turn 123 · model

The temporal coupling is confirmed across the whole model (corr(δk − δq, rel_pos_t asymmetry) = 0.84), so nothing temporal is reversed. I'll apply the improved centre-of-mass version of this coupling to the spatial axes in blocks 4–13 (same geometry, same-location index ≈12.5). For each block I'll compare the h and w table centroids with the kernel centroid differences δk − δq along h and w, and see whether any block, especially 6 or 7, fits better with its h and w swapped.

```python
import numpy as np
def scent(K,axis):
    e=(K.reshape(96,3,3,3)**2).sum(0)
    e=e.sum((0,2)) if axis=='h' else e.sum((0,1))
    return (e*np.array([-1,0,1])).sum()/e.sum()
rows=[]
for b in range(4,14):
    p=f"blocks.{b}.attn."
    out=f"{b:2d}"
    vals=[]
    for ax in "hw":
        dq=scent(W[p+"pool_q.pool.weight"],ax); dk=0.5*(scent(W[p+"pool_k.pool.weight"],ax)+scent(W[p+"pool_v.pool.weight"],ax))
        n=np.linalg.norm(W[p+f"rel_pos_{ax}"],axis=1)
        win=np.arange(8,18); pr=n[win]-n[win].min(); com=(pr*(win-12.5)).sum()/pr.sum()
        out+=f" | {ax}: dq {dq:+.3f} dk {dk:+.3f} com {com:+.3f}"
        vals+= [dk-dq, com]
    rows.append([b]+vals); print(out)
r=np.array(rows)
print("corr (dk-dq)_h vs com_h %.2f ; (dk-dq)_w vs com_w %.2f ; cross h-w %.2f"%(np.corrcoef(r[:,1],r[:,2])[0,1],np.corrcoef(r[:,3],r[:,4])[0,1],np.corrcoef(r[:,1],r[:,4])[0,1]))
```

<details><summary>Sandbox output of code run 123 (824 characters)</summary>

```
 4 | h: dq +0.034 dk +0.119 com +0.229 | w: dq +0.015 dk +0.182 com -0.328
 5 | h: dq +0.025 dk +0.420 com -0.368 | w: dq -0.007 dk +0.510 com -0.927
 6 | h: dq +0.011 dk +0.221 com +0.295 | w: dq -0.017 dk +0.032 com -0.338
 7 | h: dq -0.005 dk +0.204 com +1.141 | w: dq -0.005 dk +0.337 com +0.497
 8 | h: dq +0.015 dk -0.034 com -1.762 | w: dq -0.003 dk +0.326 com +0.056
 9 | h: dq +0.035 dk +0.289 com -0.504 | w: dq +0.008 dk +0.351 com +0.135
10 | h: dq +0.040 dk -0.099 com -1.748 | w: dq +0.013 dk +0.291 com +0.855
11 | h: dq +0.015 dk +0.165 com +0.795 | w: dq -0.020 dk +0.302 com +0.226
12 | h: dq +0.007 dk +0.189 com -0.439 | w: dq -0.035 dk +0.298 com +0.083
13 | h: dq +0.016 dk +0.240 com +0.233 | w: dq +0.001 dk +0.324 com -0.064
corr (dk-dq)_h vs com_h 0.59 ; (dk-dq)_w vs com_w -0.11 ; cross h-w -0.66
```

</details>

### Turn 124 · model

The spatial coupling holds along h (0.59, driven by blocks 8 and 10) but not along w, where kernel centroids barely vary. Block 6 isn't clearly inconsistent under either orientation, so its kernels stay as they are.

The strongest unexplained statistic remains block 14's V→P pairing through S (0.56 vs 0.73–0.96 elsewhere). I'll look at the two bridges from another angle: how much attn.project's output column space overlaps the skip's column space, and how much V's input row space overlaps the skip's input row space. I'll compare blocks 1, 3, and 14 against random baselines.

```python
import numpy as np
def ovl(A,B,k):
    Ua=np.linalg.svd(A,full_matrices=False)[0][:,:k]; Ub=np.linalg.svd(B,full_matrices=False)[0][:,:k]
    return (np.linalg.norm(Ua.T@Ub)**2/k)/(k/A.shape[0])
rng=np.random.default_rng(0)
for b in [1,3,14]:
    p=f"blocks.{b}."
    P=W[p+"attn.project.0.weight"]; S=W[p+"project.weight"]; M3=W[p+"mlp.3.weight"]
    q=W[p+"attn.qkv.weight"]; d=q.shape[0]//3; g1=W[p+"norm1.weight"]
    D=P.shape[0]; k=D//6
    print(b,"out-space overlap P~S %.2f P~mlp3 %.2f S~mlp3 %.2f rand %.2f"%(ovl(P,S,k),ovl(P,M3,k),ovl(S,M3,k),ovl(P,rng.normal(size=S.shape),k)),
          "| in-space (rows) V~S %.2f Q~S %.2f K~S %.2f"%(ovl((q[2*d:]*g1).T,(S*g1).T,q.shape[1]//6),ovl((q[:d]*g1).T,(S*g1).T,q.shape[1]//6),ovl((q[d:2*d]*g1).T,(S*g1).T,q.shape[1]//6)))
```

<details><summary>Sandbox output of code run 124 (325 characters)</summary>

```
1 out-space overlap P~S 1.50 P~mlp3 0.95 S~mlp3 0.72 rand 1.05 | in-space (rows) V~S 2.78 Q~S 2.53 K~S 2.43
3 out-space overlap P~S 1.20 P~mlp3 1.43 S~mlp3 1.70 rand 1.00 | in-space (rows) V~S 3.05 Q~S 3.27 K~S 3.15
14 out-space overlap P~S 2.63 P~mlp3 2.86 S~mlp3 2.74 rand 0.99 | in-space (rows) V~S 1.31 Q~S 2.52 K~S 1.35
```

</details>

### Turn 125 · model

In block 14, the skip, project, and MLP output spaces overlap strongly (≈2.6–2.9). On the input side, K and V overlap with each other but only weakly with S and Q (1.31–1.35, vs 2.4–3.3 in blocks 1 and 3). I found no corruption that explains this, and K/V there act on unpooled 14×14 tokens unlike any other block, so I'll treat it as natural.

The temporal test has a blind spot: a reversed rel_pos_t is detectable only in blocks with noticeably asymmetric kernels (0, 10, 12, 14). A finer coupling could close it. Kernel channel c and rel_pos column c share the head-dim index, so a per-channel relation may exist between the antisymmetric (past-minus-future) part of rel_pos_t column c and the temporal asymmetry of the k- or q-kernel for channel c. I'll measure it per block. If it is strong in some blocks, a block with the opposite sign would indicate a reversal.

```python
import numpy as np
def chan_tasym(K):
    e=(K.reshape(96,3,3,3)**2).sum((2,3)); return (e[:,2]-e[:,0])/e.sum(1)
def chan_tasym_signed(K):
    K=K.reshape(96,3,9).sum(2); return K[:,2]-K[:,0]
for b in range(15):
    p=f"blocks.{b}.attn."
    R=W[p+"rel_pos_t"]
    anti=(R[8:11]-R[6:3:-1]).mean(0)   # past(d>7) minus future for |d|=1..3, per channel (96)
    antin=np.linalg.norm(R[8:],axis=0)-np.linalg.norm(R[:7],axis=0)
    ak=chan_tasym(W[p+"pool_k.pool.weight"]); aq=chan_tasym(W[p+"pool_q.pool.weight"]); av=chan_tasym(W[p+"pool_v.pool.weight"])
    print(f"{b:2d} corr(antinorm, k-asym) {np.corrcoef(antin,ak)[0,1]:+.2f} (q-asym) {np.corrcoef(antin,aq)[0,1]:+.2f} (v) {np.corrcoef(antin,av)[0,1]:+.2f}")
```

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 126 · model

I did not find the bug, so the repair below returns every tensor unchanged.

**What I ruled out**
- **Swaps and permutations:** LayerNorm sequences, residual-channel indexing, MLP hidden-unit pairing, Q/K/V rows against their pooling kernels, V↔project and OV-circuit pairing, and pool kernels swapped between blocks all came out consistent.
- **Orientation:** none of the rel_pos tables is flipped, judged by where their unused rows fall. Temporal orientation is consistent across all blocks: rel_pos_t asymmetry tracks the pooling kernels' temporal centroids (correlation 0.84). The conv_proj stem kernel's temporal and spatial layout fits its stride geometry.
- **Value corruption:** no matrix is transposed, sign-flipped or rescaled, and no tensor is quantized, clipped or zeroed.
- **Anomalies I judged natural:**
  - The block-15 rel_pos and pool_q tensors are tiny, but they only touch query outputs the head never reads, and their values look like decayed initial weights.
  - Block 2 has 572 near-initial MLP units, but block 0 has the same kind of unit with the same signature.

**Unresolved anomalies**

None of these matched a single-tensor corruption I could identify, and each has a plausible natural explanation:
- **Block 14:** V rows mapped through the skip projection match the attention project columns only at chance (rank 0.56, against 0.73–0.96 in every other block). Its K and V read a subspace that barely overlaps the skip's. A column sign-flip fix made the match worse. K and V here act on unpooled tokens, unlike any other block.
- **Block 3:** the per-channel OV dot product correlates +0.22 with the value-pooling gain, where other blocks show −0.44 to −0.88. The profile is mixed rather than a clean negation, and block 15 shows a similar pattern.
- **Block 7:** rel_pos_h and rel_pos_w disagree in sign at the central offsets (−2.7σ against a cross-block null), but the edge rows still agree, so it is not a negated table.
- **Block 6:** the key/value kernels are asymmetric along h instead of w, but the value kernel shows no preference under transposition.

Since a wrong edit can leave the model worse than the bug did, I am not applying a speculative change.

```repair
import numpy as np

def repair_weights(W: dict) -> dict:
    # No confidently identified corruption; return all tensors unchanged.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Final answer

I did not find the bug, so the repair below returns every tensor unchanged.

**What I ruled out**
- **Swaps and permutations:** LayerNorm sequences, residual-channel indexing, MLP hidden-unit pairing, Q/K/V rows against their pooling kernels, V↔project and OV-circuit pairing, and pool kernels swapped between blocks all came out consistent.
- **Orientation:** none of the rel_pos tables is flipped, judged by where their unused rows fall. Temporal orientation is consistent across all blocks: rel_pos_t asymmetry tracks the pooling kernels' temporal centroids (correlation 0.84). The conv_proj stem kernel's temporal and spatial layout fits its stride geometry.
- **Value corruption:** no matrix is transposed, sign-flipped or rescaled, and no tensor is quantized, clipped or zeroed.
- **Anomalies I judged natural:**
  - The block-15 rel_pos and pool_q tensors are tiny, but they only touch query outputs the head never reads, and their values look like decayed initial weights.
  - Block 2 has 572 near-initial MLP units, but block 0 has the same kind of unit with the same signature.

**Unresolved anomalies**

None of these matched a single-tensor corruption I could identify, and each has a plausible natural explanation:
- **Block 14:** V rows mapped through the skip projection match the attention project columns only at chance (rank 0.56, against 0.73–0.96 in every other block). Its K and V read a subspace that barely overlaps the skip's. A column sign-flip fix made the match worse. K and V here act on unpooled tokens, unlike any other block.
- **Block 3:** the per-channel OV dot product correlates +0.22 with the value-pooling gain, where other blocks show −0.44 to −0.88. The profile is mixed rather than a clean negation, and block 15 shows a similar pattern.
- **Block 7:** rel_pos_h and rel_pos_w disagree in sign at the central offsets (−2.7σ against a cross-block null), but the edge rows still agree, so it is not a negated table.
- **Block 6:** the key/value kernels are asymmetric along h instead of w, but the value kernel shows no preference under transposition.

Since a wrong edit can leave the model worse than the bug did, I am not applying a speculative change.

```repair
import numpy as np

def repair_weights(W: dict) -> dict:
    # No confidently identified corruption; return all tensors unchanged.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W: dict) -> dict:
    # No confidently identified corruption; return all tensors unchanged.
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```
