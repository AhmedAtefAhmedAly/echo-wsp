# Repair · ep_time_collapse · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoPrime |
| Fault case | ep_time_collapse |
| Status | repaired |
| Code runs | 14 |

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
conv_proj.weight                         (96, 3, 3, 7, 7)     0.0007299    0.07632     -0.8067      0.5896       15.7
conv_proj.bias                           (96,)                -0.005322      1.081       -4.19       4.211      10.59
pos_encoding.class_token                 (96,)                 0.009032      0.131     -0.2575      0.3157      1.287
blocks.0.norm1.weight                    (96,)                   0.9542     0.4671  -0.0006005       2.123      10.41
blocks.0.norm1.bias                      (96,)                  0.03657     0.4308      -0.739       1.148      4.236
blocks.0.norm2.weight                    (96,)                    1.366     0.5175    0.001518       2.935      14.31
blocks.0.norm2.bias                      (96,)                 0.007531     0.3215     -0.8114      0.8817      3.151
blocks.0.attn.rel_pos_h                  (111, 96)            0.0009856    0.06297     -0.5076      0.3774      6.501
blocks.0.attn.rel_pos_w                  (111, 96)            0.0002239    0.06318     -0.6139      0.5416      6.522
blocks.0.attn.rel_pos_t                  (15, 96)            -0.0002147    0.04412     -0.2286      0.2149      1.674
blocks.0.attn.qkv.weight                 (288, 96)            0.0002518    0.08256     -0.4889      0.5326      13.73
blocks.0.attn.qkv.bias                   (288,)                0.006591     0.3877          -3       2.587      6.581
blocks.0.attn.project.0.weight           (96, 96)             0.0002302    0.08634     -0.4148      0.6264      8.288
blocks.0.attn.project.0.bias             (96,)                  0.00914     0.7113       -2.24       2.652       6.97
blocks.0.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0007325    0.08691     -0.5547      0.5284      4.425
blocks.0.attn.pool_q.norm_act.0.weight   (96,)                    1.069       0.48     -0.1573       2.278      11.48
blocks.0.attn.pool_q.norm_act.0.bias     (96,)                  -0.0315     0.2745      -1.214       1.388      2.707
blocks.0.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.004437    0.08987     -0.6346      0.4922      4.581
blocks.0.attn.pool_k.norm_act.0.weight   (96,)                    1.295      1.006      -1.482       5.284      16.07
blocks.0.attn.pool_k.norm_act.0.bias     (96,)                 -0.02042     0.4153      -1.034       1.117      4.074
blocks.0.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.003724      0.102     -0.7844      0.8522      5.194
blocks.0.attn.pool_v.norm_act.0.weight   (96,)                    0.965     0.4704    -0.06383       2.261      10.52
blocks.0.attn.pool_v.norm_act.0.bias     (96,)                  0.02156     0.2131     -0.9789       1.176      2.099
blocks.0.mlp.0.weight                    (384, 96)           -0.0002666    0.08813     -0.5545      0.4878      16.92
blocks.0.mlp.0.bias                      (384,)                 -0.4617     0.2983      -1.175      0.6914      10.77
blocks.0.mlp.3.weight                    (96, 384)           -0.0002029     0.0947     -0.5807      0.6387      18.18
blocks.0.mlp.3.bias                      (96,)                 -0.01169     0.8359      -1.726       1.614      8.191
blocks.1.norm1.weight                    (96,)                    1.703     0.5696   0.0004131       2.815       17.6
blocks.1.norm1.bias                      (96,)                  0.01781      0.863      -1.857       1.925      8.457
blocks.1.norm2.weight                    (192,)                  0.8963     0.2352  -5.134e-05        1.41      12.84
blocks.1.norm2.bias                      (192,)                  0.1252     0.2715     -0.6057       1.327      4.143
blocks.1.attn.rel_pos_h                  (55, 96)              0.001018    0.07805     -0.3836      0.3899      5.672
blocks.1.attn.rel_pos_w                  (55, 96)             0.0009146    0.07038     -0.3691      0.3476      5.114
blocks.1.attn.rel_pos_t                  (15, 96)              0.007964    0.09929     -0.6201      0.5759       3.78
blocks.1.attn.qkv.weight                 (576, 96)           -0.0001193    0.08251     -0.4436      0.5296       19.4
blocks.1.attn.qkv.bias                   (576,)                -0.00418     0.5216      -2.382       3.818      12.52
blocks.1.attn.project.0.weight           (192, 192)          -8.614e-05    0.07645      -1.344       1.033      14.68
blocks.1.attn.project.0.bias             (192,)                 0.01846     0.2614      -2.042      0.5876      3.631
blocks.1.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0006234    0.07476     -0.4615      0.4095      3.806
blocks.1.attn.pool_q.norm_act.0.weight   (96,)                   0.3844      0.238    -0.05241      0.8633       4.43
blocks.1.attn.pool_q.norm_act.0.bias     (96,)                 -0.02079     0.1944     -0.5628      0.8547      1.915
blocks.1.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.003912    0.09128     -0.5664      0.4121      4.652
blocks.1.attn.pool_k.norm_act.0.weight   (96,)                    2.117      1.275    -0.06294       5.691      24.21
blocks.1.attn.pool_k.norm_act.0.bias     (96,)                  -0.4126      1.989      -5.744       5.525       19.9
blocks.1.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.001799    0.08216     -0.4578      0.5901      4.184
blocks.1.attn.pool_v.norm_act.0.weight   (96,)                   0.4132      0.357    -0.08783       1.388       5.35
blocks.1.attn.pool_v.norm_act.0.bias     (96,)                  0.03056     0.1604     -0.4654      0.5903      1.599
blocks.1.mlp.0.weight                    (768, 192)            -0.01933    0.08353     -0.7177      0.5706      32.92
blocks.1.mlp.0.bias                      (768,)                 -0.7992     0.3341      -1.933    -0.09845         24
blocks.1.mlp.3.weight                    (192, 768)           0.0002244    0.07882     -0.8003       1.111      30.27
blocks.1.mlp.3.bias                      (192,)                0.003341     0.4653      -5.127       1.685      6.447
blocks.1.project.weight                  (192, 96)           -1.365e-05    0.07775     -0.5176      0.4901      10.56
blocks.1.project.bias                    (192,)                 0.00332     0.3383      -2.857       1.035      4.687
blocks.2.norm1.weight                    (192,)                  0.9771     0.3148      0.2689       2.268      14.22
blocks.2.norm1.bias                      (192,)                 0.02639     0.3383     -0.9067       2.053      4.703
blocks.2.norm2.weight                    (192,)                  0.8369     0.2409      0.1442       1.395      12.07
blocks.2.norm2.bias                      (192,)                 0.03674     0.2379     -0.5616       1.503      3.336
blocks.2.attn.rel_pos_h                  (55, 96)             -0.005385    0.08758     -0.4571       0.425      6.376
blocks.2.attn.rel_pos_w                  (55, 96)             -0.004587    0.08037     -0.4035      0.3773       5.85
blocks.2.attn.rel_pos_t                  (15, 96)              -0.00653    0.07448      -0.349      0.3586      2.837
blocks.2.attn.qkv.weight                 (576, 192)          -6.296e-05    0.07943     -0.6589      0.5876      26.41
blocks.2.attn.qkv.bias                   (576,)               -0.009625     0.5613      -5.627       3.036      13.47
blocks.2.attn.project.0.weight           (192, 192)           5.468e-05    0.07873     -0.9806       1.312      15.12
blocks.2.attn.project.0.bias             (192,)                 0.01279     0.3448      -2.813        1.13      4.781
blocks.2.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001704    0.08648     -0.5016      0.7711      4.404
blocks.2.attn.pool_q.norm_act.0.weight   (96,)                   0.7991     0.3761      0.1363       1.925      8.653
blocks.2.attn.pool_q.norm_act.0.bias     (96,)                  0.04455     0.2017     -0.8015       1.323      2.024
blocks.2.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003348    0.09799     -0.5043      0.5127      4.992
blocks.2.attn.pool_k.norm_act.0.weight   (96,)                    1.238     0.9728    -0.06128       3.076      15.43
blocks.2.attn.pool_k.norm_act.0.bias     (96,)                 -0.02185     0.4613      -1.332       1.156      4.525
blocks.2.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.001902    0.08885     -0.5834      0.4862      4.525
blocks.2.attn.pool_v.norm_act.0.weight   (96,)                   0.5226     0.3634     -0.0901       1.513      6.237
blocks.2.attn.pool_v.norm_act.0.bias     (96,)                -0.009588     0.1569     -0.8752      0.5079       1.54
blocks.2.mlp.0.weight                    (768, 192)          -0.0009874    0.04727     -0.5713      0.9296      18.16
blocks.2.mlp.0.bias                      (768,)                 -0.2052     0.3373      -1.889    0.002869      10.94
blocks.2.mlp.3.weight                    (192, 768)           2.104e-05    0.05273      -1.441         1.5      20.25
blocks.2.mlp.3.bias                      (192,)               -0.009418     0.4973      -6.058       1.088      6.892
blocks.3.norm1.weight                    (192,)                   1.257     0.3285      0.1882        2.43         18
blocks.3.norm1.bias                      (192,)                -0.01035     0.4003      -1.691       1.697      5.549
blocks.3.norm2.weight                    (384,)                  0.5709      0.213   -0.002419      0.9849      11.94
blocks.3.norm2.bias                      (384,)                  0.1088     0.1357     -0.7144      0.5181      3.409
blocks.3.attn.rel_pos_h                  (27, 96)              -0.00473     0.1602     -0.5549      0.6161      8.161
blocks.3.attn.rel_pos_w                  (27, 96)              -0.01166     0.1349     -0.7107      0.7488      6.892
blocks.3.attn.rel_pos_t                  (15, 96)            -0.0009196     0.1178     -0.7513       1.145       4.47
blocks.3.attn.qkv.weight                 (1152, 192)          3.781e-05    0.07988     -0.6698      0.6152      37.57
blocks.3.attn.qkv.bias                   (1152,)                0.02072     0.4683      -2.202       3.465      15.91
blocks.3.attn.project.0.weight           (384, 384)           6.067e-06    0.07146     -0.5827      0.4757      27.44
blocks.3.attn.project.0.bias             (384,)               -0.007777      0.215     -0.7225       2.096      4.217
blocks.3.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -6.153e-05    0.07372     -0.3651      0.3489      3.753
blocks.3.attn.pool_q.norm_act.0.weight   (96,)                    0.297      0.173  -0.0005097      0.6607      3.368
blocks.3.attn.pool_q.norm_act.0.bias     (96,)                -0.003319      0.158     -0.3898       1.079      1.549
blocks.3.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004118    0.08982     -0.4891      0.5073      4.578
blocks.3.attn.pool_k.norm_act.0.weight   (96,)                    3.495      1.371      0.2134       7.365      36.78
blocks.3.attn.pool_k.norm_act.0.bias     (96,)                  0.06683      2.642      -7.651       9.082      25.89
blocks.3.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0008498    0.07918     -0.4352      0.5391      4.031
blocks.3.attn.pool_v.norm_act.0.weight   (96,)                   0.9687     0.3482     0.04043       1.726      10.09
blocks.3.attn.pool_v.norm_act.0.bias     (96,)                  0.02846     0.1503     -0.7222      0.7063      1.499
blocks.3.mlp.0.weight                    (1536, 384)           -0.01268    0.08185     -0.7015      0.6084      63.61
blocks.3.mlp.0.bias                      (1536,)                -0.9039     0.4485      -2.322     -0.1421      39.55
blocks.3.mlp.3.weight                    (384, 1536)          9.074e-05     0.0731     -0.6091       1.061      56.14
blocks.3.mlp.3.bias                      (384,)                0.006813     0.3226     -0.6366       3.714      6.322
blocks.3.project.weight                  (384, 192)          -0.0008186      0.071     -0.5188      0.6533      19.28
blocks.3.project.bias                    (384,)               -0.008129     0.3437      -1.377        3.42      6.737
blocks.4.norm1.weight                    (384,)                    1.06     0.3451    -0.00126       3.297      21.84
blocks.4.norm1.bias                      (384,)                 0.04338      0.253      -1.819      0.8902       5.03
blocks.4.norm2.weight                    (384,)                  0.6433     0.1726   -0.001105       1.108      13.05
blocks.4.norm2.bias                      (384,)                 0.09586     0.1571     -0.7957      0.6249      3.606
blocks.4.attn.rel_pos_h                  (27, 96)               0.00263     0.1111     -0.5907      0.6334      5.656
blocks.4.attn.rel_pos_w                  (27, 96)             -0.003631     0.1063     -0.6139      0.6254      5.417
blocks.4.attn.rel_pos_t                  (15, 96)               0.01397     0.1139     -0.8683      0.8668      4.355
blocks.4.attn.qkv.weight                 (1152, 384)         -0.0001267    0.07817     -0.7822      0.7648      51.99
blocks.4.attn.qkv.bias                   (1152,)               -0.01559     0.5649      -3.445       4.142      19.18
blocks.4.attn.project.0.weight           (384, 384)           1.287e-05    0.07352      -0.518      0.6636      28.23
blocks.4.attn.project.0.bias             (384,)              -0.0004581     0.1881     -0.5249       2.154      3.686
blocks.4.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.002232    0.08637     -0.6165      0.5582      4.399
blocks.4.attn.pool_q.norm_act.0.weight   (96,)                    0.438     0.2064     0.04478      0.9318      4.744
blocks.4.attn.pool_q.norm_act.0.bias     (96,)                 -0.03415      0.168     -0.8929      0.7535       1.68
blocks.4.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003997    0.09019     -0.4545      0.4858      4.596
blocks.4.attn.pool_k.norm_act.0.weight   (96,)                    2.968      1.339     -0.4279       5.519       31.9
blocks.4.attn.pool_k.norm_act.0.bias     (96,)                 -0.06437      1.028       -4.81         3.8      10.09
blocks.4.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -2.292e-05    0.08233     -0.5733      0.4949      4.192
blocks.4.attn.pool_v.norm_act.0.weight   (96,)                   0.6449     0.2842    -0.02258        1.22      6.905
blocks.4.attn.pool_v.norm_act.0.bias     (96,)                   0.0284      0.143     -0.7154      0.8261      1.428
blocks.4.mlp.0.weight                    (1536, 384)          -0.009526    0.08338     -0.5754      0.5544      64.46
blocks.4.mlp.0.bias                      (1536,)                -0.7592     0.2353      -2.039     -0.1871      31.15
blocks.4.mlp.3.weight                    (384, 1536)         -9.386e-06    0.07698      -1.195       1.539      59.12
blocks.4.mlp.3.bias                      (384,)                0.006086     0.2687     -0.5757       3.862      5.267
blocks.5.norm1.weight                    (384,)                   1.099     0.2703      0.1708       3.385      22.18
blocks.5.norm1.bias                      (384,)                 0.03559      0.228      -1.651      0.8619      4.521
blocks.5.norm2.weight                    (384,)                  0.6864     0.1629   -0.008104       1.166      13.82
blocks.5.norm2.bias                      (384,)                 0.08223      0.176     -0.8383      0.7594      3.807
blocks.5.attn.rel_pos_h                  (27, 96)               0.01785     0.1551     -0.8223      0.7976       7.95
blocks.5.attn.rel_pos_w                  (27, 96)            -0.0007927     0.1278     -0.7264      0.7418      6.508
blocks.5.attn.rel_pos_t                  (15, 96)             -0.008842     0.1266      -1.025       0.822      4.815
blocks.5.attn.qkv.weight                 (1152, 384)          7.284e-05    0.07807     -0.5057      0.6401      51.92
blocks.5.attn.qkv.bias                   (1152,)               0.005431     0.4596      -2.566       4.015       15.6
blocks.5.attn.project.0.weight           (384, 384)            -2.5e-05    0.07306     -0.5727      0.5642      28.06
blocks.5.attn.project.0.bias             (384,)              -0.0003337     0.1479     -0.5276        1.65      2.897
blocks.5.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001128    0.07844     -0.5175      0.7045      3.994
blocks.5.attn.pool_q.norm_act.0.weight   (96,)                   0.4086     0.1877    -0.05602       0.824      4.406
blocks.5.attn.pool_q.norm_act.0.bias     (96,)                 0.002169     0.1597     -0.7545      0.4491      1.565
blocks.5.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)    -0.0003736    0.08203     -0.6161      0.5558      4.176
blocks.5.attn.pool_k.norm_act.0.weight   (96,)                    2.775      1.154      0.3153       6.268      29.45
blocks.5.attn.pool_k.norm_act.0.bias     (96,)                 -0.09339     0.7934      -2.679       3.574      7.827
blocks.5.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0005181    0.08183     -0.4415      0.6966      4.166
blocks.5.attn.pool_v.norm_act.0.weight   (96,)                   0.9413     0.3334    -0.01061       2.029      9.784
blocks.5.attn.pool_v.norm_act.0.bias     (96,)                 -0.03281     0.1403     -0.5267      0.6397      1.412
blocks.5.mlp.0.weight                    (1536, 384)          -0.006902    0.08419     -0.5254      0.5248      64.87
blocks.5.mlp.0.bias                      (1536,)                 -0.708     0.1856      -1.445      0.1189      28.68
blocks.5.mlp.3.weight                    (384, 1536)         -5.538e-05    0.08213       -2.11       2.637      63.08
blocks.5.mlp.3.bias                      (384,)                0.005759     0.2348     -0.4251       3.468      4.602
blocks.6.norm1.weight                    (384,)                   1.138     0.2985      0.1497        2.14      23.05
blocks.6.norm1.bias                      (384,)                 0.03439     0.1934      -1.403      0.8238       3.85
blocks.6.norm2.weight                    (384,)                  0.7389     0.1619    -0.01069       1.189      14.82
blocks.6.norm2.bias                      (384,)                  0.0742     0.1872     -0.8406      0.6176      3.946
blocks.6.attn.rel_pos_h                  (27, 96)             -0.002436     0.1417     -0.6495      0.6904      7.217
blocks.6.attn.rel_pos_w                  (27, 96)             2.074e-05     0.1399     -0.7563      0.7452      7.121
blocks.6.attn.rel_pos_t                  (15, 96)             -0.007525     0.1069     -0.9205      0.8308      4.068
blocks.6.attn.qkv.weight                 (1152, 384)         -1.312e-05    0.07945     -0.9062      0.5022      52.85
blocks.6.attn.qkv.bias                   (1152,)              -0.008232     0.5168      -3.011        3.57      17.54
blocks.6.attn.project.0.weight           (384, 384)          -1.355e-05    0.07461     -0.6803      0.8789      28.65
blocks.6.attn.project.0.bias             (384,)               -0.002316     0.1712     -0.4277       1.216      3.356
blocks.6.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)       0.00183    0.08571      -0.766      0.9078      4.365
blocks.6.attn.pool_q.norm_act.0.weight   (96,)                   0.4599     0.2304     0.01452       1.227      5.039
blocks.6.attn.pool_q.norm_act.0.bias     (96,)                -0.008285    0.09958     -0.5936      0.4729     0.9791
blocks.6.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.002271    0.08098     -0.3943      0.3962      4.124
blocks.6.attn.pool_k.norm_act.0.weight   (96,)                    2.889       1.31     -0.1218       5.633      31.08
blocks.6.attn.pool_k.norm_act.0.bias     (96,)                  -0.0712     0.8565      -3.213       2.962      8.421
blocks.6.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001102    0.08256     -0.5053      0.6908      4.204
blocks.6.attn.pool_v.norm_act.0.weight   (96,)                   0.8299     0.3177   -0.000593       1.595      8.706
blocks.6.attn.pool_v.norm_act.0.bias     (96,)                 -0.00413     0.1098     -0.5537      0.5217      1.076
blocks.6.mlp.0.weight                    (1536, 384)          -0.005611    0.08439     -0.6274      0.6523      64.95
blocks.6.mlp.0.bias                      (1536,)                -0.6909     0.1946      -1.517        0.17      28.13
blocks.6.mlp.3.weight                    (384, 1536)         -3.369e-05    0.08689      -1.752       2.962      66.73
blocks.6.mlp.3.bias                      (384,)                0.005729     0.2557     -0.4605       3.997      5.013
blocks.7.norm1.weight                    (384,)                   1.121     0.3265     0.09151       2.392      22.88
blocks.7.norm1.bias                      (384,)                 0.03478     0.1651      -1.004      0.7774      3.306
blocks.7.norm2.weight                    (384,)                  0.7921     0.1606   -0.004029       1.353      15.84
blocks.7.norm2.bias                      (384,)                 0.06281     0.2007      -1.182      0.6815       4.12
blocks.7.attn.rel_pos_h                  (27, 96)             -0.007201     0.1419     -0.7484       0.671      7.232
blocks.7.attn.rel_pos_w                  (27, 96)              -0.01216     0.1478     -0.8555      0.7526      7.549
blocks.7.attn.rel_pos_t                  (15, 96)              -0.01402     0.1352      -1.066      0.8766      5.158
blocks.7.attn.qkv.weight                 (1152, 384)          8.643e-05    0.07994     -0.4905      0.6635      53.17
blocks.7.attn.qkv.bias                   (1152,)              -0.003028     0.5679      -2.363       4.557      19.28
blocks.7.attn.project.0.weight           (384, 384)          -1.302e-05    0.07431     -0.6078       0.467      28.53
blocks.7.attn.project.0.bias             (384,)               -0.001683     0.1722     -0.4684       1.082      3.374
blocks.7.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.003684    0.07968     -0.3949      0.9448      4.061
blocks.7.attn.pool_q.norm_act.0.weight   (96,)                   0.5004     0.2542     0.01929       1.411      5.499
blocks.7.attn.pool_q.norm_act.0.bias     (96,)                  0.03814     0.1239     -0.5056      0.3481       1.27
blocks.7.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003623    0.08659     -0.4081      0.5057      4.412
blocks.7.attn.pool_k.norm_act.0.weight   (96,)                    2.571      1.093      0.2487       6.702      27.37
blocks.7.attn.pool_k.norm_act.0.bias     (96,)                 -0.06996     0.4616      -1.295       1.573      4.574
blocks.7.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001695    0.08691     -0.7136      0.6339      4.426
blocks.7.attn.pool_v.norm_act.0.weight   (96,)                    1.027     0.3772    0.009717       1.723      10.72
blocks.7.attn.pool_v.norm_act.0.bias     (96,)                -0.009551     0.1014     -0.3112      0.3751      0.998
blocks.7.mlp.0.weight                    (1536, 384)           -0.00398    0.08452     -0.7325      0.5912      64.98
blocks.7.mlp.0.bias                      (1536,)                -0.6764     0.1894      -1.538      0.3647      27.53
blocks.7.mlp.3.weight                    (384, 1536)         -0.0001033    0.09106      -1.431       2.857      69.94
blocks.7.mlp.3.bias                      (384,)                 0.00738     0.2703     -0.5975       4.372        5.3
blocks.8.norm1.weight                    (384,)                   1.169     0.2935     0.07331       2.378      23.63
blocks.8.norm1.bias                      (384,)                 0.03827     0.1711      -1.346      0.7735      3.435
blocks.8.norm2.weight                    (384,)                  0.8717     0.1926      -0.147       1.562      17.49
blocks.8.norm2.bias                      (384,)                 0.05417     0.2272      -1.165      0.6666      4.577
blocks.8.attn.rel_pos_h                  (27, 96)              -0.01448      0.138     -0.5525      0.5349      7.066
blocks.8.attn.rel_pos_w                  (27, 96)             -0.006396     0.1341     -0.6282      0.7078      6.837
blocks.8.attn.rel_pos_t                  (15, 96)              0.005293     0.1021     -0.5431      0.7673       3.88
blocks.8.attn.qkv.weight                 (1152, 384)          -5.58e-05    0.08002     -0.5086      0.6269      53.22
blocks.8.attn.qkv.bias                   (1152,)               -0.01412     0.4783      -2.813        3.32      16.24
blocks.8.attn.project.0.weight           (384, 384)          -2.274e-05    0.07431     -0.8286       0.703      28.54
blocks.8.attn.project.0.bias             (384,)               0.0002136     0.2012     -0.4834       1.561      3.943
blocks.8.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0006418    0.07955     -0.5116      0.8178       4.05
blocks.8.attn.pool_q.norm_act.0.weight   (96,)                   0.4541      0.219    -0.01155       1.295       4.94
blocks.8.attn.pool_q.norm_act.0.bias     (96,)                   0.0296     0.1194     -0.4903      0.4971      1.205
blocks.8.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)       4.1e-05    0.08075     -0.4496      0.3752      4.111
blocks.8.attn.pool_k.norm_act.0.weight   (96,)                    2.762       1.09      0.3055        7.06      29.09
blocks.8.attn.pool_k.norm_act.0.bias     (96,)                  0.07407     0.5261      -1.619       1.931      5.205
blocks.8.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -0.0002096    0.08041     -0.4174      0.7122      4.094
blocks.8.attn.pool_v.norm_act.0.weight   (96,)                    1.156     0.2962     0.02003       1.799       11.7
blocks.8.attn.pool_v.norm_act.0.bias     (96,)                -0.005226     0.1027     -0.3927      0.2942      1.007
blocks.8.mlp.0.weight                    (1536, 384)          -0.002617    0.08419      -1.021      0.8379      64.69
blocks.8.mlp.0.bias                      (1536,)                 -0.657      0.189      -1.337       0.518      26.79
blocks.8.mlp.3.weight                    (384, 1536)         -0.0001363    0.09483      -1.503       2.881      72.83
blocks.8.mlp.3.bias                      (384,)                0.008112     0.2617     -0.4049       4.181       5.13
blocks.9.norm1.weight                    (384,)                   1.175     0.2661     0.05616       1.856      23.62
blocks.9.norm1.bias                      (384,)                 0.03942      0.184      -1.995      0.6974      3.688
blocks.9.norm2.weight                    (384,)                  0.9518      0.223      -0.132       1.828      19.16
blocks.9.norm2.bias                      (384,)                 0.05785     0.2327     -0.6923      0.8346      4.698
blocks.9.attn.rel_pos_h                  (27, 96)              0.003894     0.1202       -0.46      0.6335      6.123
blocks.9.attn.rel_pos_w                  (27, 96)             -0.003439     0.1188     -0.7333      0.7178      6.053
blocks.9.attn.rel_pos_t                  (15, 96)              -0.01521     0.1103     -0.5759      0.5506      4.226
blocks.9.attn.qkv.weight                 (1152, 384)          9.058e-08    0.07941     -0.6854      0.6094      52.82
blocks.9.attn.qkv.bias                   (1152,)               0.005298     0.3692      -2.203       2.758      12.53
blocks.9.attn.project.0.weight           (384, 384)          -5.351e-05    0.07521     -0.7543        1.29      28.88
blocks.9.attn.project.0.bias             (384,)                0.001344     0.1933     -0.6265       1.113      3.787
blocks.9.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0003961    0.07927     -0.5828       0.626      4.036
blocks.9.attn.pool_q.norm_act.0.weight   (96,)                   0.4184     0.2048     0.02931       1.088      4.565
blocks.9.attn.pool_q.norm_act.0.bias     (96,)                  0.03621    0.09445     -0.3687       0.495     0.9911
blocks.9.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003915     0.0789     -0.3945      0.3643      4.022
blocks.9.attn.pool_k.norm_act.0.weight   (96,)                    2.227      1.045     0.03061         5.9       24.1
blocks.9.attn.pool_k.norm_act.0.bias     (96,)                  0.02807     0.3472      -0.872       1.996      3.412
blocks.9.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.004768    0.08196     -0.3812      0.8812       4.18
blocks.9.attn.pool_v.norm_act.0.weight   (96,)                    1.277     0.3605     0.07557       1.945      13.01
blocks.9.attn.pool_v.norm_act.0.bias     (96,)                  0.04216     0.1117     -0.4588      0.5256      1.169
blocks.9.mlp.0.weight                    (1536, 384)          -0.002163    0.08348      -0.833      0.7329      64.13
blocks.9.mlp.0.bias                      (1536,)                -0.6496      0.186      -1.459      0.8763      26.48
blocks.9.mlp.3.weight                    (384, 1536)         -0.0001765    0.09828       -2.22       2.849      75.48
blocks.9.mlp.3.bias                      (384,)                0.009058     0.2607     -0.4404       4.145      5.112
blocks.10.norm1.weight                   (384,)                   1.215     0.2632   -0.000568       1.842      24.37
blocks.10.norm1.bias                     (384,)                  0.0468     0.1683      -1.574      0.5955      3.424
blocks.10.norm2.weight                   (384,)                   1.147     0.2679     -0.1576       2.153      23.08
blocks.10.norm2.bias                     (384,)                 0.06409     0.3288      -1.494      0.8628      6.564
blocks.10.attn.rel_pos_h                 (27, 96)             -0.002365     0.1315      -0.771      0.5881      6.698
blocks.10.attn.rel_pos_w                 (27, 96)             -0.001985     0.1193     -0.7088       0.688      6.072
blocks.10.attn.rel_pos_t                 (15, 96)             -0.002139    0.09785     -0.7107      0.4847      3.714
blocks.10.attn.qkv.weight                (1152, 384)          2.115e-05    0.07924     -0.5871      0.5162       52.7
blocks.10.attn.qkv.bias                  (1152,)               -0.00881     0.3276      -2.006       3.218      11.12
blocks.10.attn.project.0.weight          (384, 384)          -1.681e-05    0.07604     -0.9089       0.678       29.2
blocks.10.attn.project.0.bias            (384,)                0.002525     0.1718     -0.6182       1.401      3.367
blocks.10.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.002651    0.08182     -0.5901      0.8332      4.168
blocks.10.attn.pool_q.norm_act.0.weight  (96,)                   0.4395     0.2399     0.08114       1.425      4.906
blocks.10.attn.pool_q.norm_act.0.bias    (96,)                  0.02295    0.09939     -0.3038      0.4126     0.9995
blocks.10.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.003911     0.0825     -0.4343      0.4011      4.205
blocks.10.attn.pool_k.norm_act.0.weight  (96,)                      2.2     0.9523    -0.09499       5.145      23.49
blocks.10.attn.pool_k.norm_act.0.bias    (96,)                 -0.02549     0.3311      -1.111       1.514      3.253
blocks.10.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -7.408e-05    0.08435     -0.5524      0.6394      4.294
blocks.10.attn.pool_v.norm_act.0.weight  (96,)                     1.39     0.2937     0.04451       2.048      13.92
blocks.10.attn.pool_v.norm_act.0.bias    (96,)                 -0.05471     0.1186     -0.4207      0.7139       1.28
blocks.10.mlp.0.weight                   (1536, 384)          -0.001849    0.08286     -0.8146      0.6743      63.65
blocks.10.mlp.0.bias                     (1536,)                 -0.647      0.212      -1.243       1.313      26.68
blocks.10.mlp.3.weight                   (384, 1536)         -0.0001676     0.1037      -1.239       2.427      79.62
blocks.10.mlp.3.bias                     (384,)                 0.01386     0.3427     -0.4756       5.556       6.72
blocks.11.norm1.weight                   (384,)                   1.208     0.2677     0.03519       1.991      24.25
blocks.11.norm1.bias                     (384,)                 0.04717     0.1918      -2.108      0.7942      3.871
blocks.11.norm2.weight                   (384,)                   1.178      0.271    -0.07989       2.292      23.68
blocks.11.norm2.bias                     (384,)                 0.05979     0.3101      -1.125      0.8426      6.189
blocks.11.attn.rel_pos_h                 (27, 96)              0.002692    0.08823     -0.5924      0.4953      4.494
blocks.11.attn.rel_pos_w                 (27, 96)               0.01494     0.1099     -0.5102      0.5249      5.648
blocks.11.attn.rel_pos_t                 (15, 96)              0.002836    0.08432      -0.578       0.379      3.201
blocks.11.attn.qkv.weight                (1152, 384)          1.673e-05    0.07941     -0.8124      0.8214      52.81
blocks.11.attn.qkv.bias                  (1152,)              -0.003004     0.3182      -2.767       2.352       10.8
blocks.11.attn.project.0.weight          (384, 384)           1.641e-05    0.07621      -1.209      0.9327      29.26
blocks.11.attn.project.0.bias            (384,)                0.005254     0.1791     -0.4362       1.873      3.511
blocks.11.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)    -5.904e-06    0.08987     -0.8229       1.006      4.576
blocks.11.attn.pool_q.norm_act.0.weight  (96,)                   0.5677     0.2537    -0.03139         1.4      6.093
blocks.11.attn.pool_q.norm_act.0.bias    (96,)                -0.003167     0.1018     -0.4248      0.5154     0.9976
blocks.11.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001297    0.07517     -0.3926      0.3966      3.828
blocks.11.attn.pool_k.norm_act.0.weight  (96,)                    1.543     0.8201      0.1939        4.43      17.12
blocks.11.attn.pool_k.norm_act.0.bias    (96,)                  -0.1242     0.3456     -0.8993      0.8221      3.598
blocks.11.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     -0.006202    0.08186     -0.7401      0.4302       4.18
blocks.11.attn.pool_v.norm_act.0.weight  (96,)                     1.33       0.32      0.1329       1.951       13.4
blocks.11.attn.pool_v.norm_act.0.bias    (96,)                  0.03657    0.08351     -0.3896       0.354     0.8932
blocks.11.mlp.0.weight                   (1536, 384)          -0.001368     0.0832     -0.5388      0.5728      63.91
blocks.11.mlp.0.bias                     (1536,)                -0.6736     0.2261       -1.44       1.236      27.85
blocks.11.mlp.3.weight                   (384, 1536)         -8.131e-05     0.1056      -1.505       2.475      81.09
blocks.11.mlp.3.bias                     (384,)                  0.0137     0.3719     -0.4687       6.003      7.294
blocks.12.norm1.weight                   (384,)                   1.222     0.2491     0.03211       1.739      24.44
blocks.12.norm1.bias                     (384,)                 0.04993     0.1925      -2.152      0.5206      3.897
blocks.12.norm2.weight                   (384,)                   1.182     0.2579     -0.1582       2.072      23.71
blocks.12.norm2.bias                     (384,)                 0.06629     0.2897     -0.8537      0.8883      5.824
blocks.12.attn.rel_pos_h                 (27, 96)              0.001425    0.09291      -0.364      0.4985      4.731
blocks.12.attn.rel_pos_w                 (27, 96)             -0.001871     0.0892     -0.3554      0.4297      4.542
blocks.12.attn.rel_pos_t                 (15, 96)               -0.0124    0.08961     -0.3869      0.3464      3.433
blocks.12.attn.qkv.weight                (1152, 384)          9.153e-05    0.07954     -0.9189      0.7858       52.9
blocks.12.attn.qkv.bias                  (1152,)                0.02564     0.3071      -1.091        2.88      10.46
blocks.12.attn.project.0.weight          (384, 384)           7.023e-05    0.07968      -1.187      0.9945       30.6
blocks.12.attn.project.0.bias            (384,)                0.005543     0.1792     -0.4699       1.869      3.513
blocks.12.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.003387     0.0995       -1.54      0.4817      5.069
blocks.12.attn.pool_q.norm_act.0.weight  (96,)                   0.6271     0.2673     0.09219        2.06      6.679
blocks.12.attn.pool_q.norm_act.0.bias    (96,)                 -0.01989    0.05693     -0.1223       0.191     0.5909
blocks.12.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001345    0.07723     -0.3922      0.5526      3.933
blocks.12.attn.pool_k.norm_act.0.weight  (96,)                    1.227     0.4391      0.3125       3.832      12.77
blocks.12.attn.pool_k.norm_act.0.bias    (96,)                  -0.0111     0.3312      -0.818       1.005      3.247
blocks.12.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0004111    0.08096      -0.371      0.8092      4.122
blocks.12.attn.pool_v.norm_act.0.weight  (96,)                    2.011     0.3455      0.2432       2.643      19.99
blocks.12.attn.pool_v.norm_act.0.bias    (96,)                   0.1338     0.1392      -1.152      0.2517      1.892
blocks.12.mlp.0.weight                   (1536, 384)           -0.00162    0.08465     -0.7544      0.6601      65.02
blocks.12.mlp.0.bias                     (1536,)                -0.6783     0.2119       -1.44       1.308      27.85
blocks.12.mlp.3.weight                   (384, 1536)         -0.0002489     0.1062      -2.121       2.805      81.54
blocks.12.mlp.3.bias                     (384,)                 0.01431     0.3993     -0.5991       6.437       7.83
blocks.13.norm1.weight                   (384,)                   1.226     0.2323      0.1339       1.674      24.45
blocks.13.norm1.bias                     (384,)                 0.04486     0.2345      -2.519      0.6953      4.678
blocks.13.norm2.weight                   (384,)                    1.17     0.2516     -0.1966       1.819      23.44
blocks.13.norm2.bias                     (384,)                 0.06837      0.286      -1.326      0.8588      5.762
blocks.13.attn.rel_pos_h                 (27, 96)             -0.005819    0.08893     -0.3197      0.3255      4.537
blocks.13.attn.rel_pos_w                 (27, 96)             -0.001606    0.08584     -0.3431      0.3708      4.371
blocks.13.attn.rel_pos_t                 (15, 96)             -0.002379    0.08644     -0.2669       0.443      3.282
blocks.13.attn.qkv.weight                (1152, 384)         -2.572e-05    0.08034     -0.8334      0.8752      53.44
blocks.13.attn.qkv.bias                  (1152,)                0.01046     0.3682      -1.932       3.979       12.5
blocks.13.attn.project.0.weight          (384, 384)           9.984e-05    0.08141      -1.073       1.175      31.26
blocks.13.attn.project.0.bias            (384,)                0.003511     0.1905     -0.9983       1.599      3.733
blocks.13.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.003503    0.09937      -1.288      0.5597      5.062
blocks.13.attn.pool_q.norm_act.0.weight  (96,)                   0.6473     0.2223     0.03949       1.399      6.705
blocks.13.attn.pool_q.norm_act.0.bias    (96,)                 -0.02932    0.08429     -0.4786      0.1534     0.8744
blocks.13.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001678    0.07285     -0.3707      0.5626       3.71
blocks.13.attn.pool_k.norm_act.0.weight  (96,)                    1.429     0.4503      0.5187       4.283      14.68
blocks.13.attn.pool_k.norm_act.0.bias    (96,)                   -0.372      0.658      -1.893       1.356      7.406
blocks.13.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0009798    0.07042     -0.7515      0.4535      3.585
blocks.13.attn.pool_v.norm_act.0.weight  (96,)                    2.181     0.3943      0.2287       2.663      21.72
blocks.13.attn.pool_v.norm_act.0.bias    (96,)                   0.1334     0.1199     -0.9359      0.2671      1.758
blocks.13.mlp.0.weight                   (1536, 384)          -0.001835    0.08549     -0.8793      0.4099      65.67
blocks.13.mlp.0.bias                     (1536,)                -0.7125     0.2562      -1.984       1.058      29.67
blocks.13.mlp.3.weight                   (384, 1536)           -0.00025     0.1037      -2.286       2.814      79.63
blocks.13.mlp.3.bias                     (384,)                0.007239     0.2735     -0.7562        2.61      5.361
blocks.14.norm1.weight                   (384,)                   1.219      0.162      0.1057       1.586      24.09
blocks.14.norm1.bias                     (384,)                 0.04089     0.2625      -2.992      0.7704      5.206
blocks.14.norm2.weight                   (768,)                  0.2953     0.2139     -0.1747      0.7406       10.1
blocks.14.norm2.bias                     (768,)                 0.02814     0.1902     -0.6311        1.18       5.33
blocks.14.attn.rel_pos_h                 (27, 96)            -1.019e-05    0.09936     -0.5533      0.4894      5.059
blocks.14.attn.rel_pos_w                 (27, 96)              -0.00125    0.09729     -0.5241      0.6433      4.953
blocks.14.attn.rel_pos_t                 (15, 96)              0.002258    0.09264     -0.5497      0.4892      3.516
blocks.14.attn.qkv.weight                (2304, 384)           4.57e-05     0.0806     -0.7473      0.7766      75.81
blocks.14.attn.qkv.bias                  (2304,)               -0.02395     0.4227      -1.869       1.969      20.32
blocks.14.attn.project.0.weight          (768, 768)           4.467e-05      0.073      -1.369       1.084      56.06
blocks.14.attn.project.0.bias            (768,)                  0.0112      0.295      -6.788      0.6968       8.18
blocks.14.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.009073    0.09036     -0.7416       1.163      4.623
blocks.14.attn.pool_q.norm_act.0.weight  (96,)                   0.3908     0.1916    -0.02382       1.177      4.265
blocks.14.attn.pool_q.norm_act.0.bias    (96,)                 -0.01432     0.1557     -0.5465      0.6957      1.532
blocks.14.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.002464    0.07658     -0.5523      0.8007      3.901
blocks.14.attn.pool_k.norm_act.0.weight  (96,)                    2.131      1.203    -0.01035       6.782      23.98
blocks.14.attn.pool_k.norm_act.0.bias    (96,)                  0.01855     0.4094     -0.8564       1.366      4.015
blocks.14.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0006701    0.08226     -0.4296       1.292      4.188
blocks.14.attn.pool_v.norm_act.0.weight  (96,)                    2.024     0.4011     0.01642       2.739      20.22
blocks.14.attn.pool_v.norm_act.0.bias    (96,)                0.0001058    0.07026     -0.3393      0.2547     0.6884
blocks.14.mlp.0.weight                   (3072, 768)          -0.002304    0.07782     -0.5061       0.626      119.6
blocks.14.mlp.0.bias                     (3072,)                -0.8031     0.2909      -1.607   -0.001144      47.34
blocks.14.mlp.3.weight                   (768, 3072)         -7.047e-05    0.08928      -1.098       1.247      137.1
blocks.14.mlp.3.bias                     (768,)                  0.0153     0.3664      -9.082      0.9306      10.16
blocks.14.project.weight                 (768, 384)          -0.0003863     0.0781     -0.9757      0.9769      42.41
blocks.14.project.bias                   (768,)                 0.02153     0.4553      -9.458       2.346      12.63
blocks.15.norm1.weight                   (768,)                   1.027     0.4378    -0.00351        2.38      30.95
blocks.15.norm1.bias                     (768,)                 0.03939     0.2632      -1.475       2.256      7.374
blocks.15.norm2.weight                   (768,)                  0.3019     0.1924      -0.155      0.8015      9.922
blocks.15.norm2.bias                     (768,)                 0.04849     0.1455     -0.4082       1.184       4.25
blocks.15.attn.rel_pos_h                 (13, 96)            -1.506e-08  1.034e-05  -2.819e-05   3.778e-05  0.0003654
blocks.15.attn.rel_pos_w                 (13, 96)            -1.402e-08  1.038e-05  -3.347e-05    4.25e-05  0.0003667
blocks.15.attn.rel_pos_t                 (15, 96)            -2.845e-08  1.039e-05  -3.861e-05   4.037e-05  0.0003944
blocks.15.attn.qkv.weight                (2304, 768)          6.299e-05    0.07917     -0.4808      0.5188      105.3
blocks.15.attn.qkv.bias                  (2304,)              -0.004086     0.7021      -3.331       2.895       33.7
blocks.15.attn.project.0.weight          (768, 768)           8.822e-06    0.07739     -0.9829      0.9056      59.44
blocks.15.attn.project.0.bias            (768,)                 0.01722     0.3044      -6.996      0.6297      8.448
blocks.15.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     4.497e-07  5.797e-05  -0.0002364   0.0002776   0.002951
blocks.15.attn.pool_q.norm_act.0.weight  (96,)                   0.8501      0.222      0.1857       1.149      8.608
blocks.15.attn.pool_q.norm_act.0.bias    (96,)                  0.00735      0.377       -1.48       1.248      3.695
blocks.15.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.001325    0.08397       -0.58      0.7454      4.276
blocks.15.attn.pool_k.norm_act.0.weight  (96,)                   0.8477     0.1669      0.3953       1.403      8.465
blocks.15.attn.pool_k.norm_act.0.bias    (96,)                 0.005911     0.3762      -0.901      0.9057      3.687
blocks.15.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0001368    0.09384     -0.7079      0.8342      4.778
blocks.15.attn.pool_v.norm_act.0.weight  (96,)                    1.313     0.2963   -0.000479       1.725      13.19
blocks.15.attn.pool_v.norm_act.0.bias    (96,)                 -0.04865    0.02869     -0.1439      0.0363     0.5534
blocks.15.mlp.0.weight                   (3072, 768)          -0.005536    0.07875     -0.5634      0.6021      121.3
blocks.15.mlp.0.bias                     (3072,)                -0.9219     0.3506      -1.669      0.2382      54.67
blocks.15.mlp.3.weight                   (768, 3072)          4.878e-06    0.09153     -0.7801        1.29      140.6
blocks.15.mlp.3.bias                     (768,)                 0.02345     0.3313      -8.487      0.4813      9.204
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

```python
import numpy as np
for k in ['blocks.15.attn.rel_pos_h','blocks.15.attn.rel_pos_w','blocks.15.attn.rel_pos_t','blocks.15.attn.pool_q.pool.weight','blocks.14.attn.pool_q.pool.weight','blocks.13.attn.pool_q.pool.weight','blocks.15.attn.pool_k.pool.weight']:
    a=W[k]; print(k,a.shape,a.std(), np.abs(a).max())
# kernel structure: mean kernel over channels
for b in [11,12,13,14,15]:
    for p in ['q','k','v']:
        w=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
        m=w.mean(0); print(b,p,'center/meanabs',np.round(m[1,1,1]/np.abs(w).mean(),3), 'mean kernel t-slices', np.round(m.reshape(3,9).sum(1)/np.abs(w).mean(),3))
# rel pos stats per row
for b in [13,14,15]:
    r=W[f'blocks.{b}.attn.rel_pos_t']; print(b, np.round(np.linalg.norm(r,axis=1),5))
    r=W[f'blocks.{b}.attn.rel_pos_h']; print(b, np.round(np.linalg.norm(r,axis=1),5))
```

<details><summary>Sandbox output of code run 1 (2,671 characters)</summary>

```
blocks.15.attn.rel_pos_h (13, 96) 1.0344723e-05 3.778444e-05
blocks.15.attn.rel_pos_w (13, 96) 1.0378733e-05 4.249553e-05
blocks.15.attn.rel_pos_t (15, 96) 1.0392811e-05 4.0367704e-05
blocks.15.attn.pool_q.pool.weight (96, 1, 3, 3, 3) 5.7966863e-05 0.00027755488
blocks.14.attn.pool_q.pool.weight (96, 1, 3, 3, 3) 0.09035913 1.162636
blocks.13.attn.pool_q.pool.weight (96, 1, 3, 3, 3) 0.09936756 1.2879634
blocks.15.attn.pool_k.pool.weight (96, 1, 3, 3, 3) 0.08396994 0.74541587
11 q center/meanabs 0.218 mean kernel t-slices [ 0.    -0.004  0.   ]
11 k center/meanabs 0.007 mean kernel t-slices [ 0.    -1.011  0.   ]
11 v center/meanabs -1.183 mean kernel t-slices [ 0.    -4.677  0.   ]
12 q center/meanabs 0.869 mean kernel t-slices [ 0.    -2.151  0.   ]
12 k center/meanabs -0.272 mean kernel t-slices [ 0.    -1.069  0.   ]
12 v center/meanabs -0.432 mean kernel t-slices [0.    0.302 0.   ]
13 q center/meanabs 0.639 mean kernel t-slices [ 0.    -2.274  0.   ]
13 k center/meanabs -0.034 mean kernel t-slices [ 0.    -1.403  0.   ]
13 v center/meanabs -0.42 mean kernel t-slices [ 0.    -0.823  0.   ]
14 q center/meanabs 1.371 mean kernel t-slices [0.    7.332 0.   ]
14 k center/meanabs 0.29 mean kernel t-slices [ 0.    -2.126  0.   ]
14 v center/meanabs 0.882 mean kernel t-slices [0.    0.577 0.   ]
15 q center/meanabs 0.37 mean kernel t-slices [0.    0.442 0.   ]
15 k center/meanabs 1.033 mean kernel t-slices [0.    0.963 0.   ]
15 v center/meanabs -2.198 mean kernel t-slices [ 0.    -0.088  0.   ]
13 [0.81559 0.83053 0.732   0.73043 0.57379 0.68913 1.01464 1.29169 0.93887
 0.76898 0.72052 0.72896 0.82816 0.83485 0.96731]
13 [8.30020e-01 9.02570e-01 8.39110e-01 9.81110e-01 1.03391e+00 8.54520e-01
 8.45220e-01 9.75140e-01 7.84930e-01 8.53850e-01 8.16150e-01 9.09450e-01
 9.02850e-01 1.00829e+00 8.48250e-01 9.65060e-01 8.74580e-01 7.95780e-01
 6.61770e-01 9.28450e-01 8.29060e-01 9.64950e-01 8.78120e-01 9.31920e-01
 8.41040e-01 9.83410e-01 1.00000e-04]
14 [0.95606 0.77754 0.77678 0.83949 0.75361 0.84474 0.91098 1.47739 0.96426
 0.75903 0.7594  0.73196 0.93872 0.98199 0.88326]
14 [1.06739e+00 8.63670e-01 1.20038e+00 9.59020e-01 1.04394e+00 9.59690e-01
 9.40640e-01 8.74280e-01 1.02408e+00 9.43930e-01 9.19750e-01 7.88020e-01
 1.02709e+00 9.58760e-01 8.59550e-01 8.64660e-01 9.06850e-01 1.05591e+00
 1.05783e+00 1.11465e+00 9.77430e-01 1.00015e+00 9.14460e-01 9.92700e-01
 9.99910e-01 1.31900e+00 1.00000e-04]
15 [1.2e-04 1.1e-04 1.0e-04 1.0e-04 9.0e-05 1.1e-04 1.0e-04 1.0e-04 9.0e-05
 1.1e-04 1.0e-04 1.0e-04 1.0e-04 1.1e-04 9.0e-05]
15 [1.0e-04 1.0e-04 1.0e-04 9.0e-05 1.0e-04 1.0e-04 9.0e-05 1.1e-04 1.0e-04
 1.1e-04 1.0e-04 1.0e-04 1.1e-04]
```

</details>

### Turn 2 · model

```python
import numpy as np
def corr(a,b): return np.corrcoef(a,b)[0,1]
for b in range(16):
    w0=W[f'blocks.{b}.mlp.0.weight']; b0=W[f'blocks.{b}.mlp.0.bias']; w3=W[f'blocks.{b}.mlp.3.weight']
    r0=np.linalg.norm(w0,axis=1); c3=np.linalg.norm(w3,axis=0)
    print(b,'mlp corr rownorm-colnorm',round(corr(r0,c3),3),'bias-rownorm',round(corr(b0,r0),3),'bias-colnorm',round(corr(b0,c3),3))
```

<details><summary>Sandbox output of code run 2 (1,160 characters)</summary>

```
0 mlp corr rownorm-colnorm 0.908 bias-rownorm -0.55 bias-colnorm -0.611
1 mlp corr rownorm-colnorm 0.425 bias-rownorm -0.402 bias-colnorm -0.154
2 mlp corr rownorm-colnorm 0.989 bias-rownorm -0.967 bias-colnorm -0.96
3 mlp corr rownorm-colnorm 0.272 bias-rownorm -0.367 bias-colnorm -0.604
4 mlp corr rownorm-colnorm 0.355 bias-rownorm -0.442 bias-colnorm -0.443
5 mlp corr rownorm-colnorm 0.459 bias-rownorm -0.363 bias-colnorm -0.371
6 mlp corr rownorm-colnorm 0.531 bias-rownorm -0.074 bias-colnorm -0.16
7 mlp corr rownorm-colnorm 0.65 bias-rownorm 0.082 bias-colnorm -0.063
8 mlp corr rownorm-colnorm 0.639 bias-rownorm 0.129 bias-colnorm -0.098
9 mlp corr rownorm-colnorm 0.586 bias-rownorm 0.145 bias-colnorm -0.152
10 mlp corr rownorm-colnorm 0.512 bias-rownorm -0.028 bias-colnorm -0.289
11 mlp corr rownorm-colnorm 0.52 bias-rownorm 0.074 bias-colnorm -0.207
12 mlp corr rownorm-colnorm 0.459 bias-rownorm -0.049 bias-colnorm -0.249
13 mlp corr rownorm-colnorm 0.286 bias-rownorm 0.079 bias-colnorm -0.166
14 mlp corr rownorm-colnorm 0.437 bias-rownorm 0.155 bias-colnorm -0.32
15 mlp corr rownorm-colnorm 0.306 bias-rownorm 0.065 bias-colnorm -0.36
```

</details>

### Turn 3 · model

```python
import numpy as np
def corr(a,b): return np.corrcoef(a,b)[0,1]
for b in range(16):
    n1w=W[f'blocks.{b}.norm1.weight']; n2w=W[f'blocks.{b}.norm2.weight']
    q=W[f'blocks.{b}.attn.qkv.weight']; m0=W[f'blocks.{b}.mlp.0.weight']
    print(b,'n1w~qkvcol',round(corr(np.abs(n1w),np.linalg.norm(q,axis=0)),3),'n2w~mlp0col',round(corr(np.abs(n2w),np.linalg.norm(m0,axis=0)),3),
          'argmin biases', np.argmin(W[f'blocks.{b}.mlp.3.bias']), np.argmin(W[f'blocks.{b}.attn.project.0.bias']),np.argmax(W[f'blocks.{b}.mlp.3.bias']),np.argmax(W[f'blocks.{b}.attn.project.0.bias']),
          'n1 min', np.argmin(np.abs(n1w)), 'n2min',np.argmin(np.abs(n2w)))
```

<details><summary>Sandbox output of code run 3 (1,396 characters)</summary>

```
0 n1w~qkvcol 0.079 n2w~mlp0col -0.156 argmin biases 46 35 62 57 n1 min 88 n2min 49
1 n1w~qkvcol -0.186 n2w~mlp0col 0.242 argmin biases 93 93 170 94 n1 min 19 n2min 149
2 n1w~qkvcol 0.174 n2w~mlp0col -0.016 argmin biases 93 93 170 148 n1 min 75 n2min 170
3 n1w~qkvcol -0.434 n2w~mlp0col 0.477 argmin biases 290 336 101 101 n1 min 93 n2min 68
4 n1w~qkvcol 0.095 n2w~mlp0col 0.563 argmin biases 205 225 101 101 n1 min 59 n2min 289
5 n1w~qkvcol 0.036 n2w~mlp0col 0.697 argmin biases 322 381 101 101 n1 min 381 n2min 345
6 n1w~qkvcol -0.173 n2w~mlp0col 0.63 argmin biases 336 307 101 101 n1 min 101 n2min 345
7 n1w~qkvcol -0.44 n2w~mlp0col 0.566 argmin biases 336 375 101 101 n1 min 336 n2min 86
8 n1w~qkvcol -0.469 n2w~mlp0col 0.402 argmin biases 0 98 101 101 n1 min 101 n2min 345
9 n1w~qkvcol -0.342 n2w~mlp0col 0.32 argmin biases 336 205 101 101 n1 min 101 n2min 345
10 n1w~qkvcol -0.137 n2w~mlp0col 0.11 argmin biases 165 276 101 101 n1 min 357 n2min 345
11 n1w~qkvcol -0.281 n2w~mlp0col 0.107 argmin biases 96 276 101 101 n1 min 357 n2min 276
12 n1w~qkvcol -0.27 n2w~mlp0col 0.236 argmin biases 96 95 101 101 n1 min 101 n2min 276
13 n1w~qkvcol -0.334 n2w~mlp0col 0.172 argmin biases 94 276 101 101 n1 min 101 n2min 276
14 n1w~qkvcol -0.428 n2w~mlp0col 0.769 argmin biases 378 378 732 74 n1 min 101 n2min 402
15 n1w~qkvcol 0.392 n2w~mlp0col 0.827 argmin biases 378 378 732 353 n1 min 42 n2min 722
```

</details>

### Turn 4 · model

```python
import numpy as np
def corr(a,b): return np.corrcoef(a,b)[0,1]
feats={
 'n1w':lambda b:W[f'blocks.{b}.norm1.weight'],
 'n1b':lambda b:W[f'blocks.{b}.norm1.bias'],
 'n2w':lambda b:W[f'blocks.{b}.norm2.weight'],
 'n2b':lambda b:W[f'blocks.{b}.norm2.bias'],
 'qkvcol':lambda b:np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0),
 'mlp0col':lambda b:np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0),
 'projrow':lambda b:np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1),
 'projb':lambda b:W[f'blocks.{b}.attn.project.0.bias'],
 'mlp3row':lambda b:np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1),
 'mlp3b':lambda b:W[f'blocks.{b}.mlp.3.bias'],
}
for name,f in feats.items():
    print(name, [round(corr(f(b),f(b+1)),2) for b in range(3,13)])
```

<details><summary>Sandbox output of code run 4 (786 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 18, in <module>
    print(name, [round(corr(f(b),f(b+1)),2) for b in range(3,13)])
                       ~~~~^^^^^^^^^^^^^
  File "<string>", line 4, in corr
    def corr(a,b): return np.corrcoef(a,b)[0,1]
                          ~~~~~~~~~~~^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py", line 3029, in corrcoef
    c = cov(x, y, rowvar, dtype=dtype)
  File "/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py", line 2837, in cov
    X = np.concatenate((X, y), axis=0)
ValueError: all the input array dimensions except for the concatenation axis must match exactly, but along dimension 1, the array at index 0 has size 192 and the array at index 1 has size 384
```

</details>

### Turn 5 · model

```python
import numpy as np
def corr(a,b): return np.corrcoef(a,b)[0,1]
feats={
 'n1w':lambda b:W[f'blocks.{b}.norm1.weight'],
 'n1b':lambda b:W[f'blocks.{b}.norm1.bias'],
 'n2w':lambda b:W[f'blocks.{b}.norm2.weight'],
 'n2b':lambda b:W[f'blocks.{b}.norm2.bias'],
 'qkvcol':lambda b:np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0),
 'mlp0col':lambda b:np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0),
 'projrow':lambda b:np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1),
 'projb':lambda b:W[f'blocks.{b}.attn.project.0.bias'],
 'mlp3row':lambda b:np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1),
 'mlp3b':lambda b:W[f'blocks.{b}.mlp.3.bias'],
}
for name,f in feats.items():
    out=[]
    for b in range(0,15):
        try: out.append(round(corr(f(b),f(b+1)),2))
        except: out.append(None)
    print(name, out)
```

<details><summary>Sandbox output of code run 5 (2,401 characters)</summary>

```
n1w [np.float64(0.82), None, np.float64(0.28), None, np.float64(0.82), np.float64(0.85), np.float64(0.9), np.float64(0.94), np.float64(0.91), np.float64(0.9), np.float64(0.88), np.float64(0.84), np.float64(0.89), np.float64(0.73), None]
n1b [np.float64(0.56), None, np.float64(0.81), None, np.float64(0.87), np.float64(0.93), np.float64(0.91), np.float64(0.92), np.float64(0.93), np.float64(0.92), np.float64(0.92), np.float64(0.96), np.float64(0.93), np.float64(0.96), None]
n2w [None, np.float64(0.4), None, np.float64(0.76), np.float64(0.84), np.float64(0.92), np.float64(0.89), np.float64(0.91), np.float64(0.92), np.float64(0.95), np.float64(0.93), np.float64(0.93), np.float64(0.91), None, np.float64(0.9)]
n2b [None, np.float64(0.72), None, np.float64(0.73), np.float64(0.88), np.float64(0.92), np.float64(0.92), np.float64(0.94), np.float64(0.89), np.float64(0.91), np.float64(0.91), np.float64(0.91), np.float64(0.92), None, np.float64(0.64)]
qkvcol [np.float64(0.29), None, np.float64(0.54), None, np.float64(0.49), np.float64(0.58), np.float64(0.54), np.float64(0.67), np.float64(0.68), np.float64(0.58), np.float64(0.55), np.float64(0.66), np.float64(0.69), np.float64(0.56), None]
mlp0col [None, np.float64(0.35), None, np.float64(0.35), np.float64(0.81), np.float64(0.76), np.float64(0.59), np.float64(0.83), np.float64(0.79), np.float64(0.76), np.float64(0.8), np.float64(0.81), np.float64(0.81), None, np.float64(0.8)]
projrow [None, np.float64(0.83), None, np.float64(0.55), np.float64(0.85), np.float64(0.85), np.float64(0.87), np.float64(0.85), np.float64(0.89), np.float64(0.86), np.float64(0.89), np.float64(0.92), np.float64(0.93), None, np.float64(0.69)]
projb [None, np.float64(0.48), None, np.float64(0.28), np.float64(0.74), np.float64(0.71), np.float64(0.77), np.float64(0.73), np.float64(0.83), np.float64(0.81), np.float64(0.7), np.float64(0.6), np.float64(0.69), None, np.float64(0.87)]
mlp3row [None, np.float64(0.85), None, np.float64(0.91), np.float64(0.93), np.float64(0.97), np.float64(0.98), np.float64(0.98), np.float64(0.98), np.float64(0.96), np.float64(0.97), np.float64(0.97), np.float64(0.98), None, np.float64(0.93)]
mlp3b [None, np.float64(0.81), None, np.float64(0.86), np.float64(0.91), np.float64(0.92), np.float64(0.94), np.float64(0.94), np.float64(0.94), np.float64(0.92), np.float64(0.96), np.float64(0.96), np.float64(0.67), None, np.float64(0.92)]
```

</details>

### Turn 6 · model

```python
import numpy as np
def corr(a,b): return np.corrcoef(a,b)[0,1]
for b in range(16):
    qkv=W[f'blocks.{b}.attn.qkv.weight']; P=W[f'blocks.{b}.attn.project.0.weight']
    dout=P.shape[0]; nh=dout//96
    pc=np.linalg.norm(P,axis=0).reshape(nh,96)
    vn=np.abs(W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'])
    qn=np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.weight']); kn=np.abs(W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'])
    q,k,v=np.split(qkv,3,0)
    vr=np.linalg.norm(v,axis=1).reshape(nh,96); qr=np.linalg.norm(q,axis=1).reshape(nh,96); kr=np.linalg.norm(k,axis=1).reshape(nh,96)
    print(b,nh,'vnorm~projcol',[round(corr(vn,pc[h]),2) for h in range(nh)],'qn~kn',round(corr(qn,kn),2),
          'vr~pc',[round(corr(vr[h],pc[h]),2) for h in range(nh)])
```

<details><summary>Sandbox output of code run 6 (2,974 characters)</summary>

```
0 1 vnorm~projcol [np.float64(-0.09)] qn~kn -0.28 vr~pc [np.float64(0.32)]
1 2 vnorm~projcol [np.float64(-0.16), np.float64(0.12)] qn~kn 0.3 vr~pc [np.float64(0.12), np.float64(0.32)]
2 2 vnorm~projcol [np.float64(-0.12), np.float64(-0.01)] qn~kn -0.58 vr~pc [np.float64(0.39), np.float64(0.2)]
3 4 vnorm~projcol [np.float64(-0.47), np.float64(-0.52), np.float64(0.04), np.float64(0.07)] qn~kn 0.15 vr~pc [np.float64(0.34), np.float64(0.29), np.float64(0.11), np.float64(0.03)]
4 4 vnorm~projcol [np.float64(-0.08), np.float64(-0.24), np.float64(-0.42), np.float64(-0.39)] qn~kn -0.35 vr~pc [np.float64(0.27), np.float64(-0.03), np.float64(0.22), np.float64(0.01)]
5 4 vnorm~projcol [np.float64(-0.08), np.float64(-0.27), np.float64(-0.17), np.float64(-0.19)] qn~kn -0.39 vr~pc [np.float64(0.16), np.float64(0.19), np.float64(0.34), np.float64(0.2)]
6 4 vnorm~projcol [np.float64(-0.27), np.float64(-0.01), np.float64(-0.24), np.float64(-0.18)] qn~kn -0.36 vr~pc [np.float64(0.17), np.float64(0.54), np.float64(0.38), np.float64(-0.02)]
7 4 vnorm~projcol [np.float64(-0.03), np.float64(-0.35), np.float64(-0.48), np.float64(-0.13)] qn~kn -0.64 vr~pc [np.float64(0.05), np.float64(0.32), np.float64(0.13), np.float64(0.2)]
8 4 vnorm~projcol [np.float64(0.07), np.float64(0.24), np.float64(0.08), np.float64(-0.09)] qn~kn -0.39 vr~pc [np.float64(0.17), np.float64(0.44), np.float64(0.28), np.float64(0.35)]
9 4 vnorm~projcol [np.float64(0.03), np.float64(0.11), np.float64(0.15), np.float64(0.31)] qn~kn -0.35 vr~pc [np.float64(0.48), np.float64(-0.02), np.float64(0.13), np.float64(0.55)]
10 4 vnorm~projcol [np.float64(0.08), np.float64(0.17), np.float64(0.26), np.float64(0.16)] qn~kn -0.5 vr~pc [np.float64(0.26), np.float64(0.54), np.float64(0.03), np.float64(0.51)]
11 4 vnorm~projcol [np.float64(0.09), np.float64(0.27), np.float64(0.07), np.float64(0.12)] qn~kn -0.5 vr~pc [np.float64(0.31), np.float64(0.16), np.float64(0.12), np.float64(0.56)]
12 4 vnorm~projcol [np.float64(0.08), np.float64(-0.01), np.float64(0.18), np.float64(0.42)] qn~kn -0.39 vr~pc [np.float64(0.52), np.float64(0.51), np.float64(0.48), np.float64(0.72)]
13 4 vnorm~projcol [np.float64(0.05), np.float64(0.02), np.float64(0.21), np.float64(0.15)] qn~kn -0.1 vr~pc [np.float64(0.62), np.float64(0.46), np.float64(0.26), np.float64(0.48)]
14 8 vnorm~projcol [np.float64(0.11), np.float64(0.24), np.float64(0.09), np.float64(-0.01), np.float64(0.09), np.float64(-0.09), np.float64(0.16), np.float64(0.21)] qn~kn -0.46 vr~pc [np.float64(0.19), np.float64(0.26), np.float64(0.26), np.float64(-0.3), np.float64(0.56), np.float64(0.52), np.float64(0.4), np.float64(0.17)]
15 8 vnorm~projcol [np.float64(0.23), np.float64(0.26), np.float64(0.32), np.float64(0.36), np.float64(0.42), np.float64(0.49), np.float64(0.19), np.float64(0.25)] qn~kn 0.51 vr~pc [np.float64(0.13), np.float64(0.19), np.float64(-0.0), np.float64(-0.05), np.float64(-0.01), np.float64(0.18), np.float64(0.01), np.float64(0.17)]
```

</details>

### Turn 7 · model

```python
import numpy as np
for b in range(16):
    for n in ['h','w','t']:
        r=W[f'blocks.{b}.attn.rel_pos_{n}']; nr=np.linalg.norm(r,axis=1)
        small=np.where(nr<0.01)[0]
        print(b,n,r.shape[0],'small rows',small, 'minnorm',round(nr.min(),4),'median',round(np.median(nr),3))
```

<details><summary>Sandbox output of code run 7 (2,561 characters)</summary>

```
0 h 111 small rows [104 105 106 107 108 109 110] minnorm 1e-04 median 0.582
0 w 111 small rows [104 105 106 107 108 109 110] minnorm 1e-04 median 0.554
0 t 15 small rows [] minnorm 0.2911 median 0.406
1 h 55 small rows [54] minnorm 1e-04 median 0.729
1 w 55 small rows [54] minnorm 1e-04 median 0.686
1 t 15 small rows [] minnorm 0.6426 median 0.953
2 h 55 small rows [52 53 54] minnorm 1e-04 median 0.818
2 w 55 small rows [52 53 54] minnorm 1e-04 median 0.771
2 t 15 small rows [] minnorm 0.577 median 0.694
3 h 27 small rows [] minnorm 1.0908 median 1.604
3 w 27 small rows [] minnorm 1.1163 median 1.299
3 t 15 small rows [] minnorm 0.7758 median 0.988
4 h 27 small rows [26] minnorm 1e-04 median 1.06
4 w 27 small rows [26] minnorm 1e-04 median 1.01
4 t 15 small rows [] minnorm 0.7284 median 0.966
5 h 27 small rows [26] minnorm 1e-04 median 1.494
5 w 27 small rows [26] minnorm 1e-04 median 1.274
5 t 15 small rows [] minnorm 0.7267 median 1.117
6 h 27 small rows [26] minnorm 1e-04 median 1.372
6 w 27 small rows [26] minnorm 1e-04 median 1.35
6 t 15 small rows [] minnorm 0.6988 median 0.858
7 h 27 small rows [26] minnorm 1e-04 median 1.342
7 w 27 small rows [26] minnorm 1e-04 median 1.429
7 t 15 small rows [] minnorm 1.1172 median 1.321
8 h 27 small rows [26] minnorm 1e-04 median 1.37
8 w 27 small rows [26] minnorm 1e-04 median 1.31
8 t 15 small rows [] minnorm 0.798 median 0.897
9 h 27 small rows [26] minnorm 1e-04 median 1.16
9 w 27 small rows [26] minnorm 1e-04 median 1.16
9 t 15 small rows [] minnorm 0.9203 median 1.058
10 h 27 small rows [26] minnorm 1e-04 median 1.278
10 w 27 small rows [26] minnorm 1e-04 median 1.166
10 t 15 small rows [] minnorm 0.7792 median 0.959
11 h 27 small rows [26] minnorm 1e-04 median 0.876
11 w 27 small rows [26] minnorm 1e-04 median 1.028
11 t 15 small rows [] minnorm 0.5539 median 0.716
12 h 27 small rows [26] minnorm 1e-04 median 0.896
12 w 27 small rows [26] minnorm 1e-04 median 0.816
12 t 15 small rows [] minnorm 0.6362 median 0.869
13 h 27 small rows [26] minnorm 1e-04 median 0.875
13 w 27 small rows [26] minnorm 1e-04 median 0.83
13 t 15 small rows [] minnorm 0.5738 median 0.816
14 h 27 small rows [26] minnorm 1e-04 median 0.96
14 w 27 small rows [26] minnorm 1e-04 median 0.924
14 t 15 small rows [] minnorm 0.732 median 0.845
15 h 13 small rows [ 0  1  2  3  4  5  6  7  8  9 10 11 12] minnorm 1e-04 median 0.0
15 w 13 small rows [ 0  1  2  3  4  5  6  7  8  9 10 11 12] minnorm 1e-04 median 0.0
15 t 15 small rows [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14] minnorm 1e-04 median 0.0
```

</details>

### Turn 8 · model

```python
import numpy as np
w=W['conv_proj.weight']
print('per in-ch norm',np.linalg.norm(w,axis=(0,2,3,4)))
print('per t norm',np.linalg.norm(w,axis=(0,1,3,4)))
print('per in-ch mean',w.mean(axis=(0,2,3,4)))
# correlation between input channels kernels
for i in range(3):
    for j in range(3):
        print(i,j,round(np.corrcoef(w[:,i].ravel(),w[:,j].ravel())[0,1],3),end='; ')
print()
for i in range(3):
    for j in range(3):
        print('t',i,j,round(np.corrcoef(w[:,:,i].ravel(),w[:,:,j].ravel())[0,1],3),end='; ')
print()
b=W['conv_proj.bias']; print(np.round(np.sort(b),2))
on=np.linalg.norm(w.reshape(96,-1),axis=1); print(np.round(on,2))
print(np.corrcoef(on,np.abs(b))[0,1])
```

<details><summary>Sandbox output of code run 8 (402 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 5, in <module>
    print('per in-ch norm',np.linalg.norm(w,axis=(0,2,3,4)))
                           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.
```

</details>

### Turn 9 · model

```python
import numpy as np
w=W['conv_proj.weight']
nrm=lambda a,ax: np.sqrt((a**2).sum(axis=ax))
print('per in-ch norm',nrm(w,(0,2,3,4)))
print('per t norm',nrm(w,(0,1,3,4)))
print('per in-ch mean',w.mean(axis=(0,2,3,4)))
for i in range(3):
    for j in range(3):
        print(i,j,round(np.corrcoef(w[:,i].ravel(),w[:,j].ravel())[0,1],3),end='; ')
print()
for i in range(3):
    for j in range(3):
        print('t',i,j,round(np.corrcoef(w[:,:,i].ravel(),w[:,:,j].ravel())[0,1],3),end='; ')
print()
b=W['conv_proj.bias']; print(np.round(np.sort(b),2))
on=nrm(w.reshape(96,-1),1); print(np.round(on,2))
print(np.corrcoef(on,np.abs(b))[0,1])
```

<details><summary>Sandbox output of code run 9 (1,730 characters)</summary>

```
per in-ch norm [8.77576  9.862716 8.502942]
per t norm [ 0.       15.703091  0.      ]
per in-ch mean [ 0.00323976 -0.0043353   0.00328522]
0 0 1.0; 0 1 0.513; 0 2 0.385; 1 0 0.513; 1 1 1.0; 1 2 0.608; 2 0 0.385; 2 1 0.608; 2 2 1.0; 
/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3037: RuntimeWarning: invalid value encountered in divide
  c /= stddev[:, None]
t 0 0 nan; /usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3038: RuntimeWarning: invalid value encountered in divide
  c /= stddev[None, :]
t 0 1 nan; t 0 2 nan; t 1 0 nan; t 1 1 1.0; t 1 2 nan; t 2 0 nan; t 2 1 nan; t 2 2 nan; 
[-4.19 -3.11 -2.28 -1.73 -1.59 -1.35 -1.32 -1.28 -1.11 -1.08 -1.05 -1.
 -0.9  -0.74 -0.74 -0.72 -0.71 -0.69 -0.66 -0.65 -0.65 -0.64 -0.61 -0.52
 -0.45 -0.44 -0.4  -0.37 -0.36 -0.36 -0.32 -0.31 -0.31 -0.31 -0.29 -0.27
 -0.26 -0.26 -0.25 -0.24 -0.23 -0.22 -0.2  -0.16 -0.13 -0.09 -0.08 -0.05
 -0.02 -0.02 -0.02 -0.01  0.04  0.07  0.08  0.14  0.15  0.15  0.15  0.18
  0.21  0.22  0.26  0.32  0.32  0.33  0.4   0.45  0.45  0.49  0.51  0.52
  0.53  0.54  0.54  0.56  0.59  0.59  0.75  0.76  0.77  0.88  0.89  0.9
  0.96  1.03  1.04  1.11  1.27  1.28  1.33  2.    2.08  2.4   2.78  4.21]
[1.39 1.54 1.06 1.78 1.63 1.72 1.47 0.72 2.01 1.82 0.92 1.78 1.24 1.39
 1.76 1.6  1.64 1.87 1.25 1.24 0.85 1.69 1.43 0.99 1.39 1.77 1.71 1.8
 1.43 1.38 1.47 1.03 1.51 1.59 1.64 1.21 1.9  1.4  1.56 1.76 1.6  1.34
 1.43 1.57 1.85 1.78 1.98 1.79 2.   1.39 1.29 1.48 1.57 1.65 1.85 1.9
 1.84 0.66 2.   1.64 1.59 1.65 2.04 2.26 0.88 1.62 0.93 1.28 1.51 1.74
 1.69 1.77 1.22 2.08 2.08 1.53 1.7  1.16 1.73 1.85 1.95 1.95 1.47 1.98
 1.14 2.11 1.58 1.66 1.28 1.78 1.99 1.15 1.56 1.78 1.44 1.6 ]
-0.5193304561978729
```

</details>

### Turn 10 · model

```python
import numpy as np
for k,v in W.items():
    if v.ndim==5:
        n=np.sqrt((v**2).sum(axis=tuple(i for i in range(5) if i!=2)))
        print(k, np.round(n,5), 'zeros frac', (v==0).mean().round(3))
```

<details><summary>Sandbox output of code run 10 (3,714 characters)</summary>

```
conv_proj.weight [ 0.      15.70309  0.     ] zeros frac 0.667
blocks.0.attn.pool_q.pool.weight [0.      4.42493 0.     ] zeros frac 0.667
blocks.0.attn.pool_k.pool.weight [0.      4.58098 0.     ] zeros frac 0.667
blocks.0.attn.pool_v.pool.weight [0.      5.19407 0.     ] zeros frac 0.667
blocks.1.attn.pool_q.pool.weight [0.      3.80637 0.     ] zeros frac 0.667
blocks.1.attn.pool_k.pool.weight [0.     4.6515 0.    ] zeros frac 0.667
blocks.1.attn.pool_v.pool.weight [0.      4.18415 0.     ] zeros frac 0.667
blocks.2.attn.pool_q.pool.weight [0.      4.40369 0.     ] zeros frac 0.667
blocks.2.attn.pool_k.pool.weight [0.      4.99163 0.     ] zeros frac 0.667
blocks.2.attn.pool_v.pool.weight [0.      4.52473 0.     ] zeros frac 0.667
blocks.3.attn.pool_q.pool.weight [0.      3.75333 0.     ] zeros frac 0.667
blocks.3.attn.pool_k.pool.weight [0.      4.57751 0.     ] zeros frac 0.667
blocks.3.attn.pool_v.pool.weight [0.      4.03146 0.     ] zeros frac 0.667
blocks.4.attn.pool_q.pool.weight [0.      4.39876 0.     ] zeros frac 0.667
blocks.4.attn.pool_k.pool.weight [0.      4.59605 0.     ] zeros frac 0.667
blocks.4.attn.pool_v.pool.weight [0.      4.19154 0.     ] zeros frac 0.667
blocks.5.attn.pool_q.pool.weight [0.      3.99407 0.     ] zeros frac 0.667
blocks.5.attn.pool_k.pool.weight [0.      4.17634 0.     ] zeros frac 0.667
blocks.5.attn.pool_v.pool.weight [0.      4.16605 0.     ] zeros frac 0.667
blocks.6.attn.pool_q.pool.weight [0.      4.36484 0.     ] zeros frac 0.667
blocks.6.attn.pool_k.pool.weight [0.      4.12427 0.     ] zeros frac 0.667
blocks.6.attn.pool_v.pool.weight [0.      4.20367 0.     ] zeros frac 0.667
blocks.7.attn.pool_q.pool.weight [0.      4.06078 0.     ] zeros frac 0.667
blocks.7.attn.pool_k.pool.weight [0.      4.41239 0.     ] zeros frac 0.667
blocks.7.attn.pool_v.pool.weight [0.      4.42563 0.     ] zeros frac 0.667
blocks.8.attn.pool_q.pool.weight [0.      4.05006 0.     ] zeros frac 0.667
blocks.8.attn.pool_k.pool.weight [0.      4.11128 0.     ] zeros frac 0.667
blocks.8.attn.pool_v.pool.weight [0.      4.09375 0.     ] zeros frac 0.667
blocks.9.attn.pool_q.pool.weight [0.      4.03594 0.     ] zeros frac 0.667
blocks.9.attn.pool_k.pool.weight [0.     4.0217 0.    ] zeros frac 0.667
blocks.9.attn.pool_v.pool.weight [0.      4.17985 0.     ] zeros frac 0.667
blocks.10.attn.pool_q.pool.weight [0.      4.16753 0.     ] zeros frac 0.667
blocks.10.attn.pool_k.pool.weight [0.      4.20497 0.     ] zeros frac 0.667
blocks.10.attn.pool_v.pool.weight [0.     4.2944 0.    ] zeros frac 0.667
blocks.11.attn.pool_q.pool.weight [0.      4.57567 0.     ] zeros frac 0.667
blocks.11.attn.pool_k.pool.weight [0.      3.82754 0.     ] zeros frac 0.667
blocks.11.attn.pool_v.pool.weight [0.      4.17978 0.     ] zeros frac 0.667
blocks.12.attn.pool_q.pool.weight [0.      5.06854 0.     ] zeros frac 0.667
blocks.12.attn.pool_k.pool.weight [0.     3.9326 0.    ] zeros frac 0.667
blocks.12.attn.pool_v.pool.weight [0.      4.12211 0.     ] zeros frac 0.667
blocks.13.attn.pool_q.pool.weight [0.      5.06211 0.     ] zeros frac 0.667
blocks.13.attn.pool_k.pool.weight [0.      3.70976 0.     ] zeros frac 0.667
blocks.13.attn.pool_v.pool.weight [0.      3.58539 0.     ] zeros frac 0.667
blocks.14.attn.pool_q.pool.weight [0.      4.62347 0.     ] zeros frac 0.667
blocks.14.attn.pool_k.pool.weight [0.     3.9009 0.    ] zeros frac 0.667
blocks.14.attn.pool_v.pool.weight [0.      4.18803 0.     ] zeros frac 0.667
blocks.15.attn.pool_q.pool.weight [0.      0.00295 0.     ] zeros frac 0.667
blocks.15.attn.pool_k.pool.weight [0.      4.27558 0.     ] zeros frac 0.667
blocks.15.attn.pool_v.pool.weight [0.      4.77778 0.     ] zeros frac 0.667
```

</details>

### Turn 11 · model

```python
import numpy as np
for b in [0,1,2,3,4,8,12,14,15]:
    for p in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0,1]
        if b==15 and p=='q': w=w*1000
        print(b,p,'mean kernel\n',np.round(w.mean(0),3).tolist(),' meanabs',np.round(np.abs(w).mean(0),3).tolist())
```

<details><summary>Sandbox output of code run 11 (11,428 characters)</summary>

```
0 q mean kernel
 [[0.0020000000949949026, 0.0010000000474974513, -0.006000000052154064], [0.00800000037997961, 0.026000000536441803, -0.003000000026077032], [-0.01600000075995922, -0.026000000536441803, -0.007000000216066837]]  meanabs [[0.05900000035762787, 0.10700000077486038, 0.06599999964237213], [0.0989999994635582, 0.20999999344348907, 0.14499999582767487], [0.07000000029802322, 0.13300000131130219, 0.09099999815225601]]
0 k mean kernel
 [[-0.05000000074505806, -0.03799999877810478, -0.004000000189989805], [-0.01600000075995922, 0.004999999888241291, -0.014000000432133675], [-0.006000000052154064, 0.0020000000949949026, 0.0020000000949949026]]  meanabs [[0.2240000069141388, 0.12099999934434891, 0.11100000143051147], [0.14399999380111694, 0.0949999988079071, 0.08100000023841858], [0.12800000607967377, 0.08900000154972076, 0.07400000095367432]]
0 v mean kernel
 [[0.03200000151991844, 0.01600000075995922, 0.007000000216066837], [0.019999999552965164, 0.009999999776482582, 0.010999999940395355], [0.006000000052154064, 0.0020000000949949026, -0.004000000189989805]]  meanabs [[0.3100000023841858, 0.14900000393390656, 0.125], [0.17399999499320984, 0.09099999815225601, 0.08399999886751175], [0.14900000393390656, 0.0820000022649765, 0.08100000023841858]]
1 q mean kernel
 [[-0.010999999940395355, -0.014000000432133675, -0.006000000052154064], [0.012000000104308128, 0.00800000037997961, 0.003000000026077032], [0.004999999888241291, 0.01899999938905239, 0.0010000000474974513]]  meanabs [[0.0860000029206276, 0.08299999684095383, 0.0860000029206276], [0.08799999952316284, 0.1550000011920929, 0.11400000005960464], [0.07900000363588333, 0.11699999868869781, 0.10000000149011612]]
1 k mean kernel
 [[-0.014999999664723873, 0.010999999940395355, -0.004999999888241291], [-0.012000000104308128, -0.013000000268220901, -0.007000000216066837], [-0.004000000189989805, -0.03099999949336052, -0.029999999329447746]]  meanabs [[0.11999999731779099, 0.10100000351667404, 0.11800000071525574], [0.11599999666213989, 0.11599999666213989, 0.12300000339746475], [0.13600000739097595, 0.12800000607967377, 0.16500000655651093]]
1 v mean kernel
 [[-0.014000000432133675, -0.017999999225139618, -0.006000000052154064], [0.006000000052154064, -0.004000000189989805, 0.004999999888241291], [-0.01600000075995922, -0.004000000189989805, 0.0020000000949949026]]  meanabs [[0.10100000351667404, 0.08399999886751175, 0.11999999731779099], [0.0860000029206276, 0.09300000220537186, 0.10400000214576721], [0.11900000274181366, 0.11999999731779099, 0.16200000047683716]]
2 q mean kernel
 [[0.003000000026077032, 0.012000000104308128, 0.0010000000474974513], [0.007000000216066837, -0.0020000000949949026, 0.009999999776482582], [0.0010000000474974513, -0.004000000189989805, 0.017999999225139618]]  meanabs [[0.0689999982714653, 0.11500000208616257, 0.0729999989271164], [0.11900000274181366, 0.20200000703334808, 0.13099999725818634], [0.07400000095367432, 0.13300000131130219, 0.09600000083446503]]
2 k mean kernel
 [[-0.0, 0.008999999612569809, -0.009999999776482582], [0.007000000216066837, 0.01899999938905239, 0.00800000037997961], [0.02199999988079071, 0.027000000700354576, 0.00800000037997961]]  meanabs [[0.125, 0.125, 0.16599999368190765], [0.11800000071525574, 0.1080000028014183, 0.1379999965429306], [0.14800000190734863, 0.13199999928474426, 0.18299999833106995]]
2 v mean kernel
 [[0.0020000000949949026, -0.006000000052154064, -0.010999999940395355], [0.003000000026077032, -0.00800000037997961, -0.017999999225139618], [0.004999999888241291, -0.004000000189989805, -0.014000000432133675]]  meanabs [[0.12099999934434891, 0.08799999952316284, 0.1509999930858612], [0.09300000220537186, 0.07100000232458115, 0.12300000339746475], [0.13899999856948853, 0.1289999932050705, 0.19200000166893005]]
3 q mean kernel
 [[-0.003000000026077032, 0.012000000104308128, 0.008999999612569809], [-0.009999999776482582, -0.008999999612569809, -0.004999999888241291], [-0.003000000026077032, 0.0020000000949949026, 0.006000000052154064]]  meanabs [[0.08399999886751175, 0.10100000351667404, 0.09200000017881393], [0.08799999952316284, 0.14000000059604645, 0.09799999743700027], [0.09600000083446503, 0.11699999868869781, 0.125]]
3 k mean kernel
 [[0.0010000000474974513, 0.00800000037997961, 0.012000000104308128], [0.003000000026077032, 0.014000000432133675, 0.029999999329447746], [0.0010000000474974513, 0.017999999225139618, 0.023000000044703484]]  meanabs [[0.05400000140070915, 0.05700000002980232, 0.07900000363588333], [0.05999999865889549, 0.1289999932050705, 0.17499999701976776], [0.07199999690055847, 0.17499999701976776, 0.2540000081062317]]
3 v mean kernel
 [[-0.013000000268220901, -0.014999999664723873, -0.02199999988079071], [0.0010000000474974513, 0.0020000000949949026, 0.0010000000474974513], [0.003000000026077032, 0.035999998450279236, 0.028999999165534973]]  meanabs [[0.04899999871850014, 0.07500000298023224, 0.09000000357627869], [0.0729999989271164, 0.10899999737739563, 0.13300000131130219], [0.08299999684095383, 0.14399999380111694, 0.20800000429153442]]
4 q mean kernel
 [[0.014999999664723873, 0.04100000113248825, -0.0], [0.003000000026077032, 0.006000000052154064, -0.003000000026077032], [-0.010999999940395355, 0.00800000037997961, 0.0010000000474974513]]  meanabs [[0.05400000140070915, 0.09799999743700027, 0.057999998331069946], [0.08399999886751175, 0.29600000381469727, 0.08500000089406967], [0.06499999761581421, 0.10700000077486038, 0.06599999964237213]]
4 k mean kernel
 [[0.012000000104308128, 0.006000000052154064, 0.020999999716877937], [0.010999999940395355, 0.029999999329447746, 0.02500000037252903], [0.003000000026077032, -0.0, 0.0010000000474974513]]  meanabs [[0.07999999821186066, 0.12600000202655792, 0.10400000214576721], [0.07999999821186066, 0.20100000500679016, 0.15800000727176666], [0.10400000214576721, 0.15700000524520874, 0.1459999978542328]]
4 v mean kernel
 [[0.014999999664723873, 0.004999999888241291, 0.0020000000949949026], [0.010999999940395355, 0.004000000189989805, -0.01899999938905239], [0.008999999612569809, -0.006000000052154064, -0.023000000044703484]]  meanabs [[0.06800000369548798, 0.0949999988079071, 0.08100000023841858], [0.06400000303983688, 0.1720000058412552, 0.13500000536441803], [0.07000000029802322, 0.14499999582767487, 0.13600000739097595]]
8 q mean kernel
 [[0.004999999888241291, 0.012000000104308128, 0.007000000216066837], [0.004999999888241291, -0.04100000113248825, -0.00800000037997961], [-0.0020000000949949026, 0.003000000026077032, 0.003000000026077032]]  meanabs [[0.06300000101327896, 0.09600000083446503, 0.07500000298023224], [0.07699999958276749, 0.2329999953508377, 0.07999999821186066], [0.07500000298023224, 0.1120000034570694, 0.07699999958276749]]
8 k mean kernel
 [[-0.0010000000474974513, 0.0020000000949949026, -0.0010000000474974513], [0.0010000000474974513, 0.004999999888241291, 0.003000000026077032], [-0.004000000189989805, -0.004999999888241291, 0.0010000000474974513]]  meanabs [[0.10100000351667404, 0.12099999934434891, 0.14499999582767487], [0.0820000022649765, 0.11999999731779099, 0.15700000524520874], [0.07800000160932541, 0.10100000351667404, 0.13099999725818634]]
8 v mean kernel
 [[-0.013000000268220901, -0.03400000184774399, -0.029999999329447746], [-0.0010000000474974513, -0.00800000037997961, -0.008999999612569809], [0.01600000075995922, 0.03400000184774399, 0.03700000047683716]]  meanabs [[0.06400000303983688, 0.1340000033378601, 0.12399999797344208], [0.05700000002980232, 0.10000000149011612, 0.1340000033378601], [0.07100000232458115, 0.125, 0.14900000393390656]]
12 q mean kernel
 [[-0.032999999821186066, -0.008999999612569809, -0.01600000075995922], [-0.0010000000474974513, 0.03700000047683716, -0.004000000189989805], [-0.00800000037997961, -0.024000000208616257, -0.032999999821186066]]  meanabs [[0.12600000202655792, 0.1459999978542328, 0.11800000071525574], [0.09600000083446503, 0.17399999499320984, 0.08699999749660492], [0.1289999932050705, 0.1459999978542328, 0.125]]
12 k mean kernel
 [[-0.006000000052154064, -0.006000000052154064, -0.019999999552965164], [-0.006000000052154064, -0.008999999612569809, 0.0020000000949949026], [0.004000000189989805, -0.0, 0.004999999888241291]]  meanabs [[0.0820000022649765, 0.09799999743700027, 0.10000000149011612], [0.07400000095367432, 0.09300000220537186, 0.11299999803304672], [0.06499999761581421, 0.14000000059604645, 0.15199999511241913]]
12 v mean kernel
 [[0.03400000184774399, 0.03500000014901161, 0.014999999664723873], [0.03200000151991844, -0.01600000075995922, -0.03700000047683716], [0.01899999938905239, -0.028999999165534973, -0.041999999433755875]]  meanabs [[0.09099999815225601, 0.1469999998807907, 0.12200000137090683], [0.0729999989271164, 0.0689999982714653, 0.10599999874830246], [0.0689999982714653, 0.15199999511241913, 0.16200000047683716]]
14 q mean kernel
 [[0.009999999776482582, 0.035999998450279236, 0.03999999910593033], [0.012000000104308128, 0.04600000008940697, 0.039000000804662704], [0.013000000268220901, 0.035999998450279236, 0.014000000432133675]]  meanabs [[0.07599999755620956, 0.08699999749660492, 0.07599999755620956], [0.07800000160932541, 0.15299999713897705, 0.12399999797344208], [0.07900000363588333, 0.13099999725818634, 0.10000000149011612]]
14 k mean kernel
 [[-0.007000000216066837, 0.0020000000949949026, -0.00800000037997961], [-0.007000000216066837, 0.008999999612569809, -0.008999999612569809], [-0.004999999888241291, -0.017000000923871994, -0.023000000044703484]]  meanabs [[0.057999998331069946, 0.12600000202655792, 0.06300000101327896], [0.061000000685453415, 0.1979999989271164, 0.06800000369548798], [0.06499999761581421, 0.13099999725818634, 0.07500000298023224]]
14 v mean kernel
 [[-0.013000000268220901, -0.03500000014901161, -0.012000000104308128], [-0.00800000037997961, 0.02800000086426735, 0.003000000026077032], [-0.003000000026077032, 0.050999999046325684, 0.006000000052154064]]  meanabs [[0.03999999910593033, 0.14499999582767487, 0.05999999865889549], [0.035999998450279236, 0.2460000067949295, 0.03700000047683716], [0.050999999046325684, 0.17000000178813934, 0.06300000101327896]]
15 q mean kernel
 [[-0.004000000189989805, 0.009999999776482582, 0.012000000104308128], [-0.00800000037997961, 0.009999999776482582, 0.003000000026077032], [-0.00800000037997961, -0.004000000189989805, 0.0020000000949949026]]  meanabs [[0.08100000023841858, 0.07699999958276749, 0.08799999952316284], [0.08100000023841858, 0.09099999815225601, 0.07599999755620956], [0.07800000160932541, 0.08699999749660492, 0.0820000022649765]]
15 k mean kernel
 [[0.0010000000474974513, -0.007000000216066837, 0.003000000026077032], [0.00800000037997961, 0.03799999877810478, -0.0020000000949949026], [0.0010000000474974513, -0.006000000052154064, -0.0]]  meanabs [[0.06700000166893005, 0.12399999797344208, 0.07500000298023224], [0.08900000154972076, 0.20399999618530273, 0.09700000286102295], [0.10400000214576721, 0.16500000655651093, 0.07900000363588333]]
15 v mean kernel
 [[-0.007000000216066837, 0.03099999949336052, 0.020999999716877937], [0.039000000804662704, -0.09200000017881393, -0.017000000923871994], [0.019999999552965164, -0.017000000923871994, 0.017000000923871994]]  meanabs [[0.07199999690055847, 0.1809999942779541, 0.07000000029802322], [0.10199999809265137, 0.1979999989271164, 0.10400000214576721], [0.09200000017881393, 0.22200000286102295, 0.08699999749660492]]
```

</details>

### Turn 12 · model

```python
import numpy as np
for k,v in W.items():
    z=(v==0).sum()
    if z>0 and v.ndim!=5: print(k,v.shape,z)
# duplicates / identical rows
print('done')
```

<details><summary>Sandbox output of code run 12 (5 characters)</summary>

```
done
```

</details>

### Turn 13 · model

```python
import numpy as np
from scipy import stats
w=W['blocks.15.attn.pool_q.pool.weight'][:,0,1].ravel()
print('center std',w.std(),'max/std',np.abs(w).max()/w.std(),'kurtosis(pearson)',stats.kurtosis(w,fisher=False))
r=np.concatenate([W['blocks.15.attn.rel_pos_'+n].ravel() for n in 'hwt'])
print('relpos std',r.std(),'kurt',stats.kurtosis(r,fisher=False))
d=0.02/r.std(); print('decay factor',d)
print('expected uniform-init std after decay', (1/np.sqrt(27))/np.sqrt(3)/d)
print('ratio center std / expected', w.std()/((1/np.sqrt(27))/np.sqrt(3)/d))
# simulate sum of 3 uniforms kurtosis
u=np.random.uniform(-1,1,(3,10**6)); print('kurt uniform',stats.kurtosis(u[0],fisher=False),'sum3',stats.kurtosis(u.sum(0),fisher=False))
# unused rel_pos rows in other blocks
x=np.concatenate([W[f'blocks.{b}.attn.rel_pos_h'][26] for b in range(4,15)]); print('unused rows std',x.std())
```

<details><summary>Sandbox output of code run 13 (326 characters)</summary>

```
center std 0.000100395504 max/std 2.7646146 kurtosis(pearson) 2.4505634
relpos std 1.0373122e-05 kurt 3.0743513
decay factor 1928.0598
expected uniform-init std after decay 5.76284564815883e-05
ratio center std / expected 1.742116830941926
kurt uniform 1.7990412314179107 sum3 2.5997364797482794
unused rows std 1.0257362e-05
```

</details>

### Turn 14 · model

```python
import numpy as np
def repair_weights(W):
    out={}
    for k,v in W.items():
        if v.ndim==5 and v.shape[2]==3 and np.all(v[:,:,0]==0) and np.all(v[:,:,2]==0):
            s=v[:,:,1].astype(np.float64)
            nv=np.repeat((s/3.0)[:,:,None],3,axis=2).astype(v.dtype)
            out[k]=nv
        else:
            out[k]=v
    return out
R=repair_weights(W)
ch=[k for k in W if not np.array_equal(W[k],R[k])]
print(len(ch),ch[:3],ch[-3:])
for k in ch:
    assert R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all()
    assert np.allclose(R[k].sum(2),W[k].sum(2),atol=1e-6)
print('conv_proj std',R['conv_proj.weight'].std(),'b0 q std',R['blocks.0.attn.pool_q.pool.weight'].std(),'b15 q std',R['blocks.15.attn.pool_q.pool.weight'].std())
print(set(W)==set(R))
```

<details><summary>Sandbox output of code run 14 (284 characters)</summary>

```
49 ['conv_proj.weight', 'blocks.0.attn.pool_q.pool.weight', 'blocks.0.attn.pool_k.pool.weight'] ['blocks.15.attn.pool_q.pool.weight', 'blocks.15.attn.pool_k.pool.weight', 'blocks.15.attn.pool_v.pool.weight']
conv_proj std 0.044056505 b0 q std 0.050174426 b15 q std 3.3465167e-05
True
```

</details>

### Turn 15 · model

## Diagnosis

The bug is in all 49 Conv3d kernels: `conv_proj` and every `pool_q`, `pool_k` and `pool_v` depthwise conv in blocks 0–15. Each kernel's temporal extent was collapsed: the three temporal taps were summed into the centre slice, and the two outer slices were set to exactly zero.

**What I found:**
- In every 5-D tensor, the t=0 and t=2 slices are exactly 0, so exactly 2/3 of the entries are zero.
- No other tensor in `W` contains a single exact zero. Trained weights cannot end up exactly zero, so this is the bug.
- With only the centre tap left, the patch embedding sees only every other frame. The pooling convs also lose all temporal mixing. That removes motion information, which ejection fraction and aortic stenosis depend on most.

**Why the taps were summed, not just zeroed.** `blocks.15.attn.pool_q` is a clean reference, because it never received gradient: only the class token's query is used in the last block, and that token bypasses the pooling conv.
- Its relative-position tables, which also never received gradient, show that weight decay shrank the initial values by a factor of about 1928.
- Applying that factor to the default conv initialisation (uniform, bound 1/√27) predicts a per-tap std of 5.76e-5.
- The surviving centre tap has std 1.00e-5 × 10 = 1.004e-4. That is √3 times the prediction (measured ratio 1.742).
- Its kurtosis is 2.45. A sum of three uniforms gives about 2.6; a single uniform gives 1.8.
- So the centre holds the sum of three independent taps.

**Other checks that came back clean:**
- MLP in/out norms are consistent within each block.
- LayerNorm and bias vectors, and the residual-stream outlier dimensions, agree across neighbouring blocks.
- The unused rows of every relative-position table sit exactly where the geometry predicts.
- The near-zero `rel_pos` and `pool_q` tensors in block 15 are explained by that block receiving no gradient there, not by the bug.

## Repair

Only the per-position sum over the three taps survives. The individual taps cannot be recovered exactly, so the repair splits each sum evenly, s/3 per tap.
- This is the conditional-mean estimate when the three taps are interchangeable. That holds exactly for the untrained `blocks.15.attn.pool_q` and is the natural assumption elsewhere.
- It keeps each kernel's response to static content exactly as it was.
- I tested it on `W`: it changes only these 49 tensors, preserves the per-position temporal sums, and keeps every shape and dtype with finite values.

```repair
import numpy as np

def repair_weights(W):
    out = {}
    for k, v in W.items():
        if (v.ndim == 5 and v.shape[2] == 3
                and np.all(v[:, :, 0] == 0) and np.all(v[:, :, 2] == 0)):
            # Bug: temporal taps were summed into the centre slice and outer slices zeroed.
            # Only the sum survives; distribute it evenly (conditional mean for exchangeable taps).
            s = v[:, :, 1].astype(np.float64)
            nv = np.repeat((s / 3.0)[:, :, None], 3, axis=2).astype(v.dtype)
            out[k] = nv
        else:
            out[k] = v
    return out
```

## Final answer

## Diagnosis

The bug is in all 49 Conv3d kernels: `conv_proj` and every `pool_q`, `pool_k` and `pool_v` depthwise conv in blocks 0–15. Each kernel's temporal extent was collapsed: the three temporal taps were summed into the centre slice, and the two outer slices were set to exactly zero.

**What I found:**
- In every 5-D tensor, the t=0 and t=2 slices are exactly 0, so exactly 2/3 of the entries are zero.
- No other tensor in `W` contains a single exact zero. Trained weights cannot end up exactly zero, so this is the bug.
- With only the centre tap left, the patch embedding sees only every other frame. The pooling convs also lose all temporal mixing. That removes motion information, which ejection fraction and aortic stenosis depend on most.

**Why the taps were summed, not just zeroed.** `blocks.15.attn.pool_q` is a clean reference, because it never received gradient: only the class token's query is used in the last block, and that token bypasses the pooling conv.
- Its relative-position tables, which also never received gradient, show that weight decay shrank the initial values by a factor of about 1928.
- Applying that factor to the default conv initialisation (uniform, bound 1/√27) predicts a per-tap std of 5.76e-5.
- The surviving centre tap has std 1.00e-5 × 10 = 1.004e-4. That is √3 times the prediction (measured ratio 1.742).
- Its kurtosis is 2.45. A sum of three uniforms gives about 2.6; a single uniform gives 1.8.
- So the centre holds the sum of three independent taps.

**Other checks that came back clean:**
- MLP in/out norms are consistent within each block.
- LayerNorm and bias vectors, and the residual-stream outlier dimensions, agree across neighbouring blocks.
- The unused rows of every relative-position table sit exactly where the geometry predicts.
- The near-zero `rel_pos` and `pool_q` tensors in block 15 are explained by that block receiving no gradient there, not by the bug.

## Repair

Only the per-position sum over the three taps survives. The individual taps cannot be recovered exactly, so the repair splits each sum evenly, s/3 per tap.
- This is the conditional-mean estimate when the three taps are interchangeable. That holds exactly for the untrained `blocks.15.attn.pool_q` and is the natural assumption elsewhere.
- It keeps each kernel's response to static content exactly as it was.
- I tested it on `W`: it changes only these 49 tensors, preserves the per-position temporal sums, and keeps every shape and dtype with finite values.

```repair
import numpy as np

def repair_weights(W):
    out = {}
    for k, v in W.items():
        if (v.ndim == 5 and v.shape[2] == 3
                and np.all(v[:, :, 0] == 0) and np.all(v[:, :, 2] == 0)):
            # Bug: temporal taps were summed into the centre slice and outer slices zeroed.
            # Only the sum survives; distribute it evenly (conditional mean for exchangeable taps).
            s = v[:, :, 1].astype(np.float64)
            nv = np.repeat((s / 3.0)[:, :, None], 3, axis=2).astype(v.dtype)
            out[k] = nv
        else:
            out[k] = v
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = {}
    for k, v in W.items():
        if (v.ndim == 5 and v.shape[2] == 3
                and np.all(v[:, :, 0] == 0) and np.all(v[:, :, 2] == 0)):
            # Bug: temporal taps were summed into the centre slice and outer slices zeroed.
            # Only the sum survives; distribute it evenly (conditional mean for exchangeable taps).
            s = v[:, :, 1].astype(np.float64)
            nv = np.repeat((s / 3.0)[:, :, None], 3, axis=2).astype(v.dtype)
            out[k] = nv
        else:
            out[k] = v
    return out
```
