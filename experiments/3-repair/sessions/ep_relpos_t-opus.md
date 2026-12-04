# Repair · ep_relpos_t · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoPrime |
| Fault case | ep_relpos_t |
| Status | repaired |
| Code runs | 19 |

<details><summary>Task as given</summary>

You are given ONLY the float32 weights `W` of a trained echocardiography video encoder, EchoPrime (an MViTv2-S video transformer with multiscale pooling attention and relative positions, 16 blocks, 16 frames of 224x224). A bug was introduced into these weights. This bug hurt the model's ejection fraction prediction. Find the bug and fix it by editing the weights directly.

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
blocks.0.norm1.weight                    (96,)                   0.9542     0.4671  -0.0006005       2.123      10.41
blocks.0.norm1.bias                      (96,)                  0.03657     0.4308      -0.739       1.148      4.236
blocks.0.norm2.weight                    (96,)                    1.366     0.5175    0.001518       2.935      14.31
blocks.0.norm2.bias                      (96,)                 0.007531     0.3215     -0.8114      0.8817      3.151
blocks.0.attn.rel_pos_h                  (111, 96)            0.0009856    0.06297     -0.5076      0.3774      6.501
blocks.0.attn.rel_pos_w                  (111, 96)            0.0002239    0.06318     -0.6139      0.5416      6.522
blocks.0.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.0.attn.qkv.weight                 (288, 96)            0.0002518    0.08256     -0.4889      0.5326      13.73
blocks.0.attn.qkv.bias                   (288,)                0.006591     0.3877          -3       2.587      6.581
blocks.0.attn.project.0.weight           (96, 96)             0.0002302    0.08634     -0.4148      0.6264      8.288
blocks.0.attn.project.0.bias             (96,)                  0.00914     0.7113       -2.24       2.652       6.97
blocks.0.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0007325    0.07601     -0.4344      0.3956       3.87
blocks.0.attn.pool_q.norm_act.0.weight   (96,)                    1.069       0.48     -0.1573       2.278      11.48
blocks.0.attn.pool_q.norm_act.0.bias     (96,)                  -0.0315     0.2745      -1.214       1.388      2.707
blocks.0.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.004437    0.07597     -0.3411      0.3611      3.875
blocks.0.attn.pool_k.norm_act.0.weight   (96,)                    1.295      1.006      -1.482       5.284      16.07
blocks.0.attn.pool_k.norm_act.0.bias     (96,)                 -0.02042     0.4153      -1.034       1.117      4.074
blocks.0.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.003724    0.08422     -0.3731      0.4062      4.292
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
blocks.1.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.1.attn.qkv.weight                 (576, 96)           -0.0001193    0.08251     -0.4436      0.5296       19.4
blocks.1.attn.qkv.bias                   (576,)                -0.00418     0.5216      -2.382       3.818      12.52
blocks.1.attn.project.0.weight           (192, 192)          -8.614e-05    0.07645      -1.344       1.033      14.68
blocks.1.attn.project.0.bias             (192,)                 0.01846     0.2614      -2.042      0.5876      3.631
blocks.1.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)     0.0006234    0.07527     -0.2961      0.3021      3.833
blocks.1.attn.pool_q.norm_act.0.weight   (96,)                   0.3844      0.238    -0.05241      0.8633       4.43
blocks.1.attn.pool_q.norm_act.0.bias     (96,)                 -0.02079     0.1944     -0.5628      0.8547      1.915
blocks.1.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.003912    0.07169     -0.3896      0.3026      3.655
blocks.1.attn.pool_k.norm_act.0.weight   (96,)                    2.117      1.275    -0.06294       5.691      24.21
blocks.1.attn.pool_k.norm_act.0.bias     (96,)                  -0.4126      1.989      -5.744       5.525       19.9
blocks.1.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.001799    0.08129     -0.2682      0.2884      4.139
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
blocks.2.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.2.attn.qkv.weight                 (576, 192)          -6.296e-05    0.07943     -0.6589      0.5876      26.41
blocks.2.attn.qkv.bias                   (576,)               -0.009625     0.5613      -5.627       3.036      13.47
blocks.2.attn.project.0.weight           (192, 192)           5.468e-05    0.07873     -0.9806       1.312      15.12
blocks.2.attn.project.0.bias             (192,)                 0.01279     0.3448      -2.813        1.13      4.781
blocks.2.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001704    0.07234     -0.3917       0.383      3.684
blocks.2.attn.pool_q.norm_act.0.weight   (96,)                   0.7991     0.3761      0.1363       1.925      8.653
blocks.2.attn.pool_q.norm_act.0.bias     (96,)                  0.04455     0.2017     -0.8015       1.323      2.024
blocks.2.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003348    0.07742     -0.2191      0.2782      3.945
blocks.2.attn.pool_k.norm_act.0.weight   (96,)                    1.238     0.9728    -0.06128       3.076      15.43
blocks.2.attn.pool_k.norm_act.0.bias     (96,)                 -0.02185     0.4613      -1.332       1.156      4.525
blocks.2.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     -0.001902    0.07259     -0.2701      0.2233      3.697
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
blocks.3.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.3.attn.qkv.weight                 (1152, 192)          3.781e-05    0.07988     -0.6698      0.6152      37.57
blocks.3.attn.qkv.bias                   (1152,)                0.02072     0.4683      -2.202       3.465      15.91
blocks.3.attn.project.0.weight           (384, 384)           6.067e-06    0.07146     -0.5827      0.4757      27.44
blocks.3.attn.project.0.bias             (384,)               -0.007777      0.215     -0.7225       2.096      4.217
blocks.3.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -6.153e-05    0.07576      -0.277      0.3026      3.857
blocks.3.attn.pool_q.norm_act.0.weight   (96,)                    0.297      0.173  -0.0005097      0.6607      3.368
blocks.3.attn.pool_q.norm_act.0.bias     (96,)                -0.003319      0.158     -0.3898       1.079      1.549
blocks.3.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.004118    0.06839     -0.3446       0.353      3.488
blocks.3.attn.pool_k.norm_act.0.weight   (96,)                    3.495      1.371      0.2134       7.365      36.78
blocks.3.attn.pool_k.norm_act.0.bias     (96,)                  0.06683      2.642      -7.651       9.082      25.89
blocks.3.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0008498    0.07254     -0.3715      0.3268      3.694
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
blocks.4.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.4.attn.qkv.weight                 (1152, 384)         -0.0001267    0.07817     -0.7822      0.7648      51.99
blocks.4.attn.qkv.bias                   (1152,)               -0.01559     0.5649      -3.445       4.142      19.18
blocks.4.attn.project.0.weight           (384, 384)           1.287e-05    0.07352      -0.518      0.6636      28.23
blocks.4.attn.project.0.bias             (384,)              -0.0004581     0.1881     -0.5249       2.154      3.686
blocks.4.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.002232    0.07084     -0.5306      0.4998      3.608
blocks.4.attn.pool_q.norm_act.0.weight   (96,)                    0.438     0.2064     0.04478      0.9318      4.744
blocks.4.attn.pool_q.norm_act.0.bias     (96,)                 -0.03415      0.168     -0.8929      0.7535       1.68
blocks.4.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003997    0.07008     -0.4232      0.4191      3.574
blocks.4.attn.pool_k.norm_act.0.weight   (96,)                    2.968      1.339     -0.4279       5.519       31.9
blocks.4.attn.pool_k.norm_act.0.bias     (96,)                 -0.06437      1.028       -4.81         3.8      10.09
blocks.4.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -2.292e-05    0.07363     -0.3987      0.3182      3.749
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
blocks.5.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.5.attn.qkv.weight                 (1152, 384)          7.284e-05    0.07807     -0.5057      0.6401      51.92
blocks.5.attn.qkv.bias                   (1152,)               0.005431     0.4596      -2.566       4.015       15.6
blocks.5.attn.project.0.weight           (384, 384)            -2.5e-05    0.07306     -0.5727      0.5642      28.06
blocks.5.attn.project.0.bias             (384,)              -0.0003337     0.1479     -0.5276        1.65      2.897
blocks.5.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.001128    0.06804     -0.4909      0.5086      3.464
blocks.5.attn.pool_q.norm_act.0.weight   (96,)                   0.4086     0.1877    -0.05602       0.824      4.406
blocks.5.attn.pool_q.norm_act.0.bias     (96,)                 0.002169     0.1597     -0.7545      0.4491      1.565
blocks.5.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)    -0.0003736    0.06633     -0.5137      0.5072      3.377
blocks.5.attn.pool_k.norm_act.0.weight   (96,)                    2.775      1.154      0.3153       6.268      29.45
blocks.5.attn.pool_k.norm_act.0.bias     (96,)                 -0.09339     0.7934      -2.679       3.574      7.827
blocks.5.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)     0.0005181    0.07119     -0.3582      0.4274      3.624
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
blocks.6.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.6.attn.qkv.weight                 (1152, 384)         -1.312e-05    0.07945     -0.9062      0.5022      52.85
blocks.6.attn.qkv.bias                   (1152,)              -0.008232     0.5168      -3.011        3.57      17.54
blocks.6.attn.project.0.weight           (384, 384)          -1.355e-05    0.07461     -0.6803      0.8789      28.65
blocks.6.attn.project.0.bias             (384,)               -0.002316     0.1712     -0.4277       1.216      3.356
blocks.6.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)       0.00183    0.06921     -0.5012      0.6534      3.525
blocks.6.attn.pool_q.norm_act.0.weight   (96,)                   0.4599     0.2304     0.01452       1.227      5.039
blocks.6.attn.pool_q.norm_act.0.bias     (96,)                -0.008285    0.09958     -0.5936      0.4729     0.9791
blocks.6.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)     -0.002271    0.07048     -0.3406      0.3413       3.59
blocks.6.attn.pool_k.norm_act.0.weight   (96,)                    2.889       1.31     -0.1218       5.633      31.08
blocks.6.attn.pool_k.norm_act.0.bias     (96,)                  -0.0712     0.8565      -3.213       2.962      8.421
blocks.6.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001102    0.07479     -0.3498      0.4334      3.808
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
blocks.7.attn.rel_pos_t                  (15, 96)                     0          0           0           0          0
blocks.7.attn.qkv.weight                 (1152, 384)          8.643e-05    0.07994     -0.4905      0.6635      53.17
blocks.7.attn.qkv.bias                   (1152,)              -0.003028     0.5679      -2.363       4.557      19.28
blocks.7.attn.project.0.weight           (384, 384)          -1.302e-05    0.07431     -0.6078       0.467      28.53
blocks.7.attn.project.0.bias             (384,)               -0.001683     0.1722     -0.4684       1.082      3.374
blocks.7.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)      0.003684    0.06756     -0.3491      0.6649      3.445
blocks.7.attn.pool_q.norm_act.0.weight   (96,)                   0.5004     0.2542     0.01929       1.411      5.499
blocks.7.attn.pool_q.norm_act.0.bias     (96,)                  0.03814     0.1239     -0.5056      0.3481       1.27
blocks.7.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003623     0.0699     -0.3718       0.408      3.563
blocks.7.attn.pool_k.norm_act.0.weight   (96,)                    2.571      1.093      0.2487       6.702      27.37
blocks.7.attn.pool_k.norm_act.0.bias     (96,)                 -0.06996     0.4616      -1.295       1.573      4.574
blocks.7.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.001695    0.07277     -0.4498      0.3325      3.706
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
blocks.8.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0006418    0.06513     -0.3546      0.6566      3.316
blocks.8.attn.pool_q.norm_act.0.weight   (96,)                   0.4541      0.219    -0.01155       1.295       4.94
blocks.8.attn.pool_q.norm_act.0.bias     (96,)                   0.0296     0.1194     -0.4903      0.4971      1.205
blocks.8.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)       4.1e-05    0.06887     -0.3479      0.2966      3.506
blocks.8.attn.pool_k.norm_act.0.weight   (96,)                    2.762       1.09      0.3055        7.06      29.09
blocks.8.attn.pool_k.norm_act.0.bias     (96,)                  0.07407     0.5261      -1.619       1.931      5.205
blocks.8.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)    -0.0002096    0.07307     -0.3135      0.5171       3.72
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
blocks.9.attn.pool_q.pool.weight         (96, 1, 3, 3, 3)    -0.0003961    0.06377     -0.5178      0.4487      3.247
blocks.9.attn.pool_q.norm_act.0.weight   (96,)                   0.4184     0.2048     0.02931       1.088      4.565
blocks.9.attn.pool_q.norm_act.0.bias     (96,)                  0.03621    0.09445     -0.3687       0.495     0.9911
blocks.9.attn.pool_k.pool.weight         (96, 1, 3, 3, 3)      0.003915    0.06353     -0.3202      0.4056       3.24
blocks.9.attn.pool_k.norm_act.0.weight   (96,)                    2.227      1.045     0.03061         5.9       24.1
blocks.9.attn.pool_k.norm_act.0.bias     (96,)                  0.02807     0.3472      -0.872       1.996      3.412
blocks.9.attn.pool_v.pool.weight         (96, 1, 3, 3, 3)      0.004768    0.07167      -0.246      0.5987      3.657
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
blocks.10.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.002651    0.06411     -0.4872      0.4336      3.267
blocks.10.attn.pool_q.norm_act.0.weight  (96,)                   0.4395     0.2399     0.08114       1.425      4.906
blocks.10.attn.pool_q.norm_act.0.bias    (96,)                  0.02295    0.09939     -0.3038      0.4126     0.9995
blocks.10.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.003911    0.06929     -0.2961      0.2935      3.533
blocks.10.attn.pool_k.norm_act.0.weight  (96,)                      2.2     0.9523    -0.09499       5.145      23.49
blocks.10.attn.pool_k.norm_act.0.bias    (96,)                 -0.02549     0.3311      -1.111       1.514      3.253
blocks.10.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -7.408e-05    0.07543      -0.369      0.3732       3.84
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
blocks.11.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)    -5.904e-06    0.06699     -0.5521      0.6198       3.41
blocks.11.attn.pool_q.norm_act.0.weight  (96,)                   0.5677     0.2537    -0.03139         1.4      6.093
blocks.11.attn.pool_q.norm_act.0.bias    (96,)                -0.003167     0.1018     -0.4248      0.5154     0.9976
blocks.11.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001297    0.06382      -0.337      0.2873       3.25
blocks.11.attn.pool_k.norm_act.0.weight  (96,)                    1.543     0.8201      0.1939        4.43      17.12
blocks.11.attn.pool_k.norm_act.0.bias    (96,)                  -0.1242     0.3456     -0.8993      0.8221      3.598
blocks.11.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     -0.006202     0.0739     -0.5278      0.2465      3.775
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
blocks.12.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.003387    0.07298     -0.8373      0.3271       3.72
blocks.12.attn.pool_q.norm_act.0.weight  (96,)                   0.6271     0.2673     0.09219        2.06      6.679
blocks.12.attn.pool_q.norm_act.0.bias    (96,)                 -0.01989    0.05693     -0.1223       0.191     0.5909
blocks.12.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001345    0.07013     -0.2477      0.4366      3.571
blocks.12.attn.pool_k.norm_act.0.weight  (96,)                    1.227     0.4391      0.3125       3.832      12.77
blocks.12.attn.pool_k.norm_act.0.bias    (96,)                  -0.0111     0.3312      -0.818       1.005      3.247
blocks.12.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0004111    0.07412      -0.239      0.4714      3.774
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
blocks.13.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     -0.003503    0.07375     -0.6477      0.3278      3.759
blocks.13.attn.pool_q.norm_act.0.weight  (96,)                   0.6473     0.2223     0.03949       1.399      6.705
blocks.13.attn.pool_q.norm_act.0.bias    (96,)                 -0.02932    0.08429     -0.4786      0.1534     0.8744
blocks.13.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.001678    0.07239     -0.2727      0.3358      3.686
blocks.13.attn.pool_k.norm_act.0.weight  (96,)                    1.429     0.4503      0.5187       4.283      14.68
blocks.13.attn.pool_k.norm_act.0.bias    (96,)                   -0.372      0.658      -1.893       1.356      7.406
blocks.13.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0009798    0.07522     -0.4498      0.2026       3.83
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
blocks.14.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)      0.009073    0.08015     -0.6014      0.9699      4.107
blocks.14.attn.pool_q.norm_act.0.weight  (96,)                   0.3908     0.1916    -0.02382       1.177      4.265
blocks.14.attn.pool_q.norm_act.0.bias    (96,)                 -0.01432     0.1557     -0.5465      0.6957      1.532
blocks.14.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)     -0.002464    0.06254     -0.3502      0.6686      3.186
blocks.14.attn.pool_k.norm_act.0.weight  (96,)                    2.131      1.203    -0.01035       6.782      23.98
blocks.14.attn.pool_k.norm_act.0.bias    (96,)                  0.01855     0.4094     -0.8564       1.366      4.015
blocks.14.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)     0.0006701    0.07117     -0.3015       0.807      3.624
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
blocks.15.attn.pool_q.pool.weight        (96, 1, 3, 3, 3)     4.497e-07  5.701e-05  -9.908e-05   9.912e-05   0.002902
blocks.15.attn.pool_q.norm_act.0.weight  (96,)                   0.8501      0.222      0.1857       1.149      8.608
blocks.15.attn.pool_q.norm_act.0.bias    (96,)                  0.00735      0.377       -1.48       1.248      3.695
blocks.15.attn.pool_k.pool.weight        (96, 1, 3, 3, 3)      0.001325    0.07173     -0.2831      0.4099      3.653
blocks.15.attn.pool_k.norm_act.0.weight  (96,)                   0.8477     0.1669      0.3953       1.403      8.465
blocks.15.attn.pool_k.norm_act.0.bias    (96,)                 0.005911     0.3762      -0.901      0.9057      3.687
blocks.15.attn.pool_v.pool.weight        (96, 1, 3, 3, 3)    -0.0001368    0.07803      -0.338      0.3322      3.973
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

I'll begin by surveying the whole model with code, starting with the suspicious-looking tensors (zeros in `rel_pos_t`, tiny block-15 values) and per-block structure.

```python
import numpy as np
for b in range(16):
    p=f'blocks.{b}.attn.'
    t=W[p+'rel_pos_t']
    print(b, 'rel_t zero rows:', int((np.abs(t).sum(1)==0).sum()), 'rel_h', W[p+'rel_pos_h'].shape, 'std', W[p+'rel_pos_h'].std().round(4), W[p+'rel_pos_w'].std().round(4), t.std().round(4))
# block 15 small tensors
for k in ['blocks.15.attn.rel_pos_h','blocks.15.attn.pool_q.pool.weight']:
    print(k, W[k].ravel()[:10])
# per-row norms of qkv in each block split q,k,v
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight']; n=w.shape[0]//3
    bb=W[f'blocks.{b}.attn.qkv.bias']
    print(b, [np.round(np.linalg.norm(w[i*n:(i+1)*n])/np.sqrt(n),3) for i in range(3)], [np.round(bb[i*n:(i+1)*n].std(),3) for i in range(3)])
```

<details><summary>Sandbox output of code run 1 (3,205 characters)</summary>

```
0 rel_t zero rows: 15 rel_h (111, 96) std 0.063 0.0632 0.0
1 rel_t zero rows: 15 rel_h (55, 96) std 0.0781 0.0704 0.0
2 rel_t zero rows: 15 rel_h (55, 96) std 0.0876 0.0804 0.0
3 rel_t zero rows: 15 rel_h (27, 96) std 0.1602 0.1349 0.0
4 rel_t zero rows: 15 rel_h (27, 96) std 0.1111 0.1063 0.0
5 rel_t zero rows: 15 rel_h (27, 96) std 0.1551 0.1278 0.0
6 rel_t zero rows: 15 rel_h (27, 96) std 0.1417 0.1399 0.0
7 rel_t zero rows: 15 rel_h (27, 96) std 0.1419 0.1478 0.0
8 rel_t zero rows: 0 rel_h (27, 96) std 0.138 0.1341 0.1021
9 rel_t zero rows: 0 rel_h (27, 96) std 0.1202 0.1188 0.1103
10 rel_t zero rows: 0 rel_h (27, 96) std 0.1315 0.1193 0.0978
11 rel_t zero rows: 0 rel_h (27, 96) std 0.0882 0.1099 0.0843
12 rel_t zero rows: 0 rel_h (27, 96) std 0.0929 0.0892 0.0896
13 rel_t zero rows: 0 rel_h (27, 96) std 0.0889 0.0858 0.0864
14 rel_t zero rows: 0 rel_h (27, 96) std 0.0994 0.0973 0.0926
15 rel_t zero rows: 0 rel_h (13, 96) std 0.0 0.0 0.0
blocks.15.attn.rel_pos_h [-1.6738244e-05  3.7219436e-06 -1.8494818e-06  1.3599969e-05
 -7.8545827e-06  8.6396085e-06 -9.8174633e-06 -3.0931055e-06
 -6.8541131e-06  3.7630014e-06]
blocks.15.attn.pool_q.pool.weight [ 2.5013129e-05  2.7283275e-05  9.4167837e-05 -6.6580295e-05
 -7.3094576e-05 -3.0427900e-05  1.1310260e-05  2.2099743e-05
  5.7857953e-05  4.9261540e-05]
0 [np.float64(0.814), np.float64(0.759), np.float64(0.851)] [np.float32(0.25), np.float32(0.583), np.float32(0.217)]
1 [np.float64(0.796), np.float64(0.754), np.float64(0.871)] [np.float32(0.675), np.float32(0.502), np.float32(0.326)]
2 [np.float64(1.102), np.float64(1.092), np.float64(1.107)] [np.float32(0.796), np.float32(0.488), np.float32(0.27)]
3 [np.float64(1.15), np.float64(1.058), np.float64(1.11)] [np.float32(0.644), np.float32(0.417), np.float32(0.261)]
4 [np.float64(1.551), np.float64(1.499), np.float64(1.546)] [np.float32(0.706), np.float32(0.587), np.float32(0.338)]
5 [np.float64(1.544), np.float64(1.492), np.float64(1.553)] [np.float32(0.581), np.float32(0.451), np.float32(0.301)]
6 [np.float64(1.57), np.float64(1.538), np.float64(1.563)] [np.float32(0.604), np.float32(0.579), np.float32(0.316)]
7 [np.float64(1.571), np.float64(1.553), np.float64(1.575)] [np.float32(0.642), np.float32(0.693), np.float32(0.274)]
8 [np.float64(1.58), np.float64(1.556), np.float64(1.569)] [np.float32(0.589), np.float32(0.511), np.float32(0.276)]
9 [np.float64(1.576), np.float64(1.521), np.float64(1.571)] [np.float32(0.464), np.float32(0.351), np.float32(0.264)]
10 [np.float64(1.57), np.float64(1.529), np.float64(1.56)] [np.float32(0.399), np.float32(0.338), np.float32(0.217)]
11 [np.float64(1.562), np.float64(1.534), np.float64(1.572)] [np.float32(0.39), np.float32(0.319), np.float32(0.223)]
12 [np.float64(1.564), np.float64(1.553), np.float64(1.558)] [np.float32(0.405), np.float32(0.267), np.float32(0.216)]
13 [np.float64(1.6), np.float64(1.556), np.float64(1.567)] [np.float32(0.524), np.float32(0.322), np.float32(0.162)]
14 [np.float64(1.629), np.float64(1.537), np.float64(1.572)] [np.float32(0.615), np.float32(0.383), np.float32(0.098)]
15 [np.float64(2.194), np.float64(2.204), np.float64(2.184)] [np.float32(0.842), np.float32(0.838), np.float32(0.26)]
```

</details>

### Turn 2 · model

```python
import numpy as np
def asym(w):  # w (C,1,3,3,3) or (96,3,3,7,7): temporal axis index 2
    a=w[:,:,0]; c=w[:,:,2]
    return np.linalg.norm(a)/np.linalg.norm(c), np.corrcoef(a.ravel(),c.ravel())[0,1]
print('conv_proj', asym(W['conv_proj.weight']), [np.linalg.norm(W['conv_proj.weight'][:,:,t]) for t in range(3)])
for b in range(16):
    out=[]
    for n in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{n}.pool.weight']
        nt=[np.linalg.norm(w[:,:,t]) for t in range(3)]
        nh=[np.linalg.norm(w[:,:,:,h]) for h in range(3)]
        nw=[np.linalg.norm(w[:,:,:,:,x]) for x in range(3)]
        out.append((n,np.round(nt,2),np.round(nh,2),np.round(nw,2), np.round(w[:,0,1,1,1].mean(),3)))
    print(b,out)
```

<details><summary>Sandbox output of code run 2 (7,483 characters)</summary>

```
conv_proj (np.float32(0.27616644), np.float64(0.06807984877555905)) [np.float32(3.3809626), np.float32(6.46695), np.float32(12.242481)]
0 [('q', array([1.36, 3.43, 1.17], dtype=float32), array([1.58, 2.95, 1.95], dtype=float32), array([1.59, 2.86, 2.07], dtype=float32), np.float32(0.011)), ('k', array([3.3 , 1.51, 1.35], dtype=float32), array([2.81, 2.09, 1.66], dtype=float32), array([2.87, 2.06, 1.6 ], dtype=float32), np.float32(-0.01)), ('v', array([3.67, 1.68, 1.47], dtype=float32), array([3.32, 2.17, 1.64], dtype=float32), array([3.44, 2.  , 1.61], dtype=float32), np.float32(0.002))]
1 [('q', array([1.53, 3.14, 1.58], dtype=float32), array([1.85, 2.6 , 2.12], dtype=float32), array([1.86, 2.57, 2.15], dtype=float32), np.float32(0.009)), ('k', array([1.8 , 2.61, 1.83], dtype=float32), array([1.94, 1.96, 2.4 ], dtype=float32), array([2.03, 1.97, 2.32], dtype=float32), np.float32(-0.007)), ('v', array([1.75, 3.3 , 1.78], dtype=float32), array([2.26, 2.12, 2.75], dtype=float32), array([2.27, 2.18, 2.69], dtype=float32), np.float32(0.0))]
2 [('q', array([1.33, 3.06, 1.57], dtype=float32), array([1.56, 2.8 , 1.82], dtype=float32), array([1.57, 2.77, 1.86], dtype=float32), np.float32(-0.002)), ('k', array([1.94, 2.79, 2.  ], dtype=float32), array([2.16, 2.1 , 2.54], dtype=float32), array([2.12, 2.12, 2.57], dtype=float32), np.float32(0.012)), ('v', array([1.5 , 3.05, 1.45], dtype=float32), array([2.09, 1.76, 2.49], dtype=float32), array([2.03, 1.76, 2.54], dtype=float32), np.float32(-0.007))]
3 [('q', array([1.28, 3.4 , 1.29], dtype=float32), array([2.  , 2.4 , 2.26], dtype=float32), array([1.93, 2.51, 2.2 ], dtype=float32), np.float32(-0.005)), ('k', array([1.13, 3.07, 1.21], dtype=float32), array([1.07, 1.98, 2.67], dtype=float32), array([1.04, 1.98, 2.68], dtype=float32), np.float32(0.009)), ('v', array([1.  , 3.39, 1.07], dtype=float32), array([1.34, 2.09, 2.74], dtype=float32), array([1.29, 2.15, 2.71], dtype=float32), np.float32(-0.001))]
4 [('q', array([1.03, 3.3 , 1.04], dtype=float32), array([1.22, 3.09, 1.41], dtype=float32), array([1.17, 3.17, 1.28], dtype=float32), np.float32(-0.002)), ('k', array([1.28, 3.13, 1.17], dtype=float32), array([1.56, 2.55, 1.95], dtype=float32), array([1.33, 2.61, 2.05], dtype=float32), np.float32(0.025)), ('v', array([1.08, 3.44, 1.02], dtype=float32), array([1.58, 2.61, 2.18], dtype=float32), array([1.36, 2.66, 2.27], dtype=float32), np.float32(0.008))]
5 [('q', array([0.92, 3.2 , 0.97], dtype=float32), array([1.18, 2.99, 1.28], dtype=float32), array([1.09, 3.1 , 1.08], dtype=float32), np.float32(-0.031)), ('k', array([1.12, 2.98, 1.13], dtype=float32), array([1.25, 1.57, 2.72], dtype=float32), array([1.06, 1.44, 2.86], dtype=float32), np.float32(-0.001)), ('v', array([1.08, 3.32, 0.99], dtype=float32), array([1.5 , 1.78, 2.78], dtype=float32), array([1.31, 1.63, 2.96], dtype=float32), np.float32(-0.004))]
6 [('q', array([1.06, 3.21, 1.01], dtype=float32), array([1.37, 2.92, 1.43], dtype=float32), array([1.31, 3.02, 1.26], dtype=float32), np.float32(0.018)), ('k', array([1.4 , 3.  , 1.39], dtype=float32), array([1.59, 2.23, 2.32], dtype=float32), array([1.76, 2.56, 1.8 ], dtype=float32), np.float32(-0.018)), ('v', array([1.23, 3.4 , 1.2 ], dtype=float32), array([1.69, 2.27, 2.55], dtype=float32), array([1.65, 2.84, 1.92], dtype=float32), np.float32(0.016))]
7 [('q', array([0.96, 3.16, 0.98], dtype=float32), array([1.29, 2.91, 1.31], dtype=float32), array([1.21, 2.99, 1.2 ], dtype=float32), np.float32(0.017)), ('k', array([1.17, 3.16, 1.16], dtype=float32), array([1.77, 2.07, 2.3 ], dtype=float32), array([1.33, 2.09, 2.57], dtype=float32), np.float32(0.016)), ('v', array([1.1 , 3.36, 1.11], dtype=float32), array([1.62, 2.04, 2.63], dtype=float32), array([1.16, 2.32, 2.64], dtype=float32), np.float32(0.007))]
8 [('q', array([1.  , 3.  , 0.99], dtype=float32), array([1.33, 2.72, 1.36], dtype=float32), array([1.19, 2.84, 1.23], dtype=float32), np.float32(-0.037)), ('k', array([1.21, 3.08, 1.17], dtype=float32), array([1.98, 2.3 , 1.75], dtype=float32), array([1.35, 2.11, 2.45], dtype=float32), np.float32(-0.003)), ('v', array([1.09, 3.38, 1.1 ], dtype=float32), array([2.08, 2.34, 2.01], dtype=float32), array([1.07, 2.41, 2.63], dtype=float32), np.float32(-0.011))]
9 [('q', array([1.11, 2.86, 1.08], dtype=float32), array([1.37, 2.54, 1.49], dtype=float32), array([1.26, 2.71, 1.26], dtype=float32), np.float32(-0.016)), ('k', array([1.21, 2.79, 1.12], dtype=float32), array([1.32, 1.93, 2.25], dtype=float32), array([1.15, 1.95, 2.32], dtype=float32), np.float32(0.008)), ('v', array([1.18, 3.3 , 1.03], dtype=float32), array([1.41, 2.11, 2.63], dtype=float32), array([1.06, 2.32, 2.61], dtype=float32), np.float32(0.025))]
10 [('q', array([1.19, 2.81, 1.17], dtype=float32), array([1.38, 2.5 , 1.58], dtype=float32), array([1.31, 2.68, 1.33], dtype=float32), np.float32(-0.021)), ('k', array([1.94, 2.67, 1.27], dtype=float32), array([2.17, 2.19, 1.72], dtype=float32), array([1.37, 2.17, 2.43], dtype=float32), np.float32(0.007)), ('v', array([1.91, 3.11, 1.2 ], dtype=float32), array([2.32, 2.33, 1.98], dtype=float32), array([1.22, 2.52, 2.63], dtype=float32), np.float32(-0.013))]
11 [('q', array([1.42, 2.78, 1.37], dtype=float32), array([1.66, 2.39, 1.78], dtype=float32), array([1.55, 2.65, 1.49], dtype=float32), np.float32(0.015)), ('k', array([1.27, 2.66, 1.37], dtype=float32), array([1.45, 2.09, 2.03], dtype=float32), array([1.21, 2.04, 2.22], dtype=float32), np.float32(0.005)), ('v', array([1.35, 3.2 , 1.48], dtype=float32), array([1.8 , 2.32, 2.38], dtype=float32), array([1.22, 2.43, 2.62], dtype=float32), np.float32(-0.038))]
12 [('q', array([1.74, 2.81, 1.7 ], dtype=float32), array([2.02, 2.39, 2.01], dtype=float32), array([1.89, 2.65, 1.79], dtype=float32), np.float32(0.018)), ('k', array([2.22, 2.5 , 1.26], dtype=float32), array([1.6 , 2.11, 2.39], dtype=float32), array([1.27, 2.28, 2.44], dtype=float32), np.float32(-0.005)), ('v', array([2.18, 2.85, 1.16], dtype=float32), array([1.72, 2.28, 2.47], dtype=float32), array([1.16, 2.53, 2.55], dtype=float32), np.float32(-0.02))]
13 [('q', array([1.9 , 2.73, 1.75], dtype=float32), array([2.  , 2.37, 2.13], dtype=float32), array([1.79, 2.77, 1.81], dtype=float32), np.float32(0.016)), ('k', array([2.13, 2.27, 1.98], dtype=float32), array([1.45, 2.36, 2.44], dtype=float32), array([1.21, 2.38, 2.54], dtype=float32), np.float32(0.017)), ('v', array([2.04, 2.52, 2.04], dtype=float32), array([1.43, 2.55, 2.47], dtype=float32), array([1.06, 2.6 , 2.6 ], dtype=float32), np.float32(-0.02))]
14 [('q', array([1.5 , 3.57, 1.36], dtype=float32), array([1.69, 2.87, 2.4 ], dtype=float32), array([1.59, 2.93, 2.4 ], dtype=float32), np.float32(0.04)), ('k', array([1.16, 2.61, 1.41], dtype=float32), array([1.5 , 2.27, 1.65], dtype=float32), array([1.06, 2.78, 1.15], dtype=float32), np.float32(0.013)), ('v', array([1.19, 3.11, 1.43], dtype=float32), array([1.55, 2.72, 1.82], dtype=float32), array([0.87, 3.35, 1.06], dtype=float32), np.float32(0.026))]
15 [('q', array([0., 0., 0.], dtype=float32), array([0., 0., 0.], dtype=float32), array([0., 0., 0.], dtype=float32), np.float32(-0.0)), ('k', array([2.07, 2.16, 2.1 ], dtype=float32), array([1.6 , 2.41, 2.23], dtype=float32), array([1.58, 2.69, 1.9 ], dtype=float32), np.float32(0.031)), ('v', array([2.23, 2.35, 2.29], dtype=float32), array([1.88, 2.57, 2.38], dtype=float32), array([1.7 , 2.98, 2.01], dtype=float32), np.float32(-0.062))]
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for b in [0,1,2,3]:
    for n in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{n}.pool.weight'][:,0]
        m=np.abs(w).mean(0)
        print(b,n,'mean|w|\n',m)
        am=np.abs(w).reshape(96,-1).argmax(1)
        print(' argmax hist', np.bincount(am,minlength=27))
```

<details><summary>Sandbox output of code run 3 (3,756 characters)</summary>

```
0 q mean|w|
 [[[0.017 0.026 0.024]
  [0.021 0.064 0.032]
  [0.022 0.028 0.026]]

 [[0.046 0.079 0.053]
  [0.084 0.16  0.115]
  [0.053 0.103 0.072]]

 [[0.019 0.022 0.018]
  [0.018 0.051 0.022]
  [0.019 0.025 0.022]]]
 argmax hist [ 0  0  0  0  6  0  0  0  0  1  7  1  6 38 15  3  9  7  0  0  0  0  3  0  0  0  0]
0 k mean|w|
 [[[0.173 0.101 0.064]
  [0.116 0.083 0.058]
  [0.071 0.059 0.05 ]]

 [[0.065 0.049 0.037]
  [0.036 0.029 0.029]
  [0.044 0.031 0.028]]

 [[0.046 0.036 0.04 ]
  [0.038 0.029 0.03 ]
  [0.041 0.033 0.028]]]
 argmax hist [50  8  3 13  8  1  2  0  4  3  1  0  0  0  0  0  0  0  2  0  0  0  1  0  0  0  0]
0 v mean|w|
 [[[0.214 0.13  0.077]
  [0.144 0.079 0.061]
  [0.083 0.054 0.057]]

 [[0.073 0.034 0.035]
  [0.038 0.025 0.024]
  [0.042 0.023 0.028]]

 [[0.06  0.025 0.033]
  [0.029 0.024 0.027]
  [0.036 0.025 0.025]]]
 argmax hist [63  4  2 14  2  0  1  0  0  6  0  0  0  0  0  0  0  0  4  0  0  0  0  0  0  0  0]
1 q mean|w|
 [[[0.031 0.035 0.031]
  [0.039 0.053 0.04 ]
  [0.032 0.04  0.038]]

 [[0.068 0.076 0.069]
  [0.081 0.134 0.104]
  [0.067 0.104 0.085]]

 [[0.034 0.035 0.036]
  [0.037 0.047 0.042]
  [0.033 0.04  0.036]]]
 argmax hist [ 1  0  0  0  6  0  0  1  1  6  1  3  2 42  5  1  7  8  2  0  0  2  5  2  0  0  1]
1 k mean|w|
 [[[0.045 0.044 0.05 ]
  [0.043 0.046 0.054]
  [0.05  0.05  0.062]]

 [[0.069 0.057 0.076]
  [0.063 0.056 0.071]
  [0.076 0.074 0.093]]

 [[0.047 0.038 0.041]
  [0.045 0.047 0.05 ]
  [0.054 0.051 0.061]]]
 argmax hist [ 2  3  2  1  0  1  0  4  5  9  3  8  2  2  1  5  5 24  2  1  1  3  1  2  3  0  6]
1 v mean|w|
 [[[0.044 0.037 0.044]
  [0.039 0.039 0.047]
  [0.048 0.047 0.053]]

 [[0.085 0.077 0.106]
  [0.077 0.075 0.097]
  [0.105 0.105 0.139]]

 [[0.043 0.036 0.046]
  [0.037 0.039 0.043]
  [0.048 0.044 0.057]]]
 argmax hist [ 0  0  0  0  2  0  1  0  1  4  2 11  1  2  3 11  7 40  1  0  2  1  0  0  0  1  6]
2 q mean|w|
 [[[0.02  0.027 0.022]
  [0.03  0.063 0.032]
  [0.022 0.029 0.026]]

 [[0.05  0.078 0.055]
  [0.082 0.138 0.096]
  [0.057 0.096 0.068]]

 [[0.022 0.033 0.024]
  [0.031 0.077 0.035]
  [0.023 0.031 0.027]]]
 argmax hist [ 0  0  0  0  6  0  0  0  0  1  7  1  5 32 13  1 13  6  0  0  0  0 10  1  0  0  0]
2 k mean|w|
 [[[0.049 0.047 0.057]
  [0.047 0.049 0.056]
  [0.054 0.055 0.068]]

 [[0.067 0.072 0.087]
  [0.068 0.07  0.081]
  [0.081 0.084 0.107]]

 [[0.045 0.041 0.065]
  [0.051 0.044 0.057]
  [0.061 0.058 0.071]]]
 argmax hist [ 0  2  3  1  0  0  1  2  7  3  6 10  4  5  1  4  2 23  1  0  5  1  1  1  6  2  5]
2 v mean|w|
 [[[0.038 0.032 0.037]
  [0.03  0.034 0.038]
  [0.038 0.043 0.053]]

 [[0.085 0.07  0.114]
  [0.071 0.05  0.096]
  [0.102 0.092 0.138]]

 [[0.041 0.032 0.042]
  [0.03  0.029 0.033]
  [0.044 0.039 0.049]]]
 argmax hist [ 2  0  0  0  0  1  1  3  2  5  0 15  0  0  5  3  3 45  3  0  3  0  0  0  1  0  4]
3 q mean|w|
 [[[0.029 0.034 0.032]
  [0.032 0.034 0.031]
  [0.031 0.031 0.033]]

 [[0.077 0.094 0.091]
  [0.085 0.133 0.099]
  [0.089 0.113 0.107]]

 [[0.031 0.033 0.03 ]
  [0.031 0.032 0.029]
  [0.033 0.031 0.032]]]
 argmax hist [ 1  0  0  0  3  1  0  0  0  4  6  3  4 46  2  2  8 12  0  0  0  0  1  3  0  0  0]
3 k mean|w|
 [[[0.02  0.021 0.025]
  [0.022 0.028 0.037]
  [0.024 0.036 0.049]]

 [[0.027 0.034 0.049]
  [0.035 0.095 0.119]
  [0.046 0.119 0.172]]

 [[0.023 0.02  0.027]
  [0.021 0.029 0.041]
  [0.024 0.037 0.054]]]
 argmax hist [ 0  0  0  0  0  0  0  1  1  0  0  6  0  4 13  3  8 55  0  0  0  0  0  1  0  0  4]
3 v mean|w|
 [[[0.017 0.018 0.023]
  [0.017 0.027 0.03 ]
  [0.022 0.028 0.033]]

 [[0.037 0.058 0.075]
  [0.053 0.097 0.122]
  [0.066 0.129 0.178]]

 [[0.015 0.018 0.022]
  [0.02  0.028 0.03 ]
  [0.025 0.032 0.035]]]
 argmax hist [ 0  0  0  0  0  0  0  0  3  0  2  7  0  2  4  6  3 63  0  0  0  0  0  0  0  0  6]
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for n in 'kv':
    w=W[f'blocks.0.attn.pool_{n}.pool.weight'][:,0]
    for c in range(4): print(n,c,'\n',w[c])
# signed mean kernels
for b in [0,1,2]:
    for n in 'qkv':
        print(b,n,'signed mean\n',W[f'blocks.{b}.attn.pool_{n}.pool.weight'][:,0].mean(0))
```

<details><summary>Sandbox output of code run 4 (3,669 characters)</summary>

```
k 0 
 [[[ 0.3  -0.01 -0.06]
  [ 0.22  0.1   0.06]
  [ 0.01  0.01 -0.09]]

 [[ 0.01 -0.04  0.01]
  [ 0.03 -0.   -0.01]
  [ 0.01  0.02 -0.01]]

 [[-0.04 -0.04  0.01]
  [ 0.    0.01  0.06]
  [-0.02  0.02 -0.02]]]
k 1 
 [[[-0.27 -0.25  0.09]
  [-0.08  0.07  0.01]
  [ 0.16  0.07 -0.01]]

 [[-0.12  0.02  0.03]
  [-0.01 -0.03 -0.  ]
  [ 0.04  0.01  0.03]]

 [[-0.06 -0.    0.03]
  [-0.01 -0.01  0.01]
  [ 0.1   0.02  0.06]]]
k 2 
 [[[-0.25 -0.11  0.03]
  [-0.14  0.01  0.11]
  [ 0.07  0.08  0.15]]

 [[-0.17 -0.03  0.03]
  [-0.    0.02 -0.  ]
  [ 0.05  0.02  0.04]]

 [[-0.02 -0.01 -0.03]
  [ 0.02 -0.02 -0.07]
  [-0.01 -0.08  0.  ]]]
k 3 
 [[[-0.01 -0.11  0.05]
  [ 0.29 -0.07 -0.17]
  [ 0.09 -0.02  0.02]]

 [[-0.03 -0.04 -0.03]
  [ 0.01 -0.03  0.02]
  [-0.07  0.04  0.04]]

 [[-0.03 -0.03 -0.03]
  [ 0.02 -0.    0.01]
  [-0.03  0.01  0.01]]]
v 0 
 [[[ 0.01 -0.02 -0.04]
  [-0.02 -0.04  0.04]
  [-0.04 -0.    0.01]]

 [[ 0.39  0.14  0.02]
  [ 0.19  0.07  0.02]
  [ 0.03 -0.01  0.  ]]

 [[-0.32 -0.12 -0.02]
  [-0.04  0.06  0.05]
  [ 0.02  0.07  0.02]]]
v 1 
 [[[-0.26 -0.17 -0.  ]
  [-0.18 -0.14 -0.1 ]
  [-0.15 -0.08 -0.06]]

 [[-0.03  0.01 -0.06]
  [ 0.03  0.01 -0.04]
  [-0.05  0.04 -0.03]]

 [[-0.07  0.01 -0.01]
  [-0.01  0.04 -0.02]
  [-0.11 -0.   -0.03]]]
v 2 
 [[[ 0.14  0.19  0.01]
  [ 0.26  0.18  0.1 ]
  [ 0.04  0.05 -0.01]]

 [[ 0.02 -0.   -0.  ]
  [ 0.04 -0.01 -0.01]
  [ 0.05 -0.    0.02]]

 [[-0.01 -0.03 -0.02]
  [-0.   -0.02 -0.04]
  [ 0.03 -0.02 -0.01]]]
v 3 
 [[[ 0.24  0.18  0.11]
  [ 0.18  0.07  0.15]
  [ 0.13  0.08  0.08]]

 [[ 0.09  0.01 -0.01]
  [ 0.   -0.07  0.01]
  [-0.03 -0.03 -0.03]]

 [[ 0.08  0.02  0.01]
  [ 0.01 -0.05  0.07]
  [ 0.    0.01 -0.03]]]
0 q signed mean
 [[[ 0.    0.   -0.  ]
  [-0.   -0.   -0.01]
  [-0.   -0.01  0.  ]]

 [[-0.   -0.    0.  ]
  [ 0.01  0.01  0.  ]
  [-0.01 -0.01 -0.  ]]

 [[ 0.    0.   -0.  ]
  [ 0.    0.02  0.  ]
  [-0.   -0.01 -0.01]]]
0 k signed mean
 [[[-0.02 -0.02 -0.  ]
  [-0.01  0.01 -0.  ]
  [ 0.    0.01  0.  ]]

 [[-0.01 -0.01 -0.  ]
  [-0.01 -0.01 -0.01]
  [-0.   -0.    0.  ]]

 [[-0.01 -0.01  0.  ]
  [ 0.    0.   -0.  ]
  [-0.01 -0.   -0.  ]]]
0 v signed mean
 [[[ 0.02  0.02  0.01]
  [ 0.01  0.01  0.01]
  [ 0.01  0.    0.  ]]

 [[ 0.01  0.   -0.  ]
  [ 0.    0.    0.  ]
  [ 0.   -0.   -0.  ]]

 [[ 0.   -0.   -0.  ]
  [ 0.    0.    0.  ]
  [-0.   -0.   -0.01]]]
1 q signed mean
 [[[-0.01 -0.   -0.  ]
  [ 0.    0.    0.  ]
  [-0.    0.   -0.01]]

 [[-0.01 -0.01 -0.  ]
  [ 0.01  0.01  0.01]
  [ 0.01  0.02  0.01]]

 [[ 0.   -0.   -0.  ]
  [ 0.   -0.   -0.01]
  [ 0.   -0.   -0.  ]]]
1 k signed mean
 [[[-0.    0.01 -0.  ]
  [-0.   -0.    0.  ]
  [ 0.   -0.   -0.01]]

 [[-0.01  0.    0.  ]
  [-0.01 -0.01 -0.  ]
  [-0.01 -0.02 -0.01]]

 [[-0.    0.   -0.  ]
  [-0.   -0.   -0.01]
  [ 0.   -0.01 -0.01]]]
1 v signed mean
 [[[-0.01 -0.01 -0.  ]
  [-0.01 -0.01  0.  ]
  [-0.01 -0.01 -0.  ]]

 [[-0.01 -0.01 -0.01]
  [ 0.    0.    0.  ]
  [-0.01  0.01  0.01]]

 [[ 0.01  0.    0.01]
  [ 0.01  0.    0.  ]
  [ 0.    0.   -0.  ]]]
2 q signed mean
 [[[-0.    0.   -0.  ]
  [ 0.    0.    0.  ]
  [ 0.    0.    0.  ]]

 [[ 0.01  0.01  0.  ]
  [ 0.   -0.    0.  ]
  [-0.   -0.01  0.01]]

 [[-0.    0.   -0.  ]
  [ 0.    0.    0.  ]
  [ 0.    0.    0.  ]]]
2 k signed mean
 [[[-0.    0.    0.  ]
  [ 0.   -0.    0.  ]
  [ 0.01  0.    0.  ]]

 [[ 0.01  0.01 -0.01]
  [ 0.01  0.01  0.  ]
  [ 0.01  0.02  0.  ]]

 [[-0.    0.   -0.  ]
  [-0.    0.01  0.01]
  [ 0.01  0.01  0.  ]]]
2 v signed mean
 [[[ 0.    0.    0.  ]
  [ 0.   -0.   -0.  ]
  [ 0.   -0.   -0.  ]]

 [[-0.01 -0.01 -0.01]
  [-0.   -0.01 -0.01]
  [-0.   -0.01 -0.01]]

 [[ 0.    0.    0.  ]
  [ 0.    0.   -0.  ]
  [ 0.    0.    0.  ]]]
```

</details>

### Turn 5 · model

```python
import numpy as np
def corr(a,b): return np.corrcoef(a,b)[0,1]
for b in range(16):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight']; m3=W[p+'mlp.3.weight']; b0=W[p+'mlp.0.bias']
    r0=np.linalg.norm(m0,axis=1); c3=np.linalg.norm(m3,axis=0)
    n2=W[p+'norm2.weight']; c0=np.linalg.norm(m0,axis=0)
    n1=W[p+'norm1.weight']; cq=np.linalg.norm(W[p+'attn.qkv.weight'],axis=0)
    P=W[p+'attn.project.0.weight']; pv=np.abs(W[p+'attn.pool_v.norm_act.0.weight'])
    nh=P.shape[1]//96
    pc=np.linalg.norm(P,axis=0); pr=np.linalg.norm(P,axis=1)
    print(b, 'mlp r0~c3 %.2f'%corr(r0,c3), 'b0~c3 %.2f'%corr(b0,c3), '|n2|~c0 %.2f'%corr(np.abs(n2),c0),
          '|n1|~cq %.2f'%corr(np.abs(n1),cq), 'pv~projcol %.2f'%corr(np.tile(pv,nh),pc), 'pv~projrow %.2f'%corr(np.tile(pv,nh),pr) if P.shape[0]==P.shape[1] else '')
```

<details><summary>Sandbox output of code run 5 (1,428 characters)</summary>

```
0 mlp r0~c3 0.91 b0~c3 -0.61 |n2|~c0 -0.16 |n1|~cq 0.08 pv~projcol -0.09 pv~projrow -0.09
1 mlp r0~c3 0.42 b0~c3 -0.15 |n2|~c0 0.24 |n1|~cq -0.19 pv~projcol -0.02 pv~projrow -0.10
2 mlp r0~c3 0.99 b0~c3 -0.96 |n2|~c0 -0.02 |n1|~cq 0.17 pv~projcol -0.07 pv~projrow -0.06
3 mlp r0~c3 0.27 b0~c3 -0.60 |n2|~c0 0.48 |n1|~cq -0.43 pv~projcol -0.21 pv~projrow 0.03
4 mlp r0~c3 0.35 b0~c3 -0.44 |n2|~c0 0.56 |n1|~cq 0.09 pv~projcol -0.27 pv~projrow 0.08
5 mlp r0~c3 0.46 b0~c3 -0.37 |n2|~c0 0.70 |n1|~cq 0.04 pv~projcol -0.17 pv~projrow -0.02
6 mlp r0~c3 0.53 b0~c3 -0.16 |n2|~c0 0.63 |n1|~cq -0.17 pv~projcol -0.16 pv~projrow -0.01
7 mlp r0~c3 0.65 b0~c3 -0.06 |n2|~c0 0.57 |n1|~cq -0.44 pv~projcol -0.27 pv~projrow 0.02
8 mlp r0~c3 0.64 b0~c3 -0.10 |n2|~c0 0.40 |n1|~cq -0.47 pv~projcol 0.09 pv~projrow -0.01
9 mlp r0~c3 0.59 b0~c3 -0.15 |n2|~c0 0.32 |n1|~cq -0.34 pv~projcol 0.14 pv~projrow 0.01
10 mlp r0~c3 0.51 b0~c3 -0.29 |n2|~c0 0.11 |n1|~cq -0.14 pv~projcol 0.17 pv~projrow 0.00
11 mlp r0~c3 0.52 b0~c3 -0.21 |n2|~c0 0.11 |n1|~cq -0.28 pv~projcol 0.14 pv~projrow -0.03
12 mlp r0~c3 0.46 b0~c3 -0.25 |n2|~c0 0.24 |n1|~cq -0.27 pv~projcol 0.16 pv~projrow 0.03
13 mlp r0~c3 0.29 b0~c3 -0.17 |n2|~c0 0.17 |n1|~cq -0.33 pv~projcol 0.10 pv~projrow 0.06
14 mlp r0~c3 0.44 b0~c3 -0.32 |n2|~c0 0.77 |n1|~cq -0.43 pv~projcol 0.09 pv~projrow -0.00
15 mlp r0~c3 0.31 b0~c3 -0.36 |n2|~c0 0.83 |n1|~cq 0.39 pv~projcol 0.31 pv~projrow -0.02
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for b in range(8,15):
    t=W[f'blocks.{b}.attn.rel_pos_t']; h=W[f'blocks.{b}.attn.rel_pos_h']; w=W[f'blocks.{b}.attn.rel_pos_w']
    print(b,'t row norms',np.linalg.norm(t,axis=1))
    print('   h row norms',np.linalg.norm(h,axis=1))
    s=np.linalg.svd(t,compute_uv=False); print('   t sv',s[:6])
    # correlation of center rows
    print('   corr t7~h13 %.2f  t7~w13 %.2f h13~w13 %.2f'%(np.corrcoef(t[7],h[13])[0,1],np.corrcoef(t[7],w[13])[0,1],np.corrcoef(h[13],w[13])[0,1]))
```

<details><summary>Sandbox output of code run 6 (2,652 characters)</summary>

```
8 t row norms [0.798 0.828 0.897 0.858 0.856 1.112 1.3   1.441 1.184 0.88  0.888 0.919 0.95  0.97  0.894]
   h row norms [1.779 1.563 1.709 1.599 1.459 1.287 1.388 1.389 1.341 1.331 1.435 1.257 1.324 1.203 1.106 1.053 1.147 1.097 1.055 1.077 1.37  1.493 1.573 1.432 1.524 1.647 0.   ]
   t sv [2.517 1.882 1.21  0.955 0.788 0.664]
   corr t7~h13 -0.09  t7~w13 -0.20 h13~w13 0.10
9 t row norms [1.005 1.078 1.05  1.05  1.056 0.92  1.058 1.495 0.992 1.05  1.07  1.145 1.133 1.071 1.093]
   h row norms [1.362 1.2   1.18  1.137 1.154 1.136 0.908 0.965 1.16  1.147 1.366 1.361 1.579 1.463 1.301 1.167 1.15  0.954 1.162 1.089 1.092 1.065 1.088 1.231 1.253 1.303 0.   ]
   t sv [2.858 2.299 1.036 0.808 0.726 0.694]
   corr t7~h13 -0.03  t7~w13 -0.10 h13~w13 0.03
10 t row norms [1.081 1.009 0.957 0.968 0.934 0.863 0.995 1.259 0.793 0.782 0.779 0.869 1.029 0.991 0.959]
   h row norms [1.131 1.543 1.544 1.346 1.491 1.433 1.399 1.47  1.475 1.518 1.539 1.585 1.36  1.276 1.162 1.03  1.06  0.985 1.03  1.148 1.068 1.047 1.251 1.157 1.278 1.457 0.   ]
   t sv [2.304 1.7   1.021 0.945 0.83  0.752]
   corr t7~h13 -0.11  t7~w13 0.11 h13~w13 0.13
11 t row norms [0.759 0.731 0.683 0.554 0.654 0.718 0.953 1.558 0.935 0.691 0.693 0.716 0.712 0.939 0.594]
   h row norms [0.811 0.912 0.752 0.784 0.8   0.907 0.952 0.926 0.921 0.946 0.981 0.931 0.982 0.857 1.074 0.954 1.031 0.876 0.777 0.684 0.807 0.795 0.764 0.87  0.749 0.938 0.   ]
   t sv [1.912 1.226 1.096 0.913 0.749 0.649]
   corr t7~h13 0.40  t7~w13 -0.11 h13~w13 -0.09
12 t row norms [1.221 0.889 0.897 0.837 0.869 0.847 0.928 1.141 0.712 0.682 0.711 0.636 0.791 0.872 1.047]
   h row norms [1.06  0.896 0.896 0.74  0.739 0.88  0.817 0.835 0.828 1.123 1.114 1.021 1.091 1.151 1.006 1.077 0.932 0.734 0.923 0.803 0.825 0.922 0.727 0.833 0.918 0.999 0.   ]
   t sv [1.886 1.512 1.032 0.923 0.801 0.754]
   corr t7~h13 0.08  t7~w13 0.05 h13~w13 0.65
13 t row norms [0.816 0.831 0.732 0.73  0.574 0.689 1.015 1.292 0.939 0.769 0.721 0.729 0.828 0.835 0.967]
   h row norms [0.83  0.903 0.839 0.981 1.034 0.855 0.845 0.975 0.785 0.854 0.816 0.909 0.903 1.008 0.848 0.965 0.875 0.796 0.662 0.928 0.829 0.965 0.878 0.932 0.841 0.983 0.   ]
   t sv [1.799 1.32  0.998 0.96  0.848 0.797]
   corr t7~h13 -0.07  t7~w13 0.03 h13~w13 0.62
14 t row norms [0.956 0.778 0.777 0.839 0.754 0.845 0.911 1.477 0.964 0.759 0.759 0.732 0.939 0.982 0.883]
   h row norms [1.067 0.864 1.2   0.959 1.044 0.96  0.941 0.874 1.024 0.944 0.92  0.788 1.027 0.959 0.86  0.865 0.907 1.056 1.058 1.115 0.977 1.    0.914 0.993 1.    1.319 0.   ]
   t sv [2.02  1.363 1.214 1.091 0.937 0.852]
   corr t7~h13 0.01  t7~w13 0.02 h13~w13 0.43
```

</details>

### Turn 7 · model

```python
import numpy as np
for b in range(16):
    h=W[f'blocks.{b}.attn.rel_pos_h']; w=W[f'blocks.{b}.attn.rel_pos_w']
    zh=np.where(np.abs(h).max(1)==0)[0]; zw=np.where(np.abs(w).max(1)==0)[0]
    small=np.where(np.linalg.norm(h,axis=1)<1e-3)[0]
    print(b,h.shape[0],'exact zero rows h',zh,'w',zw,'small h',small)
print(np.abs(W['blocks.15.attn.rel_pos_t']).max(), np.linalg.norm(W['blocks.15.attn.rel_pos_t'],axis=1))
```

<details><summary>Sandbox output of code run 7 (1,020 characters)</summary>

```
0 111 exact zero rows h [] w [] small h [104 105 106 107 108 109 110]
1 55 exact zero rows h [] w [] small h [54]
2 55 exact zero rows h [] w [] small h [52 53 54]
3 27 exact zero rows h [] w [] small h []
4 27 exact zero rows h [] w [] small h [26]
5 27 exact zero rows h [] w [] small h [26]
6 27 exact zero rows h [] w [] small h [26]
7 27 exact zero rows h [] w [] small h [26]
8 27 exact zero rows h [] w [] small h [26]
9 27 exact zero rows h [] w [] small h [26]
10 27 exact zero rows h [] w [] small h [26]
11 27 exact zero rows h [] w [] small h [26]
12 27 exact zero rows h [] w [] small h [26]
13 27 exact zero rows h [] w [] small h [26]
14 27 exact zero rows h [] w [] small h [26]
15 13 exact zero rows h [] w [] small h [ 0  1  2  3  4  5  6  7  8  9 10 11 12]
4.0367704e-05 [1.16465759e-04 1.08035551e-04 9.80631157e-05 1.00594589e-04
 8.75547266e-05 1.09391942e-04 9.54123607e-05 1.02923943e-04
 8.54566169e-05 1.08509135e-04 1.00817808e-04 9.99623226e-05
 1.04278843e-04 1.10914414e-04 9.39446982e-05]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
# cross-block correlation of rel_pos_t center rows and full tables
T={b:W[f'blocks.{b}.attn.rel_pos_t'] for b in range(8,15)}
M=np.array([[np.corrcoef(T[a].ravel(),T[b].ravel())[0,1] for b in T] for a in T]); print(M)
H={b:W[f'blocks.{b}.attn.rel_pos_h'] for b in range(4,14)}
M=np.array([[np.corrcoef(H[a].ravel(),H[b].ravel())[0,1] for b in H] for a in H]); print(M)
# relation to per-block q/k norm params
for b in range(0,15):
    p=f'blocks.{b}.attn.'
    qg=W[p+'pool_q.norm_act.0.weight']; qb=W[p+'pool_q.norm_act.0.bias']; kg=W[p+'pool_k.norm_act.0.weight']; kb=W[p+'pool_k.norm_act.0.bias']
    out=[]
    for nm in ['rel_pos_t','rel_pos_h','rel_pos_w']:
        R=W[p+nm]; 
        if np.abs(R).max()==0: out.append(nm+' zero'); continue
        mid=R.shape[0]//2 if nm=='rel_pos_t' else None
        Rm=R.mean(0)
        out.append(nm+' mean~qb %.2f ~kb %.2f ~qg %.2f ~kg %.2f ~qg*kb %.2f'%tuple(np.corrcoef(Rm,v)[0,1] for v in [qb,kb,qg,kg,qg*kb]))
    print(b,out)
```

<details><summary>Sandbox output of code run 8 (3,671 characters)</summary>

```
[[ 1.    0.01 -0.02 -0.02  0.03 -0.    0.03]
 [ 0.01  1.   -0.14  0.14  0.12  0.   -0.04]
 [-0.02 -0.14  1.   -0.01  0.03 -0.    0.02]
 [-0.02  0.14 -0.01  1.    0.03  0.03 -0.  ]
 [ 0.03  0.12  0.03  0.03  1.    0.02 -0.01]
 [-0.    0.   -0.    0.03  0.02  1.   -0.09]
 [ 0.03 -0.04  0.02 -0.   -0.01 -0.09  1.  ]]
[[ 1.    0.01  0.01  0.09 -0.02 -0.03 -0.04  0.05  0.01 -0.03]
 [ 0.01  1.   -0.01 -0.01 -0.09  0.02  0.1   0.04  0.06 -0.05]
 [ 0.01 -0.01  1.    0.03 -0.05 -0.06 -0.06  0.04 -0.06  0.01]
 [ 0.09 -0.01  0.03  1.   -0.08 -0.03  0.01  0.04  0.06 -0.01]
 [-0.02 -0.09 -0.05 -0.08  1.   -0.05 -0.07 -0.05 -0.01 -0.02]
 [-0.03  0.02 -0.06 -0.03 -0.05  1.    0.05  0.01 -0.05  0.02]
 [-0.04  0.1  -0.06  0.01 -0.07  0.05  1.   -0.02  0.03  0.02]
 [ 0.05  0.04  0.04  0.04 -0.05  0.01 -0.02  1.   -0.02  0.  ]
 [ 0.01  0.06 -0.06  0.06 -0.01 -0.05  0.03 -0.02  1.   -0.03]
 [-0.03 -0.05  0.01 -0.01 -0.02  0.02  0.02  0.   -0.03  1.  ]]
0 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.52 ~kb -0.21 ~qg -0.08 ~kg -0.22 ~qg*kb 0.06', 'rel_pos_w mean~qb -0.55 ~kb -0.19 ~qg 0.03 ~kg -0.23 ~qg*kb 0.06']
1 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.61 ~kb -0.52 ~qg -0.07 ~kg -0.17 ~qg*kb -0.33', 'rel_pos_w mean~qb -0.47 ~kb -0.41 ~qg -0.03 ~kg -0.07 ~qg*kb -0.26']
2 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.20 ~kb -0.09 ~qg 0.03 ~kg 0.10 ~qg*kb -0.11', 'rel_pos_w mean~qb -0.18 ~kb -0.26 ~qg 0.13 ~kg 0.06 ~qg*kb -0.19']
3 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.39 ~kb -0.68 ~qg 0.12 ~kg 0.10 ~qg*kb -0.54', 'rel_pos_w mean~qb -0.25 ~kb -0.40 ~qg 0.16 ~kg 0.13 ~qg*kb -0.39']
4 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.20 ~kb -0.29 ~qg 0.03 ~kg -0.21 ~qg*kb -0.31', 'rel_pos_w mean~qb -0.24 ~kb -0.27 ~qg -0.30 ~kg -0.07 ~qg*kb -0.15']
5 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.51 ~kb -0.51 ~qg 0.03 ~kg -0.20 ~qg*kb -0.45', 'rel_pos_w mean~qb -0.40 ~kb -0.37 ~qg -0.12 ~kg -0.00 ~qg*kb -0.20']
6 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.40 ~kb -0.45 ~qg -0.01 ~kg 0.09 ~qg*kb -0.40', 'rel_pos_w mean~qb -0.23 ~kb -0.34 ~qg 0.11 ~kg -0.05 ~qg*kb -0.34']
7 ['rel_pos_t zero', 'rel_pos_h mean~qb -0.24 ~kb 0.13 ~qg 0.04 ~kg -0.04 ~qg*kb 0.05', 'rel_pos_w mean~qb -0.27 ~kb 0.06 ~qg -0.07 ~kg 0.05 ~qg*kb -0.04']
8 ['rel_pos_t mean~qb -0.17 ~kb -0.19 ~qg 0.18 ~kg -0.06 ~qg*kb -0.15', 'rel_pos_h mean~qb -0.30 ~kb -0.30 ~qg -0.02 ~kg 0.07 ~qg*kb -0.27', 'rel_pos_w mean~qb -0.02 ~kb -0.17 ~qg -0.11 ~kg 0.20 ~qg*kb -0.15']
9 ['rel_pos_t mean~qb -0.25 ~kb -0.01 ~qg -0.15 ~kg 0.19 ~qg*kb 0.03', 'rel_pos_h mean~qb -0.12 ~kb -0.03 ~qg 0.07 ~kg -0.26 ~qg*kb 0.03', 'rel_pos_w mean~qb -0.26 ~kb -0.08 ~qg -0.03 ~kg -0.14 ~qg*kb -0.05']
10 ['rel_pos_t mean~qb -0.48 ~kb -0.34 ~qg -0.10 ~kg 0.09 ~qg*kb -0.24', 'rel_pos_h mean~qb -0.46 ~kb -0.36 ~qg -0.10 ~kg -0.03 ~qg*kb -0.25', 'rel_pos_w mean~qb -0.55 ~kb -0.43 ~qg -0.17 ~kg 0.04 ~qg*kb -0.28']
11 ['rel_pos_t mean~qb -0.67 ~kb -0.22 ~qg 0.04 ~kg 0.05 ~qg*kb -0.17', 'rel_pos_h mean~qb -0.38 ~kb -0.04 ~qg -0.08 ~kg -0.02 ~qg*kb -0.02', 'rel_pos_w mean~qb -0.31 ~kb -0.24 ~qg 0.23 ~kg -0.16 ~qg*kb -0.20']
12 ['rel_pos_t mean~qb -0.44 ~kb -0.03 ~qg -0.03 ~kg 0.00 ~qg*kb 0.01', 'rel_pos_h mean~qb -0.10 ~kb 0.07 ~qg 0.09 ~kg 0.16 ~qg*kb 0.00', 'rel_pos_w mean~qb -0.45 ~kb -0.12 ~qg 0.12 ~kg 0.05 ~qg*kb -0.12']
13 ['rel_pos_t mean~qb -0.14 ~kb -0.00 ~qg 0.17 ~kg -0.06 ~qg*kb 0.00', 'rel_pos_h mean~qb -0.07 ~kb 0.19 ~qg -0.23 ~kg 0.13 ~qg*kb 0.12', 'rel_pos_w mean~qb 0.02 ~kb 0.07 ~qg -0.02 ~kg 0.00 ~qg*kb 0.03']
14 ['rel_pos_t mean~qb 0.00 ~kb -0.02 ~qg 0.04 ~kg -0.02 ~qg*kb -0.06', 'rel_pos_h mean~qb 0.16 ~kb 0.21 ~qg 0.02 ~kg 0.14 ~qg*kb 0.25', 'rel_pos_w mean~qb 0.13 ~kb 0.07 ~qg -0.09 ~kg 0.19 ~qg*kb 0.10']
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for b in range(16):
    p=f'blocks.{b}.attn.'
    qb=W[p+'pool_q.norm_act.0.bias']
    for nm in ['rel_pos_t','rel_pos_h']:
        R=W[p+nm]
        if np.abs(R).max()==0 or b==15: continue
        prof=R@qb
        u=qb/np.linalg.norm(qb)
        frac=np.linalg.norm(R@u)**2/np.linalg.norm(R)**2
        Rc=R-R.mean(0); fracc=np.linalg.norm(Rc@u)**2/np.linalg.norm(Rc)**2
        print(b,nm,'frac along qb %.3f (centered %.3f) |qb| %.2f'%(frac,fracc,np.linalg.norm(qb)),'prof',prof if nm=='rel_pos_t' else prof[::2])
```

<details><summary>Sandbox output of code run 9 (3,773 characters)</summary>

```
0 rel_pos_h frac along qb 0.157 (centered 0.155) |qb| 2.71 prof [-2.06 -0.46 -0.24 -0.13 -1.97 -0.33 -0.74 -0.33 -1.64 -0.46 -0.81  0.05 -1.4  -0.13 -0.96 -0.27 -1.27 -0.06 -0.28 -0.31 -0.83 -0.12 -0.07  0.1   0.76  0.34  0.41  0.47  0.65  0.16  0.31  0.02  0.5   0.19  0.15  0.18
  0.61 -0.29  0.25  0.3   0.82  0.42  0.37  0.26  0.78  0.4   0.05 -0.04  0.16  0.32  0.68 -0.06  0.   -0.    0.    0.  ]
1 rel_pos_h frac along qb 0.153 (centered 0.135) |qb| 1.92 prof [-0.23 -0.04 -0.53 -0.49 -0.6  -0.24 -0.25 -0.14 -0.02  0.06  0.14  0.39  0.77  0.22  0.82  0.52 -0.05 -0.11 -0.71 -0.46 -0.97 -0.72 -0.74 -0.15 -0.09 -0.11 -0.13  0.  ]
2 rel_pos_h frac along qb 0.063 (centered 0.063) |qb| 2.02 prof [ 0.55  0.03  0.02 -0.1   0.16  0.18  0.15  0.04  0.32  0.36  0.52  0.52  0.75  0.73  0.6   0.19  0.34  0.1   0.13  0.09  0.18 -0.07 -0.08 -0.5  -0.04  0.51  0.    0.  ]
3 rel_pos_h frac along qb 0.111 (centered 0.086) |qb| 1.55 prof [-0.3  -0.98 -0.79 -0.79 -0.44 -0.2   0.5   0.39 -0.07 -0.73 -1.03 -1.37 -1.13 -0.96]
4 rel_pos_h frac along qb 0.031 (centered 0.029) |qb| 1.68 prof [ 0.36  0.19 -0.01  0.04  0.03 -0.28 -0.63 -0.49 -0.26 -0.29 -0.17 -0.31 -0.59  0.  ]
5 rel_pos_h frac along qb 0.099 (centered 0.048) |qb| 1.56 prof [-0.89 -1.04 -0.95 -0.73 -0.44 -0.25 -0.24  0.02 -0.19 -0.54 -1.06 -1.17 -1.33 -0.  ]
6 rel_pos_h frac along qb 0.050 (centered 0.038) |qb| 0.98 prof [-0.29 -0.4  -0.42 -0.33 -0.26  0.17  0.25  0.23  0.05 -0.26 -0.32 -0.34 -0.4   0.  ]
7 rel_pos_h frac along qb 0.118 (centered 0.124) |qb| 1.27 prof [ 0.03  0.12  0.32  0.46  0.88  0.45 -0.78 -1.23 -1.15 -0.62 -0.23 -0.2  -0.44 -0.  ]
8 rel_pos_t frac along qb 0.005 (centered 0.004) |qb| 1.21 prof [-0.14 -0.24 -0.09  0.02  0.01 -0.06 -0.   -0.1  -0.04 -0.01 -0.02 -0.06  0.05 -0.03 -0.03]
8 rel_pos_h frac along qb 0.070 (centered 0.063) |qb| 1.21 prof [-0.6  -0.69 -0.68 -0.3  -0.29 -0.39 -0.05  0.33  0.52  0.42 -0.01 -0.2  -0.19 -0.  ]
9 rel_pos_t frac along qb 0.033 (centered 0.022) |qb| 0.99 prof [-0.22 -0.35 -0.34 -0.23 -0.16  0.02  0.08  0.08  0.14  0.04 -0.18 -0.15 -0.26 -0.21 -0.14]
9 rel_pos_h frac along qb 0.014 (centered 0.015) |qb| 0.99 prof [-0.05 -0.02 -0.18  0.06  0.04 -0.02 -0.41 -0.1   0.01  0.26  0.08  0.04  0.04 -0.  ]
10 rel_pos_t frac along qb 0.058 (centered 0.032) |qb| 1.00 prof [-0.59 -0.38 -0.13 -0.09 -0.21 -0.2  -0.14  0.06  0.04 -0.17 -0.15 -0.27 -0.22 -0.05 -0.02]
10 rel_pos_h frac along qb 0.116 (centered 0.101) |qb| 1.00 prof [-0.14 -0.71 -0.69 -0.53 -0.46 -0.48 -0.42  0.06  0.47  0.46  0.24  0.1   0.11 -0.  ]
11 rel_pos_t frac along qb 0.072 (centered 0.031) |qb| 1.00 prof [-0.14 -0.03 -0.25 -0.05 -0.19 -0.19 -0.27 -0.53 -0.24 -0.06 -0.05 -0.15 -0.01 -0.37 -0.08]
11 rel_pos_h frac along qb 0.039 (centered 0.034) |qb| 1.00 prof [ 0.14  0.06  0.1  -0.33 -0.15 -0.28 -0.26 -0.35 -0.21  0.09 -0.11 -0.04 -0.2  -0.  ]
12 rel_pos_t frac along qb 0.018 (centered 0.018) |qb| 0.59 prof [-0.1   0.07  0.09 -0.02 -0.14 -0.09 -0.09 -0.   -0.07 -0.02  0.07 -0.03  0.03  0.07  0.01]
12 rel_pos_h frac along qb 0.041 (centered 0.042) |qb| 0.59 prof [ 0.18 -0.02 -0.04 -0.05 -0.15 -0.04  0.09  0.13 -0.03 -0.11  0.03 -0.05  0.01 -0.  ]
13 rel_pos_t frac along qb 0.005 (centered 0.005) |qb| 0.87 prof [-0.06 -0.1  -0.01  0.11  0.07  0.04 -0.03 -0.04 -0.04 -0.02  0.04  0.04 -0.06 -0.03 -0.03]
13 rel_pos_h frac along qb 0.019 (centered 0.020) |qb| 0.87 prof [-0.04  0.    0.28 -0.17  0.01  0.11 -0.2   0.   -0.06  0.06  0.11  0.19  0.14  0.  ]
14 rel_pos_t frac along qb 0.017 (centered 0.017) |qb| 1.53 prof [ 0.27  0.    0.05 -0.05 -0.04  0.13 -0.01 -0.07  0.32 -0.2   0.06 -0.15 -0.41 -0.12  0.18]
14 rel_pos_h frac along qb 0.008 (centered 0.007) |qb| 1.53 prof [-0.07  0.32  0.06  0.09  0.08  0.09 -0.11 -0.12 -0.12  0.11  0.16  0.1   0.01  0.  ]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for b in range(8,15):
    p=f'blocks.{b}.attn.'
    R=W[p+'rel_pos_t']; Rh=W[p+'rel_pos_h']; Rw=W[p+'rel_pos_w']
    ex=R[7]-np.delete(R,7,0).mean(0)
    feats={'qb':W[p+'pool_q.norm_act.0.bias'],'kb':W[p+'pool_k.norm_act.0.bias'],'qg':W[p+'pool_q.norm_act.0.weight'],'kg':W[p+'pool_k.norm_act.0.weight'],
           'hc':Rh[13]-Rh.mean(0),'wc':Rw[13]-Rw.mean(0),'hmean':Rh.mean(0),'wmean':Rw.mean(0)}
    print(b,'|ex| %.2f'%np.linalg.norm(ex),' '.join('%s %.2f'%(k,np.corrcoef(ex,v)[0,1]) for k,v in feats.items()),
          '| Tmean~hmean %.2f ~wmean %.2f'%(np.corrcoef(R.mean(0),Rh.mean(0))[0,1],np.corrcoef(R.mean(0),Rw.mean(0))[0,1]),
          'norms Tmean %.2f hmean %.2f'%(np.linalg.norm(R.mean(0)),np.linalg.norm(Rh[:26].mean(0))))
    U,s,Vt=np.linalg.svd(R-R.mean(0)); print('   top comp row profile',U[:,0]*s[0], 'sv',s[:4])
```

<details><summary>Sandbox output of code run 10 (2,013 characters)</summary>

```
8 |ex| 1.84 qb 0.03 kb 0.16 qg -0.09 kg 0.09 hc -0.04 wc -0.16 hmean -0.08 wmean -0.14 | Tmean~hmean 0.24 ~wmean 0.25 norms Tmean 0.33 hmean 0.51
   top comp row profile [-0.23 -0.24 -0.34 -0.33 -0.13  0.3   0.92  1.55  0.66 -0.16 -0.37 -0.4  -0.46 -0.49 -0.28] sv [2.23 1.88 1.21 0.95]
9 |ex| 1.91 qb -0.04 kb -0.19 qg 0.12 kg -0.26 hc -0.02 wc -0.07 hmean -0.12 wmean -0.13 | Tmean~hmean 0.18 ~wmean 0.36 norms Tmean 0.35 hmean 0.31
   top comp row profile [-0.46 -0.55 -0.41 -0.36 -0.2   0.21  0.96  1.68  0.98  0.19 -0.31 -0.39 -0.38 -0.37 -0.62] sv [2.56 2.3  1.03 0.8 ]
10 |ex| 1.63 qb 0.14 kb 0.12 qg 0.04 kg -0.04 hc -0.06 wc 0.15 hmean -0.14 wmean -0.31 | Tmean~hmean 0.32 ~wmean 0.53 norms Tmean 0.35 hmean 0.50
   top comp row profile [-0.18 -0.43 -0.36 -0.32 -0.18 -0.06  0.52  1.44  0.71  0.29 -0.09 -0.25 -0.47 -0.44 -0.2 ] sv [1.99 1.69 0.95 0.93]
11 |ex| 1.66 qb -0.24 kb -0.21 qg 0.29 kg -0.14 hc 0.39 wc -0.22 hmean -0.21 wmean 0.30 | Tmean~hmean 0.63 ~wmean 0.42 norms Tmean 0.26 hmean 0.18
   top comp row profile [-0.13 -0.42 -0.21 -0.14 -0.03  0.23  0.66  1.47  0.34 -0.18 -0.37 -0.26 -0.41 -0.45 -0.11] sv [1.9  1.14 1.03 0.78]
12 |ex| 1.40 qb 0.18 kb -0.07 qg 0.01 kg 0.05 hc 0.07 wc 0.03 hmean -0.07 wmean -0.11 | Tmean~hmean 0.06 ~wmean 0.36 norms Tmean 0.20 hmean 0.17
   top comp row profile [-0.45  0.3   0.26  0.33  0.27  0.29  0.29 -1.18 -0.15 -0.01  0.19  0.13  0.15  0.47 -0.91] sv [1.8  1.44 1.03 0.92]
13 |ex| 1.50 qb 0.01 kb 0.15 qg -0.18 kg 0.14 hc -0.06 wc 0.04 hmean -0.05 wmean -0.09 | Tmean~hmean 0.03 ~wmean 0.05 norms Tmean 0.12 hmean 0.17
   top comp row profile [-0.02 -0.41 -0.23 -0.25 -0.13  0.3   0.64  1.18  0.5   0.13 -0.24 -0.37 -0.52 -0.34 -0.22] sv [1.76 1.3  1.   0.96]
14 |ex| 1.70 qb -0.05 kb -0.05 qg -0.12 kg 0.01 hc 0.04 wc 0.02 hmean -0.16 wmean -0.09 | Tmean~hmean 0.02 ~wmean -0.04 norms Tmean 0.13 hmean 0.23
   top comp row profile [-0.18 -0.09 -0.28 -0.38 -0.18  0.39  0.6   1.47  0.42 -0.02 -0.24 -0.39 -0.4  -0.58 -0.12] sv [1.97 1.36 1.21 1.09]
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def ln(v): return (v-v.mean())/(v.std()+1e-6)
def Eq(b):
    p=f'blocks.{b}.'
    Wqkv=W[p+'attn.qkv.weight']; bqkv=W[p+'attn.qkv.bias']; dout=Wqkv.shape[0]//3; nh=dout//96
    b1=W[p+'norm1.bias']
    pre=(Wqkv[:dout]@b1+bqkv[:dout]).reshape(nh,96)
    ks=W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    g=W[p+'attn.pool_q.norm_act.0.weight']; bb=W[p+'attn.pool_q.norm_act.0.bias']
    return np.array([g*ln(pre[h]*ks)+bb for h in range(nh)])
for b in range(15):
    E=Eq(b)
    out=[]
    for nm in ['rel_pos_t','rel_pos_h','rel_pos_w']:
        R=W[f'blocks.{b}.attn.{nm}']
        if np.abs(R).max()==0: continue
        prof=(E@R.T)  # heads x rows
        Rc=R-R.mean(0)
        frac=np.mean([np.linalg.norm(Rc@(e/np.linalg.norm(e)))**2/np.linalg.norm(Rc)**2 for e in E])
        out.append((nm,round(frac,3)))
        if nm=='rel_pos_t': print(b,'t prof per head\n',prof)
    print(b,out)
```

<details><summary>Sandbox output of code run 11 (4,427 characters)</summary>

```
0 [('rel_pos_h', np.float32(0.022)), ('rel_pos_w', np.float32(0.025))]
1 [('rel_pos_h', np.float32(0.044)), ('rel_pos_w', np.float32(0.021))]
2 [('rel_pos_h', np.float32(0.034)), ('rel_pos_w', np.float32(0.035))]
3 [('rel_pos_h', np.float32(0.051)), ('rel_pos_w', np.float32(0.026))]
4 [('rel_pos_h', np.float32(0.047)), ('rel_pos_w', np.float32(0.014))]
5 [('rel_pos_h', np.float32(0.06)), ('rel_pos_w', np.float32(0.012))]
6 [('rel_pos_h', np.float32(0.052)), ('rel_pos_w', np.float32(0.032))]
7 [('rel_pos_h', np.float32(0.11)), ('rel_pos_w', np.float32(0.037))]
8 t prof per head
 [[-0.09 -0.24 -0.06  0.1   0.04 -0.1  -0.04 -0.18 -0.13  0.02  0.08  0.   -0.04  0.09  0.01]
 [-0.33 -0.54 -0.11  0.02  0.15  0.29  0.2  -0.32 -0.08  0.11 -0.12 -0.04 -0.11  0.03 -0.11]
 [ 0.08 -0.3  -0.15 -0.26 -0.26 -0.43 -0.44  0.15  0.16 -0.35 -0.19 -0.26 -0.07 -0.47 -0.02]
 [ 0.08 -0.01  0.07  0.17  0.13 -0.07 -0.13 -0.34 -0.16 -0.    0.06  0.17  0.33  0.12  0.16]]
8 [('rel_pos_t', np.float32(0.007)), ('rel_pos_h', np.float32(0.063)), ('rel_pos_w', np.float32(0.045))]
9 t prof per head
 [[-0.46 -0.69 -0.71 -0.54 -0.42 -0.13  0.12  0.58  0.38 -0.02 -0.25 -0.43 -0.47 -0.34 -0.48]
 [-0.15 -0.4  -0.32 -0.24 -0.05  0.1   0.21 -0.12 -0.02  0.01 -0.28 -0.1  -0.3  -0.23 -0.15]
 [-0.06 -0.26 -0.36 -0.18 -0.07  0.18  0.05 -0.26  0.02  0.17 -0.2  -0.07 -0.27 -0.09 -0.04]
 [ 0.17  0.24 -0.12  0.03 -0.1   0.29 -0.12 -0.92 -0.11  0.22  0.    0.28  0.1   0.43  0.41]]
9 [('rel_pos_t', np.float32(0.013)), ('rel_pos_h', np.float32(0.038)), ('rel_pos_w', np.float32(0.015))]
10 t prof per head
 [[-0.69 -0.46 -0.01 -0.04 -0.17 -0.06  0.06 -0.02 -0.   -0.26 -0.28 -0.37 -0.24  0.01 -0.03]
 [-0.83 -0.53 -0.12  0.02 -0.19 -0.14 -0.1  -0.06  0.03 -0.24 -0.18 -0.33 -0.26  0.09 -0.04]
 [-0.85 -0.55 -0.2  -0.28 -0.54 -0.25 -0.1   0.34  0.08 -0.25 -0.33 -0.26 -0.26 -0.01 -0.1 ]
 [-0.59 -0.36  0.06  0.04 -0.21 -0.15 -0.15 -0.21  0.02 -0.23 -0.1  -0.15 -0.03  0.19  0.05]]
10 [('rel_pos_t', np.float32(0.022)), ('rel_pos_h', np.float32(0.028)), ('rel_pos_w', np.float32(0.042))]
11 t prof per head
 [[ 0.01 -0.02 -0.14 -0.08 -0.38 -0.17 -0.19  0.   -0.03 -0.15 -0.26 -0.1  -0.13 -0.56  0.02]
 [-0.38  0.07 -0.39 -0.06 -0.16 -0.36 -0.58 -1.48 -0.51  0.21  0.24 -0.37  0.08 -0.28 -0.03]
 [-0.08 -0.04 -0.26 -0.03 -0.26  0.1   0.03  0.35  0.05 -0.16 -0.29  0.   -0.15 -0.53 -0.19]
 [-0.13  0.09 -0.15 -0.09 -0.28 -0.23 -0.45 -0.92 -0.38 -0.03  0.08 -0.15  0.19  0.03  0.12]]
11 [('rel_pos_t', np.float32(0.025)), ('rel_pos_h', np.float32(0.017)), ('rel_pos_w', np.float32(0.037))]
12 t prof per head
 [[-0.63 -0.32 -0.46 -0.31 -0.48 -0.01 -0.02  0.39  0.15  0.01  0.   -0.23 -0.16 -0.05  0.01]
 [-0.92 -0.38 -0.6  -0.8  -0.97  0.01 -0.43  0.87 -0.07  0.2   0.09  0.21 -0.03 -0.14  0.4 ]
 [-0.52 -0.3  -0.21 -0.31 -0.5  -0.13 -0.14  0.38  0.05  0.11  0.08 -0.07 -0.23 -0.07 -0.04]
 [-0.53 -0.26  0.05 -0.3  -0.81 -0.18 -0.26  0.68 -0.14  0.17  0.01 -0.15 -0.06  0.01  0.05]]
12 [('rel_pos_t', np.float32(0.028)), ('rel_pos_h', np.float32(0.022)), ('rel_pos_w', np.float32(0.026))]
13 t prof per head
 [[ 0.4   0.74  0.18  0.31  0.46 -0.18 -0.28 -0.76 -0.87 -0.55 -0.03  0.25  0.4   0.57  0.64]
 [-0.04 -0.    0.11  0.43  0.27  0.15 -0.52 -1.02 -0.71 -0.29 -0.06  0.85  0.77  0.56  0.99]
 [ 0.11 -0.01 -0.03  0.21  0.18 -0.09 -0.19 -0.08 -0.48 -0.3  -0.12 -0.05 -0.06  0.19  0.62]
 [-0.32 -0.62 -0.41 -0.11  0.19 -0.08  1.08  0.14  0.3   0.23 -0.38 -0.21 -0.43  0.06  0.15]]
13 [('rel_pos_t', np.float32(0.018)), ('rel_pos_h', np.float32(0.019)), ('rel_pos_w', np.float32(0.022))]
14 t prof per head
 [[ 0.21 -0.1   0.06  0.09  0.    0.19  0.03 -0.37  0.16  0.1   0.36 -0.07 -0.48  0.12  0.3 ]
 [ 0.18  0.21 -0.02 -0.14 -0.04  0.25 -0.18 -0.19  0.52 -0.06  0.34 -0.07 -0.85 -0.12  0.37]
 [ 0.21 -0.15 -0.28 -0.16 -0.15  0.11  0.27  0.13  0.41 -0.06 -0.12 -0.14 -0.39 -0.11  0.02]
 [ 0.3   0.03 -0.13 -0.27 -0.22  0.09  0.13  0.04  0.32 -0.32  0.16 -0.19 -0.72  0.08  0.43]
 [ 0.22  0.08 -0.06 -0.02 -0.03  0.25 -0.21  0.01  0.37  0.04  0.24 -0.11 -0.68 -0.31  0.2 ]
 [ 0.21  0.12 -0.08 -0.01  0.06  0.28  0.2  -0.02  0.37 -0.22 -0.12 -0.21 -0.43 -0.34 -0.07]
 [ 0.03 -0.13  0.06  0.17  0.04  0.32  0.02 -0.01  0.1  -0.02  0.37 -0.2  -0.53 -0.13  0.36]
 [ 0.27  0.12 -0.11 -0.43 -0.27  0.15 -0.07  0.55  0.32 -0.33 -0.16 -0.15 -0.43 -0.25  0.26]]
14 [('rel_pos_t', np.float32(0.015)), ('rel_pos_h', np.float32(0.008)), ('rel_pos_w', np.float32(0.011))]
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
for b in range(16):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight']; m3=W[p+'mlp.3.weight']; b0=W[p+'mlp.0.bias']
    r0=np.linalg.norm(m0,axis=1); c3=np.linalg.norm(m3,axis=0)
    dead=(r0<0.3*np.median(r0)).sum()
    print(b,'hidden',len(r0),'dead',dead,'r0 pct',np.percentile(r0,[5,25,50,75,95]),'c3 pct',np.percentile(c3,[5,50,95]))
for k in W:
    if k.endswith('norm1.weight') or k.endswith('norm2.weight') or 'norm_act.0.weight' in k or k=='norm.weight':
        v=W[k]; 
        if (v<0).mean()>0.05: print(k,'neg frac %.2f'%(v<0).mean())
```

<details><summary>Sandbox output of code run 12 (1,682 characters)</summary>

```
0 hidden 384 dead 39 r0 pct [0.142 0.767 0.881 0.977 1.162] c3 pct [0.034 0.941 1.331]
1 hidden 768 dead 0 r0 pct [1.022 1.105 1.173 1.249 1.378] c3 pct [0.865 1.066 1.319]
2 hidden 768 dead 0 r0 pct [0.097 0.107 0.116 1.115 1.341] c3 pct [0.081 0.101 1.553]
3 hidden 1536 dead 0 r0 pct [1.404 1.528 1.624 1.706 1.832] c3 pct [1.209 1.388 1.725]
4 hidden 1536 dead 0 r0 pct [1.468 1.562 1.639 1.711 1.828] c3 pct [1.299 1.464 1.802]
5 hidden 1536 dead 0 r0 pct [1.506 1.591 1.645 1.708 1.828] c3 pct [1.405 1.575 1.87 ]
6 hidden 1536 dead 0 r0 pct [1.527 1.595 1.645 1.703 1.804] c3 pct [1.499 1.675 1.941]
7 hidden 1536 dead 0 r0 pct [1.52  1.593 1.644 1.704 1.803] c3 pct [1.561 1.743 2.069]
8 hidden 1536 dead 0 r0 pct [1.501 1.588 1.645 1.702 1.784] c3 pct [1.623 1.819 2.154]
9 hidden 1536 dead 0 r0 pct [1.466 1.576 1.641 1.696 1.774] c3 pct [1.658 1.867 2.325]
10 hidden 1536 dead 0 r0 pct [1.403 1.556 1.63  1.688 1.791] c3 pct [1.676 1.938 2.614]
11 hidden 1536 dead 0 r0 pct [1.414 1.565 1.637 1.7   1.793] c3 pct [1.693 1.996 2.572]
12 hidden 1536 dead 0 r0 pct [1.46  1.599 1.662 1.719 1.806] c3 pct [1.702 2.036 2.518]
13 hidden 1536 dead 0 r0 pct [1.513 1.625 1.677 1.729 1.81 ] c3 pct [1.704 1.997 2.406]
14 hidden 3072 dead 0 r0 pct [1.938 2.054 2.149 2.243 2.383] c3 pct [2.088 2.442 2.911]
15 hidden 3072 dead 0 r0 pct [1.97  2.096 2.184 2.272 2.401] c3 pct [2.106 2.455 3.133]
blocks.1.attn.pool_q.norm_act.0.weight neg frac 0.09
blocks.1.attn.pool_v.norm_act.0.weight neg frac 0.12
blocks.2.attn.pool_k.norm_act.0.weight neg frac 0.08
blocks.2.attn.pool_v.norm_act.0.weight neg frac 0.05
blocks.14.norm2.weight neg frac 0.12
blocks.15.norm2.weight neg frac 0.10
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(precision=6, suppress=False, linewidth=220)
for b in range(16):
    h=W[f'blocks.{b}.attn.rel_pos_h']; w=W[f'blocks.{b}.attn.rel_pos_w']
    nh=np.linalg.norm(h,axis=1); nw=np.linalg.norm(w,axis=1)
    idx=np.where(nh<1e-2)[0]
    print(b, idx, nh[idx], nw[idx] if len(idx) else '')
```

<details><summary>Sandbox output of code run 13 (1,115 characters)</summary>

```
0 [104 105 106 107 108 109 110] [1.072695e-04 1.017451e-04 1.015314e-04 1.006610e-04 1.039226e-04 9.791114e-05 8.638998e-05] [1.058060e-04 1.005067e-04 1.028872e-04 1.075065e-04 1.067203e-04 9.535934e-05 1.060110e-04]
1 [54] [0.000101] [9.953322e-05]
2 [52 53 54] [7.606923e-05 9.650961e-05 1.036351e-04] [9.809910e-05 8.144684e-05 1.129293e-04]
3 [] [] 
4 [26] [0.000116] [9.971426e-05]
5 [26] [9.351884e-05] [0.000103]
6 [26] [0.000114] [9.801776e-05]
7 [26] [0.000102] [9.468591e-05]
8 [26] [8.6633e-05] [9.521156e-05]
9 [26] [9.744103e-05] [0.000116]
10 [26] [9.984701e-05] [9.642215e-05]
11 [26] [0.000101] [0.000105]
12 [26] [9.462998e-05] [0.000104]
13 [26] [0.000102] [8.581411e-05]
14 [26] [9.611695e-05] [9.853546e-05]
15 [ 0  1  2  3  4  5  6  7  8  9 10 11 12] [1.016063e-04 1.018299e-04 1.022682e-04 9.400227e-05 9.879388e-05 9.799514e-05 9.046368e-05 1.087877e-04 9.723064e-05 1.139800e-04 1.015997e-04 1.016774e-04 1.052462e-04] [9.024370e-05 9.974278e-05 1.127208e-04 1.089971e-04 1.059919e-04 9.639809e-05 9.973085e-05 9.796498e-05 1.003129e-04 9.941329e-05 1.030862e-04 1.089818e-04 9.609283e-05]
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for b in range(8,15):
    p=f'blocks.{b}.attn.'
    def top(R,k=3):
        Rc=R-R.mean(0); U,s,Vt=np.linalg.svd(Rc,full_matrices=False); return Vt[:k],s[:k],U[:,:k]
    Vt,st,_=top(W[p+'rel_pos_t'])
    Rh=W[p+'rel_pos_h'][:26]; Rw=W[p+'rel_pos_w'][:26]
    Vh,sh,Uh=top(Rh); Vw,sw,Uw=top(Rw)
    print(b,'cos t-h\n',np.abs(Vt@Vh.T),'\ncos t-w\n',np.abs(Vt@Vw.T))
    # projection of R_t centered onto span(top5 h & w)
    B=np.linalg.qr(np.vstack([top(Rh,5)[0],top(Rw,5)[0]]).T)[0]
    Rc=W[p+'rel_pos_t']-W[p+'rel_pos_t'].mean(0)
    print('   frac of Rt in span top5 h,w: %.3f (chance %.3f)'%(np.linalg.norm(Rc@B)**2/np.linalg.norm(Rc)**2, B.shape[1]/96))
```

<details><summary>Sandbox output of code run 14 (1,293 characters)</summary>

```
8 cos t-h
 [[0.07 0.08 0.09]
 [0.02 0.03 0.05]
 [0.11 0.06 0.06]] 
cos t-w
 [[0.03 0.07 0.2 ]
 [0.06 0.02 0.12]
 [0.   0.08 0.03]]
   frac of Rt in span top5 h,w: 0.107 (chance 0.104)
9 cos t-h
 [[0.15 0.   0.08]
 [0.04 0.06 0.03]
 [0.1  0.14 0.2 ]] 
cos t-w
 [[0.07 0.01 0.21]
 [0.08 0.04 0.1 ]
 [0.04 0.15 0.02]]
   frac of Rt in span top5 h,w: 0.154 (chance 0.104)
10 cos t-h
 [[0.08 0.04 0.12]
 [0.05 0.09 0.19]
 [0.12 0.07 0.07]] 
cos t-w
 [[0.31 0.03 0.11]
 [0.03 0.01 0.13]
 [0.04 0.12 0.08]]
   frac of Rt in span top5 h,w: 0.150 (chance 0.104)
11 cos t-h
 [[0.16 0.51 0.11]
 [0.03 0.09 0.07]
 [0.02 0.09 0.07]] 
cos t-w
 [[0.33 0.05 0.02]
 [0.02 0.06 0.  ]
 [0.06 0.03 0.02]]
   frac of Rt in span top5 h,w: 0.239 (chance 0.104)
12 cos t-h
 [[0.03 0.21 0.06]
 [0.38 0.12 0.48]
 [0.33 0.1  0.4 ]] 
cos t-w
 [[0.01 0.14 0.05]
 [0.51 0.31 0.21]
 [0.11 0.21 0.19]]
   frac of Rt in span top5 h,w: 0.225 (chance 0.104)
13 cos t-h
 [[0.12 0.21 0.28]
 [0.33 0.2  0.01]
 [0.18 0.07 0.14]] 
cos t-w
 [[0.11 0.29 0.31]
 [0.09 0.2  0.18]
 [0.07 0.2  0.01]]
   frac of Rt in span top5 h,w: 0.184 (chance 0.104)
14 cos t-h
 [[0.15 0.13 0.04]
 [0.09 0.23 0.27]
 [0.13 0.03 0.14]] 
cos t-w
 [[0.07 0.16 0.09]
 [0.29 0.07 0.04]
 [0.03 0.33 0.02]]
   frac of Rt in span top5 h,w: 0.167 (chance 0.104)
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def feats(b):
    p=f'blocks.{b}.attn.'
    Rh=W[p+'rel_pos_h']; Rw=W[p+'rel_pos_w']
    used=np.linalg.norm(Rh,axis=1)>1e-3
    Rh=Rh[used]; Rw=Rw[np.linalg.norm(Rw,axis=1)>1e-3]
    ch=Rh.shape[0]//2; cw=Rw.shape[0]//2
    F=[Rh.mean(0),Rw.mean(0),Rh[ch]-Rh.mean(0),Rw[cw]-Rw.mean(0),W[p+'pool_q.norm_act.0.bias'],W[p+'pool_k.norm_act.0.bias']]
    return np.stack(F,1)  # 96 x 6
blocks=list(range(8,15))
X={b:feats(b) for b in blocks}; Y={b:W[f'blocks.{b}.attn.rel_pos_t'] for b in blocks}
for lam in [0,1,10,100]:
    err=0; base=0; err_mean=0
    for hold in blocks:
        tr=[b for b in blocks if b!=hold]
        Xs=np.vstack([X[b] for b in tr]); Ys=np.vstack([Y[b] for b in tr])  # (96*6) x 15
        C=np.linalg.solve(Xs.T@Xs+lam*np.eye(6),Xs.T@Ys)
        pred=X[hold]@C
        err+=np.sum((Y[hold]-pred)**2); base+=np.sum(Y[hold]**2)
    print(lam,'CV R2 %.4f'%(1-err/base))
Xs=np.vstack([X[b] for b in blocks]); Ys=np.vstack([Y[b] for b in blocks])
C=np.linalg.lstsq(Xs,Ys,rcond=None)[0]; print(C)
```

<details><summary>Sandbox output of code run 15 (333 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 20, in <module>
    C=np.linalg.solve(Xs.T@Xs+lam*np.eye(6),Xs.T@Ys)
                                            ~~~~^~~
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 90 is different from 576)
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def feats(b):
    p=f'blocks.{b}.attn.'
    Rh=W[p+'rel_pos_h']; Rw=W[p+'rel_pos_w']
    Rh=Rh[np.linalg.norm(Rh,axis=1)>1e-3]; Rw=Rw[np.linalg.norm(Rw,axis=1)>1e-3]
    ch=Rh.shape[0]//2; cw=Rw.shape[0]//2
    F=[Rh.mean(0),Rw.mean(0),Rh[ch]-Rh.mean(0),Rw[cw]-Rw.mean(0),W[p+'pool_q.norm_act.0.bias'],W[p+'pool_k.norm_act.0.bias']]
    return np.stack(F,1)
blocks=list(range(8,15))
X={b:feats(b) for b in blocks}; Y={b:W[f'blocks.{b}.attn.rel_pos_t'].T for b in blocks}
for cols in [[0],[0,1],[0,1,4],[0,1,2,3],[0,1,2,3,4,5]]:
  for lam in [0,10]:
    err=0; base=0
    for hold in blocks:
        tr=[b for b in blocks if b!=hold]
        Xs=np.vstack([X[b][:,cols] for b in tr]); Ys=np.vstack([Y[b] for b in tr])
        C=np.linalg.solve(Xs.T@Xs+lam*np.eye(len(cols)),Xs.T@Ys)
        err+=np.sum((Y[hold]-X[hold][:,cols]@C)**2); base+=np.sum(Y[hold]**2)
    print(cols,lam,'CV R2 %.4f'%(1-err/base))
Xs=np.vstack([X[b][:,[0,1]] for b in blocks]); Ys=np.vstack([Y[b] for b in blocks])
print(np.linalg.lstsq(Xs,Ys,rcond=None)[0])
```

<details><summary>Sandbox output of code run 16 (479 characters)</summary>

```
[0] 0 CV R2 0.0026
[0] 10 CV R2 0.0005
[0, 1] 0 CV R2 0.0002
[0, 1] 10 CV R2 0.0011
[0, 1, 4] 0 CV R2 -0.0006
[0, 1, 4] 10 CV R2 0.0034
[0, 1, 2, 3] 0 CV R2 0.0282
[0, 1, 2, 3] 10 CV R2 0.0042
[0, 1, 2, 3, 4, 5] 0 CV R2 0.0210
[0, 1, 2, 3, 4, 5] 10 CV R2 0.0035
[[ 0.017  0.252  0.017 -0.057 -0.049 -0.055  0.024 -0.168  0.208  0.086  0.167  0.067  0.023  0.237  0.053]
 [ 0.453  0.469  0.281  0.27   0.236  0.192  0.299 -0.03   0.109  0.131  0.122  0.463  0.533  0.425  0.243]]
```

</details>

### Turn 17 · model

```python
import numpy as np
for k,v in W.items():
    z=(v==0).mean()
    if z>0.001: print('zeros',k,z)
    if not np.isfinite(v).all(): print('nonfinite',k)
# duplicate tensors / rows
keys=list(W)
for i,a in enumerate(keys):
    for b in keys[i+1:]:
        if W[a].shape==W[b].shape and W[a].size>20:
            va=W[a].ravel(); vb=W[b].ravel()
            c=np.corrcoef(va,vb)[0,1] if va.std()>0 and vb.std()>0 else 0
            if abs(c)>0.5: print('corr',a,b,round(c,3))
# duplicate rows in 2D weights
for k,v in W.items():
    if v.ndim==2 and v.shape[0]>1:
        u=np.unique(v.round(6),axis=0)
        if u.shape[0]<v.shape[0]: print('dup rows',k,v.shape[0]-u.shape[0])
```

<details><summary>Sandbox output of code run 17 (20,033 characters)</summary>

```
zeros blocks.0.attn.rel_pos_t 1.0
zeros blocks.1.attn.rel_pos_t 1.0
zeros blocks.2.attn.rel_pos_t 1.0
zeros blocks.3.attn.rel_pos_t 1.0
zeros blocks.4.attn.rel_pos_t 1.0
zeros blocks.5.attn.rel_pos_t 1.0
zeros blocks.6.attn.rel_pos_t 1.0
zeros blocks.7.attn.rel_pos_t 1.0
corr conv_proj.bias blocks.0.norm1.bias -0.805
corr conv_proj.bias blocks.0.norm2.bias -0.789
corr conv_proj.bias blocks.0.attn.project.0.bias 0.815
corr conv_proj.bias blocks.1.norm1.bias -0.665
corr blocks.0.norm1.weight blocks.0.norm2.weight 0.527
corr blocks.0.norm1.weight blocks.1.norm1.weight 0.822
corr blocks.0.norm1.bias blocks.0.norm2.bias 0.706
corr blocks.0.norm1.bias blocks.0.attn.project.0.bias -0.624
corr blocks.0.norm1.bias blocks.1.norm1.bias 0.561
corr blocks.0.norm2.weight blocks.1.norm1.weight 0.695
corr blocks.0.norm2.bias blocks.0.attn.project.0.bias -0.773
corr blocks.0.norm2.bias blocks.1.norm1.bias 0.705
corr blocks.0.attn.project.0.bias blocks.1.norm1.bias -0.573
corr blocks.0.attn.pool_q.norm_act.0.bias blocks.0.attn.pool_k.norm_act.0.bias 0.55
corr blocks.1.norm2.weight blocks.2.norm1.weight 0.528
corr blocks.1.norm2.bias blocks.2.norm1.bias 0.85
corr blocks.1.norm2.bias blocks.2.norm2.bias 0.717
corr blocks.1.norm2.bias blocks.3.norm1.bias 0.672
corr blocks.1.attn.project.0.bias blocks.2.mlp.3.bias 0.541
corr blocks.1.attn.pool_q.norm_act.0.bias blocks.1.attn.pool_k.norm_act.0.bias 0.83
corr blocks.1.attn.pool_q.norm_act.0.bias blocks.1.attn.pool_v.norm_act.0.bias -0.859
corr blocks.1.attn.pool_k.norm_act.0.bias blocks.1.attn.pool_v.norm_act.0.bias -0.83
corr blocks.1.mlp.3.bias blocks.1.project.bias 0.647
corr blocks.1.mlp.3.bias blocks.2.norm1.bias -0.589
corr blocks.1.mlp.3.bias blocks.2.norm2.bias -0.614
corr blocks.1.mlp.3.bias blocks.2.attn.project.0.bias 0.613
corr blocks.1.mlp.3.bias blocks.2.mlp.3.bias 0.81
corr blocks.1.mlp.3.bias blocks.3.norm1.bias -0.593
corr blocks.1.project.bias blocks.2.norm1.bias -0.581
corr blocks.1.project.bias blocks.2.mlp.3.bias 0.534
corr blocks.2.norm1.weight blocks.2.norm2.weight 0.749
corr blocks.2.norm1.bias blocks.2.norm2.bias 0.84
corr blocks.2.norm1.bias blocks.3.norm1.bias 0.811
corr blocks.2.norm2.bias blocks.2.attn.project.0.bias -0.518
corr blocks.2.norm2.bias blocks.2.mlp.3.bias -0.513
corr blocks.2.norm2.bias blocks.3.norm1.bias 0.913
corr blocks.2.attn.project.0.bias blocks.2.mlp.3.bias 0.592
corr blocks.2.attn.pool_q.norm_act.0.weight blocks.2.attn.pool_k.norm_act.0.weight -0.578
corr blocks.2.attn.pool_q.norm_act.0.weight blocks.2.attn.pool_v.norm_act.0.weight -0.664
corr blocks.2.attn.pool_q.norm_act.0.bias blocks.2.attn.pool_v.norm_act.0.bias -0.818
corr blocks.2.attn.pool_k.norm_act.0.weight blocks.2.attn.pool_v.norm_act.0.weight 0.61
corr blocks.3.norm2.weight blocks.4.norm1.weight 0.58
corr blocks.3.norm2.weight blocks.4.norm2.weight 0.758
corr blocks.3.norm2.weight blocks.5.norm2.weight 0.523
corr blocks.3.norm2.bias blocks.4.norm1.bias 0.578
corr blocks.3.norm2.bias blocks.4.norm2.bias 0.731
corr blocks.3.norm2.bias blocks.5.norm2.bias 0.601
corr blocks.3.norm2.bias blocks.6.norm2.bias 0.505
corr blocks.3.attn.project.0.bias blocks.4.norm1.bias -0.552
corr blocks.3.attn.project.0.bias blocks.5.norm1.bias -0.554
corr blocks.3.attn.project.0.bias blocks.6.norm1.bias -0.561
corr blocks.3.attn.project.0.bias blocks.6.mlp.3.bias 0.518
corr blocks.3.attn.project.0.bias blocks.7.mlp.3.bias 0.549
corr blocks.3.attn.project.0.bias blocks.8.norm1.bias -0.513
corr blocks.3.attn.project.0.bias blocks.8.mlp.3.bias 0.547
corr blocks.3.attn.project.0.bias blocks.9.norm1.bias -0.511
corr blocks.3.attn.project.0.bias blocks.9.mlp.3.bias 0.537
corr blocks.3.attn.project.0.bias blocks.10.mlp.3.bias 0.546
corr blocks.3.attn.project.0.bias blocks.11.mlp.3.bias 0.515
corr blocks.3.attn.project.0.bias blocks.12.mlp.3.bias 0.514
corr blocks.3.attn.project.0.bias blocks.13.norm1.bias -0.546
corr blocks.3.attn.project.0.bias blocks.14.norm1.bias -0.506
corr blocks.3.attn.pool_q.norm_act.0.weight blocks.3.attn.pool_v.norm_act.0.weight -0.595
corr blocks.3.attn.pool_q.norm_act.0.bias blocks.3.attn.pool_k.norm_act.0.bias 0.642
corr blocks.3.attn.pool_k.norm_act.0.bias blocks.3.attn.pool_v.norm_act.0.bias -0.686
corr blocks.3.mlp.3.bias blocks.3.project.bias 0.608
corr blocks.3.mlp.3.bias blocks.4.mlp.3.bias 0.865
corr blocks.3.mlp.3.bias blocks.5.mlp.3.bias 0.775
corr blocks.3.mlp.3.bias blocks.6.mlp.3.bias 0.772
corr blocks.3.mlp.3.bias blocks.7.mlp.3.bias 0.731
corr blocks.3.mlp.3.bias blocks.8.mlp.3.bias 0.676
corr blocks.3.mlp.3.bias blocks.9.mlp.3.bias 0.637
corr blocks.3.mlp.3.bias blocks.10.mlp.3.bias 0.589
corr blocks.3.mlp.3.bias blocks.11.mlp.3.bias 0.57
corr blocks.3.mlp.3.bias blocks.12.mlp.3.bias 0.585
corr blocks.3.mlp.3.bias blocks.13.norm1.bias -0.578
corr blocks.3.mlp.3.bias blocks.14.norm1.bias -0.545
corr blocks.3.project.bias blocks.4.norm1.bias -0.549
corr blocks.3.project.bias blocks.4.mlp.3.bias 0.528
corr blocks.3.project.bias blocks.5.norm1.bias -0.604
corr blocks.3.project.bias blocks.6.norm1.bias -0.6
corr blocks.3.project.bias blocks.6.mlp.3.bias 0.515
corr blocks.3.project.bias blocks.7.norm1.bias -0.552
corr blocks.3.project.bias blocks.7.mlp.3.bias 0.505
corr blocks.3.project.bias blocks.8.norm1.bias -0.579
corr blocks.3.project.bias blocks.9.norm1.bias -0.579
corr blocks.3.project.bias blocks.11.norm1.bias -0.537
corr blocks.3.project.bias blocks.13.norm1.bias -0.552
corr blocks.3.project.bias blocks.14.norm1.bias -0.559
corr blocks.4.norm1.weight blocks.4.norm2.weight 0.574
corr blocks.4.norm1.weight blocks.5.norm1.weight 0.817
corr blocks.4.norm1.weight blocks.6.norm1.weight 0.753
corr blocks.4.norm1.weight blocks.7.norm1.weight 0.623
corr blocks.4.norm1.weight blocks.8.norm1.weight 0.581
corr blocks.4.norm1.weight blocks.9.norm1.weight 0.518
corr blocks.4.norm1.weight blocks.10.norm1.weight 0.516
corr blocks.4.norm1.bias blocks.5.norm1.bias 0.87
corr blocks.4.norm1.bias blocks.6.norm1.bias 0.787
corr blocks.4.norm1.bias blocks.7.norm1.bias 0.669
corr blocks.4.norm1.bias blocks.8.norm1.bias 0.624
corr blocks.4.norm1.bias blocks.9.norm1.bias 0.548
corr blocks.4.norm2.weight blocks.5.norm2.weight 0.839
corr blocks.4.norm2.weight blocks.6.norm2.weight 0.735
corr blocks.4.norm2.weight blocks.7.norm2.weight 0.59
corr blocks.4.norm2.bias blocks.5.norm2.bias 0.882
corr blocks.4.norm2.bias blocks.6.norm2.bias 0.79
corr blocks.4.norm2.bias blocks.7.norm2.bias 0.702
corr blocks.4.norm2.bias blocks.8.norm2.bias 0.605
corr blocks.4.norm2.bias blocks.9.norm2.bias 0.533
corr blocks.4.norm2.bias blocks.10.norm2.bias 0.54
corr blocks.4.norm2.bias blocks.11.norm2.bias 0.504
corr blocks.4.norm2.bias blocks.13.mlp.3.bias -0.515
corr blocks.4.attn.project.0.bias blocks.5.attn.project.0.bias 0.738
corr blocks.4.attn.pool_q.norm_act.0.weight blocks.4.attn.pool_v.norm_act.0.weight -0.523
corr blocks.4.attn.pool_q.norm_act.0.bias blocks.4.attn.pool_k.norm_act.0.bias 0.835
corr blocks.4.attn.pool_q.norm_act.0.bias blocks.4.attn.pool_v.norm_act.0.bias -0.894
corr blocks.4.attn.pool_k.norm_act.0.bias blocks.4.attn.pool_v.norm_act.0.bias -0.781
corr blocks.4.mlp.3.bias blocks.5.mlp.3.bias 0.911
corr blocks.4.mlp.3.bias blocks.6.mlp.3.bias 0.88
corr blocks.4.mlp.3.bias blocks.7.mlp.3.bias 0.836
corr blocks.4.mlp.3.bias blocks.8.mlp.3.bias 0.772
corr blocks.4.mlp.3.bias blocks.9.mlp.3.bias 0.737
corr blocks.4.mlp.3.bias blocks.10.mlp.3.bias 0.68
corr blocks.4.mlp.3.bias blocks.11.mlp.3.bias 0.671
corr blocks.4.mlp.3.bias blocks.12.mlp.3.bias 0.68
corr blocks.4.mlp.3.bias blocks.13.norm1.bias -0.533
corr blocks.5.norm1.weight blocks.6.norm1.weight 0.855
corr blocks.5.norm1.weight blocks.7.norm1.weight 0.775
corr blocks.5.norm1.weight blocks.8.norm1.weight 0.753
corr blocks.5.norm1.weight blocks.9.norm1.weight 0.659
corr blocks.5.norm1.weight blocks.10.norm1.weight 0.626
corr blocks.5.norm1.weight blocks.11.norm1.weight 0.557
corr blocks.5.norm1.bias blocks.6.norm1.bias 0.93
corr blocks.5.norm1.bias blocks.7.norm1.bias 0.837
corr blocks.5.norm1.bias blocks.8.norm1.bias 0.769
corr blocks.5.norm1.bias blocks.9.norm1.bias 0.665
corr blocks.5.norm1.bias blocks.10.norm1.bias 0.54
corr blocks.5.norm1.bias blocks.11.norm1.bias 0.526
corr blocks.5.norm2.weight blocks.6.norm2.weight 0.915
corr blocks.5.norm2.weight blocks.7.norm2.weight 0.805
corr blocks.5.norm2.weight blocks.8.norm2.weight 0.695
corr blocks.5.norm2.weight blocks.9.norm2.weight 0.612
corr blocks.5.norm2.weight blocks.10.norm2.weight 0.553
corr blocks.5.norm2.weight blocks.11.norm2.weight 0.501
corr blocks.5.norm2.bias blocks.6.norm2.bias 0.917
corr blocks.5.norm2.bias blocks.7.norm2.bias 0.838
corr blocks.5.norm2.bias blocks.8.norm2.bias 0.743
corr blocks.5.norm2.bias blocks.9.norm2.bias 0.662
corr blocks.5.norm2.bias blocks.10.norm2.bias 0.653
corr blocks.5.norm2.bias blocks.11.norm2.bias 0.613
corr blocks.5.norm2.bias blocks.12.norm2.bias 0.557
corr blocks.5.norm2.bias blocks.13.norm2.bias 0.52
corr blocks.5.norm2.bias blocks.13.mlp.3.bias -0.553
corr blocks.5.attn.project.0.bias blocks.6.attn.project.0.bias 0.709
corr blocks.5.attn.project.0.bias blocks.7.attn.project.0.bias 0.626
corr blocks.5.attn.project.0.bias blocks.8.attn.project.0.bias 0.51
corr blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_k.norm_act.0.bias 0.81
corr blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_v.norm_act.0.bias -0.928
corr blocks.5.attn.pool_k.norm_act.0.bias blocks.5.attn.pool_v.norm_act.0.bias -0.795
corr blocks.5.mlp.3.bias blocks.6.mlp.3.bias 0.924
corr blocks.5.mlp.3.bias blocks.7.mlp.3.bias 0.873
corr blocks.5.mlp.3.bias blocks.8.mlp.3.bias 0.801
corr blocks.5.mlp.3.bias blocks.9.mlp.3.bias 0.747
corr blocks.5.mlp.3.bias blocks.10.mlp.3.bias 0.694
corr blocks.5.mlp.3.bias blocks.11.mlp.3.bias 0.683
corr blocks.5.mlp.3.bias blocks.12.mlp.3.bias 0.699
corr blocks.5.mlp.3.bias blocks.13.norm1.bias -0.526
corr blocks.6.norm1.weight blocks.7.norm1.weight 0.9
corr blocks.6.norm1.weight blocks.8.norm1.weight 0.859
corr blocks.6.norm1.weight blocks.9.norm1.weight 0.794
corr blocks.6.norm1.weight blocks.10.norm1.weight 0.738
corr blocks.6.norm1.weight blocks.11.norm1.weight 0.694
corr blocks.6.norm1.weight blocks.12.norm1.weight 0.532
corr blocks.6.norm1.weight blocks.13.norm1.weight 0.543
corr blocks.6.norm1.bias blocks.7.norm1.bias 0.912
corr blocks.6.norm1.bias blocks.8.norm1.bias 0.832
corr blocks.6.norm1.bias blocks.9.norm1.bias 0.73
corr blocks.6.norm1.bias blocks.10.norm1.bias 0.596
corr blocks.6.norm1.bias blocks.11.norm1.bias 0.582
corr blocks.6.norm1.bias blocks.13.norm1.bias 0.534
corr blocks.6.norm1.bias blocks.14.norm1.bias 0.518
corr blocks.6.norm2.weight blocks.7.norm2.weight 0.892
corr blocks.6.norm2.weight blocks.8.norm2.weight 0.807
corr blocks.6.norm2.weight blocks.9.norm2.weight 0.707
corr blocks.6.norm2.weight blocks.10.norm2.weight 0.645
corr blocks.6.norm2.weight blocks.11.norm2.weight 0.578
corr blocks.6.norm2.weight blocks.12.norm2.weight 0.543
corr blocks.6.norm2.weight blocks.13.norm2.weight 0.503
corr blocks.6.norm2.bias blocks.7.norm2.bias 0.92
corr blocks.6.norm2.bias blocks.8.norm2.bias 0.852
corr blocks.6.norm2.bias blocks.9.norm2.bias 0.743
corr blocks.6.norm2.bias blocks.10.norm2.bias 0.737
corr blocks.6.norm2.bias blocks.11.norm2.bias 0.685
corr blocks.6.norm2.bias blocks.12.norm2.bias 0.633
corr blocks.6.norm2.bias blocks.13.norm2.bias 0.597
corr blocks.6.norm2.bias blocks.13.mlp.3.bias -0.525
corr blocks.6.attn.project.0.bias blocks.7.attn.project.0.bias 0.769
corr blocks.6.attn.project.0.bias blocks.8.attn.project.0.bias 0.572
corr blocks.6.attn.pool_q.norm_act.0.bias blocks.6.attn.pool_k.norm_act.0.bias 0.781
corr blocks.6.attn.pool_q.norm_act.0.bias blocks.6.attn.pool_v.norm_act.0.bias -0.888
corr blocks.6.attn.pool_k.norm_act.0.bias blocks.6.attn.pool_v.norm_act.0.bias -0.725
corr blocks.6.mlp.3.bias blocks.7.mlp.3.bias 0.941
corr blocks.6.mlp.3.bias blocks.8.mlp.3.bias 0.884
corr blocks.6.mlp.3.bias blocks.9.mlp.3.bias 0.835
corr blocks.6.mlp.3.bias blocks.10.mlp.3.bias 0.77
corr blocks.6.mlp.3.bias blocks.11.mlp.3.bias 0.762
corr blocks.6.mlp.3.bias blocks.12.mlp.3.bias 0.776
corr blocks.6.mlp.3.bias blocks.13.norm1.bias -0.601
corr blocks.6.mlp.3.bias blocks.14.norm1.bias -0.549
corr blocks.7.norm1.weight blocks.8.norm1.weight 0.939
corr blocks.7.norm1.weight blocks.9.norm1.weight 0.862
corr blocks.7.norm1.weight blocks.10.norm1.weight 0.791
corr blocks.7.norm1.weight blocks.11.norm1.weight 0.728
corr blocks.7.norm1.weight blocks.12.norm1.weight 0.516
corr blocks.7.norm1.weight blocks.13.norm1.weight 0.55
corr blocks.7.norm1.bias blocks.8.norm1.bias 0.921
corr blocks.7.norm1.bias blocks.9.norm1.bias 0.823
corr blocks.7.norm1.bias blocks.10.norm1.bias 0.717
corr blocks.7.norm1.bias blocks.11.norm1.bias 0.682
corr blocks.7.norm1.bias blocks.12.norm1.bias 0.585
corr blocks.7.norm1.bias blocks.13.norm1.bias 0.593
corr blocks.7.norm1.bias blocks.14.norm1.bias 0.574
corr blocks.7.norm2.weight blocks.8.norm2.weight 0.909
corr blocks.7.norm2.weight blocks.9.norm2.weight 0.838
corr blocks.7.norm2.weight blocks.10.norm2.weight 0.784
corr blocks.7.norm2.weight blocks.11.norm2.weight 0.717
corr blocks.7.norm2.weight blocks.12.norm2.weight 0.656
corr blocks.7.norm2.weight blocks.13.norm2.weight 0.578
corr blocks.7.norm2.bias blocks.8.norm2.bias 0.938
corr blocks.7.norm2.bias blocks.9.norm2.bias 0.848
corr blocks.7.norm2.bias blocks.10.norm2.bias 0.83
corr blocks.7.norm2.bias blocks.11.norm2.bias 0.766
corr blocks.7.norm2.bias blocks.12.norm2.bias 0.695
corr blocks.7.norm2.bias blocks.13.norm2.bias 0.667
corr blocks.7.norm2.bias blocks.13.mlp.3.bias -0.58
corr blocks.7.attn.project.0.bias blocks.8.attn.project.0.bias 0.726
corr blocks.7.attn.project.0.bias blocks.9.attn.project.0.bias 0.616
corr blocks.7.attn.project.0.bias blocks.10.attn.project.0.bias 0.559
corr blocks.7.attn.pool_q.norm_act.0.weight blocks.7.attn.pool_k.norm_act.0.weight -0.643
corr blocks.7.attn.pool_q.norm_act.0.bias blocks.7.attn.pool_k.norm_act.0.bias -0.559
corr blocks.7.attn.pool_q.norm_act.0.bias blocks.7.attn.pool_v.norm_act.0.bias -0.594
corr blocks.7.mlp.3.bias blocks.8.mlp.3.bias 0.937
corr blocks.7.mlp.3.bias blocks.9.mlp.3.bias 0.896
corr blocks.7.mlp.3.bias blocks.10.mlp.3.bias 0.825
corr blocks.7.mlp.3.bias blocks.11.attn.project.0.bias 0.501
corr blocks.7.mlp.3.bias blocks.11.mlp.3.bias 0.814
corr blocks.7.mlp.3.bias blocks.12.mlp.3.bias 0.829
corr blocks.7.mlp.3.bias blocks.13.norm1.bias -0.635
corr blocks.7.mlp.3.bias blocks.14.norm1.bias -0.58
corr blocks.8.norm1.weight blocks.9.norm1.weight 0.906
corr blocks.8.norm1.weight blocks.10.norm1.weight 0.835
corr blocks.8.norm1.weight blocks.11.norm1.weight 0.783
corr blocks.8.norm1.weight blocks.12.norm1.weight 0.574
corr blocks.8.norm1.weight blocks.13.norm1.weight 0.584
corr blocks.8.norm1.bias blocks.9.norm1.bias 0.934
corr blocks.8.norm1.bias blocks.10.norm1.bias 0.857
corr blocks.8.norm1.bias blocks.11.norm1.bias 0.824
corr blocks.8.norm1.bias blocks.12.norm1.bias 0.737
corr blocks.8.norm1.bias blocks.13.norm1.bias 0.72
corr blocks.8.norm1.bias blocks.14.norm1.bias 0.709
corr blocks.8.norm2.weight blocks.9.norm2.weight 0.919
corr blocks.8.norm2.weight blocks.10.norm2.weight 0.879
corr blocks.8.norm2.weight blocks.11.norm2.weight 0.809
corr blocks.8.norm2.weight blocks.12.norm2.weight 0.737
corr blocks.8.norm2.weight blocks.13.norm2.weight 0.643
corr blocks.8.norm2.bias blocks.9.norm2.bias 0.888
corr blocks.8.norm2.bias blocks.10.norm2.bias 0.885
corr blocks.8.norm2.bias blocks.11.norm2.bias 0.802
corr blocks.8.norm2.bias blocks.12.norm2.bias 0.739
corr blocks.8.norm2.bias blocks.13.norm2.bias 0.705
corr blocks.8.norm2.bias blocks.13.mlp.3.bias -0.557
corr blocks.8.attn.project.0.bias blocks.9.attn.project.0.bias 0.829
corr blocks.8.attn.project.0.bias blocks.10.attn.project.0.bias 0.78
corr blocks.8.attn.project.0.bias blocks.11.attn.project.0.bias 0.602
corr blocks.8.attn.pool_q.norm_act.0.bias blocks.8.attn.pool_v.norm_act.0.bias -0.816
corr blocks.8.mlp.3.bias blocks.9.mlp.3.bias 0.937
corr blocks.8.mlp.3.bias blocks.10.mlp.3.bias 0.883
corr blocks.8.mlp.3.bias blocks.11.mlp.3.bias 0.859
corr blocks.8.mlp.3.bias blocks.12.mlp.3.bias 0.861
corr blocks.8.mlp.3.bias blocks.13.norm1.bias -0.618
corr blocks.8.mlp.3.bias blocks.14.norm1.bias -0.562
corr blocks.9.norm1.weight blocks.10.norm1.weight 0.898
corr blocks.9.norm1.weight blocks.11.norm1.weight 0.865
corr blocks.9.norm1.weight blocks.12.norm1.weight 0.706
corr blocks.9.norm1.weight blocks.13.norm1.weight 0.712
corr blocks.9.norm1.weight blocks.14.norm1.weight 0.544
corr blocks.9.norm1.bias blocks.10.norm1.bias 0.924
corr blocks.9.norm1.bias blocks.11.norm1.bias 0.93
corr blocks.9.norm1.bias blocks.12.norm1.bias 0.861
corr blocks.9.norm1.bias blocks.13.norm1.bias 0.818
corr blocks.9.norm1.bias blocks.14.norm1.bias 0.806
corr blocks.9.norm2.weight blocks.10.norm2.weight 0.945
corr blocks.9.norm2.weight blocks.11.norm2.weight 0.882
corr blocks.9.norm2.weight blocks.12.norm2.weight 0.804
corr blocks.9.norm2.weight blocks.13.norm2.weight 0.71
corr blocks.9.norm2.bias blocks.10.norm2.bias 0.91
corr blocks.9.norm2.bias blocks.11.norm2.bias 0.82
corr blocks.9.norm2.bias blocks.12.norm2.bias 0.749
corr blocks.9.norm2.bias blocks.13.norm2.bias 0.677
corr blocks.9.norm2.bias blocks.13.mlp.3.bias -0.531
corr blocks.9.attn.project.0.bias blocks.10.attn.project.0.bias 0.806
corr blocks.9.attn.project.0.bias blocks.11.attn.project.0.bias 0.648
corr blocks.9.attn.pool_q.norm_act.0.bias blocks.9.attn.pool_k.norm_act.0.bias 0.669
corr blocks.9.attn.pool_q.norm_act.0.bias blocks.9.attn.pool_v.norm_act.0.bias -0.728
corr blocks.9.attn.pool_k.norm_act.0.bias blocks.9.attn.pool_v.norm_act.0.bias -0.534
corr blocks.9.mlp.3.bias blocks.10.mlp.3.bias 0.921
corr blocks.9.mlp.3.bias blocks.11.mlp.3.bias 0.893
corr blocks.9.mlp.3.bias blocks.12.mlp.3.bias 0.872
corr blocks.9.mlp.3.bias blocks.13.norm1.bias -0.629
corr blocks.9.mlp.3.bias blocks.13.mlp.3.bias 0.513
corr blocks.9.mlp.3.bias blocks.14.norm1.bias -0.567
corr blocks.10.norm1.weight blocks.11.norm1.weight 0.88
corr blocks.10.norm1.weight blocks.12.norm1.weight 0.789
corr blocks.10.norm1.weight blocks.13.norm1.weight 0.786
corr blocks.10.norm1.weight blocks.14.norm1.weight 0.625
corr blocks.10.norm1.bias blocks.11.norm1.bias 0.922
corr blocks.10.norm1.bias blocks.12.norm1.bias 0.905
corr blocks.10.norm1.bias blocks.13.norm1.bias 0.79
corr blocks.10.norm1.bias blocks.14.norm1.bias 0.794
corr blocks.10.norm2.weight blocks.11.norm2.weight 0.926
corr blocks.10.norm2.weight blocks.12.norm2.weight 0.865
corr blocks.10.norm2.weight blocks.13.norm2.weight 0.774
corr blocks.10.norm2.bias blocks.11.norm2.bias 0.912
corr blocks.10.norm2.bias blocks.12.norm2.bias 0.842
corr blocks.10.norm2.bias blocks.13.norm2.bias 0.781
corr blocks.10.norm2.bias blocks.13.mlp.3.bias -0.611
corr blocks.10.attn.project.0.bias blocks.11.attn.project.0.bias 0.702
corr blocks.10.attn.pool_q.norm_act.0.bias blocks.10.attn.pool_k.norm_act.0.bias 0.511
corr blocks.10.attn.pool_q.norm_act.0.bias blocks.10.attn.pool_v.norm_act.0.bias -0.584
corr blocks.10.mlp.3.bias blocks.11.attn.project.0.bias 0.518
corr blocks.10.mlp.3.bias blocks.11.mlp.3.bias 0.957
corr blocks.10.mlp.3.bias blocks.12.attn.project.0.bias 0.537
corr blocks.10.mlp.3.bias blocks.12.mlp.3.bias 0.932
corr blocks.10.mlp.3.bias blocks.13.norm1.bias -0.684
corr blocks.10.mlp.3.bias blocks.13.mlp.3.bias 0.617
corr blocks.10.mlp.3.bias blocks.14.norm1.bias -0.608
corr blocks.11.norm1.weight blocks.12.norm1.weight 0.836
corr blocks.11.norm1.weight blocks.13.norm1.weight 0.826
corr blocks.11.norm1.weight blocks.14.norm1.weight 0.674
corr blocks.11.norm1.bias blocks.11.attn.project.0.bias -0.515
corr blocks.11.norm1.bias blocks.12.norm1.bias 0.96
corr blocks.11.norm1.bias blocks.13.norm1.bias 0.922
corr blocks.11.norm1.bias blocks.14.norm1.bias 0.912
corr blocks.11.norm2.weight blocks.12.norm2.weight 0.926
corr blocks.11.norm2.weight blocks.13.norm2.weigh
[output cut at 20000 characters]
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def used(R): return R[np.linalg.norm(R,axis=1)>1e-3]
blocks=list(range(8,15))
for b in blocks:
    p=f'blocks.{b}.attn.'
    st=W[p+'rel_pos_t'].sum(0); sh=used(W[p+'rel_pos_h']).sum(0); sw=used(W[p+'rel_pos_w']).sum(0)
    A=np.stack([sh,sw],1); c=np.linalg.lstsq(A,st,rcond=None)[0]
    print(b,'|st| %.2f |sh| %.2f |sw| %.2f corr(st,sh+sw) %.2f coef'%(np.linalg.norm(st),np.linalg.norm(sh),np.linalg.norm(sw),np.corrcoef(st,sh+sw)[0,1]),c)
# pooled CV for st ~ a*(sh) + b*(sw)
X={b:np.stack([used(W[f'blocks.{b}.attn.rel_pos_h']).sum(0),used(W[f'blocks.{b}.attn.rel_pos_w']).sum(0)],1) for b in blocks}
Y={b:W[f'blocks.{b}.attn.rel_pos_t'].sum(0) for b in blocks}
err=base=0
for hold in blocks:
    tr=[b for b in blocks if b!=hold]
    c=np.linalg.lstsq(np.vstack([X[b] for b in tr]),np.concatenate([Y[b] for b in tr]),rcond=None)[0]
    err+=np.sum((Y[hold]-X[hold]@c)**2); base+=np.sum(Y[hold]**2)
print('CV R2 on row-sum',1-err/base)
c=np.linalg.lstsq(np.vstack([X[b] for b in blocks]),np.concatenate([Y[b] for b in blocks]),rcond=None)[0]; print('coef',c)
# fraction of rel_pos_t energy in the mean row
for b in blocks:
    R=W[f'blocks.{b}.attn.rel_pos_t']; print(b,'mean-energy frac %.3f'%(15*np.sum(R.mean(0)**2)/np.sum(R**2)))
```

<details><summary>Sandbox output of code run 18 (739 characters)</summary>

```
8 |st| 4.96 |sh| 13.29 |sw| 8.50 corr(st,sh+sw) 0.28 coef [0.036 0.093]
9 |st| 5.28 |sh| 8.18 |sw| 7.69 corr(st,sh+sw) 0.34 coef [0.027 0.248]
10 |st| 5.23 |sh| 12.92 |sw| 11.75 corr(st,sh+sw) 0.47 coef [-0.004  0.24 ]
11 |st| 3.90 |sh| 4.70 |sw| 7.02 corr(st,sh+sw) 0.62 coef [0.468 0.104]
12 |st| 3.01 |sh| 4.40 |sw| 4.20 corr(st,sh+sw) 0.23 coef [-0.238  0.409]
13 |st| 1.78 |sh| 4.51 |sw| 5.11 corr(st,sh+sw) 0.05 coef [0.031 0.01 ]
14 |st| 1.91 |sh| 5.89 |sw| 6.51 corr(st,sh+sw) -0.01 coef [ 0.017 -0.021]
CV R2 on row-sum 0.10375464
coef [0.032 0.161]
8 mean-energy frac 0.109
9 mean-energy frac 0.104
10 mean-energy frac 0.132
11 mean-energy frac 0.099
12 mean-energy frac 0.051
13 mean-energy frac 0.020
14 mean-energy frac 0.020
```

</details>

### Turn 19 · model

```python
import numpy as np
def repair_weights(W):
    out=dict(W)
    def used(R): return R[np.linalg.norm(R,axis=1)>1e-3]
    def mean_feat(b):
        return used(W[f'blocks.{b}.attn.rel_pos_h']).mean(0), used(W[f'blocks.{b}.attn.rel_pos_w']).mean(0)
    ref=[b for b in range(16) if np.abs(W[f'blocks.{b}.attn.rel_pos_t']).max()>1e-3]
    X=np.vstack([np.stack(mean_feat(b),1) for b in ref]); Y=np.concatenate([W[f'blocks.{b}.attn.rel_pos_t'].mean(0) for b in ref])
    c=np.linalg.lstsq(X,Y,rcond=None)[0]
    for b in range(16):
        k=f'blocks.{b}.attn.rel_pos_t'
        if np.all(W[k]==0):
            mh,mw=mean_feat(b); m=c[0]*mh+c[1]*mw
            out[k]=np.tile(m,(W[k].shape[0],1)).astype(W[k].dtype)
    return out,c
R,c=repair_weights(W); print('coef',c)
for k in W:
    if not np.array_equal(R[k],W[k]): print('changed',k,R[k].shape,'norm %.3f'%np.linalg.norm(R[k]),'row norm %.3f'%np.linalg.norm(R[k][0]))
for b in range(8,15): print(b,'true mean row norm %.3f'%np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_t'].mean(0)))
```

<details><summary>Sandbox output of code run 19 (759 characters)</summary>

```
coef [0.05477736 0.27986538]
changed blocks.0.attn.rel_pos_t (15, 96) norm 0.080 row norm 0.021
changed blocks.1.attn.rel_pos_t (15, 96) norm 0.215 row norm 0.056
changed blocks.2.attn.rel_pos_t (15, 96) norm 0.202 row norm 0.052
changed blocks.3.attn.rel_pos_t (15, 96) norm 0.810 row norm 0.209
changed blocks.4.attn.rel_pos_t (15, 96) norm 0.381 row norm 0.098
changed blocks.5.attn.rel_pos_t (15, 96) norm 0.644 row norm 0.166
changed blocks.6.attn.rel_pos_t (15, 96) norm 0.446 row norm 0.115
changed blocks.7.attn.rel_pos_t (15, 96) norm 0.564 row norm 0.146
8 true mean row norm 0.331
9 true mean row norm 0.352
10 true mean row norm 0.349
11 true mean row norm 0.260
12 true mean row norm 0.201
13 true mean row norm 0.118
14 true mean row norm 0.127
```

</details>

### Turn 20 · model

## Diagnosis

The bug is in **`blocks.0`–`blocks.7.attn.rel_pos_t`**: all eight temporal relative-position tables are exactly zero (15×96 each).

**Why this is the bug**
- **Trained tables are never exactly zero.** In blocks 8–14, `rel_pos_t` has std ≈ 0.1 with a clear structure: a peak at Δt = 0, i.e. a preference for attending to the same frame. Blocks 0–7 use their temporal tables in the same way, so they should look similar.
- **Unused parameters are not exactly zero either.** Parameters that get no gradient in this checkpoint decayed to noise of about 1e-5 per element, not to 0. Examples are the unused rows of every `rel_pos_h`/`rel_pos_w`, the block-15 relative-position tables, and block-15 `pool_q`. This holds equally in blocks 0–7, so those blocks went through the same training. Exact zeros could only come from the edit.
- **It matches the symptom.** Removing the temporal position bias from the first half of the network removes the attention's sense of frame-to-frame distance. Ejection fraction depends on cardiac motion, so it is the task that suffers.

**Nothing else looked wrong.** I checked:
- every pooling kernel's layout;
- consistency between MLP rows/columns and biases, and between norm weights and the matrices that read from them;
- the q/k/v splits;
- exact zeros, duplicate rows and suspicious cross-tensor copies across the whole model.

The block-0 k/v kernel corner preference and the dead units in block 2's MLP both look like ordinary training outcomes.

## Why the repair is minimal

The zeroed values cannot be recovered exactly. I tested what in the rest of `W` could predict `rel_pos_t`, using leave-one-block-out least squares on blocks 8–14:
- Tables in different blocks are uncorrelated with each other (|r| < 0.15).
- The tables are not aligned with q/k norm biases or with propagated estimates of the mean query.
- Same-block `rel_pos_h`/`rel_pos_w` give only weak alignment, and predicting whole tables from them reaches R² ≈ 0.00–0.03.

The one weakly predictable part is the mean row, which holds about 10% of the energy. It can be predicted from the same block's mean `rel_pos_h`/`rel_pos_w` rows with R² ≈ 0.10.

The direction-dependent part (the Δt locality pattern) has no recoverable direction. Its best estimate is zero. Filling it with random values at the right scale would add attention-logit errors as large as the missing signal, which would make things worse.

So the repair sets each zeroed table to that least-squares-predicted mean row and leaves the rest of the table at zero. No other tensor is changed. I tested this in a run: only these eight tensors change, and their row norms (about 0.02–0.21) are at or below the true mean-row norms in blocks 8–14 (0.12–0.35).

```repair
import numpy as np

def repair_weights(W):
    out = dict(W)

    def used(R):
        # drop never-used (decayed ~1e-5) rows
        return R[np.linalg.norm(R, axis=1) > 1e-3]

    def mean_feat(b):
        return (used(W[f'blocks.{b}.attn.rel_pos_h']).mean(0),
                used(W[f'blocks.{b}.attn.rel_pos_w']).mean(0))

    # reference blocks with intact temporal tables
    ref = [b for b in range(16)
           if np.abs(W[f'blocks.{b}.attn.rel_pos_t']).max() > 1e-3]
    X = np.vstack([np.stack(mean_feat(b), 1) for b in ref])
    Y = np.concatenate([W[f'blocks.{b}.attn.rel_pos_t'].mean(0) for b in ref])
    c = np.linalg.lstsq(X, Y, rcond=None)[0]

    for b in range(16):
        k = f'blocks.{b}.attn.rel_pos_t'
        if np.all(W[k] == 0):
            mh, mw = mean_feat(b)
            m = c[0] * mh + c[1] * mw
            est = np.tile(m, (W[k].shape[0], 1)).astype(W[k].dtype)
            if not np.all(np.isfinite(est)):
                est = W[k].copy()
            out[k] = est
    return out
```

## Final answer

## Diagnosis

The bug is in **`blocks.0`–`blocks.7.attn.rel_pos_t`**: all eight temporal relative-position tables are exactly zero (15×96 each).

**Why this is the bug**
- **Trained tables are never exactly zero.** In blocks 8–14, `rel_pos_t` has std ≈ 0.1 with a clear structure: a peak at Δt = 0, i.e. a preference for attending to the same frame. Blocks 0–7 use their temporal tables in the same way, so they should look similar.
- **Unused parameters are not exactly zero either.** Parameters that get no gradient in this checkpoint decayed to noise of about 1e-5 per element, not to 0. Examples are the unused rows of every `rel_pos_h`/`rel_pos_w`, the block-15 relative-position tables, and block-15 `pool_q`. This holds equally in blocks 0–7, so those blocks went through the same training. Exact zeros could only come from the edit.
- **It matches the symptom.** Removing the temporal position bias from the first half of the network removes the attention's sense of frame-to-frame distance. Ejection fraction depends on cardiac motion, so it is the task that suffers.

**Nothing else looked wrong.** I checked:
- every pooling kernel's layout;
- consistency between MLP rows/columns and biases, and between norm weights and the matrices that read from them;
- the q/k/v splits;
- exact zeros, duplicate rows and suspicious cross-tensor copies across the whole model.

The block-0 k/v kernel corner preference and the dead units in block 2's MLP both look like ordinary training outcomes.

## Why the repair is minimal

The zeroed values cannot be recovered exactly. I tested what in the rest of `W` could predict `rel_pos_t`, using leave-one-block-out least squares on blocks 8–14:
- Tables in different blocks are uncorrelated with each other (|r| < 0.15).
- The tables are not aligned with q/k norm biases or with propagated estimates of the mean query.
- Same-block `rel_pos_h`/`rel_pos_w` give only weak alignment, and predicting whole tables from them reaches R² ≈ 0.00–0.03.

The one weakly predictable part is the mean row, which holds about 10% of the energy. It can be predicted from the same block's mean `rel_pos_h`/`rel_pos_w` rows with R² ≈ 0.10.

The direction-dependent part (the Δt locality pattern) has no recoverable direction. Its best estimate is zero. Filling it with random values at the right scale would add attention-logit errors as large as the missing signal, which would make things worse.

So the repair sets each zeroed table to that least-squares-predicted mean row and leaves the rest of the table at zero. No other tensor is changed. I tested this in a run: only these eight tensors change, and their row norms (about 0.02–0.21) are at or below the true mean-row norms in blocks 8–14 (0.12–0.35).

```repair
import numpy as np

def repair_weights(W):
    out = dict(W)

    def used(R):
        # drop never-used (decayed ~1e-5) rows
        return R[np.linalg.norm(R, axis=1) > 1e-3]

    def mean_feat(b):
        return (used(W[f'blocks.{b}.attn.rel_pos_h']).mean(0),
                used(W[f'blocks.{b}.attn.rel_pos_w']).mean(0))

    # reference blocks with intact temporal tables
    ref = [b for b in range(16)
           if np.abs(W[f'blocks.{b}.attn.rel_pos_t']).max() > 1e-3]
    X = np.vstack([np.stack(mean_feat(b), 1) for b in ref])
    Y = np.concatenate([W[f'blocks.{b}.attn.rel_pos_t'].mean(0) for b in ref])
    c = np.linalg.lstsq(X, Y, rcond=None)[0]

    for b in range(16):
        k = f'blocks.{b}.attn.rel_pos_t'
        if np.all(W[k] == 0):
            mh, mw = mean_feat(b)
            m = c[0] * mh + c[1] * mw
            est = np.tile(m, (W[k].shape[0], 1)).astype(W[k].dtype)
            if not np.all(np.isfinite(est)):
                est = W[k].copy()
            out[k] = est
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = dict(W)

    def used(R):
        # drop never-used (decayed ~1e-5) rows
        return R[np.linalg.norm(R, axis=1) > 1e-3]

    def mean_feat(b):
        return (used(W[f'blocks.{b}.attn.rel_pos_h']).mean(0),
                used(W[f'blocks.{b}.attn.rel_pos_w']).mean(0))

    # reference blocks with intact temporal tables
    ref = [b for b in range(16)
           if np.abs(W[f'blocks.{b}.attn.rel_pos_t']).max() > 1e-3]
    X = np.vstack([np.stack(mean_feat(b), 1) for b in ref])
    Y = np.concatenate([W[f'blocks.{b}.attn.rel_pos_t'].mean(0) for b in ref])
    c = np.linalg.lstsq(X, Y, rcond=None)[0]

    for b in range(16):
        k = f'blocks.{b}.attn.rel_pos_t'
        if np.all(W[k] == 0):
            mh, mw = mean_feat(b)
            m = c[0] * mh + c[1] * mw
            est = np.tile(m, (W[k].shape[0], 1)).astype(W[k].dtype)
            if not np.all(np.isfinite(est)):
                est = W[k].copy()
            out[k] = est
    return out
```
