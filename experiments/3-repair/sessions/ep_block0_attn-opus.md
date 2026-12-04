# Repair · ep_block0_attn · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoPrime |
| Fault case | ep_block0_attn |
| Status | repaired |
| Code runs | 82 |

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
blocks.0.norm1.weight                    (96,)                   0.9542     0.4671  -0.0006005       2.123      10.41
blocks.0.norm1.bias                      (96,)                  0.03657     0.4308      -0.739       1.148      4.236
blocks.0.norm2.weight                    (96,)                    1.366     0.5175    0.001518       2.935      14.31
blocks.0.norm2.bias                      (96,)                 0.007531     0.3215     -0.8114      0.8817      3.151
blocks.0.attn.rel_pos_h                  (111, 96)            0.0009856    0.06297     -0.5076      0.3774      6.501
blocks.0.attn.rel_pos_w                  (111, 96)            0.0002239    0.06318     -0.6139      0.5416      6.522
blocks.0.attn.rel_pos_t                  (15, 96)            -0.0002147    0.04412     -0.2286      0.2149      1.674
blocks.0.attn.qkv.weight                 (288, 96)            0.0002518    0.08256     -0.4889      0.5326      13.73
blocks.0.attn.qkv.bias                   (288,)                0.006591     0.3877          -3       2.587      6.581
blocks.0.attn.project.0.weight           (96, 96)             5.756e-05    0.02158     -0.1037      0.1566      2.072
blocks.0.attn.project.0.bias             (96,)                 0.002285     0.1778     -0.5599      0.6629      1.743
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
blocks.1.attn.rel_pos_t                  (15, 96)              0.007964    0.09929     -0.6201      0.5759       3.78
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
blocks.2.attn.rel_pos_t                  (15, 96)              -0.00653    0.07448      -0.349      0.3586      2.837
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
blocks.3.attn.rel_pos_t                  (15, 96)            -0.0009196     0.1178     -0.7513       1.145       4.47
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
blocks.4.attn.rel_pos_t                  (15, 96)               0.01397     0.1139     -0.8683      0.8668      4.355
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
blocks.5.attn.rel_pos_t                  (15, 96)             -0.008842     0.1266      -1.025       0.822      4.815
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
blocks.6.attn.rel_pos_t                  (15, 96)             -0.007525     0.1069     -0.9205      0.8308      4.068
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
blocks.7.attn.rel_pos_t                  (15, 96)              -0.01402     0.1352      -1.066      0.8766      5.158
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

I'll start with a whole-model scan: per-tensor statistics and structural checks across all blocks.

```python
import numpy as np
names=list(W.keys())
# per-block comparisons of key tensors
for b in range(16):
    p=f'blocks.{b}.'
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    q,k,v=qkv[:d],qkv[d:2*d],qkv[2*d:]
    bq=W[p+'attn.qkv.bias']
    pr=W[p+'attn.project.0.weight']
    print(b, 'q/k/v norm %.2f %.2f %.2f'%(np.linalg.norm(q),np.linalg.norm(k),np.linalg.norm(v)),
          'bias q/k/v std %.3f %.3f %.3f'%(bq[:d].std(),bq[d:2*d].std(),bq[2*d:].std()),
          'proj', pr.shape, 'diag mean %.3f'%np.diag(pr).mean() if pr.shape[0]==pr.shape[1] else '')
```

<details><summary>Sandbox output of code run 1 (1,546 characters)</summary>

```
0 q/k/v norm 7.98 7.44 8.33 bias q/k/v std 0.250 0.583 0.217 proj (96, 96) diag mean 0.003
1 q/k/v norm 11.04 10.45 12.06 bias q/k/v std 0.675 0.502 0.326 proj (192, 192) diag mean -0.014
2 q/k/v norm 15.27 15.13 15.34 bias q/k/v std 0.796 0.488 0.270 proj (192, 192) diag mean -0.001
3 q/k/v norm 22.53 20.74 21.76 bias q/k/v std 0.644 0.417 0.261 proj (384, 384) diag mean 0.003
4 q/k/v norm 30.39 29.37 30.29 bias q/k/v std 0.706 0.587 0.338 proj (384, 384) diag mean 0.006
5 q/k/v norm 30.26 29.23 30.43 bias q/k/v std 0.581 0.451 0.301 proj (384, 384) diag mean 0.000
6 q/k/v norm 30.76 30.14 30.63 bias q/k/v std 0.604 0.579 0.316 proj (384, 384) diag mean -0.002
7 q/k/v norm 30.79 30.43 30.86 bias q/k/v std 0.642 0.693 0.274 proj (384, 384) diag mean 0.002
8 q/k/v norm 30.96 30.48 30.74 bias q/k/v std 0.589 0.511 0.276 proj (384, 384) diag mean 0.002
9 q/k/v norm 30.89 29.80 30.78 bias q/k/v std 0.464 0.351 0.264 proj (384, 384) diag mean -0.010
10 q/k/v norm 30.76 29.96 30.56 bias q/k/v std 0.399 0.338 0.217 proj (384, 384) diag mean -0.001
11 q/k/v norm 30.61 30.05 30.81 bias q/k/v std 0.390 0.319 0.223 proj (384, 384) diag mean -0.000
12 q/k/v norm 30.66 30.44 30.53 bias q/k/v std 0.405 0.267 0.216 proj (384, 384) diag mean 0.003
13 q/k/v norm 31.36 30.48 30.70 bias q/k/v std 0.524 0.322 0.162 proj (384, 384) diag mean -0.001
14 q/k/v norm 45.13 42.58 43.56 bias q/k/v std 0.615 0.383 0.098 proj (768, 768) diag mean -0.001
15 q/k/v norm 60.81 61.08 60.51 bias q/k/v std 0.842 0.838 0.260 proj (768, 768) diag mean -0.003
```

</details>

### Turn 2 · model

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(16):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight']; m0b=W[p+'mlp.0.bias']; m3=W[p+'mlp.3.weight']
    r1=spearmanr(np.linalg.norm(m0,axis=1),np.linalg.norm(m3,axis=0))[0]
    r2=spearmanr(m0b,np.linalg.norm(m3,axis=0))[0]
    r2b=spearmanr(m0b,np.linalg.norm(m0,axis=1))[0]
    n2=W[p+'norm2.weight']; r3=spearmanr(np.abs(n2),np.linalg.norm(m0,axis=0))[0]
    n1=W[p+'norm1.weight']; qkv=W[p+'attn.qkv.weight']; r4=spearmanr(np.abs(n1),np.linalg.norm(qkv,axis=0))[0]
    print(b,'m0row~m3col %.2f  b0~m3col %.2f b0~m0row %.2f  n2~m0col %.2f n1~qkvcol %.2f'%(r1,r2,r2b,r3,r4))
```

<details><summary>Sandbox output of code run 2 (1,306 characters)</summary>

```
0 m0row~m3col 0.73  b0~m3col -0.54 b0~m0row -0.41  n2~m0col -0.15 n1~qkvcol -0.12
1 m0row~m3col 0.35  b0~m3col -0.09 b0~m0row -0.39  n2~m0col 0.02 n1~qkvcol -0.40
2 m0row~m3col 0.85  b0~m3col -0.63 b0~m0row -0.67  n2~m0col 0.14 n1~qkvcol 0.30
3 m0row~m3col 0.26  b0~m3col -0.46 b0~m0row -0.58  n2~m0col -0.20 n1~qkvcol -0.19
4 m0row~m3col 0.32  b0~m3col -0.30 b0~m0row -0.58  n2~m0col -0.04 n1~qkvcol -0.08
5 m0row~m3col 0.39  b0~m3col -0.41 b0~m0row -0.43  n2~m0col 0.19 n1~qkvcol -0.02
6 m0row~m3col 0.41  b0~m3col -0.32 b0~m0row -0.21  n2~m0col 0.21 n1~qkvcol -0.26
7 m0row~m3col 0.54  b0~m3col -0.31 b0~m0row -0.14  n2~m0col 0.20 n1~qkvcol -0.42
8 m0row~m3col 0.64  b0~m3col -0.32 b0~m0row -0.12  n2~m0col 0.03 n1~qkvcol -0.49
9 m0row~m3col 0.63  b0~m3col -0.27 b0~m0row -0.00  n2~m0col -0.06 n1~qkvcol -0.42
10 m0row~m3col 0.63  b0~m3col -0.38 b0~m0row -0.14  n2~m0col -0.31 n1~qkvcol -0.45
11 m0row~m3col 0.59  b0~m3col -0.29 b0~m0row -0.06  n2~m0col -0.30 n1~qkvcol -0.39
12 m0row~m3col 0.52  b0~m3col -0.31 b0~m0row -0.18  n2~m0col -0.29 n1~qkvcol -0.30
13 m0row~m3col 0.41  b0~m3col -0.28 b0~m0row -0.07  n2~m0col -0.22 n1~qkvcol -0.34
14 m0row~m3col 0.37  b0~m3col -0.44 b0~m0row 0.08  n2~m0col 0.68 n1~qkvcol -0.28
15 m0row~m3col 0.32  b0~m3col -0.38 b0~m0row 0.07  n2~m0col 0.78 n1~qkvcol 0.17
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b in range(16):
    for t in ['q','k','v']:
        w=W[f'blocks.{b}.attn.pool_{t}.pool.weight'][:,0]
        m=w.mean(0)
        # center tap fraction, flip asymmetries
        print(b,t,'center %.3f'%m[1,1,1],'mean abs %.3f'%np.abs(w).mean(),
              'T-asym %.3f H-asym %.3f W-asym %.3f'%(np.abs(m-m[::-1]).sum(),np.abs(m-m[:,::-1]).sum(),np.abs(m-m[:,:,::-1]).sum()),
              'mean-kernel t-slices', m.sum((1,2)))
```

<details><summary>Sandbox output of code run 3 (5,513 characters)</summary>

```
0 q center 0.011 mean abs 0.046 T-asym 0.090 H-asym 0.116 W-asym 0.071 mean-kernel t-slices [-0.015 -0.014  0.01 ]
0 k center -0.010 mean abs 0.053 T-asym 0.160 H-asym 0.182 W-asym 0.161 mean-kernel t-slices [-0.033 -0.06  -0.027]
0 v center 0.002 mean abs 0.056 T-asym 0.238 H-asym 0.113 W-asym 0.088 mean-kernel t-slices [ 0.1    0.02  -0.019]
1 q center 0.009 mean abs 0.054 T-asym 0.073 H-asym 0.126 W-asym 0.060 mean-kernel t-slices [-0.011  0.041 -0.014]
1 k center -0.007 mean abs 0.056 T-asym 0.073 H-asym 0.157 W-asym 0.094 mean-kernel t-slices [-0.01  -0.054 -0.041]
1 v center 0.000 mean abs 0.061 T-asym 0.186 H-asym 0.123 W-asym 0.102 mean-kernel t-slices [-0.058 -0.026  0.035]
2 q center -0.002 mean abs 0.048 T-asym 0.020 H-asym 0.104 W-asym 0.054 mean-kernel t-slices [0.009 0.023 0.014]
2 k center 0.012 mean abs 0.063 T-asym 0.058 H-asym 0.113 W-asym 0.085 mean-kernel t-slices [0.012 0.051 0.027]
2 v center -0.007 mean abs 0.056 T-asym 0.042 H-asym 0.024 W-asym 0.105 mean-kernel t-slices [ 0.001 -0.074  0.022]
3 q center -0.005 mean abs 0.054 T-asym 0.192 H-asym 0.079 W-asym 0.055 mean-kernel t-slices [-0.063  0.028  0.033]
3 k center 0.009 mean abs 0.046 T-asym 0.110 H-asym 0.060 W-asym 0.119 mean-kernel t-slices [-0.001  0.058  0.054]
3 v center -0.001 mean abs 0.046 T-asym 0.038 H-asym 0.238 W-asym 0.105 mean-kernel t-slices [0.004 0.005 0.014]
4 q center -0.002 mean abs 0.040 T-asym 0.031 H-asym 0.121 W-asym 0.074 mean-kernel t-slices [0.014 0.025 0.021]
4 k center 0.025 mean abs 0.050 T-asym 0.037 H-asym 0.075 W-asym 0.069 mean-kernel t-slices [0.001 0.089 0.018]
4 v center 0.008 mean abs 0.049 T-asym 0.040 H-asym 0.084 W-asym 0.150 mean-kernel t-slices [-0.001 -0.003  0.004]
5 q center -0.031 mean abs 0.038 T-asym 0.028 H-asym 0.112 W-asym 0.038 mean-kernel t-slices [0.003 0.016 0.011]
5 k center -0.001 mean abs 0.042 T-asym 0.081 H-asym 0.081 W-asym 0.080 mean-kernel t-slices [ 0.016 -0.009 -0.017]
5 v center -0.004 mean abs 0.045 T-asym 0.068 H-asym 0.154 W-asym 0.151 mean-kernel t-slices [ 0.008 -0.036  0.042]
6 q center 0.018 mean abs 0.041 T-asym 0.047 H-asym 0.047 W-asym 0.086 mean-kernel t-slices [ 0.015  0.04  -0.006]
6 k center -0.018 mean abs 0.052 T-asym 0.057 H-asym 0.129 W-asym 0.085 mean-kernel t-slices [-0.014 -0.052  0.005]
6 v center 0.016 mean abs 0.052 T-asym 0.087 H-asym 0.177 W-asym 0.038 mean-kernel t-slices [-0.045  0.09  -0.015]
7 q center 0.017 mean abs 0.039 T-asym 0.024 H-asym 0.046 W-asym 0.045 mean-kernel t-slices [0.027 0.048 0.025]
7 k center 0.016 mean abs 0.048 T-asym 0.073 H-asym 0.113 W-asym 0.130 mean-kernel t-slices [0.024 0.07  0.004]
7 v center 0.007 mean abs 0.048 T-asym 0.015 H-asym 0.129 W-asym 0.133 mean-kernel t-slices [0.012 0.026 0.008]
8 q center -0.037 mean abs 0.039 T-asym 0.021 H-asym 0.054 W-asym 0.046 mean-kernel t-slices [-0.001 -0.021  0.005]
8 k center -0.003 mean abs 0.049 T-asym 0.051 H-asym 0.065 W-asym 0.062 mean-kernel t-slices [ 0.027 -0.034  0.008]
8 v center -0.011 mean abs 0.050 T-asym 0.051 H-asym 0.329 W-asym 0.107 mean-kernel t-slices [ 0.004 -0.04   0.03 ]
9 q center -0.016 mean abs 0.041 T-asym 0.040 H-asym 0.110 W-asym 0.042 mean-kernel t-slices [ 0.    -0.017  0.006]
9 k center 0.008 mean abs 0.044 T-asym 0.050 H-asym 0.078 W-asym 0.105 mean-kernel t-slices [0.038 0.046 0.022]
9 v center 0.025 mean abs 0.048 T-asym 0.028 H-asym 0.352 W-asym 0.208 mean-kernel t-slices [0.017 0.109 0.003]
10 q center -0.021 mean abs 0.043 T-asym 0.039 H-asym 0.047 W-asym 0.054 mean-kernel t-slices [0.036 0.01  0.026]
10 k center 0.007 mean abs 0.052 T-asym 0.046 H-asym 0.193 W-asym 0.142 mean-kernel t-slices [0.041 0.028 0.036]
10 v center -0.013 mean abs 0.056 T-asym 0.192 H-asym 0.181 W-asym 0.149 mean-kernel t-slices [ 0.075 -0.058 -0.019]
11 q center 0.015 mean abs 0.046 T-asym 0.038 H-asym 0.061 W-asym 0.042 mean-kernel t-slices [-0.017  0.021 -0.005]
11 k center 0.005 mean abs 0.046 T-asym 0.097 H-asym 0.181 W-asym 0.078 mean-kernel t-slices [-0.05   0.016 -0.001]
11 v center -0.038 mean abs 0.054 T-asym 0.140 H-asym 0.123 W-asym 0.236 mean-kernel t-slices [-0.02  -0.181  0.033]
12 q center 0.018 mean abs 0.052 T-asym 0.101 H-asym 0.114 W-asym 0.095 mean-kernel t-slices [-0.04  -0.053  0.002]
12 k center -0.005 mean abs 0.052 T-asym 0.047 H-asym 0.082 W-asym 0.063 mean-kernel t-slices [-0.023 -0.006 -0.008]
12 v center -0.020 mean abs 0.055 T-asym 0.074 H-asym 0.281 W-asym 0.296 mean-kernel t-slices [ 0.017 -0.051  0.046]
13 q center 0.016 mean abs 0.054 T-asym 0.081 H-asym 0.041 W-asym 0.070 mean-kernel t-slices [-0.06   0.036 -0.071]
13 k center 0.017 mean abs 0.053 T-asym 0.064 H-asym 0.078 W-asym 0.138 mean-kernel t-slices [-0.073  0.083 -0.054]
13 v center -0.020 mean abs 0.058 T-asym 0.306 H-asym 0.225 W-asym 0.181 mean-kernel t-slices [-0.042 -0.092  0.107]
14 q center 0.040 mean abs 0.045 T-asym 0.183 H-asym 0.120 W-asym 0.203 mean-kernel t-slices [ 0.028  0.232 -0.015]
14 k center 0.013 mean abs 0.041 T-asym 0.036 H-asym 0.086 W-asym 0.046 mean-kernel t-slices [-0.029 -0.011 -0.027]
14 v center 0.026 mean abs 0.043 T-asym 0.082 H-asym 0.240 W-asym 0.041 mean-kernel t-slices [ 0.004  0.04  -0.026]
15 q center -0.000 mean abs 0.000 T-asym 0.000 H-asym 0.000 W-asym 0.000 mean-kernel t-slices [ 0. -0. -0.]
15 k center 0.031 mean abs 0.054 T-asym 0.081 H-asym 0.056 W-asym 0.069 mean-kernel t-slices [ 0.01   0.046 -0.019]
15 v center -0.062 mean abs 0.061 T-asym 0.339 H-asym 0.266 W-asym 0.287 mean-kernel t-slices [ 0.016 -0.086  0.067]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.stats import kurtosis
for n,a in W.items():
    x=a.ravel().astype(np.float64)
    z=(x==0).mean()
    uniq=len(np.unique(x))/x.size
    k=kurtosis(x)
    flags=[]
    if z>0.01: flags.append('zeros %.3f'%z)
    if uniq<0.9 and x.size>100: flags.append('uniq %.3f'%uniq)
    if a.ndim>=2:
        r=np.linalg.norm(a.reshape(a.shape[0],-1),axis=1)
        if r.min()<0.2*np.median(r) or r.max()>4*np.median(r): flags.append('rownorm min %.3g med %.3g max %.3g'%(r.min(),np.median(r),r.max()))
        c=np.linalg.norm(a.reshape(a.shape[0],-1),axis=0)
        if c.min()<0.2*np.median(c) or c.max()>4*np.median(c): flags.append('colnorm min %.3g med %.3g max %.3g'%(c.min(),np.median(c),c.max()))
    if abs(k)>15 or k<-1: flags.append('kurt %.1f'%k)
    if flags: print(n,a.shape,flags)
```

<details><summary>Sandbox output of code run 4 (8,499 characters)</summary>

```
conv_proj.weight (96, 3, 3, 7, 7) ['colnorm min 0.165 med 0.457 max 1.87']
blocks.0.attn.rel_pos_h (111, 96) ['rownorm min 8.64e-05 med 0.582 max 1.24']
blocks.0.attn.rel_pos_w (111, 96) ['rownorm min 9.54e-05 med 0.554 max 1.61']
blocks.0.attn.qkv.bias (288,) ['kurt 29.9']
blocks.0.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.225 med 0.363 max 1.85']
blocks.0.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.294 med 0.495 max 2.26']
blocks.0.mlp.0.weight (384, 96) ['rownorm min 0.0659 med 0.881 max 1.43']
blocks.0.mlp.3.weight (96, 384) ['colnorm min 0.0205 med 0.941 max 1.64']
blocks.1.attn.rel_pos_h (55, 96) ['rownorm min 0.000101 med 0.729 max 1.2']
blocks.1.attn.rel_pos_w (55, 96) ['rownorm min 9.95e-05 med 0.686 max 0.979']
blocks.1.attn.rel_pos_t (15, 96) ['colnorm min 0.132 med 0.295 max 1.42']
blocks.1.attn.project.0.bias (192,) ['kurt 18.5']
blocks.1.mlp.3.bias (192,) ['kurt 75.2']
blocks.1.project.weight (192, 96) ['colnorm min 0.177 med 1.09 max 1.19']
blocks.1.project.bias (192,) ['kurt 25.7']
blocks.2.attn.rel_pos_h (55, 96) ['rownorm min 7.61e-05 med 0.818 max 1.29']
blocks.2.attn.rel_pos_w (55, 96) ['rownorm min 8.14e-05 med 0.771 max 1.17']
blocks.2.attn.qkv.bias (576,) ['kurt 24.7']
blocks.2.attn.project.0.bias (192,) ['kurt 22.2']
blocks.2.attn.pool_q.norm_act.0.bias (96,) ['kurt 17.9']
blocks.2.attn.pool_k.norm_act.0.weight (96,) ['kurt -1.1']
blocks.2.mlp.0.weight (768, 192) ['rownorm min 0.0816 med 0.116 max 1.87']
blocks.2.mlp.3.weight (192, 768) ['rownorm min 0.981 med 1.4 max 5.66', 'colnorm min 0.0705 med 0.101 max 2.45', 'kurt 40.1']
blocks.2.mlp.3.bias (192,) ['kurt 111.2']
blocks.3.attn.rel_pos_t (15, 96) ['colnorm min 0.0553 med 0.272 max 1.47']
blocks.3.attn.project.0.bias (384,) ['kurt 29.2']
blocks.3.attn.pool_q.norm_act.0.bias (96,) ['kurt 21.2']
blocks.3.attn.pool_k.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.259 med 0.414 max 1.91']
blocks.3.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.186 med 0.409 max 1.92']
blocks.3.mlp.3.bias (384,) ['kurt 67.1']
blocks.3.project.bias (384,) ['kurt 31.7']
blocks.4.attn.rel_pos_h (27, 96) ['rownorm min 0.000116 med 1.06 max 1.34']
blocks.4.attn.rel_pos_w (27, 96) ['rownorm min 9.97e-05 med 1.01 max 1.41', 'colnorm min 0.208 med 0.418 max 1.76']
blocks.4.attn.rel_pos_t (15, 96) ['colnorm min 0.0928 med 0.262 max 1.51']
blocks.4.attn.project.0.bias (384,) ['kurt 43.2']
blocks.4.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.199 med 0.312 max 2.66']
blocks.4.attn.pool_k.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.297 med 0.436 max 1.9']
blocks.4.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.251 med 0.424 max 1.82']
blocks.4.attn.pool_v.norm_act.0.bias (96,) ['kurt 16.4']
blocks.4.mlp.3.bias (384,) ['kurt 111.0']
blocks.5.attn.rel_pos_h (27, 96) ['rownorm min 9.35e-05 med 1.49 max 1.99']
blocks.5.attn.rel_pos_w (27, 96) ['rownorm min 0.000103 med 1.27 max 1.74', 'colnorm min 0.233 med 0.433 max 2.11']
blocks.5.attn.rel_pos_t (15, 96) ['colnorm min 0.162 med 0.3 max 1.82']
blocks.5.attn.project.0.bias (384,) ['kurt 39.0']
blocks.5.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.207 med 0.317 max 2.69', 'kurt 16.2']
blocks.5.attn.pool_k.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.288 med 0.382 max 2.29']
blocks.5.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.226 med 0.366 max 2.18']
blocks.5.mlp.3.bias (384,) ['kurt 121.8']
blocks.6.attn.rel_pos_h (27, 96) ['rownorm min 0.000114 med 1.37 max 1.74']
blocks.6.attn.rel_pos_w (27, 96) ['rownorm min 9.8e-05 med 1.35 max 1.87', 'colnorm min 0.22 med 0.412 max 2.17']
blocks.6.attn.rel_pos_t (15, 96) ['colnorm min 0.141 med 0.263 max 1.62', 'kurt 17.3']
blocks.6.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.216 med 0.364 max 2.51']
blocks.6.attn.pool_q.norm_act.0.bias (96,) ['kurt 17.5']
blocks.6.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.317 med 0.444 max 1.81']
blocks.6.mlp.3.bias (384,) ['kurt 154.2']
blocks.7.attn.rel_pos_h (27, 96) ['rownorm min 0.000102 med 1.34 max 2.01']
blocks.7.attn.rel_pos_w (27, 96) ['rownorm min 9.47e-05 med 1.43 max 1.94', 'colnorm min 0.217 med 0.492 max 1.99']
blocks.7.attn.rel_pos_t (15, 96) ['colnorm min 0.119 med 0.328 max 2.47']
blocks.7.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.238 med 0.336 max 2.55']
blocks.7.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.267 med 0.407 max 1.77']
blocks.7.mlp.3.weight (384, 1536) ['rownorm min 2.96 med 3.5 max 14.8', 'kurt 15.1']
blocks.7.mlp.3.bias (384,) ['kurt 176.8']
blocks.8.attn.rel_pos_h (27, 96) ['rownorm min 8.66e-05 med 1.37 max 1.78']
blocks.8.attn.rel_pos_w (27, 96) ['rownorm min 9.52e-05 med 1.31 max 1.61']
blocks.8.attn.rel_pos_t (15, 96) ['colnorm min 0.123 med 0.274 max 1.3']
blocks.8.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.268 med 0.348 max 2.38']
blocks.8.mlp.3.bias (384,) ['kurt 167.5']
blocks.9.norm1.bias (384,) ['kurt 38.9']
blocks.9.attn.rel_pos_h (27, 96) ['rownorm min 9.74e-05 med 1.16 max 1.58']
blocks.9.attn.rel_pos_w (27, 96) ['rownorm min 0.000116 med 1.16 max 1.42', 'colnorm min 0.201 med 0.436 max 2.5']
blocks.9.attn.rel_pos_t (15, 96) ['colnorm min 0.128 med 0.303 max 1.65']
blocks.9.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.281 med 0.391 max 2.2']
blocks.9.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.278 med 0.396 max 1.77']
blocks.9.mlp.3.weight (384, 1536) ['rownorm min 3.25 med 3.78 max 15.2']
blocks.9.mlp.3.bias (384,) ['kurt 164.5']
blocks.10.norm1.bias (384,) ['kurt 21.8']
blocks.10.attn.rel_pos_h (27, 96) ['rownorm min 9.98e-05 med 1.28 max 1.58']
blocks.10.attn.rel_pos_w (27, 96) ['rownorm min 9.64e-05 med 1.17 max 1.66', 'colnorm min 0.26 med 0.474 max 2.29']
blocks.10.attn.rel_pos_t (15, 96) ['colnorm min 0.156 med 0.285 max 1.43']
blocks.10.attn.qkv.bias (1152,) ['kurt 23.0']
blocks.10.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.308 med 0.426 max 2.15']
blocks.10.attn.pool_v.norm_act.0.bias (96,) ['kurt 18.0']
blocks.10.mlp.3.bias (384,) ['kurt 177.1']
blocks.11.norm1.bias (384,) ['kurt 41.9']
blocks.11.attn.rel_pos_h (27, 96) ['rownorm min 0.000101 med 0.876 max 1.07']
blocks.11.attn.rel_pos_w (27, 96) ['rownorm min 0.000105 med 1.03 max 1.62']
blocks.11.attn.qkv.bias (1152,) ['kurt 18.5']
blocks.11.attn.project.0.bias (384,) ['kurt 31.2']
blocks.11.mlp.3.bias (384,) ['kurt 173.5']
blocks.12.norm1.bias (384,) ['kurt 43.2']
blocks.12.attn.rel_pos_h (27, 96) ['rownorm min 9.46e-05 med 0.896 max 1.15']
blocks.12.attn.rel_pos_w (27, 96) ['rownorm min 0.000104 med 0.816 max 1.39']
blocks.12.attn.qkv.bias (1152,) ['kurt 29.6']
blocks.12.attn.project.0.bias (384,) ['kurt 29.3']
blocks.12.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['rownorm min 0.159 med 0.334 max 1.68']
blocks.12.attn.pool_v.norm_act.0.bias (96,) ['kurt 72.8']
blocks.12.mlp.3.weight (384, 1536) ['rownorm min 3.32 med 4.07 max 17.7']
blocks.12.mlp.3.bias (384,) ['kurt 173.0']
blocks.13.norm1.bias (384,) ['kurt 49.5']
blocks.13.attn.rel_pos_h (27, 96) ['rownorm min 0.000102 med 0.875 max 1.03']
blocks.13.attn.rel_pos_w (27, 96) ['rownorm min 8.58e-05 med 0.83 max 1.24']
blocks.13.attn.qkv.bias (1152,) ['kurt 25.2']
blocks.13.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['rownorm min 0.155 med 0.327 max 1.36']
blocks.13.attn.pool_v.norm_act.0.bias (96,) ['kurt 62.9']
blocks.13.mlp.3.weight (384, 1536) ['rownorm min 3.35 med 3.98 max 17.6']
blocks.13.mlp.3.bias (384,) ['kurt 22.1']
blocks.14.norm1.bias (384,) ['kurt 49.5']
blocks.14.norm2.weight (768,) ['kurt -1.2']
blocks.14.attn.rel_pos_h (27, 96) ['rownorm min 9.61e-05 med 0.96 max 1.32', 'colnorm min 0.106 med 0.367 max 1.62']
blocks.14.attn.rel_pos_w (27, 96) ['rownorm min 9.85e-05 med 0.924 max 1.35', 'colnorm min 0.161 med 0.359 max 1.51']
blocks.14.attn.project.0.bias (768,) ['kurt 365.0']
blocks.14.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['rownorm min 0.0953 med 0.19 max 1.76', 'colnorm min 0.303 med 0.499 max 2.02', 'kurt 27.2']
blocks.14.attn.pool_k.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.283 med 0.413 max 1.75']
blocks.14.attn.pool_v.pool.weight (96, 1, 3, 3, 3) ['colnorm min 0.173 med 0.334 max 2.28']
blocks.14.mlp.3.bias (768,) ['kurt 492.0']
blocks.14.project.weight (768, 384) ['rownorm min 1.31 med 1.5 max 6.3']
blocks.14.project.bias (768,) ['kurt 243.7']
blocks.15.attn.project.0.bias (768,) ['kurt 364.5']
blocks.15.attn.pool_q.pool.weight (96, 1, 3, 3, 3) ['kurt -1.2']
blocks.15.mlp.3.bias (768,) ['kurt 564.2']
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(16):
    p=f'blocks.{b}.'
    pr=W[p+'attn.project.0.weight']; m3=W[p+'mlp.3.weight']
    out_m3=np.linalg.norm(m3,axis=1)
    a=spearmanr(np.linalg.norm(pr,axis=1),out_m3)[0]
    c=spearmanr(np.linalg.norm(pr,axis=0),out_m3)[0] if pr.shape[0]==m3.shape[0] else np.nan
    # outlier channels
    print(b,'proj rows~m3rows %.2f  proj cols~m3rows %.2f'%(a,c),'top mlp3 bias idx',np.argsort(-np.abs(W[p+'mlp.3.bias']))[:4],'top proj bias', np.argsort(-np.abs(W[p+'attn.project.0.bias']))[:4], 'top norm1 bias',np.argsort(-np.abs(W[p+'norm1.bias']))[:3])
```

<details><summary>Sandbox output of code run 5 (2,306 characters)</summary>

```
0 proj rows~m3rows 0.10  proj cols~m3rows 0.09 top mlp3 bias idx [46 43 62 69] top proj bias [57 35 20 50] top norm1 bias [53 22 26]
1 proj rows~m3rows 0.30  proj cols~m3rows -0.08 top mlp3 bias idx [ 93 170   5  96] top proj bias [93 94 64 45] top norm1 bias [35 22 57]
2 proj rows~m3rows 0.63  proj cols~m3rows -0.11 top mlp3 bias idx [ 93 170  21  45] top proj bias [ 93 148 145  70] top norm1 bias [ 93  96 170]
3 proj rows~m3rows -0.06  proj cols~m3rows 0.05 top mlp3 bias idx [101 381 290 190] top proj bias [101 381 336 190] top norm1 bias [ 93 170  96]
4 proj rows~m3rows -0.06  proj cols~m3rows -0.06 top mlp3 bias idx [101 381 205  71] top proj bias [101 225 151  71] top norm1 bias [101 381 205]
5 proj rows~m3rows -0.03  proj cols~m3rows 0.03 top mlp3 bias idx [101 381  67 322] top proj bias [101 381 272 105] top norm1 bias [101 381 205]
6 proj rows~m3rows 0.05  proj cols~m3rows 0.02 top mlp3 bias idx [101 381 336   8] top proj bias [101 307 109 169] top norm1 bias [101 381 122]
7 proj rows~m3rows -0.01  proj cols~m3rows -0.06 top mlp3 bias idx [101 381 336 180] top proj bias [101 282 221 375] top norm1 bias [101 381 205]
8 proj rows~m3rows -0.13  proj cols~m3rows 0.03 top mlp3 bias idx [101 381   0 336] top proj bias [101 381 282 221] top norm1 bias [381 101 205]
9 proj rows~m3rows -0.05  proj cols~m3rows 0.07 top mlp3 bias idx [101 381 336 263] top proj bias [101 381 243 282] top norm1 bias [381 101  98]
10 proj rows~m3rows -0.18  proj cols~m3rows 0.05 top mlp3 bias idx [101 381   2 339] top proj bias [101 381 276  16] top norm1 bias [381  62 243]
11 proj rows~m3rows -0.07  proj cols~m3rows 0.07 top mlp3 bias idx [101 381  16 180] top proj bias [101 381 276 253] top norm1 bias [381 101  98]
12 proj rows~m3rows 0.00  proj cols~m3rows 0.00 top mlp3 bias idx [101 381 339 334] top proj bias [101 381  95 122] top norm1 bias [381 276  62]
13 proj rows~m3rows 0.06  proj cols~m3rows 0.01 top mlp3 bias idx [101 334 381   8] top proj bias [101 276 334 190] top norm1 bias [381 101 276]
14 proj rows~m3rows -0.40  proj cols~m3rows 0.03 top mlp3 bias idx [378 732  42 394] top proj bias [378  74 740  94] top norm1 bias [381 101 243]
15 proj rows~m3rows 0.31  proj cols~m3rows -0.02 top mlp3 bias idx [378 732  74 142] top proj bias [378 665 353 199] top norm1 bias [378 510 755]
```

</details>

### Turn 6 · model

```python
import numpy as np
from scipy.stats import spearmanr
prof={}
for b in range(16):
    p=f'blocks.{b}.'
    prof[(b,'n1w')]=np.abs(W[p+'norm1.weight'])
    prof[(b,'n1b')]=np.abs(W[p+'norm1.bias'])
    prof[(b,'n2w')]=np.abs(W[p+'norm2.weight'])
    prof[(b,'n2b')]=np.abs(W[p+'norm2.bias'])
    prof[(b,'qkvcol')]=np.linalg.norm(W[p+'attn.qkv.weight'],axis=0)
    prof[(b,'m0col')]=np.linalg.norm(W[p+'mlp.0.weight'],axis=0)
    prof[(b,'projrow')]=np.linalg.norm(W[p+'attn.project.0.weight'],axis=1)
    prof[(b,'projb')]=np.abs(W[p+'attn.project.0.bias'])
    prof[(b,'m3row')]=np.linalg.norm(W[p+'mlp.3.weight'],axis=1)
    prof[(b,'m3b')]=np.abs(W[p+'mlp.3.bias'])
    if p+'project.weight' in W:
        prof[(b,'skiprow')]=np.linalg.norm(W[p+'project.weight'],axis=1)
        prof[(b,'skipcol')]=np.linalg.norm(W[p+'project.weight'],axis=0)
# stage 384 blocks 4..13: reference = median profile per type
for t in ['n1w','n1b','n2w','n2b','qkvcol','m0col','projrow','projb','m3row','m3b']:
    row=[]
    for b in range(3,15):
        x=prof[(b,t)]
        if len(x)!=384: row.append('  -  ');continue
        others=[prof[(c,t)] for c in range(3,15) if c!=b and len(prof[(c,t)])==384]
        ref=np.median(others,axis=0)
        row.append('%.2f'%spearmanr(x,ref)[0])
    print(t,row)
```

<details><summary>Sandbox output of code run 6 (1,035 characters)</summary>

```
n1w ['  -  ', '0.51', '0.64', '0.78', '0.82', '0.84', '0.89', '0.86', '0.84', '0.65', '0.66', '0.53']
n1b ['  -  ', '0.26', '0.42', '0.42', '0.53', '0.66', '0.72', '0.75', '0.74', '0.70', '0.63', '0.52']
n2w ['0.04', '0.24', '0.52', '0.67', '0.78', '0.86', '0.81', '0.77', '0.72', '0.62', '0.53', '  -  ']
n2b ['0.21', '0.43', '0.59', '0.66', '0.72', '0.70', '0.68', '0.68', '0.62', '0.57', '0.48', '  -  ']
qkvcol ['  -  ', '0.25', '0.43', '0.48', '0.56', '0.59', '0.60', '0.48', '0.48', '0.20', '0.16', '0.19']
m0col ['-0.01', '0.15', '0.16', '0.25', '0.25', '0.37', '0.29', '0.42', '0.40', '0.38', '0.33', '  -  ']
projrow ['0.32', '0.57', '0.65', '0.69', '0.71', '0.70', '0.62', '0.54', '0.47', '0.20', '0.35', '  -  ']
projb ['-0.01', '0.06', '0.26', '0.25', '0.29', '0.45', '0.35', '0.30', '0.24', '0.13', '0.16', '  -  ']
m3row ['0.02', '0.06', '0.33', '0.42', '0.50', '0.70', '0.57', '0.53', '0.43', '0.36', '0.12', '  -  ']
m3b ['0.21', '0.27', '0.33', '0.36', '0.38', '0.35', '0.32', '0.40', '0.42', '0.36', '0.25', '  -  ']
```

</details>

### Turn 7 · model

```python
import numpy as np
from scipy.stats import spearmanr
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'
    h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; bias=W[p+'attn.qkv.bias']
    d=qkv.shape[0]//3
    out=[]
    for i,t in enumerate('qkv'):
        R=np.linalg.norm(qkv[i*d:(i+1)*d],axis=1).reshape(h,96)
        nw=np.abs(W[p+f'attn.pool_{t}.norm_act.0.weight'])
        kn=np.linalg.norm(W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1),axis=1)
        if h>1:
            C=np.corrcoef(R); cross=(C.sum(1)-1)/(h-1)
        else: cross=[np.nan]
        mR=R.mean(0)
        out.append('%s cross[%s] R~nw %.2f R~kn %.2f kn~nw %.2f'%(t,' '.join('%.2f'%x for x in cross),spearmanr(mR,nw)[0],spearmanr(mR,kn)[0],spearmanr(kn,nw)[0]))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 7 (3,135 characters)</summary>

```
0 q cross[nan] R~nw -0.14 R~kn 0.72 kn~nw -0.45 | k cross[nan] R~nw -0.15 R~kn 0.63 kn~nw -0.08 | v cross[nan] R~nw -0.54 R~kn 0.78 kn~nw -0.45
1 q cross[-0.29 -0.29] R~nw -0.03 R~kn 0.46 kn~nw -0.26 | k cross[-0.54 -0.54] R~nw -0.11 R~kn 0.63 kn~nw -0.04 | v cross[-0.27 -0.27] R~nw -0.64 R~kn 0.76 kn~nw -0.46
2 q cross[-0.40 -0.40] R~nw 0.05 R~kn 0.59 kn~nw -0.13 | k cross[-0.18 -0.18] R~nw 0.29 R~kn 0.34 kn~nw -0.14 | v cross[-0.35 -0.35] R~nw -0.06 R~kn 0.22 kn~nw 0.15
3 q cross[0.45 0.23 0.35 0.51] R~nw -0.43 R~kn 0.51 kn~nw -0.10 | k cross[-0.20 -0.27 -0.06 -0.12] R~nw -0.23 R~kn 0.51 kn~nw -0.15 | v cross[-0.04 0.10 0.15 -0.02] R~nw -0.56 R~kn 0.78 kn~nw -0.66
4 q cross[-0.12 0.10 -0.05 0.13] R~nw -0.13 R~kn 0.60 kn~nw -0.19 | k cross[0.03 0.12 0.07 0.14] R~nw 0.41 R~kn 0.34 kn~nw 0.15 | v cross[-0.25 0.15 -0.04 0.09] R~nw -0.47 R~kn 0.18 kn~nw -0.09
5 q cross[0.05 -0.17 0.17 -0.13] R~nw -0.02 R~kn 0.75 kn~nw 0.12 | k cross[0.10 -0.19 0.11 -0.16] R~nw 0.40 R~kn 0.59 kn~nw 0.19 | v cross[0.12 0.10 -0.05 0.10] R~nw -0.23 R~kn 0.48 kn~nw -0.43
6 q cross[0.40 0.25 0.36 0.10] R~nw 0.26 R~kn 0.66 kn~nw 0.17 | k cross[-0.13 -0.07 -0.15 -0.02] R~nw 0.25 R~kn 0.70 kn~nw 0.26 | v cross[-0.06 -0.16 0.05 0.21] R~nw -0.20 R~kn 0.21 kn~nw -0.29
7 q cross[-0.04 0.20 0.06 -0.03] R~nw 0.26 R~kn 0.59 kn~nw 0.14 | k cross[-0.16 -0.09 -0.07 -0.06] R~nw 0.18 R~kn 0.66 kn~nw 0.03 | v cross[0.06 -0.04 0.02 0.10] R~nw -0.19 R~kn 0.54 kn~nw -0.41
8 q cross[0.21 -0.16 0.13 0.18] R~nw 0.27 R~kn 0.68 kn~nw 0.16 | k cross[-0.15 -0.16 -0.10 -0.09] R~nw 0.14 R~kn 0.61 kn~nw 0.38 | v cross[-0.01 -0.25 -0.24 -0.02] R~nw -0.33 R~kn 0.66 kn~nw -0.26
9 q cross[0.14 0.18 -0.06 0.09] R~nw 0.25 R~kn 0.21 kn~nw -0.18 | k cross[0.09 0.07 0.01 0.15] R~nw 0.49 R~kn 0.72 kn~nw 0.28 | v cross[-0.22 -0.07 -0.01 -0.13] R~nw -0.15 R~kn 0.68 kn~nw -0.46
10 q cross[-0.21 0.08 -0.03 0.12] R~nw 0.21 R~kn 0.25 kn~nw -0.29 | k cross[-0.08 -0.11 -0.07 -0.03] R~nw 0.39 R~kn 0.61 kn~nw 0.31 | v cross[-0.06 -0.13 -0.15 -0.10] R~nw 0.11 R~kn 0.82 kn~nw 0.02
11 q cross[0.05 -0.07 -0.15 0.02] R~nw 0.16 R~kn 0.19 kn~nw -0.30 | k cross[0.13 0.10 -0.02 0.10] R~nw 0.17 R~kn 0.74 kn~nw 0.26 | v cross[0.09 0.06 0.09 -0.25] R~nw -0.29 R~kn 0.63 kn~nw -0.45
12 q cross[0.22 0.08 0.25 0.09] R~nw -0.12 R~kn 0.59 kn~nw -0.15 | k cross[-0.09 -0.11 -0.08 -0.01] R~nw -0.07 R~kn 0.75 kn~nw -0.14 | v cross[0.03 0.07 0.10 -0.38] R~nw 0.09 R~kn 0.74 kn~nw -0.03
13 q cross[0.27 0.43 0.50 0.51] R~nw -0.28 R~kn 0.38 kn~nw -0.54 | k cross[-0.06 -0.07 0.08 0.03] R~nw -0.31 R~kn 0.83 kn~nw -0.19 | v cross[-0.04 0.03 0.19 -0.03] R~nw -0.10 R~kn 0.88 kn~nw -0.02
14 q cross[0.67 0.62 0.58 0.53 0.62 0.52 0.59 0.67] R~nw 0.00 R~kn -0.37 kn~nw -0.64 | k cross[0.08 0.06 0.04 0.02 0.08 0.03 0.15 0.08] R~nw -0.10 R~kn 0.73 kn~nw -0.08 | v cross[0.16 0.12 0.15 0.13 0.07 0.18 0.15 0.21] R~nw -0.86 R~kn 0.83 kn~nw -0.77
15 q cross[0.56 0.62 0.57 0.61 0.62 0.59 0.57 0.50] R~nw -0.30 R~kn -0.01 kn~nw 0.04 | k cross[0.51 0.52 0.57 0.50 0.55 0.51 0.37 0.52] R~nw -0.70 R~kn 0.50 kn~nw -0.28 | v cross[0.42 0.45 0.39 0.39 0.45 0.30 0.47 0.44] R~nw -0.58 R~kn 0.66 kn~nw -0.72
```

</details>

### Turn 8 · model

```python
import numpy as np
from scipy.stats import spearmanr
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'
    h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    Rq=np.linalg.norm(qkv[:d],axis=1).reshape(h,96).mean(0)
    Rk=np.linalg.norm(qkv[d:2*d],axis=1).reshape(h,96).mean(0)
    knq=np.linalg.norm(W[p+'attn.pool_q.pool.weight'].reshape(96,-1),axis=1)
    knk=np.linalg.norm(W[p+'attn.pool_k.pool.weight'].reshape(96,-1),axis=1)
    nwq=np.abs(W[p+'attn.pool_q.norm_act.0.weight']); nwk=np.abs(W[p+'attn.pool_k.norm_act.0.weight'])
    rp=sum(np.linalg.norm(W[p+f'attn.rel_pos_{a}'],axis=0) for a in 'hwt')
    s=lambda a,b_:spearmanr(a,b_)[0]
    print(b,'rp~Rq %.2f rp~knq %.2f rp~nwq %.2f rp~Rk %.2f rp~nwk %.2f | nwq~nwk %.2f Rq~Rk %.2f knq~knk %.2f'%(s(rp,Rq),s(rp,knq),s(rp,nwq),s(rp,Rk),s(rp,nwk),s(nwq,nwk),s(Rq,Rk),s(knq,knk)))
```

<details><summary>Sandbox output of code run 8 (1,661 characters)</summary>

```
0 rp~Rq 0.31 rp~knq 0.25 rp~nwq -0.58 rp~Rk 0.10 rp~nwk 0.34 | nwq~nwk -0.36 Rq~Rk 0.13 knq~knk -0.18
1 rp~Rq -0.01 rp~knq -0.18 rp~nwq -0.41 rp~Rk 0.10 rp~nwk 0.12 | nwq~nwk 0.26 Rq~Rk 0.01 knq~knk 0.00
2 rp~Rq -0.09 rp~knq -0.22 rp~nwq -0.63 rp~Rk 0.39 rp~nwk 0.51 | nwq~nwk -0.61 Rq~Rk -0.08 knq~knk -0.04
3 rp~Rq 0.12 rp~knq -0.37 rp~nwq -0.38 rp~Rk 0.01 rp~nwk -0.20 | nwq~nwk 0.20 Rq~Rk -0.17 knq~knk 0.13
4 rp~Rq -0.37 rp~knq -0.35 rp~nwq -0.39 rp~Rk 0.10 rp~nwk -0.02 | nwq~nwk -0.44 Rq~Rk 0.32 knq~knk 0.38
5 rp~Rq -0.46 rp~knq -0.47 rp~nwq -0.43 rp~Rk -0.05 rp~nwk -0.06 | nwq~nwk -0.39 Rq~Rk 0.41 knq~knk 0.41
6 rp~Rq -0.45 rp~knq -0.25 rp~nwq -0.65 rp~Rk 0.24 rp~nwk 0.25 | nwq~nwk -0.38 Rq~Rk 0.00 knq~knk -0.07
7 rp~Rq -0.42 rp~knq -0.35 rp~nwq -0.54 rp~Rk 0.29 rp~nwk 0.38 | nwq~nwk -0.62 Rq~Rk -0.08 knq~knk 0.01
8 rp~Rq -0.29 rp~knq -0.29 rp~nwq -0.29 rp~Rk 0.12 rp~nwk 0.27 | nwq~nwk -0.37 Rq~Rk -0.11 knq~knk -0.17
9 rp~Rq -0.18 rp~knq -0.07 rp~nwq -0.35 rp~Rk 0.13 rp~nwk 0.12 | nwq~nwk -0.29 Rq~Rk -0.34 knq~knk 0.06
10 rp~Rq -0.37 rp~knq 0.04 rp~nwq -0.43 rp~Rk 0.30 rp~nwk 0.33 | nwq~nwk -0.54 Rq~Rk -0.28 knq~knk 0.15
11 rp~Rq -0.15 rp~knq 0.04 rp~nwq -0.21 rp~Rk 0.00 rp~nwk -0.20 | nwq~nwk -0.37 Rq~Rk -0.13 knq~knk 0.08
12 rp~Rq -0.19 rp~knq -0.02 rp~nwq 0.01 rp~Rk -0.12 rp~nwk -0.08 | nwq~nwk -0.22 Rq~Rk -0.03 knq~knk 0.09
13 rp~Rq 0.05 rp~knq 0.23 rp~nwq -0.19 rp~Rk 0.07 rp~nwk -0.08 | nwq~nwk 0.17 Rq~Rk 0.13 knq~knk 0.25
14 rp~Rq 0.03 rp~knq 0.12 rp~nwq 0.04 rp~Rk 0.11 rp~nwk -0.35 | nwq~nwk -0.20 Rq~Rk 0.09 knq~knk 0.35
15 rp~Rq 0.04 rp~knq -0.03 rp~nwq -0.16 rp~Rk 0.10 rp~nwk -0.25 | nwq~nwk 0.73 Rq~Rk 0.53 knq~knk -0.06
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=220)
for b in [12,13,14]:
    p=f'blocks.{b}.attn.pool_q.'
    w=W[p+'pool.weight'][:,0]
    kn=np.linalg.norm(w.reshape(96,-1),axis=1)
    print(b,'kn sorted',np.sort(kn)[::-1][:12], np.sort(kn)[:5])
    print(' nw',W[p+'norm_act.0.weight'][np.argsort(-kn)[:12]])
    print(' center tap of top', w[np.argsort(-kn)[:6],1,1,1])
w=W['blocks.14.attn.pool_q.pool.weight'][:,0]
kn=np.linalg.norm(w.reshape(96,-1),axis=1)
for i in np.argsort(-kn)[:3]:
    print(i); print(w[i])
```

<details><summary>Sandbox output of code run 9 (1,494 characters)</summary>

```
12 kn sorted [1.68  0.513 0.475 0.475 0.455 0.437 0.431 0.428 0.428 0.427 0.423 0.414] [0.159 0.169 0.186 0.199 0.219]
 nw [0.109 0.577 0.362 0.254 0.375 0.248 0.473 0.487 0.092 0.509 0.923 0.559]
 center tap of top [-0.837 -0.102 -0.087  0.101 -0.045 -0.125]
13 kn sorted [1.357 1.119 0.595 0.529 0.512 0.49  0.467 0.465 0.45  0.449 0.448 0.447] [0.155 0.169 0.17  0.208 0.213]
 nw [0.076 0.29  0.395 0.42  0.46  0.039 0.622 0.407 0.517 0.402 0.338 0.451]
 center tap of top [-0.648 -0.568 -0.366  0.256  0.247 -0.136]
14 kn sorted [1.763 1.513 1.144 1.057 1.02  0.849 0.823 0.754 0.753 0.71  0.693 0.586] [0.095 0.112 0.117 0.117 0.119]
 nw [ 0.109  0.099  0.128 -0.024  0.088  0.151  0.132  0.163  0.143  0.082  0.042  0.145]
 center tap of top [ 0.97   0.817  0.639  0.453 -0.601 -0.475]
20
[[[ 0.316  0.071  0.037]
  [ 0.075  0.056 -0.102]
  [-0.006 -0.182 -0.401]]

 [[ 0.204  0.374  0.283]
  [ 0.261  0.97   0.705]
  [ 0.174  0.708  0.505]]

 [[-0.198 -0.088 -0.063]
  [-0.232  0.136  0.156]
  [-0.069  0.171  0.226]]]
62
[[[ 0.248  0.031  0.001]
  [ 0.095  0.095 -0.057]
  [ 0.064 -0.082 -0.331]]

 [[ 0.188  0.357  0.269]
  [ 0.254  0.817  0.603]
  [ 0.206  0.615  0.424]]

 [[-0.185 -0.041 -0.045]
  [-0.193  0.129  0.122]
  [-0.049  0.146  0.152]]]
58
[[[ 0.132  0.042 -0.019]
  [ 0.015  0.014 -0.104]
  [-0.054 -0.1   -0.257]]

 [[ 0.026  0.246  0.17 ]
  [ 0.13   0.639  0.488]
  [ 0.107  0.483  0.323]]

 [[-0.123 -0.039 -0.008]
  [-0.165  0.076  0.096]
  [-0.066  0.118  0.14 ]]]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
w=W['conv_proj.weight']
print('per in-ch norm',np.linalg.norm(w,axis=(0,2,3,4)))
print('per t norm',np.linalg.norm(w,axis=(0,1,3,4)))
print('per h norm',np.linalg.norm(w,axis=(0,1,2,4)))
print('per w norm',np.linalg.norm(w,axis=(0,1,2,3)))
# correlation between input channel filters (RGB typically highly correlated)
f=w.transpose(1,0,2,3,4).reshape(3,-1); print(np.corrcoef(f))
# temporal correlations
g=w.transpose(2,0,1,3,4).reshape(3,-1); print(np.corrcoef(g))
print('bias',W['conv_proj.bias'][:10])
on=np.linalg.norm(w.reshape(96,-1),axis=1); print('out norms sorted',np.sort(on))
```

<details><summary>Sandbox output of code run 10 (402 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 6, in <module>
    print('per in-ch norm',np.linalg.norm(w,axis=(0,2,3,4)))
                           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
w=W['conv_proj.weight']
nrm=lambda a,ax: np.sqrt((a**2).sum(axis=ax))
print('per in-ch norm',nrm(w,(0,2,3,4)))
print('per t norm',nrm(w,(0,1,3,4)))
print('per h norm',nrm(w,(0,1,2,4)))
print('per w norm',nrm(w,(0,1,2,3)))
f=w.transpose(1,0,2,3,4).reshape(3,-1); print(np.corrcoef(f))
g=w.transpose(2,0,1,3,4).reshape(3,-1); print(np.corrcoef(g))
on=nrm(w.reshape(96,-1),1); print('out norms sorted',np.sort(on))
print('bias sorted',np.sort(W['conv_proj.bias']))
```

<details><summary>Sandbox output of code run 11 (1,823 characters)</summary>

```
per in-ch norm [7.8938 8.9816 7.7555]
per t norm [ 3.381   6.4669 12.2425]
per h norm [2.9773 3.7819 4.6542 6.629  6.6972 6.312  5.4465]
per w norm [3.1698 3.9266 4.5624 6.6193 6.7736 6.2387 5.3133]
[[1.     0.57   0.4813]
 [0.57   1.     0.6947]
 [0.4813 0.6947 1.    ]]
[[1.     0.1572 0.0681]
 [0.1572 1.     0.1956]
 [0.0681 0.1956 1.    ]]
out norms sorted [0.4777 0.6367 0.657  0.8577 0.9441 0.9529 0.9914 1.0173 1.036  1.0564 1.08   1.081  1.0834 1.1011 1.1489 1.1555 1.1682 1.1765 1.1933 1.2153 1.2483 1.2587 1.2882 1.2897 1.2955 1.3059 1.3286 1.3469 1.3502 1.3581 1.3586
 1.3598 1.37   1.3956 1.3978 1.4037 1.404  1.405  1.4054 1.4099 1.4417 1.4524 1.4695 1.4705 1.494  1.5001 1.5009 1.5052 1.5057 1.5177 1.5294 1.5308 1.5309 1.5323 1.5345 1.545  1.5526 1.5666 1.5706 1.5743 1.5744 1.5754
 1.5763 1.586  1.6049 1.605  1.6056 1.6089 1.6129 1.6155 1.6242 1.6305 1.6336 1.6378 1.6477 1.6488 1.6506 1.6514 1.6531 1.6601 1.6617 1.6627 1.669  1.6697 1.6799 1.6984 1.7034 1.7145 1.7182 1.7355 1.736  1.7424 1.7649
 1.7655 1.7894 1.7993]
bias sorted [-4.1896 -3.111  -2.2767 -1.7313 -1.5906 -1.3528 -1.3237 -1.2775 -1.1075 -1.0787 -1.0508 -0.9952 -0.9046 -0.7449 -0.7443 -0.7218 -0.7075 -0.6935 -0.6561 -0.6534 -0.6476 -0.6432 -0.6105 -0.5198 -0.4463 -0.4377 -0.4022
 -0.3661 -0.3629 -0.3589 -0.3216 -0.3128 -0.3102 -0.306  -0.2939 -0.2656 -0.2637 -0.2551 -0.2538 -0.2391 -0.2255 -0.2157 -0.1997 -0.1647 -0.1341 -0.0852 -0.0779 -0.0472 -0.0216 -0.0188 -0.0178 -0.0135  0.036   0.074
  0.0771  0.1363  0.1488  0.1536  0.154   0.1834  0.2059  0.2174  0.2559  0.316   0.3183  0.326   0.401   0.4458  0.4546  0.4909  0.5071  0.5198  0.5286  0.5394  0.545   0.5596  0.5907  0.5942  0.7543  0.7638  0.7748
  0.8806  0.8943  0.8973  0.9629  1.0312  1.0402  1.1073  1.2698  1.2756  1.331   2.0036  2.0786  2.4047  2.7795  4.2105]
```

</details>

### Turn 12 · model

```python
import numpy as np
from collections import defaultdict
groups=defaultdict(list)
for n,a in W.items(): groups[(a.shape, n.split('.',2)[-1] if n.startswith('blocks') else n)].append(n)
for key,ns in groups.items():
    if len(ns)<2: continue
    for i in range(len(ns)):
        for j in range(i+1,len(ns)):
            a=W[ns[i]].ravel(); b=W[ns[j]].ravel()
            c=np.corrcoef(a,b)[0,1]
            if abs(c)>0.5: print(ns[i],ns[j],'%.3f'%c)
# also across different tensor names same shape (e.g., pool_k vs pool_v)
byshape=defaultdict(list)
for n,a in W.items():
    if a.size>=96*27: byshape[a.shape].append(n)
for s,ns in byshape.items():
    for i in range(len(ns)):
        for j in range(i+1,len(ns)):
            a=W[ns[i]].ravel(); b=W[ns[j]].ravel()
            c=np.corrcoef(a,b)[0,1]
            if abs(c)>0.3: print('shape',s,ns[i],ns[j],'%.3f'%c)
```

<details><summary>Sandbox output of code run 12 (12,412 characters)</summary>

```
blocks.0.norm1.weight blocks.1.norm1.weight 0.822
blocks.0.norm1.bias blocks.1.norm1.bias 0.561
blocks.1.norm2.bias blocks.2.norm2.bias 0.717
blocks.1.mlp.3.bias blocks.2.mlp.3.bias 0.810
blocks.2.norm1.bias blocks.3.norm1.bias 0.811
blocks.3.norm2.weight blocks.4.norm2.weight 0.758
blocks.3.norm2.weight blocks.5.norm2.weight 0.523
blocks.4.norm2.weight blocks.5.norm2.weight 0.839
blocks.4.norm2.weight blocks.6.norm2.weight 0.735
blocks.4.norm2.weight blocks.7.norm2.weight 0.590
blocks.5.norm2.weight blocks.6.norm2.weight 0.915
blocks.5.norm2.weight blocks.7.norm2.weight 0.805
blocks.5.norm2.weight blocks.8.norm2.weight 0.695
blocks.5.norm2.weight blocks.9.norm2.weight 0.612
blocks.5.norm2.weight blocks.10.norm2.weight 0.553
blocks.5.norm2.weight blocks.11.norm2.weight 0.501
blocks.6.norm2.weight blocks.7.norm2.weight 0.892
blocks.6.norm2.weight blocks.8.norm2.weight 0.807
blocks.6.norm2.weight blocks.9.norm2.weight 0.707
blocks.6.norm2.weight blocks.10.norm2.weight 0.645
blocks.6.norm2.weight blocks.11.norm2.weight 0.578
blocks.6.norm2.weight blocks.12.norm2.weight 0.543
blocks.6.norm2.weight blocks.13.norm2.weight 0.503
blocks.7.norm2.weight blocks.8.norm2.weight 0.909
blocks.7.norm2.weight blocks.9.norm2.weight 0.838
blocks.7.norm2.weight blocks.10.norm2.weight 0.784
blocks.7.norm2.weight blocks.11.norm2.weight 0.717
blocks.7.norm2.weight blocks.12.norm2.weight 0.656
blocks.7.norm2.weight blocks.13.norm2.weight 0.578
blocks.8.norm2.weight blocks.9.norm2.weight 0.919
blocks.8.norm2.weight blocks.10.norm2.weight 0.879
blocks.8.norm2.weight blocks.11.norm2.weight 0.809
blocks.8.norm2.weight blocks.12.norm2.weight 0.737
blocks.8.norm2.weight blocks.13.norm2.weight 0.643
blocks.9.norm2.weight blocks.10.norm2.weight 0.945
blocks.9.norm2.weight blocks.11.norm2.weight 0.882
blocks.9.norm2.weight blocks.12.norm2.weight 0.804
blocks.9.norm2.weight blocks.13.norm2.weight 0.710
blocks.10.norm2.weight blocks.11.norm2.weight 0.926
blocks.10.norm2.weight blocks.12.norm2.weight 0.865
blocks.10.norm2.weight blocks.13.norm2.weight 0.774
blocks.11.norm2.weight blocks.12.norm2.weight 0.926
blocks.11.norm2.weight blocks.13.norm2.weight 0.848
blocks.12.norm2.weight blocks.13.norm2.weight 0.910
blocks.3.norm2.bias blocks.4.norm2.bias 0.731
blocks.3.norm2.bias blocks.5.norm2.bias 0.601
blocks.3.norm2.bias blocks.6.norm2.bias 0.505
blocks.4.norm2.bias blocks.5.norm2.bias 0.882
blocks.4.norm2.bias blocks.6.norm2.bias 0.790
blocks.4.norm2.bias blocks.7.norm2.bias 0.702
blocks.4.norm2.bias blocks.8.norm2.bias 0.605
blocks.4.norm2.bias blocks.9.norm2.bias 0.533
blocks.4.norm2.bias blocks.10.norm2.bias 0.540
blocks.4.norm2.bias blocks.11.norm2.bias 0.504
blocks.5.norm2.bias blocks.6.norm2.bias 0.917
blocks.5.norm2.bias blocks.7.norm2.bias 0.838
blocks.5.norm2.bias blocks.8.norm2.bias 0.743
blocks.5.norm2.bias blocks.9.norm2.bias 0.662
blocks.5.norm2.bias blocks.10.norm2.bias 0.653
blocks.5.norm2.bias blocks.11.norm2.bias 0.613
blocks.5.norm2.bias blocks.12.norm2.bias 0.557
blocks.5.norm2.bias blocks.13.norm2.bias 0.520
blocks.6.norm2.bias blocks.7.norm2.bias 0.920
blocks.6.norm2.bias blocks.8.norm2.bias 0.852
blocks.6.norm2.bias blocks.9.norm2.bias 0.743
blocks.6.norm2.bias blocks.10.norm2.bias 0.737
blocks.6.norm2.bias blocks.11.norm2.bias 0.685
blocks.6.norm2.bias blocks.12.norm2.bias 0.633
blocks.6.norm2.bias blocks.13.norm2.bias 0.597
blocks.7.norm2.bias blocks.8.norm2.bias 0.938
blocks.7.norm2.bias blocks.9.norm2.bias 0.848
blocks.7.norm2.bias blocks.10.norm2.bias 0.830
blocks.7.norm2.bias blocks.11.norm2.bias 0.766
blocks.7.norm2.bias blocks.12.norm2.bias 0.695
blocks.7.norm2.bias blocks.13.norm2.bias 0.667
blocks.8.norm2.bias blocks.9.norm2.bias 0.888
blocks.8.norm2.bias blocks.10.norm2.bias 0.885
blocks.8.norm2.bias blocks.11.norm2.bias 0.802
blocks.8.norm2.bias blocks.12.norm2.bias 0.739
blocks.8.norm2.bias blocks.13.norm2.bias 0.705
blocks.9.norm2.bias blocks.10.norm2.bias 0.910
blocks.9.norm2.bias blocks.11.norm2.bias 0.820
blocks.9.norm2.bias blocks.12.norm2.bias 0.749
blocks.9.norm2.bias blocks.13.norm2.bias 0.677
blocks.10.norm2.bias blocks.11.norm2.bias 0.912
blocks.10.norm2.bias blocks.12.norm2.bias 0.842
blocks.10.norm2.bias blocks.13.norm2.bias 0.781
blocks.11.norm2.bias blocks.12.norm2.bias 0.913
blocks.11.norm2.bias blocks.13.norm2.bias 0.848
blocks.12.norm2.bias blocks.13.norm2.bias 0.922
blocks.4.attn.project.0.bias blocks.5.attn.project.0.bias 0.738
blocks.5.attn.project.0.bias blocks.6.attn.project.0.bias 0.709
blocks.5.attn.project.0.bias blocks.7.attn.project.0.bias 0.626
blocks.5.attn.project.0.bias blocks.8.attn.project.0.bias 0.510
blocks.6.attn.project.0.bias blocks.7.attn.project.0.bias 0.769
blocks.6.attn.project.0.bias blocks.8.attn.project.0.bias 0.572
blocks.7.attn.project.0.bias blocks.8.attn.project.0.bias 0.726
blocks.7.attn.project.0.bias blocks.9.attn.project.0.bias 0.616
blocks.7.attn.project.0.bias blocks.10.attn.project.0.bias 0.559
blocks.8.attn.project.0.bias blocks.9.attn.project.0.bias 0.829
blocks.8.attn.project.0.bias blocks.10.attn.project.0.bias 0.780
blocks.8.attn.project.0.bias blocks.11.attn.project.0.bias 0.602
blocks.9.attn.project.0.bias blocks.10.attn.project.0.bias 0.806
blocks.9.attn.project.0.bias blocks.11.attn.project.0.bias 0.648
blocks.10.attn.project.0.bias blocks.11.attn.project.0.bias 0.702
blocks.11.attn.project.0.bias blocks.12.attn.project.0.bias 0.597
blocks.12.attn.project.0.bias blocks.13.attn.project.0.bias 0.689
blocks.3.mlp.3.bias blocks.4.mlp.3.bias 0.865
blocks.3.mlp.3.bias blocks.5.mlp.3.bias 0.775
blocks.3.mlp.3.bias blocks.6.mlp.3.bias 0.772
blocks.3.mlp.3.bias blocks.7.mlp.3.bias 0.731
blocks.3.mlp.3.bias blocks.8.mlp.3.bias 0.676
blocks.3.mlp.3.bias blocks.9.mlp.3.bias 0.637
blocks.3.mlp.3.bias blocks.10.mlp.3.bias 0.589
blocks.3.mlp.3.bias blocks.11.mlp.3.bias 0.570
blocks.3.mlp.3.bias blocks.12.mlp.3.bias 0.585
blocks.4.mlp.3.bias blocks.5.mlp.3.bias 0.911
blocks.4.mlp.3.bias blocks.6.mlp.3.bias 0.880
blocks.4.mlp.3.bias blocks.7.mlp.3.bias 0.836
blocks.4.mlp.3.bias blocks.8.mlp.3.bias 0.772
blocks.4.mlp.3.bias blocks.9.mlp.3.bias 0.737
blocks.4.mlp.3.bias blocks.10.mlp.3.bias 0.680
blocks.4.mlp.3.bias blocks.11.mlp.3.bias 0.671
blocks.4.mlp.3.bias blocks.12.mlp.3.bias 0.680
blocks.5.mlp.3.bias blocks.6.mlp.3.bias 0.924
blocks.5.mlp.3.bias blocks.7.mlp.3.bias 0.873
blocks.5.mlp.3.bias blocks.8.mlp.3.bias 0.801
blocks.5.mlp.3.bias blocks.9.mlp.3.bias 0.747
blocks.5.mlp.3.bias blocks.10.mlp.3.bias 0.694
blocks.5.mlp.3.bias blocks.11.mlp.3.bias 0.683
blocks.5.mlp.3.bias blocks.12.mlp.3.bias 0.699
blocks.6.mlp.3.bias blocks.7.mlp.3.bias 0.941
blocks.6.mlp.3.bias blocks.8.mlp.3.bias 0.884
blocks.6.mlp.3.bias blocks.9.mlp.3.bias 0.835
blocks.6.mlp.3.bias blocks.10.mlp.3.bias 0.770
blocks.6.mlp.3.bias blocks.11.mlp.3.bias 0.762
blocks.6.mlp.3.bias blocks.12.mlp.3.bias 0.776
blocks.7.mlp.3.bias blocks.8.mlp.3.bias 0.937
blocks.7.mlp.3.bias blocks.9.mlp.3.bias 0.896
blocks.7.mlp.3.bias blocks.10.mlp.3.bias 0.825
blocks.7.mlp.3.bias blocks.11.mlp.3.bias 0.814
blocks.7.mlp.3.bias blocks.12.mlp.3.bias 0.829
blocks.8.mlp.3.bias blocks.9.mlp.3.bias 0.937
blocks.8.mlp.3.bias blocks.10.mlp.3.bias 0.883
blocks.8.mlp.3.bias blocks.11.mlp.3.bias 0.859
blocks.8.mlp.3.bias blocks.12.mlp.3.bias 0.861
blocks.9.mlp.3.bias blocks.10.mlp.3.bias 0.921
blocks.9.mlp.3.bias blocks.11.mlp.3.bias 0.893
blocks.9.mlp.3.bias blocks.12.mlp.3.bias 0.872
blocks.9.mlp.3.bias blocks.13.mlp.3.bias 0.513
blocks.10.mlp.3.bias blocks.11.mlp.3.bias 0.957
blocks.10.mlp.3.bias blocks.12.mlp.3.bias 0.932
blocks.10.mlp.3.bias blocks.13.mlp.3.bias 0.617
blocks.11.mlp.3.bias blocks.12.mlp.3.bias 0.963
blocks.11.mlp.3.bias blocks.13.mlp.3.bias 0.661
blocks.12.mlp.3.bias blocks.13.mlp.3.bias 0.672
blocks.4.norm1.weight blocks.5.norm1.weight 0.817
blocks.4.norm1.weight blocks.6.norm1.weight 0.753
blocks.4.norm1.weight blocks.7.norm1.weight 0.623
blocks.4.norm1.weight blocks.8.norm1.weight 0.581
blocks.4.norm1.weight blocks.9.norm1.weight 0.518
blocks.4.norm1.weight blocks.10.norm1.weight 0.516
blocks.5.norm1.weight blocks.6.norm1.weight 0.855
blocks.5.norm1.weight blocks.7.norm1.weight 0.775
blocks.5.norm1.weight blocks.8.norm1.weight 0.753
blocks.5.norm1.weight blocks.9.norm1.weight 0.659
blocks.5.norm1.weight blocks.10.norm1.weight 0.626
blocks.5.norm1.weight blocks.11.norm1.weight 0.557
blocks.6.norm1.weight blocks.7.norm1.weight 0.900
blocks.6.norm1.weight blocks.8.norm1.weight 0.859
blocks.6.norm1.weight blocks.9.norm1.weight 0.794
blocks.6.norm1.weight blocks.10.norm1.weight 0.738
blocks.6.norm1.weight blocks.11.norm1.weight 0.694
blocks.6.norm1.weight blocks.12.norm1.weight 0.532
blocks.6.norm1.weight blocks.13.norm1.weight 0.543
blocks.7.norm1.weight blocks.8.norm1.weight 0.939
blocks.7.norm1.weight blocks.9.norm1.weight 0.862
blocks.7.norm1.weight blocks.10.norm1.weight 0.791
blocks.7.norm1.weight blocks.11.norm1.weight 0.728
blocks.7.norm1.weight blocks.12.norm1.weight 0.516
blocks.7.norm1.weight blocks.13.norm1.weight 0.550
blocks.8.norm1.weight blocks.9.norm1.weight 0.906
blocks.8.norm1.weight blocks.10.norm1.weight 0.835
blocks.8.norm1.weight blocks.11.norm1.weight 0.783
blocks.8.norm1.weight blocks.12.norm1.weight 0.574
blocks.8.norm1.weight blocks.13.norm1.weight 0.584
blocks.9.norm1.weight blocks.10.norm1.weight 0.898
blocks.9.norm1.weight blocks.11.norm1.weight 0.865
blocks.9.norm1.weight blocks.12.norm1.weight 0.706
blocks.9.norm1.weight blocks.13.norm1.weight 0.712
blocks.9.norm1.weight blocks.14.norm1.weight 0.544
blocks.10.norm1.weight blocks.11.norm1.weight 0.880
blocks.10.norm1.weight blocks.12.norm1.weight 0.789
blocks.10.norm1.weight blocks.13.norm1.weight 0.786
blocks.10.norm1.weight blocks.14.norm1.weight 0.625
blocks.11.norm1.weight blocks.12.norm1.weight 0.836
blocks.11.norm1.weight blocks.13.norm1.weight 0.826
blocks.11.norm1.weight blocks.14.norm1.weight 0.674
blocks.12.norm1.weight blocks.13.norm1.weight 0.889
blocks.12.norm1.weight blocks.14.norm1.weight 0.744
blocks.13.norm1.weight blocks.14.norm1.weight 0.735
blocks.4.norm1.bias blocks.5.norm1.bias 0.870
blocks.4.norm1.bias blocks.6.norm1.bias 0.787
blocks.4.norm1.bias blocks.7.norm1.bias 0.669
blocks.4.norm1.bias blocks.8.norm1.bias 0.624
blocks.4.norm1.bias blocks.9.norm1.bias 0.548
blocks.5.norm1.bias blocks.6.norm1.bias 0.930
blocks.5.norm1.bias blocks.7.norm1.bias 0.837
blocks.5.norm1.bias blocks.8.norm1.bias 0.769
blocks.5.norm1.bias blocks.9.norm1.bias 0.665
blocks.5.norm1.bias blocks.10.norm1.bias 0.540
blocks.5.norm1.bias blocks.11.norm1.bias 0.526
blocks.6.norm1.bias blocks.7.norm1.bias 0.912
blocks.6.norm1.bias blocks.8.norm1.bias 0.832
blocks.6.norm1.bias blocks.9.norm1.bias 0.730
blocks.6.norm1.bias blocks.10.norm1.bias 0.596
blocks.6.norm1.bias blocks.11.norm1.bias 0.582
blocks.6.norm1.bias blocks.13.norm1.bias 0.534
blocks.6.norm1.bias blocks.14.norm1.bias 0.518
blocks.7.norm1.bias blocks.8.norm1.bias 0.921
blocks.7.norm1.bias blocks.9.norm1.bias 0.823
blocks.7.norm1.bias blocks.10.norm1.bias 0.717
blocks.7.norm1.bias blocks.11.norm1.bias 0.682
blocks.7.norm1.bias blocks.12.norm1.bias 0.585
blocks.7.norm1.bias blocks.13.norm1.bias 0.593
blocks.7.norm1.bias blocks.14.norm1.bias 0.574
blocks.8.norm1.bias blocks.9.norm1.bias 0.934
blocks.8.norm1.bias blocks.10.norm1.bias 0.857
blocks.8.norm1.bias blocks.11.norm1.bias 0.824
blocks.8.norm1.bias blocks.12.norm1.bias 0.737
blocks.8.norm1.bias blocks.13.norm1.bias 0.720
blocks.8.norm1.bias blocks.14.norm1.bias 0.709
blocks.9.norm1.bias blocks.10.norm1.bias 0.924
blocks.9.norm1.bias blocks.11.norm1.bias 0.930
blocks.9.norm1.bias blocks.12.norm1.bias 0.861
blocks.9.norm1.bias blocks.13.norm1.bias 0.818
blocks.9.norm1.bias blocks.14.norm1.bias 0.806
blocks.10.norm1.bias blocks.11.norm1.bias 0.922
blocks.10.norm1.bias blocks.12.norm1.bias 0.905
blocks.10.norm1.bias blocks.13.norm1.bias 0.790
blocks.10.norm1.bias blocks.14.norm1.bias 0.794
blocks.11.norm1.bias blocks.12.norm1.bias 0.960
blocks.11.norm1.bias blocks.13.norm1.bias 0.922
blocks.11.norm1.bias blocks.14.norm1.bias 0.912
blocks.12.norm1.bias blocks.13.norm1.bias 0.931
blocks.12.norm1.bias blocks.14.norm1.bias 0.927
blocks.13.norm1.bias blocks.14.norm1.bias 0.964
blocks.14.norm2.weight blocks.15.norm2.weight 0.897
blocks.14.norm2.bias blocks.15.norm2.bias 0.641
blocks.14.attn.project.0.bias blocks.15.attn.project.0.bias 0.871
blocks.14.mlp.3.bias blocks.15.mlp.3.bias 0.919
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=220)
for b in range(3,14):
    x=W[f'blocks.{b}.mlp.3.bias']
    print(b, x[[101,381,336,334,0,2,16]], 'top',np.argsort(-np.abs(x))[:6], np.sort(np.abs(x))[::-1][:6])
```

<details><summary>Sandbox output of code run 13 (1,328 characters)</summary>

```
3 [ 3.714  3.171 -0.53  -0.146 -0.166 -0.035  0.125] top [101 381 290 190 139 301] [3.714 3.171 0.637 0.631 0.629 0.599]
4 [ 3.862  1.588 -0.386 -0.021 -0.147 -0.193  0.158] top [101 381 205  71 370  94] [3.862 1.588 0.576 0.51  0.455 0.444]
5 [ 3.468  1.1   -0.292 -0.138 -0.119 -0.033  0.118] top [101 381  67 322 248 190] [3.468 1.1   0.434 0.425 0.424 0.411]
6 [ 3.997  1.424 -0.461 -0.032 -0.187 -0.035  0.258] top [101 381 336   8 243 297] [3.997 1.424 0.461 0.418 0.417 0.401]
7 [ 4.372  1.529 -0.598 -0.143 -0.293 -0.15   0.268] top [101 381 336 180   8 297] [4.372 1.529 0.598 0.436 0.426 0.394]
8 [ 4.181  1.377 -0.404 -0.162 -0.405  0.103  0.384] top [101 381   0 336  16 318] [4.181 1.377 0.405 0.404 0.384 0.363]
9 [ 4.145  1.439 -0.44  -0.009 -0.2    0.102  0.334] top [101 381 336 263   8 243] [4.145 1.439 0.44  0.383 0.36  0.358]
10 [ 5.556  1.735 -0.287  0.194 -0.144  0.631  0.357] top [101 381   2 339 142 165] [5.556 1.735 0.631 0.483 0.48  0.476]
11 [ 6.003  1.746 -0.468  0.501 -0.047  0.511  0.598] top [101 381  16 180 307   2] [6.003 1.746 0.598 0.583 0.55  0.511]
12 [ 6.437  1.949 -0.348  0.753 -0.042  0.324  0.39 ] top [101 381 339 334 144  96] [6.437 1.949 1.085 0.753 0.602 0.599]
13 [2.61  0.814 0.205 1.39  0.27  0.317 0.33 ] top [101 334 381   8  94 253] [2.61  1.39  0.814 0.788 0.756 0.717]
```

</details>

### Turn 14 · model

```python
import numpy as np
from scipy.stats import spearmanr
for b in range(3,14):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight']; b0=W[p+'mlp.0.bias']; m3=W[p+'mlp.3.weight']
    r=m3[101]; r2=m3[381]
    print(b,'|m3[101]| max %.2f'%np.abs(r).max(),'corr r,b0 %.2f'%spearmanr(r,b0)[0],'corr |r|,m0norm %.2f'%spearmanr(np.abs(r),np.linalg.norm(m0,axis=1))[0],
          'r101~r381 %.2f'%np.corrcoef(r,r2)[0,1], 'n2w[101] %.3f n2b %.3f'%(W[p+'norm2.weight'][101],W[p+'norm2.bias'][101]),
          'm0col101 norm %.2f'%np.linalg.norm(m0[:,101]))
```

<details><summary>Sandbox output of code run 14 (1,301 characters)</summary>

```
3 |m3[101]| max 1.06 corr r,b0 -0.35 corr |r|,m0norm 0.11 r101~r381 0.82 n2w[101] 0.246 n2b -0.714 m0col101 norm 3.67
4 |m3[101]| max 1.54 corr r,b0 0.12 corr |r|,m0norm 0.08 r101~r381 0.87 n2w[101] 0.147 n2b -0.796 m0col101 norm 3.30
5 |m3[101]| max 2.64 corr r,b0 0.31 corr |r|,m0norm 0.03 r101~r381 0.85 n2w[101] 0.114 n2b -0.838 m0col101 norm 3.25
6 |m3[101]| max 2.96 corr r,b0 0.41 corr |r|,m0norm -0.07 r101~r381 0.74 n2w[101] 0.096 n2b -0.841 m0col101 norm 3.24
7 |m3[101]| max 2.86 corr r,b0 0.50 corr |r|,m0norm -0.13 r101~r381 0.67 n2w[101] 0.124 n2b -1.182 m0col101 norm 3.18
8 |m3[101]| max 2.88 corr r,b0 0.38 corr |r|,m0norm -0.15 r101~r381 0.60 n2w[101] 0.116 n2b -1.165 m0col101 norm 2.98
9 |m3[101]| max 2.85 corr r,b0 0.36 corr |r|,m0norm -0.27 r101~r381 0.61 n2w[101] 0.028 n2b -0.380 m0col101 norm 2.65
10 |m3[101]| max 2.43 corr r,b0 0.32 corr |r|,m0norm -0.28 r101~r381 0.47 n2w[101] 0.092 n2b -1.494 m0col101 norm 2.84
11 |m3[101]| max 2.47 corr r,b0 0.29 corr |r|,m0norm -0.30 r101~r381 0.48 n2w[101] 0.040 n2b -1.125 m0col101 norm 2.86
12 |m3[101]| max 2.81 corr r,b0 0.21 corr |r|,m0norm -0.17 r101~r381 0.45 n2w[101] -0.012 n2b -0.854 m0col101 norm 2.68
13 |m3[101]| max 2.81 corr r,b0 0.25 corr |r|,m0norm -0.16 r101~r381 0.56 n2w[101] 0.025 n2b -1.326 m0col101 norm 3.28
```

</details>

### Turn 15 · model

```python
import numpy as np
from scipy.stats import spearmanr
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'
    h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    Rv=np.linalg.norm(qkv[2*d:],axis=1)
    bv=W[p+'attn.qkv.bias'][2*d:]
    pc=np.linalg.norm(W[p+'attn.project.0.weight'],axis=0)
    nwv=np.abs(W[p+'attn.pool_v.norm_act.0.weight']); nbv=W[p+'attn.pool_v.norm_act.0.bias']
    pcm=pc.reshape(h,96)
    cross=np.corrcoef(pcm).mean() if h>1 else np.nan
    print(b,'Rv~pc %.2f'%spearmanr(Rv,pc)[0],'nwv~pc(mean heads) %.2f'%spearmanr(nwv,pcm.mean(0))[0],
          'pc cross-head corr %.2f'%cross, 'proj@nbv vs bias: %.2f'%np.corrcoef(W[p+'attn.project.0.weight']@np.tile(nbv,h),W[p+'attn.project.0.bias'])[0,1])
```

<details><summary>Sandbox output of code run 15 (1,369 characters)</summary>

```
0 Rv~pc 0.28 nwv~pc(mean heads) -0.09 pc cross-head corr nan proj@nbv vs bias: 0.67
1 Rv~pc 0.30 nwv~pc(mean heads) -0.21 pc cross-head corr 0.60 proj@nbv vs bias: 0.25
2 Rv~pc 0.22 nwv~pc(mean heads) -0.18 pc cross-head corr 0.41 proj@nbv vs bias: 0.53
3 Rv~pc 0.19 nwv~pc(mean heads) -0.24 pc cross-head corr 0.49 proj@nbv vs bias: -0.17
4 Rv~pc 0.19 nwv~pc(mean heads) -0.50 pc cross-head corr 0.56 proj@nbv vs bias: -0.05
5 Rv~pc 0.29 nwv~pc(mean heads) -0.38 pc cross-head corr 0.80 proj@nbv vs bias: 0.11
6 Rv~pc 0.37 nwv~pc(mean heads) -0.38 pc cross-head corr 0.61 proj@nbv vs bias: 0.23
7 Rv~pc 0.21 nwv~pc(mean heads) -0.43 pc cross-head corr 0.65 proj@nbv vs bias: 0.16
8 Rv~pc 0.35 nwv~pc(mean heads) -0.11 pc cross-head corr 0.61 proj@nbv vs bias: 0.20
9 Rv~pc 0.48 nwv~pc(mean heads) -0.23 pc cross-head corr 0.74 proj@nbv vs bias: 0.26
10 Rv~pc 0.52 nwv~pc(mean heads) -0.17 pc cross-head corr 0.75 proj@nbv vs bias: 0.38
11 Rv~pc 0.56 nwv~pc(mean heads) -0.23 pc cross-head corr 0.64 proj@nbv vs bias: 0.20
12 Rv~pc 0.69 nwv~pc(mean heads) -0.01 pc cross-head corr 0.45 proj@nbv vs bias: -0.05
13 Rv~pc 0.57 nwv~pc(mean heads) -0.17 pc cross-head corr 0.56 proj@nbv vs bias: 0.30
14 Rv~pc 0.51 nwv~pc(mean heads) -0.30 pc cross-head corr 0.51 proj@nbv vs bias: 0.27
15 Rv~pc 0.66 nwv~pc(mean heads) -0.41 pc cross-head corr 0.63 proj@nbv vs bias: -0.21
```

</details>

### Turn 16 · model

```python
import numpy as np
for b in range(16):
    for a in 'hwt':
        x=W[f'blocks.{b}.attn.rel_pos_{a}']
        r=np.linalg.norm(x,axis=1)
        small=np.where(r<0.01)[0]
        print(b,a,x.shape[0],'small rows:',small.tolist() if len(small)<40 else (len(small),small[:5],small[-5:]))
```

<details><summary>Sandbox output of code run 16 (1,338 characters)</summary>

```
0 h 111 small rows: [104, 105, 106, 107, 108, 109, 110]
0 w 111 small rows: [104, 105, 106, 107, 108, 109, 110]
0 t 15 small rows: []
1 h 55 small rows: [54]
1 w 55 small rows: [54]
1 t 15 small rows: []
2 h 55 small rows: [52, 53, 54]
2 w 55 small rows: [52, 53, 54]
2 t 15 small rows: []
3 h 27 small rows: []
3 w 27 small rows: []
3 t 15 small rows: []
4 h 27 small rows: [26]
4 w 27 small rows: [26]
4 t 15 small rows: []
5 h 27 small rows: [26]
5 w 27 small rows: [26]
5 t 15 small rows: []
6 h 27 small rows: [26]
6 w 27 small rows: [26]
6 t 15 small rows: []
7 h 27 small rows: [26]
7 w 27 small rows: [26]
7 t 15 small rows: []
8 h 27 small rows: [26]
8 w 27 small rows: [26]
8 t 15 small rows: []
9 h 27 small rows: [26]
9 w 27 small rows: [26]
9 t 15 small rows: []
10 h 27 small rows: [26]
10 w 27 small rows: [26]
10 t 15 small rows: []
11 h 27 small rows: [26]
11 w 27 small rows: [26]
11 t 15 small rows: []
12 h 27 small rows: [26]
12 w 27 small rows: [26]
12 t 15 small rows: []
13 h 27 small rows: [26]
13 w 27 small rows: [26]
13 t 15 small rows: []
14 h 27 small rows: [26]
14 w 27 small rows: [26]
14 t 15 small rows: []
15 h 13 small rows: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
15 w 13 small rows: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
15 t 15 small rows: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
```

</details>

### Turn 17 · model

```python
import numpy as np
for b in range(15):
    out=[]
    for a in 'hwt':
        x=W[f'blocks.{b}.attn.rel_pos_{a}']
        r=np.linalg.norm(x,axis=1); x=x[r>0.01]
        xc=x-x.mean(0)
        c=[np.corrcoef(xc[i],xc[i+1])[0,1] for i in range(len(x)-1)]
        out.append('%s adj %.2f min %.2f'%(a,np.mean(c),np.min(c)))
    # h vs w similarity
    h=W[f'blocks.{b}.attn.rel_pos_h'];w=W[f'blocks.{b}.attn.rel_pos_w']
    out.append('h~w %.2f h~flip(w) %.2f'%(np.corrcoef(h.ravel(),w.ravel())[0,1],np.corrcoef(h.ravel(),w[::-1].ravel())[0,1]))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 17 (1,407 characters)</summary>

```
0 h adj -0.05 min -0.37 | w adj -0.06 min -0.58 | t adj 0.20 min -0.03 | h~w 0.25 h~flip(w) -0.06
1 h adj 0.32 min -0.15 | w adj 0.29 min -0.05 | t adj 0.32 min -0.09 | h~w 0.18 h~flip(w) 0.19
2 h adj 0.15 min -0.26 | w adj 0.12 min -0.30 | t adj 0.25 min -0.07 | h~w 0.24 h~flip(w) 0.10
3 h adj 0.64 min -0.08 | w adj 0.61 min 0.03 | t adj 0.39 min -0.06 | h~w 0.25 h~flip(w) 0.19
4 h adj 0.43 min -0.03 | w adj 0.54 min 0.14 | t adj 0.32 min 0.11 | h~w 0.07 h~flip(w) 0.05
5 h adj 0.66 min 0.12 | w adj 0.56 min 0.27 | t adj 0.50 min 0.26 | h~w 0.11 h~flip(w) 0.05
6 h adj 0.68 min 0.38 | w adj 0.68 min 0.23 | t adj 0.33 min -0.08 | h~w 0.17 h~flip(w) 0.16
7 h adj 0.73 min 0.44 | w adj 0.72 min 0.44 | t adj 0.46 min 0.13 | h~w -0.04 h~flip(w) -0.06
8 h adj 0.73 min 0.54 | w adj 0.72 min 0.48 | t adj 0.48 min 0.16 | h~w 0.20 h~flip(w) 0.18
9 h adj 0.61 min 0.29 | w adj 0.68 min 0.49 | t adj 0.62 min 0.33 | h~w 0.06 h~flip(w) 0.05
10 h adj 0.61 min 0.04 | w adj 0.57 min 0.30 | t adj 0.46 min 0.32 | h~w 0.21 h~flip(w) 0.23
11 h adj 0.44 min 0.13 | w adj 0.63 min 0.30 | t adj 0.27 min 0.03 | h~w 0.05 h~flip(w) 0.03
12 h adj 0.34 min 0.01 | w adj 0.39 min 0.05 | t adj 0.07 min -0.58 | h~w 0.26 h~flip(w) 0.19
13 h adj 0.29 min 0.01 | w adj 0.35 min -0.06 | t adj 0.24 min -0.12 | h~w 0.20 h~flip(w) 0.18
14 h adj 0.58 min 0.25 | w adj 0.48 min 0.18 | t adj 0.26 min -0.18 | h~w 0.27 h~flip(w) 0.19
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=220)
for b in range(3,15):
    x=W[f'blocks.{b}.attn.rel_pos_t']; xc=x-x.mean(0)
    C=np.corrcoef(xc)
    print(b,'adj',np.array([C[i,i+1] for i in range(14)]),'norms',np.linalg.norm(x,axis=1))
```

<details><summary>Sandbox output of code run 18 (2,007 characters)</summary>

```
3 adj [ 0.02  0.22  0.53  0.61  0.78  0.5  -0.06  0.19  0.3   0.59  0.58  0.68  0.4   0.13] norms [0.79 0.78 0.92 1.07 1.   1.23 1.32 2.37 1.11 1.2  0.99 0.97 0.92 0.88 0.82]
4 adj [0.29 0.3  0.15 0.45 0.57 0.28 0.14 0.26 0.22 0.43 0.31 0.53 0.39 0.11] norms [0.86 0.97 0.88 0.98 0.93 1.2  1.32 2.01 1.19 1.21 0.96 1.13 0.96 0.96 0.73]
5 adj [0.32 0.54 0.73 0.62 0.58 0.36 0.26 0.4  0.42 0.62 0.7  0.72 0.49 0.26] norms [0.98 0.98 1.12 0.95 1.12 1.24 1.67 2.17 1.57 1.26 1.03 1.07 1.13 0.85 0.73]
6 adj [ 0.34  0.48  0.26  0.32  0.46  0.32  0.18 -0.08  0.17  0.5   0.55  0.44  0.43  0.2 ] norms [0.77 0.86 0.87 0.85 0.88 1.05 1.61 1.69 1.55 0.99 0.79 0.81 0.83 0.78 0.7 ]
7 adj [0.44 0.62 0.51 0.26 0.37 0.6  0.41 0.37 0.62 0.13 0.61 0.52 0.61 0.38] norms [1.12 1.32 1.34 1.32 1.15 1.2  1.45 1.7  1.56 1.18 1.2  1.35 1.32 1.41 1.21]
8 adj [0.16 0.45 0.66 0.37 0.51 0.68 0.37 0.5  0.42 0.49 0.57 0.62 0.59 0.35] norms [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89]
9 adj [0.33 0.71 0.7  0.76 0.71 0.57 0.57 0.65 0.56 0.58 0.7  0.76 0.65 0.38] norms [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
10 adj [0.34 0.48 0.56 0.43 0.43 0.32 0.4  0.58 0.47 0.43 0.52 0.46 0.67 0.34] norms [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
11 adj [0.03 0.2  0.2  0.03 0.37 0.56 0.45 0.2  0.25 0.34 0.2  0.41 0.46 0.03] norms [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
12 adj [-0.16  0.13  0.15  0.22  0.19  0.33 -0.3   0.15  0.2   0.15  0.21  0.03  0.28 -0.58] norms [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
13 adj [-0.12  0.25  0.36  0.36  0.05  0.47  0.24  0.24  0.31  0.24  0.22  0.36  0.35  0.07] norms [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
14 adj [-0.13 -0.18  0.37  0.54  0.42  0.48  0.42  0.21  0.02  0.36  0.27  0.46  0.19  0.19] norms [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
```

</details>

### Turn 19 · model

```python
import numpy as np
rng=np.random.default_rng(0)
def pair_stat(A,B):
    # A: (n,d) rows, B: (n,d) rows; cos between matched rows vs shuffled
    An=A/np.linalg.norm(A,axis=1,keepdims=True); Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
    m=(An*Bn).sum(1)
    base=[(An*Bn[rng.permutation(len(B))]).sum(1).mean() for _ in range(20)]
    return m.mean(), np.std(base)
for b in range(16):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight']; m3=W[p+'mlp.3.weight']
    if m0.shape[1]==m3.shape[0]:
        s,sd=pair_stat(m0*W[p+'norm2.weight'],m3.T)
        print(b,'mlp in/out cos %.4f (null sd %.4f) z=%.1f'%(s,sd,s/sd))
```

<details><summary>Sandbox output of code run 19 (790 characters)</summary>

```
0 mlp in/out cos -0.3856 (null sd 0.0074) z=-52.0
1 mlp in/out cos -0.0906 (null sd 0.0036) z=-25.5
2 mlp in/out cos -0.1877 (null sd 0.0029) z=-64.3
3 mlp in/out cos -0.0487 (null sd 0.0013) z=-37.4
4 mlp in/out cos -0.0427 (null sd 0.0016) z=-26.8
5 mlp in/out cos -0.0114 (null sd 0.0013) z=-8.7
6 mlp in/out cos 0.0278 (null sd 0.0011) z=25.0
7 mlp in/out cos 0.0503 (null sd 0.0011) z=44.4
8 mlp in/out cos 0.0641 (null sd 0.0014) z=47.0
9 mlp in/out cos 0.0837 (null sd 0.0014) z=60.0
10 mlp in/out cos 0.0947 (null sd 0.0014) z=66.1
11 mlp in/out cos 0.1272 (null sd 0.0012) z=104.4
12 mlp in/out cos 0.1585 (null sd 0.0012) z=132.6
13 mlp in/out cos 0.1804 (null sd 0.0012) z=146.3
14 mlp in/out cos 0.0403 (null sd 0.0010) z=39.5
15 mlp in/out cos -0.0199 (null sd 0.0011) z=-17.6
```

</details>

### Turn 20 · model

```python
import numpy as np
rng=np.random.default_rng(0)
heads={0:1,1:2,2:2,14:8,15:8}
def cosm(A,B):
    An=A/np.linalg.norm(A,axis=1,keepdims=True); Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (An*Bn).sum(1)
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    Q,K,V=qkv[:d],qkv[d:2*d],qkv[2*d:]
    pr=W[p+'attn.project.0.weight']
    qk=cosm(Q,K); 
    qk_null=np.mean([cosm(Q,K[rng.permutation(d)]).mean() for _ in range(10)])
    # per-head qk mean
    qkh=qk.reshape(h,96).mean(1)
    s='%d qk cos mean %.3f (null %.3f) per-head %s'%(b,qk.mean(),qk_null,np.round(qkh,3))
    if pr.shape[0]==qkv.shape[1]:
        vo=cosm(V,pr.T); vo_null=np.mean([cosm(V,pr.T[rng.permutation(d)]).mean() for _ in range(10)])
        s+=' | vo cos %.3f (null %.3f) per-head %s'%(vo.mean(),vo_null,np.round(vo.reshape(h,96).mean(1),3))
    print(s)
```

<details><summary>Sandbox output of code run 20 (2,024 characters)</summary>

```
0 qk cos mean 0.058 (null 0.001) per-head [0.058] | vo cos -0.090 (null 0.003) per-head [-0.09]
1 qk cos mean 0.015 (null 0.001) per-head [0.004 0.026]
2 qk cos mean 0.015 (null 0.000) per-head [0.014 0.015] | vo cos -0.008 (null 0.001) per-head [-0.027  0.011]
3 qk cos mean 0.017 (null 0.001) per-head [0.01  0.027 0.012 0.017]
4 qk cos mean 0.003 (null 0.001) per-head [-0.013  0.001  0.004  0.021] | vo cos -0.005 (null -0.001) per-head [-0.024 -0.006  0.006  0.003]
5 qk cos mean 0.029 (null 0.000) per-head [0.027 0.037 0.035 0.016] | vo cos -0.025 (null 0.000) per-head [-0.013 -0.042 -0.03  -0.013]
6 qk cos mean 0.007 (null 0.001) per-head [ 0.008  0.021  0.004 -0.003] | vo cos -0.028 (null -0.001) per-head [-0.055  0.006 -0.01  -0.052]
7 qk cos mean -0.000 (null -0.000) per-head [ 0.007  0.002 -0.011  0.001] | vo cos -0.029 (null -0.001) per-head [-0.03  -0.035 -0.042 -0.008]
8 qk cos mean 0.003 (null 0.001) per-head [ 0.01  -0.015 -0.001  0.019] | vo cos 0.005 (null -0.001) per-head [ 0.013 -0.004 -0.013  0.023]
9 qk cos mean 0.012 (null 0.001) per-head [0.009 0.011 0.008 0.018] | vo cos -0.068 (null -0.001) per-head [-0.078 -0.065 -0.054 -0.077]
10 qk cos mean -0.006 (null -0.001) per-head [-0.005 -0.009  0.007 -0.015] | vo cos -0.002 (null -0.000) per-head [-0.012  0.013  0.006 -0.016]
11 qk cos mean 0.011 (null 0.000) per-head [ 0.033 -0.011  0.015  0.009] | vo cos 0.004 (null -0.000) per-head [-0.01  -0.059  0.049  0.035]
12 qk cos mean 0.010 (null -0.000) per-head [ 0.01  -0.004  0.029  0.007] | vo cos 0.021 (null 0.001) per-head [ 0.02   0.036 -0.006  0.035]
13 qk cos mean 0.016 (null 0.001) per-head [0.013 0.032 0.017 0.004] | vo cos -0.008 (null 0.000) per-head [-0.029 -0.008  0.001  0.003]
14 qk cos mean 0.014 (null -0.001) per-head [ 0.019  0.007  0.02  -0.     0.014  0.027  0.012  0.019]
15 qk cos mean 0.044 (null -0.001) per-head [0.052 0.049 0.047 0.03  0.046 0.038 0.05  0.039] | vo cos -0.154 (null -0.000) per-head [-0.134 -0.158 -0.156 -0.156 -0.158 -0.155 -0.181 -0.138]
```

</details>

### Turn 21 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def cosm(A,B):
    An=A/np.linalg.norm(A,axis=1,keepdims=True); Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (An*Bn).sum(1)
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    Q,K=qkv[:d],qkv[d:2*d]
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    s=np.tile(np.sign(sq*sk),h)
    c=cosm(Q,K)*s
    print(b,'signed qk cos %.3f'%c.mean(), np.round(c.reshape(h,96).mean(1),3), 'frac pos %.2f'%(c>0).mean())
```

<details><summary>Sandbox output of code run 21 (931 characters)</summary>

```
0 signed qk cos 0.016 [0.016] frac pos 0.55
1 signed qk cos 0.121 [-0.006  0.248] frac pos 0.58
2 signed qk cos 0.121 [0.103 0.139] frac pos 0.72
3 signed qk cos 0.160 [0.212 0.152 0.146 0.131] frac pos 0.65
4 signed qk cos 0.118 [0.135 0.105 0.138 0.096] frac pos 0.58
5 signed qk cos 0.087 [0.087 0.087 0.102 0.072] frac pos 0.61
6 signed qk cos 0.022 [ 0.04   0.09   0.066 -0.109] frac pos 0.49
7 signed qk cos 0.060 [0.056 0.055 0.013 0.114] frac pos 0.57
8 signed qk cos 0.039 [0.009 0.054 0.029 0.063] frac pos 0.52
9 signed qk cos 0.030 [0.024 0.024 0.035 0.038] frac pos 0.57
10 signed qk cos 0.014 [ 0.039  0.022 -0.026  0.021] frac pos 0.54
11 signed qk cos 0.020 [0.003 0.032 0.017 0.026] frac pos 0.56
12 signed qk cos 0.009 [ 0.009 -0.004  0.013  0.018] frac pos 0.58
13 signed qk cos 0.034 [0.051 0.036 0.038 0.012] frac pos 0.58
14 signed qk cos 0.023 [0.022 0.032 0.018 0.018 0.015 0.026 0.027 0.023] frac pos 0.53
```

</details>

### Turn 22 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def cosm(A,B):
    An=A/np.linalg.norm(A,axis=1,keepdims=True); Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (An*Bn).sum(1)
for b in [1,5,6,7]:
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    Q,K,V=qkv[:d],qkv[d:2*d],qkv[2*d:]
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    s=np.sign(sq*sk)
    M=np.zeros((h,h))
    for i in range(h):
        for j in range(h):
            M[i,j]=(cosm(Q[i*96:(i+1)*96],K[j*96:(j+1)*96])*s).mean()
    print(b);print(np.round(M,3))
    # also subspace overlap between head subspaces
    O=np.zeros((h,h))
    for i in range(h):
        for j in range(h):
            Uq=np.linalg.svd(Q[i*96:(i+1)*96].T,full_matrices=False)[0][:,:20]
            Uk=np.linalg.svd(K[j*96:(j+1)*96].T,full_matrices=False)[0][:,:20]
            O[i,j]=np.linalg.norm(Uq.T@Uk)**2/20
    print(np.round(O,3))
```

<details><summary>Sandbox output of code run 22 (776 characters)</summary>

```
1
[[-0.006  0.008]
 [ 0.04   0.248]]
[[0.58  0.495]
 [0.45  0.587]]
5
[[ 0.087  0.004  0.007  0.004]
 [ 0.004  0.087  0.002  0.007]
 [-0.002  0.015  0.102 -0.01 ]
 [ 0.014  0.011  0.009  0.072]]
[[0.239 0.168 0.136 0.186]
 [0.179 0.272 0.159 0.177]
 [0.16  0.176 0.202 0.155]
 [0.175 0.17  0.126 0.205]]
6
[[ 0.04   0.002  0.003  0.007]
 [-0.005  0.09   0.009 -0.   ]
 [ 0.001  0.006  0.066  0.001]
 [-0.015 -0.005  0.002 -0.109]]
[[0.181 0.121 0.148 0.158]
 [0.141 0.208 0.18  0.126]
 [0.14  0.158 0.171 0.128]
 [0.178 0.117 0.13  0.219]]
7
[[ 0.056  0.005 -0.008  0.004]
 [ 0.003  0.055 -0.006  0.012]
 [ 0.001 -0.01   0.013  0.006]
 [ 0.01   0.003 -0.01   0.114]]
[[0.201 0.177 0.145 0.151]
 [0.156 0.159 0.134 0.14 ]
 [0.157 0.165 0.158 0.144]
 [0.151 0.168 0.153 0.239]]
```

</details>

### Turn 23 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def cosm(A,B):
    An=A/np.linalg.norm(A,axis=1,keepdims=True); Bn=B/np.linalg.norm(B,axis=1,keepdims=True)
    return (An*Bn).sum(1)
for b in range(3,14):
    p=f'blocks.{b}.'; h=4
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    bb=W[p+'attn.qkv.bias']+W[p+'attn.qkv.weight']@W[p+'norm1.bias']
    Q,K=qkv[:d],qkv[d:2*d]
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    s=np.sign(sq*sk)
    c=cosm(Q,K)*np.tile(s,h)
    fp=[(c[i*96:(i+1)*96]>0).mean() for i in range(h)]
    bq=bb[:d].reshape(h,96); bk=bb[d:2*d].reshape(h,96); bv=bb[2*d:].reshape(h,96)
    # correlation of head biases across heads
    cq=np.corrcoef(bq); ck=np.corrcoef(bk)
    print(b,'fracpos',np.round(fp,2),'bq cross',np.round((cq.sum(1)-1)/3,2),'bk cross',np.round((ck.sum(1)-1)/3,2),
          'bq~bk per head',np.round([np.corrcoef(bq[i],bk[i])[0,1] for i in range(h)],2))
```

<details><summary>Sandbox output of code run 23 (1,517 characters)</summary>

```
3 fracpos [0.67 0.69 0.58 0.65] bq cross [0.06 0.08 0.3  0.24] bk cross [0.19 0.18 0.28 0.26] bq~bk per head [-0.04 -0.09  0.12  0.09]
4 fracpos [0.51 0.66 0.58 0.56] bq cross [0.08 0.21 0.03 0.27] bk cross [-0.02  0.13  0.15  0.17] bq~bk per head [0.07 0.11 0.31 0.18]
5 fracpos [0.61 0.57 0.59 0.67] bq cross [0.29 0.15 0.38 0.29] bk cross [0.49 0.38 0.46 0.33] bq~bk per head [0.14 0.14 0.03 0.13]
6 fracpos [0.5  0.52 0.51 0.42] bq cross [-0.04 -0.1   0.02 -0.04] bk cross [ 0.15  0.13  0.03 -0.15] bq~bk per head [-0.04 -0.25 -0.08 -0.09]
7 fracpos [0.54 0.58 0.52 0.65] bq cross [0.12 0.2  0.25 0.09] bk cross [0.31 0.27 0.23 0.23] bq~bk per head [ 0.04 -0.04  0.14  0.12]
8 fracpos [0.5  0.54 0.49 0.55] bq cross [ 0.03 -0.1  -0.03 -0.15] bk cross [0.24 0.31 0.31 0.33] bq~bk per head [ 0.12 -0.34  0.15  0.19]
9 fracpos [0.56 0.53 0.6  0.59] bq cross [-0.15  0.1   0.21  0.13] bk cross [0.14 0.26 0.3  0.3 ] bq~bk per head [0.09 0.26 0.36 0.38]
10 fracpos [0.61 0.5  0.5  0.56] bq cross [0.34 0.32 0.21 0.29] bk cross [0.28 0.2  0.26 0.24] bq~bk per head [ 0.13 -0.05  0.11  0.08]
11 fracpos [0.52 0.56 0.54 0.6 ] bq cross [-0.   -0.14 -0.02  0.03] bk cross [ 0.09  0.12 -0.1   0.06] bq~bk per head [ 0.08 -0.14 -0.    0.22]
12 fracpos [0.54 0.54 0.6  0.65] bq cross [0.19 0.24 0.19 0.27] bk cross [ 0.08 -0.06  0.1  -0.12] bq~bk per head [-0.14 -0.03 -0.24  0.  ]
13 fracpos [0.55 0.56 0.61 0.58] bq cross [ 0.13  0.11  0.13 -0.03] bk cross [ 0.16  0.06  0.1  -0.  ] bq~bk per head [ 0.14 -0.01 -0.2  -0.04]
```

</details>

### Turn 24 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for b in [5,6,7]:
    p=f'blocks.{b}.'; h=4
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    bb=W[p+'attn.qkv.bias']
    for name,sl in [('q',slice(0,d)),('k',slice(d,2*d)),('v',slice(2*d,3*d))]:
        B=bb[sl].reshape(h,96)
        Wm=qkv[sl].reshape(h,96,-1)
        # per-head per-channel: row dot with mean residual direction (norm1 bias) & row mean
        rm=Wm.mean(2)
        G=np.array([[np.mean(cosm) for cosm in [ (Wm[i]*Wm[j]).sum(1)/np.linalg.norm(Wm[i],axis=1)/np.linalg.norm(Wm[j],axis=1)]] for i in range(h) for j in range(h)]).reshape(h,h)
        print(b,name,'bias corr\n',np.corrcoef(B),'\n rowmean corr\n',np.corrcoef(rm),'\n matched-channel row cos\n',G)
```

<details><summary>Sandbox output of code run 24 (3,321 characters)</summary>

```
5 q bias corr
 [[ 1.   -0.25  0.37  0.35]
 [-0.25  1.   -0.17  0.13]
 [ 0.37 -0.17  1.    0.44]
 [ 0.35  0.13  0.44  1.  ]] 
 rowmean corr
 [[ 1.    0.11 -0.04  0.01]
 [ 0.11  1.    0.18  0.04]
 [-0.04  0.18  1.    0.14]
 [ 0.01  0.04  0.14  1.  ]] 
 matched-channel row cos
 [[1.   0.03 0.02 0.04]
 [0.03 1.   0.05 0.03]
 [0.02 0.05 1.   0.01]
 [0.04 0.03 0.01 1.  ]]
5 k bias corr
 [[1.   0.12 0.44 0.37]
 [0.12 1.   0.33 0.41]
 [0.44 0.33 1.   0.31]
 [0.37 0.41 0.31 1.  ]] 
 rowmean corr
 [[1.   0.1  0.25 0.01]
 [0.1  1.   0.32 0.06]
 [0.25 0.32 1.   0.16]
 [0.01 0.06 0.16 1.  ]] 
 matched-channel row cos
 [[1.   0.05 0.03 0.04]
 [0.05 1.   0.04 0.02]
 [0.03 0.04 1.   0.01]
 [0.04 0.02 0.01 1.  ]]
5 v bias corr
 [[1.   0.39 0.68 0.66]
 [0.39 1.   0.55 0.62]
 [0.68 0.55 1.   0.73]
 [0.66 0.62 0.73 1.  ]] 
 rowmean corr
 [[1.   0.2  0.27 0.04]
 [0.2  1.   0.13 0.05]
 [0.27 0.13 1.   0.1 ]
 [0.04 0.05 0.1  1.  ]] 
 matched-channel row cos
 [[1.   0.01 0.   0.01]
 [0.01 1.   0.   0.01]
 [0.   0.   1.   0.  ]
 [0.01 0.01 0.   1.  ]]
6 q bias corr
 [[ 1.   -0.11 -0.14  0.03]
 [-0.11  1.    0.04 -0.44]
 [-0.14  0.04  1.    0.29]
 [ 0.03 -0.44  0.29  1.  ]] 
 rowmean corr
 [[ 1.    0.28 -0.41  0.12]
 [ 0.28  1.   -0.2  -0.07]
 [-0.41 -0.2   1.   -0.01]
 [ 0.12 -0.07 -0.01  1.  ]] 
 matched-channel row cos
 [[ 1.    0.   -0.02 -0.03]
 [ 0.    1.    0.02 -0.01]
 [-0.02  0.02  1.   -0.01]
 [-0.03 -0.01 -0.01  1.  ]]
6 k bias corr
 [[ 1.    0.26  0.25  0.09]
 [ 0.26  1.    0.31  0.06]
 [ 0.25  0.31  1.   -0.16]
 [ 0.09  0.06 -0.16  1.  ]] 
 rowmean corr
 [[ 1.    0.12  0.24  0.36]
 [ 0.12  1.    0.22  0.18]
 [ 0.24  0.22  1.   -0.06]
 [ 0.36  0.18 -0.06  1.  ]] 
 matched-channel row cos
 [[ 1.    0.01 -0.01  0.  ]
 [ 0.01  1.    0.04  0.02]
 [-0.01  0.04  1.    0.  ]
 [ 0.    0.02  0.    1.  ]]
6 v bias corr
 [[ 1.    0.24 -0.64 -0.36]
 [ 0.24  1.   -0.33 -0.4 ]
 [-0.64 -0.33  1.    0.3 ]
 [-0.36 -0.4   0.3   1.  ]] 
 rowmean corr
 [[ 1.    0.06 -0.19  0.11]
 [ 0.06  1.    0.07 -0.2 ]
 [-0.19  0.07  1.   -0.  ]
 [ 0.11 -0.2  -0.    1.  ]] 
 matched-channel row cos
 [[ 1.    0.01 -0.01  0.01]
 [ 0.01  1.    0.01 -0.01]
 [-0.01  0.01  1.    0.02]
 [ 0.01 -0.01  0.02  1.  ]]
7 q bias corr
 [[ 1.    0.3  -0.04 -0.11]
 [ 0.3   1.    0.28 -0.28]
 [-0.04  0.28  1.    0.26]
 [-0.11 -0.28  0.26  1.  ]] 
 rowmean corr
 [[ 1.    0.15  0.05 -0.06]
 [ 0.15  1.    0.11  0.01]
 [ 0.05  0.11  1.    0.29]
 [-0.06  0.01  0.29  1.  ]] 
 matched-channel row cos
 [[ 1.   -0.    0.01  0.04]
 [-0.    1.   -0.01 -0.  ]
 [ 0.01 -0.01  1.   -0.01]
 [ 0.04 -0.   -0.01  1.  ]]
7 k bias corr
 [[ 1.    0.35  0.07  0.18]
 [ 0.35  1.    0.13 -0.01]
 [ 0.07  0.13  1.    0.03]
 [ 0.18 -0.01  0.03  1.  ]] 
 rowmean corr
 [[1.   0.32 0.19 0.31]
 [0.32 1.   0.25 0.06]
 [0.19 0.25 1.   0.29]
 [0.31 0.06 0.29 1.  ]] 
 matched-channel row cos
 [[1.   0.03 0.02 0.03]
 [0.03 1.   0.   0.02]
 [0.02 0.   1.   0.02]
 [0.03 0.02 0.02 1.  ]]
7 v bias corr
 [[ 1.   -0.36 -0.71  0.42]
 [-0.36  1.    0.43 -0.61]
 [-0.71  0.43  1.   -0.56]
 [ 0.42 -0.61 -0.56  1.  ]] 
 rowmean corr
 [[ 1.    0.04 -0.05  0.21]
 [ 0.04  1.   -0.05 -0.07]
 [-0.05 -0.05  1.   -0.06]
 [ 0.21 -0.07 -0.06  1.  ]] 
 matched-channel row cos
 [[ 1.   -0.01  0.    0.01]
 [-0.01  1.    0.    0.01]
 [ 0.    0.    1.   -0.01]
 [ 0.01  0.01 -0.01  1.  ]]
```

</details>

### Turn 25 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
nw=W['norm.weight']; nb=W['norm.bias']; H=W['head.1.weight']; hb=W['head.1.bias']
print('norm.w sorted low',np.sort(nw)[:10],'high',np.sort(nw)[-10:])
print('argsort low',np.argsort(nw)[:10])
from scipy.stats import spearmanr
cn=np.linalg.norm(H,axis=0)
print('headcol~nw',spearmanr(cn,nw)[0],'headcol~|nb|',spearmanr(cn,np.abs(nb))[0])
print('head col norm low',np.sort(cn)[:8],np.argsort(cn)[:8],'high',np.sort(cn)[-5:],np.argsort(cn)[-5:])
s=np.linalg.svd(H,compute_uv=False); print('head sv',s[:10],s[-10:])
print('head row norms',np.percentile(np.linalg.norm(H,axis=1),[0,5,50,95,100]))
print('corr hb, H@nb',np.corrcoef(hb,H@nb)[0,1])
for n in ['blocks.15.norm1.weight','blocks.15.norm2.weight','blocks.14.norm2.weight']:
    print(n,spearmanr(W[n],nw)[0])
print('outlier dims norm w', nw[[378,732,74,142]], nb[[378,732]])
```

<details><summary>Sandbox output of code run 25 (824 characters)</summary>

```
norm.w sorted low [0.031 0.161 0.18  0.201 0.202 0.208 0.208 0.209 0.212 0.212] high [0.336 0.337 0.337 0.338 0.339 0.342 0.342 0.343 0.346 0.354]
argsort low [378 732 394 522 373 305 442 631 235  82]
headcol~nw 0.8124447927598619 headcol~|nb| 0.044279385510568425
head col norm low [0.918 0.927 0.927 0.929 0.938 0.939 0.945 0.947] [471 305 479 551 449 532 253 135] high [1.185 1.185 1.186 1.186 1.551] [392  99 209 474 378]
head sv [5.503 5.461 5.098 4.965 4.82  4.743 4.65  4.571 4.486 4.47 ] [0.107 0.104 0.103 0.101 0.097 0.097 0.094 0.09  0.088 0.085]
head row norms [0.866 1.11  1.316 1.475 1.646]
corr hb, H@nb -0.2700458304731631
blocks.15.norm1.weight 0.43447006559595
blocks.15.norm2.weight 0.548800206799328
blocks.14.norm2.weight 0.5421464098127744
outlier dims norm w [0.031 0.161 0.243 0.256] [ 0.464 -0.147]
```

</details>

### Turn 26 · model

```python
import numpy as np
from scipy.stats import spearmanr
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    R={t:np.linalg.norm(qkv[i*d:(i+1)*d],axis=1).reshape(h,96).mean(0) for i,t in enumerate('qkv')}
    kn={t:np.linalg.norm(W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1),axis=1) for t in 'qkv'}
    nw={t:W[p+f'attn.pool_{t}.norm_act.0.weight'] for t in 'qkv'}
    M=np.array([[spearmanr(R[a],kn[c])[0] for c in 'qkv'] for a in 'qkv'])
    N=np.array([[spearmanr(np.abs(nw[a]),kn[c])[0] for c in 'qkv'] for a in 'qkv'])
    print(b,'R x kn',np.round(M,2).tolist(),' |nw| x kn',np.round(N,2).tolist())
```

<details><summary>Sandbox output of code run 26 (2,410 characters)</summary>

```
0 R x kn [[0.72, -0.17, 0.22], [0.08, 0.63, 0.03], [0.38, -0.1, 0.78]]  |nw| x kn [[-0.45, 0.1, -0.12], [-0.14, -0.08, -0.07], [-0.37, 0.29, -0.45]]
1 R x kn [[0.46, -0.21, 0.16], [-0.06, 0.63, 0.11], [0.21, -0.15, 0.76]]  |nw| x kn [[-0.26, -0.2, -0.32], [-0.18, -0.04, -0.19], [-0.39, 0.27, -0.46]]
2 R x kn [[0.59, -0.22, -0.16], [-0.18, 0.34, -0.11], [-0.06, -0.02, 0.22]]  |nw| x kn [[-0.13, -0.05, -0.1], [-0.08, -0.14, 0.16], [-0.02, 0.08, 0.15]]
3 R x kn [[0.51, -0.2, -0.34], [-0.15, 0.51, 0.04], [-0.04, 0.2, 0.78]]  |nw| x kn [[-0.1, 0.21, 0.61], [-0.0, -0.15, 0.2], [-0.1, -0.05, -0.66]]
4 R x kn [[0.6, 0.07, 0.0], [0.24, 0.34, -0.13], [-0.24, -0.12, 0.18]]  |nw| x kn [[-0.19, -0.46, -0.17], [0.21, 0.15, 0.01], [0.23, 0.26, -0.09]]
5 R x kn [[0.75, 0.24, -0.06], [0.29, 0.59, 0.17], [-0.01, 0.08, 0.48]]  |nw| x kn [[0.12, -0.43, -0.15], [0.21, 0.19, -0.04], [-0.12, 0.21, -0.43]]
6 R x kn [[0.66, -0.18, 0.2], [-0.03, 0.7, -0.11], [-0.04, -0.02, 0.21]]  |nw| x kn [[0.17, -0.47, -0.06], [-0.39, 0.26, -0.22], [-0.21, 0.19, -0.29]]
7 R x kn [[0.59, -0.11, -0.1], [-0.05, 0.66, -0.07], [0.09, -0.1, 0.54]]  |nw| x kn [[0.14, -0.25, -0.09], [-0.29, 0.03, 0.01], [-0.25, 0.04, -0.41]]
8 R x kn [[0.68, -0.34, 0.08], [-0.11, 0.61, -0.17], [0.05, -0.01, 0.66]]  |nw| x kn [[0.16, -0.34, -0.08], [-0.42, 0.38, -0.09], [-0.01, 0.02, -0.26]]
9 R x kn [[0.21, -0.33, -0.02], [-0.19, 0.72, -0.17], [0.11, -0.08, 0.68]]  |nw| x kn [[-0.18, -0.29, -0.03], [-0.06, 0.28, -0.06], [-0.32, 0.06, -0.46]]
10 R x kn [[0.25, -0.23, 0.15], [-0.02, 0.61, -0.18], [0.03, -0.06, 0.82]]  |nw| x kn [[-0.29, -0.43, 0.16], [0.1, 0.31, -0.11], [-0.1, 0.08, 0.02]]
11 R x kn [[0.19, -0.17, 0.07], [0.25, 0.74, 0.13], [0.13, -0.13, 0.63]]  |nw| x kn [[-0.3, -0.39, -0.04], [-0.14, 0.26, -0.11], [-0.31, 0.09, -0.45]]
12 R x kn [[0.59, -0.04, 0.1], [0.06, 0.75, -0.15], [0.11, -0.07, 0.74]]  |nw| x kn [[-0.15, -0.4, 0.12], [-0.33, -0.14, -0.23], [-0.27, 0.05, -0.03]]
13 R x kn [[0.38, -0.09, 0.06], [0.35, 0.83, 0.01], [0.03, -0.07, 0.88]]  |nw| x kn [[-0.54, -0.43, 0.15], [-0.15, -0.19, -0.12], [-0.09, 0.18, -0.02]]
14 R x kn [[-0.37, 0.09, -0.18], [0.22, 0.73, -0.03], [0.34, 0.01, 0.83]]  |nw| x kn [[-0.64, -0.56, -0.06], [0.34, -0.08, 0.1], [-0.19, -0.02, -0.77]]
15 R x kn [[-0.01, -0.05, 0.01], [-0.04, 0.5, -0.04], [-0.02, -0.1, 0.66]]  |nw| x kn [[0.04, -0.4, -0.04], [0.17, -0.28, -0.03], [-0.01, 0.15, -0.72]]
```

</details>

### Turn 27 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=qkv.shape[0]//3
    out=[]
    for i,t in enumerate('qkv'):
        Wt=qkv[i*d:(i+1)*d].reshape(h,96,-1); bt=bb[i*d:(i+1)*d].reshape(h,96)
        Rc=np.sqrt((Wt**2).sum((0,2)))   # weights only
        Rcb=np.sqrt((Wt**2).sum((0,2))+(bt**2).sum(0))
        kc=np.linalg.norm(W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1),axis=1)
        r=np.log(kc/Rc)
        out.append('%s logratio mean %.2f sd %.2f corr(log) %.2f'%(t,r.mean(),r.std(),np.corrcoef(np.log(kc),np.log(Rc))[0,1]))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 27 (2,267 characters)</summary>

```
0 q logratio mean -0.69 sd 0.17 corr(log) 0.73 | k logratio mean -0.66 sd 0.22 corr(log) 0.48 | v logratio mean -0.69 sd 0.15 corr(log) 0.74
1 q logratio mean -1.08 sd 0.16 corr(log) 0.37 | k logratio mean -1.09 sd 0.18 corr(log) 0.63 | v logratio mean -1.11 sd 0.17 corr(log) 0.77
2 q logratio mean -1.45 sd 0.15 corr(log) 0.51 | k logratio mean -1.38 sd 0.26 corr(log) -0.03 | v logratio mean -1.47 sd 0.21 corr(log) 0.22
3 q logratio mean -1.80 sd 0.21 corr(log) 0.40 | k logratio mean -1.83 sd 0.20 corr(log) 0.56 | v logratio mean -1.80 sd 0.14 corr(log) 0.75
4 q logratio mean -2.17 sd 0.19 corr(log) 0.45 | k logratio mean -2.17 sd 0.27 corr(log) -0.01 | v logratio mean -2.15 sd 0.21 corr(log) 0.35
5 q logratio mean -2.21 sd 0.19 corr(log) 0.76 | k logratio mean -2.25 sd 0.28 corr(log) 0.58 | v logratio mean -2.15 sd 0.14 corr(log) 0.40
6 q logratio mean -2.20 sd 0.18 corr(log) 0.18 | k logratio mean -2.19 sd 0.23 corr(log) 0.69 | v logratio mean -2.13 sd 0.20 corr(log) 0.16
7 q logratio mean -2.22 sd 0.13 corr(log) 0.70 | k logratio mean -2.20 sd 0.21 corr(log) 0.60 | v logratio mean -2.17 sd 0.21 corr(log) -0.02
8 q logratio mean -2.27 sd 0.15 corr(log) 0.58 | k logratio mean -2.22 sd 0.21 corr(log) 0.55 | v logratio mean -2.17 sd 0.19 corr(log) 0.63
9 q logratio mean -2.29 sd 0.18 corr(log) 0.21 | k logratio mean -2.29 sd 0.22 corr(log) 0.68 | v logratio mean -2.20 sd 0.19 corr(log) 0.59
10 q logratio mean -2.28 sd 0.18 corr(log) 0.14 | k logratio mean -2.18 sd 0.19 corr(log) 0.62 | v logratio mean -2.12 sd 0.16 corr(log) 0.77
11 q logratio mean -2.29 sd 0.26 corr(log) 0.23 | k logratio mean -2.29 sd 0.24 corr(log) 0.69 | v logratio mean -2.16 sd 0.19 corr(log) 0.77
12 q logratio mean -2.24 sd 0.26 corr(log) 0.56 | k logratio mean -2.21 sd 0.24 corr(log) 0.80 | v logratio mean -2.14 sd 0.17 corr(log) 0.82
13 q logratio mean -2.27 sd 0.30 corr(log) 0.35 | k logratio mean -2.22 sd 0.31 corr(log) 0.83 | v logratio mean -2.12 sd 0.15 corr(log) 0.88
14 q logratio mean -2.99 sd 0.67 corr(log) -0.44 | k logratio mean -2.69 sd 0.27 corr(log) 0.76 | v logratio mean -2.53 sd 0.15 corr(log) 0.88
15 q logratio mean -9.95 sd 0.12 corr(log) -0.11 | k logratio mean -2.88 sd 0.26 corr(log) 0.34 | v logratio mean -2.76 sd 0.14 corr(log) 0.78
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
b=14; p=f'blocks.{b}.'; h=8
qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=768
Wq=qkv[:d].reshape(h,96,-1)
Rc=np.sqrt((Wq**2).sum((0,2)))
kc=np.linalg.norm(W[p+'attn.pool_q.pool.weight'].reshape(96,-1),axis=1)
nw=W[p+'attn.pool_q.norm_act.0.weight']
o=np.argsort(kc)
print('kc sorted',kc[o]); print('Rc at kc order',Rc[o]); print('nw at kc order',nw[o])
print('sorted Rc',np.sort(Rc))
print('sorted log ratio sd', np.std(np.log(np.sort(kc))-np.log(np.sort(Rc))))
# per-head row norms
print('per head q norm',np.linalg.norm(Wq,axis=(1,2)))
for t,i in [('k',1),('v',2)]:
    Wt=qkv[i*d:(i+1)*d].reshape(h,96,-1); print(t,'per head',np.linalg.norm(Wt,axis=(1,2)))
```

<details><summary>Sandbox output of code run 28 (2,300 characters)</summary>

```
kc sorted [0.1  0.11 0.12 0.12 0.12 0.12 0.13 0.13 0.13 0.13 0.13 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.14 0.15 0.15 0.15 0.15 0.15 0.15 0.15 0.16 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17 0.17
 0.18 0.18 0.18 0.18 0.18 0.18 0.18 0.19 0.19 0.19 0.2  0.2  0.2  0.2  0.2  0.2  0.21 0.21 0.21 0.21 0.21 0.21 0.21 0.22 0.22 0.22 0.23 0.23 0.24 0.25 0.25 0.25 0.26 0.27 0.27 0.29 0.29 0.31 0.33
 0.42 0.43 0.45 0.47 0.51 0.56 0.59 0.69 0.71 0.75 0.75 0.82 0.85 1.02 1.06 1.14 1.51 1.76]
Rc at kc order [4.96 4.97 4.49 4.58 4.44 4.69 4.43 4.45 4.58 4.52 4.37 4.32 5.01 4.68 4.57 4.45 4.87 4.5  4.74 4.51 4.55 4.29 4.67 5.67 5.65 4.67 4.71 4.34 4.59 4.46 4.66 4.82 4.38 4.44 4.49 4.36 4.43 4.48 4.55
 4.95 5.1  4.89 4.74 4.79 5.16 4.66 4.66 4.53 4.33 4.89 4.54 4.66 4.75 5.25 5.93 5.2  4.39 4.46 4.3  4.78 4.62 4.35 4.48 4.33 4.73 4.46 4.59 4.36 4.57 4.71 4.93 5.27 5.45 4.4  4.88 4.39 4.29 4.07
 4.13 4.26 4.22 4.63 4.3  4.38 4.39 4.11 4.38 4.13 4.17 4.1  3.96 4.44 4.87 4.1  4.18 3.96]
nw at kc order [ 0.51  0.38  0.46  0.54  0.59  0.42  0.64  0.61  0.57  0.65  0.6   0.67  0.37  0.38  0.5   0.61  0.39  0.66  0.25  0.6   0.75  0.54  0.46  0.3   0.25  0.54  0.48  0.61  0.5   0.5   0.3   0.42  0.42
  0.56  0.32  0.49  0.65  0.32  0.65  0.34  0.32  0.36  0.44  0.43  0.37  0.56  0.41  0.29  0.55  0.3   0.48  0.29  0.16  0.38  0.17  0.19  0.59  0.63  0.39  0.43  0.43  0.2   0.46  0.4   0.41  0.48
  0.35  0.51  0.37  0.49  0.35  0.37  0.2   0.43  0.38  0.23  0.51  1.18  0.18  0.21  0.14  0.17  0.16  0.13  0.15  0.04  0.08  0.14  0.16  0.13  0.15  0.09 -0.02  0.13  0.1   0.11]
sorted Rc [3.96 3.96 4.07 4.1  4.1  4.11 4.13 4.13 4.17 4.18 4.22 4.26 4.29 4.29 4.3  4.3  4.32 4.33 4.33 4.34 4.35 4.36 4.36 4.37 4.38 4.38 4.38 4.39 4.39 4.39 4.4  4.43 4.43 4.44 4.44 4.44 4.45 4.45 4.46
 4.46 4.46 4.48 4.48 4.49 4.49 4.5  4.51 4.52 4.53 4.54 4.55 4.55 4.57 4.57 4.58 4.58 4.59 4.59 4.62 4.63 4.66 4.66 4.66 4.66 4.67 4.67 4.68 4.69 4.71 4.71 4.73 4.74 4.74 4.75 4.78 4.79 4.82 4.87
 4.87 4.88 4.89 4.89 4.93 4.95 4.96 4.97 5.01 5.1  5.16 5.2  5.25 5.27 5.45 5.65 5.67 5.93]
sorted log ratio sd 0.5586758
per head q norm [16.1  15.81 16.   15.9  15.88 15.92 15.98 16.06]
k per head [15.17 14.85 15.08 15.22 14.8  15.15 15.05 15.12]
v per head [15.35 15.55 15.36 15.29 15.48 15.39 15.38 15.4 ]
```

</details>

### Turn 29 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for b in [1,3,12,13,14]:
    for t in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{t}.pool.weight'].reshape(96,-1)
        kc=np.linalg.norm(w,axis=1)
        wn=w/kc[:,None]
        u,s,vt=np.linalg.svd(wn,full_matrices=False)
        print(b,t,'sv of normalized kernels (top5)',(s[:5]**2/np.sum(s**2)).round(3),'kc pct',np.percentile(kc,[5,50,95,100]).round(2))
```

<details><summary>Sandbox output of code run 29 (1,389 characters)</summary>

```
1 q sv of normalized kernels (top5) [0.32 0.12 0.11 0.1  0.09] kc pct [0.28 0.38 0.49 0.59]
1 k sv of normalized kernels (top5) [0.27 0.14 0.1  0.08 0.07] kc pct [0.25 0.35 0.51 0.69]
1 v sv of normalized kernels (top5) [0.44 0.1  0.08 0.08 0.06] kc pct [0.27 0.39 0.62 0.66]
3 q sv of normalized kernels (top5) [0.41 0.15 0.12 0.08 0.07] kc pct [0.26 0.37 0.56 0.64]
3 k sv of normalized kernels (top5) [0.41 0.15 0.12 0.06 0.06] kc pct [0.24 0.34 0.5  0.54]
3 v sv of normalized kernels (top5) [0.5  0.16 0.12 0.06 0.04] kc pct [0.3  0.35 0.51 0.68]
12 q sv of normalized kernels (top5) [0.26 0.2  0.11 0.08 0.06] kc pct [0.23 0.33 0.44 1.68]
12 k sv of normalized kernels (top5) [0.39 0.24 0.11 0.05 0.04] kc pct [0.24 0.34 0.49 0.82]
12 v sv of normalized kernels (top5) [0.61 0.22 0.09 0.03 0.01] kc pct [0.28 0.37 0.46 1.06]
13 q sv of normalized kernels (top5) [0.18 0.17 0.14 0.1  0.08] kc pct [0.21 0.33 0.5  1.36]
13 k sv of normalized kernels (top5) [0.41 0.25 0.11 0.05 0.03] kc pct [0.21 0.32 0.61 0.67]
13 v sv of normalized kernels (top5) [0.55 0.36 0.03 0.02 0.01] kc pct [0.29 0.38 0.45 1.  ]
14 q sv of normalized kernels (top5) [0.33 0.12 0.11 0.09 0.07] kc pct [0.12 0.19 0.89 1.76]
14 k sv of normalized kernels (top5) [0.37 0.17 0.13 0.08 0.05] kc pct [0.19 0.29 0.5  0.71]
14 v sv of normalized kernels (top5) [0.52 0.32 0.1  0.01 0.01] kc pct [0.3  0.34 0.45 1.07]
```

</details>

### Turn 30 · model

```python
import numpy as np
from scipy.stats import kurtosis
for b in range(16):
    s=[]
    for t in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{t}.pool.weight'].ravel()
        s.append('%s k%.1f'%(t,kurtosis(w)))
    print(b,s)
```

<details><summary>Sandbox output of code run 30 (547 characters)</summary>

```
0 ['q k5.7', 'k k2.9', 'v k3.5']
1 ['q k1.5', 'k k0.9', 'v k0.6']
2 ['q k4.7', 'k k-0.2', 'v k0.3']
3 ['q k1.2', 'k k4.3', 'v k3.7']
4 ['q k14.0', 'k k4.5', 'v k3.5']
5 ['q k16.2', 'k k13.4', 'v k5.5']
6 ['q k11.8', 'k k2.6', 'v k2.8']
7 ['q k12.8', 'k k3.6', 'v k3.3']
8 ['q k11.9', 'k k2.6', 'v k4.1']
9 ['q k8.9', 'k k4.4', 'v k6.6']
10 ['q k8.0', 'k k1.4', 'v k1.4']
11 ['q k10.4', 'k k2.6', 'v k3.3']
12 ['q k12.7', 'k k2.1', 'v k2.1']
13 ['q k7.3', 'k k1.8', 'v k1.2']
14 ['q k27.2', 'k k12.6', 'v k11.4']
15 ['q k-1.2', 'k k1.5', 'v k0.4']
```

</details>

### Turn 31 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    pr=W[p+'attn.project.0.weight']
    pc=np.sqrt((pr.reshape(pr.shape[0],h,96)**2).sum((0,1)))
    nv=np.sqrt(W[p+'attn.pool_v.norm_act.0.weight']**2+W[p+'attn.pool_v.norm_act.0.bias']**2)
    nq=np.sqrt(W[p+'attn.pool_q.norm_act.0.weight']**2+W[p+'attn.pool_q.norm_act.0.bias']**2)
    nk=np.sqrt(W[p+'attn.pool_k.norm_act.0.weight']**2+W[p+'attn.pool_k.norm_act.0.bias']**2)
    print(b,'v: corr log %.2f  ratio sd %.2f | q~k corr log %.2f'%(np.corrcoef(np.log(pc),np.log(nv))[0,1],np.std(np.log(pc/nv)),np.corrcoef(np.log(nq),np.log(nk))[0,1]))
```

<details><summary>Sandbox output of code run 31 (887 characters)</summary>

```
0 v: corr log -0.04  ratio sd 0.76 | q~k corr log -0.13
1 v: corr log 0.42  ratio sd 1.11 | q~k corr log 0.37
2 v: corr log -0.05  ratio sd 1.00 | q~k corr log -0.48
3 v: corr log -0.31  ratio sd 0.56 | q~k corr log 0.32
4 v: corr log -0.30  ratio sd 0.72 | q~k corr log 0.02
5 v: corr log -0.07  ratio sd 0.45 | q~k corr log -0.11
6 v: corr log -0.03  ratio sd 0.85 | q~k corr log 0.07
7 v: corr log -0.21  ratio sd 0.70 | q~k corr log -0.62
8 v: corr log 0.19  ratio sd 0.53 | q~k corr log -0.01
9 v: corr log 0.19  ratio sd 0.29 | q~k corr log -0.19
10 v: corr log 0.17  ratio sd 0.30 | q~k corr log -0.39
11 v: corr log 0.30  ratio sd 0.30 | q~k corr log -0.38
12 v: corr log 0.14  ratio sd 0.16 | q~k corr log -0.33
13 v: corr log 0.12  ratio sd 0.19 | q~k corr log 0.14
14 v: corr log 0.37  ratio sd 0.50 | q~k corr log -0.21
15 v: corr log 0.83  ratio sd 0.75 | q~k corr log 0.86
```

</details>

### Turn 32 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    s=[]
    for i,t in enumerate('qkv'):
        Wt=qkv[i*d:(i+1)*d].reshape(h,96,-1)
        rn=np.linalg.norm(Wt,axis=2)
        Rc=np.sqrt((Wt**2).sum((0,2)))
        kc=np.linalg.norm(W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1),axis=1)
        s.append('%s sdlog(row) %.2f sdlog(Rc) %.2f sdlog(kc) %.2f'%(t,np.log(rn).std(),np.log(Rc).std(),np.log(kc).std()))
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 32 (2,406 characters)</summary>

```
0 q sdlog(row) 0.25 sdlog(Rc) 0.25 sdlog(kc) 0.17 | k sdlog(row) 0.20 sdlog(Rc) 0.20 sdlog(kc) 0.23 | v sdlog(row) 0.12 sdlog(Rc) 0.12 sdlog(kc) 0.21
1 q sdlog(row) 0.18 sdlog(Rc) 0.10 sdlog(kc) 0.16 | k sdlog(row) 0.20 sdlog(Rc) 0.11 sdlog(kc) 0.22 | v sdlog(row) 0.26 sdlog(Rc) 0.16 sdlog(kc) 0.26
2 q sdlog(row) 0.11 sdlog(Rc) 0.06 sdlog(kc) 0.17 | k sdlog(row) 0.15 sdlog(Rc) 0.11 sdlog(kc) 0.24 | v sdlog(row) 0.11 sdlog(Rc) 0.07 sdlog(kc) 0.21
3 q sdlog(row) 0.15 sdlog(Rc) 0.10 sdlog(kc) 0.23 | k sdlog(row) 0.12 sdlog(Rc) 0.04 sdlog(kc) 0.22 | v sdlog(row) 0.09 sdlog(Rc) 0.05 sdlog(kc) 0.17
4 q sdlog(row) 0.09 sdlog(Rc) 0.05 sdlog(kc) 0.20 | k sdlog(row) 0.11 sdlog(Rc) 0.06 sdlog(kc) 0.26 | v sdlog(row) 0.09 sdlog(Rc) 0.04 sdlog(kc) 0.22
5 q sdlog(row) 0.09 sdlog(Rc) 0.04 sdlog(kc) 0.22 | k sdlog(row) 0.09 sdlog(Rc) 0.04 sdlog(kc) 0.30 | v sdlog(row) 0.06 sdlog(Rc) 0.03 sdlog(kc) 0.15
6 q sdlog(row) 0.09 sdlog(Rc) 0.06 sdlog(kc) 0.18 | k sdlog(row) 0.09 sdlog(Rc) 0.04 sdlog(kc) 0.25 | v sdlog(row) 0.10 sdlog(Rc) 0.06 sdlog(kc) 0.20
7 q sdlog(row) 0.08 sdlog(Rc) 0.04 sdlog(kc) 0.15 | k sdlog(row) 0.08 sdlog(Rc) 0.03 sdlog(kc) 0.23 | v sdlog(row) 0.07 sdlog(Rc) 0.05 sdlog(kc) 0.20
8 q sdlog(row) 0.08 sdlog(Rc) 0.05 sdlog(kc) 0.18 | k sdlog(row) 0.08 sdlog(Rc) 0.03 sdlog(kc) 0.23 | v sdlog(row) 0.06 sdlog(Rc) 0.02 sdlog(kc) 0.20
9 q sdlog(row) 0.07 sdlog(Rc) 0.04 sdlog(kc) 0.18 | k sdlog(row) 0.07 sdlog(Rc) 0.04 sdlog(kc) 0.25 | v sdlog(row) 0.04 sdlog(Rc) 0.02 sdlog(kc) 0.20
10 q sdlog(row) 0.07 sdlog(Rc) 0.03 sdlog(kc) 0.18 | k sdlog(row) 0.07 sdlog(Rc) 0.03 sdlog(kc) 0.21 | v sdlog(row) 0.05 sdlog(Rc) 0.02 sdlog(kc) 0.18
11 q sdlog(row) 0.06 sdlog(Rc) 0.03 sdlog(kc) 0.26 | k sdlog(row) 0.07 sdlog(Rc) 0.04 sdlog(kc) 0.26 | v sdlog(row) 0.05 sdlog(Rc) 0.03 sdlog(kc) 0.21
12 q sdlog(row) 0.06 sdlog(Rc) 0.04 sdlog(kc) 0.28 | k sdlog(row) 0.06 sdlog(Rc) 0.03 sdlog(kc) 0.26 | v sdlog(row) 0.04 sdlog(Rc) 0.02 sdlog(kc) 0.19
13 q sdlog(row) 0.08 sdlog(Rc) 0.06 sdlog(kc) 0.32 | k sdlog(row) 0.06 sdlog(Rc) 0.03 sdlog(kc) 0.33 | v sdlog(row) 0.04 sdlog(Rc) 0.02 sdlog(kc) 0.17
14 q sdlog(row) 0.09 sdlog(Rc) 0.08 sdlog(kc) 0.63 | k sdlog(row) 0.06 sdlog(Rc) 0.02 sdlog(kc) 0.29 | v sdlog(row) 0.04 sdlog(Rc) 0.02 sdlog(kc) 0.16
15 q sdlog(row) 0.10 sdlog(Rc) 0.08 sdlog(kc) 0.09 | k sdlog(row) 0.08 sdlog(Rc) 0.06 sdlog(kc) 0.27 | v sdlog(row) 0.05 sdlog(Rc) 0.03 sdlog(kc) 0.16
```

</details>

### Turn 33 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for n in ['blocks.2.attn.pool_k.norm_act.0.weight','blocks.1.attn.pool_k.norm_act.0.weight','blocks.3.attn.pool_k.norm_act.0.weight','blocks.0.attn.pool_k.norm_act.0.weight','blocks.14.norm2.weight','blocks.15.norm2.weight']:
    x=W[n]; print(n,np.histogram(x,bins=12)[0], np.round(np.histogram(x,bins=12)[1][[0,-1]],2))
```

<details><summary>Sandbox output of code run 33 (536 characters)</summary>

```
blocks.2.attn.pool_k.norm_act.0.weight [19  5 11 15  4  5  7  5  8  3  4 10] [-0.06  3.08]
blocks.1.attn.pool_k.norm_act.0.weight [10  7 13 14 13  9 13  7  6  1  1  2] [-0.06  5.69]
blocks.3.attn.pool_k.norm_act.0.weight [ 3  2  9  9  9 31 14  9  3  2  3  2] [0.21 7.37]
blocks.0.attn.pool_k.norm_act.0.weight [ 1  0  5 20 32 24  6  1  3  2  0  2] [-1.48  5.28]
blocks.14.norm2.weight [  4  15 174  28  46  53  91 115 110  84  40   8] [-0.17  0.74]
blocks.15.norm2.weight [  1 102  68  25  57  93 135 146 106  29   5   1] [-0.16  0.8 ]
```

</details>

### Turn 34 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b in range(16):
    p=f'blocks.{b}.'
    m0=W[p+'mlp.0.weight']; b0=W[p+'mlp.0.bias']; m3=W[p+'mlp.3.weight']
    rn=np.linalg.norm(m0,axis=1); cn=np.linalg.norm(m3,axis=0)
    init=0.02*np.sqrt(m0.shape[1])
    print(b,'m0 rownorm pct',np.percentile(rn,[1,10,50,90,99]).round(3),'frac<init/2 %.2f'%(rn<init/2).mean(),' m3 colnorm pct',np.percentile(cn,[1,10,50,90,99]).round(3),' bias pct',np.percentile(b0,[1,50,99]).round(2))
```

<details><summary>Sandbox output of code run 34 (2,310 characters)</summary>

```
0 m0 rownorm pct [0.088 0.227 0.881 1.109 1.279] frac<init/2 0.02  m3 colnorm pct [0.026 0.056 0.941 1.175 1.554]  bias pct [-1.11 -0.48  0.14]
1 m0 rownorm pct [0.989 1.047 1.173 1.33  1.477] frac<init/2 0.00  m3 colnorm pct [0.818 0.895 1.066 1.25  1.629]  bias pct [-1.68 -0.77 -0.19]
2 m0 rownorm pct [0.092 0.101 0.116 1.283 1.491] frac<init/2 0.73  m3 colnorm pct [0.075 0.084 0.101 1.423 1.828]  bias pct [-1.06 -0.02 -0.  ]
3 m0 rownorm pct [1.33  1.449 1.624 1.781 1.903] frac<init/2 0.00  m3 colnorm pct [1.156 1.241 1.388 1.661 1.871]  bias pct [-2.19 -0.76 -0.36]
4 m0 rownorm pct [1.402 1.501 1.639 1.783 1.915] frac<init/2 0.00  m3 colnorm pct [1.239 1.334 1.464 1.725 1.937]  bias pct [-1.5  -0.71 -0.37]
5 m0 rownorm pct [1.429 1.536 1.645 1.774 1.944] frac<init/2 0.00  m3 colnorm pct [1.34  1.441 1.575 1.793 2.136]  bias pct [-1.22 -0.69 -0.31]
6 m0 rownorm pct [1.466 1.554 1.645 1.77  1.911] frac<init/2 0.00  m3 colnorm pct [1.433 1.537 1.675 1.858 2.186]  bias pct [-1.28 -0.67 -0.25]
7 m0 rownorm pct [1.479 1.547 1.644 1.764 1.901] frac<init/2 0.00  m3 colnorm pct [1.49  1.605 1.743 1.971 2.36 ]  bias pct [-1.28 -0.66 -0.24]
8 m0 rownorm pct [1.46  1.528 1.645 1.753 1.854] frac<init/2 0.00  m3 colnorm pct [1.547 1.664 1.819 2.062 2.429]  bias pct [-1.17 -0.65 -0.21]
9 m0 rownorm pct [1.428 1.5   1.641 1.743 1.836] frac<init/2 0.00  m3 colnorm pct [1.588 1.698 1.867 2.188 2.709]  bias pct [-1.14 -0.64 -0.25]
10 m0 rownorm pct [1.339 1.468 1.63  1.747 1.871] frac<init/2 0.00  m3 colnorm pct [1.573 1.722 1.938 2.415 2.968]  bias pct [-1.06 -0.64 -0.08]
11 m0 rownorm pct [1.347 1.462 1.637 1.75  1.872] frac<init/2 0.00  m3 colnorm pct [1.607 1.751 1.996 2.438 2.885]  bias pct [-1.19 -0.66 -0.18]
12 m0 rownorm pct [1.379 1.53  1.662 1.772 1.878] frac<init/2 0.00  m3 colnorm pct [1.598 1.761 2.036 2.406 2.715]  bias pct [-1.22 -0.66 -0.21]
13 m0 rownorm pct [1.388 1.557 1.677 1.778 1.873] frac<init/2 0.00  m3 colnorm pct [1.575 1.768 1.997 2.308 2.588]  bias pct [-1.54 -0.67 -0.25]
14 m0 rownorm pct [1.841 1.985 2.149 2.332 2.485] frac<init/2 0.00  m3 colnorm pct [1.968 2.155 2.442 2.774 3.2  ]  bias pct [-1.48 -0.71 -0.3 ]
15 m0 rownorm pct [1.891 2.012 2.184 2.349 2.507] frac<init/2 0.00  m3 colnorm pct [1.984 2.175 2.455 2.924 3.629]  bias pct [-1.51 -0.94 -0.19]
```

</details>

### Turn 35 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
p='blocks.2.'
m0=W[p+'mlp.0.weight']; b0=W[p+'mlp.0.bias']; m3=W[p+'mlp.3.weight']
rn=np.linalg.norm(m0,axis=1); small=rn<0.3
print('n small',small.sum())
print('bias small pct',np.percentile(b0[small],[0,5,50,95,100]),' big',np.percentile(b0[~small],[0,5,50,95,100]))
print('m3 colnorm small',np.percentile(np.linalg.norm(m3[:,small],axis=0),[0,50,100]),'big',np.percentile(np.linalg.norm(m3[:,~small],axis=0),[0,50,100]))
S=m0[small]; 
print('small rows entry std',S.std(),'kurt',((S-S.mean())**4).mean()/S.var()**2-3)
u,s,vt=np.linalg.svd(S,full_matrices=False); print('small rows sv',s[:8].round(3),s[-3:].round(3))
u,s,vt=np.linalg.svd(m3[:,small],full_matrices=False); print('small m3 cols sv',s[:8].round(3),s[-3:].round(3))
# random baseline sv for gaussian with same std
R=np.random.default_rng(0).normal(0,S.std(),S.shape); print('gauss sv',np.linalg.svd(R,compute_uv=False)[:3].round(3))
# check block 0 small units too
p='blocks.0.'
m0=W[p+'mlp.0.weight']; b0=W[p+'mlp.0.bias']; rn=np.linalg.norm(m0,axis=1)
print('block0 rn sorted',np.sort(rn)[:60].round(2)); print('block0 bias of small', b0[rn<0.4].round(2))
```

<details><summary>Sandbox output of code run 35 (1,080 characters)</summary>

```
n small 572
bias small pct [-0.037 -0.027 -0.016 -0.006  0.003]  big [-1.889 -1.035 -0.75  -0.525 -0.047]
m3 colnorm small [0.07  0.095 0.149] big [0.945 1.384 2.449]
small rows entry std 0.00807163 kurt 0.9069793
small rows sv [0.943 0.878 0.755 0.704 0.673 0.614 0.589 0.577] [0.005 0.005 0.004]
small m3 cols sv [0.91  0.77  0.641 0.621 0.602 0.53  0.515 0.471] [0.005 0.005 0.004]
gauss sv [0.304 0.299 0.294]
block0 rn sorted [0.07 0.07 0.08 0.08 0.09 0.09 0.1  0.1  0.1  0.1  0.11 0.11 0.12 0.12 0.13 0.13 0.13 0.13 0.13 0.14 0.15 0.15 0.15 0.15 0.15 0.15 0.16 0.16 0.16 0.16 0.16 0.17 0.18 0.19 0.19 0.2  0.21 0.21 0.21
 0.27 0.27 0.28 0.28 0.3  0.31 0.31 0.32 0.32 0.33 0.34 0.36 0.38 0.39 0.39 0.41 0.44 0.45 0.45 0.47 0.5 ]
block0 bias of small [-0.03 -0.02 -0.01 -0.08 -0.06 -0.02 -0.12 -0.07 -0.09 -0.01 -0.15 -0.11 -0.06 -0.05 -0.05 -0.02 -0.07 -0.06 -0.09 -0.11 -0.07 -0.05 -0.13 -0.03 -0.08 -0.03 -0.01 -0.02 -0.06 -0.01 -0.05 -0.16 -0.
  0.   -0.15 -0.02 -0.04 -0.02 -0.13  0.   -0.03 -0.02 -0.09 -0.1  -0.11 -0.02 -0.02 -0.02 -0.11 -0.15 -0.06 -0.04 -0.02 -0.08]
```

</details>

### Turn 36 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    s=[]
    for i,t in enumerate('qkv'):
        Wt=qkv[i*d:(i+1)*d].reshape(h,96,-1)
        rn=np.log(np.linalg.norm(Wt,axis=2))
        kc=np.log(np.linalg.norm(W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1),axis=1))
        s.append(t+' '+' '.join('%.2f'%np.corrcoef(rn[j],kc)[0,1] for j in range(h)))
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 36 (1,070 characters)</summary>

```
0 q 0.73 | k 0.48 | v 0.74
1 q 0.39 -0.07 | k 0.49 -0.01 | v 0.73 -0.03
2 q 0.20 0.35 | k -0.10 0.19 | v 0.12 0.23
3 q 0.16 0.34 0.19 0.34 | k 0.23 0.01 0.33 0.24 | v 0.13 0.41 0.62 0.42
4 q 0.43 0.10 -0.03 0.27 | k -0.10 0.12 -0.06 0.13 | v -0.02 0.28 -0.20 0.43
5 q 0.33 0.33 0.62 0.18 | k 0.48 0.11 0.52 0.07 | v 0.26 0.31 0.12 0.12
6 q 0.20 0.05 -0.09 0.34 | k 0.12 0.31 0.34 0.44 | v -0.19 0.45 -0.05 0.10
7 q 0.22 0.43 0.51 0.23 | k 0.29 0.41 0.02 0.41 | v -0.31 0.07 0.43 0.25
8 q 0.54 -0.11 0.49 0.35 | k -0.03 0.22 0.33 0.32 | v 0.54 0.15 0.06 0.14
9 q 0.08 0.22 -0.04 0.17 | k 0.42 0.31 0.29 0.47 | v 0.14 0.44 0.35 -0.02
10 q 0.01 -0.02 0.06 0.18 | k 0.12 0.44 0.25 0.25 | v 0.17 0.10 0.70 -0.05
11 q 0.10 0.09 -0.06 0.24 | k 0.36 0.56 0.12 0.43 | v 0.71 0.33 0.60 -0.24
12 q 0.39 0.23 0.39 0.37 | k 0.14 0.34 0.39 0.49 | v 0.54 0.63 0.66 -0.27
13 q 0.19 0.34 0.30 0.18 | k 0.26 0.34 0.44 0.56 | v 0.32 0.51 0.75 0.23
14 q -0.45 -0.28 -0.31 -0.34 -0.24 -0.52 -0.40 -0.37 | k 0.29 0.61 0.04 0.01 0.56 0.05 0.57 0.16 | v 0.61 0.19 0.51 0.56 0.15 0.58 0.26 0.59
```

</details>

### Turn 37 · model

```python
import numpy as np
p='blocks.14.'; h=8
qkv=W[p+'attn.qkv.weight']; d=768
Rc=np.log(np.sqrt((qkv[:d].reshape(h,96,-1)**2).sum((0,2))))
for t in 'qkv':
    kc=np.log(np.linalg.norm(W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1),axis=1))
    nw=W[p+f'attn.pool_{t}.norm_act.0.weight']; nb=W[p+f'attn.pool_{t}.norm_act.0.bias']
    i={'q':0,'k':1,'v':2}[t]
    Rt=np.log(np.sqrt((qkv[i*d:(i+1)*d].reshape(h,96,-1)**2).sum((0,2))))
    print(t,'corr(kc,log|nw|) %.2f'%np.corrcoef(kc,np.log(np.abs(nw)+1e-3))[0,1],'sd(kc+log|nw|) %.2f sd(kc) %.2f'%(np.std(kc+np.log(np.abs(nw)+1e-3)),kc.std()),
          'corr(kc+log|nw|, R) %.2f'%np.corrcoef(kc+np.log(np.abs(nw)+1e-3),Rt)[0,1])
# same for other blocks q
for b in range(1,15):
    p=f'blocks.{b}.'
    kc=np.log(np.linalg.norm(W[p+'attn.pool_q.pool.weight'].reshape(96,-1),axis=1))
    nw=W[p+'attn.pool_q.norm_act.0.weight']
    print(b,'q corr(kc,log|nw|) %.2f'%np.corrcoef(kc,np.log(np.abs(nw)+1e-3))[0,1])
```

<details><summary>Sandbox output of code run 37 (631 characters)</summary>

```
q corr(kc,log|nw|) -0.79 sd(kc+log|nw|) 0.41 sd(kc) 0.63 corr(kc+log|nw|, R) -0.55
k corr(kc,log|nw|) -0.15 sd(kc+log|nw|) 0.72 sd(kc) 0.29 corr(kc+log|nw|, R) 0.16
v corr(kc,log|nw|) -0.85 sd(kc+log|nw|) 0.39 sd(kc) 0.16 corr(kc+log|nw|, R) -0.53
1 q corr(kc,log|nw|) -0.38
2 q corr(kc,log|nw|) -0.29
3 q corr(kc,log|nw|) -0.45
4 q corr(kc,log|nw|) -0.03
5 q corr(kc,log|nw|) -0.04
6 q corr(kc,log|nw|) -0.16
7 q corr(kc,log|nw|) -0.22
8 q corr(kc,log|nw|) -0.31
9 q corr(kc,log|nw|) -0.28
10 q corr(kc,log|nw|) -0.45
11 q corr(kc,log|nw|) -0.55
12 q corr(kc,log|nw|) -0.34
13 q corr(kc,log|nw|) -0.58
14 q corr(kc,log|nw|) -0.79
```

</details>

### Turn 38 · model

```python
import numpy as np
fam=['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight']
for f in fam:
    print(f)
    for b in range(16):
        a=W[f'blocks.{b}.{f}']
        s=np.linalg.svd(a,compute_uv=False)
        sr=(s**2).sum()/s[0]**2
        print('  %2d shape %s s0 %.2f srank %.1f s_med/s0 %.3f s_min/s_med %.3f  entry kurt %.2f'%(b,a.shape,s[0],sr,np.median(s)/s[0],s[-1]/np.median(s),((a-a.mean())**4).mean()/a.var()**2-3))
```

<details><summary>Sandbox output of code run 38 (5,952 characters)</summary>

```
attn.qkv.weight
   0 shape (288, 96) s0 3.49 srank 15.5 s_med/s0 0.265 s_min/s_med 0.209  entry kurt 0.83
   1 shape (576, 96) s0 5.50 srank 12.5 s_med/s0 0.239 s_min/s_med 0.274  entry kurt 0.69
   2 shape (576, 192) s0 5.31 srank 24.8 s_med/s0 0.233 s_min/s_med 0.268  entry kurt 0.74
   3 shape (1152, 192) s0 7.00 srank 28.8 s_med/s0 0.282 s_min/s_med 0.243  entry kurt 0.56
   4 shape (1152, 384) s0 8.24 srank 39.8 s_med/s0 0.214 s_min/s_med 0.224  entry kurt 0.52
   5 shape (1152, 384) s0 7.25 srank 51.3 s_med/s0 0.267 s_min/s_med 0.194  entry kurt 0.29
   6 shape (1152, 384) s0 7.58 srank 48.6 s_med/s0 0.269 s_min/s_med 0.165  entry kurt 0.35
   7 shape (1152, 384) s0 7.61 srank 48.8 s_med/s0 0.269 s_min/s_med 0.163  entry kurt 0.24
   8 shape (1152, 384) s0 7.41 srank 51.6 s_med/s0 0.287 s_min/s_med 0.159  entry kurt 0.21
   9 shape (1152, 384) s0 6.99 srank 57.0 s_med/s0 0.310 s_min/s_med 0.152  entry kurt 0.17
  10 shape (1152, 384) s0 6.66 srank 62.6 s_med/s0 0.333 s_min/s_med 0.159  entry kurt 0.17
  11 shape (1152, 384) s0 7.33 srank 51.9 s_med/s0 0.301 s_min/s_med 0.168  entry kurt 0.25
  12 shape (1152, 384) s0 7.89 srank 44.9 s_med/s0 0.283 s_min/s_med 0.173  entry kurt 0.25
  13 shape (1152, 384) s0 7.72 srank 48.0 s_med/s0 0.286 s_min/s_med 0.235  entry kurt 0.31
  14 shape (2304, 384) s0 10.20 srank 55.3 s_med/s0 0.337 s_min/s_med 0.221  entry kurt 0.30
  15 shape (2304, 768) s0 19.64 srank 28.7 s_med/s0 0.111 s_min/s_med 0.247  entry kurt 0.16
attn.project.0.weight
   0 shape (96, 96) s0 0.44 srank 21.8 s_med/s0 0.384 s_min/s_med 0.002  entry kurt 0.73
   1 shape (192, 192) s0 4.06 srank 13.0 s_med/s0 0.116 s_min/s_med 0.001  entry kurt 8.72
   2 shape (192, 192) s0 3.98 srank 14.4 s_med/s0 0.139 s_min/s_med 0.001  entry kurt 5.18
   3 shape (384, 384) s0 3.74 srank 53.7 s_med/s0 0.236 s_min/s_med 0.002  entry kurt 0.50
   4 shape (384, 384) s0 4.31 srank 43.0 s_med/s0 0.216 s_min/s_med 0.002  entry kurt 0.54
   5 shape (384, 384) s0 4.05 srank 48.1 s_med/s0 0.242 s_min/s_med 0.002  entry kurt 0.47
   6 shape (384, 384) s0 4.13 srank 48.1 s_med/s0 0.241 s_min/s_med 0.000  entry kurt 0.62
   7 shape (384, 384) s0 4.11 srank 48.3 s_med/s0 0.238 s_min/s_med 0.002  entry kurt 0.34
   8 shape (384, 384) s0 4.74 srank 36.2 s_med/s0 0.212 s_min/s_med 0.000  entry kurt 0.72
   9 shape (384, 384) s0 4.63 srank 38.9 s_med/s0 0.214 s_min/s_med 0.001  entry kurt 1.05
  10 shape (384, 384) s0 4.84 srank 36.4 s_med/s0 0.216 s_min/s_med 0.001  entry kurt 0.78
  11 shape (384, 384) s0 5.42 srank 29.2 s_med/s0 0.182 s_min/s_med 0.001  entry kurt 1.78
  12 shape (384, 384) s0 5.71 srank 28.8 s_med/s0 0.175 s_min/s_med 0.002  entry kurt 1.82
  13 shape (384, 384) s0 6.87 srank 20.7 s_med/s0 0.136 s_min/s_med 0.002  entry kurt 2.53
  14 shape (768, 768) s0 7.17 srank 61.1 s_med/s0 0.148 s_min/s_med 0.000  entry kurt 1.33
  15 shape (768, 768) s0 7.91 srank 56.5 s_med/s0 0.137 s_min/s_med 0.001  entry kurt 0.47
mlp.0.weight
   0 shape (384, 96) s0 6.66 srank 6.5 s_med/s0 0.174 s_min/s_med 0.174  entry kurt 1.29
   1 shape (768, 192) s0 10.47 srank 9.9 s_med/s0 0.157 s_min/s_med 0.326  entry kurt 2.01
   2 shape (768, 192) s0 4.46 srank 16.5 s_med/s0 0.171 s_min/s_med 0.116  entry kurt 12.59
   3 shape (1536, 384) s0 18.02 srank 12.5 s_med/s0 0.113 s_min/s_med 0.311  entry kurt 0.86
   4 shape (1536, 384) s0 15.83 srank 16.6 s_med/s0 0.149 s_min/s_med 0.295  entry kurt 0.47
   5 shape (1536, 384) s0 15.18 srank 18.3 s_med/s0 0.159 s_min/s_med 0.322  entry kurt 0.24
   6 shape (1536, 384) s0 15.22 srank 18.2 s_med/s0 0.163 s_min/s_med 0.312  entry kurt 0.19
   7 shape (1536, 384) s0 15.17 srank 18.4 s_med/s0 0.167 s_min/s_med 0.306  entry kurt 0.18
   8 shape (1536, 384) s0 14.18 srank 20.8 s_med/s0 0.181 s_min/s_med 0.263  entry kurt 0.26
   9 shape (1536, 384) s0 13.74 srank 21.8 s_med/s0 0.188 s_min/s_med 0.253  entry kurt 0.11
  10 shape (1536, 384) s0 13.27 srank 23.0 s_med/s0 0.200 s_min/s_med 0.245  entry kurt 0.17
  11 shape (1536, 384) s0 13.17 srank 23.6 s_med/s0 0.204 s_min/s_med 0.226  entry kurt 0.12
  12 shape (1536, 384) s0 13.33 srank 23.8 s_med/s0 0.206 s_min/s_med 0.248  entry kurt 0.12
  13 shape (1536, 384) s0 13.97 srank 22.1 s_med/s0 0.198 s_min/s_med 0.265  entry kurt 0.11
  14 shape (3072, 768) s0 24.25 srank 24.3 s_med/s0 0.106 s_min/s_med 0.271  entry kurt 0.23
  15 shape (3072, 768) s0 28.70 srank 17.8 s_med/s0 0.088 s_min/s_med 0.300  entry kurt 0.16
mlp.3.weight
   0 shape (96, 384) s0 5.39 srank 11.4 s_med/s0 0.188 s_min/s_med 0.127  entry kurt 1.89
   1 shape (192, 768) s0 6.38 srank 22.5 s_med/s0 0.241 s_min/s_med 0.145  entry kurt 2.12
   2 shape (192, 768) s0 7.44 srank 7.4 s_med/s0 0.087 s_min/s_med 0.093  entry kurt 40.13
   3 shape (384, 1536) s0 8.85 srank 40.3 s_med/s0 0.250 s_min/s_med 0.093  entry kurt 1.12
   4 shape (384, 1536) s0 10.87 srank 29.6 s_med/s0 0.214 s_min/s_med 0.078  entry kurt 2.04
   5 shape (384, 1536) s0 12.90 srank 23.9 s_med/s0 0.197 s_min/s_med 0.075  entry kurt 6.98
   6 shape (384, 1536) s0 14.15 srank 22.2 s_med/s0 0.190 s_min/s_med 0.073  entry kurt 12.44
   7 shape (384, 1536) s0 16.75 srank 17.4 s_med/s0 0.166 s_min/s_med 0.079  entry kurt 15.11
   8 shape (384, 1536) s0 16.65 srank 19.1 s_med/s0 0.176 s_min/s_med 0.094  entry kurt 10.74
   9 shape (384, 1536) s0 18.38 srank 16.9 s_med/s0 0.164 s_min/s_med 0.092  entry kurt 7.84
  10 shape (384, 1536) s0 19.22 srank 17.2 s_med/s0 0.160 s_min/s_med 0.111  entry kurt 4.00
  11 shape (384, 1536) s0 18.80 srank 18.6 s_med/s0 0.164 s_min/s_med 0.100  entry kurt 4.53
  12 shape (384, 1536) s0 20.17 srank 16.4 s_med/s0 0.154 s_min/s_med 0.090  entry kurt 8.40
  13 shape (384, 1536) s0 19.50 srank 16.7 s_med/s0 0.155 s_min/s_med 0.093  entry kurt 11.77
  14 shape (768, 3072) s0 19.48 srank 49.6 s_med/s0 0.163 s_min/s_med 0.173  entry kurt 0.55
  15 shape (768, 3072) s0 25.01 srank 31.6 s_med/s0 0.118 s_min/s_med 0.151  entry kurt 0.65
```

</details>

### Turn 39 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    pr=W[p+'attn.project.0.weight']
    u,s,vt=np.linalg.svd(pr)
    med=np.median(s)
    nsmall=(s<0.02*med).sum()
    print(b,'n tiny sv',nsmall,'smallest',s[-h-2:].round(4))
```

<details><summary>Sandbox output of code run 39 (1,087 characters)</summary>

```
0 n tiny sv 3 smallest [0.002  0.0007 0.0003]
1 n tiny sv 3 smallest [0.0106 0.0052 0.0011 0.0005]
2 n tiny sv 3 smallest [0.0162 0.0095 0.0075 0.0003]
3 n tiny sv 5 smallest [0.0198 0.0145 0.0115 0.0083 0.0043 0.002 ]
4 n tiny sv 5 smallest [0.0205 0.0162 0.0112 0.009  0.0037 0.0017]
5 n tiny sv 5 smallest [0.0201 0.0151 0.0083 0.0048 0.0044 0.0017]
6 n tiny sv 6 smallest [0.019  0.017  0.0124 0.0087 0.0038 0.0003]
7 n tiny sv 7 smallest [0.0174 0.011  0.009  0.007  0.0054 0.0021]
8 n tiny sv 6 smallest [0.0183 0.0146 0.009  0.0083 0.0022 0.0003]
9 n tiny sv 5 smallest [0.0228 0.0172 0.0141 0.0084 0.0038 0.0012]
10 n tiny sv 6 smallest [0.0163 0.0157 0.0143 0.0089 0.0021 0.0014]
11 n tiny sv 6 smallest [0.0184 0.016  0.0148 0.0089 0.0071 0.0009]
12 n tiny sv 6 smallest [0.0148 0.013  0.01   0.0083 0.0045 0.0021]
13 n tiny sv 7 smallest [0.013  0.0118 0.008  0.0051 0.0022 0.0014]
14 n tiny sv 10 smallest [0.0211 0.0149 0.0146 0.0117 0.0101 0.0092 0.007  0.0054 0.0019 0.0005]
15 n tiny sv 12 smallest [0.0171 0.0162 0.015  0.0135 0.0083 0.0077 0.0053 0.0041 0.0031 0.0013]
```

</details>

### Turn 40 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=qkv.shape[0]//3
    m=W[p+'norm1.bias']
    s=[]
    for i,t in enumerate('qkv'):
        proj=(qkv[i*d:(i+1)*d]@m).reshape(h,96); bt=bb[i*d:(i+1)*d].reshape(h,96)
        s.append(t+' '+' '.join('%.2f'%np.corrcoef(proj[j],bt[j])[0,1] for j in range(h)))
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 40 (1,291 characters)</summary>

```
0 q -0.12 | k 0.32 | v -0.18
1 q -0.09 0.03 | k 0.16 0.14 | v -0.26 -0.03
2 q 0.03 0.13 | k -0.00 -0.12 | v -0.21 -0.27
3 q 0.30 0.31 0.27 0.41 | k 0.15 0.35 0.17 0.14 | v 0.16 0.01 0.31 0.07
4 q -0.02 0.12 0.09 0.22 | k 0.03 0.08 -0.08 -0.16 | v 0.11 0.23 -0.21 0.20
5 q 0.18 0.14 -0.03 0.29 | k 0.23 -0.09 -0.23 -0.12 | v 0.02 0.32 0.20 0.11
6 q 0.20 0.35 -0.17 0.13 | k -0.10 -0.33 -0.14 -0.17 | v -0.07 0.12 0.15 -0.13
7 q 0.14 0.17 0.22 0.19 | k 0.02 -0.08 -0.31 0.16 | v -0.17 -0.01 -0.19 0.01
8 q 0.15 0.13 -0.00 -0.18 | k -0.35 -0.07 -0.28 0.08 | v -0.21 0.02 -0.23 -0.20
9 q -0.23 -0.14 -0.35 0.26 | k -0.40 -0.31 -0.08 -0.11 | v -0.28 -0.31 -0.07 -0.17
10 q 0.11 -0.18 -0.09 0.06 | k -0.22 -0.41 -0.12 -0.60 | v -0.22 -0.35 0.19 -0.30
11 q -0.00 0.13 -0.27 -0.14 | k -0.33 -0.41 -0.08 -0.18 | v -0.18 -0.32 -0.15 -0.26
12 q -0.08 -0.10 -0.08 -0.15 | k -0.35 -0.20 -0.28 -0.21 | v -0.31 -0.09 -0.27 -0.56
13 q -0.30 -0.25 -0.28 -0.50 | k -0.20 -0.54 -0.40 -0.33 | v 0.19 -0.36 -0.07 -0.41
14 q -0.72 -0.35 -0.45 -0.59 -0.34 -0.53 -0.52 -0.59 | k -0.25 -0.34 -0.25 -0.21 -0.27 -0.02 -0.21 -0.28 | v -0.39 -0.22 -0.08 -0.04 -0.36 -0.07 -0.17 -0.30
15 q 0.37 0.03 -0.03 -0.04 0.17 0.31 0.19 -0.07 | k 0.28 0.10 0.24 0.23 0.18 0.29 0.14 0.12 | v 0.48 0.37 0.35 0.34 0.51 0.52 0.52 0.35
```

</details>

### Turn 41 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for b in [5,6,7,8]:
    p=f'blocks.{b}.'; h=4
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    for j in range(h):
        Q=qkv[j*96:(j+1)*96]*sq[:,None]; K=qkv[d+j*96:d+(j+1)*96]*sk[:,None]
        M=Q.T@K; S=(M+M.T)/2
        e=np.linalg.eigvalsh(S)
        print(b,j,'trace/fro %.3f'%(np.trace(M)/np.linalg.norm(M)),'eig top+ %.2f top- %.2f sum+ %.1f sum- %.1f'%(e[-1],e[0],e[e>0].sum(),e[e<0].sum()))
```

<details><summary>Sandbox output of code run 41 (1,057 characters)</summary>

```
5 0 trace/fro 1.762 eig top+ 2.45 top- -0.95 sum+ 26.4 sum- -13.0
5 1 trace/fro 2.249 eig top+ 2.14 top- -0.86 sum+ 26.7 sum- -11.0
5 2 trace/fro 1.844 eig top+ 2.59 top- -0.99 sum+ 26.1 sum- -12.2
5 3 trace/fro 1.020 eig top+ 1.77 top- -1.23 sum+ 21.6 sum- -14.8
6 0 trace/fro 1.241 eig top+ 7.13 top- -2.00 sum+ 50.2 sum- -29.5
6 1 trace/fro 1.933 eig top+ 5.41 top- -2.24 sum+ 53.0 sum- -22.9
6 2 trace/fro 1.537 eig top+ 4.58 top- -1.95 sum+ 48.0 sum- -25.5
6 3 trace/fro -1.842 eig top+ 2.68 top- -4.82 sum+ 24.9 sum- -53.8
7 0 trace/fro 1.128 eig top+ 3.68 top- -1.69 sum+ 40.9 sum- -27.2
7 1 trace/fro 0.959 eig top+ 3.97 top- -1.67 sum+ 39.0 sum- -27.6
7 2 trace/fro 0.226 eig top+ 5.13 top- -2.17 sum+ 36.3 sum- -33.4
7 3 trace/fro 1.903 eig top+ 4.50 top- -1.60 sum+ 46.6 sum- -22.7
8 0 trace/fro 0.200 eig top+ 6.49 top- -2.80 sum+ 39.9 sum- -36.9
8 1 trace/fro 1.438 eig top+ 5.91 top- -1.80 sum+ 49.8 sum- -28.3
8 2 trace/fro 0.856 eig top+ 6.84 top- -2.24 sum+ 45.8 sum- -32.3
8 3 trace/fro 1.344 eig top+ 6.02 top- -2.07 sum+ 51.2 sum- -29.8
```

</details>

### Turn 42 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    out=[]
    for j in range(h):
        Q=qkv[j*96:(j+1)*96]*sq[:,None]; K=qkv[d+j*96:d+(j+1)*96]*sk[:,None]
        M=Q.T@K; e=np.linalg.eigvalsh((M+M.T)/2)
        out.append('%.2f'%(e[e>0].sum()/-e[e<0].sum()))
    print(b,'pos/neg eig mass',out)
```

<details><summary>Sandbox output of code run 42 (762 characters)</summary>

```
0 pos/neg eig mass ['2.64']
1 pos/neg eig mass ['0.99', '11.20']
2 pos/neg eig mass ['1.83', '2.77']
3 pos/neg eig mass ['6.05', '3.08', '3.73', '3.31']
4 pos/neg eig mass ['3.57', '2.31', '2.62', '2.14']
5 pos/neg eig mass ['2.03', '2.44', '2.14', '1.46']
6 pos/neg eig mass ['1.70', '2.31', '1.88', '0.46']
7 pos/neg eig mass ['1.50', '1.41', '1.09', '2.05']
8 pos/neg eig mass ['1.08', '1.76', '1.42', '1.72']
9 pos/neg eig mass ['1.28', '1.23', '1.38', '1.47']
10 pos/neg eig mass ['1.46', '1.34', '0.65', '1.28']
11 pos/neg eig mass ['1.26', '1.99', '1.35', '1.31']
12 pos/neg eig mass ['1.06', '0.88', '1.06', '1.07']
13 pos/neg eig mass ['1.44', '1.57', '1.21', '1.07']
14 pos/neg eig mass ['1.35', '1.54', '1.36', '1.47', '1.51', '1.35', '1.45', '1.48']
```

</details>

### Turn 43 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b in [5,6,7,10]:
    p=f'blocks.{b}.'
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=384
    for i,t in enumerate('qkv'):
        Wt=qkv[i*d:(i+1)*d].reshape(4,96,-1); bt=bb[i*d:(i+1)*d].reshape(4,96)
        print(b,t,'w norm',np.linalg.norm(Wt,axis=(1,2)),'b norm',np.linalg.norm(bt,axis=1),'b mean',bt.mean(1),'w rowsum mean', Wt.sum(2).mean(1))
```

<details><summary>Sandbox output of code run 43 (1,855 characters)</summary>

```
5 q w norm [15.03  14.88  15.063 15.545] b norm [5.988 5.185 4.675 6.729] b mean [-0.03   0.048  0.045  0.068] w rowsum mean [-0.024  0.094  0.03   0.015]
5 k w norm [14.465 14.491 14.187 15.291] b norm [4.793 2.798 3.6   5.86 ] b mean [ 0.008  0.051  0.032 -0.006] w rowsum mean [0.047 0.136 0.008 0.032]
5 v w norm [15.253 15.106 15.241 15.255] b norm [2.817 2.881 3.159 3.038] b mean [-0.038 -0.054 -0.011 -0.048] w rowsum mean [-0.066  0.03   0.038 -0.004]
6 q w norm [15.582 15.246 15.391 15.304] b norm [6.613 5.388 6.297 5.244] b mean [ 0.044  0.009 -0.034 -0.042] w rowsum mean [-0.078 -0.094  0.006  0.115]
6 k w norm [15.369 14.619 15.213 15.059] b norm [5.66  3.427 6.063 6.986] b mean [-0.173 -0.015  0.028  0.025] w rowsum mean [-0.099  0.094  0.03  -0.012]
6 v w norm [15.019 15.387 15.678 15.169] b norm [2.058 3.221 3.059 3.816] b mean [-0.025  0.012  0.02   0.052] w rowsum mean [-0.117  0.117  0.001 -0.024]
7 q w norm [15.39  15.445 15.662 15.083] b norm [6.659 6.456 6.197 5.828] b mean [-0.01   0.025  0.002 -0.01 ] w rowsum mean [0.016 0.003 0.062 0.127]
7 k w norm [15.323 15.101 15.936 14.458] b norm [5.898 7.317 8.506 4.863] b mean [-0.047 -0.105  0.132  0.026] w rowsum mean [-0.006  0.042  0.025  0.159]
7 v w norm [15.787 15.485 15.125 15.324] b norm [2.384 2.796 2.787 2.752] b mean [-0.029  0.012  0.004 -0.037] w rowsum mean [-0.087  0.071  0.059 -0.072]
10 q w norm [15.31  15.413 15.32  15.48 ] b norm [3.44  4.044 4.266 3.86 ] b mean [-0.004  0.025  0.023  0.016] w rowsum mean [ 0.066  0.105 -0.025 -0.014]
10 k w norm [15.211 14.734 14.864 15.102] b norm [3.632 3.236 3.245 3.169] b mean [ 0.017 -0.051 -0.031 -0.037] w rowsum mean [-0.024 -0.014 -0.18  -0.004]
10 v w norm [15.223 15.411 15.155 15.33 ] b norm [1.868 1.937 2.258 2.413] b mean [-0.011 -0.013 -0.012 -0.027] w rowsum mean [-0.028  0.066  0.087  0.063]
```

</details>

### Turn 44 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def ln(x,w,b):
    x=x-x.mean(); return w*x/np.sqrt((x**2).mean()+1e-6)+b
mu=np.zeros(384)
mu+=W['blocks.3.project.bias']+W['blocks.3.attn.project.0.bias']+W['blocks.3.mlp.3.bias']
for b in range(4,14):
    p=f'blocks.{b}.'; h=4
    xh=ln(mu,W[p+'norm1.weight'],W[p+'norm1.bias'])
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=384
    sq=W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    nwq=W[p+'attn.pool_q.norm_act.0.weight']; nbq=W[p+'attn.pool_q.norm_act.0.bias']
    out=[]
    for j in range(h):
        qpre=qkv[j*96:(j+1)*96]@xh+bb[j*96:(j+1)*96]
        qh=ln(sq*qpre,nwq,nbq)
        sc=[]
        for a in 'hwt':
            R=W[p+f'attn.rel_pos_{a}']; r=np.linalg.norm(R,axis=1)>0.01
            Rv=R[r]; c=Rv.shape[0]//2
            vals=Rv@qh
            sc.append(vals[c]-vals.mean())
        out.append('[%s]'%' '.join('%.2f'%x for x in sc))
    print(b,' '.join(out))
    mu=mu+W[p+'attn.project.0.bias']+W[p+'mlp.3.bias']
```

<details><summary>Sandbox output of code run 44 (755 characters)</summary>

```
4 [0.88 -0.24 -3.39] [0.26 1.23 -1.21] [-2.57 -1.17 4.34] [-1.42 -0.67 2.53]
5 [-0.79 0.93 2.79] [2.87 0.54 -4.56] [0.00 -0.23 0.91] [1.99 0.36 -0.24]
6 [-0.63 -0.68 0.12] [0.38 0.16 -1.25] [0.82 -0.74 0.60] [0.57 -0.43 0.47]
7 [-0.77 1.24 0.58] [1.84 -2.37 1.23] [-0.55 -0.49 0.08] [-3.83 0.93 1.92]
8 [0.03 -0.46 0.25] [0.67 -1.53 0.48] [-0.22 -0.81 0.48] [-0.28 -1.07 0.33]
9 [-1.36 0.32 1.31] [0.46 0.15 -0.41] [0.66 -1.04 -0.06] [-0.68 -0.49 -1.17]
10 [0.44 0.08 0.27] [0.15 -0.31 0.19] [0.10 -0.22 0.03] [-0.48 -0.34 0.23]
11 [0.07 -1.11 0.33] [-0.34 0.33 -0.98] [0.16 -1.52 0.47] [0.29 -1.19 0.43]
12 [0.32 0.15 0.54] [-0.04 -0.44 0.42] [0.03 -0.30 0.42] [0.32 0.03 0.44]
13 [-0.05 -0.06 0.17] [0.57 0.31 -0.09] [0.33 0.11 -0.05] [0.50 0.34 -0.03]
```

</details>

### Turn 45 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b in [4,5,6,7,8,9,10]:
    p=f'blocks.{b}.'; h=4
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=384
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    Ms=[]
    for j in range(h):
        Q=qkv[j*96:(j+1)*96]*sq[:,None]; K=qkv[d+j*96:d+(j+1)*96]*sk[:,None]
        Ms.append((Q.T@K).ravel())
    print(b);print(np.corrcoef(Ms))
```

<details><summary>Sandbox output of code run 45 (810 characters)</summary>

```
4
[[1.    0.073 0.109 0.081]
 [0.073 1.    0.141 0.167]
 [0.109 0.141 1.    0.146]
 [0.081 0.167 0.146 1.   ]]
5
[[1.    0.093 0.064 0.147]
 [0.093 1.    0.099 0.041]
 [0.064 0.099 1.    0.043]
 [0.147 0.041 0.043 1.   ]]
6
[[ 1.     0.087  0.136 -0.044]
 [ 0.087  1.     0.146 -0.023]
 [ 0.136  0.146  1.    -0.017]
 [-0.044 -0.023 -0.017  1.   ]]
7
[[1.    0.118 0.095 0.106]
 [0.118 1.    0.141 0.177]
 [0.095 0.141 1.    0.059]
 [0.106 0.177 0.059 1.   ]]
8
[[1.    0.129 0.174 0.136]
 [0.129 1.    0.188 0.144]
 [0.174 0.188 1.    0.217]
 [0.136 0.144 0.217 1.   ]]
9
[[1.    0.136 0.122 0.169]
 [0.136 1.    0.089 0.135]
 [0.122 0.089 1.    0.118]
 [0.169 0.135 0.118 1.   ]]
10
[[ 1.     0.169 -0.074  0.171]
 [ 0.169  1.    -0.101  0.16 ]
 [-0.074 -0.101  1.    -0.069]
 [ 0.171  0.16  -0.069  1.   ]]
```

</details>

### Turn 46 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
Ms={}
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    sq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    sk=W[p+'attn.pool_k.norm_act.0.weight']*W[p+'attn.pool_k.pool.weight'].reshape(96,-1).sum(1)
    for j in range(h):
        Q=qkv[j*96:(j+1)*96]*sq[:,None]; K=qkv[d+j*96:d+(j+1)*96]*sk[:,None]
        Ms[(b,j)]=(Q.T@K).ravel()
# mean corr of each head with all other heads having same dim
keys=list(Ms)
for k in keys:
    others=[o for o in keys if o!=k and Ms[o].size==Ms[k].size]
    c=[np.corrcoef(Ms[k],Ms[o])[0,1] for o in others]
    sameblock=[np.corrcoef(Ms[k],Ms[o])[0,1] for o in others if o[0]==k[0]]
    print(k,'mean corr all %.3f  same block %.3f  min %.3f'%(np.mean(c),np.mean(sameblock) if sameblock else np.nan,np.min(c)))
```

<details><summary>Sandbox output of code run 46 (3,270 characters)</summary>

```
(0, 0) mean corr all 0.058  same block nan  min -0.041
(1, 0) mean corr all 0.030  same block 0.100  min -0.041
(1, 1) mean corr all 0.128  same block 0.100  min 0.100
(2, 0) mean corr all 0.108  same block 0.082  min 0.066
(2, 1) mean corr all 0.123  same block 0.082  min 0.082
(3, 0) mean corr all 0.240  same block 0.311  min 0.098
(3, 1) mean corr all 0.197  same block 0.245  min 0.066
(3, 2) mean corr all 0.275  same block 0.378  min 0.117
(3, 3) mean corr all 0.238  same block 0.320  min 0.099
(4, 0) mean corr all 0.035  same block 0.088  min -0.036
(4, 1) mean corr all 0.051  same block 0.127  min -0.095
(4, 2) mean corr all 0.049  same block 0.132  min -0.062
(4, 3) mean corr all 0.040  same block 0.131  min -0.105
(5, 0) mean corr all 0.072  same block 0.101  min -0.106
(5, 1) mean corr all 0.037  same block 0.078  min -0.020
(5, 2) mean corr all 0.042  same block 0.069  min -0.031
(5, 3) mean corr all 0.066  same block 0.077  min -0.056
(6, 0) mean corr all 0.104  same block 0.060  min -0.084
(6, 1) mean corr all 0.072  same block 0.070  min -0.055
(6, 2) mean corr all 0.089  same block 0.088  min -0.063
(6, 3) mean corr all -0.011  same block -0.028  min -0.106
(7, 0) mean corr all 0.083  same block 0.106  min -0.060
(7, 1) mean corr all 0.104  same block 0.145  min -0.093
(7, 2) mean corr all 0.077  same block 0.099  min -0.027
(7, 3) mean corr all 0.093  same block 0.114  min -0.114
(8, 0) mean corr all 0.093  same block 0.146  min -0.091
(8, 1) mean corr all 0.107  same block 0.153  min -0.071
(8, 2) mean corr all 0.132  same block 0.193  min -0.124
(8, 3) mean corr all 0.114  same block 0.166  min -0.144
(9, 0) mean corr all 0.110  same block 0.142  min -0.092
(9, 1) mean corr all 0.086  same block 0.120  min -0.063
(9, 2) mean corr all 0.084  same block 0.110  min -0.052
(9, 3) mean corr all 0.124  same block 0.141  min -0.122
(10, 0) mean corr all 0.105  same block 0.089  min -0.074
(10, 1) mean corr all 0.112  same block 0.076  min -0.101
(10, 2) mean corr all -0.067  same block -0.081  min -0.154
(10, 3) mean corr all 0.098  same block 0.087  min -0.069
(11, 0) mean corr all 0.096  same block 0.146  min -0.085
(11, 1) mean corr all 0.161  same block 0.205  min -0.154
(11, 2) mean corr all 0.092  same block 0.167  min -0.071
(11, 3) mean corr all 0.076  same block 0.128  min -0.035
(12, 0) mean corr all 0.004  same block 0.001  min -0.006
(12, 1) mean corr all -0.012  same block 0.003  min -0.033
(12, 2) mean corr all 0.003  same block 0.009  min -0.010
(12, 3) mean corr all 0.011  same block -0.009  min -0.015
(13, 0) mean corr all 0.058  same block 0.072  min -0.039
(13, 1) mean corr all 0.142  same block 0.073  min -0.101
(13, 2) mean corr all 0.018  same block 0.027  min -0.004
(13, 3) mean corr all 0.008  same block 0.023  min -0.006
(14, 0) mean corr all 0.112  same block 0.226  min -0.106
(14, 1) mean corr all 0.128  same block 0.249  min -0.122
(14, 2) mean corr all 0.107  same block 0.227  min -0.108
(14, 3) mean corr all 0.123  same block 0.253  min -0.112
(14, 4) mean corr all 0.131  same block 0.253  min -0.129
(14, 5) mean corr all 0.105  same block 0.217  min -0.111
(14, 6) mean corr all 0.104  same block 0.219  min -0.092
(14, 7) mean corr all 0.120  same block 0.242  min -0.120
```

</details>

### Turn 47 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    pr=W[p+'attn.project.0.weight']
    sv=W[p+'attn.pool_v.norm_act.0.weight']*W[p+'attn.pool_v.pool.weight'].reshape(96,-1).sum(1)
    Os=[]
    tr=[]
    for j in range(h):
        V=qkv[2*d+j*96:2*d+(j+1)*96]*sv[:,None]; P=pr[:,j*96:(j+1)*96]
        O=P@V; Os.append(O.ravel())
        if O.shape[0]==O.shape[1]: tr.append(np.trace(O)/np.linalg.norm(O))
    C=np.corrcoef(Os) if h>1 else np.ones((1,1))
    print(b,'OV cross-head mean corr',np.round((C.sum(1)-1)/max(h-1,1),3),'trace/fro',np.round(tr,2))
```

<details><summary>Sandbox output of code run 47 (1,346 characters)</summary>

```
0 OV cross-head mean corr [0.] trace/fro [-6.11]
1 OV cross-head mean corr [0.216 0.216] trace/fro []
2 OV cross-head mean corr [0.218 0.218] trace/fro [-2.83 -2.83]
3 OV cross-head mean corr [0.071 0.049 0.113 0.084] trace/fro []
4 OV cross-head mean corr [0.054 0.109 0.092 0.118] trace/fro [-1.13 -0.94 -2.64 -1.28]
5 OV cross-head mean corr [0.033 0.023 0.019 0.019] trace/fro [-0.87 -0.95 -1.01 -1.99]
6 OV cross-head mean corr [ 0.003  0.019  0.039 -0.017] trace/fro [-2.48 -0.32 -1.75 -2.05]
7 OV cross-head mean corr [0.001 0.033 0.018 0.019] trace/fro [-0.87 -2.31 -2.98 -1.25]
8 OV cross-head mean corr [0.017 0.001 0.017 0.016] trace/fro [-1.66  0.26 -1.85 -1.6 ]
9 OV cross-head mean corr [0.019 0.02  0.007 0.021] trace/fro [-1.75 -1.29 -1.1  -1.44]
10 OV cross-head mean corr [0.027 0.014 0.005 0.023] trace/fro [-1.1  -0.84 -1.24 -1.06]
11 OV cross-head mean corr [0.046 0.038 0.042 0.03 ] trace/fro [-1.05 -0.9  -1.94 -1.68]
12 OV cross-head mean corr [0.023 0.031 0.032 0.028] trace/fro [-1.36 -1.5  -1.39 -1.47]
13 OV cross-head mean corr [0.045 0.041 0.03  0.032] trace/fro [-1.15 -1.01 -1.18 -1.23]
14 OV cross-head mean corr [0.001 0.003 0.002 0.003 0.002 0.003 0.001 0.004] trace/fro []
15 OV cross-head mean corr [0.006 0.    0.005 0.007 0.007 0.01  0.005 0.009] trace/fro [-0.65 -0.66 -0.75 -0.81 -0.66 -0.65 -0.7  -0.76]
```

</details>

### Turn 48 · model

```python
import numpy as np
for b in [5,6,7,9,10,11]:
    p=f'blocks.{b}.'; h=4
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=384
    nq=W[p+'attn.pool_q.norm_act.0.weight']; nk=W[p+'attn.pool_k.norm_act.0.weight']
    kq=W[p+'attn.pool_q.pool.weight'].reshape(96,-1); kk=W[p+'attn.pool_k.pool.weight'].reshape(96,-1)
    variants={'nw only':nq*nk,'ksum only':kq.sum(1)*kk.sum(1),'kcenter':kq[:,13]*kk[:,13]*nq*nk,'kdot':(kq*kk).sum(1)*nq*nk,'full':nq*nk*kq.sum(1)*kk.sum(1)}
    out=[]
    for name,D in variants.items():
        r=[]
        for j in range(h):
            Q=qkv[j*96:(j+1)*96]; K=qkv[d+j*96:d+(j+1)*96]
            M=Q.T@(D[:,None]*K); r.append(np.trace(M)/np.linalg.norm(M))
        out.append(name+' '+' '.join('%.2f'%x for x in r))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 48 (892 characters)</summary>

```
5 nw only 0.31 0.40 0.38 0.07 | ksum only 1.73 2.24 1.73 0.85 | kcenter 1.61 2.42 1.73 0.84 | kdot 0.70 1.07 0.65 0.78 | full 1.76 2.25 1.84 1.02
6 nw only 0.06 0.37 0.04 -0.18 | ksum only 0.93 1.27 1.09 -0.77 | kcenter 1.00 2.10 1.44 -2.01 | kdot 0.86 1.98 1.22 -2.01 | full 1.24 1.93 1.54 -1.84
7 nw only 0.12 0.12 -0.17 -0.05 | ksum only 1.04 0.82 0.37 1.74 | kcenter 1.37 0.95 0.19 1.98 | kdot 1.08 0.79 0.19 1.83 | full 1.13 0.96 0.23 1.90
9 nw only 0.19 0.20 0.10 0.14 | ksum only 0.36 0.37 0.61 0.74 | kcenter 0.75 0.55 0.93 1.04 | kdot 0.75 0.49 0.82 0.98 | full 0.61 0.53 0.82 0.95
10 nw only -0.14 -0.15 0.11 -0.15 | ksum only 0.72 0.53 -0.87 0.47 | kcenter 0.78 0.44 -1.13 0.37 | kdot 0.85 0.48 -1.06 0.32 | full 0.83 0.65 -0.99 0.54
11 nw only 0.39 0.06 0.20 0.14 | ksum only 0.26 0.87 0.35 0.42 | kcenter 0.45 1.11 0.54 0.38 | kdot 0.49 1.13 0.55 0.42 | full 0.47 1.10 0.63 0.53
```

</details>

### Turn 49 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    nq=W[p+'attn.pool_q.norm_act.0.weight']; nk=W[p+'attn.pool_k.norm_act.0.weight']
    kq=W[p+'attn.pool_q.pool.weight'].reshape(96,-1); kk=W[p+'attn.pool_k.pool.weight'].reshape(96,-1)
    for name,D in [('full',nq*nk*kq.sum(1)*kk.sum(1)),('kdot',(kq*kk).sum(1)*nq*nk),('nwk*ksumk',nk*kk.sum(1))]:
        r=[]
        for j in range(h):
            Q=qkv[j*96:(j+1)*96]; K=qkv[d+j*96:d+(j+1)*96]
            M=Q.T@(D[:,None]*K); r.append(np.trace(M)/np.linalg.norm(M))
        print(b,name,' '.join('%.2f'%x for x in r))
```

<details><summary>Sandbox output of code run 49 (1,458 characters)</summary>

```
0 full 1.28
0 kdot 0.43
0 nwk*ksumk 0.03
1 full -0.01 2.79
1 kdot -1.45 2.51
1 nwk*ksumk -0.07 0.49
2 full 1.28 1.79
2 kdot 1.46 1.36
2 nwk*ksumk 0.47 0.08
3 full 2.86 2.03 2.39 2.27
3 kdot 3.10 1.88 2.32 2.01
3 nwk*ksumk -0.14 0.05 0.05 -0.07
4 full 3.08 1.96 2.36 1.88
4 kdot 3.65 1.42 2.23 1.65
4 nwk*ksumk 0.17 0.17 -0.11 0.03
5 full 1.76 2.25 1.84 1.02
5 kdot 0.70 1.07 0.65 0.78
5 nwk*ksumk 0.04 0.22 0.38 0.03
6 full 1.24 1.93 1.54 -1.84
6 kdot 0.86 1.98 1.22 -2.01
6 nwk*ksumk 0.61 0.64 0.36 -0.62
7 full 1.13 0.96 0.23 1.90
7 kdot 1.08 0.79 0.19 1.83
7 nwk*ksumk 0.31 0.44 0.25 0.39
8 full 0.20 1.44 0.86 1.34
8 kdot 0.13 1.38 0.61 1.28
8 nwk*ksumk 0.24 -0.16 -0.08 0.04
9 full 0.61 0.53 0.82 0.95
9 kdot 0.75 0.49 0.82 0.98
9 nwk*ksumk -0.11 -0.21 -0.19 -0.43
10 full 0.83 0.65 -0.99 0.54
10 kdot 0.85 0.48 -1.06 0.32
10 nwk*ksumk -0.33 -0.31 0.14 -0.27
11 full 0.47 1.10 0.63 0.53
11 kdot 0.49 1.13 0.55 0.42
11 nwk*ksumk 0.14 0.11 -0.00 -0.04
12 full 0.10 -0.25 0.10 0.13
12 kdot 0.11 -0.20 0.06 0.11
12 nwk*ksumk -0.10 0.02 -0.03 -0.06
13 full 0.83 0.85 0.44 0.17
13 kdot 1.33 0.98 0.47 0.21
13 nwk*ksumk -0.18 -0.25 -0.12 -0.13
14 full 0.57 0.77 0.58 0.69 0.72 0.57 0.71 0.72
14 kdot 0.60 0.79 0.65 0.71 0.80 0.58 0.74 0.73
14 nwk*ksumk 0.14 0.00 0.04 0.18 -0.01 -0.03 0.14 0.16
15 full -0.34 -0.46 -0.18 -0.29 -0.37 -0.55 -0.14 -0.37
15 kdot 0.09 0.11 0.14 0.39 0.43 0.23 0.08 0.26
15 nwk*ksumk -1.09 -1.19 -0.87 -1.10 -1.11 -1.48 -1.15 -1.09
```

</details>

### Turn 50 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for b in range(16):
    s=[]
    for t in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{t}.pool.weight'][:,0]
        e=w**2; tot=e.sum()
        s.append('%s T%s H%s W%s'%(t,np.round(e.sum((0,2,3))/tot,2),np.round(e.sum((0,1,3))/tot,2),np.round(e.sum((0,1,2))/tot,2)))
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 50 (2,784 characters)</summary>

```
0 q T[0.12 0.79 0.09] H[0.17 0.58 0.25] W[0.17 0.55 0.29] | k T[0.73 0.15 0.12] H[0.53 0.29 0.18] W[0.55 0.28 0.17] | v T[0.73 0.15 0.12] H[0.6  0.26 0.15] W[0.64 0.22 0.14]
1 q T[0.16 0.67 0.17] H[0.23 0.46 0.31] W[0.24 0.45 0.31] | k T[0.24 0.51 0.25] H[0.28 0.29 0.43] W[0.31 0.29 0.4 ] | v T[0.18 0.64 0.18] H[0.3  0.26 0.44] W[0.3  0.28 0.42]
2 q T[0.13 0.69 0.18] H[0.18 0.58 0.24] W[0.18 0.56 0.25] | k T[0.24 0.5  0.26] H[0.3  0.28 0.42] W[0.29 0.29 0.42] | v T[0.16 0.68 0.15] H[0.32 0.23 0.46] W[0.3  0.23 0.47]
3 q T[0.11 0.78 0.11] H[0.27 0.39 0.34] W[0.25 0.42 0.33] | k T[0.11 0.77 0.12] H[0.09 0.32 0.59] W[0.09 0.32 0.59] | v T[0.07 0.84 0.08] H[0.13 0.32 0.55] W[0.12 0.34 0.54]
4 q T[0.08 0.83 0.08] H[0.11 0.73 0.15] W[0.1  0.77 0.13] | k T[0.13 0.77 0.11] H[0.19 0.51 0.3 ] W[0.14 0.53 0.33] | v T[0.08 0.84 0.07] H[0.18 0.49 0.34] W[0.13 0.5  0.37]
5 q T[0.07 0.85 0.08] H[0.12 0.75 0.14] W[0.1 0.8 0.1] | k T[0.11 0.78 0.11] H[0.14 0.22 0.65] W[0.1  0.18 0.72] | v T[0.09 0.84 0.07] H[0.17 0.24 0.59] W[0.13 0.2  0.67]
6 q T[0.09 0.83 0.08] H[0.15 0.68 0.16] W[0.14 0.73 0.13] | k T[0.15 0.7  0.15] H[0.2  0.38 0.42] W[0.24 0.51 0.25] | v T[0.1 0.8 0.1] H[0.2  0.35 0.45] W[0.19 0.56 0.25]
7 q T[0.08 0.84 0.08] H[0.14 0.71 0.14] W[0.12 0.75 0.12] | k T[0.11 0.79 0.11] H[0.25 0.34 0.42] W[0.14 0.34 0.52] | v T[0.09 0.82 0.09] H[0.19 0.3  0.51] W[0.1  0.39 0.51]
8 q T[0.09 0.82 0.09] H[0.16 0.67 0.17] W[0.13 0.73 0.14] | k T[0.12 0.77 0.11] H[0.32 0.43 0.25] W[0.15 0.36 0.49] | v T[0.09 0.83 0.09] H[0.31 0.4  0.29] W[0.08 0.42 0.5 ]
9 q T[0.12 0.77 0.11] H[0.18 0.61 0.21] W[0.15 0.7  0.15] | k T[0.14 0.74 0.12] H[0.17 0.35 0.48] W[0.13 0.36 0.51] | v T[0.1  0.82 0.08] H[0.15 0.33 0.52] W[0.08 0.4  0.51]
10 q T[0.13 0.74 0.13] H[0.18 0.59 0.23] W[0.16 0.67 0.17] | k T[0.3  0.57 0.13] H[0.38 0.38 0.24] W[0.15 0.38 0.47] | v T[0.25 0.65 0.1 ] H[0.37 0.37 0.27] W[0.1  0.43 0.47]
11 q T[0.17 0.67 0.16] H[0.24 0.49 0.27] W[0.21 0.6  0.19] | k T[0.15 0.67 0.18] H[0.2  0.41 0.39] W[0.14 0.39 0.47] | v T[0.13 0.72 0.15] H[0.23 0.38 0.4 ] W[0.1  0.41 0.48]
12 q T[0.22 0.57 0.21] H[0.3  0.41 0.29] W[0.26 0.51 0.23] | k T[0.39 0.49 0.12] H[0.2  0.35 0.45] W[0.13 0.41 0.47] | v T[0.33 0.57 0.1 ] H[0.21 0.37 0.43] W[0.09 0.45 0.46]
13 q T[0.25 0.53 0.22] H[0.28 0.4  0.32] W[0.23 0.54 0.23] | k T[0.33 0.38 0.29] H[0.15 0.41 0.44] W[0.11 0.42 0.48] | v T[0.28 0.43 0.28] H[0.14 0.44 0.42] W[0.08 0.46 0.46]
14 q T[0.13 0.76 0.11] H[0.17 0.49 0.34] W[0.15 0.51 0.34] | k T[0.13 0.67 0.19] H[0.22 0.51 0.27] W[0.11 0.76 0.13] | v T[0.11 0.74 0.16] H[0.18 0.56 0.25] W[0.06 0.86 0.09]
15 q T[0.33 0.33 0.34] H[0.33 0.33 0.34] W[0.32 0.34 0.34] | k T[0.32 0.35 0.33] H[0.19 0.44 0.37] W[0.19 0.54 0.27] | v T[0.32 0.35 0.33] H[0.22 0.42 0.36] W[0.18 0.56 0.26]
```

</details>

### Turn 51 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b,t in [(0,'q'),(0,'k'),(0,'v'),(1,'k'),(1,'v'),(2,'k'),(3,'k')]:
    w=W[f'blocks.{b}.attn.pool_{t}.pool.weight'][:,0]
    print(b,t,'energy map'); print(np.round((w**2).mean(0)/ (w**2).mean(0).sum(),3))
```

<details><summary>Sandbox output of code run 51 (1,533 characters)</summary>

```
0 q energy map
[[[0.003 0.009 0.007]
  [0.005 0.062 0.014]
  [0.006 0.01  0.008]]

 [[0.027 0.07  0.034]
  [0.075 0.229 0.142]
  [0.039 0.106 0.064]]

 [[0.005 0.007 0.004]
  [0.004 0.044 0.006]
  [0.005 0.008 0.007]]]
0 k energy map
[[[0.246 0.1   0.043]
  [0.123 0.071 0.036]
  [0.048 0.035 0.025]]

 [[0.042 0.024 0.016]
  [0.014 0.009 0.009]
  [0.02  0.009 0.009]]

 [[0.023 0.015 0.016]
  [0.014 0.008 0.008]
  [0.018 0.011 0.008]]]
0 v energy map
[[[0.278 0.105 0.044]
  [0.133 0.046 0.028]
  [0.05  0.022 0.024]]

 [[0.073 0.013 0.012]
  [0.016 0.007 0.006]
  [0.015 0.005 0.007]]

 [[0.056 0.007 0.01 ]
  [0.008 0.006 0.006]
  [0.013 0.005 0.005]]]
1 k energy map
[[[0.024 0.021 0.026]
  [0.02  0.023 0.031]
  [0.027 0.03  0.042]]

 [[0.052 0.037 0.06 ]
  [0.04  0.04  0.051]
  [0.061 0.068 0.099]]

 [[0.025 0.017 0.02 ]
  [0.024 0.026 0.031]
  [0.034 0.028 0.044]]]
1 v energy map
[[[0.02  0.015 0.019]
  [0.016 0.018 0.023]
  [0.021 0.022 0.026]]

 [[0.058 0.046 0.08 ]
  [0.045 0.044 0.068]
  [0.083 0.081 0.132]]

 [[0.02  0.016 0.024]
  [0.015 0.016 0.018]
  [0.022 0.02  0.032]]]
2 k energy map
[[[0.022 0.022 0.03 ]
  [0.02  0.023 0.027]
  [0.029 0.028 0.041]]

 [[0.039 0.045 0.065]
  [0.042 0.047 0.056]
  [0.056 0.058 0.093]]

 [[0.021 0.016 0.039]
  [0.023 0.018 0.029]
  [0.035 0.031 0.045]]]
3 k energy map
[[[0.006 0.006 0.008]
  [0.006 0.011 0.018]
  [0.008 0.015 0.028]]

 [[0.009 0.014 0.03 ]
  [0.015 0.091 0.14 ]
  [0.025 0.149 0.3  ]]

 [[0.007 0.006 0.009]
  [0.006 0.012 0.021]
  [0.008 0.017 0.035]]]
```

</details>

### Turn 52 · model

```python
import numpy as np
maps={}
for b in range(16):
    for t in 'qkv':
        w=W[f'blocks.{b}.attn.pool_{t}.pool.weight'][:,0]
        e=(w**2).mean(0); maps[(b,t)]=(e/e.sum()).ravel()
for b in range(16):
    print(b,'k~v %.2f'%np.corrcoef(maps[(b,'k')],maps[(b,'v')])[0,1],'q~k %.2f'%np.corrcoef(maps[(b,'q')],maps[(b,'k')])[0,1],
          'k~k(prev) %.2f'%(np.corrcoef(maps[(b,'k')],maps[(b-1,'k')])[0,1] if b>0 else np.nan),
          'q~q(prev) %.2f'%(np.corrcoef(maps[(b,'q')],maps[(b-1,'q')])[0,1] if b>0 else np.nan),
          'v~v(prev) %.2f'%(np.corrcoef(maps[(b,'v')],maps[(b-1,'v')])[0,1] if b>0 else np.nan))
```

<details><summary>Sandbox output of code run 52 (1,047 characters)</summary>

```
0 k~v 0.98 q~k -0.26 k~k(prev) nan q~q(prev) nan v~v(prev) nan
1 k~v 0.96 q~k 0.52 k~k(prev) -0.33 q~q(prev) 0.97 v~v(prev) -0.26
2 k~v 0.93 q~k 0.37 k~k(prev) 0.94 q~q(prev) 0.93 v~v(prev) 0.98
3 k~v 0.98 q~k 0.65 k~k(prev) 0.80 q~q(prev) 0.84 v~v(prev) 0.82
4 k~v 0.96 q~k 0.91 k~k(prev) 0.50 q~q(prev) 0.70 v~v(prev) 0.74
5 k~v 0.98 q~k -0.01 k~k(prev) 0.23 q~q(prev) 1.00 v~v(prev) 0.52
6 k~v 0.98 q~k 0.68 k~k(prev) 0.26 q~q(prev) 1.00 v~v(prev) 0.44
7 k~v 0.98 q~k 0.33 k~k(prev) 0.64 q~q(prev) 1.00 v~v(prev) 0.78
8 k~v 0.97 q~k 0.51 k~k(prev) 0.82 q~q(prev) 1.00 v~v(prev) 0.81
9 k~v 1.00 q~k 0.34 k~k(prev) 0.72 q~q(prev) 1.00 v~v(prev) 0.79
10 k~v 0.97 q~k 0.41 k~k(prev) 0.47 q~q(prev) 1.00 v~v(prev) 0.59
11 k~v 0.98 q~k 0.57 k~k(prev) 0.61 q~q(prev) 0.98 v~v(prev) 0.76
12 k~v 0.98 q~k 0.36 k~k(prev) 0.80 q~q(prev) 0.98 v~v(prev) 0.85
13 k~v 0.97 q~k 0.39 k~k(prev) 0.81 q~q(prev) 0.95 v~v(prev) 0.82
14 k~v 0.99 q~k 0.82 k~k(prev) 0.37 q~q(prev) 0.82 v~v(prev) 0.52
15 k~v 0.96 q~k 0.13 k~k(prev) 0.66 q~q(prev) 0.00 v~v(prev) 0.64
```

</details>

### Turn 53 · model

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
p='blocks.14.'; h=8; d=768
qkv=W[p+'attn.qkv.weight']
Wq=qkv[:d].reshape(h,96,-1)
Rc=np.log(np.sqrt((Wq**2).sum((0,2))))
kc=np.log(np.linalg.norm(W[p+'attn.pool_q.pool.weight'].reshape(96,-1),axis=1))
print('identity',np.corrcoef(Rc,kc)[0,1],'reverse',np.corrcoef(Rc,kc[::-1])[0,1])
best=max(((np.corrcoef(Rc,np.roll(kc,s))[0,1],s) for s in range(96)))
print('best roll',best)
# block structure? reshape check: maybe head-dim interleaving (e.g., transpose 8x12 or 12x8)
for a,bq in [(8,12),(12,8),(2,48),(48,2),(3,32),(32,3),(4,24),(24,4),(6,16),(16,6)]:
    perm=np.arange(96).reshape(a,bq).T.ravel()
    print(a,bq,'%.2f'%np.corrcoef(Rc,kc[perm])[0,1],'%.2f'%np.corrcoef(Rc[perm],kc)[0,1])
```

<details><summary>Sandbox output of code run 53 (266 characters)</summary>

```
identity -0.439041464024853 reverse -0.020605126532054967
best roll (np.float64(0.24149989635251065), 82)
8 12 -0.04 0.13
12 8 0.13 -0.04
2 48 -0.11 -0.20
48 2 -0.20 -0.11
3 32 0.22 0.17
32 3 0.17 0.22
4 24 -0.00 -0.23
24 4 -0.23 -0.00
6 16 0.15 0.25
16 6 0.25 0.15
```

</details>

### Turn 54 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for b in range(15):
    out=[]
    for a in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{a}']; r=np.linalg.norm(R,axis=1); R=R[r>0.01]; r=r[r>0.01]
        n=len(r); c=n//2
        # correlation of row i and mirrored row
        out.append('%s n=%d norm asym(left-right) %.2f'%(a,n,(r[:c].sum()-r[c+1:].sum())/r.sum()))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 54 (1,639 characters)</summary>

```
0 h n=104 norm asym(left-right) -0.02 | w n=104 norm asym(left-right) -0.02 | t n=15 norm asym(left-right) 0.14
1 h n=54 norm asym(left-right) 0.01 | w n=54 norm asym(left-right) 0.02 | t n=15 norm asym(left-right) -0.01
2 h n=52 norm asym(left-right) 0.03 | w n=52 norm asym(left-right) 0.02 | t n=15 norm asym(left-right) 0.00
3 h n=27 norm asym(left-right) -0.04 | w n=27 norm asym(left-right) 0.03 | t n=15 norm asym(left-right) 0.01
4 h n=26 norm asym(left-right) 0.05 | w n=26 norm asym(left-right) 0.06 | t n=15 norm asym(left-right) -0.00
5 h n=26 norm asym(left-right) 0.02 | w n=26 norm asym(left-right) 0.03 | t n=15 norm asym(left-right) 0.02
6 h n=26 norm asym(left-right) 0.05 | w n=26 norm asym(left-right) 0.07 | t n=15 norm asym(left-right) 0.03
7 h n=26 norm asym(left-right) -0.02 | w n=26 norm asym(left-right) 0.03 | t n=15 norm asym(left-right) -0.02
8 h n=26 norm asym(left-right) 0.09 | w n=26 norm asym(left-right) 0.07 | t n=15 norm asym(left-right) -0.00
9 h n=26 norm asym(left-right) 0.06 | w n=26 norm asym(left-right) 0.06 | t n=15 norm asym(left-right) -0.02
10 h n=26 norm asym(left-right) 0.15 | w n=26 norm asym(left-right) 0.01 | t n=15 norm asym(left-right) 0.04
11 h n=26 norm asym(left-right) 0.06 | w n=26 norm asym(left-right) 0.07 | t n=15 norm asym(left-right) -0.02
12 h n=26 norm asym(left-right) 0.06 | w n=26 norm asym(left-right) 0.05 | t n=15 norm asym(left-right) 0.08
13 h n=26 norm asym(left-right) 0.04 | w n=26 norm asym(left-right) 0.08 | t n=15 norm asym(left-right) -0.03
14 h n=26 norm asym(left-right) 0.02 | w n=26 norm asym(left-right) 0.06 | t n=15 norm asym(left-right) -0.01
```

</details>

### Turn 55 · model

```python
import numpy as np
x=W['blocks.0.attn.qkv.bias']; print(x.min(), np.argmin(x), np.sort(x)[:5], np.sort(x)[-5:])
# check for any tensors with values exactly round or repeated
for n,a in W.items():
    v=a.ravel()
    u,c=np.unique(v,return_counts=True)
    if c.max()>max(3,0.001*v.size) : print(n,'most repeated value',u[np.argmax(c)],c.max(),'of',v.size)
```

<details><summary>Sandbox output of code run 55 (128 characters)</summary>

```
-3.000214 122 [-3.000214  -1.6529684 -1.3056229 -1.2898693 -1.0088143] [0.95641685 1.7255172  2.3398783  2.393778   2.5873547 ]
```

</details>

### Turn 56 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in [1,6,10,12]:
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    nq=W[p+'attn.pool_q.norm_act.0.weight']; nk=W[p+'attn.pool_k.norm_act.0.weight']
    kq=W[p+'attn.pool_q.pool.weight'].reshape(96,-1); kk=W[p+'attn.pool_k.pool.weight'].reshape(96,-1)
    D=(kq*kk).sum(1)*nq*nk
    for j in range(h):
        Q=qkv[j*96:(j+1)*96]; K=qkv[d+j*96:d+(j+1)*96]
        M=Q.T@(D[:,None]*K); e=np.linalg.eigvalsh((M+M.T)/2)
        print(b,j,'top+ %.2f %.2f %.2f  top- %.2f %.2f %.2f  sum+ %.1f sum- %.1f'%(e[-1],e[-2],e[-3],e[0],e[1],e[2],e[e>0].sum(),e[e<0].sum()))
```

<details><summary>Sandbox output of code run 56 (964 characters)</summary>

```
1 0 top+ 0.37 0.30 0.24  top- -1.92 -1.37 -0.81  sum+ 2.3 sum- -6.6
1 1 top+ 0.87 0.81 0.74  top- -0.18 -0.17 -0.12  sum+ 6.6 sum- -1.4
6 0 top+ 1.02 0.86 0.72  top- -0.46 -0.37 -0.34  sum+ 10.2 sum- -7.6
6 1 top+ 0.89 0.71 0.65  top- -0.38 -0.37 -0.27  sum+ 11.4 sum- -5.6
6 2 top+ 0.80 0.72 0.62  top- -0.53 -0.31 -0.29  sum+ 10.4 sum- -6.9
6 3 top+ 0.42 0.33 0.28  top- -0.82 -0.76 -0.67  sum+ 5.7 sum- -11.7
10 0 top+ 0.77 0.48 0.42  top- -0.28 -0.23 -0.19  sum+ 5.3 sum- -3.8
10 1 top+ 0.75 0.45 0.40  top- -0.34 -0.25 -0.22  sum+ 4.7 sum- -3.9
10 2 top+ 0.23 0.20 0.18  top- -0.62 -0.55 -0.49  sum+ 3.4 sum- -5.2
10 3 top+ 0.70 0.42 0.34  top- -0.34 -0.30 -0.27  sum+ 4.8 sum- -4.2
12 0 top+ 0.47 0.19 0.17  top- -0.42 -0.18 -0.15  sum+ 3.3 sum- -3.1
12 1 top+ 0.31 0.18 0.15  top- -0.43 -0.24 -0.16  sum+ 3.0 sum- -3.2
12 2 top+ 0.51 0.20 0.14  top- -0.46 -0.17 -0.16  sum+ 3.2 sum- -3.2
12 3 top+ 0.47 0.18 0.17  top- -0.42 -0.17 -0.16  sum+ 3.2 sum- -3.1
```

</details>

### Turn 57 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def lnorm(x):
    x=x-x.mean(); return x/np.sqrt((x**2).mean()+1e-6)
for b in range(1,15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=qkv.shape[0]//3
    mu=W[p+'norm1.bias']   # crude: mean normalized token ~0
    out=[]
    for i,t in enumerate('qk'):
        kern=W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1)
        nw=W[p+f'attn.pool_{t}.norm_act.0.weight']; nb=W[p+f'attn.pool_{t}.norm_act.0.bias']
        r=[]
        for j in range(h):
            pre=qkv[i*d+j*96:i*d+(j+1)*96]@mu+bb[i*d+j*96:i*d+(j+1)*96]
            nh=lnorm(kern*pre)
            r.append(np.corrcoef(nw*nh,nb)[0,1])
        out.append(t+' '+' '.join('%.2f'%x for x in r))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 57 (719 characters)</summary>

```
1 q 0.11 0.09 | k 0.14 0.16
2 q 0.30 -0.10 | k 0.01 0.12
3 q -0.07 -0.13 0.06 -0.11 | k 0.31 0.34 0.23 0.42
4 q 0.01 -0.04 -0.03 0.14 | k 0.29 0.37 0.28 0.44
5 q -0.14 0.08 -0.21 -0.12 | k 0.39 0.30 0.41 0.28
6 q -0.19 0.18 0.11 -0.12 | k -0.00 0.27 0.44 -0.37
7 q -0.16 -0.32 -0.48 -0.25 | k -0.08 -0.08 -0.07 0.06
8 q -0.28 0.06 -0.05 -0.03 | k 0.22 0.42 0.21 -0.00
9 q -0.13 0.25 0.18 0.13 | k -0.13 0.25 0.31 0.39
10 q 0.14 0.22 -0.10 0.00 | k 0.45 0.28 0.37 0.23
11 q -0.09 0.31 -0.19 -0.08 | k 0.03 0.23 -0.15 -0.09
12 q 0.10 0.05 0.15 0.13 | k -0.09 0.15 -0.08 0.01
13 q 0.02 0.05 0.09 0.05 | k -0.19 -0.29 0.15 -0.01
14 q 0.07 0.33 -0.26 -0.07 0.12 -0.02 0.16 0.00 | k 0.09 0.04 -0.01 0.09 0.12 -0.08 0.07 0.07
```

</details>

### Turn 58 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def cosrows(A,B):
    return ((A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1))
for b in range(1,15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    out=[]
    for i,t in enumerate('qkv'):
        H=[qkv[i*d+j*96:i*d+(j+1)*96] for j in range(h)]
        r=[]
        for j in range(h):
            r.append(np.mean([cosrows(H[j],H[k]).mean() for k in range(h) if k!=j]))
        out.append(t+' '+' '.join('%.3f'%x for x in r))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 58 (1,217 characters)</summary>

```
1 q -0.020 -0.020 | k 0.055 0.055 | v 0.037 0.037
2 q 0.008 0.008 | k 0.009 0.009 | v -0.038 -0.038
3 q 0.049 0.034 0.074 0.068 | k 0.019 0.043 0.042 0.041 | v 0.013 -0.006 0.016 0.013
4 q 0.011 0.008 0.019 0.025 | k 0.020 0.029 0.014 0.026 | v -0.004 0.001 -0.004 -0.009
5 q 0.035 0.040 0.033 0.030 | k 0.040 0.040 0.033 0.027 | v 0.009 0.009 -0.000 0.005
6 q -0.014 0.010 0.001 -0.018 | k 0.001 0.019 0.007 0.005 | v -0.001 0.004 0.009 0.003
7 q 0.021 -0.005 -0.007 0.010 | k 0.024 0.014 0.008 0.021 | v 0.005 0.000 -0.005 -0.000
8 q 0.016 -0.003 0.021 0.011 | k 0.021 0.024 0.024 0.019 | v 0.005 -0.001 0.001 0.008
9 q -0.005 0.014 0.022 -0.000 | k 0.016 0.016 0.014 0.006 | v 0.001 0.008 0.007 -0.003
10 q 0.026 0.014 -0.002 0.029 | k 0.025 0.008 -0.002 0.021 | v 0.007 0.002 0.006 0.003
11 q 0.003 0.008 0.010 0.007 | k 0.010 0.004 0.009 0.007 | v 0.002 -0.003 -0.001 -0.002
12 q 0.001 0.004 0.001 0.006 | k 0.006 0.005 0.008 0.001 | v -0.006 -0.000 -0.004 -0.010
13 q 0.016 0.018 0.007 0.006 | k 0.006 0.015 0.003 0.004 | v 0.005 0.004 -0.004 0.004
14 q 0.040 0.044 0.034 0.040 0.036 0.031 0.041 0.030 | k 0.027 0.029 0.026 0.024 0.025 0.025 0.025 0.020 | v 0.002 -0.002 0.003 -0.004 -0.006 0.003 -0.001 -0.001
```

</details>

### Turn 59 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    pr=W[p+'attn.project.0.weight']
    if pr.shape[0]!=qkv.shape[1]: 
        print(b,'skip'); continue
    gq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    gv=W[p+'attn.pool_v.norm_act.0.weight']*W[p+'attn.pool_v.pool.weight'].reshape(96,-1).sum(1)
    rq=[];rv=[];cc=[]
    for j in range(h):
        P=pr[:,j*96:(j+1)*96]
        Oq=P@(gq[:,None]*qkv[j*96:(j+1)*96]); Ov=P@(gv[:,None]*qkv[2*d+j*96:2*d+(j+1)*96])
        rq.append(np.trace(Oq)/np.linalg.norm(Oq)); rv.append(np.trace(Ov)/np.linalg.norm(Ov))
        cc.append(np.corrcoef(Oq.ravel(),Ov.ravel())[0,1])
    print(b,'Qres trace',np.round(rq,2),' V trace',np.round(rv,2),' corr(Oq,Ov)',np.round(cc,2))
```

<details><summary>Sandbox output of code run 59 (1,460 characters)</summary>

```
0 Qres trace [-0.33]  V trace [-6.11]  corr(Oq,Ov) [-0.16]
1 skip
2 Qres trace [1.37 0.76]  V trace [-2.83 -2.83]  corr(Oq,Ov) [-0.35 -0.35]
3 skip
4 Qres trace [-0.53 -0.72  0.33 -0.28]  V trace [-1.13 -0.94 -2.64 -1.28]  corr(Oq,Ov) [-0.28 -0.35 -0.28 -0.3 ]
5 Qres trace [-0.81 -0.12  0.02 -0.04]  V trace [-0.87 -0.95 -1.01 -1.99]  corr(Oq,Ov) [-0.24 -0.25 -0.27 -0.1 ]
6 Qres trace [ 0.18 -0.17 -0.03 -0.2 ]  V trace [-2.48 -0.32 -1.75 -2.05]  corr(Oq,Ov) [-0.22 -0.2  -0.19  0.05]
7 Qres trace [-0.39  0.38  1.46 -0.37]  V trace [-0.87 -2.31 -2.98 -1.25]  corr(Oq,Ov) [-0.17 -0.2  -0.26 -0.23]
8 Qres trace [ 0.35 -0.6  -0.15 -0.61]  V trace [-1.66  0.26 -1.85 -1.6 ]  corr(Oq,Ov) [-0.11 -0.23 -0.13 -0.18]
9 Qres trace [0.58 0.45 0.67 0.04]  V trace [-1.75 -1.29 -1.1  -1.44]  corr(Oq,Ov) [-0.15 -0.12 -0.14 -0.17]
10 Qres trace [0.94 1.55 1.63 1.45]  V trace [-1.1  -0.84 -1.24 -1.06]  corr(Oq,Ov) [-0.05 -0.04 -0.02 -0.07]
11 Qres trace [0.69 0.52 0.98 0.72]  V trace [-1.05 -0.9  -1.94 -1.68]  corr(Oq,Ov) [-0.06 -0.03 -0.14 -0.09]
12 Qres trace [1.1  0.73 0.79 0.77]  V trace [-1.36 -1.5  -1.39 -1.47]  corr(Oq,Ov) [-0.04 -0.05 -0.05 -0.04]
13 Qres trace [-0.32 -0.02  0.01 -0.1 ]  V trace [-1.15 -1.01 -1.18 -1.23]  corr(Oq,Ov) [-0.05 -0.07 -0.01 -0.03]
14 skip
15 Qres trace [ 0.08  0.05  0.01 -0.01  0.05  0.   -0.06 -0.01]  V trace [-0.65 -0.66 -0.75 -0.81 -0.66 -0.65 -0.7  -0.76]  corr(Oq,Ov) [ 0.02  0.01 -0.   -0.    0.   -0.   -0.01  0.01]
```

</details>

### Turn 60 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def lnorm(x):
    x=x-x.mean(); return x/np.sqrt((x**2).mean()+1e-6)
for b in range(0,15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=qkv.shape[0]//3
    mu=W[p+'norm1.bias']
    nbk=W[p+'attn.pool_k.norm_act.0.bias']
    res={}
    for i,t in enumerate('qk'):
        kern=W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1)
        nw=W[p+f'attn.pool_{t}.norm_act.0.weight']
        r=[]
        for j in range(h):
            pre=qkv[i*d+j*96:i*d+(j+1)*96]@mu+bb[i*d+j*96:i*d+(j+1)*96]
            r.append(np.corrcoef(nw*lnorm(kern*pre),nbk)[0,1])
        res[t]=r
    print(b,'q~nbk',' '.join('%.2f'%x for x in res['q']),'| k~nbk',' '.join('%.2f'%x for x in res['k']))
```

<details><summary>Sandbox output of code run 60 (854 characters)</summary>

```
0 q~nbk 0.04 | k~nbk 0.24
1 q~nbk -0.04 -0.16 | k~nbk 0.14 0.16
2 q~nbk -0.41 0.10 | k~nbk 0.01 0.12
3 q~nbk 0.00 0.14 0.04 0.21 | k~nbk 0.31 0.34 0.23 0.42
4 q~nbk 0.20 0.17 -0.10 0.30 | k~nbk 0.29 0.37 0.28 0.44
5 q~nbk -0.10 -0.00 -0.17 -0.01 | k~nbk 0.39 0.30 0.41 0.28
6 q~nbk -0.36 0.26 0.25 -0.21 | k~nbk -0.00 0.27 0.44 -0.37
7 q~nbk 0.24 0.13 0.28 0.06 | k~nbk -0.08 -0.08 -0.07 0.06
8 q~nbk -0.06 0.29 -0.09 -0.43 | k~nbk 0.22 0.42 0.21 -0.00
9 q~nbk -0.25 0.40 0.49 0.42 | k~nbk -0.13 0.25 0.31 0.39
10 q~nbk 0.51 0.44 0.16 0.28 | k~nbk 0.45 0.28 0.37 0.23
11 q~nbk -0.29 0.31 -0.36 -0.15 | k~nbk 0.03 0.23 -0.15 -0.09
12 q~nbk 0.13 0.00 0.04 -0.17 | k~nbk -0.09 0.15 -0.08 0.01
13 q~nbk -0.09 -0.05 -0.13 0.02 | k~nbk -0.19 -0.29 0.15 -0.01
14 q~nbk 0.04 -0.07 0.15 0.15 0.05 0.06 -0.02 0.05 | k~nbk 0.09 0.04 -0.01 0.09 0.12 -0.08 0.07 0.07
```

</details>

### Turn 61 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b in [1,3,14]:
    p=f'blocks.{b}.'
    P=W[p+'project.weight']; pb=W[p+'project.bias']
    n1w=W[p+'norm1.weight']; n1b=W[p+'norm1.bias']
    cn=np.linalg.norm(P,axis=0); rn=np.linalg.norm(P,axis=1)
    print(b,'col norm pct',np.percentile(cn,[0,5,50,95,100]),'argmin col',np.argsort(cn)[:3],'n1w there',n1w[np.argsort(cn)[:3]])
    print('  corr colnorm~|n1w| %.2f'%spearmanr(cn,np.abs(n1w))[0],' qkv colnorm~|n1w| %.2f'%spearmanr(np.linalg.norm(W[p+'attn.qkv.weight'],axis=0),np.abs(n1w))[0])
    print('  top rows',np.argsort(-rn)[:4],np.sort(rn)[::-1][:4],' top |bias|',np.argsort(-np.abs(pb))[:4],np.sort(np.abs(pb))[::-1][:4])
    s=np.linalg.svd(P,compute_uv=False); print('  sv',s[:5],s[-5:])
```

<details><summary>Sandbox output of code run 61 (1,000 characters)</summary>

```
1 col norm pct [0.177 0.917 1.094 1.172 1.187] argmin col [19 88  7] n1w there [0.    1.666 1.411]
  corr colnorm~|n1w| -0.13  qkv colnorm~|n1w| -0.40
  top rows [113 123 101  79] [1.087 1.086 1.057 1.053]  top |bias| [ 93  16  78 120] [2.857 1.035 0.92  0.885]
  sv [2.728 2.437 2.149 2.093 1.967] [0.113 0.105 0.102 0.098 0.081]
3 col norm pct [1.189 1.245 1.379 1.591 2.131] argmin col [ 30 132 149] n1w there [1.016 1.281 2.43 ]
  corr colnorm~|n1w| -0.15  qkv colnorm~|n1w| -0.19
  top rows [243 168 172 158] [1.615 1.589 1.557 1.483]  top |bias| [381 101 205 165] [3.42  2.441 1.377 0.98 ]
  sv [4.972 3.461 3.384 3.257 3.2  ] [0.238 0.222 0.22  0.214 0.168]
14 col norm pct [1.875 2.017 2.141 2.302 4.182] argmin col [345 341 276] n1w there [1.456 1.56  0.328]
  corr colnorm~|n1w| -0.20  qkv colnorm~|n1w| -0.28
  top rows [378 732 394 373] [6.3   3.714 2.511 2.332]  top |bias| [378 732  42 394] [9.458 2.346 1.773 1.54 ]
  sv [6.978 6.831 5.898 5.367 5.115] [0.373 0.367 0.359 0.349 0.173]
```

</details>

### Turn 62 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
w=W['blocks.14.attn.pool_q.pool.weight'][:,0]
kc=np.linalg.norm(w.reshape(96,-1),axis=1)
big=kc>0.4
for name,sel in [('big',big),('small',~big)]:
    e=(w[sel]**2).mean(0); print(name,sel.sum()); print(np.round(e/e.sum(),3))
    m=w[sel].mean(0); print('mean kernel'); print(np.round(m,3))
for b in [1,3]:
    w2=W[f'blocks.{b}.attn.pool_q.pool.weight'][:,0]; e=(w2**2).mean(0); print(b); print(np.round(e/e.sum(),3))
```

<details><summary>Sandbox output of code run 62 (1,322 characters)</summary>

```
big 18
[[[0.024 0.008 0.003]
  [0.007 0.01  0.005]
  [0.004 0.006 0.03 ]]

 [[0.011 0.055 0.033]
  [0.028 0.271 0.156]
  [0.02  0.161 0.087]]

 [[0.012 0.002 0.002]
  [0.014 0.008 0.009]
  [0.003 0.013 0.015]]]
mean kernel
[[[ 0.054  0.046  0.021]
  [ 0.038  0.036 -0.003]
  [ 0.008 -0.01  -0.048]]

 [[ 0.05   0.091  0.07 ]
  [ 0.076  0.155  0.124]
  [ 0.046  0.113  0.087]]

 [[-0.026  0.003  0.   ]
  [-0.03   0.027  0.028]
  [-0.019  0.021  0.024]]]
small 78
[[[0.04  0.017 0.023]
  [0.033 0.041 0.035]
  [0.035 0.043 0.044]]

 [[0.027 0.033 0.038]
  [0.027 0.094 0.064]
  [0.028 0.062 0.051]]

 [[0.029 0.03  0.024]
  [0.033 0.033 0.029]
  [0.03  0.026 0.031]]]
mean kernel
[[[-0.004  0.003  0.006]
  [-0.002 -0.002 -0.001]
  [ 0.002  0.001 -0.003]]

 [[ 0.005  0.011  0.018]
  [ 0.004  0.013  0.014]
  [ 0.009  0.014  0.01 ]]

 [[-0.007 -0.003  0.004]
  [-0.007 -0.005 -0.   ]
  [-0.003  0.001 -0.004]]]
1
[[[0.013 0.016 0.012]
  [0.017 0.033 0.018]
  [0.012 0.02  0.017]]

 [[0.046 0.052 0.048]
  [0.055 0.17  0.093]
  [0.044 0.094 0.069]]

 [[0.015 0.015 0.016]
  [0.019 0.03  0.024]
  [0.015 0.019 0.017]]]
3
[[[0.009 0.011 0.012]
  [0.012 0.016 0.014]
  [0.011 0.013 0.013]]

 [[0.053 0.08  0.069]
  [0.065 0.155 0.087]
  [0.065 0.107 0.097]]

 [[0.011 0.013 0.011]
  [0.012 0.015 0.013]
  [0.013 0.014 0.013]]]
```

</details>

### Turn 63 · model

```python
import numpy as np
from scipy.stats import kurtosis
w=W['blocks.14.attn.pool_q.pool.weight'][:,0].reshape(96,-1)
kc=np.linalg.norm(w,axis=1); small=kc<0.4
print('small entries kurt',kurtosis(w[small].ravel()),'std',w[small].std())
# per-channel center fraction
cf=(w[:,13]**2)/(w**2).sum(1)
print('center frac small',np.percentile(cf[small],[10,50,90]),'big',np.percentile(cf[~small],[10,50,90]))
for b in [1,3,4,8,13]:
    w2=W[f'blocks.{b}.attn.pool_q.pool.weight'][:,0].reshape(96,-1); cf2=(w2[:,13]**2)/(w2**2).sum(1)
    tslice=(w2[:,9:18]**2).sum(1)/(w2**2).sum(1)
    print(b,'center frac pct',np.percentile(cf2,[10,50,90]),'mid-t frac',np.percentile(tslice,[10,50,90]))
tslice=(w[:,9:18]**2).sum(1)/(w**2).sum(1)
print(14,'mid-t frac small',np.percentile(tslice[small],[10,50,90]),'big',np.percentile(tslice[~small],[10,50,90]))
```

<details><summary>Sandbox output of code run 63 (727 characters)</summary>

```
small entries kurt 1.2238927 std 0.036280796
center frac small [0.00180432 0.03495478 0.18799652] big [0.17667637 0.2465695  0.31197188]
1 center frac pct [0.00146546 0.13619474 0.44889571] mid-t frac [0.20459772 0.82312241 0.95432764]
3 center frac pct [0.00336383 0.15692115 0.33496058] mid-t frac [0.43318769 0.86325639 0.974246  ]
4 center frac pct [0.0156521  0.48465142 0.91765034] mid-t frac [0.49239267 0.88829935 0.96626481]
8 center frac pct [0.01863943 0.62732199 0.86294469] mid-t frac [0.59597981 0.8792457  0.94191024]
13 center frac pct [0.00224113 0.04602478 0.26592316] mid-t frac [0.18481499 0.42625792 0.69797555]
14 mid-t frac small [0.16448495 0.3302111  0.59607338] big [0.70760674 0.81979021 0.8883559 ]
```

</details>

### Turn 64 · model

```python
import numpy as np
def symscore(R):
    r=np.linalg.norm(R,axis=1); R=R[r>0.01]
    n=len(R); c=n//2
    if n%2==0: return np.nan
    R=R-R.mean(0)
    A=R[c+1:]; B=R[:c][::-1]
    return np.mean([np.corrcoef(A[i],B[i])[0,1] for i in range(len(A))])
for b in range(15):
    print(b,'h sym %.2f w sym %.2f t sym %.2f'%(symscore(W[f'blocks.{b}.attn.rel_pos_h']),symscore(W[f'blocks.{b}.attn.rel_pos_w']),symscore(W[f'blocks.{b}.attn.rel_pos_t'])))
```

<details><summary>Sandbox output of code run 64 (508 characters)</summary>

```
0 h sym nan w sym nan t sym -0.19
1 h sym nan w sym nan t sym 0.16
2 h sym nan w sym nan t sym 0.16
3 h sym 0.12 w sym 0.04 t sym 0.00
4 h sym nan w sym nan t sym 0.18
5 h sym nan w sym nan t sym -0.10
6 h sym nan w sym nan t sym -0.13
7 h sym nan w sym nan t sym 0.15
8 h sym nan w sym nan t sym -0.08
9 h sym nan w sym nan t sym -0.13
10 h sym nan w sym nan t sym -0.13
11 h sym nan w sym nan t sym 0.03
12 h sym nan w sym nan t sym 0.07
13 h sym nan w sym nan t sym 0.11
14 h sym nan w sym nan t sym 0.17
```

</details>

### Turn 65 · model

```python
import numpy as np
zero={0:48,1:26,2:24,3:13,14:13}
def sym(R,z):
    R=R-R.mean(0)
    n=min(z,len(R)-1-z)
    A=np.array([np.corrcoef(R[z+d],R[z-d])[0,1] for d in range(1,n+1)])
    return A
for b in range(15):
    z=zero.get(b,12)
    sh=sym(W[f'blocks.{b}.attn.rel_pos_h'],z); sw=sym(W[f'blocks.{b}.attn.rel_pos_w'],z)
    st=sym(W[f'blocks.{b}.attn.rel_pos_t'],7)
    print(b,'h sym %.2f (near %.2f) w sym %.2f (near %.2f) t sym %.2f (near %.2f)'%(sh.mean(),sh[:3].mean(),sw.mean(),sw[:3].mean(),st.mean(),st[:2].mean()))
```

<details><summary>Sandbox output of code run 65 (1,115 characters)</summary>

```
0 h sym -0.08 (near 0.41) w sym 0.03 (near 0.39) t sym -0.19 (near -0.05)
1 h sym 0.02 (near 0.45) w sym 0.15 (near 0.56) t sym 0.16 (near 0.14)
2 h sym 0.15 (near 0.40) w sym 0.17 (near 0.37) t sym 0.16 (near 0.16)
3 h sym 0.12 (near 0.26) w sym 0.04 (near -0.01) t sym 0.00 (near -0.27)
4 h sym -0.10 (near -0.00) w sym -0.04 (near -0.16) t sym 0.18 (near -0.13)
5 h sym -0.04 (near 0.14) w sym -0.10 (near -0.19) t sym -0.10 (near -0.34)
6 h sym -0.06 (near 0.11) w sym -0.16 (near -0.04) t sym -0.13 (near -0.49)
7 h sym -0.09 (near -0.07) w sym -0.04 (near -0.01) t sym 0.15 (near -0.26)
8 h sym -0.07 (near 0.10) w sym -0.06 (near 0.09) t sym -0.08 (near -0.34)
9 h sym -0.03 (near 0.05) w sym -0.14 (near 0.12) t sym -0.13 (near -0.07)
10 h sym -0.27 (near -0.14) w sym 0.07 (near 0.28) t sym -0.13 (near -0.12)
11 h sym -0.19 (near -0.20) w sym 0.19 (near 0.37) t sym 0.03 (near -0.14)
12 h sym -0.07 (near -0.16) w sym 0.10 (near 0.21) t sym 0.07 (near 0.06)
13 h sym -0.10 (near -0.13) w sym 0.11 (near 0.08) t sym 0.11 (near 0.15)
14 h sym -0.18 (near 0.18) w sym 0.13 (near 0.40) t sym 0.17 (near 0.06)
```

</details>

### Turn 66 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    pr=W[p+'attn.project.0.weight']
    gq=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
    gv=W[p+'attn.pool_v.norm_act.0.weight']*W[p+'attn.pool_v.pool.weight'].reshape(96,-1).sum(1)
    cc=[];cc2=[]
    for j in range(h):
        P=pr[:,j*96:(j+1)*96]
        Oq=P@(gq[:,None]*qkv[j*96:(j+1)*96]); Ov=P@(gv[:,None]*qkv[2*d+j*96:2*d+(j+1)*96])
        cc.append(np.corrcoef(Oq.ravel(),Ov.ravel())[0,1])
        # channel-space version: corr of (gq*Q) and (gv*V) rows matched by channel
        A=gq[:,None]*qkv[j*96:(j+1)*96]; B=gv[:,None]*qkv[2*d+j*96:2*d+(j+1)*96]
        cc2.append(np.corrcoef(A.ravel(),B.ravel())[0,1])
    print(b,'corr(Oq,Ov)',np.round(cc,2),' corr(gqQ,gvV)',np.round(cc2,3))
```

<details><summary>Sandbox output of code run 66 (1,379 characters)</summary>

```
0 corr(Oq,Ov) [-0.16]  corr(gqQ,gvV) [-0.176]
1 corr(Oq,Ov) [-0.28 -0.72]  corr(gqQ,gvV) [-0.239 -0.687]
2 corr(Oq,Ov) [-0.35 -0.35]  corr(gqQ,gvV) [-0.316 -0.323]
3 corr(Oq,Ov) [-0.67 -0.59 -0.61 -0.61]  corr(gqQ,gvV) [-0.641 -0.532 -0.605 -0.581]
4 corr(Oq,Ov) [-0.28 -0.35 -0.28 -0.3 ]  corr(gqQ,gvV) [-0.299 -0.319 -0.259 -0.285]
5 corr(Oq,Ov) [-0.24 -0.25 -0.27 -0.1 ]  corr(gqQ,gvV) [-0.244 -0.269 -0.256 -0.091]
6 corr(Oq,Ov) [-0.22 -0.2  -0.19  0.05]  corr(gqQ,gvV) [-0.195 -0.228 -0.198  0.019]
7 corr(Oq,Ov) [-0.17 -0.2  -0.26 -0.23]  corr(gqQ,gvV) [-0.175 -0.192 -0.186 -0.235]
8 corr(Oq,Ov) [-0.11 -0.23 -0.13 -0.18]  corr(gqQ,gvV) [-0.122 -0.23  -0.127 -0.162]
9 corr(Oq,Ov) [-0.15 -0.12 -0.14 -0.17]  corr(gqQ,gvV) [-0.143 -0.132 -0.152 -0.15 ]
10 corr(Oq,Ov) [-0.05 -0.04 -0.02 -0.07]  corr(gqQ,gvV) [-0.075 -0.055 -0.026 -0.073]
11 corr(Oq,Ov) [-0.06 -0.03 -0.14 -0.09]  corr(gqQ,gvV) [-0.066 -0.034 -0.112 -0.077]
12 corr(Oq,Ov) [-0.04 -0.05 -0.05 -0.04]  corr(gqQ,gvV) [-0.037 -0.051 -0.049 -0.037]
13 corr(Oq,Ov) [-0.05 -0.07 -0.01 -0.03]  corr(gqQ,gvV) [-0.052 -0.086 -0.022 -0.024]
14 corr(Oq,Ov) [ 0.   -0.01 -0.    0.02  0.01 -0.01 -0.01  0.02]  corr(gqQ,gvV) [-0.007 -0.009 -0.012  0.008  0.008 -0.009 -0.006  0.017]
15 corr(Oq,Ov) [ 0.02  0.01 -0.   -0.    0.   -0.   -0.01  0.01]  corr(gqQ,gvV) [ 0.01   0.009  0.003 -0.005  0.001 -0.005 -0.004  0.011]
```

</details>

### Turn 67 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    out={'QK':[],'QV':[],'KV':[]}
    for j in range(h):
        A={t:(g[t][:,None]*qkv[i*d+j*96:i*d+(j+1)*96]).ravel() for i,t in enumerate('qkv')}
        out['QK'].append(np.corrcoef(A['q'],A['k'])[0,1]); out['QV'].append(np.corrcoef(A['q'],A['v'])[0,1]); out['KV'].append(np.corrcoef(A['k'],A['v'])[0,1])
    print(b,' '.join('%s %s'%(k,np.round(v,3)) for k,v in out.items()))
```

<details><summary>Sandbox output of code run 67 (1,414 characters)</summary>

```
0 QK [0.162] QV [-0.176] KV [-0.194]
1 QK [-0.002  0.573] QV [-0.239 -0.687] KV [-0.208 -0.45 ]
2 QK [0.155 0.272] QV [-0.316 -0.323] KV [-0.148 -0.257]
3 QK [0.523 0.337 0.414 0.363] QV [-0.641 -0.532 -0.605 -0.581] KV [-0.427 -0.322 -0.396 -0.358]
4 QK [0.451 0.31  0.33  0.277] QV [-0.299 -0.319 -0.259 -0.285] KV [-0.308 -0.236 -0.242 -0.277]
5 QK [0.223 0.265 0.247 0.12 ] QV [-0.244 -0.269 -0.256 -0.091] KV [-0.115 -0.136 -0.136 -0.072]
6 QK [ 0.194  0.288  0.213 -0.26 ] QV [-0.195 -0.228 -0.198  0.019] KV [-0.09  -0.178 -0.138 -0.175]
7 QK [0.124 0.108 0.026 0.232] QV [-0.175 -0.192 -0.186 -0.235] KV [-0.128 -0.069 -0.096 -0.161]
8 QK [0.028 0.201 0.124 0.196] QV [-0.122 -0.23  -0.127 -0.162] KV [-0.058 -0.136 -0.077 -0.109]
9 QK [0.085 0.073 0.113 0.132] QV [-0.143 -0.132 -0.152 -0.15 ] KV [-0.074 -0.081 -0.095 -0.045]
10 QK [ 0.12   0.09  -0.133  0.076] QV [-0.075 -0.055 -0.026 -0.073] KV [-0.076 -0.058 -0.083 -0.068]
11 QK [0.069 0.206 0.09  0.081] QV [-0.066 -0.034 -0.112 -0.077] KV [-0.057 -0.057 -0.05  -0.037]
12 QK [ 0.016 -0.036  0.017  0.02 ] QV [-0.037 -0.051 -0.049 -0.037] KV [-0.022 -0.032 -0.025 -0.029]
13 QK [0.113 0.144 0.059 0.022] QV [-0.052 -0.086 -0.022 -0.024] KV [-0.044 -0.054 -0.01  -0.008]
14 QK [0.094 0.132 0.098 0.118 0.129 0.089 0.114 0.122] QV [-0.007 -0.009 -0.012  0.008  0.008 -0.009 -0.006  0.017] KV [ 0.005 -0.014  0.002  0.003  0.014  0.004  0.004 -0.012]
```

</details>

### Turn 68 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for b in [5,6,7]:
    p=f'blocks.{b}.'; h=4
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=384
    g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    A={(t,j):(g[t][:,None]*qkv[i*d+j*96:i*d+(j+1)*96]).ravel() for i,t in enumerate('qkv') for j in range(h)}
    for a,c in [('q','k'),('q','v'),('k','v'),('q','q'),('k','k'),('v','v')]:
        M=np.array([[np.corrcoef(A[(a,i)],A[(c,j)])[0,1] for j in range(h)] for i in range(h)])
        print(b,a,c);print(M)
```

<details><summary>Sandbox output of code run 68 (2,326 characters)</summary>

```
5 q k
[[ 0.223  0.012  0.017  0.016]
 [ 0.028  0.265  0.026 -0.004]
 [ 0.009  0.009  0.247 -0.019]
 [ 0.004 -0.008  0.003  0.12 ]]
5 q v
[[-0.244 -0.036 -0.039 -0.005]
 [-0.052 -0.269 -0.017  0.01 ]
 [-0.021 -0.041 -0.256 -0.005]
 [ 0.01  -0.031 -0.011 -0.091]]
5 k v
[[-0.115 -0.014 -0.005 -0.012]
 [-0.022 -0.136 -0.005  0.004]
 [-0.005 -0.001 -0.136 -0.004]
 [-0.002 -0.013  0.024 -0.072]]
5 q q
[[1.    0.035 0.069 0.031]
 [0.035 1.    0.078 0.061]
 [0.069 0.078 1.    0.046]
 [0.031 0.061 0.046 1.   ]]
5 k k
[[1.    0.097 0.057 0.086]
 [0.097 1.    0.11  0.059]
 [0.057 0.11  1.    0.05 ]
 [0.086 0.059 0.05  1.   ]]
5 v v
[[ 1.     0.071 -0.025  0.001]
 [ 0.071  1.     0.016 -0.009]
 [-0.025  0.016  1.     0.008]
 [ 0.001 -0.009  0.008  1.   ]]
6 q k
[[ 0.194  0.009 -0.003  0.   ]
 [ 0.003  0.288  0.011  0.006]
 [-0.006  0.03   0.213 -0.014]
 [-0.028  0.     0.012 -0.26 ]]
6 q v
[[-0.195 -0.01  -0.024 -0.029]
 [-0.019 -0.228 -0.05  -0.011]
 [ 0.002 -0.04  -0.198 -0.003]
 [-0.011 -0.008  0.002  0.019]]
6 k v
[[-0.09  -0.007  0.017 -0.041]
 [-0.017 -0.178 -0.015 -0.01 ]
 [-0.    -0.004 -0.138  0.017]
 [-0.004  0.003  0.006 -0.175]]
6 q q
[[ 1.     0.008  0.024 -0.053]
 [ 0.008  1.     0.115 -0.011]
 [ 0.024  0.115  1.    -0.   ]
 [-0.053 -0.011 -0.     1.   ]]
6 k k
[[ 1.     0.013  0.007  0.003]
 [ 0.013  1.     0.022  0.017]
 [ 0.007  0.022  1.    -0.006]
 [ 0.003  0.017 -0.006  1.   ]]
6 v v
[[ 1.     0.011 -0.015  0.011]
 [ 0.011  1.     0.048 -0.009]
 [-0.015  0.048  1.     0.01 ]
 [ 0.011 -0.009  0.01   1.   ]]
7 q k
[[ 0.124  0.015  0.004  0.008]
 [ 0.008  0.108 -0.008  0.03 ]
 [ 0.017 -0.01   0.026  0.012]
 [ 0.014  0.02  -0.015  0.232]]
7 q v
[[-0.175 -0.023 -0.019 -0.011]
 [-0.017 -0.192  0.007 -0.016]
 [-0.005  0.013 -0.186 -0.005]
 [-0.019 -0.012  0.019 -0.235]]
7 k v
[[-0.128  0.004 -0.037  0.004]
 [ 0.002 -0.069  0.011 -0.019]
 [-0.017  0.011 -0.096  0.009]
 [-0.019 -0.011  0.021 -0.161]]
7 q q
[[ 1.     0.06   0.018  0.086]
 [ 0.06   1.     0.001  0.021]
 [ 0.018  0.001  1.    -0.012]
 [ 0.086  0.021 -0.012  1.   ]]
7 k k
[[ 1.     0.03  -0.005  0.01 ]
 [ 0.03   1.    -0.018  0.015]
 [-0.005 -0.018  1.    -0.001]
 [ 0.01   0.015 -0.001  1.   ]]
7 v v
[[ 1.     0.001  0.011  0.021]
 [ 0.001  1.    -0.024  0.011]
 [ 0.011 -0.024  1.    -0.012]
 [ 0.021  0.011 -0.012  1.   ]]
```

</details>

### Turn 69 · model

```python
import numpy as np
for b in [5,6,7]:
    a=W[f'blocks.{b}.attn.qkv.weight']
    i=np.unravel_index(np.argmin(a),a.shape); j=np.unravel_index(np.argmax(a),a.shape)
    print(b,'min',a[i],i,'row group',i[0]//96,' max',a[j],j,'group',j[0]//96)
    # per head-group extremes
    g=a.reshape(12,96,-1)
    print('  per group min',np.round(g.min((1,2)),2)); print('  per group max',np.round(g.max((1,2)),2))
    bb=W[f'blocks.{b}.attn.qkv.bias'].reshape(12,96)
    print('  bias mean per group',np.round(bb.mean(1),3))
    print('  bias skew per group',np.round(((bb-bb.mean(1,keepdims=True))**3).mean(1)/bb.std(1)**3,2))
    print('  weight skew per group',np.round(((g-g.mean((1,2),keepdims=True))**3).mean((1,2))/g.std((1,2))**3,3))
```

<details><summary>Sandbox output of code run 69 (1,800 characters)</summary>

```
5 min -0.50574356 (np.int64(396), np.int64(381)) row group 4  max 0.6401045 (np.int64(541), np.int64(276)) group 5
  per group min [-0.36 -0.4  -0.46 -0.37 -0.51 -0.39 -0.39 -0.33 -0.39 -0.35 -0.37 -0.33]
  per group max [0.38 0.39 0.46 0.36 0.37 0.64 0.4  0.35 0.36 0.38 0.38 0.31]
  bias mean per group [-0.03   0.048  0.045  0.068  0.008  0.051  0.032 -0.006 -0.038 -0.054
 -0.011 -0.048]
  bias skew per group [ 0.41  1.62  1.13  2.04 -0.04  0.23  0.21 -0.16 -4.68 -2.9  -4.96 -5.98]
  weight skew per group [ 0.023  0.017  0.006 -0.025 -0.028  0.042 -0.003 -0.001 -0.028 -0.008
  0.014 -0.017]
6 min -0.90618354 (np.int64(1080), np.int64(276)) row group 11  max 0.50221944 (np.int64(572), np.int64(381)) group 5
  per group min [-0.56 -0.45 -0.41 -0.43 -0.42 -0.33 -0.34 -0.43 -0.35 -0.4  -0.39 -0.91]
  per group max [0.36 0.4  0.4  0.41 0.47 0.5  0.37 0.36 0.34 0.37 0.37 0.49]
  bias mean per group [ 0.044  0.009 -0.034 -0.042 -0.173 -0.015  0.028  0.025 -0.025  0.012
  0.02   0.052]
  bias skew per group [ 1.66  1.13 -1.65 -1.31 -0.26 -0.49  0.22 -0.17 -2.77 -2.89  2.52  1.33]
  weight skew per group [-0.032 -0.022 -0.006  0.003 -0.012  0.002  0.008 -0.003 -0.015 -0.011
  0.003 -0.061]
7 min -0.49054778 (np.int64(813), np.int64(78)) row group 8  max 0.66347927 (np.int64(813), np.int64(276)) group 8
  per group min [-0.43 -0.41 -0.4  -0.38 -0.47 -0.35 -0.39 -0.43 -0.49 -0.36 -0.35 -0.36]
  per group max [0.36 0.39 0.39 0.41 0.42 0.36 0.34 0.4  0.66 0.37 0.39 0.33]
  bias mean per group [-0.01   0.025  0.002 -0.01  -0.047 -0.105  0.132  0.026 -0.029  0.012
  0.004 -0.037]
  bias skew per group [ 0.78  0.49  3.88 -0.68 -0.49 -0.24  0.36  0.36 -3.54  1.38  3.   -2.55]
  weight skew per group [ 0.021  0.013  0.013  0.014  0.012  0.007  0.001 -0.01  -0.01  -0.006
 -0.014  0.01 ]
```

</details>

### Turn 70 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']; d=qkv.shape[0]//3
    out=[]
    for i,t in enumerate('qkv'):
        ks=W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1)
        nw=W[p+f'attn.pool_{t}.norm_act.0.weight']; nb=W[p+f'attn.pool_{t}.norm_act.0.bias']
        r=[np.corrcoef(nw*ks*bb[i*d+j*96:i*d+(j+1)*96],nb)[0,1] for j in range(h)]
        out.append(t+' '+' '.join('%.2f'%x for x in r))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 70 (1,125 characters)</summary>

```
0 q -0.26 | k 0.09 | v -0.26
1 q -0.11 -0.04 | k 0.19 0.38 | v 0.04 0.12
2 q 0.21 -0.10 | k 0.13 0.20 | v 0.27 0.35
3 q -0.36 -0.13 -0.02 -0.19 | k 0.27 0.29 0.39 0.44 | v -0.34 -0.07 -0.23 -0.07
4 q -0.03 -0.06 -0.09 0.05 | k 0.58 0.26 0.34 0.20 | v 0.05 0.23 0.03 0.22
5 q -0.18 0.11 -0.26 -0.10 | k 0.35 0.44 0.45 0.39 | v -0.26 0.05 -0.27 0.04
6 q -0.15 0.22 0.20 -0.08 | k -0.08 0.36 0.42 -0.60 | v -0.07 0.05 0.23 -0.28
7 q -0.12 -0.19 -0.52 -0.20 | k -0.09 -0.04 -0.06 0.05 | v 0.33 0.02 -0.29 0.03
8 q -0.29 0.13 -0.15 -0.02 | k 0.16 0.50 0.40 -0.07 | v -0.19 0.02 -0.00 0.10
9 q -0.18 0.22 0.23 0.14 | k -0.18 0.25 0.35 0.36 | v -0.67 -0.21 -0.14 -0.41
10 q 0.36 0.40 -0.06 0.11 | k 0.08 0.18 0.05 -0.17 | v -0.63 -0.63 -0.72 -0.70
11 q -0.15 0.16 -0.21 -0.16 | k -0.12 -0.15 -0.15 0.18 | v -0.16 0.11 -0.21 -0.22
12 q 0.16 0.25 0.20 0.18 | k -0.17 -0.00 0.01 -0.06 | v -0.94 -0.94 -0.95 -0.93
13 q 0.15 0.32 0.37 0.29 | k 0.00 0.02 0.09 0.01 | v -0.82 -0.88 -0.89 -0.90
14 q -0.22 -0.28 -0.49 -0.33 -0.17 -0.27 -0.34 -0.31 | k 0.05 0.07 0.05 0.03 -0.05 -0.01 0.15 0.04 | v 0.14 0.14 -0.16 0.10 -0.05 0.01 0.16 0.02
```

</details>

### Turn 71 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    bb=W[p+'attn.qkv.bias']; d=bb.shape[0]//3
    g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    B={(t,j):g[t]*bb[i*d+j*96:i*d+(j+1)*96] for i,t in enumerate('qkv') for j in range(h)}
    s=[]
    for a,c in [('q','k'),('q','v'),('k','v')]:
        s.append(a+c+' '+' '.join('%.2f'%np.corrcoef(B[(a,j)],B[(c,j)])[0,1] for j in range(h)))
    # cross-head same-type
    for t in 'qkv':
        if h>1:
            s.append(t+t+' '+' '.join('%.2f'%np.mean([np.corrcoef(B[(t,j)],B[(t,k)])[0,1] for k in range(h) if k!=j]) for j in range(h)))
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 71 (2,291 characters)</summary>

```
0 qk 0.58 | qv -0.55 | kv -0.31
1 qk 0.35 0.55 | qv -0.87 -0.71 | kv -0.46 -0.78 | qq -0.11 -0.11 | kk 0.39 0.39 | vv 0.05 0.05
2 qk -0.18 0.31 | qv -0.73 -0.88 | kv 0.01 -0.44 | qq -0.01 -0.01 | kk 0.30 0.30 | vv -0.21 -0.21
3 qk 0.49 0.63 0.76 0.80 | qv -0.34 -0.61 -0.22 -0.33 | kv -0.48 -0.51 -0.43 -0.36 | qq 0.21 0.10 0.33 0.45 | kk 0.28 0.21 0.38 0.40 | vv 0.10 0.12 0.27 0.17
4 qk 0.56 0.44 0.44 0.52 | qv -0.59 -0.69 -0.83 -0.67 | kv -0.74 -0.58 -0.62 -0.62 | qq -0.16 0.06 -0.08 0.20 | kk 0.05 0.13 0.18 0.12 | vv -0.01 0.17 -0.10 0.29
5 qk 0.29 0.11 0.04 0.27 | qv -0.52 -0.37 -0.35 -0.36 | kv -0.05 -0.09 -0.05 -0.18 | qq -0.05 -0.51 0.00 0.07 | kk 0.73 0.80 0.76 0.74 | vv -0.08 -0.21 0.04 -0.03
6 qk 0.25 0.63 0.59 -0.36 | qv -0.73 -0.63 -0.78 -0.05 | kv -0.23 -0.60 -0.66 -0.21 | qq -0.10 -0.24 -0.03 -0.01 | kk 0.02 0.08 -0.00 -0.17 | vv -0.30 -0.04 -0.12 -0.08
7 qk 0.33 0.48 -0.44 0.48 | qv -0.85 -0.73 -0.65 -0.79 | kv -0.41 -0.64 0.32 -0.45 | qq 0.06 0.07 0.22 -0.11 | kk 0.22 0.15 0.03 -0.04 | vv -0.26 -0.17 -0.18 -0.39
8 qk 0.19 0.51 0.06 0.61 | qv -0.50 -0.55 -0.19 -0.55 | kv -0.10 -0.35 -0.13 -0.54 | qq 0.05 -0.05 0.06 -0.33 | kk 0.09 0.10 0.17 -0.02 | vv -0.06 0.04 0.04 -0.08
9 qk 0.06 0.39 0.53 0.50 | qv -0.74 -0.38 -0.55 -0.51 | kv 0.03 -0.19 -0.57 -0.49 | qq -0.55 0.14 0.23 0.19 | kk -0.14 0.17 0.11 -0.14 | vv 0.32 0.49 0.33 0.49
10 qk 0.17 0.02 -0.13 -0.07 | qv -0.72 -0.69 -0.88 -0.90 | kv 0.03 -0.16 0.03 0.04 | qq 0.57 0.57 0.54 0.67 | kk 0.30 0.23 -0.18 0.17 | vv 0.93 0.95 0.94 0.96
11 qk -0.06 -0.06 0.11 -0.19 | qv -0.84 -0.74 -0.92 -0.90 | kv -0.09 -0.01 -0.12 0.28 | qq 0.29 -0.86 0.25 0.29 | kk -0.09 0.25 0.22 0.12 | vv 0.34 -0.78 0.31 0.32
12 qk -0.70 -0.78 -0.67 -0.67 | qv -0.91 -0.93 -0.93 -0.88 | kv 0.80 0.82 0.71 0.77 | qq 0.86 0.84 0.86 0.84 | kk 0.65 0.65 0.54 0.59 | vv 0.99 0.99 0.99 0.99
13 qk -0.29 -0.37 -0.25 -0.36 | qv -0.64 -0.61 -0.77 -0.76 | kv 0.43 0.49 0.23 0.34 | qq 0.58 0.63 0.69 0.67 | kk 0.05 0.29 0.21 0.18 | vv 0.90 0.94 0.93 0.93
14 qk 0.06 0.13 0.03 0.14 0.19 0.13 0.07 -0.07 | qv 0.11 -0.05 -0.16 -0.24 0.03 -0.17 0.04 -0.10 | kv 0.22 -0.15 -0.04 -0.16 0.08 0.01 0.00 -0.01 | qq 0.56 0.53 0.55 0.56 0.44 0.32 0.58 0.53 | kk 0.22 0.16 0.25 0.17 0.12 0.22 -0.04 0.29 | vv 0.05 -0.11 0.06 0.16 0.00 0.09 -0.10 -0.08
```

</details>

### Turn 72 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
slices={}
for b in range(16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    qkv=W[p+'attn.qkv.weight']; d=qkv.shape[0]//3
    for i,t in enumerate('qkv'):
        for j in range(h):
            slices[(b,t,j)]=qkv[i*d+j*96:i*d+(j+1)*96]
keys=list(slices)
target=[k for k in keys if k[0]==6]
for k in target:
    A=slices[k]
    best=[]
    for o in keys:
        if o==k or slices[o].shape!=A.shape: continue
        c=np.corrcoef(A.ravel(),slices[o].ravel())[0,1]
        best.append((abs(c),c,o))
    best.sort(reverse=True)
    print(k,[(round(c,3),o) for _,c,o in best[:3]])
```

<details><summary>Sandbox output of code run 72 (1,397 characters)</summary>

```
(6, 'q', 0) [(np.float64(-0.03), (6, 'q', 2)), (np.float64(-0.023), (6, 'q', 3)), (np.float64(0.019), (8, 'k', 1))]
(6, 'q', 1) [(np.float64(0.025), (6, 'k', 1)), (np.float64(0.02), (8, 'q', 1)), (np.float64(0.02), (12, 'q', 3))]
(6, 'q', 2) [(np.float64(-0.03), (6, 'q', 0)), (np.float64(-0.018), (9, 'q', 0)), (np.float64(-0.016), (6, 'v', 2))]
(6, 'q', 3) [(np.float64(-0.023), (6, 'q', 0)), (np.float64(0.014), (10, 'k', 1)), (np.float64(-0.014), (11, 'q', 1))]
(6, 'k', 0) [(np.float64(-0.017), (13, 'v', 2)), (np.float64(0.017), (13, 'q', 0)), (np.float64(-0.015), (5, 'q', 2))]
(6, 'k', 1) [(np.float64(0.038), (6, 'k', 2)), (np.float64(0.025), (6, 'q', 1)), (np.float64(0.02), (4, 'q', 2))]
(6, 'k', 2) [(np.float64(0.038), (6, 'k', 1)), (np.float64(0.027), (4, 'k', 1)), (np.float64(-0.019), (10, 'q', 2))]
(6, 'k', 3) [(np.float64(0.017), (6, 'k', 1)), (np.float64(0.017), (5, 'k', 3)), (np.float64(0.017), (11, 'k', 3))]
(6, 'v', 0) [(np.float64(0.019), (4, 'k', 0)), (np.float64(-0.016), (13, 'k', 1)), (np.float64(0.015), (5, 'v', 3))]
(6, 'v', 1) [(np.float64(-0.019), (6, 'v', 3)), (np.float64(-0.015), (7, 'v', 3)), (np.float64(0.014), (6, 'v', 2))]
(6, 'v', 2) [(np.float64(0.02), (6, 'v', 3)), (np.float64(-0.018), (4, 'v', 1)), (np.float64(-0.017), (4, 'k', 3))]
(6, 'v', 3) [(np.float64(0.021), (8, 'k', 0)), (np.float64(0.02), (6, 'v', 2)), (np.float64(-0.019), (6, 'v', 1))]
```

</details>

### Turn 73 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=250)
b=6; p=f'blocks.{b}.'; d=384
qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']
g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
def rows(t,j):
    i='qkv'.index(t); return qkv[i*d+j*96:i*d+(j+1)*96]
def cos(A,B): return (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
for j in range(4):
    sqk=np.sign(g['q']*g['k']); sqv=np.sign(g['q']*g['v']); skv=np.sign(g['k']*g['v'])
    qk=cos(rows('q',j),rows('k',j))*sqk; qv=cos(rows('q',j),rows('v',j))*sqv; kv=cos(rows('k',j),rows('v',j))*skv
    print(j,'qk',qk[:48]); print('  qv',qv[:48]); print('  kv',kv[:48])
```

<details><summary>Sandbox output of code run 73 (3,551 characters)</summary>

```
0 qk [ 0.06 -0.27  0.19 -0.04  0.15  0.08 -0.11  0.13 -0.05 -0.05 -0.17 -0.01 -0.08 -0.28  0.03  0.24  0.31 -0.24  0.03  0.09  0.06 -0.04 -0.08  0.25  0.02 -0.08 -0.08  0.17  0.16 -0.01 -0.05 -0.13  0.29  0.06 -0.08  0.09 -0.11  0.08  0.    0.43 -0.24
 -0.16 -0.21 -0.02 -0.01 -0.1   0.08 -0.02]
  qv [-0.23 -0.18 -0.16 -0.07 -0.18 -0.07 -0.24 -0.25 -0.06 -0.03  0.03 -0.1   0.16  0.09 -0.21 -0.23 -0.28 -0.42 -0.14  0.19 -0.   -0.14 -0.05 -0.25 -0.19 -0.21 -0.13 -0.2  -0.19 -0.03  0.05 -0.18 -0.3  -0.16  0.11 -0.35 -0.17 -0.19 -0.03 -0.29  0.01
  0.02 -0.04  0.02 -0.26 -0.23 -0.09 -0.02]
  kv [-0.16  0.11 -0.17 -0.02 -0.22 -0.04 -0.01 -0.15 -0.06 -0.03 -0.04 -0.06 -0.01 -0.06  0.05  0.03 -0.13  0.28  0.03 -0.03  0.06 -0.04 -0.09 -0.15  0.18 -0.19  0.15 -0.1  -0.09  0.09  0.01  0.04 -0.12 -0.04  0.05 -0.06  0.04  0.01 -0.19 -0.07  0.03
  0.15 -0.08  0.01  0.05  0.08 -0.07  0.03]
1 qk [ 0.27  0.25 -0.08 -0.06  0.25 -0.11  0.25  0.25 -0.13 -0.1  -0.03  0.6   0.01 -0.09 -0.    0.55  0.46  0.15 -0.21 -0.01 -0.23  0.15 -0.08  0.41 -0.02 -0.22  0.09  0.49  0.52 -0.08  0.04  0.06  0.5   0.03  0.02 -0.06 -0.07 -0.18 -0.05  0.49  0.11
 -0.08 -0.02 -0.08  0.11 -0.04 -0.1  -0.14]
  qv [-0.31 -0.28  0.18  0.07 -0.3   0.18 -0.14 -0.3   0.06 -0.17 -0.34 -0.48 -0.2   0.08  0.54 -0.52 -0.42 -0.09 -0.23 -0.3  -0.02 -0.48 -0.04 -0.43  0.    0.22 -0.17 -0.37 -0.44  0.12 -0.07  0.12 -0.4  -0.05 -0.22  0.26  0.21  0.25 -0.05 -0.34  0.01
 -0.07 -0.31  0.32  0.19  0.28  0.1   0.2 ]
  kv [-0.2  -0.22  0.04 -0.   -0.19 -0.02 -0.18 -0.16  0.03 -0.02  0.08 -0.23 -0.07 -0.04 -0.01 -0.37 -0.14 -0.09  0.02  0.1  -0.01 -0.02  0.01 -0.14 -0.04 -0.18 -0.06 -0.15 -0.36 -0.02 -0.05 -0.06 -0.3  -0.13 -0.05 -0.05 -0.1  -0.1  -0.06 -0.17 -0.04
  0.03  0.04 -0.01 -0.05 -0.12 -0.13 -0.25]
2 qk [ 0.12 -0.08  0.03 -0.08  0.29 -0.12  0.08  0.16  0.05 -0.07 -0.13  0.21  0.02 -0.02 -0.06  0.32  0.35 -0.08 -0.02  0.04  0.18 -0.05 -0.2   0.22  0.05  0.12 -0.04  0.35  0.39 -0.12  0.25 -0.03  0.48  0.12  0.05 -0.02 -0.11 -0.07  0.05  0.39 -0.11
 -0.11 -0.04 -0.03 -0.15 -0.06 -0.16 -0.21]
  qv [-0.44 -0.02  0.13 -0.02 -0.25  0.15 -0.17 -0.33  0.06 -0.03 -0.09 -0.28 -0.09 -0.07  0.26 -0.28 -0.23 -0.1  -0.24  0.07  0.06 -0.27  0.04 -0.15  0.05 -0.1  -0.13 -0.34 -0.4   0.06 -0.01 -0.02 -0.3   0.03 -0.03  0.24  0.13  0.21  0.07 -0.27 -0.07
 -0.04 -0.17  0.14 -0.08  0.1   0.08  0.08]
  kv [-0.26 -0.07  0.03  0.04 -0.4   0.01 -0.11 -0.14 -0.04 -0.01  0.08 -0.15  0.03 -0.04 -0.05 -0.11 -0.22 -0.05  0.08  0.01  0.13 -0.12  0.08 -0.14  0.04 -0.08 -0.01 -0.2  -0.14 -0.06 -0.03  0.01 -0.27  0.03 -0.02 -0.15  0.01 -0.03  0.06 -0.23 -0.02
  0.04 -0.05  0.01  0.05  0.01 -0.02 -0.02]
3 qk [-0.17 -0.33  0.06 -0.05  0.3   0.12 -0.1  -0.26  0.08  0.07 -0.16 -0.44  0.09 -0.34  0.13 -0.53 -0.61  0.09  0.18  0.13  0.04 -0.12 -0.19 -0.46 -0.14  0.05  0.   -0.64 -0.34  0.04  0.08  0.01 -0.57 -0.12 -0.01 -0.07  0.1  -0.08 -0.19 -0.64 -0.1
 -0.15 -0.06  0.07  0.1  -0.   -0.07  0.02]
  qv [-0.33  0.01  0.   -0.07 -0.51 -0.16 -0.16 -0.07 -0.01  0.06 -0.16  0.28 -0.03 -0.06 -0.33  0.25  0.22 -0.34 -0.03  0.07 -0.21  0.21  0.01  0.32 -0.05 -0.27 -0.09  0.24 -0.06 -0.05  0.08  0.    0.25  0.02 -0.06 -0.18 -0.39 -0.11 -0.05  0.3   0.06
 -0.04 -0.32 -0.15 -0.01 -0.07  0.17 -0.29]
  kv [-0.03 -0.02  0.15  0.08 -0.47  0.07 -0.07 -0.05 -0.08 -0.03  0.02 -0.33 -0.12 -0.01 -0.15 -0.22 -0.21 -0.16 -0.11 -0.02  0.01 -0.17 -0.   -0.24  0.12  0.   -0.05 -0.25 -0.06  0.02  0.05 -0.01 -0.32  0.04  0.01  0.03 -0.17 -0.25 -0.11 -0.28 -0.11
  0.1   0.03 -0.19  0.01 -0.04 -0.02 -0.01]
```

</details>

### Turn 74 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=250)
b=6; p=f'blocks.{b}.'; d=384
qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']
g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
def rows(t,j):
    i='qkv'.index(t); return qkv[i*d+j*96:i*d+(j+1)*96]
def cos(A,B): return (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
QK=np.array([cos(rows('q',j),rows('k',j))*np.sign(g['q']*g['k']) for j in range(4)])
QV=np.array([cos(rows('q',j),rows('v',j))*np.sign(g['q']*g['v']) for j in range(4)])
KV=np.array([cos(rows('k',j),rows('v',j))*np.sign(g['k']*g['v']) for j in range(4)])
sib=QK[:3].mean(0); sibv=QV[:3].mean(0)
score=QK[3]*np.sign(sib)-QV[3]*np.sign(sibv)*0  
print('corr head3 qk vs sib mean',np.corrcoef(QK[3],sib)[0,1],' qv',np.corrcoef(QV[3],sibv)[0,1],' kv',np.corrcoef(KV[3],KV[:3].mean(0))[0,1])
for j in range(3):
    print('head',j,'qk~others',np.corrcoef(QK[j],np.delete(QK,[j,3],0).mean(0))[0,1],'qv',np.corrcoef(QV[j],np.delete(QV,[j,3],0).mean(0))[0,1])
# per-channel classification of head 3
flip = (QK[3]*sib<0)&(np.abs(sib)>0.15)
print('candidate flipped channels',np.where(flip)[0])
keep=(QK[3]*sib>0)&(np.abs(sib)>0.15); print('consistent channels',np.where(keep)[0])
print('sib qk strong channels',np.where(np.abs(sib)>0.15)[0])
```

<details><summary>Sandbox output of code run 74 (478 characters)</summary>

```
corr head3 qk vs sib mean -0.7730193749992625  qv -0.4915404226639083  kv 0.7014537248751586
head 0 qk~others 0.6562136598475324 qv 0.177126580978163
head 1 qk~others 0.7108639442262782 qv 0.5931735586045572
head 2 qk~others 0.835349860158649 qv 0.8146389385242615
candidate flipped channels [ 0  7 11 15 16 23 27 28 32 39 49 50 57 59 75 76 82 83 84 85 89 93]
consistent channels [4]
sib qk strong channels [ 0  4  7 11 15 16 23 27 28 32 39 49 50 57 59 75 76 82 83 84 85 89 93]
```

</details>

### Turn 75 · model

```python
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
b=6; p=f'blocks.{b}.'; d=384
qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']
n1w=W[p+'norm1.weight']; n1b=W[p+'norm1.bias']
g=W[p+'attn.pool_q.norm_act.0.weight']*W[p+'attn.pool_q.pool.weight'].reshape(96,-1).sum(1)
# crude mean token: estimate xhat from cumulative biases
mu=W['blocks.3.project.bias']+W['blocks.3.attn.project.0.bias']+W['blocks.3.mlp.3.bias']
for c in range(4,6): mu=mu+W[f'blocks.{c}.attn.project.0.bias']+W[f'blocks.{c}.mlp.3.bias']
xh=(mu-mu.mean())/mu.std()
for name,m in [('n1b',n1b),('n1b+n1w*xh',n1b+n1w*xh)]:
    Wm=[qkv[j*96:(j+1)*96]@m for j in range(4)]; B=[bb[j*96:(j+1)*96] for j in range(4)]
    C=[g*(Wm[j]+B[j]) for j in range(4)]
    print(name)
    print(' siblings corr', [round(np.corrcoef(C[i],C[j])[0,1],3) for i in range(3) for j in range(i+1,3)])
    A=g*(-Wm[3]+B[3]); Bh=-g*(Wm[3]+B[3]); cur=g*(Wm[3]+B[3])
    print(' head3 current',[round(np.corrcoef(cur,C[j])[0,1],3) for j in range(3)])
    print(' hyp weights-only',[round(np.corrcoef(A,C[j])[0,1],3) for j in range(3)])
    print(' hyp both',[round(np.corrcoef(Bh,C[j])[0,1],3) for j in range(3)])
    print(' bias only siblings',[round(np.corrcoef(B[i],B[j])[0,1],3) for i in range(3) for j in range(i+1,3)],'head3 bias vs sib',[round(np.corrcoef(B[3],B[j])[0,1],3) for j in range(3)])
    print(' Wm siblings',[round(np.corrcoef(Wm[i],Wm[j])[0,1],3) for i in range(3) for j in range(i+1,3)],'head3 Wm vs sib',[round(np.corrcoef(Wm[3],Wm[j])[0,1],3) for j in range(3)])
```

<details><summary>Sandbox output of code run 75 (1,208 characters)</summary>

```
n1b
 siblings corr [np.float64(-0.179), np.float64(-0.432), np.float64(0.127)]
 head3 current [np.float64(0.356), np.float64(-0.494), np.float64(-0.0)]
 hyp weights-only [np.float64(-0.012), np.float64(-0.359), np.float64(0.294)]
 hyp both [np.float64(-0.356), np.float64(0.494), np.float64(0.0)]
 bias only siblings [np.float64(-0.107), np.float64(-0.14), np.float64(0.042)] head3 bias vs sib [np.float64(0.027), np.float64(-0.436), np.float64(0.294)]
 Wm siblings [np.float64(0.089), np.float64(0.004), np.float64(0.0)] head3 Wm vs sib [np.float64(0.139), np.float64(-0.153), np.float64(0.056)]
n1b+n1w*xh
 siblings corr [np.float64(-0.002), np.float64(-0.159), np.float64(0.428)]
 head3 current [np.float64(-0.049), np.float64(-0.372), np.float64(-0.022)]
 hyp weights-only [np.float64(0.161), np.float64(-0.033), np.float64(0.094)]
 hyp both [np.float64(0.049), np.float64(0.372), np.float64(0.022)]
 bias only siblings [np.float64(-0.107), np.float64(-0.14), np.float64(0.042)] head3 bias vs sib [np.float64(0.027), np.float64(-0.436), np.float64(0.294)]
 Wm siblings [np.float64(0.576), np.float64(-0.485), np.float64(-0.372)] head3 Wm vs sib [np.float64(0.409), np.float64(0.318), np.float64(-0.267)]
```

</details>

### Turn 76 · model

```python
import numpy as np
for b in [5,6,7]:
    p=f'blocks.{b}.'; d=384
    bb=W[p+'attn.qkv.bias']
    g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    B={(t,j):g[t]*bb['qkv'.index(t)*d+j*96:'qkv'.index(t)*d+(j+1)*96] for t in 'qkv' for j in range(4)}
    for a,c in [('q','k'),('q','v'),('k','v')]:
        P=np.array([B[(a,j)]*B[(c,j)] for j in range(4)])
        print(b,a+c,'profile corr each head vs mean of others',[round(np.corrcoef(P[j],np.delete(P,j,0).mean(0))[0,1],2) for j in range(4)],
              'sum sign',np.round(P.sum(1)/np.abs(P).sum(1),2))
```

<details><summary>Sandbox output of code run 76 (1,387 characters)</summary>

```
5 qk profile corr each head vs mean of others [np.float64(0.42), np.float64(0.02), np.float64(0.21), np.float64(0.14)] sum sign [0.78 0.39 0.13 0.59]
5 qv profile corr each head vs mean of others [np.float64(0.96), np.float64(0.95), np.float64(0.96), np.float64(0.13)] sum sign [-0.85 -0.8  -0.58 -0.72]
5 kv profile corr each head vs mean of others [np.float64(-0.03), np.float64(0.69), np.float64(-0.04), np.float64(0.5)] sum sign [-0.15 -0.33 -0.26 -0.47]
6 qk profile corr each head vs mean of others [np.float64(-0.17), np.float64(0.24), np.float64(0.25), np.float64(-0.18)] sum sign [ 0.45  0.89  0.93 -0.69]
6 qv profile corr each head vs mean of others [np.float64(0.03), np.float64(0.43), np.float64(0.41), np.float64(0.15)] sum sign [-0.91 -0.79 -0.97 -0.05]
6 kv profile corr each head vs mean of others [np.float64(0.08), np.float64(0.27), np.float64(0.45), np.float64(0.35)] sum sign [-0.36 -0.82 -0.93 -0.34]
7 qk profile corr each head vs mean of others [np.float64(0.26), np.float64(0.21), np.float64(-0.04), np.float64(0.44)] sum sign [ 0.68  0.89 -0.7   0.86]
7 qv profile corr each head vs mean of others [np.float64(0.62), np.float64(0.61), np.float64(0.42), np.float64(0.61)] sum sign [-0.97 -0.97 -0.91 -0.87]
7 kv profile corr each head vs mean of others [np.float64(0.23), np.float64(0.56), np.float64(-0.19), np.float64(0.49)] sum sign [-0.71 -0.89  0.55 -0.81]
```

</details>

### Turn 77 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=250)
b=6; p=f'blocks.{b}.'; d=384
qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; bb=W[p+'attn.qkv.bias']
g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
def rows(t,j):
    i='qkv'.index(t); return qkv[i*d+j*96:i*d+(j+1)*96]
def cos(A,B): return (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
QK=np.array([cos(rows('q',j),rows('k',j))*np.sign(g['q']*g['k']) for j in range(4)])
QV=np.array([cos(rows('q',j),rows('v',j))*np.sign(g['q']*g['v']) for j in range(4)])
sib=QK[:3].mean(0); sibv=QV[:3].mean(0)
# per-channel evidence that head3 q channel is flipped: agreement with siblings
ev=np.sign(sib)*QK[3]*np.abs(sib) - np.sign(sibv)*QV[3]*np.abs(sibv)*0
agree_qk=np.sign(QK[3])==np.sign(sib); agree_qv=np.sign(QV[3])==np.sign(sibv)
w=np.abs(sib)+np.abs(sibv)
order=np.argsort(-w)
print('channel, sib_qk, h3_qk, sib_qv, h3_qv')
for c in order[:40]:
    print(c, '%.2f %.2f | %.2f %.2f'%(sib[c],QK[3][c],sibv[c],QV[3][c]))
print('weighted agreement qk: %.2f, qv: %.2f'%((w*agree_qk).sum()/w.sum(),(w*agree_qv).sum()/w.sum()))
# same for siblings as sanity
for j in range(3):
    s2=np.delete(QK,[j,3],0).mean(0); v2=np.delete(QV,[j,3],0).mean(0); w2=np.abs(s2)+np.abs(v2)
    print('head',j,'agree qk %.2f qv %.2f'%((w2*(np.sign(QK[j])==np.sign(s2))).sum()/w2.sum(),(w2*(np.sign(QV[j])==np.sign(v2))).sum()/w2.sum()))
```

<details><summary>Sandbox output of code run 77 (1,251 characters)</summary>

```
channel, sib_qk, h3_qk, sib_qv, h3_qv
83 0.49 -0.54 | -0.39 0.41
57 0.54 -0.47 | -0.32 0.33
49 0.49 -0.56 | -0.32 0.33
59 0.46 -0.61 | -0.33 0.12
82 0.45 -0.50 | -0.32 0.26
32 0.43 -0.57 | -0.33 0.25
84 0.47 -0.46 | -0.28 0.29
93 0.49 -0.62 | -0.26 0.16
39 0.44 -0.64 | -0.30 0.30
50 0.45 -0.57 | -0.29 0.20
15 0.37 -0.53 | -0.34 0.25
28 0.36 -0.34 | -0.35 -0.06
16 0.37 -0.61 | -0.31 0.22
27 0.34 -0.64 | -0.30 0.24
89 0.37 -0.47 | -0.27 0.35
76 0.36 -0.12 | -0.22 0.02
23 0.29 -0.46 | -0.27 0.32
11 0.27 -0.44 | -0.29 0.28
0 0.15 -0.17 | -0.33 -0.33
85 0.18 -0.17 | -0.30 0.03
7 0.18 -0.26 | -0.29 -0.07
4 0.23 0.30 | -0.24 -0.51
75 0.30 -0.45 | -0.16 0.11
72 -0.12 0.13 | 0.23 -0.25
86 0.10 0.10 | -0.24 -0.30
21 0.02 -0.12 | -0.30 0.21
18 -0.07 0.18 | -0.20 -0.03
42 -0.09 -0.06 | -0.17 -0.32
6 0.08 -0.10 | -0.18 -0.16
17 -0.06 0.09 | -0.20 -0.34
67 -0.10 0.08 | -0.16 0.10
55 -0.07 0.17 | 0.19 -0.31
10 -0.11 -0.16 | -0.13 -0.16
88 -0.07 -0.02 | -0.15 0.27
66 0.06 0.05 | 0.16 -0.05
47 -0.13 0.02 | 0.09 -0.29
87 0.04 -0.12 | -0.17 0.10
14 -0.01 0.13 | 0.19 -0.33
58 -0.04 -0.02 | -0.16 -0.20
43 -0.04 0.07 | 0.16 -0.15
weighted agreement qk: 0.20, qv: 0.23
head 0 agree qk 0.72 qv 0.71
head 1 agree qk 0.72 qv 0.82
head 2 agree qk 0.84 qv 0.91
```

</details>

### Turn 78 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
def cos(A,B): return (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
for b in range(1,16):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    if h<2: continue
    qkv=W[p+'attn.qkv.weight']*W[p+'norm1.weight']; d=qkv.shape[0]//3
    g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    R=lambda t,j: qkv['qkv'.index(t)*d+j*96:'qkv'.index(t)*d+(j+1)*96]
    out=[]
    for a,c in [('q','k'),('q','v'),('k','v')]:
        P=np.array([cos(R(a,j),R(c,j))*np.sign(g[a]*g[c]) for j in range(h)])
        ag=[]
        for j in range(h):
            s=np.delete(P,j,0).mean(0); w=np.abs(s)
            ag.append((w*(np.sign(P[j])==np.sign(s))).sum()/w.sum())
        out.append(a+c+' '+' '.join('%.2f'%x for x in ag))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 78 (1,191 characters)</summary>

```
1 qk 0.55 0.51 | qv 0.71 0.67 | kv 0.74 0.80
2 qk 0.82 0.71 | qv 0.87 0.89 | kv 0.84 0.78
3 qk 0.91 0.88 0.90 0.91 | qv 0.91 0.92 0.94 0.94 | kv 0.90 0.89 0.91 0.89
4 qk 0.85 0.80 0.94 0.93 | qv 0.90 0.94 0.86 0.92 | kv 0.87 0.87 0.90 0.86
5 qk 0.85 0.81 0.84 0.66 | qv 0.86 0.94 0.95 0.78 | kv 0.88 0.78 0.80 0.81
6 qk 0.73 0.57 0.74 0.18 | qv 0.71 0.63 0.81 0.28 | kv 0.78 0.85 0.85 0.86
7 qk 0.83 0.79 0.53 0.87 | qv 0.65 0.93 0.79 0.90 | kv 0.89 0.83 0.77 0.84
8 qk 0.58 0.81 0.70 0.84 | qv 0.87 0.77 0.85 0.83 | kv 0.72 0.84 0.83 0.85
9 qk 0.75 0.73 0.77 0.75 | qv 0.80 0.92 0.90 0.93 | kv 0.76 0.72 0.77 0.67
10 qk 0.49 0.69 0.37 0.61 | qv 0.56 0.71 0.51 0.68 | kv 0.71 0.69 0.78 0.73
11 qk 0.68 0.69 0.71 0.63 | qv 0.88 0.64 0.69 0.77 | kv 0.73 0.65 0.62 0.65
12 qk 0.62 0.60 0.54 0.57 | qv 0.83 0.85 0.72 0.75 | kv 0.67 0.56 0.56 0.47
13 qk 0.85 0.81 0.82 0.69 | qv 0.63 0.62 0.61 0.55 | kv 0.53 0.50 0.54 0.42
14 qk 0.86 0.86 0.76 0.83 0.88 0.88 0.79 0.84 | qv 0.57 0.52 0.62 0.61 0.54 0.51 0.62 0.67 | kv 0.61 0.59 0.61 0.73 0.46 0.68 0.57 0.59
15 qk 0.97 0.96 0.97 0.97 1.00 1.00 0.98 0.96 | qv 0.48 0.60 0.52 0.40 0.53 0.47 0.45 0.50 | kv 0.54 0.51 0.45 0.55 0.55 0.50 0.46 0.53
```

</details>

### Turn 79 · model

```python
import numpy as np
heads={0:1,1:2,2:2,14:8,15:8}
for b in range(1,15):
    p=f'blocks.{b}.'; h=heads.get(b,4)
    bb=W[p+'attn.qkv.bias']; d=bb.shape[0]//3
    g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    B=lambda t,j: g[t]*bb['qkv'.index(t)*d+j*96:'qkv'.index(t)*d+(j+1)*96]
    out=[]
    for a,c in [('q','k'),('q','v'),('k','v')]:
        P=np.array([B(a,j)*B(c,j) for j in range(h)])
        ag=[]
        for j in range(h):
            s=np.delete(P,j,0).mean(0); w=np.abs(s)
            ag.append((w*(np.sign(P[j])==np.sign(s))).sum()/w.sum())
        out.append(a+c+' '+' '.join('%.2f'%x for x in ag))
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 79 (1,055 characters)</summary>

```
1 qk 0.39 0.66 | qv 0.96 0.61 | kv 0.55 0.95
2 qk 0.23 0.28 | qv 0.11 0.66 | kv 0.67 0.52
3 qk 0.65 0.77 0.86 0.67 | qv 0.44 0.59 0.58 0.35 | kv 0.92 0.88 0.62 0.83
4 qk 0.71 0.63 0.81 0.94 | qv 0.94 0.87 0.95 0.73 | kv 0.81 0.74 0.87 0.78
5 qk 0.72 0.61 0.57 0.64 | qv 0.82 0.86 0.83 0.92 | kv 0.51 0.78 0.70 0.88
6 qk 0.31 0.83 0.68 0.30 | qv 0.79 0.88 0.91 0.66 | kv 0.42 0.74 0.85 0.58
7 qk 0.56 0.50 0.32 0.91 | qv 0.74 0.93 0.57 0.72 | kv 0.69 0.68 0.59 0.75
8 qk 0.78 0.62 0.49 0.77 | qv 0.87 0.69 0.65 0.80 | kv 0.68 0.69 0.47 0.57
9 qk 0.79 0.87 0.67 0.74 | qv 0.91 0.52 0.93 0.97 | kv 0.72 0.50 0.52 0.60
10 qk 0.37 0.36 0.37 0.62 | qv 0.99 0.95 0.99 0.94 | kv 0.77 0.36 0.16 0.62
11 qk 0.54 0.71 0.41 0.81 | qv 0.95 0.97 0.98 0.96 | kv 0.48 0.58 0.28 0.39
12 qk 0.94 0.95 0.98 0.97 | qv 0.99 0.99 0.99 1.00 | kv 0.99 0.98 0.99 0.99
13 qk 0.94 0.94 0.94 0.88 | qv 0.97 0.96 0.98 0.94 | kv 0.97 0.90 0.97 0.93
14 qk 0.76 0.84 0.86 0.79 0.70 0.67 0.88 0.77 | qv 0.83 0.40 0.65 0.82 0.78 0.65 0.10 0.81 | kv 0.43 0.37 0.29 0.58 0.61 0.42 0.37 0.51
```

</details>

### Turn 80 · model

```python
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=250)
b=6; p=f'blocks.{b}.'; d=384
bb=W[p+'attn.qkv.bias']
g={t:W[p+f'attn.pool_{t}.norm_act.0.weight']*W[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
B={(t,j):g[t]*bb['qkv'.index(t)*d+j*96:'qkv'.index(t)*d+(j+1)*96] for t in 'qkv' for j in range(4)}
for t in 'qkv':
    M=np.array([B[(t,j)] for j in range(4)])
    top=np.argsort(-np.abs(M).max(0))[:12]
    print(t,'channels',top); print(M[:,top])
# raw biases too
for t in 'qkv':
    M=np.array([bb['qkv'.index(t)*d+j*96:'qkv'.index(t)*d+(j+1)*96] for j in range(4)])
    top=np.argsort(-np.abs(M).max(0))[:12]
    print('raw',t,top); print(M[:,top])
```

<details><summary>Sandbox output of code run 80 (2,085 characters)</summary>

```
q channels [ 4 86 85 28  7  0 50 87 76 39 47  6]
[[-0.53  0.12 -0.06  0.13 -0.09 -0.   -0.15  0.14 -0.24  0.12  0.09  0.01]
 [ 0.08 -0.2  -0.23 -0.35  0.3   0.03 -0.04  0.19  0.21 -0.13 -0.09  0.17]
 [ 0.02 -0.5   0.49 -0.04  0.13 -0.18  0.25 -0.25  0.11 -0.09 -0.03  0.18]
 [-0.21  0.07  0.06  0.17 -0.04 -0.3   0.07 -0.22  0.02  0.2   0.18  0.03]]
k channels [38 59 85 83 76 82  7 86  1  4 11 50]
[[ 2.56  6.65  0.81  2.73 -1.06 -5.72  2.77 -2.21 -1.61 -3.34 -0.21 -4.22]
 [-1.5   0.72 -0.85  1.5   2.81  1.16  2.5  -2.58  1.82  2.68 -0.14 -2.52]
 [ 0.02 -2.18  6.07  6.03  5.11  3.56  3.29 -5.24 -5.02  4.56 -4.23  2.84]
 [ 9.07 -2.05 -1.68 -4.67 -5.88 -1.62 -5.31  5.31 -1.15  3.07  3.39 -3.  ]]
v channels [86 85 15 49  0  4  7 87 32 75 23 28]
[[-0.11  0.1  -0.07 -0.02  0.06  0.38  0.08 -0.18 -0.02 -0.02 -0.09  0.02]
 [ 0.19  0.21  0.43  0.19 -0.09 -0.16 -0.22 -0.34 -0.32 -0.12  0.03  0.27]
 [ 0.65 -0.44  0.06  0.02  0.4  -0.34 -0.08  0.32  0.24 -0.02  0.05  0.14]
 [-0.3  -0.22  0.12  0.42  0.21 -0.27  0.36  0.22  0.03  0.31  0.29  0.  ]]
raw q [ 4 87 86 77 61 80 54 85 45 17 50 46]
[[ 3.57  1.7   0.53  2.11 -0.41 -1.91 -0.01 -0.21 -0.58  0.39 -0.82  0.37]
 [-0.53  2.38 -0.85 -0.42  1.92 -0.74 -0.35 -0.83  0.05  0.77 -0.23 -0.54]
 [-0.13 -3.01 -2.16  0.7   0.67 -1.84 -1.85  1.8  -1.71 -0.1   1.41 -1.36]
 [ 1.42 -2.69  0.29 -0.9  -0.19 -0.68 -0.45  0.22 -0.43 -1.41  0.38  0.24]]
raw k [13 92 71 38 85 18 30 86  0 83 11 79]
[[-1.45  1.04 -1.3  -0.67  0.28 -1.64  0.68 -0.64 -1.45 -0.65  0.07 -0.26]
 [-0.8   0.5  -0.02  0.39 -0.29 -0.02  0.57 -0.75  0.17 -0.36  0.05 -1.16]
 [-1.11 -0.54  0.19 -0.    2.07 -0.02  1.58 -1.52 -1.04 -1.43  1.42 -1.28]
 [-2.92  2.44  2.38 -2.37 -0.57 -0.1   0.06  1.54  1.24  1.1  -1.14  0.13]]
raw v [87 22 24  4 33 29 31  8 86 49 23 85]
[[-1.07 -0.76  0.31 -1.02 -0.08  0.01 -0.27 -0.03 -0.12  0.04 -0.23  0.16]
 [-2.06 -0.31 -1.12  0.42  0.25  0.71 -0.76  0.22  0.22 -0.32  0.08  0.33]
 [ 1.95  0.5  -0.32  0.92  0.13 -0.77 -0.15  0.01  0.74 -0.03  0.13 -0.69]
 [ 1.31  1.7   1.54  0.71 -0.91  0.4   0.11 -0.76 -0.34 -0.71  0.7  -0.35]]
```

</details>

### Turn 81 · model

```python
import numpy as np
mu=W['blocks.3.project.bias']+W['blocks.3.attn.project.0.bias']+W['blocks.3.mlp.3.bias']
for b in range(4,14):
    p=f'blocks.{b}.'; d=384
    qkv=W[p+'attn.qkv.weight']; bb=W[p+'attn.qkv.bias']
    xh=(mu-mu.mean())/mu.std()
    out=[]
    for name,m in [('n1b',W[p+'norm1.bias']),('full',W[p+'norm1.bias']+W[p+'norm1.weight']*xh)]:
        s=[]
        for t in 'qk':
            i='qkv'.index(t)
            r=[np.linalg.norm(qkv[i*d+j*96:i*d+(j+1)*96]@m+bb[i*d+j*96:i*d+(j+1)*96])/np.linalg.norm(qkv[i*d+j*96:i*d+(j+1)*96]@m-bb[i*d+j*96:i*d+(j+1)*96]) for j in range(4)]
            s.append(t+' '+' '.join('%.2f'%x for x in r))
        out.append(name+': '+' ; '.join(s))
    print(b,' || '.join(out))
    mu=mu+W[p+'attn.project.0.bias']+W[p+'mlp.3.bias']
```

<details><summary>Sandbox output of code run 81 (1,084 characters)</summary>

```
4 n1b: q 0.98 1.14 1.10 1.24 ; k 1.01 1.06 0.92 0.87 || full: q 1.01 1.04 1.20 1.02 ; k 1.07 1.14 1.10 1.16
5 n1b: q 1.20 1.14 0.95 1.33 ; k 1.22 0.94 0.83 0.89 || full: q 1.14 1.08 1.07 1.12 ; k 1.02 1.13 1.15 0.95
6 n1b: q 1.19 1.45 0.86 1.12 ; k 0.94 0.73 0.87 0.87 || full: q 0.99 1.11 1.06 1.11 ; k 1.02 1.11 1.08 1.04
7 n1b: q 1.13 1.17 1.22 1.19 ; k 1.01 0.94 0.75 1.18 || full: q 1.07 1.14 1.11 1.48 ; k 0.91 1.25 1.11 1.36
8 n1b: q 1.15 1.13 0.99 0.84 ; k 0.72 0.91 0.76 1.09 || full: q 1.12 1.00 1.28 1.18 ; k 0.95 0.90 1.15 1.23
9 n1b: q 0.79 0.89 0.70 1.31 ; k 0.68 0.76 0.93 0.93 || full: q 1.21 1.12 1.08 1.27 ; k 0.98 1.00 0.85 1.03
10 n1b: q 1.11 0.85 0.93 1.07 ; k 0.81 0.70 0.88 0.53 || full: q 1.08 1.15 0.98 1.00 ; k 0.83 1.07 1.02 0.91
11 n1b: q 1.00 1.12 0.76 0.90 ; k 0.76 0.75 0.93 0.89 || full: q 1.19 1.23 1.35 1.65 ; k 1.33 1.30 1.22 1.02
12 n1b: q 0.93 0.93 0.93 0.88 ; k 0.84 0.87 0.83 0.90 || full: q 1.13 1.29 1.31 1.71 ; k 1.21 1.04 1.43 1.21
13 n1b: q 0.81 0.83 0.78 0.61 ; k 0.89 0.76 0.80 0.86 || full: q 1.62 1.48 1.69 1.90 ; k 1.22 1.57 1.49 1.39
```

</details>

### Turn 82 · model

Strong per-channel evidence points to block 6, head 3 query: its Q-K and Q-V relations are mirrored relative to sibling heads, while K-V is normal. The weight/bias ratio test suggests the bias was flipped too. Testing the repair now:

```python
import numpy as np
def repair_weights(W):
    out={k:v for k,v in W.items()}
    w=W['blocks.6.attn.qkv.weight'].copy(); b=W['blocks.6.attn.qkv.bias'].copy()
    w[288:384]*=-1; b[288:384]*=-1
    out['blocks.6.attn.qkv.weight']=w.astype(W['blocks.6.attn.qkv.weight'].dtype)
    out['blocks.6.attn.qkv.bias']=b.astype(W['blocks.6.attn.qkv.bias'].dtype)
    return out
R=repair_weights(W)
changed=[k for k in W if not np.array_equal(W[k],R[k])]
print('changed',changed, all(R[k].shape==W[k].shape and R[k].dtype==W[k].dtype and np.isfinite(R[k]).all() for k in W))
def cos(A,B): return (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)
for name,WW in [('before',W),('after',R)]:
    p='blocks.6.'; d=384
    qkv=WW[p+'attn.qkv.weight']*WW[p+'norm1.weight']
    g={t:WW[p+f'attn.pool_{t}.norm_act.0.weight']*WW[p+f'attn.pool_{t}.pool.weight'].reshape(96,-1).sum(1) for t in 'qkv'}
    Rr=lambda t,j: qkv['qkv'.index(t)*d+j*96:'qkv'.index(t)*d+(j+1)*96]
    res=[]
    for a,c in [('q','k'),('q','v'),('k','v')]:
        P=np.array([cos(Rr(a,j),Rr(c,j))*np.sign(g[a]*g[c]) for j in range(4)])
        ag=[]
        for j in range(4):
            s=np.delete(P,j,0).mean(0); w_=np.abs(s); ag.append((w_*(np.sign(P[j])==np.sign(s))).sum()/w_.sum())
        res.append(a+c+' '+' '.join('%.2f'%x for x in ag))
    nq=WW[p+'attn.pool_q.norm_act.0.weight']; nk=WW[p+'attn.pool_k.norm_act.0.weight']
    kq=WW[p+'attn.pool_q.pool.weight'].reshape(96,-1); kk=WW[p+'attn.pool_k.pool.weight'].reshape(96,-1)
    D=(kq*kk).sum(1)*nq*nk
    tr=[]
    for j in range(4):
        M=Rr('q',j).T@(D[:,None]*Rr('k',j)); tr.append(np.trace(M)/np.linalg.norm(M))
    print(name,' | '.join(res),' qk trace/fro',np.round(tr,2))
print('norms', np.linalg.norm(R['blocks.6.attn.qkv.weight']), np.linalg.norm(W['blocks.6.attn.qkv.weight']))
```

<details><summary>Sandbox output of code run 82 (327 characters)</summary>

```
changed ['blocks.6.attn.qkv.weight', 'blocks.6.attn.qkv.bias'] True
before qk 0.73 0.57 0.74 0.18 | qv 0.71 0.63 0.81 0.28 | kv 0.78 0.85 0.85 0.86  qk trace/fro [ 0.86  1.98  1.22 -2.01]
after qk 0.76 0.86 0.86 0.82 | qv 0.60 0.86 0.93 0.72 | kv 0.78 0.85 0.85 0.86  qk trace/fro [0.86 1.98 1.22 2.01]
norms 52.84577 52.84577
```

</details>

### Turn 83 · model

**Diagnosis**

The bug is a sign flip of the query projection for one attention head: block 6, head 3. In `blocks.6.attn.qkv`, the rows 288–383 of the weight and the matching bias entries were multiplied by −1.

**How I found it.** In MViT, channel c of each head shares one pooling kernel and one pooling LayerNorm across all heads. That makes the Q, K and V rows comparable channel by channel within a block.

- **Normal heads.** Across all blocks, the healthy heads agree with their siblings, typically about 0.5 to 0.95 on these channel-matched checks:
  - The Q–K relation is positive self-similarity, so Q looks like K.
  - The Q–V and K–V relations are both negative, so Q and K each look like −V. This fits residual pooling, where each head adds its pooled query to the attention output.
- **Block 6, head 3.** This head is the only one where the pattern is mirrored:
  - The Q–K bilinear form has a mirror-image spectrum: trace/fro is −2.0, while its siblings are positive.
  - Channel by channel, Q–K agrees with the siblings only 0.18 of the time and Q–V only 0.28, against about 0.6–0.9 for every other head.
  - K–V is completely normal (0.86). That rules out K or V, and leaves Q as the flipped tensor.
- **Scale.** The head's row norms are unchanged, so the corruption is exactly a factor of −1.
- **Bias.** The relation between query weights and bias (‖Wm+b‖/‖Wm−b‖ > 1) holds in almost every query head, including this one as it stands. That means the weights and bias still share the same relative sign, so the bias was flipped together with the weights.

**Other checks.** I examined every block in the same ways:
- residual-basis profiles
- MLP pairing
- pool-kernel/qkv balance
- relative-position geometry
- value/output circuits
- spectra
- duplicates

Nothing else is clearly broken. Two things stand out but look like natural variation rather than corruption:
- The tiny `blocks.15` rel_pos and pool_q weights are explained by weight decay: those parameters get no gradient because the head only reads the class token.
- The pool_q kernels in block 14 are oddly distributed. They are internally consistent and match no corruption pattern I could identify, so I left them alone.

**Fix.** Negate the two slices back. This is an exact undo. After the repair, head 3 agrees with its siblings on every test (Q–K 0.82, Q–V 0.72, trace +2.01).

```repair
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    wn, bn = 'blocks.6.attn.qkv.weight', 'blocks.6.attn.qkv.bias'
    w = W[wn].copy()
    b = W[bn].copy()
    # query rows of head 3 in block 6 (qkv layout: [q heads | k heads | v heads], head_dim=96)
    w[288:384] *= -1
    b[288:384] *= -1
    out[wn] = w.astype(W[wn].dtype)
    out[bn] = b.astype(W[bn].dtype)
    return out
```

## Final answer

**Diagnosis**

The bug is a sign flip of the query projection for one attention head: block 6, head 3. In `blocks.6.attn.qkv`, the rows 288–383 of the weight and the matching bias entries were multiplied by −1.

**How I found it.** In MViT, channel c of each head shares one pooling kernel and one pooling LayerNorm across all heads. That makes the Q, K and V rows comparable channel by channel within a block.

- **Normal heads.** Across all blocks, the healthy heads agree with their siblings, typically about 0.5 to 0.95 on these channel-matched checks:
  - The Q–K relation is positive self-similarity, so Q looks like K.
  - The Q–V and K–V relations are both negative, so Q and K each look like −V. This fits residual pooling, where each head adds its pooled query to the attention output.
- **Block 6, head 3.** This head is the only one where the pattern is mirrored:
  - The Q–K bilinear form has a mirror-image spectrum: trace/fro is −2.0, while its siblings are positive.
  - Channel by channel, Q–K agrees with the siblings only 0.18 of the time and Q–V only 0.28, against about 0.6–0.9 for every other head.
  - K–V is completely normal (0.86). That rules out K or V, and leaves Q as the flipped tensor.
- **Scale.** The head's row norms are unchanged, so the corruption is exactly a factor of −1.
- **Bias.** The relation between query weights and bias (‖Wm+b‖/‖Wm−b‖ > 1) holds in almost every query head, including this one as it stands. That means the weights and bias still share the same relative sign, so the bias was flipped together with the weights.

**Other checks.** I examined every block in the same ways:
- residual-basis profiles
- MLP pairing
- pool-kernel/qkv balance
- relative-position geometry
- value/output circuits
- spectra
- duplicates

Nothing else is clearly broken. Two things stand out but look like natural variation rather than corruption:
- The tiny `blocks.15` rel_pos and pool_q weights are explained by weight decay: those parameters get no gradient because the head only reads the class token.
- The pool_q kernels in block 14 are oddly distributed. They are internally consistent and match no corruption pattern I could identify, so I left them alone.

**Fix.** Negate the two slices back. This is an exact undo. After the repair, head 3 agrees with its siblings on every test (Q–K 0.82, Q–V 0.72, trace +2.01).

```repair
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    wn, bn = 'blocks.6.attn.qkv.weight', 'blocks.6.attn.qkv.bias'
    w = W[wn].copy()
    b = W[bn].copy()
    # query rows of head 3 in block 6 (qkv layout: [q heads | k heads | v heads], head_dim=96)
    w[288:384] *= -1
    b[288:384] *= -1
    out[wn] = w.astype(W[wn].dtype)
    out[bn] = b.astype(W[bn].dtype)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = {k: v for k, v in W.items()}
    wn, bn = 'blocks.6.attn.qkv.weight', 'blocks.6.attn.qkv.bias'
    w = W[wn].copy()
    b = W[bn].copy()
    # query rows of head 3 in block 6 (qkv layout: [q heads | k heads | v heads], head_dim=96)
    w[288:384] *= -1
    b[288:384] *= -1
    out[wn] = w.astype(W[wn].dtype)
    out[bn] = b.astype(W[bn].dtype)
    return out
```
