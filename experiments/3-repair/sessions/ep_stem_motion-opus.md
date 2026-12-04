# Repair · ep_stem_motion · Claude Opus 5.5

|  |  |
|---|---|
| Frontier model | Claude Opus 5.5 |
| Echo model | EchoPrime |
| Fault case | ep_stem_motion |
| Status | repaired |
| Code runs | 100 |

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
conv_proj.weight                         (96, 3, 3, 7, 7)     0.0007299    0.05449     -0.4462      0.3737      11.21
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

I'll start with a broad scan of the weights: per-block statistics, attention head structure, and anything that looks out of line with neighbouring blocks.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
# per-block summaries of qkv by q/k/v and heads
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight']; bb=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3; nh=D//96
    out=[]
    for i,n in enumerate('qkv'):
        ws=w[i*D:(i+1)*D]; bs=bb[i*D:(i+1)*D]
        out.append(f"{n}: wstd {ws.std():.4f} bstd {bs.std():.3f} bmean {bs.mean():.3f}")
    print(b,nh,' | '.join(out))
print()
for b in range(16):
    p=W[f'blocks.{b}.attn.project.0.weight']
    m0=W[f'blocks.{b}.mlp.0.weight'];m3=W[f'blocks.{b}.mlp.3.weight']
    s=lambda a: np.linalg.svd(a,compute_uv=False)
    print(b,'proj sv',s(p)[:3],s(p)[-2:],'mlp0',s(m0)[:3],'mlp3',s(m3)[:3])
```

<details><summary>Sandbox output of code run 1 (3,745 characters)</summary>

```
0 1 q: wstd 0.0831 bstd 0.250 bmean 0.003 | k: wstd 0.0775 bstd 0.583 bmean 0.035 | v: wstd 0.0868 bstd 0.217 bmean -0.019
1 2 q: wstd 0.0813 bstd 0.675 bmean 0.029 | k: wstd 0.0770 bstd 0.502 bmean -0.016 | v: wstd 0.0889 bstd 0.326 bmean -0.025
2 2 q: wstd 0.0795 bstd 0.796 bmean -0.029 | k: wstd 0.0788 bstd 0.488 bmean 0.003 | v: wstd 0.0799 bstd 0.270 bmean -0.003
3 4 q: wstd 0.0830 bstd 0.644 bmean 0.052 | k: wstd 0.0764 bstd 0.417 bmean 0.025 | v: wstd 0.0801 bstd 0.261 bmean -0.015
4 4 q: wstd 0.0791 bstd 0.706 bmean -0.021 | k: wstd 0.0765 bstd 0.587 bmean -0.004 | v: wstd 0.0789 bstd 0.338 bmean -0.022
5 4 q: wstd 0.0788 bstd 0.581 bmean 0.033 | k: wstd 0.0761 bstd 0.451 bmean 0.021 | v: wstd 0.0792 bstd 0.301 bmean -0.038
6 4 q: wstd 0.0801 bstd 0.604 bmean -0.006 | k: wstd 0.0785 bstd 0.579 bmean -0.034 | v: wstd 0.0798 bstd 0.316 bmean 0.015
7 4 q: wstd 0.0802 bstd 0.642 bmean 0.002 | k: wstd 0.0792 bstd 0.693 bmean 0.002 | v: wstd 0.0804 bstd 0.274 bmean -0.013
8 4 q: wstd 0.0806 bstd 0.589 bmean 0.005 | k: wstd 0.0794 bstd 0.511 bmean -0.050 | v: wstd 0.0800 bstd 0.276 bmean 0.003
9 4 q: wstd 0.0804 bstd 0.464 bmean 0.016 | k: wstd 0.0776 bstd 0.351 bmean -0.014 | v: wstd 0.0802 bstd 0.264 bmean 0.013
10 4 q: wstd 0.0801 bstd 0.399 bmean 0.015 | k: wstd 0.0780 bstd 0.338 bmean -0.026 | v: wstd 0.0796 bstd 0.217 bmean -0.016
11 4 q: wstd 0.0797 bstd 0.390 bmean -0.002 | k: wstd 0.0783 bstd 0.319 bmean 0.008 | v: wstd 0.0802 bstd 0.223 bmean -0.015
12 4 q: wstd 0.0798 bstd 0.405 bmean 0.051 | k: wstd 0.0793 bstd 0.267 bmean 0.006 | v: wstd 0.0795 bstd 0.216 bmean 0.019
13 4 q: wstd 0.0817 bstd 0.524 bmean 0.050 | k: wstd 0.0794 bstd 0.322 bmean -0.010 | v: wstd 0.0800 bstd 0.162 bmean -0.008
14 8 q: wstd 0.0831 bstd 0.615 bmean -0.042 | k: wstd 0.0784 bstd 0.383 bmean -0.031 | v: wstd 0.0802 bstd 0.098 bmean 0.001
15 8 q: wstd 0.0792 bstd 0.842 bmean -0.004 | k: wstd 0.0795 bstd 0.838 bmean -0.011 | v: wstd 0.0788 bstd 0.260 bmean 0.002

0 proj sv [1.7744 1.6999 1.6353] [0.0029 0.0012] mlp0 [6.6584 3.3095 3.1786] mlp3 [5.3893 4.8505 4.379 ]
1 proj sv [4.0636 2.6998 2.5423] [0.0011 0.0005] mlp0 [10.4712  5.6214  4.9669] mlp3 [6.3799 5.1583 4.6797]
2 proj sv [3.9778 2.4676 2.4099] [0.0075 0.0003] mlp0 [4.464 3.393 3.213] mlp3 [7.4378 4.1161 3.8172]
3 proj sv [3.7434 3.4005 3.2406] [0.0043 0.002 ] mlp0 [18.0231  9.25    8.3688] mlp3 [8.8493 7.5695 6.9988]
4 proj sv [4.3076 3.3457 3.2029] [0.0037 0.0017] mlp0 [15.8306  8.8689  8.3047] mlp3 [10.874   7.6192  6.9742]
5 proj sv [4.0474 3.2974 3.2758] [0.0044 0.0017] mlp0 [15.1824  8.1029  8.0206] mlp3 [12.9036  8.8993  7.5336]
6 proj sv [4.13   3.4252 3.4161] [0.0038 0.0003] mlp0 [15.2203  7.9635  7.7954] mlp3 [14.1515  9.8031  8.1792]
7 proj sv [4.1055 3.4789 3.3909] [0.0054 0.0021] mlp0 [15.1662  8.0779  7.8332] mlp3 [16.7521 10.6144  8.6278]
8 proj sv [4.7413 3.428  3.3233] [0.0022 0.0003] mlp0 [14.1813  7.7708  7.5971] mlp3 [16.6531 11.307   8.6226]
9 proj sv [4.6315 3.4624 3.2862] [0.0038 0.0012] mlp0 [13.7447  8.0556  7.6338] mlp3 [18.3804 12.8678  9.068 ]
10 proj sv [4.8401 3.4275 3.2383] [0.0021 0.0014] mlp0 [13.2726  7.4944  6.9311] mlp3 [19.2153 15.1776  9.3783]
11 proj sv [5.4186 3.4276 3.363 ] [0.0071 0.0009] mlp0 [13.1662  7.3392  6.962 ] mlp3 [18.7983 15.0823  9.2627]
12 proj sv [5.7059 3.6034 3.5221] [0.0045 0.0021] mlp0 [13.329   7.4298  7.3269] mlp3 [20.1651 14.1306  9.2874]
13 proj sv [6.8689 3.8876 3.7833] [0.0022 0.0014] mlp0 [13.9665  7.5112  7.2237] mlp3 [19.5029 10.7747  9.6693]
14 proj sv [7.1728 6.0048 5.9025] [0.0019 0.0005] mlp0 [24.2522 17.9259 16.9643] mlp3 [19.4806 18.2708 17.6094]
15 proj sv [7.9074 7.5494 7.2479] [0.0031 0.0013] mlp0 [28.7017 19.0331 18.0605] mlp3 [25.007  22.2987 20.6552]
```

</details>

### Turn 2 · model

Block 2's MLP has a noticeably smaller scale than its neighbours (weight std about 0.047 versus about 0.08). Next I'll check whether the MLP hidden units still pair up consistently between `mlp.0` and `mlp.3`, and look at the element distributions.

```python
import numpy as np
from scipy.stats import kurtosis, spearmanr
for b in range(16):
    m0=W[f'blocks.{b}.mlp.0.weight'];b0=W[f'blocks.{b}.mlp.0.bias'];m3=W[f'blocks.{b}.mlp.3.weight']
    r0=np.linalg.norm(m0,axis=1); c3=np.linalg.norm(m3,axis=0)
    print(b, 'corr rownorm0/colnorm3 %.3f'%spearmanr(r0,c3)[0], 'corr bias/rownorm %.3f'%spearmanr(b0,r0)[0],
          'kurt m0 %.2f m3 %.2f'%(kurtosis(m0.ravel()),kurtosis(m3.ravel())),
          'row-norm cv %.3f'%(r0.std()/r0.mean()), 'col-norm m0 cv %.3f'%(np.linalg.norm(m0,axis=0).std()/np.linalg.norm(m0,axis=0).mean()))
```

<details><summary>Sandbox output of code run 2 (1,866 characters)</summary>

```
0 corr rownorm0/colnorm3 0.729 corr bias/rownorm -0.407 kurt m0 1.29 m3 1.89 row-norm cv 0.361 col-norm m0 cv 0.115
1 corr rownorm0/colnorm3 0.348 corr bias/rownorm -0.387 kurt m0 2.01 m3 2.12 row-norm cv 0.092 col-norm m0 cv 0.085
2 corr rownorm0/colnorm3 0.852 corr bias/rownorm -0.668 kurt m0 12.59 m3 40.13 row-norm cv 1.248 col-norm m0 cv 0.058
3 corr rownorm0/colnorm3 0.257 corr bias/rownorm -0.583 kurt m0 0.86 m3 1.12 row-norm cv 0.080 col-norm m0 cv 0.118
4 corr rownorm0/colnorm3 0.320 corr bias/rownorm -0.581 kurt m0 0.47 m3 2.04 row-norm cv 0.067 col-norm m0 cv 0.078
5 corr rownorm0/colnorm3 0.387 corr bias/rownorm -0.428 kurt m0 0.24 m3 6.98 row-norm cv 0.061 col-norm m0 cv 0.071
6 corr rownorm0/colnorm3 0.410 corr bias/rownorm -0.209 kurt m0 0.19 m3 12.44 row-norm cv 0.057 col-norm m0 cv 0.055
7 corr rownorm0/colnorm3 0.540 corr bias/rownorm -0.138 kurt m0 0.18 m3 15.11 row-norm cv 0.064 col-norm m0 cv 0.046
8 corr rownorm0/colnorm3 0.638 corr bias/rownorm -0.116 kurt m0 0.26 m3 10.74 row-norm cv 0.066 col-norm m0 cv 0.045
9 corr rownorm0/colnorm3 0.628 corr bias/rownorm -0.004 kurt m0 0.11 m3 7.84 row-norm cv 0.059 col-norm m0 cv 0.048
10 corr rownorm0/colnorm3 0.634 corr bias/rownorm -0.141 kurt m0 0.17 m3 4.00 row-norm cv 0.070 col-norm m0 cv 0.050
11 corr rownorm0/colnorm3 0.590 corr bias/rownorm -0.061 kurt m0 0.12 m3 4.53 row-norm cv 0.070 col-norm m0 cv 0.046
12 corr rownorm0/colnorm3 0.523 corr bias/rownorm -0.178 kurt m0 0.12 m3 8.40 row-norm cv 0.063 col-norm m0 cv 0.051
13 corr rownorm0/colnorm3 0.409 corr bias/rownorm -0.070 kurt m0 0.11 m3 11.77 row-norm cv 0.056 col-norm m0 cv 0.043
14 corr rownorm0/colnorm3 0.367 corr bias/rownorm 0.083 kurt m0 0.23 m3 0.55 row-norm cv 0.064 col-norm m0 cv 0.097
15 corr rownorm0/colnorm3 0.317 corr bias/rownorm 0.072 kurt m0 0.16 m3 0.65 row-norm cv 0.060 col-norm m0 cv 0.099
```

</details>

### Turn 3 · model

Block 2's MLP has many near-dead hidden units, but `mlp.0` rows and `mlp.3` columns stay consistent (correlation 0.85). That looks like a natural pruning pattern, not corruption. Next I'll check the relative-position tables for smoothness and the pooling kernels for their spatial structure.

```python
import numpy as np
def adjcorr(r):
    a=r[:-1];b=r[1:]
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
for b in range(16):
    s=[]
    for n in 'hwt':
        r=W[f'blocks.{b}.attn.rel_pos_{n}']
        s.append(f"{n}:{adjcorr(r):.3f} cen/edge {np.linalg.norm(r[len(r)//2-2:len(r)//2+3])/np.sqrt(5):.3f}/{np.linalg.norm(r[:3])/np.sqrt(3):.3f}")
    print(b,' '.join(s))
print()
for b in range(16):
    out=[]
    for p in ['q','k','v']:
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]  # 96,3,3,3
        m=np.abs(k).mean(0)
        sym_t=np.corrcoef(k.reshape(96,-1).ravel(), k[:,::-1].reshape(96,-1).ravel())[0,1]
        sym_h=np.corrcoef(k.ravel(), k[:,:,::-1].ravel())[0,1]
        sym_w=np.corrcoef(k.ravel(), k[:,:,:,::-1].ravel())[0,1]
        out.append(f"{p}: center {m[1,1,1]:.3f} mean {m.mean():.3f} sumMean {k.sum((1,2,3)).mean():.3f} symT {sym_t:.2f} symH {sym_h:.2f} symW {sym_w:.2f}")
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 3 (4,969 characters)</summary>

```
0 h:-0.058 cen/edge 0.569/0.922 w:-0.073 cen/edge 0.496/1.071 t:0.199 cen/edge 0.420/0.535
1 h:0.346 cen/edge 0.847/0.920 w:0.312 cen/edge 0.782/0.797 t:0.238 cen/edge 1.032/0.874
2 h:0.157 cen/edge 0.801/1.011 w:0.136 cen/edge 0.761/0.974 t:0.182 cen/edge 0.828/0.749
3 h:0.613 cen/edge 1.416/1.653 w:0.589 cen/edge 1.371/1.378 t:0.242 cen/edge 1.518/0.831
4 h:0.471 cen/edge 1.226/1.178 w:0.599 cen/edge 1.274/1.092 t:0.227 cen/edge 1.424/0.901
5 h:0.682 cen/edge 1.312/1.595 w:0.600 cen/edge 1.434/1.128 t:0.429 cen/edge 1.620/1.027
6 h:0.696 cen/edge 1.558/1.493 w:0.707 cen/edge 1.644/1.350 t:0.217 cen/edge 1.407/0.833
7 h:0.743 cen/edge 1.798/1.406 w:0.747 cen/edge 1.763/1.336 t:0.426 cen/edge 1.434/1.264
8 h:0.723 cen/edge 1.193/1.686 w:0.726 cen/edge 1.526/1.474 t:0.465 cen/edge 1.198/0.842
9 h:0.644 cen/edge 1.381/1.250 w:0.670 cen/edge 1.236/1.282 t:0.622 cen/edge 1.121/1.045
10 h:0.615 cen/edge 1.296/1.419 w:0.555 cen/edge 1.098/1.446 t:0.450 cen/edge 0.955/1.017
11 h:0.458 cen/edge 0.962/0.828 w:0.663 cen/edge 1.356/1.389 t:0.293 cen/edge 1.020/0.725
12 h:0.390 cen/edge 1.070/0.954 w:0.436 cen/edge 1.088/0.950 t:0.085 cen/edge 0.878/1.014
13 h:0.284 cen/edge 0.928/0.858 w:0.359 cen/edge 0.857/1.038 t:0.231 cen/edge 0.964/0.794
14 h:0.552 cen/edge 0.904/1.053 w:0.490 cen/edge 1.111/1.082 t:0.252 cen/edge 1.023/0.841
15 h:-0.114 cen/edge 0.000/0.000 w:-0.072 cen/edge 0.000/0.000 t:-0.073 cen/edge 0.000/0.000

0 q: center 0.160 mean 0.046 sumMean -0.020 symT 0.87 symH 0.53 symW 0.51 | k: center 0.029 mean 0.053 sumMean -0.120 symT 0.27 symH 0.43 symW 0.40 | v: center 0.025 mean 0.056 sumMean 0.101 symT 0.27 symH 0.64 symW 0.64
1 q: center 0.134 mean 0.054 sumMean 0.017 symT 0.65 symH 0.66 symW 0.70 | k: center 0.056 mean 0.056 sumMean -0.106 symT 0.70 symH 0.57 symW 0.68 | v: center 0.075 mean 0.061 sumMean -0.049 symT 0.62 symH 0.56 symW 0.65
2 q: center 0.138 mean 0.048 sumMean 0.046 symT 0.81 symH 0.66 symW 0.71 | k: center 0.070 mean 0.063 sumMean 0.090 symT 0.79 symH 0.66 symW 0.74 | v: center 0.050 mean 0.056 sumMean -0.051 symT 0.83 symH 0.79 symW 0.83
3 q: center 0.133 mean 0.054 sumMean -0.002 symT 0.82 symH 0.63 symW 0.76 | k: center 0.095 mean 0.046 sumMean 0.111 symT 0.88 symH 0.39 symW 0.41 | v: center 0.097 mean 0.046 sumMean 0.023 symT 0.92 symH 0.24 symW 0.34
4 q: center 0.232 mean 0.040 sumMean 0.060 symT 0.93 symH 0.77 symW 0.82 | k: center 0.157 mean 0.050 sumMean 0.108 symT 0.89 symH 0.68 symW 0.71 | v: center 0.165 mean 0.049 sumMean -0.001 symT 0.92 symH 0.65 symW 0.74
5 q: center 0.241 mean 0.038 sumMean 0.030 symT 0.92 symH 0.76 symW 0.89 | k: center 0.041 mean 0.042 sumMean -0.010 symT 0.87 symH 0.28 symW 0.27 | v: center 0.054 mean 0.045 sumMean 0.014 symT 0.92 symH 0.08 symW 0.14
6 q: center 0.225 mean 0.041 sumMean 0.049 symT 0.94 symH 0.69 symW 0.80 | k: center 0.126 mean 0.052 sumMean -0.061 symT 0.78 symH 0.60 symW 0.77 | v: center 0.142 mean 0.052 sumMean 0.030 symT 0.86 symH 0.34 symW 0.83
7 q: center 0.237 mean 0.039 sumMean 0.099 symT 0.92 symH 0.75 symW 0.82 | k: center 0.099 mean 0.048 sumMean 0.098 symT 0.90 symH 0.47 symW 0.48 | v: center 0.109 mean 0.048 sumMean 0.046 symT 0.93 symH 0.18 symW 0.51
8 q: center 0.214 mean 0.039 sumMean -0.017 symT 0.91 symH 0.69 symW 0.79 | k: center 0.116 mean 0.049 sumMean 0.001 symT 0.86 symH 0.69 symW 0.53 | v: center 0.125 mean 0.050 sumMean -0.006 symT 0.91 symH 0.37 symW 0.56
9 q: center 0.198 mean 0.041 sumMean -0.011 symT 0.90 symH 0.61 symW 0.80 | k: center 0.090 mean 0.044 sumMean 0.106 symT 0.91 symH 0.50 symW 0.46 | v: center 0.113 mean 0.048 sumMean 0.129 symT 0.95 symH 0.27 symW 0.49
10 q: center 0.192 mean 0.043 sumMean 0.072 symT 0.89 symH 0.60 symW 0.84 | k: center 0.094 mean 0.052 sumMean 0.106 symT 0.73 symH 0.52 symW 0.58 | v: center 0.111 mean 0.056 sumMean -0.002 symT 0.73 symH 0.33 symW 0.61
11 q: center 0.139 mean 0.046 sumMean -0.000 symT 0.85 symH 0.52 symW 0.82 | k: center 0.098 mean 0.046 sumMean -0.035 symT 0.82 symH 0.59 symW 0.52 | v: center 0.130 mean 0.054 sumMean -0.167 symT 0.81 symH 0.40 symW 0.56
12 q: center 0.116 mean 0.052 sumMean -0.091 symT 0.78 symH 0.54 symW 0.84 | k: center 0.086 mean 0.052 sumMean -0.036 symT 0.56 symH 0.46 symW 0.60 | v: center 0.106 mean 0.055 sumMean 0.011 symT 0.58 symH 0.32 symW 0.62
13 q: center 0.095 mean 0.054 sumMean -0.095 symT 0.71 symH 0.60 symW 0.82 | k: center 0.092 mean 0.053 sumMean -0.045 symT 0.27 symH 0.57 symW 0.54 | v: center 0.116 mean 0.058 sumMean -0.026 symT 0.22 symH 0.51 symW 0.56
14 q: center 0.110 mean 0.045 sumMean 0.245 symT 0.73 symH 0.78 symW 0.73 | k: center 0.143 mean 0.041 sumMean -0.067 symT 0.74 symH 0.47 symW 0.85 | v: center 0.208 mean 0.043 sumMean 0.018 symT 0.70 symH 0.37 symW 0.96
15 q: center 0.000 mean 0.000 sumMean 0.000 symT 0.33 symH 0.36 symW 0.32 | k: center 0.115 mean 0.054 sumMean 0.036 symT 0.27 symH 0.33 symW 0.48 | v: center 0.122 mean 0.061 sumMean -0.004 symT 0.28 symH 0.21 symW 0.45
```

</details>

### Turn 4 · model

Block 0's `rel_pos_h` and `rel_pos_w` have negative lag-1 autocorrelation, unlike every other trained block. Its key pool stride is 8, so I'll check autocorrelation at lags up to 8 and compare the h and w tables against each other.

```python
import numpy as np
def lagcorr(r,l):
    a=r[:-l];b=r[l:]
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def cc(a,b):
    a=a-a.mean();b=b-b.mean();return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
for b in range(15):
    h=W[f'blocks.{b}.attn.rel_pos_h'];w=W[f'blocks.{b}.attn.rel_pos_w']
    print(b, 'h lags',[round(lagcorr(h,l),2) for l in range(1,9)], 'w lags',[round(lagcorr(w,l),2) for l in range(1,9)], 'h~w %.3f'%cc(h,w), 'h~flip w %.3f'%cc(h,w[::-1]))
h=W['blocks.0.attn.rel_pos_h']
print(np.linalg.norm(h,axis=1).round(2))
print(np.linalg.norm(W['blocks.0.attn.rel_pos_w'],axis=1).round(2))
```

<details><summary>Sandbox output of code run 4 (6,189 characters)</summary>

```
0 h lags [np.float32(-0.06), np.float32(0.23), np.float32(-0.07), np.float32(0.22), np.float32(-0.09), np.float32(0.19), np.float32(-0.08), np.float32(0.25)] w lags [np.float32(-0.07), np.float32(0.15), np.float32(-0.06), np.float32(0.15), np.float32(-0.07), np.float32(0.13), np.float32(-0.07), np.float32(0.19)] h~w 0.253 h~flip w -0.056
1 h lags [np.float32(0.35), np.float32(0.5), np.float32(0.22), np.float32(0.3), np.float32(0.11), np.float32(0.15), np.float32(0.01), np.float32(0.03)] w lags [np.float32(0.31), np.float32(0.35), np.float32(0.16), np.float32(0.17), np.float32(0.06), np.float32(0.05), np.float32(-0.03), np.float32(-0.03)] h~w 0.178 h~flip w 0.193
2 h lags [np.float32(0.16), np.float32(0.51), np.float32(0.02), np.float32(0.5), np.float32(-0.07), np.float32(0.27), np.float32(-0.14), np.float32(0.24)] w lags [np.float32(0.14), np.float32(0.45), np.float32(0.02), np.float32(0.45), np.float32(-0.09), np.float32(0.19), np.float32(-0.17), np.float32(0.18)] h~w 0.244 h~flip w 0.099
3 h lags [np.float32(0.61), np.float32(0.39), np.float32(0.2), np.float32(0.06), np.float32(-0.09), np.float32(-0.21), np.float32(-0.29), np.float32(-0.34)] w lags [np.float32(0.59), np.float32(0.32), np.float32(0.1), np.float32(-0.08), np.float32(-0.21), np.float32(-0.28), np.float32(-0.3), np.float32(-0.27)] h~w 0.252 h~flip w 0.192
4 h lags [np.float32(0.47), np.float32(0.47), np.float32(0.1), np.float32(0.08), np.float32(-0.18), np.float32(-0.22), np.float32(-0.39), np.float32(-0.4)] w lags [np.float32(0.6), np.float32(0.45), np.float32(0.14), np.float32(0.02), np.float32(-0.19), np.float32(-0.26), np.float32(-0.4), np.float32(-0.42)] h~w 0.066 h~flip w 0.050
5 h lags [np.float32(0.68), np.float32(0.57), np.float32(0.31), np.float32(0.16), np.float32(-0.08), np.float32(-0.2), np.float32(-0.37), np.float32(-0.46)] w lags [np.float32(0.6), np.float32(0.41), np.float32(0.07), np.float32(-0.06), np.float32(-0.21), np.float32(-0.22), np.float32(-0.32), np.float32(-0.26)] h~w 0.108 h~flip w 0.046
6 h lags [np.float32(0.7), np.float32(0.49), np.float32(0.23), np.float32(0.05), np.float32(-0.08), np.float32(-0.21), np.float32(-0.29), np.float32(-0.38)] w lags [np.float32(0.71), np.float32(0.46), np.float32(0.22), np.float32(0.03), np.float32(-0.11), np.float32(-0.23), np.float32(-0.3), np.float32(-0.37)] h~w 0.170 h~flip w 0.158
7 h lags [np.float32(0.74), np.float32(0.54), np.float32(0.29), np.float32(0.1), np.float32(-0.07), np.float32(-0.2), np.float32(-0.29), np.float32(-0.38)] w lags [np.float32(0.75), np.float32(0.48), np.float32(0.19), np.float32(-0.03), np.float32(-0.18), np.float32(-0.29), np.float32(-0.34), np.float32(-0.35)] h~w -0.039 h~flip w -0.060
8 h lags [np.float32(0.72), np.float32(0.56), np.float32(0.35), np.float32(0.21), np.float32(0.04), np.float32(-0.08), np.float32(-0.2), np.float32(-0.24)] w lags [np.float32(0.73), np.float32(0.53), np.float32(0.26), np.float32(0.06), np.float32(-0.09), np.float32(-0.2), np.float32(-0.27), np.float32(-0.29)] h~w 0.203 h~flip w 0.178
9 h lags [np.float32(0.64), np.float32(0.44), np.float32(0.21), np.float32(0.06), np.float32(-0.06), np.float32(-0.19), np.float32(-0.26), np.float32(-0.35)] w lags [np.float32(0.67), np.float32(0.48), np.float32(0.24), np.float32(0.08), np.float32(-0.01), np.float32(-0.1), np.float32(-0.14), np.float32(-0.18)] h~w 0.060 h~flip w 0.051
10 h lags [np.float32(0.61), np.float32(0.48), np.float32(0.27), np.float32(0.15), np.float32(0.01), np.float32(-0.1), np.float32(-0.2), np.float32(-0.24)] w lags [np.float32(0.56), np.float32(0.5), np.float32(0.24), np.float32(0.15), np.float32(-0.03), np.float32(-0.1), np.float32(-0.21), np.float32(-0.22)] h~w 0.212 h~flip w 0.228
11 h lags [np.float32(0.46), np.float32(0.34), np.float32(0.08), np.float32(-0.01), np.float32(-0.08), np.float32(-0.14), np.float32(-0.15), np.float32(-0.19)] w lags [np.float32(0.66), np.float32(0.5), np.float32(0.29), np.float32(0.11), np.float32(-0.02), np.float32(-0.17), np.float32(-0.21), np.float32(-0.34)] h~w 0.051 h~flip w 0.031
12 h lags [np.float32(0.39), np.float32(0.18), np.float32(0.02), np.float32(-0.08), np.float32(-0.13), np.float32(-0.22), np.float32(-0.19), np.float32(-0.22)] w lags [np.float32(0.44), np.float32(0.27), np.float32(0.13), np.float32(-0.03), np.float32(-0.12), np.float32(-0.24), np.float32(-0.2), np.float32(-0.25)] h~w 0.262 h~flip w 0.188
13 h lags [np.float32(0.28), np.float32(0.22), np.float32(-0.02), np.float32(-0.05), np.float32(-0.09), np.float32(-0.15), np.float32(-0.06), np.float32(-0.13)] w lags [np.float32(0.36), np.float32(0.23), np.float32(0.07), np.float32(-0.03), np.float32(-0.07), np.float32(-0.18), np.float32(-0.15), np.float32(-0.24)] h~w 0.198 h~flip w 0.184
14 h lags [np.float32(0.55), np.float32(0.5), np.float32(0.32), np.float32(0.26), np.float32(0.11), np.float32(0.02), np.float32(-0.12), np.float32(-0.23)] w lags [np.float32(0.49), np.float32(0.41), np.float32(0.17), np.float32(0.12), np.float32(-0.06), np.float32(-0.15), np.float32(-0.27), np.float32(-0.33)] h~w 0.270 h~flip w 0.192
[1.24 0.72 0.71 0.66 0.66 0.54 0.61 0.66 1.08 0.55 0.54 0.57 0.71 0.62
 0.59 0.52 0.91 0.52 0.61 0.52 0.64 0.42 0.53 0.6  0.87 0.47 0.52 0.53
 0.61 0.49 0.55 0.48 0.82 0.48 0.52 0.52 0.39 0.51 0.52 0.47 0.65 0.55
 0.46 0.62 0.45 0.67 0.57 0.68 0.8  0.54 0.51 0.47 0.45 0.58 0.58 0.57
 0.58 0.53 0.44 0.49 0.45 0.39 0.44 0.53 0.5  0.6  0.5  0.56 0.54 0.56
 0.5  0.67 0.59 0.61 0.53 0.62 0.61 0.69 0.64 0.74 0.63 0.6  0.54 0.72
 0.64 0.68 0.55 0.68 0.6  0.59 0.71 0.86 0.67 0.84 0.7  0.68 0.69 0.77
 0.68 0.83 0.86 1.   0.7  1.22 0.   0.   0.   0.   0.   0.   0.  ]
[1.61 0.6  0.71 0.64 0.66 0.6  0.69 0.61 1.07 0.62 0.54 0.63 0.51 0.58
 0.49 0.55 0.89 0.51 0.51 0.57 0.56 0.53 0.41 0.54 0.92 0.42 0.52 0.51
 0.59 0.5  0.47 0.38 0.88 0.46 0.51 0.45 0.47 0.53 0.44 0.47 0.87 0.56
 0.46 0.63 0.44 0.64 0.46 0.53 0.86 0.55 0.44 0.49 0.44 0.56 0.47 0.48
 0.5  0.46 0.5  0.47 0.47 0.46 0.48 0.41 0.5  0.55 0.55 0.51 0.47 0.48
 0.5  0.52 0.67 0.64 0.56 0.61 0.58 0.7  0.49 0.67 0.71 0.74 0.65 0.76
 0.63 0.69 0.6  0.7  0.81 0.74 0.54 0.78 0.69 0.75 0.62 0.67 0.78 0.9
 0.9  0.94 0.8  0.71 0.83 1.14 0.   0.   0.   0.   0.   0.   0.  ]
```

</details>

### Turn 5 · model

Block 0's relative positions look natural: there is a period-8 pattern matching its stride-8 key pooling, and the last 7 rows are unused and zero. Next I'll test residual-stream channel consistency. I'll correlate per-channel norms of every tensor that reads from or writes to the residual stream across blocks in each stage, to catch any channel permutation.

```python
import numpy as np
stages={96:[0],192:[1,2],384:list(range(3,14)),768:[14,15]}
def feats(b):
    f={}
    D=W[f'blocks.{b}.norm1.weight'].shape[0]
    Dout=W[f'blocks.{b}.norm2.weight'].shape[0]
    f[('in',D,'norm1.w')]=W[f'blocks.{b}.norm1.weight']
    f[('in',D,'norm1.b')]=W[f'blocks.{b}.norm1.bias']
    f[('in',D,'qkv.colnorm')]=np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0)
    f[('out',Dout,'proj.rownorm')]=np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1)
    f[('out',Dout,'proj.b')]=W[f'blocks.{b}.attn.project.0.bias']
    f[('out',Dout,'norm2.w')]=W[f'blocks.{b}.norm2.weight']
    f[('out',Dout,'norm2.b')]=W[f'blocks.{b}.norm2.bias']
    f[('out',Dout,'mlp0.colnorm')]=np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0)
    f[('out',Dout,'mlp3.rownorm')]=np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1)
    f[('out',Dout,'mlp3.b')]=W[f'blocks.{b}.mlp.3.bias']
    if f'blocks.{b}.project.weight' in W:
        f[('out',Dout,'skipproj.rownorm')]=np.linalg.norm(W[f'blocks.{b}.project.weight'],axis=1)
        f[('out',Dout,'skipproj.b')]=W[f'blocks.{b}.project.bias']
        f[('in',D,'skipproj.colnorm')]=np.linalg.norm(W[f'blocks.{b}.project.weight'],axis=0)
    return f
# top outlier dims per tensor
for b in range(16):
    f=feats(b)
    s=[]
    for k,v in f.items():
        if k[2] in ('mlp3.b','proj.b','norm1.b','norm2.b','skipproj.b','mlp3.rownorm','norm1.w','norm2.w'):
            s.append(f"{k[0]}-{k[2]}:{list(np.argsort(-np.abs(v-np.median(v)))[:3])}")
    print(b,' '.join(s))
print('final norm', np.argsort(-np.abs(W['norm.bias']))[:5], np.argsort(W['norm.weight'])[:5])
```

<details><summary>Sandbox output of code run 5 (6,688 characters)</summary>

```
0 in-norm1.w:[np.int64(27), np.int64(56), np.int64(71)] in-norm1.b:[np.int64(53), np.int64(22), np.int64(26)] out-proj.b:[np.int64(57), np.int64(35), np.int64(20)] out-norm2.w:[np.int64(81), np.int64(85), np.int64(49)] out-norm2.b:[np.int64(20), np.int64(57), np.int64(22)] out-mlp3.rownorm:[np.int64(71), np.int64(19), np.int64(57)] out-mlp3.b:[np.int64(46), np.int64(43), np.int64(69)]
1 in-norm1.w:[np.int64(19), np.int64(49), np.int64(20)] in-norm1.b:[np.int64(57), np.int64(66), np.int64(35)] out-proj.b:[np.int64(93), np.int64(94), np.int64(96)] out-norm2.w:[np.int64(149), np.int64(108), np.int64(167)] out-norm2.b:[np.int64(93), np.int64(96), np.int64(170)] out-mlp3.rownorm:[np.int64(93), np.int64(170), np.int64(104)] out-mlp3.b:[np.int64(93), np.int64(170), np.int64(5)] out-skipproj.b:[np.int64(93), np.int64(16), np.int64(120)]
2 in-norm1.w:[np.int64(27), np.int64(136), np.int64(10)] in-norm1.b:[np.int64(93), np.int64(96), np.int64(170)] out-proj.b:[np.int64(93), np.int64(148), np.int64(145)] out-norm2.w:[np.int64(170), np.int64(93), np.int64(27)] out-norm2.b:[np.int64(93), np.int64(96), np.int64(21)] out-mlp3.rownorm:[np.int64(93), np.int64(170), np.int64(175)] out-mlp3.b:[np.int64(93), np.int64(170), np.int64(21)]
3 in-norm1.w:[np.int64(149), np.int64(56), np.int64(24)] in-norm1.b:[np.int64(93), np.int64(170), np.int64(96)] out-proj.b:[np.int64(101), np.int64(381), np.int64(336)] out-norm2.w:[np.int64(163), np.int64(380), np.int64(63)] out-norm2.b:[np.int64(101), np.int64(381), np.int64(199)] out-mlp3.rownorm:[np.int64(101), np.int64(381), np.int64(251)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(290)] out-skipproj.b:[np.int64(381), np.int64(101), np.int64(205)]
4 in-norm1.w:[np.int64(276), np.int64(38), np.int64(59)] in-norm1.b:[np.int64(101), np.int64(381), np.int64(205)] out-proj.b:[np.int64(101), np.int64(225), np.int64(151)] out-norm2.w:[np.int64(172), np.int64(221), np.int64(86)] out-norm2.b:[np.int64(101), np.int64(199), np.int64(342)] out-mlp3.rownorm:[np.int64(101), np.int64(381), np.int64(131)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(205)]
5 in-norm1.w:[np.int64(276), np.int64(381), np.int64(101)] in-norm1.b:[np.int64(101), np.int64(381), np.int64(205)] out-proj.b:[np.int64(101), np.int64(381), np.int64(272)] out-norm2.w:[np.int64(289), np.int64(163), np.int64(86)] out-norm2.b:[np.int64(101), np.int64(253), np.int64(190)] out-mlp3.rownorm:[np.int64(101), np.int64(381), np.int64(221)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(67)]
6 in-norm1.w:[np.int64(276), np.int64(101), np.int64(381)] in-norm1.b:[np.int64(101), np.int64(381), np.int64(122)] out-proj.b:[np.int64(101), np.int64(307), np.int64(109)] out-norm2.w:[np.int64(272), np.int64(163), np.int64(345)] out-norm2.b:[np.int64(101), np.int64(8), np.int64(253)] out-mlp3.rownorm:[np.int64(101), np.int64(381), np.int64(221)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(336)]
7 in-norm1.w:[np.int64(265), np.int64(276), np.int64(341)] in-norm1.b:[np.int64(101), np.int64(381), np.int64(205)] out-proj.b:[np.int64(101), np.int64(282), np.int64(221)] out-norm2.w:[np.int64(163), np.int64(345), np.int64(86)] out-norm2.b:[np.int64(101), np.int64(253), np.int64(276)] out-mlp3.rownorm:[np.int64(101), np.int64(381), np.int64(221)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(336)]
8 in-norm1.w:[np.int64(276), np.int64(101), np.int64(336)] in-norm1.b:[np.int64(381), np.int64(101), np.int64(243)] out-proj.b:[np.int64(101), np.int64(381), np.int64(282)] out-norm2.w:[np.int64(272), np.int64(163), np.int64(345)] out-norm2.b:[np.int64(101), np.int64(8), np.int64(221)] out-mlp3.rownorm:[np.int64(101), np.int64(293), np.int64(243)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(0)]
9 in-norm1.w:[np.int64(101), np.int64(357), np.int64(336)] in-norm1.b:[np.int64(381), np.int64(101), np.int64(98)] out-proj.b:[np.int64(101), np.int64(381), np.int64(243)] out-norm2.w:[np.int64(362), np.int64(86), np.int64(345)] out-norm2.b:[np.int64(253), np.int64(172), np.int64(8)] out-mlp3.rownorm:[np.int64(101), np.int64(293), np.int64(2)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(336)]
10 in-norm1.w:[np.int64(357), np.int64(101), np.int64(336)] in-norm1.b:[np.int64(381), np.int64(243), np.int64(62)] out-proj.b:[np.int64(101), np.int64(381), np.int64(276)] out-norm2.w:[np.int64(255), np.int64(49), np.int64(86)] out-norm2.b:[np.int64(101), np.int64(381), np.int64(8)] out-mlp3.rownorm:[np.int64(101), np.int64(243), np.int64(221)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(2)]
11 in-norm1.w:[np.int64(357), np.int64(101), np.int64(8)] in-norm1.b:[np.int64(381), np.int64(101), np.int64(98)] out-proj.b:[np.int64(101), np.int64(381), np.int64(276)] out-norm2.w:[np.int64(362), np.int64(282), np.int64(345)] out-norm2.b:[np.int64(101), np.int64(205), np.int64(163)] out-mlp3.rownorm:[np.int64(101), np.int64(243), np.int64(276)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(16)]
12 in-norm1.w:[np.int64(101), np.int64(357), np.int64(8)] in-norm1.b:[np.int64(381), np.int64(101), np.int64(243)] out-proj.b:[np.int64(101), np.int64(381), np.int64(95)] out-norm2.w:[np.int64(323), np.int64(101), np.int64(276)] out-norm2.b:[np.int64(101), np.int64(144), np.int64(2)] out-mlp3.rownorm:[np.int64(101), np.int64(276), np.int64(253)] out-mlp3.b:[np.int64(101), np.int64(381), np.int64(339)]
13 in-norm1.w:[np.int64(101), np.int64(8), np.int64(357)] in-norm1.b:[np.int64(381), np.int64(101), np.int64(276)] out-proj.b:[np.int64(101), np.int64(276), np.int64(334)] out-norm2.w:[np.int64(362), np.int64(255), np.int64(276)] out-norm2.b:[np.int64(101), np.int64(381), np.int64(2)] out-mlp3.rownorm:[np.int64(101), np.int64(381), np.int64(276)] out-mlp3.b:[np.int64(101), np.int64(334), np.int64(381)]
14 in-norm1.w:[np.int64(101), np.int64(276), np.int64(357)] in-norm1.b:[np.int64(381), np.int64(101), np.int64(243)] out-proj.b:[np.int64(378), np.int64(74), np.int64(740)] out-norm2.w:[np.int64(541), np.int64(151), np.int64(387)] out-norm2.b:[np.int64(378), np.int64(639), np.int64(641)] out-mlp3.rownorm:[np.int64(378), np.int64(732), np.int64(394)] out-mlp3.b:[np.int64(378), np.int64(732), np.int64(42)] out-skipproj.b:[np.int64(378), np.int64(732), np.int64(42)]
15 in-norm1.w:[np.int64(755), np.int64(641), np.int64(628)] in-norm1.b:[np.int64(378), np.int64(510), np.int64(755)] out-proj.b:[np.int64(378), np.int64(665), np.int64(353)] out-norm2.w:[np.int64(26), np.int64(665), np.int64(96)] out-norm2.b:[np.int64(378), np.int64(639), np.int64(734)] out-mlp3.rownorm:[np.int64(378), np.int64(387), np.int64(644)] out-mlp3.b:[np.int64(378), np.int64(732), np.int64(74)]
final norm [378  74 641 394  42] [378 732 394 522 373]
```

</details>

### Turn 6 · model

The residual-stream outlier channels (93 and 170 in stage 2, 101 and 381 in stage 3, 378 in stage 4) are consistent across blocks, so there's no residual permutation. Next I'll inspect the patch-embedding conv: per-colour-channel and per-time-slice energy, spatial smoothness, transpose and flip symmetry, and bias statistics.

```python
import numpy as np
w=W['conv_proj.weight']; b=W['conv_proj.bias']
print('per in-channel std',w.std((0,2,3,4)))
print('per t std',w.std((0,1,3,4)))
print('channel corr', np.corrcoef(w[:,0].ravel(),w[:,1].ravel())[0,1], np.corrcoef(w[:,1].ravel(),w[:,2].ravel())[0,1])
print('per filter norm', np.linalg.norm(w.reshape(96,-1),axis=1).round(2))
print('bias', b.round(2))
# spatial smoothness
def sm(x,ax):
    a=np.take(x,range(x.shape[ax]-1),axis=ax);c=np.take(x,range(1,x.shape[ax]),axis=ax)
    return np.corrcoef(a.ravel(),c.ravel())[0,1]
print('smooth h',sm(w,3),'w',sm(w,4),'t',sm(w,2))
print('transpose sym', np.corrcoef(w.ravel(), w.transpose(0,1,2,4,3).ravel())[0,1])
print('flip t', np.corrcoef(w.ravel(), w[:,:,::-1].ravel())[0,1])
print('filter sum', w.sum((1,2,3,4)).round(2))
ct=W['pos_encoding.class_token']; print('cls',ct.round(2))
```

<details><summary>Sandbox output of code run 6 (2,556 characters)</summary>

```
per in-channel std [0.05237698 0.05924183 0.05115247]
per t std [0.02833125 0.04545401 0.07770281]
channel corr 0.5490671715932343 0.662126428656854
per filter norm [1.04 1.14 0.81 1.17 1.29 1.18 1.16 0.44 1.36 1.31 0.76 1.25 1.01 1.04
 1.27 1.18 1.22 1.3  1.05 0.87 0.56 1.25 1.02 0.76 1.11 1.25 1.07 1.3
 1.05 1.11 1.14 0.78 1.04 1.18 1.2  0.81 1.31 1.02 1.11 1.29 1.29 0.84
 1.   1.11 1.33 1.29 1.35 1.32 1.42 1.03 0.92 1.13 1.11 1.25 1.33 1.35
 1.32 0.49 1.32 1.21 1.22 1.25 1.4  1.48 0.77 1.13 0.67 0.93 1.19 1.13
 1.24 1.07 0.94 1.38 1.33 1.05 1.19 0.84 1.25 1.26 1.34 1.21 0.98 1.27
 0.96 1.29 1.13 1.2  0.82 1.29 1.41 0.87 1.28 1.25 1.17 1.17]
bias [-0.02  0.21 -2.28  0.45  0.51  0.45  1.03 -0.01 -1.11  0.08  1.11 -0.25
 -0.64 -0.9   0.56 -0.26 -0.24 -0.26  0.54 -0.02 -4.19  0.15 -1.59  0.89
  0.77  0.96 -1.08 -0.36 -0.27  0.52  0.33  2.78 -0.66 -0.23  0.76 -3.11
  0.9   0.18 -1.05 -0.36 -0.37 -1.35  2.08  1.33  0.49 -0.44  1.04  0.04
  0.54 -0.61  1.28 -0.71  0.07 -1.   -0.65  0.4  -0.09  4.21  0.32  0.88
 -0.05  0.14 -0.08  0.15 -0.13 -0.52  2.4  -1.32  0.59  0.22 -0.02 -0.31
 -1.28 -0.2   1.27 -1.73 -0.31  2.   -0.69 -0.16 -0.45 -0.22  0.75 -0.31
 -0.74  0.59 -0.74 -0.4   0.32  0.15 -0.65 -0.72 -0.32  0.26 -0.29  0.53]
smooth h 0.5010661607378611 w 0.547454934644833 t 0.5901035563411114
transpose sym 0.28925574292047845
flip t 0.5541880388623379
filter sum [ 0.39  0.49 -0.09  0.38  0.54  0.6   0.59 -7.83  0.08  0.48  1.17  0.23
  0.14  0.38  0.77  0.39 -0.14  0.76  0.63  0.57  0.84  0.56 -0.42  1.22
  1.21  1.06 -0.21  0.17  0.31  0.3   0.28  1.06  0.28  0.45  0.41 -0.06
  0.9   0.12 -0.21  0.12 -0.02 -1.34  1.07  1.66  0.57 -0.24  0.64  0.22
  0.79  0.33  1.19 -0.08  0.2   0.13  0.46  0.67  0.13  0.59  1.07  0.74
  0.45  0.28  0.45  0.46  0.43  0.11  1.03  0.14  0.41  0.24  0.61  0.56
 -0.19  0.19  0.57 -0.59 -0.03  1.7   0.29  0.47 -0.1   1.19  0.52  0.56
  0.59  0.9   0.24  0.08 -0.39  0.47  0.02  0.27  0.1   0.34 -0.08  0.88]
cls [ 0.19  0.05  0.05  0.23 -0.14  0.13 -0.01 -0.06  0.13 -0.05  0.05 -0.16
 -0.17  0.09 -0.11  0.1   0.16 -0.07 -0.13  0.06  0.1   0.17 -0.05 -0.15
 -0.11  0.15  0.2   0.01  0.32 -0.06 -0.18 -0.06 -0.05 -0.04 -0.06 -0.06
  0.02  0.18  0.03 -0.2   0.13  0.   -0.11 -0.26 -0.12  0.14 -0.14  0.22
  0.11  0.13  0.17 -0.1   0.08 -0.06  0.14 -0.14 -0.11 -0.05 -0.05 -0.04
 -0.05  0.24 -0.13  0.12  0.02 -0.21 -0.04  0.14 -0.02 -0.26 -0.19 -0.08
 -0.06 -0.2   0.27  0.04 -0.09 -0.09  0.22  0.12  0.09 -0.03 -0.11 -0.13
  0.14  0.01 -0.09  0.19 -0.11  0.1   0.15  0.04  0.14  0.11  0.05  0.16]
```

</details>

### Turn 7 · model

The patch-embedding conv has very uneven energy across its 3 temporal slices (std 0.028, 0.045, 0.078), so the last frame dominates. I'll look at the per-filter temporal energy distribution and check spatial structure within each time slice, to tell a natural pattern from a shifted or rolled kernel.

```python
import numpy as np
w=W['conv_proj.weight']
e=np.linalg.norm(w,axis=(1,3,4))  # 96x3
print('argmax t counts',np.bincount(e.argmax(1),minlength=3))
print(e[:40].round(2))
# spatial smoothness per t
for t in range(3):
    x=w[:,:,t]
    a=np.corrcoef(x[:,:,:-1].ravel(),x[:,:,1:].ravel())[0,1]
    c=np.corrcoef(x[:,:,:,:-1].ravel(),x[:,:,:,1:].ravel())[0,1]
    print(t,'smooth',a,c,'channel corr', np.corrcoef(x[:,0].ravel(),x[:,2].ravel())[0,1])
# correlation between time slices
for t1 in range(3):
    for t2 in range(t1+1,3):
        print(t1,t2,np.corrcoef(w[:,:,t1].ravel(),w[:,:,t2].ravel())[0,1])
```

<details><summary>Sandbox output of code run 7 (326 characters)</summary>

```
Traceback (most recent call last):
  File "<string>", line 5, in <module>
    e=np.linalg.norm(w,axis=(1,3,4))  # 96x3
  File "/usr/local/lib/python3.14/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.
```

</details>

### Turn 8 · model

`np.linalg.norm` doesn't accept three axes, so I'll compute the per-time-slice energy directly.

```python
import numpy as np
w=W['conv_proj.weight']
e=np.sqrt((w**2).sum((1,3,4)))  # 96x3
print('argmax t counts',np.bincount(e.argmax(1),minlength=3))
print(e[:40].round(2))
for t in range(3):
    x=w[:,:,t]
    a=np.corrcoef(x[:,:,:-1].ravel(),x[:,:,1:].ravel())[0,1]
    c=np.corrcoef(x[:,:,:,:-1].ravel(),x[:,:,:,1:].ravel())[0,1]
    print(t,'smooth',a,c,'channel corr', np.corrcoef(x[:,0].ravel(),x[:,2].ravel())[0,1])
for t1 in range(3):
    for t2 in range(t1+1,3):
        print(t1,t2,np.corrcoef(w[:,:,t1].ravel(),w[:,:,t2].ravel())[0,1])
```

<details><summary>Sandbox output of code run 8 (1,049 characters)</summary>

```
argmax t counts [ 0  2 94]
[[0.31 0.53 0.84]
 [0.27 0.56 0.96]
 [0.23 0.35 0.7 ]
 [0.39 0.53 0.97]
 [0.3  0.57 1.12]
 [0.33 0.52 1.  ]
 [0.33 0.65 0.9 ]
 [0.19 0.2  0.34]
 [0.41 0.62 1.13]
 [0.41 0.52 1.12]
 [0.22 0.44 0.58]
 [0.35 0.61 1.04]
 [0.27 0.43 0.88]
 [0.3  0.62 0.78]
 [0.33 0.62 1.06]
 [0.37 0.58 0.96]
 [0.33 0.53 1.04]
 [0.42 0.64 1.05]
 [0.34 0.52 0.85]
 [0.32 0.65 0.49]
 [0.22 0.27 0.44]
 [0.37 0.54 1.07]
 [0.31 0.45 0.86]
 [0.3  0.31 0.63]
 [0.3  0.52 0.94]
 [0.35 0.57 1.06]
 [0.31 0.59 0.84]
 [0.35 0.57 1.12]
 [0.33 0.53 0.85]
 [0.27 0.56 0.92]
 [0.28 0.44 1.02]
 [0.27 0.42 0.6 ]
 [0.37 0.52 0.82]
 [0.31 0.53 1.  ]
 [0.35 0.59 0.98]
 [0.26 0.36 0.69]
 [0.4  0.59 1.11]
 [0.32 0.48 0.84]
 [0.31 0.48 0.95]
 [0.37 0.64 1.06]]
0 smooth 0.4894556328190119 0.4675754716217669 channel corr 0.5425097028777736
1 smooth 0.4682153545122762 0.5734799408113744 channel corr 0.533247490301842
2 smooth 0.513539981952746 0.5490427302318492 channel corr 0.39493968885284486
0 1 0.6544551772490904
0 2 0.652123119661
1 2 0.5670539831376848
```

</details>

### Turn 9 · model

The temporal ramp is the same in almost every filter (about 0.3 : 0.55 : 1.0), so it's either a consistent learned bias toward the latest frame or a global edit; I'll come back to it. Next I'll tabulate the pooling LayerNorm parameters and pool-conv channel norms across blocks to look for an outlier.

```python
import numpy as np
for p in 'qkv':
    print('pool',p)
    for b in range(16):
        g=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'];be=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias']
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,-1)
        kn=np.linalg.norm(k,axis=1)
        print(f"{b:2d} g mean {g.mean():.3f} std {g.std():.3f} neg {np.mean(g<0):.2f} | b std {be.std():.3f} | knorm mean {kn.mean():.3f} cv {kn.std()/kn.mean():.3f} | corr(|g|,kn) {np.corrcoef(np.abs(g),kn)[0,1]:.2f} corr(g,b) {np.corrcoef(g,be)[0,1]:.2f}")
```

<details><summary>Sandbox output of code run 9 (5,456 characters)</summary>

```
pool q
 0 g mean 1.069 std 0.480 neg 0.02 | b std 0.274 | knorm mean 0.390 cv 0.168 | corr(|g|,kn) -0.58 corr(g,b) -0.20
 1 g mean 0.384 std 0.238 neg 0.09 | b std 0.194 | knorm mean 0.386 cv 0.164 | corr(|g|,kn) -0.33 corr(g,b) 0.07
 2 g mean 0.799 std 0.376 neg 0.00 | b std 0.202 | knorm mean 0.370 cv 0.188 | corr(|g|,kn) -0.25 corr(g,b) -0.08
 3 g mean 0.297 std 0.173 neg 0.01 | b std 0.158 | knorm mean 0.383 cv 0.232 | corr(|g|,kn) -0.26 corr(g,b) -0.16
 4 g mean 0.438 std 0.206 neg 0.00 | b std 0.168 | knorm mean 0.362 cv 0.189 | corr(|g|,kn) -0.15 corr(g,b) -0.09
 5 g mean 0.409 std 0.188 neg 0.03 | b std 0.160 | knorm mean 0.346 cv 0.209 | corr(|g|,kn) -0.06 corr(g,b) 0.37
 6 g mean 0.460 std 0.230 neg 0.00 | b std 0.100 | knorm mean 0.353 cv 0.198 | corr(|g|,kn) -0.08 corr(g,b) 0.06
 7 g mean 0.500 std 0.254 neg 0.00 | b std 0.124 | knorm mean 0.346 cv 0.186 | corr(|g|,kn) -0.09 corr(g,b) 0.32
 8 g mean 0.454 std 0.219 neg 0.02 | b std 0.119 | knorm mean 0.332 cv 0.196 | corr(|g|,kn) -0.05 corr(g,b) -0.09
 9 g mean 0.418 std 0.205 neg 0.00 | b std 0.094 | knorm mean 0.326 cv 0.186 | corr(|g|,kn) -0.24 corr(g,b) -0.02
10 g mean 0.439 std 0.240 neg 0.00 | b std 0.099 | knorm mean 0.325 cv 0.222 | corr(|g|,kn) -0.33 corr(g,b) 0.23
11 g mean 0.568 std 0.254 neg 0.01 | b std 0.102 | knorm mean 0.328 cv 0.350 | corr(|g|,kn) -0.38 corr(g,b) -0.13
12 g mean 0.627 std 0.267 neg 0.00 | b std 0.057 | knorm mean 0.347 cv 0.441 | corr(|g|,kn) -0.20 corr(g,b) -0.32
13 g mean 0.647 std 0.222 neg 0.00 | b std 0.084 | knorm mean 0.351 cv 0.439 | corr(|g|,kn) -0.49 corr(g,b) -0.17
14 g mean 0.391 std 0.192 neg 0.01 | b std 0.156 | knorm mean 0.299 cv 0.980 | corr(|g|,kn) -0.59 corr(g,b) -0.07
15 g mean 0.850 std 0.222 neg 0.00 | b std 0.377 | knorm mean 0.000 cv 0.090 | corr(|g|,kn) 0.04 corr(g,b) 0.09
pool k
 0 g mean 1.295 std 1.006 neg 0.03 | b std 0.415 | knorm mean 0.386 cv 0.222 | corr(|g|,kn) 0.14 corr(g,b) 0.18
 1 g mean 2.117 std 1.275 neg 0.02 | b std 1.989 | knorm mean 0.363 cv 0.233 | corr(|g|,kn) 0.04 corr(g,b) 0.15
 2 g mean 1.238 std 0.973 neg 0.08 | b std 0.461 | knorm mean 0.393 cv 0.223 | corr(|g|,kn) -0.08 corr(g,b) 0.07
 3 g mean 3.495 std 1.371 neg 0.00 | b std 2.642 | knorm mean 0.348 cv 0.218 | corr(|g|,kn) -0.12 corr(g,b) -0.03
 4 g mean 2.968 std 1.339 neg 0.02 | b std 1.028 | knorm mean 0.353 cv 0.256 | corr(|g|,kn) 0.11 corr(g,b) 0.04
 5 g mean 2.775 std 1.154 neg 0.00 | b std 0.793 | knorm mean 0.328 cv 0.320 | corr(|g|,kn) 0.26 corr(g,b) 0.05
 6 g mean 2.889 std 1.310 neg 0.02 | b std 0.856 | knorm mean 0.355 cv 0.254 | corr(|g|,kn) 0.19 corr(g,b) -0.00
 7 g mean 2.571 std 1.093 neg 0.00 | b std 0.462 | knorm mean 0.353 cv 0.245 | corr(|g|,kn) 0.11 corr(g,b) 0.16
 8 g mean 2.762 std 1.090 neg 0.00 | b std 0.526 | knorm mean 0.348 cv 0.243 | corr(|g|,kn) 0.36 corr(g,b) -0.04
 9 g mean 2.227 std 1.045 neg 0.00 | b std 0.347 | knorm mean 0.319 cv 0.275 | corr(|g|,kn) 0.46 corr(g,b) 0.02
10 g mean 2.200 std 0.952 neg 0.01 | b std 0.331 | knorm mean 0.353 cv 0.214 | corr(|g|,kn) 0.45 corr(g,b) 0.16
11 g mean 1.543 std 0.820 neg 0.00 | b std 0.346 | knorm mean 0.321 cv 0.267 | corr(|g|,kn) 0.51 corr(g,b) 0.07
12 g mean 1.227 std 0.439 neg 0.00 | b std 0.331 | knorm mean 0.351 cv 0.278 | corr(|g|,kn) -0.02 corr(g,b) 0.00
13 g mean 1.429 std 0.450 neg 0.00 | b std 0.658 | knorm mean 0.356 cv 0.346 | corr(|g|,kn) -0.19 corr(g,b) 0.25
14 g mean 2.131 std 1.203 neg 0.01 | b std 0.409 | knorm mean 0.310 cv 0.322 | corr(|g|,kn) 0.01 corr(g,b) -0.07
15 g mean 0.848 std 0.167 neg 0.00 | b std 0.376 | knorm mean 0.360 cv 0.268 | corr(|g|,kn) -0.19 corr(g,b) -0.18
pool v
 0 g mean 0.965 std 0.470 neg 0.03 | b std 0.213 | knorm mean 0.429 cv 0.203 | corr(|g|,kn) -0.50 corr(g,b) 0.14
 1 g mean 0.413 std 0.357 neg 0.12 | b std 0.160 | knorm mean 0.408 cv 0.265 | corr(|g|,kn) -0.41 corr(g,b) -0.02
 2 g mean 0.523 std 0.363 neg 0.05 | b std 0.157 | knorm mean 0.368 cv 0.225 | corr(|g|,kn) -0.03 corr(g,b) -0.05
 3 g mean 0.969 std 0.348 neg 0.00 | b std 0.150 | knorm mean 0.370 cv 0.189 | corr(|g|,kn) -0.68 corr(g,b) -0.07
 4 g mean 0.645 std 0.284 neg 0.01 | b std 0.143 | knorm mean 0.370 cv 0.265 | corr(|g|,kn) -0.35 corr(g,b) -0.16
 5 g mean 0.941 std 0.333 neg 0.01 | b std 0.140 | knorm mean 0.364 cv 0.177 | corr(|g|,kn) -0.47 corr(g,b) 0.08
 6 g mean 0.830 std 0.318 neg 0.01 | b std 0.110 | knorm mean 0.379 cv 0.228 | corr(|g|,kn) -0.43 corr(g,b) 0.05
 7 g mean 1.027 std 0.377 neg 0.00 | b std 0.101 | knorm mean 0.368 cv 0.242 | corr(|g|,kn) -0.52 corr(g,b) 0.02
 8 g mean 1.156 std 0.296 neg 0.00 | b std 0.103 | knorm mean 0.367 cv 0.262 | corr(|g|,kn) -0.63 corr(g,b) -0.16
 9 g mean 1.277 std 0.360 neg 0.00 | b std 0.112 | knorm mean 0.358 cv 0.296 | corr(|g|,kn) -0.55 corr(g,b) 0.01
10 g mean 1.390 std 0.294 neg 0.00 | b std 0.119 | knorm mean 0.383 cv 0.219 | corr(|g|,kn) -0.48 corr(g,b) -0.42
11 g mean 1.330 std 0.320 neg 0.00 | b std 0.084 | knorm mean 0.372 cv 0.274 | corr(|g|,kn) -0.65 corr(g,b) 0.06
12 g mean 2.011 std 0.346 neg 0.00 | b std 0.139 | knorm mean 0.375 cv 0.237 | corr(|g|,kn) -0.42 corr(g,b) 0.60
13 g mean 2.181 std 0.394 neg 0.00 | b std 0.120 | knorm mean 0.383 cv 0.208 | corr(|g|,kn) -0.44 corr(g,b) 0.58
14 g mean 2.024 std 0.401 neg 0.00 | b std 0.070 | knorm mean 0.360 cv 0.238 | corr(|g|,kn) -0.79 corr(g,b) -0.02
15 g mean 1.313 std 0.296 neg 0.01 | b std 0.029 | knorm mean 0.398 cv 0.196 | corr(|g|,kn) -0.80 corr(g,b) -0.45
```

</details>

### Turn 10 · model

Block 2's `pool_v` breaks a consistent pattern. In every other block the LayerNorm gain magnitude is clearly anti-correlated with the pool-kernel channel norm (−0.35 to −0.8), but in block 2 it is −0.03. I'll check whether kernel, LayerNorm and qkv per-channel properties line up channel-for-channel in each block.

```python
import numpy as np
for p,i in zip('qkv',range(3)):
    print('pool',p)
    for b in range(16):
        w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
        D=w.shape[0]//3;nh=D//96
        ws=w[i*D:(i+1)*D].reshape(nh,96,-1); bs=bb[i*D:(i+1)*D].reshape(nh,96)
        rn=np.sqrt((ws**2).sum((0,2)))
        bn=np.sqrt((bs**2).sum(0))
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27)
        kn=np.linalg.norm(k,axis=1); kc=k[:,13]; ks=k.sum(1)
        g=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight']
        c=lambda a,b_: np.corrcoef(a,b_)[0,1]
        print(f"{b:2d} kn~rn {c(kn,rn):.2f} kn~bn {c(kn,bn):.2f} |ks|~bn {c(np.abs(ks),bn):.2f} g~rn {c(np.abs(g),rn):.2f} g~kn {c(np.abs(g),kn):.2f}  g*kn~ {c(np.abs(g)*kn, rn):.2f}")
```

<details><summary>Sandbox output of code run 10 (3,489 characters)</summary>

```
pool q
 0 kn~rn 0.77 kn~bn -0.04 |ks|~bn 0.42 g~rn -0.28 g~kn -0.58  g*kn~ -0.09
 1 kn~rn 0.39 kn~bn 0.23 |ks|~bn 0.03 g~rn -0.11 g~kn -0.33  g*kn~ -0.04
 2 kn~rn 0.48 kn~bn 0.29 |ks|~bn 0.24 g~rn -0.02 g~kn -0.25  g*kn~ 0.12
 3 kn~rn 0.36 kn~bn 0.10 |ks|~bn 0.38 g~rn -0.42 g~kn -0.26  g*kn~ -0.36
 4 kn~rn 0.46 kn~bn -0.05 |ks|~bn 0.41 g~rn -0.19 g~kn -0.15  g*kn~ -0.01
 5 kn~rn 0.75 kn~bn -0.04 |ks|~bn 0.59 g~rn -0.16 g~kn -0.06  g*kn~ 0.11
 6 kn~rn 0.12 kn~bn 0.44 |ks|~bn 0.68 g~rn -0.07 g~kn -0.08  g*kn~ -0.01
 7 kn~rn 0.69 kn~bn 0.30 |ks|~bn 0.77 g~rn 0.09 g~kn -0.09  g*kn~ 0.20
 8 kn~rn 0.57 kn~bn 0.36 |ks|~bn 0.52 g~rn 0.21 g~kn -0.05  g*kn~ 0.33
 9 kn~rn 0.23 kn~bn 0.35 |ks|~bn 0.67 g~rn -0.01 g~kn -0.24  g*kn~ 0.02
10 kn~rn 0.13 kn~bn 0.63 |ks|~bn 0.76 g~rn 0.08 g~kn -0.33  g*kn~ 0.15
11 kn~rn 0.23 kn~bn 0.68 |ks|~bn 0.77 g~rn 0.16 g~kn -0.38  g*kn~ 0.25
12 kn~rn 0.40 kn~bn 0.68 |ks|~bn 0.79 g~rn 0.05 g~kn -0.20  g*kn~ 0.31
13 kn~rn 0.31 kn~bn 0.48 |ks|~bn 0.44 g~rn -0.38 g~kn -0.49  g*kn~ -0.20
14 kn~rn -0.41 kn~bn 0.01 |ks|~bn 0.06 g~rn -0.08 g~kn -0.59  g*kn~ -0.47
15 kn~rn -0.12 kn~bn -0.04 |ks|~bn 0.12 g~rn -0.34 g~kn 0.04  g*kn~ -0.34
pool k
 0 kn~rn 0.45 kn~bn -0.18 |ks|~bn 0.12 g~rn -0.17 g~kn 0.14  g*kn~ -0.08
 1 kn~rn 0.64 kn~bn 0.16 |ks|~bn 0.29 g~rn -0.04 g~kn 0.04  g*kn~ 0.21
 2 kn~rn 0.01 kn~bn -0.13 |ks|~bn 0.07 g~rn 0.22 g~kn -0.08  g*kn~ 0.16
 3 kn~rn 0.50 kn~bn 0.29 |ks|~bn 0.43 g~rn -0.18 g~kn -0.12  g*kn~ 0.07
 4 kn~rn 0.10 kn~bn 0.13 |ks|~bn 0.34 g~rn 0.38 g~kn 0.11  g*kn~ 0.27
 5 kn~rn 0.63 kn~bn 0.17 |ks|~bn 0.05 g~rn 0.37 g~kn 0.26  g*kn~ 0.59
 6 kn~rn 0.70 kn~bn -0.04 |ks|~bn -0.10 g~rn 0.14 g~kn 0.19  g*kn~ 0.37
 7 kn~rn 0.57 kn~bn -0.00 |ks|~bn -0.20 g~rn 0.10 g~kn 0.11  g*kn~ 0.35
 8 kn~rn 0.51 kn~bn 0.15 |ks|~bn 0.03 g~rn 0.12 g~kn 0.36  g*kn~ 0.28
 9 kn~rn 0.65 kn~bn 0.26 |ks|~bn 0.02 g~rn 0.45 g~kn 0.46  g*kn~ 0.52
10 kn~rn 0.63 kn~bn -0.01 |ks|~bn -0.24 g~rn 0.32 g~kn 0.45  g*kn~ 0.46
11 kn~rn 0.71 kn~bn 0.26 |ks|~bn -0.26 g~rn 0.41 g~kn 0.51  g*kn~ 0.54
12 kn~rn 0.84 kn~bn 0.15 |ks|~bn -0.11 g~rn -0.00 g~kn -0.02  g*kn~ 0.44
13 kn~rn 0.85 kn~bn 0.19 |ks|~bn 0.23 g~rn -0.23 g~kn -0.19  g*kn~ 0.46
14 kn~rn 0.78 kn~bn 0.19 |ks|~bn 0.10 g~rn -0.16 g~kn 0.01  g*kn~ 0.22
15 kn~rn 0.36 kn~bn 0.23 |ks|~bn 0.26 g~rn -0.64 g~kn -0.19  g*kn~ -0.06
pool v
 0 kn~rn 0.72 kn~bn 0.34 |ks|~bn 0.52 g~rn -0.55 g~kn -0.50  g*kn~ -0.32
 1 kn~rn 0.80 kn~bn 0.15 |ks|~bn 0.21 g~rn -0.55 g~kn -0.41  g*kn~ -0.42
 2 kn~rn 0.27 kn~bn 0.31 |ks|~bn 0.40 g~rn 0.02 g~kn -0.03  g*kn~ -0.05
 3 kn~rn 0.75 kn~bn 0.52 |ks|~bn 0.63 g~rn -0.61 g~kn -0.68  g*kn~ -0.41
 4 kn~rn 0.40 kn~bn 0.54 |ks|~bn 0.49 g~rn -0.53 g~kn -0.35  g*kn~ -0.46
 5 kn~rn 0.35 kn~bn 0.70 |ks|~bn 0.70 g~rn -0.37 g~kn -0.47  g*kn~ -0.26
 6 kn~rn 0.21 kn~bn 0.69 |ks|~bn 0.72 g~rn -0.46 g~kn -0.43  g*kn~ -0.44
 7 kn~rn -0.01 kn~bn 0.71 |ks|~bn 0.80 g~rn -0.33 g~kn -0.52  g*kn~ -0.27
 8 kn~rn 0.55 kn~bn 0.69 |ks|~bn 0.66 g~rn -0.48 g~kn -0.63  g*kn~ -0.19
 9 kn~rn 0.47 kn~bn 0.87 |ks|~bn 0.86 g~rn -0.23 g~kn -0.55  g*kn~ 0.09
10 kn~rn 0.69 kn~bn 0.75 |ks|~bn 0.89 g~rn -0.11 g~kn -0.48  g*kn~ 0.31
11 kn~rn 0.81 kn~bn 0.76 |ks|~bn 0.82 g~rn -0.51 g~kn -0.65  g*kn~ -0.13
12 kn~rn 0.79 kn~bn 0.79 |ks|~bn 0.92 g~rn -0.17 g~kn -0.42  g*kn~ 0.37
13 kn~rn 0.83 kn~bn 0.79 |ks|~bn 0.88 g~rn -0.39 g~kn -0.44  g*kn~ 0.14
14 kn~rn 0.79 kn~bn 0.85 |ks|~bn 0.94 g~rn -0.88 g~kn -0.79  g*kn~ -0.58
15 kn~rn 0.85 kn~bn 0.36 |ks|~bn 0.66 g~rn -0.74 g~kn -0.80  g*kn~ -0.69
```

</details>

### Turn 11 · model

Block 2 stands out in two places. Its `pool_v` LayerNorm gain is decoupled from both the kernel and the qkv rows, and its `pool_k` kernel norms don't track the k rows (0.01, versus 0.45–0.85 elsewhere). I'll cross-test every kernel and LayerNorm in block 2 against the q, k and v rows to see whether the parameters were swapped between pools.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in [1,2,3,4]:
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3;nh=D//96
    rn={};bn={}
    for i,n in enumerate('qkv'):
        rn[n]=np.sqrt((w[i*D:(i+1)*D].reshape(nh,96,-1)**2).sum((0,2)))
        bn[n]=np.sqrt((bb[i*D:(i+1)*D].reshape(nh,96)**2).sum(0))
    print('block',b)
    for p in 'qkv':
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27); kn=np.linalg.norm(k,axis=1); ks=np.abs(k.sum(1))
        g=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'])
        print(' kernel',p,' kn~rn', [round(c(kn,rn[n]),2) for n in 'qkv'],' kn~bn',[round(c(kn,bn[n]),2) for n in 'qkv'],
              ' | gamma',p,' g~rn',[round(c(g,rn[n]),2) for n in 'qkv'], ' g~kn(each kernel)',[round(c(g,np.linalg.norm(W[f'blocks.{b}.attn.pool_{n}.pool.weight'].reshape(96,27),axis=1)),2) for n in 'qkv'])
```

<details><summary>Sandbox output of code run 11 (3,453 characters)</summary>

```
block 1
 kernel q  kn~rn [np.float64(0.39), np.float64(-0.06), np.float64(0.26)]  kn~bn [np.float64(0.23), np.float64(-0.16), np.float64(0.01)]  | gamma q  g~rn [np.float64(-0.11), np.float64(-0.24), np.float64(-0.41)]  g~kn(each kernel) [np.float64(-0.33), np.float64(-0.14), np.float64(-0.38)]
 kernel k  kn~rn [np.float64(-0.22), np.float64(0.64), np.float64(-0.13)]  kn~bn [np.float64(-0.04), np.float64(0.16), np.float64(-0.02)]  | gamma k  g~rn [np.float64(-0.11), np.float64(-0.04), np.float64(-0.21)]  g~kn(each kernel) [np.float64(-0.21), np.float64(0.04), np.float64(-0.19)]
 kernel v  kn~rn [np.float64(0.16), np.float64(0.08), np.float64(0.8)]  kn~bn [np.float64(0.15), np.float64(-0.0), np.float64(0.15)]  | gamma v  g~rn [np.float64(-0.51), np.float64(0.17), np.float64(-0.55)]  g~kn(each kernel) [np.float64(-0.38), np.float64(0.31), np.float64(-0.41)]
block 2
 kernel q  kn~rn [np.float64(0.48), np.float64(0.23), np.float64(0.06)]  kn~bn [np.float64(0.29), np.float64(0.01), np.float64(0.06)]  | gamma q  g~rn [np.float64(-0.02), np.float64(-0.37), np.float64(-0.05)]  g~kn(each kernel) [np.float64(-0.25), np.float64(-0.02), np.float64(0.08)]
 kernel k  kn~rn [np.float64(-0.24), np.float64(0.01), np.float64(0.04)]  kn~bn [np.float64(-0.11), np.float64(-0.13), np.float64(-0.22)]  | gamma k  g~rn [np.float64(-0.12), np.float64(0.22), np.float64(-0.13)]  g~kn(each kernel) [np.float64(-0.09), np.float64(-0.08), np.float64(0.06)]
 kernel v  kn~rn [np.float64(-0.19), np.float64(-0.14), np.float64(0.27)]  kn~bn [np.float64(0.0), np.float64(0.14), np.float64(0.31)]  | gamma v  g~rn [np.float64(-0.05), np.float64(0.38), np.float64(0.02)]  g~kn(each kernel) [np.float64(0.21), np.float64(0.08), np.float64(-0.03)]
block 3
 kernel q  kn~rn [np.float64(0.36), np.float64(-0.11), np.float64(-0.1)]  kn~bn [np.float64(0.1), np.float64(-0.04), np.float64(-0.03)]  | gamma q  g~rn [np.float64(-0.42), np.float64(-0.05), np.float64(0.49)]  g~kn(each kernel) [np.float64(-0.26), np.float64(0.26), np.float64(0.61)]
 kernel k  kn~rn [np.float64(-0.17), np.float64(0.5), np.float64(0.15)]  kn~bn [np.float64(-0.18), np.float64(0.29), np.float64(-0.03)]  | gamma k  g~rn [np.float64(-0.14), np.float64(-0.18), np.float64(0.16)]  g~kn(each kernel) [np.float64(-0.03), np.float64(-0.12), np.float64(0.12)]
 kernel v  kn~rn [np.float64(-0.23), np.float64(0.1), np.float64(0.75)]  kn~bn [np.float64(-0.01), np.float64(0.29), np.float64(0.52)]  | gamma v  g~rn [np.float64(0.18), np.float64(0.22), np.float64(-0.61)]  g~kn(each kernel) [np.float64(0.0), np.float64(-0.03), np.float64(-0.68)]
block 4
 kernel q  kn~rn [np.float64(0.46), np.float64(0.05), np.float64(-0.15)]  kn~bn [np.float64(-0.05), np.float64(0.02), np.float64(0.05)]  | gamma q  g~rn [np.float64(-0.19), np.float64(-0.51), np.float64(0.06)]  g~kn(each kernel) [np.float64(-0.15), np.float64(-0.32), np.float64(-0.05)]
 kernel k  kn~rn [np.float64(0.04), np.float64(0.1), np.float64(-0.09)]  kn~bn [np.float64(-0.06), np.float64(0.13), np.float64(0.12)]  | gamma k  g~rn [np.float64(0.27), np.float64(0.38), np.float64(0.04)]  g~kn(each kernel) [np.float64(0.15), np.float64(0.11), np.float64(0.04)]
 kernel v  kn~rn [np.float64(-0.06), np.float64(-0.12), np.float64(0.4)]  kn~bn [np.float64(0.18), np.float64(0.23), np.float64(0.54)]  | gamma v  g~rn [np.float64(0.22), np.float64(0.37), np.float64(-0.53)]  g~kn(each kernel) [np.float64(0.18), np.float64(0.24), np.float64(-0.35)]
```

</details>

### Turn 12 · model

The cross-pool test is inconclusive; block 2's channel relationships are weak overall, consistent with its unusual MLP. Since EF depends on cardiac motion, I'll focus on the temporal parameters. I'll look at the `rel_pos_t` row-norm profiles and front/back asymmetry, plus forward-versus-reverse temporal energy in every pool kernel.

```python
import numpy as np
for b in range(15):
    r=W[f'blocks.{b}.attn.rel_pos_t']
    n=np.linalg.norm(r,axis=1)
    a=r-r.mean(0)
    print(b, n.round(2), 'flipcorr %.2f'%np.corrcoef(a.ravel(),a[::-1].ravel())[0,1])
print()
for b in range(16):
    s=[]
    for p in 'qkv':
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
        e=np.sqrt((k**2).sum((0,2,3)))
        s.append(f"{p}:{e.round(2)}")
    print(b,' '.join(s))
```

<details><summary>Sandbox output of code run 12 (2,361 characters)</summary>

```
0 [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43
 0.45] flipcorr -0.10
1 [1.03 0.76 0.8  0.96 0.93 1.09 0.75 1.48 0.64 0.99 1.01 0.91 0.83 0.95
 1.2 ] flipcorr 0.49
2 [0.81 0.72 0.71 0.6  0.6  0.65 0.67 1.25 0.71 0.69 0.58 0.61 0.65 0.78
 0.71] flipcorr 0.41
3 [0.79 0.78 0.92 1.07 1.   1.23 1.32 2.37 1.11 1.2  0.99 0.97 0.92 0.88
 0.82] flipcorr 0.38
4 [0.86 0.97 0.88 0.98 0.93 1.2  1.32 2.01 1.19 1.21 0.96 1.13 0.96 0.96
 0.73] flipcorr 0.44
5 [0.98 0.98 1.12 0.95 1.12 1.24 1.67 2.17 1.57 1.26 1.03 1.07 1.13 0.85
 0.73] flipcorr 0.13
6 [0.77 0.86 0.87 0.85 0.88 1.05 1.61 1.69 1.55 0.99 0.79 0.81 0.83 0.78
 0.7 ] flipcorr 0.03
7 [1.12 1.32 1.34 1.32 1.15 1.2  1.45 1.7  1.56 1.18 1.2  1.35 1.32 1.41
 1.21] flipcorr 0.29
8 [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97
 0.89] flipcorr 0.12
9 [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07
 1.09] flipcorr 0.15
10 [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99
 0.96] flipcorr 0.11
11 [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94
 0.59] flipcorr 0.29
12 [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87
 1.05] flipcorr 0.26
13 [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83
 0.97] flipcorr 0.30
14 [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98
 0.88] flipcorr 0.34

0 q:[1.36 3.43 1.17] k:[3.3  1.51 1.35] v:[3.67 1.68 1.47]
1 q:[1.53 3.14 1.58] k:[1.8  2.61 1.83] v:[1.75 3.3  1.78]
2 q:[1.33 3.06 1.57] k:[1.94 2.79 2.  ] v:[1.5  3.05 1.45]
3 q:[1.28 3.4  1.29] k:[1.13 3.07 1.21] v:[1.   3.39 1.07]
4 q:[1.03 3.3  1.04] k:[1.28 3.13 1.17] v:[1.08 3.44 1.02]
5 q:[0.92 3.2  0.97] k:[1.12 2.98 1.13] v:[1.08 3.32 0.99]
6 q:[1.06 3.21 1.01] k:[1.4  3.   1.39] v:[1.23 3.4  1.2 ]
7 q:[0.96 3.16 0.98] k:[1.17 3.16 1.16] v:[1.1  3.36 1.11]
8 q:[1.   3.   0.99] k:[1.21 3.08 1.17] v:[1.09 3.38 1.1 ]
9 q:[1.11 2.86 1.08] k:[1.21 2.79 1.12] v:[1.18 3.3  1.03]
10 q:[1.19 2.81 1.17] k:[1.94 2.67 1.27] v:[1.91 3.11 1.2 ]
11 q:[1.42 2.78 1.37] k:[1.27 2.66 1.37] v:[1.35 3.2  1.48]
12 q:[1.74 2.81 1.7 ] k:[2.22 2.5  1.26] v:[2.18 2.85 1.16]
13 q:[1.9  2.73 1.75] k:[2.13 2.27 1.98] v:[2.04 2.52 2.04]
14 q:[1.5  3.57 1.36] k:[1.16 2.61 1.41] v:[1.19 3.11 1.43]
15 q:[0. 0. 0.] k:[2.07 2.16 2.1 ] v:[2.23 2.35 2.29]
```

</details>

### Turn 13 · model

Block 0's `pool_k` and `pool_v` kernels concentrate energy in the first temporal slice ([3.3, 1.5, 1.35]). Every other trained pool kernel is centre-dominant in time. I'll look at all axis marginals of these kernels against block 0's `pool_q` and block 1, and test a temporal roll versus an axis transposition.

```python
import numpy as np
def marg(k):
    e=k**2
    return [np.sqrt(e.sum(axis=tuple(j for j in range(4) if j!=ax))).round(2) for ax in (1,2,3)]
for b,p in [(0,'q'),(0,'k'),(0,'v'),(1,'k'),(1,'v'),(2,'k')]:
    k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
    print(b,p,'t,h,w marginals',marg(k))
    # full 3x3x3 energy map
    print((np.sqrt((k**2).sum(0))).round(2).reshape(3,9))
```

<details><summary>Sandbox output of code run 13 (1,752 characters)</summary>

```
0 q t,h,w marginals [array([1.36, 3.43, 1.17], dtype=float32), array([1.58, 2.95, 1.95], dtype=float32), array([1.59, 2.86, 2.07], dtype=float32)]
[[0.23 0.36 0.32 0.27 0.97 0.46 0.3  0.38 0.35]
 [0.63 1.02 0.71 1.06 1.85 1.46 0.76 1.26 0.98]
 [0.27 0.32 0.25 0.23 0.82 0.31 0.28 0.35 0.31]]
0 k t,h,w marginals [array([3.3 , 1.51, 1.35], dtype=float32), array([2.81, 2.09, 1.66], dtype=float32), array([2.87, 2.06, 1.6 ], dtype=float32)]
[[1.92 1.23 0.8  1.36 1.03 0.74 0.85 0.72 0.61]
 [0.79 0.61 0.49 0.46 0.36 0.36 0.55 0.37 0.36]
 [0.58 0.47 0.49 0.45 0.36 0.36 0.52 0.41 0.35]]
0 v t,h,w marginals [array([3.67, 1.68, 1.47], dtype=float32), array([3.32, 2.17, 1.64], dtype=float32), array([3.44, 2.  , 1.61], dtype=float32)]
[[2.26 1.39 0.9  1.56 0.92 0.72 0.96 0.64 0.67]
 [1.16 0.5  0.47 0.54 0.36 0.32 0.53 0.29 0.35]
 [1.02 0.37 0.43 0.39 0.33 0.33 0.49 0.31 0.31]]
1 k t,h,w marginals [array([1.8 , 2.61, 1.83], dtype=float32), array([1.94, 1.96, 2.4 ], dtype=float32), array([2.03, 1.97, 2.32], dtype=float32)]
[[0.56 0.53 0.59 0.52 0.55 0.64 0.6  0.63 0.75]
 [0.83 0.7  0.89 0.73 0.73 0.82 0.91 0.95 1.15]
 [0.58 0.48 0.51 0.57 0.59 0.64 0.67 0.61 0.77]]
1 v t,h,w marginals [array([1.75, 3.3 , 1.78], dtype=float32), array([2.26, 2.12, 2.75], dtype=float32), array([2.27, 2.18, 2.69], dtype=float32)]
[[0.58 0.51 0.57 0.52 0.55 0.62 0.6  0.61 0.67]
 [1.   0.89 1.17 0.88 0.87 1.08 1.19 1.18 1.51]
 [0.58 0.53 0.65 0.51 0.52 0.56 0.62 0.59 0.74]]
2 k t,h,w marginals [array([1.94, 2.79, 2.  ], dtype=float32), array([2.16, 2.1 , 2.54], dtype=float32), array([2.12, 2.12, 2.57], dtype=float32)]
[[0.59 0.59 0.69 0.56 0.6  0.65 0.67 0.66 0.8 ]
 [0.78 0.84 1.   0.81 0.85 0.93 0.94 0.95 1.2 ]
 [0.58 0.5  0.78 0.59 0.53 0.67 0.74 0.69 0.83]]
```

</details>

### Turn 14 · model

Block 0's `pool_k` and `pool_v` share the same corner-dominant energy map. A single injected bug would rarely hit two tensors identically, so this is most likely learned behaviour at full resolution. Next I'll check the value-to-output path: whether `project` input columns line up with the `pool_v` LayerNorm channels within each head.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    P=W[f'blocks.{b}.attn.project.0.weight']; D=P.shape[1]; nh=D//96
    cn=np.linalg.norm(P,axis=0).reshape(nh,96)
    g=np.abs(W[f'blocks.{b}.attn.pool_v.norm_act.0.weight'])
    be=W[f'blocks.{b}.attn.pool_v.norm_act.0.bias']
    per_head=[round(c(g,cn[h]),2) for h in range(nh)]
    # also correlation of column norm profiles between heads
    hh=[round(c(cn[0],cn[h]),2) for h in range(1,nh)]
    # g*colnorm  "effective" ; also check shift alignment
    shifts=[round(np.mean([c(g,np.roll(cn[h],s)) for h in range(nh)]),2) for s in (0,1,48)]
    print(b,'g~colnorm per head',per_head,' head-profile corr',hh, ' shifts',shifts)
```

<details><summary>Sandbox output of code run 14 (3,779 characters)</summary>

```
0 g~colnorm per head [np.float64(-0.09)]  head-profile corr []  shifts [np.float64(-0.09), np.float64(-0.01), np.float64(0.16)]
1 g~colnorm per head [np.float64(-0.16), np.float64(0.12)]  head-profile corr [np.float64(0.2)]  shifts [np.float64(-0.02), np.float64(-0.13), np.float64(-0.06)]
2 g~colnorm per head [np.float64(-0.12), np.float64(-0.01)]  head-profile corr [np.float64(-0.17)]  shifts [np.float64(-0.07), np.float64(-0.13), np.float64(-0.0)]
3 g~colnorm per head [np.float64(-0.47), np.float64(-0.52), np.float64(0.04), np.float64(0.07)]  head-profile corr [np.float64(0.5), np.float64(0.1), np.float64(0.18)]  shifts [np.float64(-0.22), np.float64(0.13), np.float64(0.03)]
4 g~colnorm per head [np.float64(-0.08), np.float64(-0.24), np.float64(-0.42), np.float64(-0.39)]  head-profile corr [np.float64(0.43), np.float64(0.33), np.float64(0.44)]  shifts [np.float64(-0.28), np.float64(-0.12), np.float64(-0.0)]
5 g~colnorm per head [np.float64(-0.08), np.float64(-0.27), np.float64(-0.17), np.float64(-0.19)]  head-profile corr [np.float64(0.69), np.float64(0.76), np.float64(0.75)]  shifts [np.float64(-0.18), np.float64(0.08), np.float64(0.24)]
6 g~colnorm per head [np.float64(-0.27), np.float64(-0.01), np.float64(-0.24), np.float64(-0.18)]  head-profile corr [np.float64(0.25), np.float64(0.49), np.float64(0.45)]  shifts [np.float64(-0.17), np.float64(-0.13), np.float64(-0.05)]
7 g~colnorm per head [np.float64(-0.03), np.float64(-0.35), np.float64(-0.48), np.float64(-0.13)]  head-profile corr [np.float64(0.51), np.float64(0.45), np.float64(0.5)]  shifts [np.float64(-0.25), np.float64(0.12), np.float64(0.02)]
8 g~colnorm per head [np.float64(0.07), np.float64(0.24), np.float64(0.08), np.float64(-0.09)]  head-profile corr [np.float64(0.49), np.float64(0.52), np.float64(0.48)]  shifts [np.float64(0.08), np.float64(0.06), np.float64(-0.02)]
9 g~colnorm per head [np.float64(0.03), np.float64(0.11), np.float64(0.15), np.float64(0.31)]  head-profile corr [np.float64(0.72), np.float64(0.66), np.float64(0.49)]  shifts [np.float64(0.15), np.float64(-0.03), np.float64(0.0)]
10 g~colnorm per head [np.float64(0.08), np.float64(0.17), np.float64(0.26), np.float64(0.16)]  head-profile corr [np.float64(0.6), np.float64(0.59), np.float64(0.7)]  shifts [np.float64(0.17), np.float64(0.01), np.float64(-0.14)]
11 g~colnorm per head [np.float64(0.09), np.float64(0.27), np.float64(0.07), np.float64(0.12)]  head-profile corr [np.float64(0.44), np.float64(0.62), np.float64(0.4)]  shifts [np.float64(0.14), np.float64(0.02), np.float64(-0.08)]
12 g~colnorm per head [np.float64(0.08), np.float64(-0.01), np.float64(0.18), np.float64(0.42)]  head-profile corr [np.float64(0.46), np.float64(0.49), np.float64(0.08)]  shifts [np.float64(0.17), np.float64(-0.03), np.float64(-0.03)]
13 g~colnorm per head [np.float64(0.05), np.float64(0.02), np.float64(0.21), np.float64(0.15)]  head-profile corr [np.float64(0.38), np.float64(0.45), np.float64(0.33)]  shifts [np.float64(0.11), np.float64(0.05), np.float64(0.01)]
14 g~colnorm per head [np.float64(0.11), np.float64(0.24), np.float64(0.09), np.float64(-0.01), np.float64(0.09), np.float64(-0.09), np.float64(0.16), np.float64(0.21)]  head-profile corr [np.float64(0.53), np.float64(0.38), np.float64(0.53), np.float64(0.42), np.float64(0.48), np.float64(0.45), np.float64(0.64)]  shifts [np.float64(0.1), np.float64(-0.01), np.float64(0.05)]
15 g~colnorm per head [np.float64(0.23), np.float64(0.26), np.float64(0.32), np.float64(0.36), np.float64(0.42), np.float64(0.49), np.float64(0.19), np.float64(0.25)]  head-profile corr [np.float64(0.69), np.float64(0.62), np.float64(0.65), np.float64(0.53), np.float64(0.57), np.float64(0.69), np.float64(0.6)]  shifts [np.float64(0.31), np.float64(0.06), np.float64(0.09)]
```

</details>

### Turn 15 · model

The `project` column-norm profiles are consistently shared across heads, so the value-to-output path looks intact. Next I'll apply the same head-profile test to the q, k and v rows of `qkv`. Since pool kernels and LayerNorms are shared per channel across heads, a row shuffle inside one head should show up as a weakly-correlated head.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3;nh=D//96
    if nh==1: continue
    s=[]
    for i,n in enumerate('qkv'):
        rn=np.linalg.norm(w[i*D:(i+1)*D].reshape(nh,96,-1),axis=2)
        bs=np.abs(bb[i*D:(i+1)*D].reshape(nh,96))
        M=np.corrcoef(rn); Mb=np.corrcoef(bs)
        s.append(f"{n}: rn {[round((M[h].sum()-1)/(nh-1),2) for h in range(nh)]} b {[round((Mb[h].sum()-1)/(nh-1),2) for h in range(nh)]}")
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 15 (7,490 characters)</summary>

```
1 q: rn [np.float64(-0.29), np.float64(-0.29)] b [np.float64(0.53), np.float64(0.53)] | k: rn [np.float64(-0.54), np.float64(-0.54)] b [np.float64(0.15), np.float64(0.15)] | v: rn [np.float64(-0.27), np.float64(-0.27)] b [np.float64(0.64), np.float64(0.64)]
2 q: rn [np.float64(-0.4), np.float64(-0.4)] b [np.float64(0.55), np.float64(0.55)] | k: rn [np.float64(-0.18), np.float64(-0.18)] b [np.float64(0.3), np.float64(0.3)] | v: rn [np.float64(-0.35), np.float64(-0.35)] b [np.float64(0.2), np.float64(0.2)]
3 q: rn [np.float64(0.45), np.float64(0.23), np.float64(0.35), np.float64(0.51)] b [np.float64(0.49), np.float64(0.39), np.float64(0.52), np.float64(0.45)] | k: rn [np.float64(-0.2), np.float64(-0.27), np.float64(-0.06), np.float64(-0.12)] b [np.float64(0.22), np.float64(0.34), np.float64(0.39), np.float64(0.29)] | v: rn [np.float64(-0.04), np.float64(0.1), np.float64(0.15), np.float64(-0.02)] b [np.float64(0.34), np.float64(0.44), np.float64(0.42), np.float64(0.43)]
4 q: rn [np.float64(-0.12), np.float64(0.1), np.float64(-0.05), np.float64(0.13)] b [np.float64(0.42), np.float64(0.43), np.float64(0.43), np.float64(0.52)] | k: rn [np.float64(0.03), np.float64(0.12), np.float64(0.07), np.float64(0.14)] b [np.float64(0.27), np.float64(0.21), np.float64(0.34), np.float64(0.35)] | v: rn [np.float64(-0.25), np.float64(0.15), np.float64(-0.04), np.float64(0.09)] b [np.float64(0.41), np.float64(0.47), np.float64(0.33), np.float64(0.52)]
5 q: rn [np.float64(0.05), np.float64(-0.17), np.float64(0.17), np.float64(-0.13)] b [np.float64(0.55), np.float64(0.4), np.float64(0.6), np.float64(0.51)] | k: rn [np.float64(0.1), np.float64(-0.19), np.float64(0.11), np.float64(-0.16)] b [np.float64(0.34), np.float64(0.34), np.float64(0.37), np.float64(0.41)] | v: rn [np.float64(0.12), np.float64(0.1), np.float64(-0.05), np.float64(0.1)] b [np.float64(0.78), np.float64(0.77), np.float64(0.81), np.float64(0.81)]
6 q: rn [np.float64(0.4), np.float64(0.25), np.float64(0.36), np.float64(0.1)] b [np.float64(0.36), np.float64(0.4), np.float64(0.37), np.float64(0.44)] | k: rn [np.float64(-0.13), np.float64(-0.07), np.float64(-0.15), np.float64(-0.02)] b [np.float64(0.19), np.float64(0.23), np.float64(0.23), np.float64(0.25)] | v: rn [np.float64(-0.06), np.float64(-0.16), np.float64(0.05), np.float64(0.21)] b [np.float64(0.6), np.float64(0.59), np.float64(0.58), np.float64(0.51)]
7 q: rn [np.float64(-0.04), np.float64(0.2), np.float64(0.06), np.float64(-0.03)] b [np.float64(0.46), np.float64(0.47), np.float64(0.47), np.float64(0.42)] | k: rn [np.float64(-0.16), np.float64(-0.09), np.float64(-0.07), np.float64(-0.06)] b [np.float64(0.28), np.float64(0.31), np.float64(0.09), np.float64(0.23)] | v: rn [np.float64(0.06), np.float64(-0.04), np.float64(0.02), np.float64(0.1)] b [np.float64(0.74), np.float64(0.67), np.float64(0.76), np.float64(0.72)]
8 q: rn [np.float64(0.21), np.float64(-0.16), np.float64(0.13), np.float64(0.18)] b [np.float64(0.68), np.float64(0.58), np.float64(0.53), np.float64(0.6)] | k: rn [np.float64(-0.15), np.float64(-0.16), np.float64(-0.1), np.float64(-0.09)] b [np.float64(0.16), np.float64(0.2), np.float64(0.15), np.float64(0.2)] | v: rn [np.float64(-0.01), np.float64(-0.25), np.float64(-0.24), np.float64(-0.02)] b [np.float64(0.73), np.float64(0.75), np.float64(0.78), np.float64(0.53)]
9 q: rn [np.float64(0.14), np.float64(0.18), np.float64(-0.06), np.float64(0.09)] b [np.float64(0.53), np.float64(0.67), np.float64(0.59), np.float64(0.62)] | k: rn [np.float64(0.09), np.float64(0.07), np.float64(0.01), np.float64(0.15)] b [np.float64(-0.04), np.float64(0.06), np.float64(0.09), np.float64(0.07)] | v: rn [np.float64(-0.22), np.float64(-0.07), np.float64(-0.01), np.float64(-0.13)] b [np.float64(0.8), np.float64(0.83), np.float64(0.73), np.float64(0.78)]
10 q: rn [np.float64(-0.21), np.float64(0.08), np.float64(-0.03), np.float64(0.12)] b [np.float64(0.66), np.float64(0.63), np.float64(0.74), np.float64(0.74)] | k: rn [np.float64(-0.08), np.float64(-0.11), np.float64(-0.07), np.float64(-0.03)] b [np.float64(0.18), np.float64(0.17), np.float64(0.2), np.float64(0.08)] | v: rn [np.float64(-0.06), np.float64(-0.13), np.float64(-0.15), np.float64(-0.1)] b [np.float64(0.9), np.float64(0.91), np.float64(0.89), np.float64(0.91)]
11 q: rn [np.float64(0.05), np.float64(-0.07), np.float64(-0.15), np.float64(0.02)] b [np.float64(0.73), np.float64(0.77), np.float64(0.72), np.float64(0.7)] | k: rn [np.float64(0.13), np.float64(0.1), np.float64(-0.02), np.float64(0.1)] b [np.float64(0.15), np.float64(0.17), np.float64(0.19), np.float64(0.08)] | v: rn [np.float64(0.09), np.float64(0.06), np.float64(0.09), np.float64(-0.25)] b [np.float64(0.93), np.float64(0.89), np.float64(0.91), np.float64(0.93)]
12 q: rn [np.float64(0.22), np.float64(0.08), np.float64(0.25), np.float64(0.09)] b [np.float64(0.77), np.float64(0.79), np.float64(0.75), np.float64(0.73)] | k: rn [np.float64(-0.09), np.float64(-0.11), np.float64(-0.08), np.float64(-0.01)] b [np.float64(0.39), np.float64(0.39), np.float64(0.47), np.float64(0.43)] | v: rn [np.float64(0.03), np.float64(0.07), np.float64(0.1), np.float64(-0.38)] b [np.float64(0.98), np.float64(0.98), np.float64(0.98), np.float64(0.98)]
13 q: rn [np.float64(0.27), np.float64(0.43), np.float64(0.5), np.float64(0.51)] b [np.float64(0.73), np.float64(0.8), np.float64(0.8), np.float64(0.81)] | k: rn [np.float64(-0.06), np.float64(-0.07), np.float64(0.08), np.float64(0.03)] b [np.float64(0.41), np.float64(0.45), np.float64(0.47), np.float64(0.48)] | v: rn [np.float64(-0.04), np.float64(0.03), np.float64(0.19), np.float64(-0.03)] b [np.float64(0.87), np.float64(0.92), np.float64(0.92), np.float64(0.92)]
14 q: rn [np.float64(0.67), np.float64(0.62), np.float64(0.58), np.float64(0.53), np.float64(0.62), np.float64(0.52), np.float64(0.59), np.float64(0.67)] b [np.float64(0.57), np.float64(0.58), np.float64(0.56), np.float64(0.54), np.float64(0.48), np.float64(0.55), np.float64(0.6), np.float64(0.58)] | k: rn [np.float64(0.08), np.float64(0.06), np.float64(0.04), np.float64(0.02), np.float64(0.08), np.float64(0.03), np.float64(0.15), np.float64(0.08)] b [np.float64(0.48), np.float64(0.51), np.float64(0.47), np.float64(0.44), np.float64(0.34), np.float64(0.3), np.float64(0.41), np.float64(0.48)] | v: rn [np.float64(0.16), np.float64(0.12), np.float64(0.15), np.float64(0.13), np.float64(0.07), np.float64(0.18), np.float64(0.15), np.float64(0.21)] b [np.float64(0.63), np.float64(0.56), np.float64(0.41), np.float64(0.49), np.float64(0.67), np.float64(0.37), np.float64(0.57), np.float64(0.65)]
15 q: rn [np.float64(0.56), np.float64(0.62), np.float64(0.57), np.float64(0.61), np.float64(0.62), np.float64(0.59), np.float64(0.57), np.float64(0.5)] b [np.float64(0.36), np.float64(0.42), np.float64(0.45), np.float64(0.4), np.float64(0.42), np.float64(0.41), np.float64(0.43), np.float64(0.44)] | k: rn [np.float64(0.51), np.float64(0.52), np.float64(0.57), np.float64(0.5), np.float64(0.55), np.float64(0.51), np.float64(0.37), np.float64(0.52)] b [np.float64(0.44), np.float64(0.5), np.float64(0.52), np.float64(0.4), np.float64(0.55), np.float64(0.48), np.float64(0.57), np.float64(0.41)] | v: rn [np.float64(0.42), np.float64(0.45), np.float64(0.39), np.float64(0.39), np.float64(0.45), np.float64(0.3), np.float64(0.47), np.float64(0.44)] b [np.float64(0.3), np.float64(0.19), np.float64(0.37), np.float64(0.2), np.float64(0.22), np.float64(0.18), np.float64(0.1), np.float64(0.32)]
```

</details>

### Turn 16 · model

Per-head bias profiles are consistent everywhere, so there's no head-level shuffle in `qkv`. Next I'll look for additive noise or rescaling. I'll tabulate kurtosis, smallest and median singular values, and stable rank for every matrix, since noise would lift the near-zero tail of the spectrum and lower kurtosis.

```python
import numpy as np
from scipy.stats import kurtosis
rows=[]
for k,v in W.items():
    if v.ndim==2 and min(v.shape)>=13:
        s=np.linalg.svd(v,compute_uv=False)
        rows.append((k,v.shape,kurtosis(v.ravel()),s[-1],np.median(s),s[0],(s**2).sum()/s[0]**2))
for r in rows:
    if 'rel_pos' in r[0]: continue
    print(f"{r[0]:40s} {str(r[1]):12s} kurt {r[2]:7.2f} smin {r[3]:.4f} smed {r[4]:.3f} smax {r[5]:.2f} srank {r[6]:.1f}")
```

<details><summary>Sandbox output of code run 16 (7,573 characters)</summary>

```
blocks.0.attn.qkv.weight                 (288, 96)    kurt    0.83 smin 0.1936 smed 0.925 smax 3.49 srank 15.5
blocks.0.attn.project.0.weight           (96, 96)     kurt    0.73 smin 0.0012 smed 0.681 smax 1.77 srank 21.8
blocks.0.mlp.0.weight                    (384, 96)    kurt    1.29 smin 0.2011 smed 1.156 smax 6.66 srank 6.5
blocks.0.mlp.3.weight                    (96, 384)    kurt    1.89 smin 0.1283 smed 1.013 smax 5.39 srank 11.4
blocks.1.attn.qkv.weight                 (576, 96)    kurt    0.69 smin 0.3598 smed 1.313 smax 5.50 srank 12.5
blocks.1.attn.project.0.weight           (192, 192)   kurt    8.72 smin 0.0005 smed 0.472 smax 4.06 srank 13.0
blocks.1.mlp.0.weight                    (768, 192)   kurt    2.01 smin 0.5358 smed 1.642 smax 10.47 srank 9.9
blocks.1.mlp.3.weight                    (192, 768)   kurt    2.12 smin 0.2229 smed 1.537 smax 6.38 srank 22.5
blocks.1.project.weight                  (192, 96)    kurt    0.66 smin 0.0810 smed 0.767 smax 2.73 srank 15.0
blocks.2.attn.qkv.weight                 (576, 192)   kurt    0.74 smin 0.3312 smed 1.238 smax 5.31 srank 24.8
blocks.2.attn.project.0.weight           (192, 192)   kurt    5.18 smin 0.0003 smed 0.554 smax 3.98 srank 14.4
blocks.2.mlp.0.weight                    (768, 192)   kurt   12.59 smin 0.0884 smed 0.765 smax 4.46 srank 16.5
blocks.2.mlp.3.weight                    (192, 768)   kurt   40.13 smin 0.0602 smed 0.644 smax 7.44 srank 7.4
blocks.3.attn.qkv.weight                 (1152, 192)  kurt    0.56 smin 0.4806 smed 1.974 smax 7.00 srank 28.8
blocks.3.attn.project.0.weight           (384, 384)   kurt    0.50 smin 0.0020 smed 0.884 smax 3.74 srank 53.7
blocks.3.mlp.0.weight                    (1536, 384)  kurt    0.86 smin 0.6297 smed 2.028 smax 18.02 srank 12.5
blocks.3.mlp.3.weight                    (384, 1536)  kurt    1.12 smin 0.2066 smed 2.211 smax 8.85 srank 40.3
blocks.3.project.weight                  (384, 192)   kurt    1.15 smin 0.1679 smed 0.968 smax 4.97 srank 15.0
blocks.4.attn.qkv.weight                 (1152, 384)  kurt    0.52 smin 0.3951 smed 1.761 smax 8.24 srank 39.8
blocks.4.attn.project.0.weight           (384, 384)   kurt    0.54 smin 0.0017 smed 0.929 smax 4.31 srank 43.0
blocks.4.mlp.0.weight                    (1536, 384)  kurt    0.47 smin 0.6986 smed 2.365 smax 15.83 srank 16.6
blocks.4.mlp.3.weight                    (384, 1536)  kurt    2.04 smin 0.1814 smed 2.329 smax 10.87 srank 29.6
blocks.5.attn.qkv.weight                 (1152, 384)  kurt    0.29 smin 0.3751 smed 1.934 smax 7.25 srank 51.3
blocks.5.attn.project.0.weight           (384, 384)   kurt    0.47 smin 0.0017 smed 0.981 smax 4.05 srank 48.1
blocks.5.mlp.0.weight                    (1536, 384)  kurt    0.24 smin 0.7787 smed 2.418 smax 15.18 srank 18.3
blocks.5.mlp.3.weight                    (384, 1536)  kurt    6.98 smin 0.1898 smed 2.537 smax 12.90 srank 23.9
blocks.6.attn.qkv.weight                 (1152, 384)  kurt    0.35 smin 0.3363 smed 2.036 smax 7.58 srank 48.6
blocks.6.attn.project.0.weight           (384, 384)   kurt    0.62 smin 0.0003 smed 0.994 smax 4.13 srank 48.1
blocks.6.mlp.0.weight                    (1536, 384)  kurt    0.19 smin 0.7710 smed 2.474 smax 15.22 srank 18.2
blocks.6.mlp.3.weight                    (384, 1536)  kurt   12.44 smin 0.1966 smed 2.683 smax 14.15 srank 22.2
blocks.7.attn.qkv.weight                 (1152, 384)  kurt    0.24 smin 0.3338 smed 2.049 smax 7.61 srank 48.8
blocks.7.attn.project.0.weight           (384, 384)   kurt    0.34 smin 0.0021 smed 0.977 smax 4.11 srank 48.3
blocks.7.mlp.0.weight                    (1536, 384)  kurt    0.18 smin 0.7778 smed 2.538 smax 15.17 srank 18.4
blocks.7.mlp.3.weight                    (384, 1536)  kurt   15.11 smin 0.2195 smed 2.783 smax 16.75 srank 17.4
blocks.8.attn.qkv.weight                 (1152, 384)  kurt    0.21 smin 0.3380 smed 2.129 smax 7.41 srank 51.6
blocks.8.attn.project.0.weight           (384, 384)   kurt    0.72 smin 0.0003 smed 1.005 smax 4.74 srank 36.2
blocks.8.mlp.0.weight                    (1536, 384)  kurt    0.26 smin 0.6731 smed 2.564 smax 14.18 srank 20.8
blocks.8.mlp.3.weight                    (384, 1536)  kurt   10.74 smin 0.2749 smed 2.936 smax 16.65 srank 19.1
blocks.9.attn.qkv.weight                 (1152, 384)  kurt    0.17 smin 0.3303 smed 2.172 smax 6.99 srank 57.0
blocks.9.attn.project.0.weight           (384, 384)   kurt    1.05 smin 0.0012 smed 0.992 smax 4.63 srank 38.9
blocks.9.mlp.0.weight                    (1536, 384)  kurt    0.11 smin 0.6536 smed 2.587 smax 13.74 srank 21.8
blocks.9.mlp.3.weight                    (384, 1536)  kurt    7.84 smin 0.2776 smed 3.008 smax 18.38 srank 16.9
blocks.10.attn.qkv.weight                (1152, 384)  kurt    0.17 smin 0.3536 smed 2.220 smax 6.66 srank 62.6
blocks.10.attn.project.0.weight          (384, 384)   kurt    0.78 smin 0.0014 smed 1.046 smax 4.84 srank 36.4
blocks.10.mlp.0.weight                   (1536, 384)  kurt    0.17 smin 0.6486 smed 2.652 smax 13.27 srank 23.0
blocks.10.mlp.3.weight                   (384, 1536)  kurt    4.00 smin 0.3406 smed 3.080 smax 19.22 srank 17.2
blocks.11.attn.qkv.weight                (1152, 384)  kurt    0.25 smin 0.3714 smed 2.209 smax 7.33 srank 51.9
blocks.11.attn.project.0.weight          (384, 384)   kurt    1.78 smin 0.0009 smed 0.987 smax 5.42 srank 29.2
blocks.11.mlp.0.weight                   (1536, 384)  kurt    0.12 smin 0.6074 smed 2.684 smax 13.17 srank 23.6
blocks.11.mlp.3.weight                   (384, 1536)  kurt    4.53 smin 0.3102 smed 3.092 smax 18.80 srank 18.6
blocks.12.attn.qkv.weight                (1152, 384)  kurt    0.25 smin 0.3860 smed 2.234 smax 7.89 srank 44.9
blocks.12.attn.project.0.weight          (384, 384)   kurt    1.82 smin 0.0021 smed 0.996 smax 5.71 srank 28.8
blocks.12.mlp.0.weight                   (1536, 384)  kurt    0.12 smin 0.6796 smed 2.742 smax 13.33 srank 23.8
blocks.12.mlp.3.weight                   (384, 1536)  kurt    8.40 smin 0.2799 smed 3.100 smax 20.17 srank 16.4
blocks.13.attn.qkv.weight                (1152, 384)  kurt    0.31 smin 0.5188 smed 2.210 smax 7.72 srank 48.0
blocks.13.attn.project.0.weight          (384, 384)   kurt    2.53 smin 0.0014 smed 0.931 smax 6.87 srank 20.7
blocks.13.mlp.0.weight                   (1536, 384)  kurt    0.11 smin 0.7303 smed 2.759 smax 13.97 srank 22.1
blocks.13.mlp.3.weight                   (384, 1536)  kurt   11.77 smin 0.2823 smed 3.021 smax 19.50 srank 16.7
blocks.14.attn.qkv.weight                (2304, 384)  kurt    0.30 smin 0.7588 smed 3.431 smax 10.20 srank 55.3
blocks.14.attn.project.0.weight          (768, 768)   kurt    1.33 smin 0.0005 smed 1.064 smax 7.17 srank 61.1
blocks.14.mlp.0.weight                   (3072, 768)  kurt    0.23 smin 0.6954 smed 2.566 smax 24.25 srank 24.3
blocks.14.mlp.3.weight                   (768, 3072)  kurt    0.55 smin 0.5472 smed 3.167 smax 19.48 srank 49.6
blocks.14.project.weight                 (768, 384)   kurt    1.42 smin 0.1726 smed 1.583 smax 6.98 srank 36.9
blocks.15.attn.qkv.weight                (2304, 768)  kurt    0.16 smin 0.5362 smed 2.174 smax 19.64 srank 28.7
blocks.15.attn.project.0.weight          (768, 768)   kurt    0.47 smin 0.0013 smed 1.081 smax 7.91 srank 56.5
blocks.15.mlp.0.weight                   (3072, 768)  kurt    0.16 smin 0.7562 smed 2.521 smax 28.70 srank 17.8
blocks.15.mlp.3.weight                   (768, 3072)  kurt    0.65 smin 0.4479 smed 2.957 smax 25.01 srank 31.6
head.1.weight                            (512, 768)   kurt   -0.03 smin 0.0848 smed 0.417 smax 5.50 srank 29.1
```

</details>

### Turn 17 · model

Block 15's `qkv` has an unusually large top singular value (19.6, versus about 7–10 elsewhere). I'll check whether that is the known massive-activation channel 378 or something else, by looking at column norms and the top singular directions in blocks 14 and 15.

```python
import numpy as np
for b in [13,14,15]:
    w=W[f'blocks.{b}.attn.qkv.weight']; D=w.shape[0]//3
    for i,n in enumerate('qkv'):
        ws=w[i*D:(i+1)*D]
        u,s,vt=np.linalg.svd(ws,full_matrices=False)
        cn=np.linalg.norm(ws,axis=0)
        print(b,n,'sv',s[:4].round(2),'top in-dims of v1',np.argsort(-np.abs(vt[0]))[:4],np.sort(np.abs(vt[0]))[-4:].round(2),'colnorm top',np.argsort(-cn)[:4],np.sort(cn)[-4:].round(2),'median',np.median(cn).round(2))
```

<details><summary>Sandbox output of code run 17 (1,376 characters)</summary>

```
13 q sv [6.41 4.74 4.44 4.29] top in-dims of v1 [381 135 233 276] [0.15 0.15 0.16 0.24] colnorm top [381 101  62 211] [1.81 1.9  2.37 2.99] median 1.59
13 k sv [6.06 5.48 5.21 4.71] top in-dims of v1 [381 101  86 357] [0.14 0.18 0.31 0.51] colnorm top [381 101  98 382] [2.09 2.13 2.43 3.51] median 1.52
13 v sv [3.86 3.59 3.51 3.47] top in-dims of v1 [381 101 321  24] [0.13 0.14 0.22 0.27] colnorm top [139 203 111  75] [1.73 1.75 1.76 1.8 ] median 1.58
14 q sv [8.94 6.73 6.09 5.89] top in-dims of v1 [276 218 357 282] [0.17 0.18 0.18 0.27] colnorm top [101 276 381 218] [2.77 2.88 3.18 3.86] median 2.28
14 k sv [6.06 5.96 5.79 5.54] top in-dims of v1 [341 255 265  86] [0.2  0.2  0.21 0.24] colnorm top [381 362 276 336] [2.63 2.76 2.77 4.15] median 2.14
14 v sv [4.28 4.27 4.23 4.18] top in-dims of v1 [323  24 370 199] [0.13 0.14 0.15 0.16] colnorm top [276 121 148 279] [2.43 2.44 2.49 2.51] median 2.25
15 q sv [14.78  9.94  8.1   7.98] top in-dims of v1 [378 641  61 182] [0.1  0.1  0.13 0.17] colnorm top [378 641 639 628] [2.67 2.81 2.85 3.8 ] median 2.19
15 k sv [14.21 11.47  9.04  8.07] top in-dims of v1 [ 95  24  33 282] [0.12 0.14 0.14 0.16] colnorm top [510  95  24  33] [2.85 2.97 3.18 3.82] median 2.19
15 v sv [7.53 6.98 6.55 6.29] top in-dims of v1 [710 673 396 510] [0.1  0.11 0.12 0.13] colnorm top [ 85 424 598 425] [2.45 2.45 2.47 2.51] median 2.21
```

</details>

### Turn 18 · model

Block 15's large q and k singular values are tied to the residual outlier channel 378 and similar channels, which is plausible for the final cls-attention block. Next I'll test the square `project` matrices for a silent transpose. If oriented correctly, the rows (residual output) should single out the stage's outlier channels, and the columns (head inputs) should show per-head profile repetition.

```python
import numpy as np
out={192:[93,170],384:[101,381],768:[378],96:[]}
for b in range(16):
    P=W[f'blocks.{b}.attn.project.0.weight'];D=P.shape[0];nh=D//96
    rn=np.linalg.norm(P,axis=1);cn=np.linalg.norm(P,axis=0)
    o=out[D]
    rz=[round((rn[i]-np.median(rn))/rn.std(),1) for i in o]; cz=[round((cn[i]-np.median(cn))/cn.std(),1) for i in o]
    def hp(x):
        if nh==1: return None
        M=np.corrcoef(x.reshape(nh,96)); return round((M.sum()-nh)/(nh*nh-nh),2)
    print(b,'outlier z rows',rz,'cols',cz,' head-profile cols',hp(cn),'rows',hp(rn), ' top rows',np.argsort(-rn)[:3],' top cols',np.argsort(-cn)[:3])
```

<details><summary>Sandbox output of code run 18 (2,682 characters)</summary>

```
0 outlier z rows [] cols []  head-profile cols None rows None  top rows [74 49 48]  top cols [43 64 24]
1 outlier z rows [np.float32(8.7), np.float32(0.4)] cols [np.float32(2.8), np.float32(0.4)]  head-profile cols 0.2 rows 0.12  top rows [93 26 33]  top cols [189  93  99]
2 outlier z rows [np.float32(8.8), np.float32(0.9)] cols [np.float32(-0.3), np.float32(-1.2)]  head-profile cols -0.17 rows 0.08  top rows [93 33 10]  top cols [ 31 190  29]
3 outlier z rows [np.float32(6.2), np.float32(7.3)] cols [np.float32(-2.4), np.float32(-1.6)]  head-profile cols 0.32 rows 0.03  top rows [381 101 243]  top cols [ 32  64 156]
4 outlier z rows [np.float32(11.7), np.float32(6.5)] cols [np.float32(-1.3), np.float32(-0.8)]  head-profile cols 0.41 rows -0.04  top rows [101 381 135]  top cols [227 280  85]
5 outlier z rows [np.float32(12.2), np.float32(3.8)] cols [np.float32(0.2), np.float32(1.9)]  head-profile cols 0.73 rows 0.01  top rows [101 381 122]  top cols [326 381  90]
6 outlier z rows [np.float32(12.9), np.float32(1.5)] cols [np.float32(1.6), np.float32(-1.4)]  head-profile cols 0.48 rows -0.01  top rows [101 122  98]  top cols [105 136 210]
7 outlier z rows [np.float32(13.1), np.float32(1.7)] cols [np.float32(-0.5), np.float32(0.1)]  head-profile cols 0.53 rows -0.05  top rows [101 325 122]  top cols [192 221 237]
8 outlier z rows [np.float32(15.3), np.float32(1.3)] cols [np.float32(-0.3), np.float32(-0.5)]  head-profile cols 0.49 rows -0.04  top rows [101 122 334]  top cols [ 74 263  52]
9 outlier z rows [np.float32(15.4), np.float32(2.6)] cols [np.float32(1.1), np.float32(0.4)]  head-profile cols 0.65 rows -0.02  top rows [101 381 122]  top cols [364  56   9]
10 outlier z rows [np.float32(16.7), np.float32(2.2)] cols [np.float32(-0.1), np.float32(0.3)]  head-profile cols 0.67 rows -0.07  top rows [101 381 135]  top cols [112 210 142]
11 outlier z rows [np.float32(17.8), np.float32(3.4)] cols [np.float32(0.0), np.float32(-0.3)]  head-profile cols 0.52 rows -0.02  top rows [101 381   8]  top cols [315 189  28]
12 outlier z rows [np.float32(18.2), np.float32(2.6)] cols [np.float32(-1.0), np.float32(1.5)]  head-profile cols 0.27 rows 0.03  top rows [101 381  62]  top cols [ 33  85 367]
13 outlier z rows [np.float32(17.9), np.float32(4.2)] cols [np.float32(0.1), np.float32(-0.0)]  head-profile cols 0.41 rows -0.04  top rows [101 381 276]  top cols [140 153 148]
14 outlier z rows [np.float32(21.0)] cols [np.float32(-0.6)]  head-profile cols 0.45 rows 0.01  top rows [378 732 394]  top cols [335 527  84]
15 outlier z rows [np.float32(25.3)] cols [np.float32(-0.6)]  head-profile cols 0.58 rows 0.03  top rows [378 370 290]  top cols [671 249 509]
```

</details>

### Turn 19 · model

Every `project` matrix is correctly oriented: rows pick out the residual outlier channels and columns show the per-head profile. Next I'll check that each LayerNorm is still aligned with the matrix that reads from it (`norm1`↔`qkv` columns, `norm2`↔`mlp.0` columns, final `norm`↔`head`), and compare against a reversed-order baseline.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    g1=W[f'blocks.{b}.norm1.weight'];b1=W[f'blocks.{b}.norm1.bias']
    q=W[f'blocks.{b}.attn.qkv.weight']
    g2=W[f'blocks.{b}.norm2.weight'];b2=W[f'blocks.{b}.norm2.bias']
    m=W[f'blocks.{b}.mlp.0.weight']
    s=f"{b:2d} n1: |g|~qkvcol {c(np.abs(g1),np.linalg.norm(q,axis=0)):.2f} perm-baseline {c(np.abs(g1),np.linalg.norm(q,axis=0)[::-1]):.2f}  |b|~|g| {c(np.abs(b1),np.abs(g1)):.2f} | n2: |g|~mlp0col {c(np.abs(g2),np.linalg.norm(m,axis=0)):.2f} |b|~|g| {c(np.abs(b2),np.abs(g2)):.2f}"
    if f'blocks.{b}.project.weight' in W:
        pj=W[f'blocks.{b}.project.weight']
        s+=f" | skipproj col~|g1| {c(np.abs(g1),np.linalg.norm(pj,axis=0)):.2f}"
    print(s)
g=W['norm.weight'];h=W['head.1.weight']
print('final |g|~headcol',c(np.abs(g),np.linalg.norm(h,axis=0)), 'b',c(np.abs(W['norm.bias']),np.linalg.norm(h,axis=0)))
```

<details><summary>Sandbox output of code run 19 (1,644 characters)</summary>

```
 0 n1: |g|~qkvcol 0.08 perm-baseline 0.19  |b|~|g| 0.12 | n2: |g|~mlp0col -0.16 |b|~|g| -0.31
 1 n1: |g|~qkvcol -0.19 perm-baseline 0.03  |b|~|g| -0.33 | n2: |g|~mlp0col 0.24 |b|~|g| -0.04 | skipproj col~|g1| 0.19
 2 n1: |g|~qkvcol 0.17 perm-baseline -0.06  |b|~|g| -0.12 | n2: |g|~mlp0col -0.02 |b|~|g| -0.07
 3 n1: |g|~qkvcol -0.43 perm-baseline 0.01  |b|~|g| -0.13 | n2: |g|~mlp0col 0.48 |b|~|g| 0.27 | skipproj col~|g1| -0.26
 4 n1: |g|~qkvcol 0.09 perm-baseline 0.03  |b|~|g| -0.05 | n2: |g|~mlp0col 0.56 |b|~|g| 0.11
 5 n1: |g|~qkvcol 0.04 perm-baseline 0.09  |b|~|g| -0.24 | n2: |g|~mlp0col 0.70 |b|~|g| 0.18
 6 n1: |g|~qkvcol -0.17 perm-baseline 0.00  |b|~|g| -0.31 | n2: |g|~mlp0col 0.63 |b|~|g| 0.26
 7 n1: |g|~qkvcol -0.44 perm-baseline 0.02  |b|~|g| -0.23 | n2: |g|~mlp0col 0.57 |b|~|g| 0.23
 8 n1: |g|~qkvcol -0.47 perm-baseline 0.02  |b|~|g| -0.27 | n2: |g|~mlp0col 0.40 |b|~|g| 0.27
 9 n1: |g|~qkvcol -0.34 perm-baseline -0.03  |b|~|g| -0.24 | n2: |g|~mlp0col 0.32 |b|~|g| 0.39
10 n1: |g|~qkvcol -0.14 perm-baseline -0.00  |b|~|g| -0.17 | n2: |g|~mlp0col 0.11 |b|~|g| 0.36
11 n1: |g|~qkvcol -0.28 perm-baseline -0.00  |b|~|g| -0.21 | n2: |g|~mlp0col 0.11 |b|~|g| 0.31
12 n1: |g|~qkvcol -0.27 perm-baseline -0.00  |b|~|g| -0.22 | n2: |g|~mlp0col 0.24 |b|~|g| 0.28
13 n1: |g|~qkvcol -0.33 perm-baseline -0.09  |b|~|g| -0.27 | n2: |g|~mlp0col 0.17 |b|~|g| 0.18
14 n1: |g|~qkvcol -0.43 perm-baseline -0.06  |b|~|g| -0.39 | n2: |g|~mlp0col 0.77 |b|~|g| 0.52 | skipproj col~|g1| -0.52
15 n1: |g|~qkvcol 0.39 perm-baseline 0.01  |b|~|g| 0.35 | n2: |g|~mlp0col 0.83 |b|~|g| 0.44
final |g|~headcol 0.6070615176135629 b 0.1854588718092437
```

</details>

### Turn 20 · model

The LayerNorm alignments look normal. Block 0's temporal oddities are also internally consistent: `pool_k` favours the previous token, and `rel_pos_t` correspondingly peaks at offset index 6 instead of 7. So I'll treat them as learned. That leaves the conv_proj temporal ramp, which is suspiciously uniform across filters. I'll measure the per-filter slice-energy ratios, their spread, and the per-slice biases of the DC-like filter.

```python
import numpy as np
w=W['conv_proj.weight']
e=np.sqrt((w**2).sum((1,3,4)))
r0=e[:,0]/e[:,2]; r1=e[:,1]/e[:,2]
print('e0/e2 mean %.3f std %.3f  e1/e2 mean %.3f std %.3f'%(r0.mean(),r0.std(),r1.mean(),r1.std()))
print(np.percentile(r0,[0,10,50,90,100]).round(3), np.percentile(r1,[0,10,50,90,100]).round(3))
# per slice sums
s=w.sum((1,3,4)); print('slice sums mean',s.mean(0), 'filter7',s[7])
# std of elements per slice per channel
for t in range(3): print(t, w[:,:,t].std(), np.abs(w[:,:,t]).max(), 'kurt', __import__('scipy.stats').stats.kurtosis(w[:,:,t].ravel()))
```

<details><summary>Sandbox output of code run 20 (328 characters)</summary>

```
e0/e2 mean 0.375 std 0.084  e1/e2 mean 0.600 std 0.136
[0.229 0.287 0.361 0.504 0.656] [0.39  0.469 0.578 0.731 1.307]
slice sums mean [0.04323015 0.02239491 0.25625858] filter7 [-2.1188052 -2.17233   -3.539618 ]
0 0.02833126 0.16676554 kurt 1.593585
1 0.04545401 0.3252622 kurt 1.3392868
2 0.077702805 0.4462391 kurt 1.8426261
```

</details>

### Turn 21 · model

The conv_proj slice ratios vary meaningfully across filters (e0/e2 spans 0.23–0.66), so it is not a uniform rescale and is probably learned. Next I'll do a fine-grained scan of every tensor for exact zeros, duplicated or negated rows, repeated values, and rows with extreme norms, which would point to a localized edit.

```python
import numpy as np
for k,v in W.items():
    a=v.reshape(v.shape[0],-1) if v.ndim>1 else v.reshape(-1,1)
    z=np.mean(v==0)
    notes=[]
    if z>0: notes.append(f"zeros {z:.3f}")
    if a.shape[1]>1 and a.shape[0]>1:
        rn=np.linalg.norm(a,axis=1)
        med=np.median(rn)
        big=np.where(rn>6*med)[0]; small=np.where(rn<med/20)[0]
        if len(big): notes.append(f"big rows {big[:8]} ({len(big)})")
        if len(small): notes.append(f"tiny rows {small[:8]} ({len(small)})")
        # duplicate rows
        if a.shape[0]<=3072:
            an=a/ (rn[:,None]+1e-12)
            G=an@an.T; np.fill_diagonal(G,0)
            mx=np.abs(G).max()
            if mx>0.95: 
                i,j=np.unravel_index(np.abs(G).argmax(),G.shape); notes.append(f"near-dup rows {i},{j} cos {G[i,j]:.3f}")
    u=len(np.unique(v)); 
    if u< v.size*0.9: notes.append(f"unique frac {u/v.size:.3f}")
    if notes: print(k,v.shape,'; '.join(notes))
```

<details><summary>Sandbox output of code run 21 (4,976 characters)</summary>

```
blocks.0.attn.rel_pos_h (111, 96) tiny rows [104 105 106 107 108 109 110] (7)
blocks.0.attn.rel_pos_w (111, 96) tiny rows [104 105 106 107 108 109 110] (7)
blocks.0.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 31,45 cos -0.957
blocks.0.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 32,71 cos -0.962
blocks.0.mlp.0.weight (384, 96) near-dup rows 63,172 cos 0.998
blocks.1.attn.rel_pos_h (55, 96) tiny rows [54] (1)
blocks.1.attn.rel_pos_w (55, 96) tiny rows [54] (1)
blocks.1.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 28,87 cos -0.967
blocks.1.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 53,78 cos -0.983
blocks.2.attn.rel_pos_h (55, 96) tiny rows [52 53 54] (3)
blocks.2.attn.rel_pos_w (55, 96) tiny rows [52 53 54] (3)
blocks.2.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 59,92 cos 0.978
blocks.2.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 55,72 cos -0.988
blocks.2.mlp.0.weight (768, 192) big rows [ 5 12 21 22 25 28 30 32] (196)
blocks.3.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 37,93 cos -0.982
blocks.3.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 51,93 cos -0.983
blocks.3.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 40,79 cos 0.993
blocks.4.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.4.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.4.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 54,66 cos -0.986
blocks.4.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 30,52 cos -0.974
blocks.4.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 53,82 cos 0.987
blocks.5.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.5.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.5.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 35,90 cos -0.988
blocks.5.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 37,46 cos 0.988
blocks.5.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 10,41 cos -0.987
blocks.6.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.6.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.6.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 84,89 cos 0.977
blocks.6.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 27,83 cos 0.970
blocks.6.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 28,83 cos -0.971
blocks.7.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.7.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.7.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 41,89 cos -0.976
blocks.7.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 78,89 cos 0.977
blocks.7.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 0,26 cos 0.986
blocks.7.mlp.0.weight (1536, 384) near-dup rows 303,937 cos 0.981
blocks.8.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.8.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.8.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 45,80 cos -0.966
blocks.8.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 15,90 cos -0.976
blocks.8.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 80,94 cos 0.974
blocks.8.mlp.0.weight (1536, 384) near-dup rows 14,1023 cos 0.986
blocks.9.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.9.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.9.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 34,61 cos 0.973
blocks.9.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 31,77 cos -0.973
blocks.9.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 13,91 cos -0.977
blocks.10.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.10.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.10.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 12,86 cos -0.969
blocks.10.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 7,31 cos 0.972
blocks.11.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.11.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.11.attn.pool_q.pool.weight (96, 1, 3, 3, 3) near-dup rows 52,88 cos 0.969
blocks.11.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 36,52 cos -0.972
blocks.11.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 18,79 cos -0.976
blocks.12.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.12.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.12.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 6,27 cos -0.957
blocks.12.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 4,25 cos -0.974
blocks.13.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.13.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.13.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 41,95 cos 0.986
blocks.14.attn.rel_pos_h (27, 96) tiny rows [26] (1)
blocks.14.attn.rel_pos_w (27, 96) tiny rows [26] (1)
blocks.14.attn.pool_q.pool.weight (96, 1, 3, 3, 3) big rows [20 58 62] (3); near-dup rows 20,62 cos 0.994
blocks.14.attn.pool_k.pool.weight (96, 1, 3, 3, 3) near-dup rows 40,55 cos 0.979
blocks.14.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 46,78 cos -0.982
blocks.15.attn.pool_v.pool.weight (96, 1, 3, 3, 3) near-dup rows 32,50 cos -0.986
```

</details>

### Turn 22 · model

All the near-zero `rel_pos` rows sit exactly at indices the architecture never uses. I derived the unused set for every block from the q/k sizes and strides, and it matches. Next I'll compare the orientation of the pool kernels. I'll print each kernel's channel-averaged |k| map and the h-minus-w marginal asymmetry, looking for a block whose spatial pattern is flipped or transposed relative to blocks with the same stride configuration.

```python
import numpy as np
for p in 'qkv':
    for b in range(16):
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
        a=np.abs(k).mean(0)
        a=a/a.max()
        sp=a.sum(0)  # 3x3 spatial
        sp=sp/sp.max()
        print(p,b,'spatial |k|', sp.round(2).ravel(), ' hw-asym', np.round((a.sum((0,2))-a.sum((0,1))),2))
```

<details><summary>Sandbox output of code run 22 (4,434 characters)</summary>

```
q 0 spatial |k| [0.3  0.46 0.35 0.45 1.   0.61 0.34 0.57 0.44]  hw-asym [ 0.03  0.05 -0.08]
q 1 spatial |k| [0.57 0.62 0.58 0.67 1.   0.8  0.56 0.78 0.68]  hw-asym [-0.05  0.11 -0.06]
q 2 spatial |k| [0.33 0.5  0.37 0.51 1.   0.59 0.37 0.56 0.44]  hw-asym [-0.03  0.08 -0.05]
q 3 spatial |k| [0.69 0.8  0.77 0.74 1.   0.8  0.76 0.88 0.86]  hw-asym [ 0.1  -0.22  0.13]
q 4 spatial |k| [0.21 0.34 0.22 0.3  1.   0.33 0.24 0.38 0.25]  hw-asym [ 0.02 -0.13  0.11]
q 5 spatial |k| [0.22 0.35 0.2  0.29 1.   0.29 0.24 0.38 0.24]  hw-asym [ 0.03 -0.19  0.16]
q 6 spatial |k| [0.27 0.4  0.24 0.37 1.   0.35 0.28 0.42 0.29]  hw-asym [-0.01 -0.15  0.16]
q 7 spatial |k| [0.25 0.39 0.25 0.36 1.   0.33 0.25 0.39 0.27]  hw-asym [ 0.04 -0.12  0.08]
q 8 spatial |k| [0.29 0.43 0.31 0.33 1.   0.36 0.31 0.45 0.31]  hw-asym [ 0.13 -0.23  0.1 ]
q 9 spatial |k| [0.32 0.5  0.33 0.35 1.   0.37 0.38 0.52 0.37]  hw-asym [ 0.14 -0.41  0.27]
q 10 spatial |k| [0.37 0.49 0.36 0.37 1.   0.37 0.4  0.56 0.44]  hw-asym [ 0.1  -0.42  0.32]
q 11 spatial |k| [0.47 0.65 0.49 0.49 1.   0.44 0.54 0.73 0.52]  hw-asym [ 0.19 -0.75  0.56]
q 12 spatial |k| [0.65 0.76 0.6  0.57 1.   0.52 0.64 0.74 0.65]  hw-asym [ 0.3  -0.82  0.52]
q 13 spatial |k| [0.61 0.77 0.6  0.58 1.   0.56 0.64 0.85 0.68]  hw-asym [ 0.37 -1.17  0.8 ]
q 14 spatial |k| [0.62 0.62 0.55 0.64 1.   0.86 0.57 0.89 0.85]  hw-asym [-0.06 -0.01  0.06]
q 15 spatial |k| [0.94 0.88 0.98 0.94 1.   0.91 0.87 0.99 1.  ]  hw-asym [ 0.15 -0.08 -0.07]
k 0 spatial |k| [1.   0.65 0.49 0.67 0.49 0.41 0.55 0.43 0.37]  hw-asym [-0.11 -0.01  0.12]
k 1 spatial |k| [0.75 0.64 0.77 0.7  0.69 0.81 0.83 0.81 1.  ]  hw-asym [-0.28  0.14  0.14]
k 2 spatial |k| [0.65 0.65 0.85 0.68 0.66 0.79 0.79 0.8  1.  ]  hw-asym [ 0.07  0.04 -0.1 ]
k 3 spatial |k| [0.26 0.28 0.37 0.28 0.55 0.72 0.34 0.7  1.  ]  hw-asym [ 0.03  0.04 -0.07]
k 4 spatial |k| [0.44 0.66 0.56 0.46 1.   0.8  0.54 0.8  0.73]  hw-asym [ 0.31 -0.29 -0.03]
k 5 spatial |k| [0.3  0.32 0.41 0.29 0.31 0.6  0.32 0.53 1.  ]  hw-asym [ 0.18  0.05 -0.23]
k 6 spatial |k| [0.57 0.62 0.58 0.72 0.93 0.67 0.66 1.   0.73]  hw-asym [-0.29 -0.35  0.64]
k 7 spatial |k| [0.57 0.65 0.79 0.46 0.73 0.94 0.49 0.83 1.  ]  hw-asym [ 0.72 -0.12 -0.6 ]
k 8 spatial |k| [0.59 0.78 0.9  0.52 0.87 1.   0.52 0.69 0.82]  hw-asym [ 0.91  0.07 -0.99]
k 9 spatial |k| [0.47 0.48 0.57 0.43 0.73 0.84 0.46 0.83 1.  ]  hw-asym [ 0.26 -0.06 -0.19]
k 10 spatial |k| [0.53 0.84 0.99 0.51 0.86 1.   0.52 0.7  0.74]  hw-asym [ 1.53 -0.06 -1.47]
k 11 spatial |k| [0.53 0.64 0.66 0.52 0.9  0.99 0.51 0.91 1.  ]  hw-asym [ 0.47 -0.08 -0.4 ]
k 12 spatial |k| [0.47 0.6  0.61 0.46 0.82 0.89 0.43 0.95 1.  ]  hw-asym [ 0.68 -0.41 -0.27]
k 13 spatial |k| [0.38 0.53 0.51 0.42 0.88 0.95 0.4  0.95 1.  ]  hw-asym [ 0.55 -0.26 -0.29]
k 14 spatial |k| [0.29 0.6  0.3  0.3  1.   0.34 0.34 0.64 0.37]  hw-asym [ 0.49 -1.1   0.61]
k 15 spatial |k| [0.4  0.6  0.39 0.4  1.   0.63 0.56 0.77 0.64]  hw-asym [ 0.06 -0.82  0.76]
v 0 spatial |k| [1.   0.55 0.42 0.61 0.37 0.32 0.46 0.29 0.32]  hw-asym [-0.17  0.14  0.03]
v 1 spatial |k| [0.69 0.61 0.79 0.62 0.62 0.75 0.81 0.79 1.  ]  hw-asym [-0.06 -0.06  0.11]
v 2 spatial |k| [0.68 0.56 0.81 0.55 0.47 0.7  0.76 0.72 1.  ]  hw-asym [ 0.1  -0.08 -0.02]
v 3 spatial |k| [0.28 0.38 0.48 0.36 0.62 0.74 0.46 0.77 1.  ]  hw-asym [ 0.06 -0.06  0.  ]
v 4 spatial |k| [0.41 0.58 0.51 0.48 1.   0.85 0.44 0.84 0.76]  hw-asym [ 0.24 -0.13 -0.11]
v 5 spatial |k| [0.26 0.38 0.56 0.32 0.34 0.65 0.45 0.57 1.  ]  hw-asym [ 0.22  0.04 -0.26]
v 6 spatial |k| [0.44 0.63 0.43 0.52 0.83 0.59 0.56 1.   0.7 ]  hw-asym [-0.03 -0.74  0.77]
v 7 spatial |k| [0.35 0.51 0.57 0.32 0.66 0.76 0.38 0.89 1.  ]  hw-asym [ 0.53 -0.44 -0.09]
v 8 spatial |k| [0.38 0.87 0.9  0.38 0.89 1.   0.44 0.8  0.89]  hw-asym [ 1.34 -0.4  -0.94]
v 9 spatial |k| [0.37 0.46 0.49 0.34 0.7  0.8  0.37 0.94 1.  ]  hw-asym [ 0.35 -0.36  0.01]
v 10 spatial |k| [0.45 0.96 0.98 0.43 0.94 1.   0.43 0.81 0.83]  hw-asym [ 1.86 -0.58 -1.28]
v 11 spatial |k| [0.42 0.64 0.66 0.35 0.86 0.95 0.43 0.91 1.  ]  hw-asym [ 0.89 -0.43 -0.46]
v 12 spatial |k| [0.44 0.69 0.6  0.39 0.9  0.94 0.36 1.   1.  ]  hw-asym [ 0.98 -0.66 -0.32]
v 13 spatial |k| [0.31 0.52 0.47 0.37 0.95 1.   0.28 0.98 0.96]  hw-asym [ 0.78 -0.28 -0.49]
v 14 spatial |k| [0.18 0.5  0.23 0.14 1.   0.19 0.23 0.58 0.27]  hw-asym [ 0.61 -1.26  0.66]
v 15 spatial |k| [0.46 0.76 0.37 0.39 1.   0.7  0.53 0.91 0.61]  hw-asym [ 0.49 -1.4   0.9 ]
```

</details>

### Turn 23 · model

No pool kernel stands out alone. The block 6 transposed-looking pattern appears in both `pool_k` and `pool_v`, so it is most likely learned. Next I'll test whether q, k and v are each still paired with the right pool. For every block I'll build the 3×3 correlation matrix between each pool kernel's channel norms and each of the q, k and v row norms. A swapped q/k or k/v would put the maximum off the diagonal.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3;nh=D//96
    rn={n:np.sqrt((w[i*D:(i+1)*D].reshape(nh,96,-1)**2).sum((0,2))) for i,n in enumerate('qkv')}
    M=np.array([[c(np.linalg.norm(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27),axis=1),rn[n]) for n in 'qkv'] for p in 'qkv'])
    print(b, M.round(2).tolist(), 'diag argmax ok' if all(M[i].argmax()==i for i in range(3)) else '<<<')
```

<details><summary>Sandbox output of code run 23 (1,196 characters)</summary>

```
0 [[0.77, 0.14, 0.2], [-0.25, 0.45, -0.05], [0.12, 0.1, 0.72]] diag argmax ok
1 [[0.39, -0.06, 0.26], [-0.22, 0.64, -0.13], [0.16, 0.08, 0.8]] diag argmax ok
2 [[0.48, 0.23, 0.06], [-0.24, 0.01, 0.04], [-0.19, -0.14, 0.27]] <<<
3 [[0.36, -0.11, -0.1], [-0.17, 0.5, 0.15], [-0.23, 0.1, 0.75]] diag argmax ok
4 [[0.46, 0.05, -0.15], [0.04, 0.1, -0.09], [-0.06, -0.12, 0.4]] diag argmax ok
5 [[0.75, 0.43, 0.0], [0.37, 0.63, -0.01], [0.21, 0.35, 0.35]] <<<
6 [[0.12, 0.16, 0.11], [-0.08, 0.7, -0.08], [0.07, 0.02, 0.21]] <<<
7 [[0.69, 0.23, 0.14], [-0.2, 0.57, -0.17], [-0.08, -0.02, -0.01]] diag argmax ok
8 [[0.57, -0.01, 0.12], [-0.41, 0.51, 0.01], [0.05, -0.06, 0.55]] diag argmax ok
9 [[0.23, -0.09, 0.15], [-0.28, 0.65, 0.0], [-0.08, 0.07, 0.47]] diag argmax ok
10 [[0.13, 0.15, 0.01], [-0.28, 0.63, -0.05], [0.2, 0.03, 0.69]] <<<
11 [[0.23, 0.38, 0.49], [-0.18, 0.71, 0.02], [0.24, 0.27, 0.81]] <<<
12 [[0.4, 0.06, 0.44], [-0.29, 0.84, -0.05], [0.18, -0.02, 0.79]] <<<
13 [[0.31, 0.22, 0.28], [-0.23, 0.85, -0.02], [0.24, 0.06, 0.83]] diag argmax ok
14 [[-0.41, 0.05, 0.39], [-0.07, 0.78, 0.02], [-0.13, -0.0, 0.79]] <<<
15 [[-0.12, -0.11, 0.07], [-0.22, 0.36, -0.0], [0.05, 0.08, 0.85]] <<<
```

</details>

### Turn 24 · model

The q/k/v-to-pool correspondence is noisy but mostly diagonal column-wise, with no clean swap signature. I'll go back to block 2's MLP, the clearest scale outlier so far. I'll look at its hidden-unit row-norm distribution, how `mlp.0` rows, `mlp.0` bias and `mlp.3` columns co-vary, and compare with blocks 0, 1 and 3.

```python
import numpy as np
for b in [0,1,2,3]:
    m0=W[f'blocks.{b}.mlp.0.weight'];b0=W[f'blocks.{b}.mlp.0.bias'];m3=W[f'blocks.{b}.mlp.3.weight']
    r0=np.linalg.norm(m0,axis=1);c3=np.linalg.norm(m3,axis=0)
    print(b,'r0 pct',np.percentile(r0,[0,5,25,50,75,95,100]).round(3))
    print('  c3 pct',np.percentile(c3,[0,5,25,50,75,95,100]).round(3))
    print('  b0 pct',np.percentile(b0,[0,5,25,50,75,95,100]).round(3))
    lo=r0<np.percentile(r0,50)
    print('  low-half units: mean c3 %.3f  vs high-half %.3f ; b0 low %.3f high %.3f'%(c3[lo].mean(),c3[~lo].mean(),b0[lo].mean(),b0[~lo].mean()))
```

<details><summary>Sandbox output of code run 24 (984 characters)</summary>

```
0 r0 pct [0.066 0.142 0.767 0.881 0.977 1.162 1.427]
  c3 pct [0.02  0.034 0.823 0.941 1.052 1.331 1.637]
  b0 pct [-1.175 -0.949 -0.632 -0.485 -0.251 -0.018  0.691]
  low-half units: mean c3 0.632  vs high-half 1.058 ; b0 low -0.367 high -0.557
1 r0 pct [0.929 1.022 1.105 1.173 1.249 1.378 1.578]
  c3 pct [0.773 0.865 0.974 1.066 1.163 1.319 2.14 ]
  b0 pct [-1.933 -1.426 -0.995 -0.769 -0.553 -0.333 -0.098]
  low-half units: mean c3 1.031  vs high-half 1.130 ; b0 low -0.683 high -0.915
2 r0 pct [0.082 0.097 0.107 0.116 1.115 1.341 1.868]
  c3 pct [0.07  0.081 0.09  0.101 1.036 1.553 2.449]
  b0 pct [-1.889 -0.888 -0.424 -0.019 -0.013 -0.006  0.003]
  low-half units: mean c3 0.092  vs high-half 0.777 ; b0 low -0.015 high -0.395
3 r0 pct [1.273 1.404 1.528 1.624 1.706 1.832 2.02 ]
  c3 pct [1.116 1.209 1.3   1.388 1.53  1.725 2.655]
  b0 pct [-2.322 -1.949 -0.976 -0.76  -0.615 -0.454 -0.142]
  low-half units: mean c3 1.379  vs high-half 1.466 ; b0 low -0.735 high -1.073
```

</details>

### Turn 25 · model

Block 2's small MLP scale comes from more than half the hidden units being dead, consistently in `mlp.0` rows, `mlp.0` bias and `mlp.3` columns. That is a training artifact, not an edit. Next I'll check pool kernels for sign flips, since negating a depthwise kernel before its LayerNorm isn't cancelled. I'll compute the fraction of channels with a positive centre tap and positive sum, in each block and pool.

```python
import numpy as np
for p in 'qkv':
    s=[]
    for b in range(16):
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27)
        s.append(f"{b}:{np.mean(k[:,13]>0):.2f}/{np.mean(k.sum(1)>0):.2f}")
    print(p,' '.join(s))
# Also conv_proj, mean center filter signs
```

<details><summary>Sandbox output of code run 25 (600 characters)</summary>

```
q 0:0.53/0.47 1:0.53/0.51 2:0.50/0.52 3:0.48/0.51 4:0.52/0.50 5:0.46/0.53 6:0.55/0.60 7:0.50/0.60 8:0.43/0.54 9:0.51/0.54 10:0.45/0.55 11:0.56/0.48 12:0.54/0.50 13:0.65/0.43 14:0.69/0.66 15:0.44/0.47
k 0:0.39/0.46 1:0.48/0.48 2:0.62/0.46 3:0.57/0.59 4:0.54/0.46 5:0.45/0.48 6:0.43/0.44 7:0.55/0.58 8:0.56/0.51 9:0.54/0.55 10:0.54/0.58 11:0.48/0.51 12:0.49/0.48 13:0.52/0.48 14:0.53/0.41 15:0.57/0.57
v 0:0.52/0.57 1:0.46/0.51 2:0.46/0.50 3:0.51/0.51 4:0.54/0.54 5:0.42/0.47 6:0.56/0.50 7:0.56/0.55 8:0.44/0.41 9:0.56/0.56 10:0.43/0.51 11:0.39/0.30 12:0.36/0.44 13:0.40/0.54 14:0.55/0.41 15:0.22/0.45
```

</details>

### Turn 26 · model

Channel signs are about 50/50 everywhere, as expected from random init, so this test can't catch a sign flip. A signed pairing should pin it down, though: the kernel sum times the head-averaged qkv bias is the constant each channel feeds into the LayerNorm. I'll compute the signed correlation between kernel sums and head-averaged biases, and between kernel sums and the pool LayerNorm beta.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for i,p in enumerate('qkv'):
    s=[]
    for b in range(16):
        w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
        D=w.shape[0]//3;nh=D//96
        bm=bb[i*D:(i+1)*D].reshape(nh,96).mean(0)
        ks=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27).sum(1)
        be=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias']; g=W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight']
        s.append(f"{b}:{c(ks,bm):+.2f}/{c(ks*bm,be/np.abs(g).clip(1e-3)):+.2f}/{c(ks*bm,be):+.2f}")
    print(p,' '.join(s))
```

<details><summary>Sandbox output of code run 26 (984 characters)</summary>

```
q 0:-0.13/+0.00/-0.22 1:+0.02/+0.22/-0.01 2:+0.04/+0.31/+0.22 3:-0.12/+0.26/-0.22 4:-0.21/-0.03/+0.02 5:+0.29/+0.43/+0.10 6:-0.26/-0.01/+0.05 7:+0.44/-0.43/-0.47 8:+0.05/+0.37/-0.07 9:+0.36/+0.33/+0.34 10:+0.55/+0.40/+0.15 11:-0.61/-0.19/-0.20 12:-0.71/+0.57/+0.20 13:-0.47/+0.95/+0.52 14:+0.07/+0.70/+0.17 15:+0.08/-0.03/-0.05
k 0:-0.05/+0.01/+0.13 1:+0.12/+0.06/+0.41 2:-0.03/+0.03/+0.20 3:-0.05/+0.42/+0.48 4:-0.05/+0.02/+0.51 5:+0.12/+0.37/+0.46 6:+0.05/-0.02/+0.01 7:+0.05/-0.02/-0.04 8:-0.05/+0.27/+0.33 9:-0.18/+0.13/+0.32 10:-0.13/-0.03/+0.01 11:+0.06/-0.09/-0.18 12:-0.07/-0.01/-0.01 13:+0.12/-0.06/-0.03 14:+0.12/+0.08/+0.17 15:+0.01/-0.07/-0.05
v 0:+0.18/-0.20/-0.39 1:-0.02/+0.02/+0.12 2:+0.24/-0.07/+0.42 3:+0.19/-0.62/-0.24 4:+0.15/+0.18/+0.18 5:-0.50/+0.99/+0.13 6:-0.14/-0.13/-0.09 7:+0.31/-0.36/+0.02 8:+0.03/+0.08/-0.06 9:+0.44/-0.99/-0.54 10:-0.43/-0.94/-0.66 11:+0.61/-0.94/-0.31 12:+0.84/-1.00/-0.95 13:+0.80/-1.00/-0.91 14:+0.79/-0.76/-0.01 15:-0.22/-0.97/-0.12
```

</details>

### Turn 27 · model

This is the first sharp anomaly. For `pool_v`, the correlation between the pooled bias constant (kernel sum × v-bias) and the LayerNorm beta/|gamma| is about −1.00 in blocks 9–13 and 15. That means beta was learned to cancel the constant. Block 5 is +0.99, the exact opposite sign. I'll inspect the dominant channels in block 5 against blocks 9 and 12, to see which of kernel, v-bias, gamma or beta carries the flip.

```python
import numpy as np
for b in [5,9,12,13]:
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3;nh=D//96
    bv=bb[2*D:3*D].reshape(nh,96); bm=bv.mean(0)
    k=W[f'blocks.{b}.attn.pool_v.pool.weight'].reshape(96,27); ks=k.sum(1)
    be=W[f'blocks.{b}.attn.pool_v.norm_act.0.bias']; g=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']
    idx=np.argsort(-np.abs(ks*bm))[:8]
    print('block',b)
    for i in idx:
        print(f"  ch{i:2d} ks {ks[i]:+.3f} bv per head {bv[:,i].round(2)} g {g[i]:+.3f} be {be[i]:+.3f}")
```

<details><summary>Sandbox output of code run 27 (2,374 characters)</summary>

```
block 5
  ch64 ks +2.239 bv per head [-2.21 -1.89 -2.46 -2.57] g -0.011 be -0.235
  ch48 ks -0.996 bv per head [-0.69  0.3  -0.65  0.04] g +0.802 be -0.527
  ch44 ks +1.110 bv per head [ 0.08 -0.34  0.12 -0.33] g +0.580 be -0.034
  ch35 ks +0.566 bv per head [-0.   -0.27 -0.28 -0.02] g +0.990 be +0.116
  ch17 ks -0.342 bv per head [-0.31 -0.17 -0.12 -0.16] g +0.706 be -0.083
  ch20 ks -0.498 bv per head [-0.02 -0.02 -0.01 -0.45] g +1.091 be -0.028
  ch33 ks -0.619 bv per head [-0.02  0.12  0.23  0.04] g +0.884 be -0.073
  ch89 ks -0.081 bv per head [-0.14 -0.76 -1.14 -0.81] g +0.823 be -0.001
block 9
  ch77 ks +3.913 bv per head [2.19 2.23 1.81 1.47] g +0.076 be -0.459
  ch 2 ks +1.855 bv per head [-1.78 -0.67 -0.02 -1.21] g +0.339 be +0.526
  ch51 ks +1.041 bv per head [-0.33 -0.23 -0.05  0.07] g +0.763 be +0.074
  ch37 ks +0.708 bv per head [ 0.68 -0.71 -0.45 -0.2 ] g +1.243 be -0.429
  ch 4 ks -0.917 bv per head [0.03 0.34 0.02 0.  ] g +0.674 be +0.007
  ch61 ks -0.767 bv per head [-0.09 -0.02  0.22  0.22] g +1.284 be +0.081
  ch41 ks +1.014 bv per head [-0.1   0.09 -0.19 -0.05] g +0.763 be +0.086
  ch52 ks +1.005 bv per head [ 0.16 -0.02  0.01  0.05] g +0.906 be +0.055
block 12
  ch52 ks +3.478 bv per head [2.04 2.05 2.21 1.98] g +0.243 be -1.152
  ch76 ks -0.316 bv per head [0.08 0.15 0.02 0.05] g +2.069 be +0.154
  ch70 ks -0.432 bv per head [0.09 0.01 0.04 0.06] g +1.771 be +0.124
  ch 7 ks -0.220 bv per head [-0.11 -0.06  0.01 -0.08] g +2.503 be +0.179
  ch49 ks -0.243 bv per head [-0.02 -0.02 -0.17 -0.02] g +1.984 be +0.101
  ch 2 ks +0.559 bv per head [0.   0.02 0.04 0.04] g +1.535 be +0.106
  ch59 ks +0.458 bv per head [-0.02 -0.06 -0.   -0.02] g +1.958 be +0.149
  ch11 ks -0.293 bv per head [-0.04 -0.13 -0.06  0.06] g +1.788 be +0.123
block 13
  ch70 ks -3.087 bv per head [-1.22 -1.39 -1.51 -1.64] g +0.229 be -0.936
  ch42 ks -0.746 bv per head [ 0.15  0.11  0.01 -0.07] g +1.608 be +0.028
  ch51 ks +0.408 bv per head [-0.02 -0.03 -0.14 -0.04] g +1.917 be +0.096
  ch44 ks -0.552 bv per head [-0.16 -0.06  0.02  0.04] g +1.676 be +0.142
  ch36 ks +0.153 bv per head [-0.15 -0.18 -0.04 -0.05] g +1.426 be +0.207
  ch61 ks +0.932 bv per head [ 0.1  -0.08 -0.07  0.11] g +1.565 be +0.158
  ch14 ks -0.083 bv per head [0.23 0.07 0.13 0.06] g +2.469 be +0.209
  ch47 ks +0.286 bv per head [ 0.03 -0.09 -0.1   0.02] g +1.505 be +0.069
```

</details>

### Turn 28 · model

That ±1 correlation is a false alarm: it is driven entirely by a single attention-sink channel with near-zero gamma (block 5 ch64, g = −0.011). In all four blocks beta is simply negative there. I'll now check whether any spatial `rel_pos` table is rolled. Each table's row-norm profile should peak at the zero-offset index implied by that block's strides.

```python
import numpy as np
for b in range(15):
    for n in 'hw':
        r=W[f'blocks.{b}.attn.rel_pos_{n}']
        rn=np.linalg.norm(r,axis=1)
        print(b,n,len(r),'argmax',rn.argmax(), rn.round(2).tolist() if len(r)<=55 else rn[:16].round(2).tolist())
```

<details><summary>Sandbox output of code run 28 (17,464 characters)</summary>

```
0 h 111 argmax 0 [1.2400000095367432, 0.7200000286102295, 0.7099999785423279, 0.6600000262260437, 0.6600000262260437, 0.5400000214576721, 0.6100000143051147, 0.6600000262260437, 1.0800000429153442, 0.550000011920929, 0.5400000214576721, 0.5699999928474426, 0.7099999785423279, 0.6200000047683716, 0.5899999737739563, 0.5199999809265137]
0 w 111 argmax 0 [1.6100000143051147, 0.6000000238418579, 0.7099999785423279, 0.6399999856948853, 0.6600000262260437, 0.6000000238418579, 0.6899999976158142, 0.6100000143051147, 1.0700000524520874, 0.6200000047683716, 0.5400000214576721, 0.6299999952316284, 0.5099999904632568, 0.5799999833106995, 0.49000000953674316, 0.550000011920929]
1 h 55 argmax 3 [0.8500000238418579, 1.149999976158142, 0.699999988079071, 1.2000000476837158, 0.7300000190734863, 1.059999942779541, 0.7099999785423279, 0.8799999952316284, 0.8100000023841858, 0.8799999952316284, 0.5600000023841858, 0.7599999904632568, 0.5899999737739563, 0.8100000023841858, 0.7099999785423279, 0.6600000262260437, 0.5899999737739563, 0.699999988079071, 0.5400000214576721, 0.5600000023841858, 0.5199999809265137, 0.5600000023841858, 0.7300000190734863, 0.6200000047683716, 0.6899999976158142, 0.8199999928474426, 0.8399999737739563, 0.8700000047683716, 0.8199999928474426, 0.8799999952316284, 0.7099999785423279, 0.6899999976158142, 0.5600000023841858, 0.6800000071525574, 0.5600000023841858, 0.7099999785423279, 0.6899999976158142, 0.7300000190734863, 0.7400000095367432, 0.9100000262260437, 0.9100000262260437, 0.9800000190734863, 0.7599999904632568, 0.8500000238418579, 0.7799999713897705, 0.7400000095367432, 0.7300000190734863, 0.7799999713897705, 0.6499999761581421, 0.8700000047683716, 0.6600000262260437, 0.7200000286102295, 0.6700000166893005, 1.0, 0.0]
1 w 55 argmax 26 [0.8500000238418579, 0.7099999785423279, 0.8199999928474426, 0.7400000095367432, 0.699999988079071, 0.6700000166893005, 0.7200000286102295, 0.8600000143051147, 0.7200000286102295, 0.7900000214576721, 0.6499999761581421, 0.7400000095367432, 0.5799999833106995, 0.5299999713897705, 0.5699999928474426, 0.5699999928474426, 0.6100000143051147, 0.5699999928474426, 0.6600000262260437, 0.5899999737739563, 0.5899999737739563, 0.47999998927116394, 0.6499999761581421, 0.6600000262260437, 0.7400000095367432, 0.7799999713897705, 0.9800000190734863, 0.7900000214576721, 0.7400000095367432, 0.5799999833106995, 0.4699999988079071, 0.5299999713897705, 0.5600000023841858, 0.5099999904632568, 0.550000011920929, 0.5699999928474426, 0.6899999976158142, 0.6399999856948853, 0.6800000071525574, 0.6600000262260437, 0.7099999785423279, 0.8500000238418579, 0.7200000286102295, 0.8799999952316284, 0.7200000286102295, 0.8299999833106995, 0.5899999737739563, 0.75, 0.6200000047683716, 0.800000011920929, 0.7300000190734863, 0.7699999809265137, 0.8799999952316284, 0.75, 0.0]
2 h 55 argmax 47 [1.0199999809265137, 1.059999942779541, 0.949999988079071, 1.1799999475479126, 1.059999942779541, 0.949999988079071, 0.8799999952316284, 0.8799999952316284, 1.0199999809265137, 0.75, 0.949999988079071, 0.7699999809265137, 1.0, 0.6700000166893005, 0.7599999904632568, 0.699999988079071, 0.8799999952316284, 0.6899999976158142, 0.8100000023841858, 0.7099999785423279, 0.8299999833106995, 0.8100000023841858, 0.8899999856948853, 0.8299999833106995, 1.0499999523162842, 0.6800000071525574, 0.9599999785423279, 0.6200000047683716, 0.8999999761581421, 0.7900000214576721, 0.7599999904632568, 0.7699999809265137, 0.8399999737739563, 0.7799999713897705, 0.7699999809265137, 0.800000011920929, 0.7300000190734863, 0.8199999928474426, 0.800000011920929, 0.8399999737739563, 0.7300000190734863, 0.8299999833106995, 0.6800000071525574, 1.0099999904632568, 0.8100000023841858, 1.159999966621399, 0.7599999904632568, 1.2899999618530273, 0.9300000071525574, 0.800000011920929, 1.0499999523162842, 1.2699999809265137, 0.0, 0.0, 0.0]
2 w 55 argmax 51 [1.0199999809265137, 0.9700000286102295, 0.9300000071525574, 0.8600000143051147, 0.8799999952316284, 0.8100000023841858, 0.8299999833106995, 0.75, 0.7799999713897705, 0.699999988079071, 0.6800000071525574, 0.6800000071525574, 0.8799999952316284, 0.7400000095367432, 0.7300000190734863, 0.6399999856948853, 0.8199999928474426, 0.7200000286102295, 0.8199999928474426, 0.7400000095367432, 0.8600000143051147, 0.75, 0.800000011920929, 0.8199999928474426, 0.9200000166893005, 0.6200000047683716, 0.9100000262260437, 0.6200000047683716, 0.8799999952316284, 0.7200000286102295, 0.8700000047683716, 0.6299999952316284, 0.8600000143051147, 0.6499999761581421, 0.7200000286102295, 0.7200000286102295, 0.7300000190734863, 0.7699999809265137, 0.6600000262260437, 0.75, 0.8199999928474426, 0.699999988079071, 0.6899999976158142, 0.9200000166893005, 0.6800000071525574, 0.9100000262260437, 0.7699999809265137, 1.0700000524520874, 0.9100000262260437, 0.8299999833106995, 1.0099999904632568, 1.1699999570846558, 0.0, 0.0, 0.0]
3 h 27 argmax 22 [1.2300000190734863, 1.850000023841858, 1.7999999523162842, 1.850000023841858, 1.649999976158142, 1.6699999570846558, 1.5700000524520874, 1.5099999904632568, 1.2999999523162842, 1.190000057220459, 1.1799999475479126, 1.090000033378601, 1.2599999904632568, 1.8200000524520874, 1.6100000143051147, 1.159999966621399, 1.159999966621399, 1.3799999952316284, 1.5800000429153442, 1.600000023841858, 1.809999942779541, 1.899999976158142, 1.9800000190734863, 1.7799999713897705, 1.690000057220459, 1.7400000095367432, 1.409999966621399]
3 w 27 argmax 13 [1.1399999856948853, 1.409999966621399, 1.559999942779541, 1.159999966621399, 1.1799999475479126, 1.340000033378601, 1.4600000381469727, 1.4500000476837158, 1.440000057220459, 1.4199999570846558, 1.3600000143051147, 1.2200000286102295, 1.2300000190734863, 1.7999999523162842, 1.3700000047683716, 1.1200000047683716, 1.2200000286102295, 1.3600000143051147, 1.440000057220459, 1.2999999523162842, 1.3300000429153442, 1.2100000381469727, 1.159999966621399, 1.1200000047683716, 1.2899999618530273, 1.2100000381469727, 1.2899999618530273]
4 h 27 argmax 11 [1.2300000190734863, 1.2100000381469727, 1.090000033378601, 1.090000033378601, 1.0199999809265137, 0.949999988079071, 1.059999942779541, 1.059999942779541, 0.9700000286102295, 1.0, 1.0199999809265137, 1.340000033378601, 1.340000033378601, 1.25, 1.159999966621399, 1.0, 1.2000000476837158, 0.9200000166893005, 1.059999942779541, 1.0399999618530273, 1.0199999809265137, 1.0399999618530273, 1.1799999475479126, 1.2699999809265137, 1.1100000143051147, 1.0399999618530273, 0.0]
4 w 27 argmax 12 [1.0800000429153442, 0.949999988079071, 1.2200000286102295, 0.8399999737739563, 0.9599999785423279, 0.8399999737739563, 0.8799999952316284, 0.9300000071525574, 0.9800000190734863, 1.1799999475479126, 1.25, 1.3700000047683716, 1.409999966621399, 1.2599999904632568, 1.2899999618530273, 1.0099999904632568, 1.149999976158142, 0.8799999952316284, 0.9700000286102295, 0.8899999856948853, 1.0299999713897705, 0.7799999713897705, 0.9599999785423279, 1.0099999904632568, 1.0700000524520874, 1.090000033378601, 0.0]
5 h 27 argmax 21 [1.440000057220459, 1.6299999952316284, 1.7100000381469727, 1.690000057220459, 1.690000057220459, 1.5099999904632568, 1.4900000095367432, 1.4800000190734863, 1.4199999570846558, 1.4500000476837158, 1.3899999856948853, 1.4700000286102295, 1.3600000143051147, 1.3899999856948853, 1.059999942779541, 1.25, 1.2999999523162842, 1.4800000190734863, 1.600000023841858, 1.7400000095367432, 1.7999999523162842, 1.9900000095367432, 1.690000057220459, 1.7899999618530273, 1.6799999475479126, 1.7200000286102295, 0.0]
5 w 27 argmax 13 [1.2400000095367432, 1.0399999618530273, 1.090000033378601, 1.0, 0.9800000190734863, 1.190000057220459, 1.2799999713897705, 1.3300000429153442, 1.350000023841858, 1.409999966621399, 1.309999942779541, 1.4700000286102295, 1.399999976158142, 1.7400000095367432, 1.309999942779541, 1.2000000476837158, 1.190000057220459, 1.2100000381469727, 1.3799999952316284, 1.4299999475479126, 1.3300000429153442, 1.2699999809265137, 1.2200000286102295, 1.1799999475479126, 1.0499999523162842, 1.3300000429153442, 0.0]
6 h 27 argmax 12 [1.5800000429153442, 1.3700000047683716, 1.5199999809265137, 1.3700000047683716, 1.4800000190734863, 1.2999999523162842, 1.3300000429153442, 1.2799999713897705, 1.149999976158142, 1.190000057220459, 1.4700000286102295, 1.6699999570846558, 1.7400000095367432, 1.5700000524520874, 1.399999976158142, 1.3799999952316284, 1.3300000429153442, 1.2999999523162842, 1.5499999523162842, 1.4700000286102295, 1.4299999475479126, 1.4800000190734863, 1.2799999713897705, 1.2799999713897705, 1.350000023841858, 1.3700000047683716, 0.0]
6 w 27 argmax 12 [1.4900000095367432, 1.3700000047683716, 1.159999966621399, 1.2899999618530273, 1.2100000381469727, 1.350000023841858, 1.3200000524520874, 1.4299999475479126, 1.350000023841858, 1.5099999904632568, 1.4800000190734863, 1.659999966621399, 1.8700000047683716, 1.5499999523162842, 1.6100000143051147, 1.5, 1.4700000286102295, 1.3300000429153442, 1.5, 1.2100000381469727, 1.2300000190734863, 1.0700000524520874, 1.2200000286102295, 1.2300000190734863, 1.350000023841858, 1.2599999904632568, 0.0]
7 h 27 argmax 14 [1.440000057220459, 1.4700000286102295, 1.2999999523162842, 1.1100000143051147, 1.2300000190734863, 1.0, 1.0499999523162842, 1.1799999475479126, 1.1799999475479126, 1.2799999713897705, 1.2100000381469727, 1.5199999809265137, 1.75, 1.9500000476837158, 2.009999990463257, 1.7200000286102295, 1.7799999713897705, 1.350000023841858, 1.3799999952316284, 1.2899999618530273, 1.340000033378601, 1.2999999523162842, 1.3600000143051147, 1.3700000047683716, 1.2899999618530273, 1.409999966621399, 0.0]
7 w 27 argmax 12 [1.3200000524520874, 1.149999976158142, 1.5199999809265137, 1.409999966621399, 1.2400000095367432, 1.2899999618530273, 1.2899999618530273, 1.409999966621399, 1.4299999475479126, 1.4199999570846558, 1.5700000524520874, 1.7599999904632568, 1.940000057220459, 1.7799999713897705, 1.7799999713897705, 1.5199999809265137, 1.5399999618530273, 1.6100000143051147, 1.600000023841858, 1.4500000476837158, 1.4600000381469727, 1.2400000095367432, 1.4500000476837158, 1.409999966621399, 1.350000023841858, 1.2200000286102295, 0.0]
8 h 27 argmax 0 [1.7799999713897705, 1.559999942779541, 1.7100000381469727, 1.600000023841858, 1.4600000381469727, 1.2899999618530273, 1.3899999856948853, 1.3899999856948853, 1.340000033378601, 1.3300000429153442, 1.440000057220459, 1.2599999904632568, 1.3200000524520874, 1.2000000476837158, 1.1100000143051147, 1.0499999523162842, 1.149999976158142, 1.100000023841858, 1.0499999523162842, 1.0800000429153442, 1.3700000047683716, 1.4900000095367432, 1.5700000524520874, 1.4299999475479126, 1.5199999809265137, 1.649999976158142, 0.0]
8 w 27 argmax 0 [1.6100000143051147, 1.3300000429153442, 1.4600000381469727, 1.350000023841858, 1.2400000095367432, 1.159999966621399, 1.190000057220459, 1.3899999856948853, 1.2599999904632568, 1.2599999904632568, 1.340000033378601, 1.5700000524520874, 1.5499999523162842, 1.6100000143051147, 1.5, 1.3899999856948853, 1.4600000381469727, 1.1699999570846558, 1.2799999713897705, 1.2599999904632568, 1.309999942779541, 1.0199999809265137, 1.3300000429153442, 1.2000000476837158, 1.1799999475479126, 1.2100000381469727, 0.0]
9 h 27 argmax 12 [1.3600000143051147, 1.2000000476837158, 1.1799999475479126, 1.1399999856948853, 1.149999976158142, 1.1399999856948853, 0.9100000262260437, 0.9599999785423279, 1.159999966621399, 1.149999976158142, 1.3700000047683716, 1.3600000143051147, 1.5800000429153442, 1.4600000381469727, 1.2999999523162842, 1.1699999570846558, 1.149999976158142, 0.949999988079071, 1.159999966621399, 1.090000033378601, 1.090000033378601, 1.059999942779541, 1.090000033378601, 1.2300000190734863, 1.25, 1.2999999523162842, 0.0]
9 w 27 argmax 13 [1.2699999809265137, 1.2599999904632568, 1.3200000524520874, 1.2699999809265137, 1.350000023841858, 1.159999966621399, 1.1299999952316284, 1.159999966621399, 1.0399999618530273, 1.0800000429153442, 1.059999942779541, 1.1399999856948853, 1.340000033378601, 1.4199999570846558, 1.2200000286102295, 1.0199999809265137, 1.1299999952316284, 1.090000033378601, 1.1799999475479126, 1.059999942779541, 1.100000023841858, 1.1200000047683716, 1.159999966621399, 1.1699999570846558, 1.2400000095367432, 1.2699999809265137, 0.0]
10 h 27 argmax 11 [1.1299999952316284, 1.5399999618530273, 1.5399999618530273, 1.350000023841858, 1.4900000095367432, 1.4299999475479126, 1.399999976158142, 1.4700000286102295, 1.4800000190734863, 1.5199999809265137, 1.5399999618530273, 1.5800000429153442, 1.3600000143051147, 1.2799999713897705, 1.159999966621399, 1.0299999713897705, 1.059999942779541, 0.9800000190734863, 1.0299999713897705, 1.149999976158142, 1.0700000524520874, 1.0499999523162842, 1.25, 1.159999966621399, 1.2799999713897705, 1.4600000381469727, 0.0]
10 w 27 argmax 25 [1.3700000047683716, 1.4700000286102295, 1.4900000095367432, 1.1699999570846558, 1.2300000190734863, 1.2799999713897705, 0.9900000095367432, 0.8899999856948853, 0.8799999952316284, 0.8500000238418579, 0.949999988079071, 0.9900000095367432, 1.190000057220459, 1.2300000190734863, 0.9100000262260437, 1.1399999856948853, 1.0399999618530273, 0.9100000262260437, 1.0199999809265137, 0.9599999785423279, 1.190000057220459, 1.2999999523162842, 1.3200000524520874, 1.600000023841858, 1.3700000047683716, 1.659999966621399, 0.0]
11 h 27 argmax 14 [0.8100000023841858, 0.9100000262260437, 0.75, 0.7799999713897705, 0.800000011920929, 0.9100000262260437, 0.949999988079071, 0.9300000071525574, 0.9200000166893005, 0.949999988079071, 0.9800000190734863, 0.9300000071525574, 0.9800000190734863, 0.8600000143051147, 1.0700000524520874, 0.949999988079071, 1.0299999713897705, 0.8799999952316284, 0.7799999713897705, 0.6800000071525574, 0.8100000023841858, 0.7900000214576721, 0.7599999904632568, 0.8700000047683716, 0.75, 0.9399999976158142, 0.0]
11 w 27 argmax 13 [1.5199999809265137, 1.4900000095367432, 1.1200000047683716, 1.1100000143051147, 0.9200000166893005, 1.100000023841858, 0.7699999809265137, 0.8500000238418579, 0.7400000095367432, 0.8600000143051147, 0.9900000095367432, 1.1399999856948853, 1.559999942779541, 1.6200000047683716, 1.2400000095367432, 1.1399999856948853, 0.9800000190734863, 0.7099999785423279, 0.8899999856948853, 0.8100000023841858, 0.8999999761581421, 1.0299999713897705, 1.0, 1.100000023841858, 1.309999942779541, 1.1699999570846558, 0.0]
12 h 27 argmax 13 [1.059999942779541, 0.8999999761581421, 0.8999999761581421, 0.7400000095367432, 0.7400000095367432, 0.8799999952316284, 0.8199999928474426, 0.8399999737739563, 0.8299999833106995, 1.1200000047683716, 1.1100000143051147, 1.0199999809265137, 1.090000033378601, 1.149999976158142, 1.0099999904632568, 1.0800000429153442, 0.9300000071525574, 0.7300000190734863, 0.9200000166893005, 0.800000011920929, 0.8299999833106995, 0.9200000166893005, 0.7300000190734863, 0.8299999833106995, 0.9200000166893005, 1.0, 0.0]
12 w 27 argmax 13 [1.1200000047683716, 0.8899999856948853, 0.8100000023841858, 0.6899999976158142, 0.800000011920929, 0.800000011920929, 0.8600000143051147, 0.8199999928474426, 0.75, 0.7099999785423279, 0.8600000143051147, 1.0199999809265137, 1.090000033378601, 1.3899999856948853, 1.0499999523162842, 0.8100000023841858, 0.7799999713897705, 0.7300000190734863, 0.6499999761581421, 0.8399999737739563, 0.8500000238418579, 1.0, 0.8100000023841858, 0.9399999976158142, 0.7099999785423279, 1.0, 0.0]
13 h 27 argmax 4 [0.8299999833106995, 0.8999999761581421, 0.8399999737739563, 0.9800000190734863, 1.0299999713897705, 0.8500000238418579, 0.8500000238418579, 0.9800000190734863, 0.7799999713897705, 0.8500000238418579, 0.8199999928474426, 0.9100000262260437, 0.8999999761581421, 1.0099999904632568, 0.8500000238418579, 0.9700000286102295, 0.8700000047683716, 0.800000011920929, 0.6600000262260437, 0.9300000071525574, 0.8299999833106995, 0.9599999785423279, 0.8799999952316284, 0.9300000071525574, 0.8399999737739563, 0.9800000190734863, 0.0]
13 w 27 argmax 1 [0.75, 1.2400000095367432, 1.059999942779541, 0.949999988079071, 0.9599999785423279, 0.8799999952316284, 0.699999988079071, 0.7900000214576721, 0.6899999976158142, 0.8500000238418579, 0.699999988079071, 0.8600000143051147, 0.9900000095367432, 0.8399999737739563, 0.7300000190734863, 0.8399999737739563, 0.7099999785423279, 0.75, 0.8999999761581421, 0.7200000286102295, 0.7200000286102295, 1.0099999904632568, 0.7599999904632568, 0.8299999833106995, 0.8100000023841858, 0.9599999785423279, 0.0]
14 h 27 argmax 25 [1.0700000524520874, 0.8600000143051147, 1.2000000476837158, 0.9599999785423279, 1.0399999618530273, 0.9599999785423279, 0.9399999976158142, 0.8700000047683716, 1.0199999809265137, 0.9399999976158142, 0.9200000166893005, 0.7900000214576721, 1.0299999713897705, 0.9599999785423279, 0.8600000143051147, 0.8600000143051147, 0.9100000262260437, 1.059999942779541, 1.059999942779541, 1.1100000143051147, 0.9800000190734863, 1.0, 0.9100000262260437, 0.9900000095367432, 1.0, 1.3200000524520874, 0.0]
14 w 27 argmax 13 [1.149999976158142, 0.9599999785423279, 1.1299999952316284, 0.9599999785423279, 0.9599999785423279, 0.9399999976158142, 0.9200000166893005, 0.7300000190734863, 0.8199999928474426, 0.8199999928474426, 0.8500000238418579, 1.0199999809265137, 1.2300000190734863, 1.350000023841858, 0.9900000095367432, 0.8999999761581421, 0.75, 0.8999999761581421, 0.7200000286102295, 0.8199999928474426, 0.8399999737739563, 0.8700000047683716, 0.7099999785423279, 1.1299999952316284, 1.0199999809265137, 1.350000023841858, 0.0]
```

</details>

### Turn 29 · model

The tables look plausibly oriented: zero-offset peaks or broad patterns, with only the architecturally unused last rows near zero. Next I'll check channel alignment of the `rel_pos` tables. All three tables dot into the same 96 q channels, so their per-channel column norms should correlate with each other and with the q-pool LayerNorm gain. A permuted or swapped table would break that.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(15):
    H=W[f'blocks.{b}.attn.rel_pos_h'];Wt=W[f'blocks.{b}.attn.rel_pos_w'];T=W[f'blocks.{b}.attn.rel_pos_t']
    ch=np.linalg.norm(H,axis=0);cw=np.linalg.norm(Wt,axis=0);ct=np.linalg.norm(T,axis=0)
    gq=np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.weight']); gk=np.abs(W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'])
    print(f"{b:2d} h~w {c(ch,cw):+.2f} h~t {c(ch,ct):+.2f} w~t {c(cw,ct):+.2f} | h~gq {c(ch,gq):+.2f} w~gq {c(cw,gq):+.2f} t~gq {c(ct,gq):+.2f} | h~gk {c(ch,gk):+.2f} w~gk {c(cw,gk):+.2f} t~gk {c(ct,gk):+.2f}")
```

<details><summary>Sandbox output of code run 29 (1,545 characters)</summary>

```
 0 h~w +0.90 h~t +0.64 w~t +0.60 | h~gq -0.60 w~gq -0.61 t~gq -0.45 | h~gk +0.44 w~gk +0.38 t~gk +0.59
 1 h~w +0.47 h~t +0.18 w~t +0.23 | h~gq -0.08 w~gq -0.01 t~gq -0.39 | h~gk +0.20 w~gk +0.15 t~gk -0.16
 2 h~w +0.37 h~t +0.29 w~t +0.31 | h~gq -0.48 w~gq -0.33 t~gq -0.50 | h~gk +0.29 w~gk +0.25 t~gk +0.68
 3 h~w +0.46 h~t +0.02 w~t +0.11 | h~gq -0.36 w~gq -0.06 t~gq -0.16 | h~gk -0.07 w~gk -0.18 t~gk -0.13
 4 h~w +0.05 h~t +0.19 w~t +0.02 | h~gq -0.32 w~gq -0.18 t~gq -0.29 | h~gk -0.05 w~gk -0.13 t~gk +0.07
 5 h~w +0.19 h~t +0.10 w~t +0.01 | h~gq -0.32 w~gq -0.22 t~gq -0.15 | h~gk +0.00 w~gk -0.01 t~gk -0.25
 6 h~w +0.24 h~t +0.04 w~t +0.11 | h~gq -0.41 w~gq -0.29 t~gq -0.25 | h~gk +0.11 w~gk +0.06 t~gk +0.21
 7 h~w +0.38 h~t +0.00 w~t -0.06 | h~gq -0.33 w~gq -0.34 t~gq -0.29 | h~gk +0.14 w~gk +0.17 t~gk +0.22
 8 h~w +0.01 h~t +0.10 w~t -0.00 | h~gq -0.26 w~gq -0.13 t~gq -0.25 | h~gk +0.30 w~gk +0.13 t~gk +0.04
 9 h~w -0.02 h~t -0.07 w~t +0.06 | h~gq -0.22 w~gq -0.16 t~gq -0.25 | h~gk +0.20 w~gk +0.01 t~gk -0.17
10 h~w +0.33 h~t -0.01 w~t +0.08 | h~gq -0.20 w~gq -0.19 t~gq -0.31 | h~gk +0.23 w~gk +0.22 t~gk +0.11
11 h~w +0.20 h~t +0.11 w~t +0.17 | h~gq -0.18 w~gq -0.05 t~gq -0.27 | h~gk -0.30 w~gk -0.07 t~gk -0.04
12 h~w +0.63 h~t +0.17 w~t +0.40 | h~gq -0.21 w~gq -0.04 t~gq -0.03 | h~gk -0.11 w~gk -0.21 t~gk -0.14
13 h~w +0.26 h~t +0.23 w~t +0.31 | h~gq -0.06 w~gq -0.20 t~gq -0.13 | h~gk -0.07 w~gk -0.12 t~gk -0.13
14 h~w +0.55 h~t +0.56 w~t +0.50 | h~gq +0.11 w~gq +0.12 t~gq -0.01 | h~gk -0.21 w~gk -0.26 t~gk -0.26
```

</details>

### Turn 30 · model

The `rel_pos` channels are consistently anti-aligned with the q-pool gain in every block, so the tables aren't permuted. One remaining irregularity is block 14's `pool_q`. It is the only block where q-kernel channel norms anti-correlate with q-row norms (−0.41), and it has three oversized kernel channels (20, 58, 62). I'll examine those channels and their q-side parameters.

```python
import numpy as np
b=14
k=W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,27)
kn=np.linalg.norm(k,axis=1)
w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias'];D=w.shape[0]//3;nh=8
rn=np.sqrt((w[:D].reshape(nh,96,-1)**2).sum((0,2)))
bq=bb[:D].reshape(nh,96)
g=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'];be=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias']
o=np.argsort(-kn)[:8]
for i in o: print(i,'kn %.2f rn %.2f g %.3f be %.3f'%(kn[i],rn[i],g[i],be[i]),'bq',bq[:,i].round(2),'k',k[i].reshape(3,3,3)[1].round(2).ravel())
print('kn pct',np.percentile(kn,[5,50,95]).round(3))
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
m=kn<0.6
print('corr without big', c(kn[m],rn[m]))
```

<details><summary>Sandbox output of code run 30 (1,201 characters)</summary>

```
20 kn 1.76 rn 3.96 g 0.109 be -0.025 bq [ 0.19  0.1   0.31 -0.03  0.01  0.17  0.02  0.16] k [0.2  0.37 0.28 0.26 0.97 0.71 0.17 0.71 0.51]
62 kn 1.51 rn 4.18 g 0.099 be 0.049 bq [ 0.02  0.08  0.22  0.1  -0.08 -0.02 -0.43 -0.08] k [0.19 0.36 0.27 0.25 0.82 0.6  0.21 0.61 0.42]
58 kn 1.14 rn 4.10 g 0.128 be 0.038 bq [-0.16  0.21 -0.15 -0.11  0.8  -0.27 -0.36 -0.6 ] k [0.03 0.25 0.17 0.13 0.64 0.49 0.11 0.48 0.32]
66 kn 1.06 rn 4.87 g -0.024 be -0.546 bq [-1.02 -1.64 -1.55 -1.14 -1.77 -1.02 -0.98 -1.2 ] k [0.11 0.28 0.23 0.24 0.45 0.35 0.21 0.39 0.35]
36 kn 1.02 rn 4.44 g 0.088 be 0.032 bq [ 0.56  0.07  0.06  0.7   0.22 -1.47 -0.49 -1.25] k [ 0.01 -0.21 -0.12 -0.1  -0.6  -0.43 -0.11 -0.46 -0.31]
53 kn 0.85 rn 3.96 g 0.151 be -0.054 bq [ 0.54 -1.29  0.45  0.14 -0.96  0.5   0.2   0.09] k [-0.05 -0.18 -0.14 -0.06 -0.47 -0.35 -0.14 -0.38 -0.28]
56 kn 0.82 rn 4.10 g 0.132 be -0.035 bq [-0.28 -0.16  0.04 -0.09 -0.14  0.39 -0.58  0.  ] k [0.13 0.21 0.2  0.17 0.41 0.32 0.11 0.3  0.2 ]
80 kn 0.75 rn 4.17 g 0.163 be -0.055 bq [-0.08 -0.37  0.3   0.09  0.19  0.12  0.11 -0.24] k [-0.03 -0.11 -0.11 -0.11 -0.38 -0.31 -0.13 -0.35 -0.25]
kn pct [0.119 0.19  0.892]
corr without big -0.2414317980254827
```

</details>

### Turn 31 · model

Block 14's large q-kernel channels are learned compensation: each pairs with a tiny LayerNorm gamma. So that's natural. One detail from the original summary stands out, though. `blocks.0.attn.qkv.bias` has a minimum printed as exactly −3, which could indicate clipping. I'll scan every tensor for repeated extreme values and look at that minimum precisely.

```python
import numpy as np
for k,v in W.items():
    f=v.ravel()
    mn,mx=f.min(),f.max()
    nmn=(f==mn).sum(); nmx=(f==mx).sum()
    if nmn>1 or nmx>1 or float(mn).is_integer() or float(mx).is_integer():
        print(k,v.shape,'min',mn,nmn,'max',mx,nmx)
f=W['blocks.0.attn.qkv.bias']; print(repr(f.min()), np.argmin(f), np.sort(f)[:5])
```

<details><summary>Sandbox output of code run 31 (83 characters)</summary>

```
np.float32(-3.000214) 122 [-3.000214  -1.6529684 -1.3056229 -1.2898693 -1.0088143]
```

</details>

### Turn 32 · model

No clipping; the −3.0002 is a coincidence. I'll now estimate the actual positional attention bias each table produces. The constant part of every pooled query is the q-LayerNorm beta, so β_q·R[d] gives the average bias as a function of offset d. A reversed temporal table would show up as a block whose temporal profile is mirrored relative to the others.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
for b in range(15):
    be=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias']
    T=W[f'blocks.{b}.attn.rel_pos_t']
    prof=T@be
    print(b,'t',prof.round(2), ' asym(past-future) %.2f'%(prof[:7].mean()-prof[8:].mean()))
```

<details><summary>Sandbox output of code run 32 (1,816 characters)</summary>

```
0 t [-0.11 -0.56 -0.3  -0.04 -0.11  0.17  1.14 -0.09 -0.23 -0.04 -0.16 -0.01 -0.19 -0.37  0.01]  asym(past-future) 0.17
1 t [-0.77 -0.53 -0.48 -0.51 -0.5  -0.86 -0.5   1.46 -0.22 -0.78 -0.54 -0.51 -0.62 -0.75 -0.74]  asym(past-future) 0.00
2 t [-0.29 -0.28 -0.27 -0.14 -0.1  -0.31 -0.32  0.47 -0.43 -0.21 -0.1  -0.24 -0.32 -0.08 -0.16]  asym(past-future) -0.03
3 t [-0.13 -0.06 -0.15 -0.12 -0.02  0.01  0.04 -0.01  0.09  0.   -0.02 -0.03 -0.08 -0.11 -0.05]  asym(past-future) -0.03
4 t [-0.51 -0.42 -0.38 -0.18 -0.3  -0.32 -0.45 -0.17 -0.42 -0.24 -0.23 -0.18 -0.17 -0.27 -0.25]  asym(past-future) -0.11
5 t [-0.54 -0.39 -0.33 -0.27 -0.16 -0.07 -0.3  -0.67 -0.3  -0.2  -0.22 -0.33 -0.37 -0.21 -0.31]  asym(past-future) -0.02
6 t [-0.16 -0.09 -0.1   0.03 -0.01 -0.06 -0.1  -0.3  -0.09  0.21  0.17  0.1   0.07 -0.05 -0.04]  asym(past-future) -0.12
7 t [-0.59 -0.82 -0.79 -0.93 -0.53 -0.38 -0.2   0.66 -0.13 -0.52 -0.64 -0.86 -0.66 -0.76 -0.66]  asym(past-future) -0.00
8 t [-0.14 -0.24 -0.09  0.02  0.01 -0.06 -0.   -0.1  -0.04 -0.01 -0.02 -0.06  0.05 -0.03 -0.03]  asym(past-future) -0.05
9 t [-0.22 -0.35 -0.34 -0.23 -0.16  0.02  0.08  0.08  0.14  0.04 -0.18 -0.15 -0.26 -0.21 -0.14]  asym(past-future) -0.06
10 t [-0.59 -0.38 -0.13 -0.09 -0.21 -0.2  -0.14  0.06  0.04 -0.17 -0.15 -0.27 -0.22 -0.05 -0.02]  asym(past-future) -0.13
11 t [-0.14 -0.03 -0.25 -0.05 -0.19 -0.19 -0.27 -0.53 -0.24 -0.06 -0.05 -0.15 -0.01 -0.37 -0.08]  asym(past-future) -0.03
12 t [-0.1   0.07  0.09 -0.02 -0.14 -0.09 -0.09 -0.   -0.07 -0.02  0.07 -0.03  0.03  0.07  0.01]  asym(past-future) -0.05
13 t [-0.06 -0.1  -0.01  0.11  0.07  0.04 -0.03 -0.04 -0.04 -0.02  0.04  0.04 -0.06 -0.03 -0.03]  asym(past-future) 0.02
14 t [ 0.27  0.    0.05 -0.05 -0.04  0.13 -0.01 -0.07  0.32 -0.2   0.06 -0.15 -0.41 -0.12  0.18]  asym(past-future) 0.10
```

</details>

### Turn 33 · model

The temporal bias profiles show no mirrored block. I'll return to the patch-embedding conv and look at its average |w| map per time slice, plus the spatial centre of mass of its energy, to check for an off-centre or flipped spatial footprint.

```python
import numpy as np
np.set_printoptions(linewidth=200,precision=3,suppress=True)
w=W['conv_proj.weight']
a=np.abs(w).mean((0,1))
for t in range(3): print(a[t]/a.max())
e=(w**2).sum((0,1))
hh=np.arange(7)-3
print('COM h',(e.sum((0,2))*hh).sum()/e.sum(),'COM w',(e.sum((0,1))*hh).sum()/e.sum())
```

<details><summary>Sandbox output of code run 33 (998 characters)</summary>

```
[[0.131 0.133 0.136 0.178 0.161 0.177 0.176]
 [0.138 0.159 0.158 0.193 0.193 0.166 0.174]
 [0.149 0.171 0.174 0.24  0.215 0.23  0.214]
 [0.168 0.192 0.224 0.339 0.351 0.323 0.287]
 [0.17  0.207 0.195 0.321 0.333 0.315 0.278]
 [0.157 0.189 0.189 0.34  0.318 0.311 0.24 ]
 [0.139 0.184 0.216 0.325 0.305 0.261 0.26 ]]
[[0.206 0.199 0.199 0.266 0.242 0.256 0.223]
 [0.218 0.222 0.264 0.289 0.361 0.311 0.297]
 [0.207 0.23  0.343 0.385 0.359 0.398 0.359]
 [0.272 0.305 0.353 0.599 0.587 0.525 0.465]
 [0.284 0.321 0.36  0.541 0.544 0.491 0.468]
 [0.235 0.283 0.333 0.546 0.463 0.463 0.379]
 [0.249 0.286 0.334 0.463 0.477 0.401 0.428]]
[[0.247 0.238 0.289 0.404 0.376 0.379 0.318]
 [0.249 0.313 0.332 0.524 0.518 0.484 0.44 ]
 [0.323 0.397 0.528 0.664 0.608 0.665 0.52 ]
 [0.406 0.59  0.679 0.975 1.    0.828 0.787]
 [0.426 0.581 0.63  0.976 0.982 0.963 0.764]
 [0.39  0.53  0.624 0.95  0.939 0.937 0.731]
 [0.362 0.444 0.566 0.782 0.884 0.731 0.568]]
COM h 0.6756565836168288 COM w 0.6113197265543462
```

</details>

### Turn 34 · model

The conv_proj footprint is shifted toward +h, +w and the later frame. That is exactly what a stride-4 spatial / stride-2 temporal patch embedding should do: energy centred on its own stride cell rather than the kernel centre. So the conv_proj ramp is natural, and so are the +1-heavy stride-2/4 pool kernels. Block 0's −1-corner k/v kernels are matched by the learned `rel_pos_t` peak at index 6, so they are original too. Next I'll test head pairing: within each block, does head h of v line up with head h of the `project` columns, and does head h of q line up with head h of k?

```python
import numpy as np
np.set_printoptions(linewidth=200,precision=2,suppress=True)
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(1,16):
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=D//96
    P=W[f'blocks.{b}.attn.project.0.weight']
    vr=np.linalg.norm(w[2*D:].reshape(nh,96,-1),axis=2)
    pc=np.linalg.norm(P,axis=0).reshape(nh,96)
    qr=np.linalg.norm(w[:D].reshape(nh,96,-1),axis=2); kr=np.linalg.norm(w[D:2*D].reshape(nh,96,-1),axis=2)
    A=np.array([[c(vr[h],pc[g]) for g in range(nh)] for h in range(nh)])
    B=np.array([[c(qr[h],kr[g]) for g in range(nh)] for h in range(nh)])
    # also qk via weight subspace: ||Wq_h Wk_g^T||_F normalized
    Wq=w[:D].reshape(nh,96,-1);Wk=w[D:2*D].reshape(nh,96,-1)
    C=np.array([[np.linalg.norm(Wq[h]@Wk[g].T) for g in range(nh)] for h in range(nh)])
    print(b,'v~P diag-offdiag %.2f'%(np.trace(A)/nh-(A.sum()-np.trace(A))/(nh*nh-nh)),
          'q~k rn %.2f'%(np.trace(B)/nh-(B.sum()-np.trace(B))/(nh*nh-nh)),
          'qk F diag/off %.2f'%((np.trace(C)/nh)/((C.sum()-np.trace(C))/(nh*nh-nh))))
```

<details><summary>Sandbox output of code run 34 (831 characters)</summary>

```
1 v~P diag-offdiag 0.40 q~k rn 0.12 qk F diag/off 1.08
2 v~P diag-offdiag 0.53 q~k rn 0.03 qk F diag/off 1.03
3 v~P diag-offdiag 0.26 q~k rn 0.18 qk F diag/off 1.09
4 v~P diag-offdiag 0.16 q~k rn 0.08 qk F diag/off 1.11
5 v~P diag-offdiag 0.22 q~k rn 0.19 qk F diag/off 1.12
6 v~P diag-offdiag 0.30 q~k rn 0.06 qk F diag/off 1.11
7 v~P diag-offdiag 0.12 q~k rn 0.04 qk F diag/off 1.06
8 v~P diag-offdiag 0.38 q~k rn 0.07 qk F diag/off 1.05
9 v~P diag-offdiag 0.34 q~k rn 0.19 qk F diag/off 1.04
10 v~P diag-offdiag 0.34 q~k rn 0.19 qk F diag/off 1.05
11 v~P diag-offdiag 0.43 q~k rn 0.18 qk F diag/off 1.05
12 v~P diag-offdiag 0.69 q~k rn 0.23 qk F diag/off 1.05
13 v~P diag-offdiag 0.51 q~k rn 0.26 qk F diag/off 1.07
14 v~P diag-offdiag 0.39 q~k rn 0.15 qk F diag/off 1.06
15 v~P diag-offdiag 0.34 q~k rn 0.10 qk F diag/off 1.22
```

</details>

### Turn 35 · model

Head pairing is intact in every block: every v-to-`project` and q-to-k diagonal beats the off-diagonals. To catch a channel shuffle inside a single head, I'll print the per-head v-row-norm vs `project`-column-norm correlations and look for one head that drops out.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(0,16):
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=D//96
    P=W[f'blocks.{b}.attn.project.0.weight']
    vr=np.linalg.norm(w[2*D:].reshape(nh,96,-1),axis=2)
    pc=np.linalg.norm(P,axis=0).reshape(nh,96)
    print(b,[round(c(vr[h],pc[h]),2) for h in range(nh)])
```

<details><summary>Sandbox output of code run 35 (1,225 characters)</summary>

```
0 [np.float64(0.32)]
1 [np.float64(0.12), np.float64(0.32)]
2 [np.float64(0.39), np.float64(0.2)]
3 [np.float64(0.34), np.float64(0.29), np.float64(0.11), np.float64(0.03)]
4 [np.float64(0.27), np.float64(-0.03), np.float64(0.22), np.float64(0.01)]
5 [np.float64(0.16), np.float64(0.19), np.float64(0.34), np.float64(0.2)]
6 [np.float64(0.17), np.float64(0.54), np.float64(0.38), np.float64(-0.02)]
7 [np.float64(0.05), np.float64(0.32), np.float64(0.13), np.float64(0.2)]
8 [np.float64(0.17), np.float64(0.44), np.float64(0.28), np.float64(0.35)]
9 [np.float64(0.48), np.float64(-0.02), np.float64(0.13), np.float64(0.55)]
10 [np.float64(0.26), np.float64(0.54), np.float64(0.03), np.float64(0.51)]
11 [np.float64(0.31), np.float64(0.16), np.float64(0.12), np.float64(0.56)]
12 [np.float64(0.52), np.float64(0.51), np.float64(0.48), np.float64(0.72)]
13 [np.float64(0.62), np.float64(0.46), np.float64(0.26), np.float64(0.48)]
14 [np.float64(0.19), np.float64(0.26), np.float64(0.26), np.float64(-0.3), np.float64(0.56), np.float64(0.52), np.float64(0.4), np.float64(0.17)]
15 [np.float64(0.13), np.float64(0.19), np.float64(-0.0), np.float64(-0.05), np.float64(-0.01), np.float64(0.18), np.float64(0.01), np.float64(0.17)]
```

</details>

### Turn 36 · model

Per-head channel correlations are weak and noisy everywhere, so they give no clear signal. A within-block swap of the `pool_k` and `pool_v` kernels would be a silent same-shape bug. I'll use the stronger bias-based signal: the 3×3 correlation between each kernel's |channel sum| and the head-aggregated |bias| of q, k and v, flagging any block where the best match is off-diagonal.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias']
    D=w.shape[0]//3;nh=D//96
    bn={n:np.sqrt((bb[i*D:(i+1)*D].reshape(nh,96)**2).sum(0)) for i,n in enumerate('qkv')}
    M=np.array([[c(np.abs(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27).sum(1)),bn[n]) for n in 'qkv'] for p in 'qkv'])
    flag = '' if all(M[:,j].argmax()==j for j in range(3)) else '<<<'
    print(b, M.round(2).tolist(), flag)
```

<details><summary>Sandbox output of code run 36 (1,075 characters)</summary>

```
0 [[0.42, 0.26, 0.31], [0.08, 0.12, 0.12], [0.27, 0.33, 0.52]] <<<
1 [[0.03, 0.17, 0.14], [-0.02, 0.29, 0.21], [0.02, 0.19, 0.21]] 
2 [[0.24, 0.56, 0.46], [0.15, 0.07, 0.04], [0.09, 0.18, 0.4]] <<<
3 [[0.38, 0.67, 0.46], [0.04, 0.43, 0.26], [0.14, 0.4, 0.63]] <<<
4 [[0.41, 0.43, 0.42], [0.23, 0.34, 0.29], [0.27, 0.35, 0.49]] <<<
5 [[0.59, 0.41, 0.6], [-0.03, 0.05, -0.01], [0.44, 0.24, 0.7]] <<<
6 [[0.68, 0.18, 0.56], [0.15, -0.1, 0.18], [0.51, 0.05, 0.72]] <<<
7 [[0.77, 0.44, 0.5], [0.08, -0.2, 0.12], [0.23, 0.08, 0.8]] <<<
8 [[0.52, 0.1, 0.1], [0.01, 0.03, 0.06], [0.31, 0.27, 0.66]] <<<
9 [[0.67, 0.26, 0.34], [0.08, 0.02, 0.09], [0.29, 0.2, 0.86]] <<<
10 [[0.76, -0.13, 0.73], [0.05, -0.24, 0.06], [0.7, -0.08, 0.89]] <<<
11 [[0.77, 0.14, 0.56], [0.06, -0.26, -0.02], [0.66, -0.06, 0.82]] <<<
12 [[0.79, 0.13, 0.89], [0.17, -0.11, 0.18], [0.8, 0.26, 0.92]] <<<
13 [[0.44, 0.15, 0.63], [0.05, 0.23, -0.08], [0.69, 0.24, 0.88]] <<<
14 [[0.06, 0.05, 0.25], [0.14, 0.1, 0.04], [0.09, -0.03, 0.94]] <<<
15 [[0.12, 0.03, 0.01], [0.25, 0.26, 0.21], [0.08, 0.03, 0.66]] <<<
```

</details>

### Turn 37 · model

This test is uninformative for k: q and v kernels share structure, so no swap is clearly indicated. One quantitative oddity remains. Block 15's `norm1.weight` has mean 1.03, about 3.4× every other LayerNorm on the 768-d stream (`blocks.14.norm2` 0.295, `blocks.15.norm2` 0.30, final `norm` 0.28). Block 15 is also the only block where its gamma–beta and gamma–`qkv` column correlations turn positive. I'll compare the 768-d LayerNorms against each other and inspect block 15 `norm1`'s distribution.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
names=['blocks.14.norm2','blocks.15.norm1','blocks.15.norm2','norm']
for a in names:
    for b in names:
        if a<b:
            print(a,b,'w corr %.2f'%c(W[a+'.weight'],W[b+'.weight']),'bias corr %.2f'%c(W[a+'.bias'],W[b+'.bias']))
g=W['blocks.15.norm1.weight']; print(np.percentile(g,[0,1,5,25,50,75,95,99,100]).round(3))
print('hist',np.histogram(g,bins=20)[0])
for n in ['blocks.14.norm1','blocks.13.norm1','blocks.3.norm1','blocks.1.norm1']:
    x=W[n+'.weight'];print(n,np.percentile(x,[0,5,25,50,75,95,100]).round(3))
```

<details><summary>Sandbox output of code run 37 (712 characters)</summary>

```
blocks.14.norm2 blocks.15.norm1 w corr 0.39 bias corr 0.26
blocks.14.norm2 blocks.15.norm2 w corr 0.90 bias corr 0.64
blocks.14.norm2 norm w corr 0.54 bias corr 0.14
blocks.15.norm1 blocks.15.norm2 w corr 0.36 bias corr 0.41
blocks.15.norm1 norm w corr 0.45 bias corr 0.67
blocks.15.norm2 norm w corr 0.55 bias corr 0.19
[-0.004 -0.     0.217  0.776  1.05   1.343  1.692  1.913  2.38 ]
hist [ 25  16  26  28  33  41  59  65 109  73  88  65  59  35  29   8   5   0
   2   2]
blocks.14.norm1 [0.106 0.947 1.16  1.235 1.311 1.425 1.586]
blocks.13.norm1 [0.134 0.8   1.137 1.262 1.367 1.5   1.674]
blocks.3.norm1 [0.188 0.844 1.07  1.202 1.367 1.92  2.43 ]
blocks.1.norm1 [0.    0.787 1.285 1.761 2.094 2.596 2.815]
```

</details>

### Turn 38 · model

Block 15's `norm1` resembles block 1's (broad, with near-zero channels; both sit right after a stage transition), so it looks learned. Since EF depends on temporal reasoning, I'll look harder at `rel_pos_t` ordering. Block 12 has the lowest lag-1 smoothness (0.085). I'll print lag correlations for all blocks and block 12's row-to-row correlation matrix against blocks 11 and 13, to see whether its temporal rows were shuffled.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
def lagcorr(r,l):
    a=r[:-l];b=r[l:]
    a=a-a.mean(0);b=b-b.mean(0)
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
for b in range(15):
    T=W[f'blocks.{b}.attn.rel_pos_t']
    print(b,[round(float(lagcorr(T,l)),2) for l in range(1,7)])
for b in [11,12,13]:
    T=W[f'blocks.{b}.attn.rel_pos_t'];T=T-T.mean(0)
    n=T/np.linalg.norm(T,axis=1,keepdims=True)
    print(b);print(n@n.T)
```

<details><summary>Sandbox output of code run 38 (4,846 characters)</summary>

```
0 [0.2, -0.01, -0.02, -0.12, -0.08, -0.01]
1 [0.24, -0.12, -0.16, -0.18, -0.09, -0.07]
2 [0.18, -0.06, -0.09, -0.14, -0.14, -0.16]
3 [0.24, 0.01, -0.15, -0.23, -0.2, -0.14]
4 [0.23, -0.16, -0.23, -0.28, -0.23, -0.1]
5 [0.43, 0.04, -0.15, -0.28, -0.35, -0.23]
6 [0.22, -0.04, -0.14, -0.27, -0.26, -0.15]
7 [0.43, -0.05, -0.27, -0.36, -0.34, -0.26]
8 [0.47, 0.05, -0.14, -0.27, -0.32, -0.29]
9 [0.62, 0.31, 0.01, -0.19, -0.33, -0.45]
10 [0.45, 0.17, -0.02, -0.14, -0.27, -0.28]
11 [0.29, 0.01, -0.2, -0.24, -0.31, -0.3]
12 [0.09, 0.01, -0.09, -0.14, -0.18, -0.3]
13 [0.23, 0.03, -0.08, -0.21, -0.37, -0.24]
14 [0.25, 0.07, -0.17, -0.32, -0.27, -0.26]
11
[[ 1.    0.04  0.16 -0.16 -0.07 -0.33 -0.29 -0.1  -0.13 -0.06  0.15 -0.05 -0.04 -0.01  0.18]
 [ 0.04  1.    0.22  0.1  -0.2  -0.28 -0.46 -0.53 -0.12  0.14  0.25  0.28  0.26  0.26  0.02]
 [ 0.16  0.22  1.    0.2  -0.2  -0.45 -0.35 -0.26 -0.32 -0.17  0.11  0.27  0.26  0.33  0.03]
 [-0.16  0.1   0.2   1.    0.03 -0.17 -0.2  -0.27 -0.07  0.16  0.15  0.04  0.07 -0.11 -0.01]
 [-0.07 -0.2  -0.2   0.03  1.    0.34  0.14 -0.22 -0.05  0.1  -0.14 -0.26 -0.06 -0.08 -0.03]
 [-0.33 -0.28 -0.45 -0.17  0.34  1.    0.57  0.14 -0.08 -0.24 -0.44 -0.17 -0.06 -0.2  -0.12]
 [-0.29 -0.46 -0.35 -0.2   0.14  0.57  1.    0.47  0.   -0.28 -0.58 -0.41 -0.31 -0.32 -0.16]
 [-0.1  -0.53 -0.26 -0.27 -0.22  0.14  0.47  1.    0.26 -0.29 -0.48 -0.28 -0.58 -0.46 -0.16]
 [-0.13 -0.12 -0.32 -0.07 -0.05 -0.08  0.    0.26  1.    0.22 -0.04 -0.31 -0.42 -0.51 -0.25]
 [-0.06  0.14 -0.17  0.16  0.1  -0.24 -0.28 -0.29  0.22  1.    0.35 -0.13 -0.16 -0.18 -0.04]
 [ 0.15  0.25  0.11  0.15 -0.14 -0.44 -0.58 -0.48 -0.04  0.35  1.    0.18  0.21  0.22  0.03]
 [-0.05  0.28  0.27  0.04 -0.26 -0.17 -0.41 -0.28 -0.31 -0.13  0.18  1.    0.38  0.39 -0.17]
 [-0.04  0.26  0.26  0.07 -0.06 -0.06 -0.31 -0.58 -0.42 -0.16  0.21  0.38  1.    0.5   0.11]
 [-0.01  0.26  0.33 -0.11 -0.08 -0.2  -0.32 -0.46 -0.51 -0.18  0.22  0.39  0.5   1.    0.07]
 [ 0.18  0.02  0.03 -0.01 -0.03 -0.12 -0.16 -0.16 -0.25 -0.04  0.03 -0.17  0.11  0.07  1.  ]]
12
[[ 1.    0.04  0.03 -0.09  0.07 -0.42 -0.45  0.1  -0.21 -0.27 -0.31 -0.13 -0.04 -0.22  0.26]
 [ 0.04  1.    0.26  0.18  0.21 -0.1  -0.14 -0.42 -0.31 -0.33 -0.13 -0.02  0.19  0.17 -0.23]
 [ 0.03  0.26  1.    0.22  0.03 -0.13 -0.2  -0.34 -0.45 -0.08 -0.05 -0.15  0.24  0.14 -0.21]
 [-0.09  0.18  0.22  1.    0.26 -0.06  0.03 -0.45 -0.18 -0.28  0.05 -0.07  0.09  0.08 -0.27]
 [ 0.07  0.21  0.03  0.26  1.    0.12  0.07 -0.47 -0.21 -0.32 -0.23 -0.02 -0.08 -0.   -0.13]
 [-0.42 -0.1  -0.13 -0.06  0.12  1.    0.36 -0.22 -0.01  0.16  0.2   0.03 -0.16 -0.07 -0.31]
 [-0.45 -0.14 -0.2   0.03  0.07  0.36  1.   -0.18  0.1   0.12  0.03 -0.06 -0.38  0.1  -0.21]
 [ 0.1  -0.42 -0.34 -0.45 -0.47 -0.22 -0.18  1.    0.28  0.12 -0.19 -0.19 -0.22 -0.45  0.6 ]
 [-0.21 -0.31 -0.45 -0.18 -0.21 -0.01  0.1   0.28  1.    0.3  -0.03  0.03 -0.26 -0.04 -0.07]
 [-0.27 -0.33 -0.08 -0.28 -0.32  0.16  0.12  0.12  0.3   1.    0.16  0.02 -0.17 -0.03 -0.21]
 [-0.31 -0.13 -0.05  0.05 -0.23  0.2   0.03 -0.19 -0.03  0.16  1.    0.21 -0.03  0.14 -0.27]
 [-0.13 -0.02 -0.15 -0.07 -0.02  0.03 -0.06 -0.19  0.03  0.02  0.21  1.    0.03  0.19 -0.27]
 [-0.04  0.19  0.24  0.09 -0.08 -0.16 -0.38 -0.22 -0.26 -0.17 -0.03  0.03  1.    0.29 -0.13]
 [-0.22  0.17  0.14  0.08 -0.   -0.07  0.1  -0.45 -0.04 -0.03  0.14  0.19  0.29  1.   -0.58]
 [ 0.26 -0.23 -0.21 -0.27 -0.13 -0.31 -0.21  0.6  -0.07 -0.21 -0.27 -0.27 -0.13 -0.58  1.  ]]
13
[[ 1.   -0.13 -0.21 -0.13 -0.19 -0.27 -0.18  0.09 -0.18 -0.22 -0.05  0.02  0.02 -0.04  0.25]
 [-0.13  1.    0.26  0.1   0.   -0.22 -0.49 -0.28 -0.28 -0.3   0.04  0.23  0.35  0.15  0.04]
 [-0.21  0.26  1.    0.36  0.21 -0.08 -0.17 -0.3  -0.23 -0.08  0.1   0.11  0.05 -0.01 -0.32]
 [-0.13  0.1   0.36  1.    0.36 -0.06 -0.13 -0.34 -0.32 -0.23 -0.    0.1  -0.07  0.02 -0.01]
 [-0.19  0.    0.21  0.36  1.    0.03 -0.04 -0.3  -0.16 -0.19 -0.07 -0.03  0.02 -0.03  0.02]
 [-0.27 -0.22 -0.08 -0.06  0.03  1.    0.47  0.16  0.15  0.09 -0.41 -0.27 -0.3  -0.35 -0.18]
 [-0.18 -0.49 -0.17 -0.13 -0.04  0.47  1.    0.24  0.24  0.12 -0.17 -0.31 -0.47 -0.33 -0.3 ]
 [ 0.09 -0.28 -0.3  -0.34 -0.3   0.16  0.24  1.    0.22 -0.06 -0.34 -0.49 -0.55 -0.2  -0.04]
 [-0.18 -0.28 -0.23 -0.32 -0.16  0.15  0.24  0.22  1.    0.34 -0.16 -0.22 -0.26 -0.38 -0.29]
 [-0.22 -0.3  -0.08 -0.23 -0.19  0.09  0.12 -0.06  0.34  1.    0.25 -0.12 -0.04 -0.12 -0.42]
 [-0.05  0.04  0.1  -0.   -0.07 -0.41 -0.17 -0.34 -0.16  0.25  1.    0.23  0.1   0.1  -0.1 ]
 [ 0.02  0.23  0.11  0.1  -0.03 -0.27 -0.31 -0.49 -0.22 -0.12  0.23  1.    0.37  0.06  0.04]
 [ 0.02  0.35  0.05 -0.07  0.02 -0.3  -0.47 -0.55 -0.26 -0.04  0.1   0.37  1.    0.35  0.12]
 [-0.04  0.15 -0.01  0.02 -0.03 -0.35 -0.33 -0.2  -0.38 -0.12  0.1   0.06  0.35  1.    0.07]
 [ 0.25  0.04 -0.32 -0.01  0.02 -0.18 -0.3  -0.04 -0.29 -0.42 -0.1   0.04  0.12  0.07  1.  ]]
```

</details>

### Turn 39 · model

Block 12's table has odd features: centre row 7 correlates +0.60 with edge row 14, and rows 13–14 correlate −0.58. Neighbouring blocks show neither. To see whether rows were reordered, I'll try every single row swap in every `rel_pos_t` table and report the largest gain in total adjacent-row correlation. A shuffled table should show an outsized gain compared with the others.

```python
import numpy as np
def adjsum(n): return sum(n[i]@n[i+1] for i in range(len(n)-1))
for b in range(15):
    T=W[f'blocks.{b}.attn.rel_pos_t'];T=T-T.mean(0)
    n=T/np.linalg.norm(T,axis=1,keepdims=True)
    base=adjsum(n); best=(0,None)
    for i in range(15):
        for j in range(i+1,15):
            p=list(range(15));p[i],p[j]=p[j],p[i]
            g=adjsum(n[p])-base
            if g>best[0]: best=(g,(i,j))
    print(b,'base %.2f best swap gain %.2f'%(base,best[0]),best[1])
```

<details><summary>Sandbox output of code run 39 (591 characters)</summary>

```
0 base 2.80 best swap gain 0.07 (12, 14)
1 base 4.40 best swap gain 0.02 (0, 13)
2 base 3.50 best swap gain 0.09 (9, 11)
3 base 5.49 best swap gain 0.01 (0, 1)
4 base 4.41 best swap gain 0.09 (3, 11)
5 base 7.02 best swap gain 0.00 None
6 base 4.54 best swap gain 0.13 (0, 8)
7 base 6.47 best swap gain 0.00 None
8 base 6.70 best swap gain 0.00 None
9 base 8.86 best swap gain 0.01 (1, 2)
10 base 6.44 best swap gain 0.00 None
11 base 3.84 best swap gain 0.13 (1, 14)
12 base 1.75 best swap gain 0.78 (6, 14)
13 base 3.40 best swap gain 0.13 (0, 13)
14 base 3.64 best swap gain 0.72 (1, 14)
```

</details>

### Turn 40 · model

Block 12 stands out. Its total adjacent-row correlation is the lowest of all blocks (1.75, versus 3.4–8.9) and a single swap improves it by 0.78. Block 14 also gains 0.72, though from row 14, a weakly trained edge row. To see whether block 12 has a structured reordering, I'll solve the exact seriation: the maximum-adjacency Hamiltonian path via Held-Karp DP over the 15 rows. I'll do this for blocks 11–14.

```python
import numpy as np, itertools
def best_path(S):
    n=len(S); N=1<<n
    dp=np.full((N,n),-1e9); par=np.full((N,n),-1,dtype=np.int64)
    for i in range(n): dp[1<<i,i]=0
    for m in range(N):
        for j in range(n):
            if dp[m,j]<-1e8: continue
            for k in range(n):
                if m>>k&1: continue
                v=dp[m,j]+S[j,k]
                if v>dp[m|1<<k,k]: dp[m|1<<k,k]=v; par[m|1<<k,k]=j
    j=int(dp[N-1].argmax()); best=dp[N-1,j]; m=N-1; path=[]
    while j!=-1:
        path.append(j); pj=par[m,j]; m^=1<<j; j=int(pj)
    return best,path[::-1]
for b in [11,12,13,14]:
    T=W[f'blocks.{b}.attn.rel_pos_t'];T=T-T.mean(0)
    n=T/np.linalg.norm(T,axis=1,keepdims=True); S=n@n.T
    base=sum(S[i,i+1] for i in range(14))
    best,p=best_path(S)
    print(b,'base %.2f best %.2f'%(base,best),p)
```

<details><summary>Sandbox output of code run 40 (296 characters)</summary>

```
11 base 3.84 best 4.33 [4, 5, 6, 7, 8, 9, 10, 1, 11, 12, 13, 2, 3, 14, 0]
12 base 1.75 best 3.76 [3, 4, 1, 2, 12, 13, 11, 10, 5, 6, 9, 8, 7, 14, 0]
13 base 3.40 best 3.87 [14, 0, 7, 5, 6, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4]
14 base 3.64 best 4.83 [9, 10, 11, 12, 2, 3, 4, 5, 6, 7, 8, 1, 13, 14, 0]
```

</details>

### Turn 41 · model

Block 12's optimal ordering diverges far more from identity than its neighbours': the gain is 2.0 versus about 0.5 for blocks 11, 13 and 14. That suggests disordered rows, but its relatively strong centre row argues against a random shuffle. For comparison I'll run the single-swap smoothness test on every spatial `rel_pos_h`/`rel_pos_w` table, restricted to rows the architecture actually uses.

```python
import numpy as np
def adjsum(n): return float(np.sum(np.einsum('ij,ij->i',n[:-1],n[1:])))
used={0:104,1:54,2:52,3:27}
for b in range(15):
    s=[]
    for nm in 'hw':
        T=W[f'blocks.{b}.attn.rel_pos_{nm}']
        L=used.get(b,26 if b<15 else 13)
        T=T[:L];T=T-T.mean(0)
        n=T/np.linalg.norm(T,axis=1,keepdims=True)
        base=adjsum(n); S=n@n.T
        best=(0,None)
        for i in range(L):
            for j in range(i+1,L):
                p=list(range(L));p[i],p[j]=p[j],p[i]
                g=adjsum(n[p])-base
                if g>best[0]: best=(g,(i,j))
        s.append(f"{nm}: base/len {base/(L-1):.2f} gain {best[0]:.2f} {best[1]}")
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 41 (1,105 characters)</summary>

```
0 h: base/len -0.05 gain 3.14 (80, 83) | w: base/len -0.06 gain 3.79 (40, 88)
1 h: base/len 0.32 gain 1.62 (9, 12) | w: base/len 0.30 gain 0.82 (1, 2)
2 h: base/len 0.15 gain 3.42 (35, 38) | w: base/len 0.12 gain 3.04 (32, 35)
3 h: base/len 0.64 gain 0.00 None | w: base/len 0.61 gain 0.00 None
4 h: base/len 0.41 gain 1.29 (0, 3) | w: base/len 0.55 gain 0.39 (20, 21)
5 h: base/len 0.67 gain 0.36 (1, 2) | w: base/len 0.56 gain 0.30 (20, 21)
6 h: base/len 0.68 gain 0.09 (0, 1) | w: base/len 0.68 gain 0.16 (24, 25)
7 h: base/len 0.73 gain 0.15 (1, 2) | w: base/len 0.73 gain 0.00 None
8 h: base/len 0.74 gain 0.02 (3, 4) | w: base/len 0.72 gain 0.10 (0, 1)
9 h: base/len 0.61 gain 0.14 (2, 3) | w: base/len 0.68 gain 0.12 (1, 2)
10 h: base/len 0.62 gain 0.35 (1, 2) | w: base/len 0.57 gain 0.43 (22, 25)
11 h: base/len 0.44 gain 0.35 (2, 3) | w: base/len 0.65 gain 0.01 (6, 7)
12 h: base/len 0.34 gain 0.35 (0, 3) | w: base/len 0.39 gain 0.29 (2, 24)
13 h: base/len 0.28 gain 1.04 (19, 22) | w: base/len 0.35 gain 0.48 (20, 21)
14 h: base/len 0.57 gain 0.24 (0, 1) | w: base/len 0.47 gain 0.45 (22, 25)
```

</details>

### Turn 42 · model

Spatial smoothness simply declines in the later blocks (11–13), so block 12's low temporal smoothness fits that trend and isn't a clear outlier. Before going further, I'll verify the zero-gradient explanation for block 15's tiny `rel_pos`/`pool_q`. If correct, the architecturally unused rows elsewhere (block 0 rows 104–110, block 1 row 54, block 2 rows 52–54, blocks 4–14 row 26), which also never receive gradient, should have decayed to the same ~1e-5 scale.

```python
import numpy as np
for b,rows in [(0,range(104,111)),(1,[54]),(2,[52,53,54]),(4,[26]),(9,[26]),(14,[26])]:
    for nm in 'hw':
        r=W[f'blocks.{b}.attn.rel_pos_{nm}'][list(rows)]
        print(b,nm,'std %.2e'%r.std(),'max %.2e'%np.abs(r).max())
for nm in 'hwt': print(15,nm,'std %.2e'%W[f'blocks.15.attn.rel_pos_{nm}'].std())
print('pool_q 15 std %.2e'%W['blocks.15.attn.pool_q.pool.weight'].std())
```

<details><summary>Sandbox output of code run 42 (439 characters)</summary>

```
0 h std 1.02e-05 max 2.94e-05
0 w std 1.05e-05 max 3.76e-05
1 h std 1.02e-05 max 3.04e-05
1 w std 1.01e-05 max 2.27e-05
2 h std 9.47e-06 max 2.72e-05
2 w std 1.00e-05 max 3.65e-05
4 h std 1.18e-05 max 3.74e-05
4 w std 1.01e-05 max 2.59e-05
9 h std 9.53e-06 max 3.16e-05
9 w std 1.18e-05 max 2.88e-05
14 h std 9.62e-06 max 2.68e-05
14 w std 9.93e-06 max 3.59e-05
15 h std 1.03e-05
15 w std 1.04e-05
15 t std 1.04e-05
pool_q 15 std 5.70e-05
```

</details>

### Turn 43 · model

Confirmed: every never-used `rel_pos` row has decayed to ~1e-5 std, matching block 15's tables, and block 15's `pool_q` is consistent with the same ~2000× decay from its conv init. So block 15's tiny tensors are natural and functionally irrelevant, since only the cls token reaches the head. Next I'll test for a whole-tensor sign flip. The massive residual channels (93/170, 101/381, 378) are written by every block's `project`, `mlp.3` and skip-projection biases, so their signs should be consistent block to block.

```python
import numpy as np
outs={1:[93,170],2:[93,170],14:[378,732]}
for b in range(16):
    D=W[f'blocks.{b}.norm2.weight'].shape[0]
    o=outs.get(b,[101,381] if D==384 else ([93,170] if D==192 else ([378,732] if D==768 else [57,20])))
    s=f"{b:2d} dims {o}: proj.b {W[f'blocks.{b}.attn.project.0.bias'][o].round(2)} mlp3.b {W[f'blocks.{b}.mlp.3.bias'][o].round(2)} n1.b(next) "
    if b<15: s+=f"{W[f'blocks.{b+1}.norm1.bias'][o].round(2) if W[f'blocks.{b+1}.norm1.bias'].shape[0]==D else ''}"
    s+=f" n2.b {W[f'blocks.{b}.norm2.bias'][o].round(2)}"
    if f'blocks.{b}.project.bias' in W: s+=f" skip.b {W[f'blocks.{b}.project.bias'][o].round(2)}"
    print(s)
print('final norm.b',W['norm.bias'][[378,732]])
```

<details><summary>Sandbox output of code run 43 (1,741 characters)</summary>

```
 0 dims [57, 20]: proj.b [ 2.65 -2.21] mlp3.b [ 0.09 -0.2 ] n1.b(next) [-1.86  1.45] n2.b [-0.81  0.88]
 1 dims [93, 170]: proj.b [-2.04  0.25] mlp3.b [-5.13  1.68] n1.b(next) [ 2.05 -0.91] n2.b [ 1.33 -0.61] skip.b [-2.86  0.83]
 2 dims [93, 170]: proj.b [-2.81  0.65] mlp3.b [-6.06  1.09] n1.b(next) [ 1.7  -1.69] n2.b [ 1.5  -0.33]
 3 dims [101, 381]: proj.b [2.1  1.52] mlp3.b [3.71 3.17] n1.b(next) [-1.82 -0.94] n2.b [-0.71 -0.36] skip.b [2.44 3.42]
 4 dims [101, 381]: proj.b [ 2.15 -0.28] mlp3.b [3.86 1.59] n1.b(next) [-1.65 -1.06] n2.b [-0.8  -0.34]
 5 dims [101, 381]: proj.b [ 1.65 -0.53] mlp3.b [3.47 1.1 ] n1.b(next) [-1.4  -1.05] n2.b [-0.84 -0.29]
 6 dims [101, 381]: proj.b [ 1.22 -0.24] mlp3.b [4.   1.42] n1.b(next) [-1.   -0.93] n2.b [-0.84 -0.33]
 7 dims [101, 381]: proj.b [ 1.08 -0.03] mlp3.b [4.37 1.53] n1.b(next) [-0.88 -1.35] n2.b [-1.18 -0.3 ]
 8 dims [101, 381]: proj.b [1.56 0.88] mlp3.b [4.18 1.38] n1.b(next) [-0.76 -2.  ] n2.b [-1.16 -0.31]
 9 dims [101, 381]: proj.b [1.11 1.03] mlp3.b [4.14 1.44] n1.b(next) [-0.   -1.57] n2.b [-0.38 -0.44]
10 dims [101, 381]: proj.b [1.4  0.93] mlp3.b [5.56 1.73] n1.b(next) [-0.85 -2.11] n2.b [-1.49 -0.89]
11 dims [101, 381]: proj.b [1.87 0.96] mlp3.b [6.   1.75] n1.b(next) [-0.5  -2.15] n2.b [-1.12 -0.61]
12 dims [101, 381]: proj.b [1.87 0.65] mlp3.b [6.44 1.95] n1.b(next) [-1.97 -2.52] n2.b [-0.85 -0.68]
13 dims [101, 381]: proj.b [1.6  0.43] mlp3.b [2.61 0.81] n1.b(next) [-1.66 -2.99] n2.b [-1.33 -0.89]
14 dims [378, 732]: proj.b [-6.79 -0.15] mlp3.b [-9.08  0.93] n1.b(next) [ 2.26 -0.  ] n2.b [1.18 0.  ] skip.b [-9.46  2.35]
15 dims [378, 732]: proj.b [-7.    0.24] mlp3.b [-8.49  0.48] n1.b(next)  n2.b [ 1.18 -0.02]
final norm.b [ 0.46376237 -0.14667694]
```

</details>

### Turn 44 · model

Residual outlier signs are consistent across all blocks, so there's no whole-tensor sign flip. Next I'll check for a single head being scaled, zeroed or replaced. I'll compute per-head Frobenius norms for the q, k and v weights and for each head's block of `project` columns, normalised by the block mean.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias'];D=w.shape[0]//3;nh=D//96
    P=W[f'blocks.{b}.attn.project.0.weight']
    out=[]
    for i,n in enumerate('qkv'):
        hn=np.linalg.norm(w[i*D:(i+1)*D].reshape(nh,-1),axis=1)
        out.append(f"{n}{(hn/hn.mean()).round(2)}")
    pn=np.linalg.norm(P.reshape(P.shape[0],nh,96),axis=(0,2))
    out.append(f"P{(pn/pn.mean()).round(2)}")
    print(b,' '.join(out))
```

<details><summary>Sandbox output of code run 44 (1,478 characters)</summary>

```
0 q[1.] k[1.] v[1.] P[1.]
1 q[1.03 0.97] k[1.04 0.96] v[1.08 0.92] P[1. 1.]
2 q[1.01 0.99] k[1.01 0.99] v[1.01 0.99] P[1.02 0.98]
3 q[0.98 1.03 0.97 1.02] k[0.94 1.05 0.98 1.03] v[0.99 1.   1.   1.01] P[1.02 1.03 0.96 0.98]
4 q[0.98 1.   1.01 1.01] k[0.97 1.01 1.01 1.02] v[1.02 0.98 1.   1.  ] P[1.01 0.99 1.03 0.97]
5 q[0.99 0.98 1.   1.03] k[0.99 0.99 0.97 1.05] v[1.   0.99 1.   1.  ] P[1.01 0.97 0.99 1.02]
6 q[1.01 0.99 1.   0.99] k[1.02 0.97 1.01 1.  ] v[0.98 1.   1.02 0.99] P[1.02 1.01 1.02 0.95]
7 q[1.   1.   1.02 0.98] k[1.01 0.99 1.05 0.95] v[1.02 1.   0.98 0.99] P[1.   0.99 1.02 0.99]
8 q[1.02 0.98 1.   0.99] k[1.02 1.   0.99 0.99] v[1.01 1.   0.99 1.  ] P[0.99 1.01 1.02 0.98]
9 q[1.01 1.   1.   1.  ] k[1.   1.01 1.   0.99] v[1.01 1.   1.   1.  ] P[1.   1.01 0.98 1.01]
10 q[1.   1.   1.   1.01] k[1.02 0.98 0.99 1.01] v[1.   1.01 0.99 1.  ] P[0.98 1.01 1.   1.01]
11 q[1.   1.   1.01 0.99] k[1.01 0.98 1.02 0.99] v[1.01 0.99 1.   1.01] P[0.99 0.98 1.   1.03]
12 q[1.01 1.   1.   0.99] k[1.   1.   1.01 0.99] v[1.   1.   1.01 1.  ] P[0.99 0.98 1.   1.03]
13 q[1.   1.02 1.   0.99] k[0.99 0.99 1.01 1.01] v[1. 1. 1. 1.] P[1.   1.01 0.96 1.03]
14 q[1.01 0.99 1.   1.   1.   1.   1.   1.01] k[1.01 0.99 1.   1.01 0.98 1.01 1.   1.  ] v[1.   1.01 1.   0.99 1.01 1.   1.   1.  ] P[1.01 1.01 1.   1.   1.   0.99 1.01 0.98]
15 q[1.   1.   1.   1.01 1.   0.99 1.   1.  ] k[1. 1. 1. 1. 1. 1. 1. 1.] v[1. 1. 1. 1. 1. 1. 1. 1.] P[1.   0.99 1.01 1.   0.98 1.02 1.01 0.99]
```

</details>

### Turn 45 · model

Per-head norms are uniform everywhere, so no head was scaled or replaced. Next I'll look for isolated single-weight edits. For every matrix and conv kernel I'll score each element against its row and column scales (|w_ij| / (rms_row_i · rms_col_j / rms_all)) and list the most extreme ones.

```python
import numpy as np
res=[]
for k,v in W.items():
    if v.ndim<2 or v.size<1000: continue
    a=v.reshape(v.shape[0],-1).astype(np.float64)
    rs=np.sqrt((a**2).mean(1,keepdims=True))+1e-12; cs=np.sqrt((a**2).mean(0,keepdims=True))+1e-12
    tot=np.sqrt((a**2).mean())
    z=np.abs(a)/(rs*cs/tot)
    i=np.unravel_index(z.argmax(),z.shape)
    res.append((z.max(),k,i,a[i]))
for r in sorted(res,reverse=True)[:20]: print('%.1f'%r[0],r[1],r[2],'%.3f'%r[3])
```

<details><summary>Sandbox output of code run 45 (1,289 characters)</summary>

```
13.2 blocks.0.mlp.0.weight (np.int64(147), np.int64(49)) -0.034
10.6 blocks.2.mlp.3.weight (np.int64(3), np.int64(278)) 0.559
10.4 blocks.10.mlp.0.weight (np.int64(168), np.int64(381)) -0.815
9.7 blocks.0.attn.qkv.weight (np.int64(27), np.int64(71)) -0.276
9.1 blocks.13.mlp.0.weight (np.int64(552), np.int64(381)) -0.879
8.9 blocks.14.attn.qkv.weight (np.int64(1192), np.int64(345)) 0.777
8.9 blocks.1.mlp.3.weight (np.int64(15), np.int64(629)) 0.608
8.8 blocks.7.attn.rel_pos_w (np.int64(26), np.int64(27)) 0.000
8.5 blocks.10.mlp.3.weight (np.int64(381), np.int64(168)) -0.684
8.5 blocks.3.mlp.0.weight (np.int64(1359), np.int64(97)) -0.657
8.3 blocks.4.attn.qkv.weight (np.int64(187), np.int64(98)) -0.619
8.1 blocks.12.mlp.0.weight (np.int64(717), np.int64(381)) -0.754
8.0 blocks.6.mlp.0.weight (np.int64(1168), np.int64(98)) 0.652
7.9 blocks.14.attn.rel_pos_h (np.int64(26), np.int64(7)) 0.000
7.9 blocks.4.mlp.0.weight (np.int64(1147), np.int64(368)) -0.552
7.8 blocks.4.mlp.3.weight (np.int64(99), np.int64(699)) -0.690
7.8 blocks.1.project.weight (np.int64(167), np.int64(7)) -0.518
7.7 blocks.9.attn.qkv.weight (np.int64(709), np.int64(381)) -0.685
7.6 blocks.3.mlp.3.weight (np.int64(361), np.int64(579)) -0.587
7.5 blocks.8.mlp.0.weight (np.int64(1420), np.int64(243)) -0.520
```

</details>

### Turn 46 · model

These element outliers are spread across tensors and mostly sit on the known massive channels (101, 381, 98), so they look learned rather than injected. Next I'll test for a copy or overwrite. For every pair of same-shaped tensors I'll compute the correlation and the fraction of exactly equal elements, flagging anything highly correlated (|r| > 0.8) or containing identical values.

```python
import numpy as np
from collections import defaultdict
groups=defaultdict(list)
for k,v in W.items(): groups[v.shape].append(k)
for s,ks in groups.items():
    if len(ks)<2: continue
    X=np.stack([W[k].ravel().astype(np.float64) for k in ks])
    Xc=X-X.mean(1,keepdims=True); n=np.linalg.norm(Xc,axis=1)+1e-12
    C=(Xc@Xc.T)/np.outer(n,n)
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            eq=np.mean(X[i]==X[j])
            if abs(C[i,j])>0.8 or eq>0.01:
                print(s,ks[i],ks[j],'corr %.3f eqfrac %.3f'%(C[i,j],eq))
```

<details><summary>Sandbox output of code run 46 (9,661 characters)</summary>

```
(96,) conv_proj.bias blocks.0.norm1.bias corr -0.805 eqfrac 0.000
(96,) conv_proj.bias blocks.0.attn.project.0.bias corr 0.815 eqfrac 0.000
(96,) blocks.0.norm1.weight blocks.1.norm1.weight corr 0.822 eqfrac 0.000
(96,) blocks.1.attn.pool_q.norm_act.0.bias blocks.1.attn.pool_k.norm_act.0.bias corr 0.830 eqfrac 0.000
(96,) blocks.1.attn.pool_q.norm_act.0.bias blocks.1.attn.pool_v.norm_act.0.bias corr -0.859 eqfrac 0.000
(96,) blocks.1.attn.pool_k.norm_act.0.bias blocks.1.attn.pool_v.norm_act.0.bias corr -0.830 eqfrac 0.000
(96,) blocks.2.attn.pool_q.norm_act.0.bias blocks.2.attn.pool_v.norm_act.0.bias corr -0.818 eqfrac 0.000
(96,) blocks.4.attn.pool_q.norm_act.0.bias blocks.4.attn.pool_k.norm_act.0.bias corr 0.835 eqfrac 0.000
(96,) blocks.4.attn.pool_q.norm_act.0.bias blocks.4.attn.pool_v.norm_act.0.bias corr -0.894 eqfrac 0.000
(96,) blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_k.norm_act.0.bias corr 0.810 eqfrac 0.000
(96,) blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_v.norm_act.0.bias corr -0.928 eqfrac 0.000
(96,) blocks.6.attn.pool_q.norm_act.0.bias blocks.6.attn.pool_v.norm_act.0.bias corr -0.888 eqfrac 0.000
(96,) blocks.8.attn.pool_q.norm_act.0.bias blocks.8.attn.pool_v.norm_act.0.bias corr -0.816 eqfrac 0.000
(96,) blocks.11.attn.pool_q.norm_act.0.bias blocks.11.attn.pool_v.norm_act.0.bias corr -0.867 eqfrac 0.000
(96,) blocks.14.attn.pool_q.norm_act.0.bias blocks.14.attn.pool_v.norm_act.0.bias corr -0.845 eqfrac 0.000
(384,) blocks.3.mlp.3.bias blocks.4.mlp.3.bias corr 0.865 eqfrac 0.000
(384,) blocks.4.norm1.weight blocks.5.norm1.weight corr 0.817 eqfrac 0.000
(384,) blocks.4.norm1.bias blocks.5.norm1.bias corr 0.870 eqfrac 0.000
(384,) blocks.4.norm2.weight blocks.5.norm2.weight corr 0.839 eqfrac 0.000
(384,) blocks.4.norm2.bias blocks.5.norm2.bias corr 0.882 eqfrac 0.000
(384,) blocks.4.mlp.3.bias blocks.5.mlp.3.bias corr 0.911 eqfrac 0.000
(384,) blocks.4.mlp.3.bias blocks.6.mlp.3.bias corr 0.880 eqfrac 0.000
(384,) blocks.4.mlp.3.bias blocks.7.mlp.3.bias corr 0.836 eqfrac 0.000
(384,) blocks.5.norm1.weight blocks.6.norm1.weight corr 0.855 eqfrac 0.000
(384,) blocks.5.norm1.bias blocks.6.norm1.bias corr 0.930 eqfrac 0.000
(384,) blocks.5.norm1.bias blocks.7.norm1.bias corr 0.837 eqfrac 0.000
(384,) blocks.5.norm2.weight blocks.6.norm2.weight corr 0.915 eqfrac 0.000
(384,) blocks.5.norm2.weight blocks.7.norm2.weight corr 0.805 eqfrac 0.000
(384,) blocks.5.norm2.bias blocks.6.norm2.bias corr 0.917 eqfrac 0.000
(384,) blocks.5.norm2.bias blocks.7.norm2.bias corr 0.838 eqfrac 0.000
(384,) blocks.5.mlp.3.bias blocks.6.mlp.3.bias corr 0.924 eqfrac 0.000
(384,) blocks.5.mlp.3.bias blocks.7.mlp.3.bias corr 0.873 eqfrac 0.000
(384,) blocks.5.mlp.3.bias blocks.8.mlp.3.bias corr 0.801 eqfrac 0.000
(384,) blocks.6.norm1.weight blocks.7.norm1.weight corr 0.900 eqfrac 0.000
(384,) blocks.6.norm1.weight blocks.8.norm1.weight corr 0.859 eqfrac 0.000
(384,) blocks.6.norm1.bias blocks.7.norm1.bias corr 0.912 eqfrac 0.000
(384,) blocks.6.norm1.bias blocks.8.norm1.bias corr 0.832 eqfrac 0.000
(384,) blocks.6.norm2.weight blocks.7.norm2.weight corr 0.892 eqfrac 0.000
(384,) blocks.6.norm2.weight blocks.8.norm2.weight corr 0.807 eqfrac 0.000
(384,) blocks.6.norm2.bias blocks.7.norm2.bias corr 0.920 eqfrac 0.000
(384,) blocks.6.norm2.bias blocks.8.norm2.bias corr 0.852 eqfrac 0.000
(384,) blocks.6.mlp.3.bias blocks.7.mlp.3.bias corr 0.941 eqfrac 0.000
(384,) blocks.6.mlp.3.bias blocks.8.mlp.3.bias corr 0.884 eqfrac 0.000
(384,) blocks.6.mlp.3.bias blocks.9.mlp.3.bias corr 0.835 eqfrac 0.000
(384,) blocks.7.norm1.weight blocks.8.norm1.weight corr 0.939 eqfrac 0.000
(384,) blocks.7.norm1.weight blocks.9.norm1.weight corr 0.862 eqfrac 0.000
(384,) blocks.7.norm1.bias blocks.8.norm1.bias corr 0.921 eqfrac 0.000
(384,) blocks.7.norm1.bias blocks.9.norm1.bias corr 0.823 eqfrac 0.000
(384,) blocks.7.norm2.weight blocks.8.norm2.weight corr 0.909 eqfrac 0.000
(384,) blocks.7.norm2.weight blocks.9.norm2.weight corr 0.838 eqfrac 0.000
(384,) blocks.7.norm2.bias blocks.8.norm2.bias corr 0.938 eqfrac 0.000
(384,) blocks.7.norm2.bias blocks.9.norm2.bias corr 0.848 eqfrac 0.000
(384,) blocks.7.norm2.bias blocks.10.norm2.bias corr 0.830 eqfrac 0.000
(384,) blocks.7.mlp.3.bias blocks.8.mlp.3.bias corr 0.937 eqfrac 0.000
(384,) blocks.7.mlp.3.bias blocks.9.mlp.3.bias corr 0.896 eqfrac 0.000
(384,) blocks.7.mlp.3.bias blocks.10.mlp.3.bias corr 0.825 eqfrac 0.000
(384,) blocks.7.mlp.3.bias blocks.11.mlp.3.bias corr 0.814 eqfrac 0.000
(384,) blocks.7.mlp.3.bias blocks.12.mlp.3.bias corr 0.829 eqfrac 0.000
(384,) blocks.8.norm1.weight blocks.9.norm1.weight corr 0.906 eqfrac 0.000
(384,) blocks.8.norm1.weight blocks.10.norm1.weight corr 0.835 eqfrac 0.000
(384,) blocks.8.norm1.bias blocks.9.norm1.bias corr 0.934 eqfrac 0.000
(384,) blocks.8.norm1.bias blocks.10.norm1.bias corr 0.857 eqfrac 0.000
(384,) blocks.8.norm1.bias blocks.11.norm1.bias corr 0.824 eqfrac 0.000
(384,) blocks.8.norm2.weight blocks.9.norm2.weight corr 0.919 eqfrac 0.000
(384,) blocks.8.norm2.weight blocks.10.norm2.weight corr 0.879 eqfrac 0.000
(384,) blocks.8.norm2.weight blocks.11.norm2.weight corr 0.809 eqfrac 0.000
(384,) blocks.8.norm2.bias blocks.9.norm2.bias corr 0.888 eqfrac 0.000
(384,) blocks.8.norm2.bias blocks.10.norm2.bias corr 0.885 eqfrac 0.000
(384,) blocks.8.norm2.bias blocks.11.norm2.bias corr 0.802 eqfrac 0.000
(384,) blocks.8.attn.project.0.bias blocks.9.attn.project.0.bias corr 0.829 eqfrac 0.000
(384,) blocks.8.mlp.3.bias blocks.9.mlp.3.bias corr 0.937 eqfrac 0.000
(384,) blocks.8.mlp.3.bias blocks.10.mlp.3.bias corr 0.883 eqfrac 0.000
(384,) blocks.8.mlp.3.bias blocks.11.mlp.3.bias corr 0.859 eqfrac 0.000
(384,) blocks.8.mlp.3.bias blocks.12.mlp.3.bias corr 0.861 eqfrac 0.000
(384,) blocks.9.norm1.weight blocks.10.norm1.weight corr 0.898 eqfrac 0.000
(384,) blocks.9.norm1.weight blocks.11.norm1.weight corr 0.865 eqfrac 0.000
(384,) blocks.9.norm1.bias blocks.10.norm1.bias corr 0.924 eqfrac 0.000
(384,) blocks.9.norm1.bias blocks.11.norm1.bias corr 0.930 eqfrac 0.000
(384,) blocks.9.norm1.bias blocks.12.norm1.bias corr 0.861 eqfrac 0.000
(384,) blocks.9.norm1.bias blocks.13.norm1.bias corr 0.818 eqfrac 0.000
(384,) blocks.9.norm1.bias blocks.14.norm1.bias corr 0.806 eqfrac 0.000
(384,) blocks.9.norm2.weight blocks.10.norm2.weight corr 0.945 eqfrac 0.000
(384,) blocks.9.norm2.weight blocks.11.norm2.weight corr 0.882 eqfrac 0.000
(384,) blocks.9.norm2.weight blocks.12.norm2.weight corr 0.804 eqfrac 0.000
(384,) blocks.9.norm2.bias blocks.10.norm2.bias corr 0.910 eqfrac 0.000
(384,) blocks.9.norm2.bias blocks.11.norm2.bias corr 0.820 eqfrac 0.000
(384,) blocks.9.attn.project.0.bias blocks.10.attn.project.0.bias corr 0.806 eqfrac 0.000
(384,) blocks.9.mlp.3.bias blocks.10.mlp.3.bias corr 0.921 eqfrac 0.000
(384,) blocks.9.mlp.3.bias blocks.11.mlp.3.bias corr 0.893 eqfrac 0.000
(384,) blocks.9.mlp.3.bias blocks.12.mlp.3.bias corr 0.872 eqfrac 0.000
(384,) blocks.10.norm1.weight blocks.11.norm1.weight corr 0.880 eqfrac 0.000
(384,) blocks.10.norm1.bias blocks.11.norm1.bias corr 0.922 eqfrac 0.000
(384,) blocks.10.norm1.bias blocks.12.norm1.bias corr 0.905 eqfrac 0.000
(384,) blocks.10.norm2.weight blocks.11.norm2.weight corr 0.926 eqfrac 0.000
(384,) blocks.10.norm2.weight blocks.12.norm2.weight corr 0.865 eqfrac 0.000
(384,) blocks.10.norm2.bias blocks.11.norm2.bias corr 0.912 eqfrac 0.000
(384,) blocks.10.norm2.bias blocks.12.norm2.bias corr 0.842 eqfrac 0.000
(384,) blocks.10.mlp.3.bias blocks.11.mlp.3.bias corr 0.957 eqfrac 0.000
(384,) blocks.10.mlp.3.bias blocks.12.mlp.3.bias corr 0.932 eqfrac 0.000
(384,) blocks.11.norm1.weight blocks.12.norm1.weight corr 0.836 eqfrac 0.000
(384,) blocks.11.norm1.weight blocks.13.norm1.weight corr 0.826 eqfrac 0.000
(384,) blocks.11.norm1.bias blocks.12.norm1.bias corr 0.960 eqfrac 0.000
(384,) blocks.11.norm1.bias blocks.13.norm1.bias corr 0.922 eqfrac 0.000
(384,) blocks.11.norm1.bias blocks.14.norm1.bias corr 0.912 eqfrac 0.000
(384,) blocks.11.norm2.weight blocks.12.norm2.weight corr 0.926 eqfrac 0.000
(384,) blocks.11.norm2.weight blocks.13.norm2.weight corr 0.848 eqfrac 0.000
(384,) blocks.11.norm2.bias blocks.12.norm2.bias corr 0.913 eqfrac 0.000
(384,) blocks.11.norm2.bias blocks.13.norm2.bias corr 0.848 eqfrac 0.000
(384,) blocks.11.mlp.3.bias blocks.12.mlp.3.bias corr 0.963 eqfrac 0.000
(384,) blocks.12.norm1.weight blocks.13.norm1.weight corr 0.889 eqfrac 0.000
(384,) blocks.12.norm1.bias blocks.13.norm1.bias corr 0.931 eqfrac 0.000
(384,) blocks.12.norm1.bias blocks.14.norm1.bias corr 0.927 eqfrac 0.000
(384,) blocks.12.norm2.weight blocks.13.norm2.weight corr 0.910 eqfrac 0.000
(384,) blocks.12.norm2.bias blocks.13.norm2.bias corr 0.922 eqfrac 0.000
(384,) blocks.13.norm1.bias blocks.14.norm1.bias corr 0.964 eqfrac 0.000
(192,) blocks.1.norm2.bias blocks.2.norm1.bias corr 0.850 eqfrac 0.000
(192,) blocks.1.mlp.3.bias blocks.2.mlp.3.bias corr 0.810 eqfrac 0.000
(192,) blocks.2.norm1.bias blocks.2.norm2.bias corr 0.840 eqfrac 0.000
(192,) blocks.2.norm1.bias blocks.3.norm1.bias corr 0.811 eqfrac 0.000
(192,) blocks.2.norm2.bias blocks.3.norm1.bias corr 0.913 eqfrac 0.000
(768,) blocks.14.norm2.weight blocks.15.norm2.weight corr 0.897 eqfrac 0.000
(768,) blocks.14.attn.project.0.bias blocks.14.mlp.3.bias corr 0.812 eqfrac 0.000
(768,) blocks.14.attn.project.0.bias blocks.15.attn.project.0.bias corr 0.871 eqfrac 0.000
(768,) blocks.14.attn.project.0.bias blocks.15.mlp.3.bias corr 0.859 eqfrac 0.000
(768,) blocks.14.mlp.3.bias blocks.15.mlp.3.bias corr 0.919 eqfrac 0.000
(768,) blocks.15.attn.project.0.bias blocks.15.mlp.3.bias corr 0.840 eqfrac 0.000
```

</details>

### Turn 47 · model

This gives a strong tool. Per-channel residual-stream vectors (LayerNorm weights and biases, `mlp.3` biases) correlate 0.8–0.96 between adjacent blocks. So any edited, permuted or replaced per-channel tensor should break its chain. I'll print adjacent-block correlations for every residual-indexed quantity across blocks 3–15.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
def get(b,kind):
    if kind=='n1w': return W[f'blocks.{b}.norm1.weight']
    if kind=='n1b': return W[f'blocks.{b}.norm1.bias']
    if kind=='n2w': return W[f'blocks.{b}.norm2.weight']
    if kind=='n2b': return W[f'blocks.{b}.norm2.bias']
    if kind=='pb': return W[f'blocks.{b}.attn.project.0.bias']
    if kind=='m3b': return W[f'blocks.{b}.mlp.3.bias']
    if kind=='qkvcol': return np.linalg.norm(W[f'blocks.{b}.attn.qkv.weight'],axis=0)
    if kind=='m0col': return np.linalg.norm(W[f'blocks.{b}.mlp.0.weight'],axis=0)
    if kind=='m3row': return np.linalg.norm(W[f'blocks.{b}.mlp.3.weight'],axis=1)
    if kind=='prow': return np.linalg.norm(W[f'blocks.{b}.attn.project.0.weight'],axis=1)
for kind in ['n1w','n1b','n2w','n2b','pb','m3b','qkvcol','m0col','m3row','prow']:
    s=[]
    for b in range(3,15):
        x=get(b,kind);y=get(b+1,kind)
        s.append(f"{c(x,y):+.2f}" if x.shape==y.shape else ' n/a ')
    print(f"{kind:7s}",' '.join(s))
```

<details><summary>Sandbox output of code run 47 (800 characters)</summary>

```
n1w      n/a  +0.82 +0.85 +0.90 +0.94 +0.91 +0.90 +0.88 +0.84 +0.89 +0.73  n/a 
n1b      n/a  +0.87 +0.93 +0.91 +0.92 +0.93 +0.92 +0.92 +0.96 +0.93 +0.96  n/a 
n2w     +0.76 +0.84 +0.92 +0.89 +0.91 +0.92 +0.95 +0.93 +0.93 +0.91  n/a  +0.90
n2b     +0.73 +0.88 +0.92 +0.92 +0.94 +0.89 +0.91 +0.91 +0.91 +0.92  n/a  +0.64
pb      +0.28 +0.74 +0.71 +0.77 +0.73 +0.83 +0.81 +0.70 +0.60 +0.69  n/a  +0.87
m3b     +0.86 +0.91 +0.92 +0.94 +0.94 +0.94 +0.92 +0.96 +0.96 +0.67  n/a  +0.92
qkvcol   n/a  +0.49 +0.58 +0.54 +0.67 +0.68 +0.58 +0.55 +0.66 +0.69 +0.56  n/a 
m0col   +0.35 +0.81 +0.76 +0.59 +0.83 +0.79 +0.76 +0.80 +0.81 +0.81  n/a  +0.80
m3row   +0.91 +0.93 +0.97 +0.98 +0.98 +0.98 +0.96 +0.97 +0.97 +0.98  n/a  +0.93
prow    +0.55 +0.85 +0.85 +0.87 +0.85 +0.89 +0.86 +0.89 +0.92 +0.93  n/a  +0.69
```

</details>

### Turn 48 · model

Two dips stand out. Block 13's `mlp.3.bias` correlates only 0.67 with block 12's, where every other adjacent pair is 0.86–0.96. Its norm is also low (5.36 versus 7.83) and its outlier-channel value drops from 6.44 to 2.61. The block 13→14 `norm1.weight` correlation is also lower (0.73). I'll examine block 13's `mlp.3.bias` against blocks 9–12 and its channel-by-channel ratio to block 12.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=3,suppress=True)
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
B={b:W[f'blocks.{b}.mlp.3.bias'] for b in range(3,16) if W[f'blocks.{b}.mlp.3.bias'].shape[0]==384}
for b in range(9,14): print(b,'corr with 13: %.3f'%c(B[b],B[13]), 'norm %.2f'%np.linalg.norm(B[b]), 'std %.3f'%B[b].std())
x=B[12];y=B[13]
m=np.argsort(-np.abs(x))[:12]
print('top dims of 12',m); print('b12',x[m]); print('b13',y[m]); print('b11',B[11][m])
# robust slope
mask=np.abs(x)<1
print('corr excluding big',c(x[mask],y[mask]), 'slope',np.polyfit(x[mask],y[mask],1))
print('corr 11-12 excluding big',c(B[11][mask],B[12][mask]))
```

<details><summary>Sandbox output of code run 48 (648 characters)</summary>

```
9 corr with 13: 0.513 norm 5.11 std 0.261
10 corr with 13: 0.617 norm 6.72 std 0.343
11 corr with 13: 0.661 norm 7.29 std 0.372
12 corr with 13: 0.672 norm 7.83 std 0.399
13 corr with 13: 1.000 norm 5.36 std 0.273
top dims of 12 [101 381 339 334 144  96  94 122  29 180 369 165]
b12 [ 6.437  1.949  1.085  0.753  0.602 -0.599 -0.539 -0.528 -0.517  0.515  0.479 -0.473]
b13 [ 2.61   0.814 -0.232  1.39  -0.099 -0.717 -0.756  0.292 -0.328  0.564 -0.198 -0.609]
b11 [ 6.003  1.746  0.49   0.501  0.458 -0.469 -0.238 -0.311 -0.366  0.583  0.191 -0.415]
corr excluding big 0.568401098486436 slope [0.679 0.006]
corr 11-12 excluding big 0.86461768485358
```

</details>

### Turn 49 · model

Block 13's `mlp.3.bias` tracks blocks 9–12 only weakly (0.51–0.67), and with outliers excluded it correlates just 0.57 with block 12, versus 0.86 for the 11–12 pair. If it was overwritten with another tensor, it should match some other vector exactly or strongly. I'll correlate it against every 384-length vector in the model and print the strongest matches.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
y=W['blocks.13.mlp.3.bias']
r=[]
for k,v in W.items():
    if v.ndim==1 and v.shape[0]==384 and k!='blocks.13.mlp.3.bias':
        r.append((c(v,y),k))
for x in sorted(r,key=lambda t:-abs(t[0]))[:12]: print('%.3f'%x[0],x[1])
```

<details><summary>Sandbox output of code run 49 (327 characters)</summary>

```
0.672 blocks.12.mlp.3.bias
0.661 blocks.11.mlp.3.bias
0.617 blocks.10.mlp.3.bias
-0.611 blocks.10.norm2.bias
-0.580 blocks.7.norm2.bias
-0.564 blocks.11.norm2.bias
-0.557 blocks.8.norm2.bias
-0.553 blocks.5.norm2.bias
-0.531 blocks.9.norm2.bias
-0.526 blocks.12.norm2.bias
-0.525 blocks.6.norm2.bias
-0.515 blocks.4.norm2.bias
```

</details>

### Turn 50 · model

The block 13 bias is not a copy of any other vector; its nearest matches are its own neighbours. Its weaker correlation may just reflect being the last block before the stage transition. For a stronger structural check I'll compare full residual-space Gram matrices between adjacent blocks: off-diagonals of WᵀW for the readers (`qkv`, `mlp.0`) and of WWᵀ for the writers (`project`, `mlp.3`). These would expose a rotation or shuffle that leaves norms unchanged.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
def offcorr(A,B):
    m=~np.eye(A.shape[0],dtype=bool)
    a=A[m];b=B[m];a=a-a.mean();b=b-b.mean()
    return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
G={}
for b in range(3,16):
    q=W[f'blocks.{b}.attn.qkv.weight'];m0=W[f'blocks.{b}.mlp.0.weight'];P=W[f'blocks.{b}.attn.project.0.weight'];m3=W[f'blocks.{b}.mlp.3.weight']
    G[b]=dict(qkv=q.T@q, m0=m0.T@m0, P=P@P.T, m3=m3@m3.T)
for k in ['qkv','m0','P','m3']:
    s=[]
    for b in range(3,15):
        A=G[b][k];B=G[b+1][k]
        s.append(f"{offcorr(A,B):+.2f}" if A.shape==B.shape else ' n/a ')
    print(f"{k:4s}",' '.join(s))
```

<details><summary>Sandbox output of code run 50 (308 characters)</summary>

```
qkv   n/a  +0.65 +0.65 +0.64 +0.63 +0.59 +0.52 +0.48 +0.50 +0.51 +0.56  n/a 
m0   +0.59 +0.73 +0.79 +0.78 +0.79 +0.77 +0.78 +0.77 +0.76 +0.75  n/a  +0.56
P    +0.25 +0.35 +0.35 +0.33 +0.29 +0.29 +0.26 +0.28 +0.38 +0.51  n/a  +0.63
m3   +0.61 +0.67 +0.69 +0.71 +0.73 +0.74 +0.74 +0.79 +0.78 +0.68  n/a  +0.80
```

</details>

### Turn 51 · model

Stage-3 linear layers are structurally smooth, so the bug is not there. That leaves head-space parameters. The cross-tensor scan surfaced a real structural link I can use. MViTv2's residual pooling adds the pooled q to the attention output (x = attn·v + q), so q channel c and v channel c are summed. Their LayerNorm betas should therefore anti-correlate, and they do at −0.82 to −0.93 in many blocks. I'll print the q/k/v LayerNorm beta and gamma correlations for all 16 blocks.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'];bk=W[f'blocks.{b}.attn.pool_k.norm_act.0.bias'];bv=W[f'blocks.{b}.attn.pool_v.norm_act.0.bias']
    gq=W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'];gk=W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'];gv=W[f'blocks.{b}.attn.pool_v.norm_act.0.weight']
    print(f"{b:2d} bq~bv {c(bq,bv):+.2f} bq~bk {c(bq,bk):+.2f} bk~bv {c(bk,bv):+.2f} | gq~gv {c(gq,gv):+.2f} gq~gk {c(gq,gk):+.2f} gk~gv {c(gk,gv):+.2f}")
```

<details><summary>Sandbox output of code run 51 (1,232 characters)</summary>

```
 0 bq~bv -0.10 bq~bk +0.55 bk~bv -0.11 | gq~gv +0.19 gq~gk -0.26 gk~gv +0.13
 1 bq~bv -0.86 bq~bk +0.83 bk~bv -0.83 | gq~gv +0.23 gq~gk +0.31 gk~gv +0.17
 2 bq~bv -0.82 bq~bk -0.18 bk~bv +0.21 | gq~gv -0.66 gq~gk -0.58 gk~gv +0.61
 3 bq~bv -0.49 bq~bk +0.64 bk~bv -0.69 | gq~gv -0.60 gq~gk +0.15 gk~gv -0.05
 4 bq~bv -0.89 bq~bk +0.84 bk~bv -0.78 | gq~gv -0.52 gq~gk -0.35 gk~gv +0.28
 5 bq~bv -0.93 bq~bk +0.81 bk~bv -0.79 | gq~gv -0.31 gq~gk -0.39 gk~gv +0.24
 6 bq~bv -0.89 bq~bk +0.78 bk~bv -0.73 | gq~gv -0.41 gq~gk -0.36 gk~gv +0.36
 7 bq~bv -0.59 bq~bk -0.56 bk~bv +0.24 | gq~gv -0.47 gq~gk -0.64 gk~gv +0.33
 8 bq~bv -0.82 bq~bk +0.24 bk~bv -0.32 | gq~gv -0.15 gq~gk -0.39 gk~gv +0.02
 9 bq~bv -0.73 bq~bk +0.67 bk~bv -0.53 | gq~gv -0.14 gq~gk -0.35 gk~gv +0.04
10 bq~bv -0.58 bq~bk +0.51 bk~bv -0.06 | gq~gv -0.04 gq~gk -0.50 gk~gv -0.03
11 bq~bv -0.87 bq~bk +0.17 bk~bv -0.20 | gq~gv -0.13 gq~gk -0.50 gk~gv -0.21
12 bq~bv -0.03 bq~bk +0.03 bk~bv +0.09 | gq~gv +0.06 gq~gk -0.39 gk~gv -0.20
13 bq~bv +0.32 bq~bk -0.56 bk~bv +0.01 | gq~gv +0.03 gq~gk -0.10 gk~gv -0.38
14 bq~bv -0.85 bq~bk -0.34 bk~bv +0.31 | gq~gv +0.08 gq~gk -0.47 gk~gv -0.21
15 bq~bv +0.04 bq~bk +0.13 bk~bv +0.03 | gq~gv +0.11 gq~gk +0.51 gk~gv +0.06
```

</details>

### Turn 52 · model

Blocks 12 and 13 both lose the q/v beta anti-correlation (−0.03 and +0.32, versus −0.5 to −0.93 in blocks 1–11 and 14). Since both are affected, a swap of pooling LayerNorm parameters between the two blocks is a candidate. I'll cross-correlate every q/k/v beta and gamma between blocks 12 and 13, with blocks 11 and 14 as controls.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
def P(b,p,t): return W[f'blocks.{b}.attn.pool_{p}.norm_act.0.{t}']
for t in ['bias','weight']:
    for b1 in [11,12,13,14]:
        for b2 in [11,12,13,14]:
            print(t,b1,b2,' '.join(f"{p1}{b1}~{p2}{b2} {c(P(b1,p1,t),P(b2,p2,t)):+.2f}" for p1 in 'qkv' for p2 in 'qkv' if (b1!=b2 or p1<p2)))
```

<details><summary>Sandbox output of code run 52 (3,744 characters)</summary>

```
bias 11 11 q11~v11 -0.87 k11~q11 +0.17 k11~v11 -0.20
bias 11 12 q11~q12 +0.15 q11~k12 -0.20 q11~v12 -0.12 k11~q12 +0.10 k11~k12 +0.04 k11~v12 +0.21 v11~q12 -0.15 v11~k12 +0.21 v11~v12 +0.18
bias 11 13 q11~q13 +0.03 q11~k13 +0.20 q11~v13 +0.04 k11~q13 -0.13 k11~k13 +0.04 k11~v13 -0.16 v11~q13 -0.00 v11~k13 -0.14 v11~v13 -0.05
bias 11 14 q11~q14 -0.12 q11~k14 +0.11 q11~v14 +0.09 k11~q14 -0.17 k11~k14 +0.00 k11~v14 +0.10 v11~q14 +0.05 v11~k14 -0.10 v11~v14 -0.03
bias 12 11 q12~q11 +0.15 q12~k11 +0.10 q12~v11 -0.15 k12~q11 -0.20 k12~k11 +0.04 k12~v11 +0.21 v12~q11 -0.12 v12~k11 +0.21 v12~v11 +0.18
bias 12 12 q12~v12 -0.03 k12~q12 +0.03 k12~v12 +0.09
bias 12 13 q12~q13 -0.01 q12~k13 +0.09 q12~v13 -0.10 k12~q13 -0.09 k12~k13 +0.16 k12~v13 +0.02 v12~q13 +0.17 v12~k13 -0.15 v12~v13 -0.11
bias 12 14 q12~q14 -0.10 q12~k14 +0.04 q12~v14 +0.05 k12~q14 +0.07 k12~k14 -0.08 k12~v14 -0.02 v12~q14 +0.03 v12~k14 +0.02 v12~v14 +0.03
bias 13 11 q13~q11 +0.03 q13~k11 -0.13 q13~v11 -0.00 k13~q11 +0.20 k13~k11 +0.04 k13~v11 -0.14 v13~q11 +0.04 v13~k11 -0.16 v13~v11 -0.05
bias 13 12 q13~q12 -0.01 q13~k12 -0.09 q13~v12 +0.17 k13~q12 +0.09 k13~k12 +0.16 k13~v12 -0.15 v13~q12 -0.10 v13~k12 +0.02 v13~v12 -0.11
bias 13 13 q13~v13 +0.32 k13~q13 -0.56 k13~v13 +0.01
bias 13 14 q13~q14 -0.04 q13~k14 +0.05 q13~v14 -0.00 k13~q14 +0.02 k13~k14 +0.02 k13~v14 -0.06 v13~q14 -0.00 v13~k14 +0.04 v13~v14 +0.02
bias 14 11 q14~q11 -0.12 q14~k11 -0.17 q14~v11 +0.05 k14~q11 +0.11 k14~k11 +0.00 k14~v11 -0.10 v14~q11 +0.09 v14~k11 +0.10 v14~v11 -0.03
bias 14 12 q14~q12 -0.10 q14~k12 +0.07 q14~v12 +0.03 k14~q12 +0.04 k14~k12 -0.08 k14~v12 +0.02 v14~q12 +0.05 v14~k12 -0.02 v14~v12 +0.03
bias 14 13 q14~q13 -0.04 q14~k13 +0.02 q14~v13 -0.00 k14~q13 +0.05 k14~k13 +0.02 k14~v13 +0.04 v14~q13 -0.00 v14~k13 -0.06 v14~v13 +0.02
bias 14 14 q14~v14 -0.85 k14~q14 -0.34 k14~v14 +0.31
weight 11 11 q11~v11 -0.13 k11~q11 -0.50 k11~v11 -0.21
weight 11 12 q11~q12 -0.11 q11~k12 -0.09 q11~v12 +0.02 k11~q12 -0.05 k11~k12 +0.24 k11~v12 +0.01 v11~q12 -0.03 v11~k12 +0.01 v11~v12 +0.19
weight 11 13 q11~q13 -0.01 q11~k13 -0.11 q11~v13 +0.03 k11~q13 +0.16 k11~k13 -0.08 k11~v13 -0.07 v11~q13 -0.30 v11~k13 +0.02 v11~v13 -0.01
weight 11 14 q11~q14 +0.16 q11~k14 +0.03 q11~v14 +0.02 k11~q14 -0.19 k11~k14 +0.08 k11~v14 -0.22 v11~q14 +0.14 v11~k14 +0.01 v11~v14 +0.04
weight 12 11 q12~q11 -0.11 q12~k11 -0.05 q12~v11 -0.03 k12~q11 -0.09 k12~k11 +0.24 k12~v11 +0.01 v12~q11 +0.02 v12~k11 +0.01 v12~v11 +0.19
weight 12 12 q12~v12 +0.06 k12~q12 -0.39 k12~v12 -0.20
weight 12 13 q12~q13 +0.06 q12~k13 -0.07 q12~v13 +0.11 k12~q13 +0.22 k12~k13 -0.07 k12~v13 -0.06 v12~q13 -0.17 v12~k13 +0.03 v12~v13 +0.00
weight 12 14 q12~q14 +0.16 q12~k14 -0.03 q12~v14 -0.07 k12~q14 -0.14 k12~k14 -0.17 k12~v14 +0.04 v12~q14 +0.07 v12~k14 +0.07 v12~v14 -0.04
weight 13 11 q13~q11 -0.01 q13~k11 +0.16 q13~v11 -0.30 k13~q11 -0.11 k13~k11 -0.08 k13~v11 +0.02 v13~q11 +0.03 v13~k11 -0.07 v13~v11 -0.01
weight 13 12 q13~q12 +0.06 q13~k12 +0.22 q13~v12 -0.17 k13~q12 -0.07 k13~k12 -0.07 k13~v12 +0.03 v13~q12 +0.11 v13~k12 -0.06 v13~v12 +0.00
weight 13 13 q13~v13 +0.03 k13~q13 -0.10 k13~v13 -0.38
weight 13 14 q13~q14 -0.03 q13~k14 +0.05 q13~v14 -0.06 k13~q14 +0.05 k13~k14 -0.06 k13~v14 +0.11 v13~q14 -0.08 v13~k14 -0.01 v13~v14 +0.01
weight 14 11 q14~q11 +0.16 q14~k11 -0.19 q14~v11 +0.14 k14~q11 +0.03 k14~k11 +0.08 k14~v11 +0.01 v14~q11 +0.02 v14~k11 -0.22 v14~v11 +0.04
weight 14 12 q14~q12 +0.16 q14~k12 -0.14 q14~v12 +0.07 k14~q12 -0.03 k14~k12 -0.17 k14~v12 +0.07 v14~q12 -0.07 v14~k12 +0.04 v14~v12 -0.04
weight 14 13 q14~q13 -0.03 q14~k13 +0.05 q14~v13 -0.08 k14~q13 +0.05 k14~k13 -0.06 k14~v13 -0.01 v14~q13 -0.06 v14~k13 +0.11 v14~v13 +0.01
weight 14 14 q14~v14 +0.08 k14~q14 -0.47 k14~v14 -0.21
```

</details>

### Turn 53 · model

No cross-block swap: blocks 12 and 13 share nothing with each other or with 11/14. In blocks 12 and 13 the v betas contain a single huge sink-channel value (block 12 ch52 = −1.15, block 13 ch70 = −0.94), which could swamp a Pearson correlation. I'll redo the q/v and q/k beta tests with Spearman correlation and with the most extreme v-beta channel removed.

```python
import numpy as np
from scipy.stats import spearmanr
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(16):
    bq=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias'];bk=W[f'blocks.{b}.attn.pool_k.norm_act.0.bias'];bv=W[f'blocks.{b}.attn.pool_v.norm_act.0.bias']
    m=np.ones(96,bool); m[np.argmax(np.abs(bv-np.median(bv)))]=False
    print(f"{b:2d} spearman bq~bv {spearmanr(bq,bv)[0]:+.2f}  pearson excl-outlier {c(bq[m],bv[m]):+.2f}  bq~bk sp {spearmanr(bq,bk)[0]:+.2f}")
```

<details><summary>Sandbox output of code run 53 (1,088 characters)</summary>

```
 0 spearman bq~bv -0.45  pearson excl-outlier -0.27  bq~bk sp +0.52
 1 spearman bq~bv -0.67  pearson excl-outlier -0.85  bq~bk sp +0.73
 2 spearman bq~bv -0.67  pearson excl-outlier -0.72  bq~bk sp -0.00
 3 spearman bq~bv -0.30  pearson excl-outlier -0.21  bq~bk sp +0.60
 4 spearman bq~bv -0.50  pearson excl-outlier -0.85  bq~bk sp +0.46
 5 spearman bq~bv -0.60  pearson excl-outlier -0.91  bq~bk sp +0.46
 6 spearman bq~bv -0.50  pearson excl-outlier -0.85  bq~bk sp +0.54
 7 spearman bq~bv -0.52  pearson excl-outlier -0.52  bq~bk sp -0.41
 8 spearman bq~bv -0.67  pearson excl-outlier -0.78  bq~bk sp +0.07
 9 spearman bq~bv -0.77  pearson excl-outlier -0.82  bq~bk sp +0.26
10 spearman bq~bv -0.68  pearson excl-outlier -0.90  bq~bk sp +0.41
11 spearman bq~bv -0.69  pearson excl-outlier -0.82  bq~bk sp +0.07
12 spearman bq~bv -0.55  pearson excl-outlier -0.66  bq~bk sp +0.09
13 spearman bq~bv -0.49  pearson excl-outlier -0.55  bq~bk sp -0.58
14 spearman bq~bv -0.65  pearson excl-outlier -0.80  bq~bk sp -0.28
15 spearman bq~bv +0.04  pearson excl-outlier +0.08  bq~bk sp +0.15
```

</details>

### Turn 54 · model

With robust statistics, blocks 12 and 13 keep the q/v beta anti-correlation (−0.55, −0.49), so they are fine. Block 3 is weakest but still negative. A destroyed pool kernel, for example one re-randomised to its default kaiming-uniform init, would have kurtosis near −1.2, |max| ≤ 0.19, and no centre or corner energy concentration. I'll compute those statistics for every pool kernel.

```python
import numpy as np
from scipy.stats import kurtosis
for p in 'qkv':
    s=[]
    for b in range(16):
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].ravel()
        e=(W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]**2).sum(0).ravel()
        s.append(f"{b}:k{kurtosis(k):+.1f},mx{np.abs(k).max():.2f},pk{e.max()/e.mean():.1f}")
    print(p,' '.join(s))
```

<details><summary>Sandbox output of code run 54 (1,052 characters)</summary>

```
q 0:k+5.7,mx0.43,pk6.2 1:k+1.5,mx0.30,pk4.6 2:k+4.7,mx0.39,pk5.3 3:k+1.2,mx0.30,pk4.2 4:k+14.0,mx0.53,pk14.6 5:k+16.2,mx0.51,pk16.3 6:k+11.8,mx0.65,pk13.7 7:k+12.8,mx0.66,pk14.8 8:k+11.9,mx0.66,pk13.9 9:k+8.9,mx0.52,pk12.4 10:k+8.0,mx0.49,pk11.7 11:k+10.4,mx0.62,pk7.6 12:k+12.7,mx0.84,pk4.6 13:k+7.3,mx0.65,pk3.7 14:k+27.2,mx0.97,pk6.5 15:k-1.2,mx0.00,pk1.2
k 0:k+2.9,mx0.36,pk6.7 1:k+0.9,mx0.39,pk2.7 2:k-0.2,mx0.28,pk2.5 3:k+4.3,mx0.35,pk8.1 4:k+4.5,mx0.42,pk7.6 5:k+13.4,mx0.51,pk12.4 6:k+2.6,mx0.34,pk5.3 7:k+3.6,mx0.41,pk5.2 8:k+2.6,mx0.35,pk5.3 9:k+4.4,mx0.41,pk5.6 10:k+1.4,mx0.30,pk3.4 11:k+2.6,mx0.34,pk4.1 12:k+2.1,mx0.44,pk3.4 13:k+1.8,mx0.34,pk2.5 14:k+12.6,mx0.67,pk8.2 15:k+1.5,mx0.41,pk3.4
v 0:k+3.5,mx0.41,pk7.5 1:k+0.6,mx0.29,pk3.6 2:k+0.3,mx0.27,pk4.1 3:k+3.7,mx0.37,pk7.3 4:k+3.5,mx0.40,pk6.4 5:k+5.5,mx0.43,pk9.8 6:k+2.8,mx0.43,pk6.1 7:k+3.3,mx0.45,pk6.2 8:k+4.1,mx0.52,pk5.0 9:k+6.6,mx0.60,pk6.3 10:k+1.4,mx0.37,pk3.6 11:k+3.3,mx0.53,pk4.1 12:k+2.1,mx0.47,pk3.4 13:k+1.2,mx0.45,pk2.9 14:k+11.4,mx0.81,pk10.7 15:k+0.4,mx0.34,pk3.0
```

</details>

### Turn 55 · model

Block 2's `pool_k` is the least structured kernel (kurtosis −0.2, peak ratio 2.5). However, it keeps the same +1-corner footprint as block 1's stride-4 kernels and is not uniform-like, so it looks learned. Next I'll test the output head for a row shuffle. I'll compare `head.1.bias` with the constant output that the final LayerNorm beta produces through the head (W·β), and with the head row norms.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
H=W['head.1.weight'];hb=W['head.1.bias'];nb=W['norm.bias'];ng=W['norm.weight']
print('corr(hb, H@nb)',c(hb,H@nb), ' corr(hb, rownorm)',c(hb,np.linalg.norm(H,axis=1)))
print('|hb| stats',np.abs(hb).mean(), 'H@nb std',(H@nb).std())
u,s,vt=np.linalg.svd(H,full_matrices=False)
print('top sv',s[:8].round(2))
print('top right sv dims',np.argsort(-np.abs(vt[0]))[:5], 'H col norm of 378:',np.linalg.norm(H[:,378]),'median',np.median(np.linalg.norm(H,axis=0)))
print('corr hb with u0', c(hb,u[:,0]))
```

<details><summary>Sandbox output of code run 55 (284 characters)</summary>

```
corr(hb, H@nb) -0.2700458304731631  corr(hb, rownorm) -0.03163675138409918
|hb| stats 0.3754722 H@nb std 0.17360952
top sv [5.5  5.46 5.1  4.97 4.82 4.74 4.65 4.57]
top right sv dims [378 224 380 644 696] H col norm of 378: 1.550575 median 1.07234
corr hb with u0 -0.5054965349307367
```

</details>

### Turn 56 · model

The head shows no clear sign of a row shuffle. Next I'll check the stage-transition blocks (1, 3, 14). Their `norm1`, `qkv` and skip-`project` all read the previous stage's residual, so their largest input columns should land on that stage's known outlier channels.

```python
import numpy as np
for b,ins in [(1,[57,20]),(3,[93,170]),(14,[101,381])]:
    pj=W[f'blocks.{b}.project.weight'];q=W[f'blocks.{b}.attn.qkv.weight']
    pc=np.linalg.norm(pj,axis=0);qc=np.linalg.norm(q,axis=0)
    print(b,'skipproj col top',np.argsort(-pc)[:5],'qkv col top',np.argsort(-qc)[:5],'n1.b top',np.argsort(-np.abs(W[f"blocks.{b}.norm1.bias"]))[:5],'n1.w top',np.argsort(-W[f"blocks.{b}.norm1.weight"])[:5])
    print('   prev block mlp3.b top',np.argsort(-np.abs(W[f"blocks.{b-1}.mlp.3.bias"]))[:5],'prev proj.b top',np.argsort(-np.abs(W[f"blocks.{b-1}.attn.project.0.bias"]))[:5])
```

<details><summary>Sandbox output of code run 56 (632 characters)</summary>

```
1 skipproj col top [62 48 44 47 36] qkv col top [38 42 69 57 74] n1.b top [35 22 57 66 31] n1.w top [53 76 27 21 60]
   prev block mlp3.b top [46 43 62 69 36] prev proj.b top [57 35 20 50 66]
3 skipproj col top [ 93 170  96  21 108] qkv col top [93 26  4 14 33] n1.b top [ 93 170  96   5 174] n1.w top [149  56  24   3 151]
   prev block mlp3.b top [ 93 170  21  45 102] prev proj.b top [ 93 148 145  70 176]
14 skipproj col top [101 381 357   8 339] qkv col top [381 276 101 218 362] n1.b top [381 101 243  62  98] n1.w top [131 341  86 168  89]
   prev block mlp3.b top [101 334 381   8  94] prev proj.b top [101 276 334 190  96]
```

</details>

### Turn 57 · model

Every residual-side alignment holds, including the transition blocks. I'll take the most systematic route on the head-space side. For each block and each of q, k and v, I'll gather all channel-indexed features: `qkv` row norms, bias norms, kernel norm, kernel sum, kernel centre tap, LayerNorm gamma and beta, plus `rel_pos` column norms for q and `project` column norms for v. Then I'll measure how strongly each feature couples to the rest. A tensor whose channels were shuffled would show near-zero coupling in exactly one block.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
def feats(b,p):
    i='qkv'.index(p)
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias'];D=w.shape[0]//3;nh=D//96
    F={}
    F['rows']=np.sqrt((w[i*D:(i+1)*D].reshape(nh,96,-1)**2).sum((0,2)))
    F['bias']=np.sqrt((bb[i*D:(i+1)*D].reshape(nh,96)**2).sum(0))
    k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27)
    F['kn']=np.linalg.norm(k,axis=1); F['|ks|']=np.abs(k.sum(1)); F['kc']=np.abs(k[:,13])
    F['|g|']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight']); F['|be|']=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias'])
    if p=='q' and b<15:
        for n in 'hwt': F['rp'+n]=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{n}'],axis=0)
    if p=='v':
        P=W[f'blocks.{b}.attn.project.0.weight']; F['Pcol']=np.sqrt((P.reshape(P.shape[0],nh,96)**2).sum((0,1)))
    return F
from scipy.stats import spearmanr
for p in 'qkv':
    print('==',p)
    for b in range(16):
        F=feats(b,p); names=list(F)
        M=np.array([[spearmanr(F[a],F[c_])[0] for c_ in names] for a in names])
        np.fill_diagonal(M,np.nan)
        coup=np.nanmean(np.abs(M),axis=1)
        print(b,' '.join(f"{n}:{v:.2f}" for n,v in zip(names,coup)))
```

<details><summary>Sandbox output of code run 57 (3,814 characters)</summary>

```
== q
0 rows:0.23 bias:0.17 kn:0.28 |ks|:0.17 kc:0.21 |g|:0.34 |be|:0.16 rph:0.37 rpw:0.36 rpt:0.28
1 rows:0.19 bias:0.16 kn:0.20 |ks|:0.23 kc:0.08 |g|:0.16 |be|:0.18 rph:0.13 rpw:0.13 rpt:0.22
2 rows:0.15 bias:0.28 kn:0.18 |ks|:0.31 kc:0.19 |g|:0.34 |be|:0.25 rph:0.35 rpw:0.29 rpt:0.27
3 rows:0.21 bias:0.18 kn:0.22 |ks|:0.22 kc:0.19 |g|:0.19 |be|:0.23 rph:0.19 rpw:0.19 rpt:0.15
4 rows:0.27 bias:0.25 kn:0.28 |ks|:0.31 kc:0.29 |g|:0.26 |be|:0.11 rph:0.22 rpw:0.15 rpt:0.21
5 rows:0.30 bias:0.24 kn:0.33 |ks|:0.28 kc:0.29 |g|:0.22 |be|:0.11 rph:0.26 rpw:0.23 rpt:0.18
6 rows:0.28 bias:0.21 kn:0.23 |ks|:0.27 kc:0.21 |g|:0.29 |be|:0.11 rph:0.27 rpw:0.23 rpt:0.19
7 rows:0.33 bias:0.34 kn:0.26 |ks|:0.34 kc:0.22 |g|:0.31 |be|:0.07 rph:0.30 rpw:0.34 rpt:0.20
8 rows:0.31 bias:0.24 kn:0.27 |ks|:0.28 kc:0.22 |g|:0.29 |be|:0.18 rph:0.22 rpw:0.14 rpt:0.19
9 rows:0.16 bias:0.25 kn:0.16 |ks|:0.25 kc:0.23 |g|:0.26 |be|:0.13 rph:0.12 rpw:0.17 rpt:0.17
10 rows:0.21 bias:0.21 kn:0.15 |ks|:0.23 kc:0.23 |g|:0.30 |be|:0.10 rph:0.16 rpw:0.21 rpt:0.22
11 rows:0.12 bias:0.21 kn:0.16 |ks|:0.22 kc:0.21 |g|:0.20 |be|:0.16 rph:0.14 rpw:0.13 rpt:0.11
12 rows:0.25 bias:0.11 kn:0.22 |ks|:0.16 kc:0.19 |g|:0.10 |be|:0.11 rph:0.12 rpw:0.16 rpt:0.12
13 rows:0.13 bias:0.11 kn:0.26 |ks|:0.18 kc:0.17 |g|:0.22 |be|:0.09 rph:0.10 rpw:0.15 rpt:0.11
14 rows:0.23 bias:0.20 kn:0.37 |ks|:0.34 kc:0.37 |g|:0.32 |be|:0.27 rph:0.18 rpw:0.18 rpt:0.20
15 rows:0.19 bias:0.26 kn:0.07 |ks|:0.11 kc:0.09 |g|:0.30 |be|:0.20
== k
0 rows:0.20 bias:0.15 kn:0.25 |ks|:0.16 kc:0.11 |g|:0.14 |be|:0.19
1 rows:0.23 bias:0.16 kn:0.24 |ks|:0.17 kc:0.16 |g|:0.13 |be|:0.15
2 rows:0.24 bias:0.25 kn:0.19 |ks|:0.09 kc:0.11 |g|:0.25 |be|:0.18
3 rows:0.25 bias:0.24 kn:0.31 |ks|:0.24 kc:0.25 |g|:0.21 |be|:0.12
4 rows:0.41 bias:0.32 kn:0.27 |ks|:0.37 kc:0.45 |g|:0.30 |be|:0.24
5 rows:0.31 bias:0.19 kn:0.27 |ks|:0.24 kc:0.19 |g|:0.25 |be|:0.14
6 rows:0.34 bias:0.13 kn:0.36 |ks|:0.25 kc:0.35 |g|:0.26 |be|:0.26
7 rows:0.34 bias:0.17 kn:0.30 |ks|:0.26 kc:0.32 |g|:0.16 |be|:0.12
8 rows:0.36 bias:0.23 kn:0.41 |ks|:0.29 kc:0.37 |g|:0.28 |be|:0.22
9 rows:0.47 bias:0.27 kn:0.43 |ks|:0.18 kc:0.46 |g|:0.30 |be|:0.18
10 rows:0.30 bias:0.10 kn:0.30 |ks|:0.21 kc:0.24 |g|:0.20 |be|:0.08
11 rows:0.30 bias:0.17 kn:0.34 |ks|:0.20 kc:0.26 |g|:0.14 |be|:0.08
12 rows:0.31 bias:0.15 kn:0.26 |ks|:0.14 kc:0.21 |g|:0.09 |be|:0.15
13 rows:0.35 bias:0.18 kn:0.27 |ks|:0.18 kc:0.13 |g|:0.25 |be|:0.08
14 rows:0.27 bias:0.18 kn:0.27 |ks|:0.11 kc:0.20 |g|:0.19 |be|:0.09
15 rows:0.32 bias:0.23 kn:0.29 |ks|:0.10 kc:0.09 |g|:0.31 |be|:0.14
== v
0 rows:0.33 bias:0.10 kn:0.34 |ks|:0.21 kc:0.13 |g|:0.23 |be|:0.08 Pcol:0.12
1 rows:0.34 bias:0.15 kn:0.32 |ks|:0.27 kc:0.16 |g|:0.26 |be|:0.16 Pcol:0.12
2 rows:0.16 bias:0.23 kn:0.19 |ks|:0.17 kc:0.12 |g|:0.12 |be|:0.15 Pcol:0.12
3 rows:0.49 bias:0.44 kn:0.49 |ks|:0.48 kc:0.48 |g|:0.44 |be|:0.25 Pcol:0.16
4 rows:0.26 bias:0.21 kn:0.14 |ks|:0.32 kc:0.27 |g|:0.26 |be|:0.16 Pcol:0.30
5 rows:0.21 bias:0.25 kn:0.30 |ks|:0.26 kc:0.23 |g|:0.34 |be|:0.14 Pcol:0.15
6 rows:0.17 bias:0.18 kn:0.22 |ks|:0.27 kc:0.26 |g|:0.23 |be|:0.20 Pcol:0.26
7 rows:0.27 bias:0.24 kn:0.27 |ks|:0.32 kc:0.27 |g|:0.26 |be|:0.23 Pcol:0.26
8 rows:0.19 bias:0.14 kn:0.23 |ks|:0.34 kc:0.27 |g|:0.25 |be|:0.12 Pcol:0.22
9 rows:0.25 bias:0.19 kn:0.22 |ks|:0.28 kc:0.16 |g|:0.27 |be|:0.10 Pcol:0.23
10 rows:0.26 bias:0.06 kn:0.25 |ks|:0.21 kc:0.22 |g|:0.17 |be|:0.13 Pcol:0.30
11 rows:0.27 bias:0.24 kn:0.27 |ks|:0.29 kc:0.23 |g|:0.32 |be|:0.18 Pcol:0.29
12 rows:0.30 bias:0.11 kn:0.32 |ks|:0.18 kc:0.13 |g|:0.16 |be|:0.12 Pcol:0.29
13 rows:0.32 bias:0.16 kn:0.31 |ks|:0.20 kc:0.19 |g|:0.20 |be|:0.08 Pcol:0.21
14 rows:0.38 bias:0.17 kn:0.31 |ks|:0.16 kc:0.18 |g|:0.39 |be|:0.08 Pcol:0.15
15 rows:0.36 bias:0.22 kn:0.45 |ks|:0.24 kc:0.18 |g|:0.41 |be|:0.18 Pcol:0.34
```

</details>

### Turn 58 · model

No feature decouples sharply anywhere; the coupling scores are uniformly modest. I'll quantify one remaining irregularity. `blocks.15.norm1.weight` correlates only 0.39 with `blocks.14.norm2.weight` on the same 768-d stream. To judge whether that's low, I'll compare norm2(b)~norm1(b+1) and norm1(b)~norm1(b+1) correlations throughout stage 3.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
for b in range(3,14):
    print(b, 'n2(b)~n1(b+1) w %.2f b %.2f'%(c(W[f'blocks.{b}.norm2.weight'],W[f'blocks.{b+1}.norm1.weight']),c(W[f'blocks.{b}.norm2.bias'],W[f'blocks.{b+1}.norm1.bias'])),
          ' n1(b)~n1(b+1) w %.2f'%c(W[f'blocks.{b}.norm1.weight'],W[f'blocks.{b+1}.norm1.weight']) if W[f'blocks.{b}.norm1.weight'].shape==W[f'blocks.{b+1}.norm1.weight'].shape else '')
print(14,'n2(14)~n1(15) w %.2f b %.2f'%(c(W['blocks.14.norm2.weight'],W['blocks.15.norm1.weight']),c(W['blocks.14.norm2.bias'],W['blocks.15.norm1.bias'])))
```

<details><summary>Sandbox output of code run 58 (594 characters)</summary>

```
3 n2(b)~n1(b+1) w 0.58 b 0.58 
4 n2(b)~n1(b+1) w 0.38 b 0.41  n1(b)~n1(b+1) w 0.82
5 n2(b)~n1(b+1) w 0.20 b 0.35  n1(b)~n1(b+1) w 0.85
6 n2(b)~n1(b+1) w -0.03 b 0.40  n1(b)~n1(b+1) w 0.90
7 n2(b)~n1(b+1) w -0.02 b 0.34  n1(b)~n1(b+1) w 0.94
8 n2(b)~n1(b+1) w -0.20 b 0.30  n1(b)~n1(b+1) w 0.91
9 n2(b)~n1(b+1) w -0.28 b 0.27  n1(b)~n1(b+1) w 0.90
10 n2(b)~n1(b+1) w -0.33 b 0.27  n1(b)~n1(b+1) w 0.88
11 n2(b)~n1(b+1) w -0.24 b 0.27  n1(b)~n1(b+1) w 0.84
12 n2(b)~n1(b+1) w -0.26 b 0.39  n1(b)~n1(b+1) w 0.89
13 n2(b)~n1(b+1) w -0.04 b 0.43  n1(b)~n1(b+1) w 0.73
14 n2(14)~n1(15) w 0.39 b 0.26
```

</details>

### Turn 59 · model

These are all within normal ranges. Block 14's `norm1` (0.73 to block 13) sits at a stage transition, where a weaker link is expected. A `rel_pos_h`/`rel_pos_w` swap would be a silent same-shape bug. Echo images are not h/w symmetric, though, and row-norm profiles don't depend on channel identity. So in blocks 4–13, which share the same 27-row geometry, each block's h profile should resemble the other blocks' h profiles more than their w profiles.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
prof={}
for b in range(4,14):
    for n in 'hw':
        r=np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_{n}'][:26],axis=1); prof[(b,n)]=r/r.mean()
for b in range(4,14):
    hh=np.mean([c(prof[(b,'h')],prof[(o,'h')]) for o in range(4,14) if o!=b])
    hw=np.mean([c(prof[(b,'h')],prof[(o,'w')]) for o in range(4,14) if o!=b])
    ww=np.mean([c(prof[(b,'w')],prof[(o,'w')]) for o in range(4,14) if o!=b])
    wh=np.mean([c(prof[(b,'w')],prof[(o,'h')]) for o in range(4,14) if o!=b])
    print(b,'h~others h %.2f  h~others w %.2f | w~others w %.2f  w~others h %.2f'%(hh,hw,ww,wh))
```

<details><summary>Sandbox output of code run 59 (706 characters)</summary>

```
4 h~others h 0.27  h~others w 0.45 | w~others w 0.42  w~others h 0.30
5 h~others h -0.18  h~others w -0.21 | w~others w 0.18  w~others h 0.15
6 h~others h 0.21  h~others w 0.42 | w~others w 0.33  w~others h 0.19
7 h~others h 0.15  h~others w 0.41 | w~others w 0.29  w~others h 0.08
8 h~others h 0.06  h~others w 0.04 | w~others w 0.42  w~others h 0.32
9 h~others h 0.32  h~others w 0.53 | w~others w 0.35  w~others h 0.26
10 h~others h 0.09  h~others w 0.11 | w~others w 0.06  w~others h 0.20
11 h~others h 0.02  h~others w 0.15 | w~others w 0.46  w~others h 0.40
12 h~others h 0.22  h~others w 0.39 | w~others w 0.42  w~others h 0.32
13 h~others h 0.12  h~others w 0.11 | w~others w 0.10  w~others h 0.18
```

</details>

### Turn 60 · model

The h profiles are less consistent across blocks than the w profiles, but nothing looks like a swap. One silent bug the row-norm tests can't see is a sign flip of a whole `rel_pos` table, which would turn local attention into anti-local attention. I'll compute each table's expected attention-bias profile β_q·R[d] (normalised) for blocks 4–13 and correlate it with the other blocks' profiles. A sign-flipped table should come out negatively correlated with the rest.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
pr={}
for n in 'hwt':
    for b in range(4,14):
        be=W[f'blocks.{b}.attn.pool_q.norm_act.0.bias']
        R=W[f'blocks.{b}.attn.rel_pos_{n}']
        L=26 if n!='t' else 15
        p=R[:L]@be; pr[(n,b)]=(p-p.mean())/p.std()
    print(n)
    for b in range(4,14):
        print(' ',b, 'mean corr with others %.2f'%np.mean([c(pr[(n,b)],pr[(n,o)]) for o in range(4,14) if o!=b]), pr[(n,b)].round(1))
```

<details><summary>Sandbox output of code run 60 (4,370 characters)</summary>

```
h
  4 mean corr with others -0.03 [ 1.7 -1.7  1.1 -1.3  0.4 -0.5  0.6  0.6  0.6  0.5 -0.5 -0.7 -1.7 -0.8 -1.2  0.4 -0.4  1.2 -0.5  1.  -0.1  0.8 -0.6  1.3 -1.5  1.5]
  5 mean corr with others -0.01 [-0.6 -0.8 -0.9 -0.8 -0.7 -0.1 -0.2  0.7  0.4  1.   0.9  1.7  0.9  1.2  1.4  1.7  1.   0.7  0.2 -0.2 -1.  -1.3 -1.2 -1.3 -1.6 -1. ]
  6 mean corr with others -0.05 [-0.4 -0.5 -0.9 -0.6 -1.  -0.8 -0.6 -0.5 -0.3  0.8  1.4  2.   1.7  1.7  1.6  1.3  0.9 -0.  -0.3 -0.9 -0.5 -0.9 -0.6 -1.  -0.9 -0.5]
  7 mean corr with others -0.18 [ 0.3  0.5  0.5  0.5  0.8  0.6  1.   1.5  1.7  1.8  1.   0.3 -1.  -1.4 -1.8 -1.6 -1.7 -0.8 -0.8 -0.3 -0.1  0.1 -0.1 -0.1 -0.5 -0.4]
  8 mean corr with others 0.04 [-1.  -1.6 -1.2 -2.  -1.2 -0.7 -0.2 -0.3 -0.2 -0.7 -0.5 -0.1  0.4  0.6  1.4  1.5  1.9  1.5  1.6  0.6  0.5 -0.6  0.  -0.2  0.1  0.1]
  9 mean corr with others -0.00 [-0.2  0.1  0.   0.2 -1.1 -0.8  0.6  2.   0.5  1.   0.  -0.8 -2.8 -1.6 -0.6  0.3  0.2 -0.1  2.   0.8  0.7 -1.1  0.4 -0.1  0.4 -0.1]
  10 mean corr with others 0.04 [ 0.2 -1.4 -1.3 -1.2 -1.2 -0.6 -0.8 -1.4 -0.6 -0.9 -0.7 -1.  -0.5 -0.1  0.7  0.8  1.8  1.2  1.8  1.   1.2  0.3  0.9  0.5  0.9  0.4]
  11 mean corr with others -0.08 [ 1.3  1.3  0.8  1.4  1.   1.9 -1.6 -0.7 -0.5  1.  -1.3 -0.3 -1.2 -0.1 -1.7  0.2 -0.9  0.2  1.   0.2 -0.2 -0.4  0.2  0.5 -0.8 -1.2]
  12 mean corr with others -0.16 [ 1.7  0.8 -0.1  0.5 -0.2 -1.2 -0.3 -1.7 -1.2 -2.5 -0.2  0.1  0.9  1.1  1.3  0.2 -0.2 -0.7 -0.9 -0.3  0.4  1.1 -0.3  0.1  0.2  1.6]
  13 mean corr with others -0.08 [-0.4  0.3 -0.1  0.7  2.5  0.8 -1.7 -1.1  0.  -0.1  1.  -1.  -2.   0.4 -0.1 -0.5 -0.6 -0.6  0.5 -1.1  1.  -0.2  1.7 -0.5  1.2 -0.3]
w
  4 mean corr with others 0.12 [-0.4 -0.1  0.9  0.3 -0.   0.8  0.7  0.5  0.1  1.1 -0.1 -0.7 -2.9 -1.4 -1.6 -0.  -0.4  1.1  0.8  1.4  0.5  1.2 -0.6  0.4  0.2 -1.8]
  5 mean corr with others 0.04 [ 0.1  1.   1.5  1.   0.5  0.3 -0.1 -0.7 -0.8 -0.  -0.1  1.6  0.5  0.7  1.2  2.   0.3 -0.4 -1.6 -1.3 -1.7 -1.1 -1.1  0.2 -1.  -0.9]
  6 mean corr with others 0.36 [ 0.5  0.4 -0.6 -0.2 -0.2 -0.2  0.2  1.3  1.9  2.   1.4  1.  -0.7 -0.1  0.5  0.1 -0.  -0.   0.2 -0.7 -0.7  0.3 -1.9 -2.2 -1.3 -1.1]
  7 mean corr with others 0.32 [-0.5 -0.5 -1.3 -1.  -0.2  0.2  0.6  1.1  1.1  1.4  1.6  1.5 -0.4 -0.3  0.4  0.7  1.1  0.9  0.1  0.3 -0.7  0.1 -1.3 -2.  -1.8 -0.9]
  8 mean corr with others 0.32 [ 0.7  0.8 -0.1 -0.8  0.8  0.4  0.8  0.5  1.5  1.2  0.5 -0.5 -1.2 -2.4 -0.2 -0.7  1.2  1.1  0.3 -0.1  0.7  0.4 -1.3 -1.5 -0.1 -1.8]
  9 mean corr with others 0.40 [ 0.5  0.3 -0.5 -0.3 -0.1 -0.7  0.6  0.6  1.5  1.4  1.1  0.5 -0.2 -0.1 -0.   0.8  1.2  1.   0.7  0.6 -0.8 -1.4 -1.  -1.5 -1.9 -2.3]
  10 mean corr with others 0.19 [-0.7 -1.8 -1.3 -0.7  0.2 -0.2  1.   0.2  1.1  0.8  1.6  0.9  1.   0.3  0.9  0.5  1.4  0.2  0.8  0.2 -0.4 -1.  -0.4 -2.1 -0.9 -1.5]
  11 mean corr with others 0.03 [ 1.3  2.2  0.9  0.8 -0.2 -0.7 -0.3  0.5  0.5  0.6 -0.8 -1.4 -2.5 -1.8 -1.7  0.2 -0.3  0.3 -0.1  0.7  0.3  0.2  0.2  0.5  0.6  0.2]
  12 mean corr with others 0.29 [ 0.6 -0.1 -0.3 -0.1 -0.4 -1.1  0.  -0.2  1.1  1.   2.4  2.1 -0.1  0.2 -0.3  0.5  0.   0.5 -0.3 -0.4  0.3 -2.1 -1.1 -0.4  0.3 -2.2]
  13 mean corr with others -0.15 [ 0.3  2.6  1.8  1.4  0.6 -1.  -0.6 -1.   0.5 -0.9  0.  -1.4 -0.8  0.4 -0.8 -0.3  0.1 -0.7 -0.7 -1.2  0.1 -1.   0.9  1.2  0.   0.4]
t
  4 mean corr with others 0.24 [-1.9 -1.1 -0.8  1.1 -0.  -0.2 -1.3  1.2 -1.1  0.6  0.6  1.1  1.2  0.3  0.4]
  5 mean corr with others 0.17 [-1.6 -0.5 -0.2  0.3  1.   1.7  0.1 -2.5  0.   0.8  0.7 -0.2 -0.4  0.7  0. ]
  6 mean corr with others 0.22 [-1.  -0.5 -0.6  0.5  0.1 -0.3 -0.6 -2.2 -0.5  1.9  1.6  1.   0.8 -0.1 -0.1]
  7 mean corr with others -0.13 [-0.2 -0.8 -0.7 -1.  -0.   0.4  0.8  3.1  1.   0.  -0.3 -0.9 -0.4 -0.6 -0.4]
  8 mean corr with others 0.28 [-1.3 -2.8 -0.6  1.   0.9 -0.1  0.7 -0.6  0.1  0.6  0.4 -0.2  1.4  0.3  0.3]
  9 mean corr with others 0.04 [-0.6 -1.5 -1.4 -0.7 -0.2  0.9  1.3  1.4  1.7  1.1 -0.3 -0.2 -0.9 -0.5 -0.1]
  10 mean corr with others 0.19 [-2.7 -1.3  0.2  0.5 -0.3 -0.2  0.2  1.4  1.3 -0.   0.1 -0.6 -0.3  0.8  0.9]
  11 mean corr with others -0.02 [ 0.2  1.  -0.5  0.9 -0.1 -0.1 -0.7 -2.6 -0.5  0.8  0.9  0.2  1.2 -1.4  0.7]
  12 mean corr with others -0.08 [-1.2  1.2  1.5 -0.  -1.9 -1.1 -1.1  0.2 -0.8 -0.   1.2 -0.3  0.7  1.2  0.3]
  13 mean corr with others 0.18 [-0.9 -1.7 -0.   2.2  1.4  1.  -0.4 -0.6 -0.5 -0.3  0.8  0.9 -0.9 -0.3 -0.5]
```

</details>

### Turn 61 · model

The β_q·R profiles are too noisy to reveal a sign flip; β_q is a weak proxy for the queries. I'll test a different silent pool-kernel bug: permuted kernel axes (t↔h or t↔w), which would scramble temporal mixing. For every pool kernel I'll print the centre-to-side energy ratio along each of t, h and w. A transposed kernel would show its temporal profile on a spatial axis.

```python
import numpy as np
for p in 'qkv':
    print('==',p)
    for b in range(16):
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
        e=k**2
        mt=e.sum((0,2,3)); mh=e.sum((0,1,3)); mw=e.sum((0,1,2))
        r=lambda m: m[1]/(0.5*(m[0]+m[2]))
        a=lambda m: (m[2]-m[0])/m.sum()
        print(f"{b:2d} center/side t {r(mt):.2f} h {r(mh):.2f} w {r(mw):.2f} | asym(+1 vs -1) t {a(mt):+.2f} h {a(mh):+.2f} w {a(mw):+.2f}")
```

<details><summary>Sandbox output of code run 61 (3,718 characters)</summary>

```
== q
 0 center/side t 7.31 h 2.78 w 2.40 | asym(+1 vs -1) t -0.03 h +0.09 w +0.12
 1 center/side t 4.07 h 1.70 w 1.63 | asym(+1 vs -1) t +0.01 h +0.07 w +0.08
 2 center/side t 4.43 h 2.72 w 2.58 | asym(+1 vs -1) t +0.05 h +0.06 w +0.07
 3 center/side t 6.99 h 1.26 w 1.47 | asym(+1 vs -1) t +0.00 h +0.08 w +0.08
 4 center/side t 10.11 h 5.46 w 6.69 | asym(+1 vs -1) t +0.00 h +0.04 w +0.02
 5 center/side t 11.39 h 5.90 w 8.15 | asym(+1 vs -1) t +0.01 h +0.02 w -0.00
 6 center/side t 9.57 h 4.34 w 5.54 | asym(+1 vs -1) t -0.01 h +0.01 w -0.01
 7 center/side t 10.65 h 5.01 w 6.16 | asym(+1 vs -1) t +0.00 h +0.00 w -0.00
 8 center/side t 9.17 h 4.09 w 5.51 | asym(+1 vs -1) t -0.00 h +0.01 w +0.01
 9 center/side t 6.86 h 3.12 w 4.65 | asym(+1 vs -1) t -0.01 h +0.03 w +0.00
10 center/side t 5.64 h 2.84 w 4.13 | asym(+1 vs -1) t -0.00 h +0.05 w +0.01
11 center/side t 3.97 h 1.94 w 3.03 | asym(+1 vs -1) t -0.01 h +0.04 w -0.02
12 center/side t 2.66 h 1.40 w 2.07 | asym(+1 vs -1) t -0.01 h -0.00 w -0.03
13 center/side t 2.24 h 1.32 w 2.37 | asym(+1 vs -1) t -0.04 h +0.04 w +0.00
14 center/side t 6.24 h 1.91 w 2.07 | asym(+1 vs -1) t -0.02 h +0.17 w +0.19
15 center/side t 0.99 h 1.00 w 1.03 | asym(+1 vs -1) t +0.00 h +0.01 w +0.02
== k
 0 center/side t 0.36 h 0.82 w 0.79 | asym(+1 vs -1) t -0.61 h -0.34 w -0.38
 1 center/side t 2.06 h 0.80 w 0.81 | asym(+1 vs -1) t +0.01 h +0.15 w +0.10
 2 center/side t 2.01 h 0.79 w 0.81 | asym(+1 vs -1) t +0.01 h +0.11 w +0.14
 3 center/side t 6.83 h 0.94 w 0.95 | asym(+1 vs -1) t +0.01 h +0.49 w +0.50
 4 center/side t 6.53 h 2.09 w 2.27 | asym(+1 vs -1) t -0.02 h +0.11 w +0.19
 5 center/side t 7.05 h 0.55 w 0.45 | asym(+1 vs -1) t +0.00 h +0.51 w +0.62
 6 center/side t 4.62 h 1.25 w 2.06 | asym(+1 vs -1) t -0.00 h +0.22 w +0.01
 7 center/side t 7.38 h 1.01 w 1.04 | asym(+1 vs -1) t -0.00 h +0.17 w +0.38
 8 center/side t 6.69 h 1.51 w 1.14 | asym(+1 vs -1) t -0.01 h -0.07 w +0.34
 9 center/side t 5.77 h 1.09 w 1.13 | asym(+1 vs -1) t -0.02 h +0.32 w +0.39
10 center/side t 2.66 h 1.25 w 1.21 | asym(+1 vs -1) t -0.17 h -0.14 w +0.32
11 center/side t 4.07 h 1.40 w 1.29 | asym(+1 vs -1) t +0.03 h +0.19 w +0.33
12 center/side t 1.92 h 1.08 w 1.38 | asym(+1 vs -1) t -0.26 h +0.25 w +0.34
13 center/side t 1.22 h 1.38 w 1.43 | asym(+1 vs -1) t -0.04 h +0.28 w +0.37
14 center/side t 4.12 h 2.08 w 6.34 | asym(+1 vs -1) t +0.06 h +0.05 w +0.02
15 center/side t 1.08 h 1.54 w 2.38 | asym(+1 vs -1) t +0.01 h +0.18 w +0.08
== v
 0 center/side t 0.36 h 0.69 w 0.55 | asym(+1 vs -1) t -0.61 h -0.45 w -0.50
 1 center/side t 3.51 h 0.71 w 0.77 | asym(+1 vs -1) t +0.01 h +0.14 w +0.12
 2 center/side t 4.29 h 0.58 w 0.59 | asym(+1 vs -1) t -0.01 h +0.14 w +0.17
 3 center/side t 10.73 h 0.94 w 1.02 | asym(+1 vs -1) t +0.01 h +0.42 w +0.42
 4 center/side t 10.73 h 1.89 w 2.02 | asym(+1 vs -1) t -0.01 h +0.16 w +0.23
 5 center/side t 10.24 h 0.64 w 0.51 | asym(+1 vs -1) t -0.02 h +0.42 w +0.54
 6 center/side t 7.83 h 1.10 w 2.52 | asym(+1 vs -1) t -0.01 h +0.25 w +0.07
 7 center/side t 9.29 h 0.87 w 1.30 | asym(+1 vs -1) t +0.00 h +0.32 w +0.41
 8 center/side t 9.52 h 1.31 w 1.45 | asym(+1 vs -1) t +0.00 h -0.02 w +0.42
 9 center/side t 8.85 h 1.00 w 1.36 | asym(+1 vs -1) t -0.02 h +0.37 w +0.43
10 center/side t 3.79 h 1.17 w 1.51 | asym(+1 vs -1) t -0.15 h -0.10 w +0.37
11 center/side t 5.14 h 1.21 w 1.42 | asym(+1 vs -1) t +0.03 h +0.17 w +0.38
12 center/side t 2.65 h 1.15 w 1.63 | asym(+1 vs -1) t -0.24 h +0.22 w +0.36
13 center/side t 1.52 h 1.60 w 1.71 | asym(+1 vs -1) t +0.00 h +0.28 w +0.39
14 center/side t 5.61 h 2.58 w 11.95 | asym(+1 vs -1) t +0.05 h +0.07 w +0.03
15 center/side t 1.08 h 1.44 w 2.56 | asym(+1 vs -1) t +0.02 h +0.13 w +0.07
```

</details>

### Turn 62 · model

The pool kernels are consistent too: stride-cell +1 asymmetry in k/v, centre-peaked q, and patterns that k and v share within each block. I'll revisit block 2's dead MLP units with a sharper question. Units that never received gradient should have decayed about 2000× like the unused `rel_pos` rows, yet they sit at a remarkably uniform norm of ~0.1. I'll inspect their element distribution, scale, structure, and bias values.

```python
import numpy as np
from scipy.stats import kurtosis
m0=W['blocks.2.mlp.0.weight'];m3=W['blocks.2.mlp.3.weight'];b0=W['blocks.2.mlp.0.bias']
r0=np.linalg.norm(m0,axis=1); dead=r0<0.5
print('n dead',dead.sum())
D=m0[dead];A=m0[~dead]
print('dead row elems: std %.4f kurt %.2f max %.3f'%(D.std(),kurtosis(D.ravel()),np.abs(D).max()))
print('alive row elems: std %.4f kurt %.2f'%(A.std(),kurtosis(A.ravel())))
print('dead col m3: std %.4f kurt %.2f'%(m3[:,dead].std(),kurtosis(m3[:,dead].ravel())))
# structure: dead rows' column-norm profile vs alive rows' column-norm profile
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
print('col profile corr dead vs alive', c(np.linalg.norm(D,axis=0),np.linalg.norm(A,axis=0)))
print('dead rows top cols',np.argsort(-np.linalg.norm(D,axis=0))[:6])
# singular values of dead block
print('dead sv',np.linalg.svd(D,compute_uv=False)[:5].round(3), 'MP-expected for gaussian: %.3f'%(D.std()*(np.sqrt(D.shape[0])+np.sqrt(D.shape[1]))))
print('dead bias',np.percentile(b0[dead],[0,25,50,75,100]).round(4))
# same check block 0
m0b=W['blocks.0.mlp.0.weight'];r=np.linalg.norm(m0b,axis=1);d0=r<0.3
print('block0 dead',d0.sum(), r[d0].round(3)[:20])
```

<details><summary>Sandbox output of code run 62 (490 characters)</summary>

```
n dead 572
dead row elems: std 0.0081 kurt 0.91 max 0.049
alive row elems: std 0.0923 kurt 1.17
dead col m3: std 0.0070 kurt 0.99
col profile corr dead vs alive 0.0076408214409238425
dead rows top cols [ 93 104 170  89 174  43]
dead sv [0.943 0.878 0.755 0.704 0.673] MP-expected for gaussian: 0.305
dead bias [-0.037  -0.0206 -0.0161 -0.0119  0.0029]
block0 dead 44 [0.08  0.1   0.132 0.148 0.099 0.273 0.107 0.21  0.152 0.297 0.21  0.115
 0.282 0.09  0.181 0.16  0.148 0.09  0.168 0.159]
```

</details>

### Turn 63 · model

Block 2's collapsed units still carry learned low-rank structure aligned with the outlier channels 93 and 170. That fits a training equilibrium between small gradients and weight decay, not an edit. One remaining oddity is the final `norm.weight`. Its spread is very tight (CV about 0.1, versus 0.2–0.7 for every other LayerNorm), and it has one value near 0.03. I'll look at its distribution, its extreme channels, and its relationship to the head's column norms.

```python
import numpy as np
g=W['norm.weight'];b=W['norm.bias'];H=W['head.1.weight']
print(np.percentile(g,[0,1,5,25,50,75,95,99,100]).round(4))
print('hist',np.histogram(g,bins=20))
o=np.argsort(g)[:6]; print('lowest dims',o,g[o].round(3),'bias',b[o].round(3),'headcol',np.linalg.norm(H[:,o],axis=0).round(3))
o=np.argsort(-g)[:6]; print('highest dims',o,g[o].round(3),'bias',b[o].round(3),'headcol',np.linalg.norm(H[:,o],axis=0).round(3))
hc=np.linalg.norm(H,axis=0)
print('fit headcol ~ g:',np.polyfit(g,hc,1), 'corr(g*hc, hc)')
print('effective scale g*hc: cv %.3f'%((g*hc).std()/(g*hc).mean()), 'hc cv %.3f'%(hc.std()/hc.mean()))
```

<details><summary>Sandbox output of code run 63 (933 characters)</summary>

```
[0.0306 0.211  0.2391 0.2685 0.2862 0.301  0.3228 0.3369 0.3538]
hist (array([  1,   0,   0,   0,   0,   0,   0,   0,   1,   1,   4,  12,  24,
        60, 131, 181, 198, 108,  40,   7]), array([0.03064066, 0.04680111, 0.06296155, 0.07912198, 0.09528243,
       0.11144287, 0.1276033 , 0.14376375, 0.1599242 , 0.17608464,
       0.19224508, 0.20840552, 0.22456595, 0.2407264 , 0.25688684,
       0.2730473 , 0.28920773, 0.30536816, 0.3215286 , 0.33768904,
       0.3538495 ], dtype=float32))
lowest dims [378 732 394 522 373 305] [0.031 0.161 0.18  0.201 0.202 0.208] bias [ 0.464 -0.147 -0.168 -0.07  -0.131  0.092] headcol [1.551 1.012 0.993 0.973 1.024 0.927]
highest dims [115 283 209 116 634 276] [0.354 0.346 0.343 0.342 0.342 0.339] bias [-0.023 -0.018  0.025 -0.035  0.009  0.032] headcol [1.179 1.17  1.186 1.155 1.156 1.171]
fit headcol ~ g: [1.1396323  0.74689364] corr(g*hc, hc)
effective scale g*hc: cv 0.132 hc cv 0.048
```

</details>

### Turn 64 · model

The final `norm.weight` is natural. Its one low value sits on the massive channel 378, and the head columns track the gains smoothly. Next I'll look for partial corruption, such as a subset of rows or columns replaced by noise. Learned rows lie largely within a matrix's top singular subspace, whereas noise rows spread evenly. For every matrix I'll flag rows and columns whose energy captured by the top-k subspace is far below the median, with k set to a quarter of the smaller dimension (capped at 64).

```python
import numpy as np
for k,v in W.items():
    if v.ndim!=2 or min(v.shape)<64 or 'rel_pos' in k: continue
    a=v.astype(np.float64)
    u,s,vt=np.linalg.svd(a,full_matrices=False)
    r=min(64,min(a.shape)//4)
    for side in ['row','col']:
        if side=='row':
            proj=(u[:,:r]*s[:r]); tot=np.linalg.norm(a,axis=1)**2; exp=(proj**2).sum(1)/tot
        else:
            proj=(vt[:r].T*s[:r]); tot=np.linalg.norm(a,axis=0)**2; exp=(proj**2).sum(1)/tot
        med=np.median(exp); low=np.where(exp<med-0.3)[0]
        if len(low)>0: print(k,side,'median expl %.2f'%med,'n low',len(low),low[:10],exp[low[:10]].round(2))
```

<details><summary>Sandbox output of code run 64 (4,467 characters)</summary>

```
blocks.0.attn.qkv.weight row median expl 0.77 n low 35 [ 27  57  68 193 195 196 200 205 207 208] [0.15 0.39 0.45 0.43 0.21 0.46 0.28 0.4  0.32 0.17]
blocks.0.attn.qkv.weight col median expl 0.73 n low 4 [41 71 85 88] [0.14 0.26 0.3  0.09]
blocks.0.attn.project.0.weight row median expl 0.59 n low 2 [53 85] [0.24 0.25]
blocks.0.attn.project.0.weight col median expl 0.66 n low 5 [10 32 81 91 93] [0.3  0.3  0.25 0.22 0.28]
blocks.0.mlp.0.weight row median expl 0.71 n low 85 [ 1 15 16 24 30 32 33 37 38 42] [0.21 0.2  0.15 0.36 0.16 0.24 0.13 0.27 0.32 0.33]
blocks.0.mlp.0.weight col median expl 0.69 n low 5 [ 7 49 81 85 88] [0.39 0.04 0.3  0.24 0.34]
blocks.0.mlp.3.weight col median expl 0.76 n low 69 [ 1 13 15 16 24 30 32 33 37 44] [0.12 0.37 0.18 0.26 0.17 0.11 0.26 0.16 0.12 0.23]
blocks.1.attn.qkv.weight row median expl 0.70 n low 18 [ 19  75  97 114 119 126 133 223 301 317] [0.34 0.4  0.35 0.2  0.32 0.22 0.27 0.36 0.38 0.29]
blocks.1.attn.qkv.weight col median expl 0.71 n low 1 [19] [0.08]
blocks.1.attn.project.0.weight row median expl 0.82 n low 1 [43] [0.51]
blocks.1.attn.project.0.weight col median expl 0.83 n low 11 [  7  10  31  67  73  82 106 115 127 147] [0.51 0.51 0.46 0.49 0.33 0.41 0.51 0.47 0.39 0.53]
blocks.1.mlp.0.weight row median expl 0.72 n low 27 [ 11  26  30  56 113 131 158 168 218 243] [0.38 0.29 0.21 0.22 0.35 0.25 0.38 0.25 0.29 0.41]
blocks.1.mlp.0.weight col median expl 0.69 n low 4 [108 136 149 181] [0.07 0.36 0.07 0.39]
blocks.1.mlp.3.weight row median expl 0.69 n low 1 [3] [0.34]
blocks.1.mlp.3.weight col median expl 0.68 n low 9 [ 20 226 244 355 446 629 689 720 722] [0.37 0.37 0.33 0.34 0.34 0.25 0.34 0.36 0.35]
blocks.1.project.weight row median expl 0.67 n low 18 [ 2  6  9 27 45 62 70 78 80 96] [0.31 0.22 0.3  0.33 0.25 0.19 0.29 0.21 0.36 0.18]
blocks.1.project.weight col median expl 0.70 n low 3 [ 7 19 81] [0.15 0.09 0.35]
blocks.2.attn.qkv.weight row median expl 0.73 n low 10 [  0  49  75  94 104 118 130 146 167 191] [0.39 0.42 0.08 0.4  0.42 0.2  0.31 0.37 0.31 0.38]
blocks.2.attn.project.0.weight row median expl 0.75 n low 4 [ 73 104 123 149] [0.37 0.44 0.44 0.44]
blocks.2.attn.project.0.weight col median expl 0.78 n low 1 [173] [0.47]
blocks.2.mlp.3.weight row median expl 0.83 n low 1 [3] [0.38]
blocks.3.attn.qkv.weight row median expl 0.66 n low 5 [ 416  862  907 1035 1131] [0.35 0.35 0.33 0.28 0.24]
blocks.3.mlp.0.weight row median expl 0.63 n low 31 [ 12  82  96 160 222 419 494 521 557 589] [0.21 0.28 0.28 0.23 0.26 0.32 0.17 0.29 0.25 0.33]
blocks.3.mlp.0.weight col median expl 0.60 n low 22 [ 30  38  43  59  63  68  71 136 139 154] [0.26 0.11 0.2  0.06 0.05 0.06 0.08 0.06 0.15 0.06]
blocks.3.project.weight row median expl 0.67 n low 2 [129 370] [0.34 0.36]
blocks.4.attn.qkv.weight col median expl 0.57 n low 2 [38 59] [0.2  0.09]
blocks.4.mlp.0.weight row median expl 0.56 n low 6 [  87  156  442  880 1083 1465] [0.2  0.21 0.19 0.23 0.22 0.24]
blocks.4.mlp.0.weight col median expl 0.53 n low 9 [ 68  86 163 218 221 272 282 289 345] [0.15 0.08 0.13 0.05 0.17 0.22 0.1  0.05 0.18]
blocks.5.mlp.0.weight row median expl 0.54 n low 1 [53] [0.23]
blocks.5.mlp.0.weight col median expl 0.52 n low 9 [ 59  68  86 163 172 218 272 282 345] [0.12 0.13 0.08 0.2  0.21 0.14 0.08 0.05 0.06]
blocks.6.mlp.0.weight row median expl 0.53 n low 4 [ 141  170 1332 1388] [0.15 0.18 0.2  0.21]
blocks.6.mlp.0.weight col median expl 0.51 n low 5 [ 68 163 172 272 345] [0.14 0.13 0.09 0.19 0.07]
blocks.7.mlp.0.weight row median expl 0.51 n low 1 [250] [0.2]
blocks.7.mlp.0.weight col median expl 0.50 n low 3 [ 86 163 345] [0.06 0.19 0.12]
blocks.8.mlp.0.weight col median expl 0.49 n low 3 [ 86 163 345] [0.16 0.09 0.07]
blocks.9.mlp.0.weight col median expl 0.49 n low 2 [ 86 345] [0.06 0.1 ]
blocks.10.mlp.0.weight col median expl 0.47 n low 1 [49] [0.16]
blocks.11.mlp.0.weight col median expl 0.46 n low 1 [345] [0.14]
blocks.12.mlp.0.weight col median expl 0.46 n low 2 [276 345] [0.15 0.09]
blocks.14.mlp.0.weight row median expl 0.51 n low 1 [2397] [0.11]
blocks.14.mlp.0.weight col median expl 0.53 n low 40 [  1  20  37  70  71  74  79  89 106 138] [0.14 0.19 0.04 0.21 0.15 0.21 0.19 0.22 0.04 0.14]
blocks.15.attn.qkv.weight col median expl 0.44 n low 9 [342 364 383 394 437 593 691 732 760] [0.12 0.04 0.04 0.08 0.1  0.1  0.11 0.1  0.06]
blocks.15.mlp.0.weight col median expl 0.53 n low 13 [235 236 328 358 497 498 512 522 532 654] [0.2  0.22 0.03 0.15 0.1  0.23 0.04 0.17 0.05 0.14]
```

</details>

### Turn 65 · model

Most flags are explainable: dead MLP units in blocks 0 and 2, and residual outlier channels in later blocks. However, block 0's `qkv` has 35 poorly explained rows, and they seem concentrated from row 193 onward, the v part. I'll break the flags down by q/k/v and compare the v rows' norms, kurtosis and spectrum with the q and k parts.

```python
import numpy as np
from scipy.stats import kurtosis
w=W['blocks.0.attn.qkv.weight'];b=W['blocks.0.attn.qkv.bias']
u,s,vt=np.linalg.svd(w.astype(np.float64),full_matrices=False)
r=24
exp=((u[:,:r]*s[:r])**2).sum(1)/np.linalg.norm(w,axis=1)**2
for i,n in enumerate('qkv'):
    part=w[i*96:(i+1)*96]
    print(n,'expl median %.2f'%np.median(exp[i*96:(i+1)*96]),'n<0.47',(exp[i*96:(i+1)*96]<0.47).sum(),
          'rownorm mean %.3f cv %.3f'%(np.linalg.norm(part,axis=1).mean(),np.linalg.norm(part,axis=1).std()/np.linalg.norm(part,axis=1).mean()),
          'kurt %.2f'%kurtosis(part.ravel()), 'sv',np.linalg.svd(part,compute_uv=False)[[0,1,2,10,50,95]].round(2))
for bb in [1,2]:
    w2=W[f'blocks.{bb}.attn.qkv.weight'];D=w2.shape[0]//3
    for i,n in enumerate('qkv'):
        part=w2[i*D:(i+1)*D]
        print(bb,n,'kurt %.2f'%kurtosis(part.ravel()),'sv',np.linalg.svd(part,compute_uv=False)[[0,1,2,10,50,95]].round(2))
```

<details><summary>Sandbox output of code run 65 (598 characters)</summary>

```
q expl median 0.83 n<0.47 3 rownorm mean 0.792 cv 0.241 kurt 0.92 sv [2.53 2.41 2.32 1.44 0.22 0.  ]
k expl median 0.81 n<0.47 0 rownorm mean 0.745 cv 0.198 kurt 0.88 sv [2.38 2.11 1.85 1.38 0.25 0.  ]
v expl median 0.56 n<0.47 31 rownorm mean 0.844 cv 0.127 kurt 0.65 sv [2.11 1.81 1.76 1.32 0.63 0.  ]
1 q kurt 0.60 sv [3.52 2.82 2.51 1.86 0.61 0.11]
1 k kurt 0.73 sv [3.02 2.61 2.42 1.83 0.62 0.14]
1 v kurt 0.60 sv [3.61 3.4  3.1  1.99 0.65 0.12]
2 q kurt 0.77 sv [3.29 3.25 2.94 2.29 1.19 0.6 ]
2 k kurt 0.98 sv [3.79 3.53 3.03 2.41 1.06 0.54]
2 v kurt 0.49 sv [3.76 3.28 2.95 2.33 1.15 0.51]
```

</details>

### Turn 66 · model

A new structural invariant explains block 0's exact zero singular values and the near-zero smallest singular values elsewhere. A Linear layer fed by a LayerNorm only ever sees inputs g⊙x̂ with x̂ ⊥ 1. So its component along the direction 1/g gets no gradient, and weight decay drives W·(1/g) toward 0. That makes 1/g the weakest right-singular direction of W. If a LayerNorm gain or its reader matrix was corrupted, this alignment would break. I'll compute, for every LN→Linear pair, the cosine between 1/g and the weakest right-singular vector, plus the size of W·(1/g)/‖1/g‖ relative to W's singular values.

```python
import numpy as np
def test(Wm,g,name):
    n=1.0/g.astype(np.float64); n/=np.linalg.norm(n)
    u,s,vt=np.linalg.svd(Wm.astype(np.float64),full_matrices=False)
    cos=abs(vt[-1]@n) if Wm.shape[1]<=Wm.shape[0] else np.nan
    print(f"{name:45s} |W n|={np.linalg.norm(Wm@n):.4f}  smin={s[-1]:.4f} smed={np.median(s):.3f}  cos(n, v_min)={cos:.3f}")
for b in range(16):
    test(W[f'blocks.{b}.attn.qkv.weight'],W[f'blocks.{b}.norm1.weight'],f'b{b} qkv <- norm1')
    test(W[f'blocks.{b}.mlp.0.weight'],W[f'blocks.{b}.norm2.weight'],f'b{b} mlp0 <- norm2')
    if f'blocks.{b}.project.weight' in W:
        test(W[f'blocks.{b}.project.weight'],W[f'blocks.{b}.norm1.weight'],f'b{b} skipproj <- norm1')
test(W['head.1.weight'],W['norm.weight'],'head <- norm')
```

<details><summary>Sandbox output of code run 66 (3,742 characters)</summary>

```
b0 qkv <- norm1                               |W n|=0.5929  smin=0.1936 smed=0.925  cos(n, v_min)=0.029
b0 mlp0 <- norm2                              |W n|=0.4766  smin=0.2011 smed=1.156  cos(n, v_min)=0.028
b1 qkv <- norm1                               |W n|=1.0132  smin=0.3598 smed=1.313  cos(n, v_min)=0.030
b1 mlp0 <- norm2                              |W n|=0.9725  smin=0.5358 smed=1.642  cos(n, v_min)=0.033
b1 skipproj <- norm1                          |W n|=0.1769  smin=0.0810 smed=0.767  cos(n, v_min)=0.234
b2 qkv <- norm1                               |W n|=1.0899  smin=0.3312 smed=1.238  cos(n, v_min)=0.843
b2 mlp0 <- norm2                              |W n|=1.5722  smin=0.0884 smed=0.765  cos(n, v_min)=0.058
b3 qkv <- norm1                               |W n|=1.3226  smin=0.4806 smed=1.974  cos(n, v_min)=0.904
b3 mlp0 <- norm2                              |W n|=1.8669  smin=0.6297 smed=2.028  cos(n, v_min)=0.021
b3 skipproj <- norm1                          |W n|=0.8107  smin=0.1679 smed=0.968  cos(n, v_min)=0.863
b4 qkv <- norm1                               |W n|=1.5341  smin=0.3951 smed=1.761  cos(n, v_min)=0.021
b4 mlp0 <- norm2                              |W n|=1.8739  smin=0.6986 smed=2.365  cos(n, v_min)=0.011
b5 qkv <- norm1                               |W n|=1.0737  smin=0.3751 smed=1.934  cos(n, v_min)=0.907
b5 mlp0 <- norm2                              |W n|=1.7682  smin=0.7787 smed=2.418  cos(n, v_min)=0.014
b6 qkv <- norm1                               |W n|=1.2208  smin=0.3363 smed=2.036  cos(n, v_min)=0.914
b6 mlp0 <- norm2                              |W n|=1.7673  smin=0.7710 smed=2.474  cos(n, v_min)=0.042
b7 qkv <- norm1                               |W n|=1.5076  smin=0.3338 smed=2.049  cos(n, v_min)=0.821
b7 mlp0 <- norm2                              |W n|=1.8608  smin=0.7778 smed=2.538  cos(n, v_min)=0.009
b8 qkv <- norm1                               |W n|=1.3983  smin=0.3380 smed=2.129  cos(n, v_min)=0.831
b8 mlp0 <- norm2                              |W n|=1.8169  smin=0.6731 smed=2.564  cos(n, v_min)=0.005
b9 qkv <- norm1                               |W n|=1.1358  smin=0.3303 smed=2.172  cos(n, v_min)=0.777
b9 mlp0 <- norm2                              |W n|=1.9949  smin=0.6536 smed=2.587  cos(n, v_min)=0.046
b10 qkv <- norm1                              |W n|=1.6579  smin=0.3536 smed=2.220  cos(n, v_min)=0.018
b10 mlp0 <- norm2                             |W n|=2.1668  smin=0.6486 smed=2.652  cos(n, v_min)=0.009
b11 qkv <- norm1                              |W n|=1.4228  smin=0.3714 smed=2.209  cos(n, v_min)=0.620
b11 mlp0 <- norm2                             |W n|=2.7356  smin=0.6074 smed=2.684  cos(n, v_min)=0.077
b12 qkv <- norm1                              |W n|=1.5485  smin=0.3860 smed=2.234  cos(n, v_min)=0.561
b12 mlp0 <- norm2                             |W n|=2.1663  smin=0.6796 smed=2.742  cos(n, v_min)=0.057
b13 qkv <- norm1                              |W n|=1.1378  smin=0.5188 smed=2.210  cos(n, v_min)=0.887
b13 mlp0 <- norm2                             |W n|=2.3974  smin=0.7303 smed=2.759  cos(n, v_min)=0.363
b14 qkv <- norm1                              |W n|=1.5076  smin=0.7588 smed=3.431  cos(n, v_min)=0.925
b14 mlp0 <- norm2                             |W n|=3.7486  smin=0.6954 smed=2.566  cos(n, v_min)=0.001
b14 skipproj <- norm1                         |W n|=1.3549  smin=0.1726 smed=1.583  cos(n, v_min)=0.883
b15 qkv <- norm1                              |W n|=2.6222  smin=0.5362 smed=2.174  cos(n, v_min)=0.014
b15 mlp0 <- norm2                             |W n|=3.5016  smin=0.7562 smed=2.521  cos(n, v_min)=0.006
head <- norm                                  |W n|=0.5275  smin=0.0848 smed=0.417  cos(n, v_min)=nan
```

</details>

### Turn 67 · model

The null-direction test is only partly informative. `qkv` aligns with 1/g in most blocks, but `mlp.0` never does, because the LayerNorm beta also feeds gradient along that direction. The misaligned `qkv` blocks (4, 10) aren't outliers in ‖W·n‖/s_min either. I'll go back to a coincidence I noted earlier. In block 15, the `pool_q` and `pool_k` LayerNorms have nearly identical summary statistics: weight means 0.850 / 0.848 and bias std 0.377 / 0.376. Other blocks have k gains 2–4× larger than q. I'll compare their sorted values directly and look at the scale of block 15's q/k LayerNorms against block 14's.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=3,suppress=True)
for b in [14,15]:
    for t in ['weight','bias']:
        q=W[f'blocks.{b}.attn.pool_q.norm_act.0.{t}'];k=W[f'blocks.{b}.attn.pool_k.norm_act.0.{t}']
        print(b,t,'q sorted',np.sort(q)[::8]); print(b,t,'k sorted',np.sort(k)[::8])
        print('  corr',np.corrcoef(q,k)[0,1])
g15q=W['blocks.15.attn.pool_q.norm_act.0.weight'];g15k=W['blocks.15.attn.pool_k.norm_act.0.weight']
print('prod mean blocks:',[round(float((np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'])*np.abs(W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'])).mean()),2) for b in range(16)])
print('rms gq*gk:',[round(float(np.sqrt(((W[f'blocks.{b}.attn.pool_q.norm_act.0.weight'])*(W[f'blocks.{b}.attn.pool_k.norm_act.0.weight'])).__pow__(2).mean())),2) for b in range(16)])
```

<details><summary>Sandbox output of code run 67 (1,139 characters)</summary>

```
14 weight q sorted [-0.024  0.132  0.171  0.251  0.324  0.367  0.405  0.431  0.478  0.512  0.586  0.641]
14 weight k sorted [-0.01   1.12   1.417  1.556  1.67   1.759  1.839  1.886  1.988  2.09   2.619  4.54 ]
  corr -0.46556630922401127
14 bias q sorted [-0.546 -0.118 -0.055 -0.041 -0.025 -0.016 -0.009 -0.002  0.007  0.015  0.033  0.078]
14 bias k sorted [-0.856 -0.554 -0.357 -0.262 -0.208 -0.099  0.061  0.151  0.201  0.339  0.422  0.528]
  corr -0.34402833754811607
15 weight q sorted [0.186 0.502 0.67  0.712 0.772 0.847 0.917 0.975 1.    1.021 1.055 1.103]
15 weight k sorted [0.395 0.621 0.68  0.734 0.804 0.844 0.889 0.914 0.93  0.961 0.99  1.056]
  corr 0.5071491424689604
15 bias q sorted [-1.48  -0.537 -0.178 -0.126 -0.08  -0.052  0.002  0.047  0.115  0.189  0.278  0.443]
15 bias k sorted [-0.901 -0.474 -0.337 -0.259 -0.192 -0.06   0.011  0.101  0.158  0.295  0.405  0.55 ]
  corr 0.13002796504732678
prod mean blocks: [1.3, 0.91, 0.78, 1.07, 1.21, 1.06, 1.22, 1.11, 1.16, 0.86, 0.85, 0.77, 0.72, 0.92, 0.73, 0.74]
rms gq*gk: [1.69, 1.13, 0.97, 1.29, 1.38, 1.19, 1.35, 1.18, 1.25, 0.96, 0.93, 0.85, 0.78, 0.99, 0.81, 0.79]
```

</details>

### Turn 68 · model

Block 15's q and k gains both sit near their init value of 1 because only the cls query is trained there, so that coincidence is natural too. The repair hints suggest the bug may have overwritten a tensor whose type recurs across blocks, for example with noise matched to its mean and std. Learned LayerNorm parameters are typically skewed and heavy-tailed, so I'll run Shapiro–Wilk normality tests on every 1D tensor and list the most Gaussian-looking ones, along with skew and kurtosis.

```python
import numpy as np
from scipy.stats import shapiro, kurtosis, skew
res=[]
for k,v in W.items():
    if v.ndim==1 and v.size>=96:
        x=v.astype(np.float64)
        if x.size>5000: x=x[:5000]
        p=shapiro(x)[1]
        res.append((p,k,skew(x),kurtosis(x)))
for r in sorted(res,reverse=True)[:25]: print('p=%.3f'%r[0],r[1],'skew %.2f kurt %.2f'%(r[2],r[3]))
```

<details><summary>Sandbox output of code run 68 (1,453 characters)</summary>

```
p=0.951 blocks.15.attn.pool_k.norm_act.0.bias skew -0.04 kurt -0.36
p=0.814 blocks.13.attn.pool_k.norm_act.0.bias skew -0.09 kurt -0.12
p=0.745 blocks.0.norm2.bias skew -0.09 kurt -0.06
p=0.726 blocks.1.norm1.bias skew -0.01 kurt -0.57
p=0.678 blocks.12.norm2.bias skew -0.17 kurt 0.01
p=0.564 blocks.6.attn.pool_k.norm_act.0.weight skew -0.11 kurt -0.59
p=0.528 blocks.11.attn.pool_k.norm_act.0.bias skew 0.02 kurt 0.11
p=0.489 blocks.3.attn.pool_v.norm_act.0.weight skew -0.23 kurt -0.20
p=0.469 blocks.14.attn.pool_k.norm_act.0.bias skew 0.24 kurt 0.19
p=0.446 blocks.12.attn.pool_k.norm_act.0.bias skew -0.03 kurt 0.25
p=0.428 blocks.2.norm2.weight skew 0.02 kurt -0.29
p=0.396 blocks.0.norm1.weight skew 0.25 kurt -0.34
p=0.372 blocks.9.norm2.bias skew -0.06 kurt 0.22
p=0.244 blocks.1.norm1.weight skew -0.39 kurt -0.20
p=0.226 blocks.2.attn.pool_k.norm_act.0.bias skew -0.01 kurt 0.59
p=0.165 blocks.11.norm2.bias skew -0.28 kurt 0.35
p=0.152 blocks.0.norm2.weight skew 0.15 kurt 0.81
p=0.131 blocks.15.attn.pool_v.norm_act.0.bias skew -0.30 kurt 0.60
p=0.125 blocks.1.attn.pool_k.norm_act.0.weight skew 0.35 kurt -0.33
p=0.120 head.1.bias skew -0.00 kurt -0.45
p=0.102 blocks.0.mlp.3.bias skew 0.05 kurt -0.79
p=0.099 blocks.9.attn.pool_k.norm_act.0.weight skew 0.61 kurt 0.63
p=0.086 blocks.0.norm1.bias skew 0.21 kurt -0.76
p=0.086 blocks.0.attn.pool_k.norm_act.0.bias skew 0.41 kurt 0.59
p=0.060 pos_encoding.class_token skew 0.11 kurt -0.90
```

</details>

### Turn 69 · model

The Gaussian-looking `pool_k` betas are explained by the architecture. β_k adds q·β_k to every key's score equally, so softmax cancels it and its gradient is essentially zero. Adam then random-walks it on tiny numerical noise, which yields a Gaussian spread.

That leaves silent cross-block swaps. `rel_pos_t` is (15, 96) in every block 0–14, and the h/w tables are (27, 96) in blocks 4–13. Block 12's temporal table was the least smooth and also the only one decoupled from its block's q-gain (t~gq −0.03). I'll build cross-block alignment matrices, scoring each block's `rel_pos_t` column norms against every block's `rel_pos_h`+`rel_pos_w` column norms and q-gains. A table that belongs elsewhere would align off-diagonal.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
B=range(15)
ct={b:np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_t'],axis=0) for b in B}
chw={b:np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_h'],axis=0)+np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_w'],axis=0) for b in B}
gq={b:np.abs(W[f'blocks.{b}.attn.pool_q.norm_act.0.weight']) for b in B}
M=np.array([[c(ct[a],chw[b]) for b in B] for a in B])
N=np.array([[c(ct[a],gq[b]) for b in B] for a in B])
print('rel_t(a) vs hw(b):');print(M)
print('argmax per row',M.argmax(1))
print('rel_t(a) vs gq(b) (expect most negative on diag):');print(N)
print('argmin per row',N.argmin(1))
```

<details><summary>Sandbox output of code run 69 (2,985 characters)</summary>

```
rel_t(a) vs hw(b):
[[ 0.64  0.06 -0.07 -0.04  0.   -0.09 -0.25 -0.1   0.03 -0.08 -0.08 -0.11 -0.04 -0.    0.17]
 [ 0.15  0.23  0.09  0.08  0.02  0.1   0.09  0.03  0.11  0.15  0.04 -0.02 -0.05  0.01 -0.05]
 [-0.09  0.09  0.36  0.24  0.11 -0.01  0.01 -0.11 -0.02 -0.18  0.08  0.07 -0.12 -0.14  0.02]
 [-0.12  0.02 -0.16  0.07 -0.07 -0.09 -0.1  -0.07  0.14  0.07 -0.11 -0.11 -0.02  0.07 -0.15]
 [ 0.04 -0.1  -0.05 -0.08  0.14 -0.14  0.06  0.15 -0.04 -0.1   0.03  0.03 -0.15  0.08 -0.08]
 [-0.   -0.07  0.03 -0.08 -0.15  0.07  0.05 -0.17 -0.01  0.02  0.1  -0.16 -0.04  0.08 -0.11]
 [ 0.04 -0.04  0.11 -0.03 -0.12  0.05  0.1  -0.08 -0.19  0.19 -0.03 -0.12 -0.15 -0.22 -0.07]
 [ 0.1   0.13 -0.02  0.04 -0.01 -0.05 -0.13 -0.04  0.08  0.04  0.06 -0.05  0.11  0.08 -0.06]
 [ 0.2  -0.   -0.04 -0.01 -0.04 -0.01 -0.21 -0.07  0.06 -0.01 -0.02 -0.1  -0.02 -0.02 -0.06]
 [-0.09 -0.05 -0.09  0.02  0.02  0.25  0.05 -0.   -0.03  0.01  0.19 -0.04  0.1   0.03  0.04]
 [-0.08  0.05 -0.01 -0.02 -0.12  0.21  0.03  0.01 -0.19 -0.06  0.04 -0.02 -0.13 -0.04 -0.07]
 [-0.16 -0.01  0.08  0.01 -0.19  0.35  0.26  0.14 -0.03  0.17  0.1   0.18  0.2  -0.02 -0.  ]
 [ 0.02  0.37  0.04  0.17 -0.04  0.18 -0.08 -0.12  0.    0.08  0.23  0.06  0.3  -0.15 -0.07]
 [ 0.04  0.06  0.   -0.09  0.02 -0.15 -0.05  0.07  0.22 -0.12  0.05  0.12 -0.07  0.34  0.23]
 [ 0.08 -0.06  0.02  0.1   0.16  0.06 -0.01 -0.12  0.08 -0.07 -0.05 -0.1  -0.12  0.11  0.6 ]]
argmax per row [ 0  1  2  8  7 10  9  1  0  5  5  5  1 13 14]
rel_t(a) vs gq(b) (expect most negative on diag):
[[-0.45 -0.17  0.04  0.01  0.18  0.    0.1   0.02 -0.16  0.12  0.11  0.17 -0.06 -0.06 -0.01]
 [-0.21 -0.39 -0.1  -0.03  0.05  0.04  0.01 -0.   -0.09  0.1   0.16 -0.11  0.06  0.1  -0.17]
 [ 0.08 -0.05 -0.5   0.14 -0.02  0.13  0.1  -0.04 -0.22 -0.04  0.01 -0.18  0.15  0.04 -0.09]
 [ 0.03  0.02  0.09 -0.16  0.14  0.07  0.22  0.2   0.08  0.08 -0.09  0.05 -0.22  0.11 -0.1 ]
 [ 0.13 -0.1  -0.01  0.07 -0.29  0.02 -0.03  0.08  0.19  0.03  0.01  0.18 -0.03  0.01  0.19]
 [ 0.15 -0.09 -0.03 -0.15 -0.1  -0.15 -0.07 -0.02 -0.06 -0.19 -0.1  -0.04 -0.19  0.18 -0.01]
 [-0.09 -0.02  0.07 -0.    0.15 -0.01 -0.25  0.06 -0.01 -0.04  0.02  0.02  0.22  0.01 -0.13]
 [ 0.1  -0.17  0.07 -0.01  0.01  0.17  0.02 -0.29 -0.08 -0.09 -0.18  0.08 -0.11  0.1  -0.06]
 [-0.18 -0.15  0.13 -0.23  0.1   0.09  0.1   0.16 -0.25 -0.12 -0.13  0.06 -0.11  0.05 -0.15]
 [ 0.09  0.13 -0.04 -0.08 -0.07 -0.11  0.04 -0.09 -0.13 -0.25 -0.07 -0.12  0.26  0.11 -0.22]
 [ 0.03  0.1   0.05 -0.21  0.04 -0.05  0.02 -0.05 -0.04  0.01 -0.31 -0.09 -0.07  0.19 -0.18]
 [ 0.1  -0.19 -0.17 -0.07 -0.05 -0.17 -0.06 -0.16 -0.16 -0.12  0.08 -0.27  0.2  -0.01 -0.05]
 [-0.16  0.06  0.12 -0.07  0.12 -0.    0.21  0.13 -0.14  0.17  0.06 -0.01 -0.03  0.07  0.01]
 [ 0.02  0.02 -0.07  0.02  0.09 -0.04 -0.05 -0.07 -0.08  0.01  0.    0.09  0.04 -0.13 -0.09]
 [-0.01 -0.15 -0.26 -0.11 -0.07 -0.02 -0.   -0.05  0.12 -0.   -0.11  0.06  0.12 -0.08 -0.01]]
argmin per row [ 0  1  2 12  4 12  6  7  8  9 10 11  0 13  2]
```

</details>

### Turn 70 · model

Results are mixed. Most rows align diagonally with their own block's q-gains, but block 12's temporal table does not (−0.03), and its best h/w match is block 1 (0.37 versus 0.30 on the diagonal). Column norms are a weak fingerprint, so I'll use a richer one: the 96×96 channel Gram matrix RᵀR. Channels that jointly carry positional information should co-vary similarly in a block's t, h and w tables. I'll correlate the off-diagonal Gram entries of each block's `rel_pos_t` against every block's h and w Grams.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
def gram(R):
    R=R-R.mean(0); G=R.T@R; d=np.sqrt(np.diag(G))+1e-9; return G/np.outer(d,d)
def offc(A,B):
    m=~np.eye(96,dtype=bool); a=A[m];b=B[m]; return np.corrcoef(a,b)[0,1]
B=range(15)
Gt={b:gram(W[f'blocks.{b}.attn.rel_pos_t']) for b in B}
Gh={b:gram(W[f'blocks.{b}.attn.rel_pos_h']) for b in B}
Gw={b:gram(W[f'blocks.{b}.attn.rel_pos_w']) for b in B}
M=np.array([[offc(Gt[a],Gh[b])+offc(Gt[a],Gw[b]) for b in B] for a in B])/2
print(M); print('argmax',M.argmax(1))
M2=np.array([[offc(Gh[a],Gw[b]) for b in B] for a in B]); print('h vs w');print(M2); print('argmax',M2.argmax(1))
```

<details><summary>Sandbox output of code run 70 (2,907 characters)</summary>

```
[[ 0.21  0.    0.02 -0.   -0.01 -0.    0.    0.   -0.   -0.02  0.01 -0.01  0.03 -0.03 -0.  ]
 [-0.    0.21 -0.01 -0.01 -0.01 -0.    0.01  0.02  0.01  0.01  0.02  0.    0.02  0.02  0.02]
 [ 0.   -0.    0.09 -0.01  0.   -0.01  0.01  0.01  0.01 -0.02 -0.01 -0.   -0.01 -0.01  0.  ]
 [ 0.01  0.01  0.01  0.06 -0.01 -0.01  0.03  0.    0.   -0.01 -0.    0.   -0.02 -0.01 -0.01]
 [ 0.01  0.03  0.01 -0.01  0.04  0.01  0.01  0.02  0.   -0.02  0.01 -0.   -0.01 -0.01 -0.  ]
 [ 0.   -0.   -0.01 -0.01  0.02  0.07 -0.02  0.02 -0.   -0.   -0.01  0.03  0.01 -0.01  0.01]
 [ 0.   -0.   -0.    0.01  0.   -0.   -0.02 -0.   -0.01 -0.01  0.02  0.03 -0.02  0.   -0.01]
 [ 0.01  0.01 -0.    0.   -0.    0.    0.03  0.08 -0.01  0.   -0.02  0.01  0.    0.02 -0.03]
 [ 0.01  0.01  0.    0.   -0.   -0.02  0.    0.01  0.05 -0.01 -0.01 -0.   -0.03  0.02  0.01]
 [-0.01  0.03 -0.01 -0.    0.   -0.02 -0.01 -0.01  0.02  0.03 -0.01 -0.   -0.03 -0.   -0.01]
 [ 0.02  0.01  0.04 -0.   -0.01 -0.   -0.02  0.01  0.01 -0.01  0.13  0.   -0.01  0.02 -0.  ]
 [ 0.01 -0.01  0.   -0.01 -0.01  0.01  0.    0.01  0.02  0.01 -0.01  0.15  0.    0.01  0.01]
 [-0.01 -0.01 -0.01  0.   -0.02  0.03  0.    0.   -0.03  0.01 -0.01  0.01  0.21 -0.01  0.  ]
 [-0.    0.03 -0.01 -0.01  0.02  0.01  0.   -0.   -0.01  0.   -0.01  0.01 -0.01  0.12  0.01]
 [-0.01 -0.01 -0.01 -0.02 -0.   -0.01 -0.01 -0.01  0.01  0.01 -0.01  0.01 -0.01 -0.01  0.13]]
argmax [ 0  1  2  3  4  5 11  7  8  1 10 11 12 13 14]
h vs w
[[ 0.54  0.03 -0.01  0.01 -0.03  0.04 -0.01  0.03 -0.01  0.03 -0.   -0.03 -0.02  0.04 -0.02]
 [-0.    0.51 -0.   -0.01  0.01  0.    0.01  0.01  0.02  0.01 -0.01 -0.   -0.02  0.01 -0.01]
 [ 0.   -0.01  0.32  0.01  0.01  0.   -0.01  0.01  0.02 -0.01  0.03 -0.03 -0.03 -0.03  0.08]
 [ 0.01 -0.   -0.    0.36 -0.01  0.01  0.05  0.   -0.02 -0.01 -0.01 -0.01 -0.    0.01 -0.01]
 [-0.01 -0.    0.01  0.    0.1   0.03 -0.    0.   -0.01 -0.   -0.03  0.02 -0.    0.03  0.01]
 [-0.02 -0.01 -0.01 -0.   -0.01  0.13  0.03 -0.01 -0.01 -0.01 -0.    0.02  0.   -0.01 -0.01]
 [-0.01  0.03 -0.01  0.   -0.01 -0.01  0.16  0.01  0.01  0.03 -0.02 -0.01 -0.02  0.01  0.01]
 [-0.02  0.    0.02 -0.02 -0.    0.01 -0.02  0.11  0.01 -0.01  0.01  0.06  0.04 -0.01 -0.01]
 [-0.01  0.01  0.01 -0.01 -0.01 -0.01 -0.01  0.    0.24  0.   -0.01  0.01  0.    0.02  0.01]
 [ 0.01 -0.02  0.    0.03  0.02 -0.02 -0.02 -0.01  0.01  0.04 -0.01 -0.   -0.04  0.01  0.01]
 [-0.   -0.01 -0.   -0.01  0.01  0.02 -0.01  0.   -0.01 -0.01  0.3  -0.03 -0.01  0.    0.01]
 [ 0.01 -0.01  0.01 -0.01 -0.01  0.03  0.01  0.01 -0.01 -0.    0.02  0.15 -0.02 -0.    0.01]
 [-0.    0.   -0.   -0.    0.01 -0.02  0.   -0.01 -0.01  0.01 -0.   -0.02  0.42 -0.01  0.  ]
 [ 0.01  0.01 -0.03  0.02 -0.02  0.01  0.01 -0.03 -0.03 -0.01  0.    0.03 -0.02  0.28  0.02]
 [-0.02  0.    0.02  0.03  0.01  0.03 -0.   -0.01  0.01  0.01 -0.01 -0.    0.   -0.    0.17]]
argmax [ 0  1  2  3  4  5  6  7  8  9 10 11 12 13 14]
```

</details>

### Turn 71 · model

This channel-Gram fingerprint is much sharper. Every block's `rel_pos_h` matches its own `rel_pos_w` on the diagonal, and almost every `rel_pos_t` matches its own block's h/w Gram (0.04–0.21). The exception is block 6. Its temporal table has essentially zero Gram correlation with its own h/w (−0.02) and with every other block's, so it doesn't belong anywhere. Yet its column norms still track block 6's q-gains (−0.25, the per-row best), so channel magnitudes are intact while cross-channel structure is gone. A per-channel sign flip would do exactly that. I'll test it by comparing |Gram| correlations, and look at the raw table.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
def gram(R):
    R=R-R.mean(0); G=R.T@R; d=np.sqrt(np.diag(G))+1e-9; return G/np.outer(d,d)
def offc(A,B):
    m=~np.eye(96,dtype=bool); return np.corrcoef(A[m],B[m])[0,1]
for b in [5,6,7,9]:
    Gt=gram(W[f'blocks.{b}.attn.rel_pos_t']);Gh=gram(W[f'blocks.{b}.attn.rel_pos_h']);Gw=gram(W[f'blocks.{b}.attn.rel_pos_w'])
    print(b,'signed t~h %.3f t~w %.3f | abs t~h %.3f t~w %.3f | h~w %.3f abs %.3f'%(offc(Gt,Gh),offc(Gt,Gw),offc(np.abs(Gt),np.abs(Gh)),offc(np.abs(Gt),np.abs(Gw)),offc(Gh,Gw),offc(np.abs(Gh),np.abs(Gw))))
T=W['blocks.6.attn.rel_pos_t']
print(T[:, :12].round(2))
```

<details><summary>Sandbox output of code run 71 (1,436 characters)</summary>

```
5 signed t~h 0.105 t~w 0.028 | abs t~h 0.044 t~w 0.056 | h~w 0.131 abs 0.109
6 signed t~h -0.007 t~w -0.026 | abs t~h 0.055 t~w 0.077 | h~w 0.158 abs 0.147
7 signed t~h 0.061 t~w 0.102 | abs t~h 0.078 t~w 0.144 | h~w 0.115 abs 0.103
9 signed t~h 0.033 t~w 0.020 | abs t~h 0.004 t~w 0.024 | h~w 0.035 abs 0.046
[[ 0.17  0.08 -0.12 -0.15  0.05  0.07  0.05  0.06 -0.01  0.12  0.04  0.  ]
 [ 0.26 -0.1  -0.01 -0.09  0.09 -0.04  0.08  0.15  0.02 -0.1   0.02  0.03]
 [ 0.19 -0.05 -0.06 -0.03  0.18 -0.06 -0.06  0.16 -0.01  0.12  0.05  0.03]
 [ 0.22  0.01 -0.06 -0.08 -0.13 -0.06 -0.1   0.2  -0.03  0.19 -0.03  0.01]
 [ 0.23 -0.01  0.02 -0.06 -0.05 -0.24  0.03  0.16  0.   -0.   -0.04  0.06]
 [ 0.14 -0.07 -0.04 -0.05  0.03 -0.15 -0.01  0.05 -0.13  0.13  0.04  0.05]
 [-0.18 -0.02  0.02  0.02  0.13  0.02 -0.03 -0.15  0.03 -0.01  0.08 -0.  ]
 [-0.4   0.24  0.03  0.06 -0.08  0.23  0.33 -0.52 -0.   -0.11  0.01 -0.06]
 [-0.08 -0.05 -0.16 -0.07  0.09  0.11  0.   -0.12  0.01  0.01  0.07 -0.05]
 [ 0.01  0.03 -0.01  0.01  0.16 -0.04 -0.1   0.09 -0.04  0.05 -0.02 -0.05]
 [ 0.12  0.02  0.02 -0.    0.08  0.   -0.09  0.13  0.05 -0.08 -0.04  0.03]
 [ 0.16 -0.11  0.05  0.07  0.02 -0.13 -0.17  0.16 -0.01 -0.1  -0.08  0.03]
 [ 0.16 -0.12  0.1   0.09  0.08 -0.11 -0.14  0.15  0.07 -0.23 -0.1  -0.  ]
 [ 0.2  -0.05  0.1   0.09  0.01 -0.16 -0.1   0.11 -0.04 -0.02 -0.01  0.04]
 [ 0.18 -0.03  0.05 -0.06 -0.03  0.09  0.05 -0.02  0.09 -0.01  0.02  0.07]]
```

</details>

### Turn 72 · model

The data support per-channel sign flips in block 6. Its |Gram| correlations are positive (0.055 / 0.077, comparable to block 7's 0.08 / 0.14), but the signed ones vanish (−0.007 / −0.026). That's the signature of a sign flip on a subset of channels. I'll recover the sign pattern spectrally: s = sign of the top eigenvector of A[c,d] = G_t[c,d]·(G_h+G_w)[c,d], which maximises sᵀAs. Using h/w as the reference for every block, I'll report how many channels would flip and the agreement before and after. Untouched blocks should need almost no flips.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
def gram(R):
    R=R-R.mean(0); G=R.T@R; d=np.sqrt(np.diag(G))+1e-9; return G/np.outer(d,d)
def offc(A,B):
    m=~np.eye(96,dtype=bool); return np.corrcoef(A[m],B[m])[0,1]
for b in range(15):
    Gt=gram(W[f'blocks.{b}.attn.rel_pos_t']);Gr=(gram(W[f'blocks.{b}.attn.rel_pos_h'])+gram(W[f'blocks.{b}.attn.rel_pos_w']))/2
    A=Gt*Gr; np.fill_diagonal(A,0)
    ev,evec=np.linalg.eigh(A); s=np.sign(evec[:,-1]); 
    if s.sum()<0: s=-s
    Gt2=Gt*np.outer(s,s)
    print(b,'n flipped',int((s<0).sum()),'agree before %.3f after %.3f'%(offc(Gt,Gr),offc(Gt2,Gr)), 'eig gap %.2f/%.2f'%(ev[-1],ev[-2]))
```

<details><summary>Sandbox output of code run 72 (967 characters)</summary>

```
0 n flipped 34 agree before 0.244 after 0.273 eig gap 5.56/1.29
1 n flipped 39 agree before 0.245 after 0.570 eig gap 14.18/1.91
2 n flipped 36 agree before 0.114 after 0.276 eig gap 3.33/2.35
3 n flipped 41 agree before 0.076 after 0.364 eig gap 8.87/4.96
4 n flipped 47 agree before 0.057 after 0.357 eig gap 5.96/3.62
5 n flipped 43 agree before 0.093 after 0.257 eig gap 5.81/4.16
6 n flipped 47 agree before -0.022 after 0.239 eig gap 4.41/2.86
7 n flipped 37 agree before 0.109 after 0.409 eig gap 7.98/4.12
8 n flipped 36 agree before 0.061 after 0.418 eig gap 8.76/4.30
9 n flipped 43 agree before 0.037 after 0.280 eig gap 5.13/4.99
10 n flipped 27 agree before 0.165 after 0.329 eig gap 5.47/2.88
11 n flipped 25 agree before 0.182 after 0.351 eig gap 5.76/4.04
12 n flipped 15 agree before 0.249 after 0.338 eig gap 5.83/3.68
13 n flipped 37 agree before 0.150 after 0.292 eig gap 3.96/3.13
14 n flipped 25 agree before 0.166 after 0.227 eig gap 4.39/2.90
```

</details>

### Turn 73 · model

The spectral sign recovery overfits: every block "improves" after flipping 15–47 channels, so it can't discriminate. Block 6's signed agreement (−0.02) is only marginally below blocks 9, 4 and 8 (0.04–0.06), which is too weak to act on. A time reversal of `rel_pos_t` rows would be invisible to the channel Gram anyway, since RᵀR is invariant to row order. Instead I'll use the 15×15 row-to-row correlation matrix, which captures how temporal offsets relate. For each block I'll compare it, and its time-flipped version, against the mean of the other blocks. A reversed table should match better when flipped.

```python
import numpy as np
np.set_printoptions(linewidth=250,precision=2,suppress=True)
S={}
for b in range(15):
    T=W[f'blocks.{b}.attn.rel_pos_t'];T=T-T.mean(0);n=T/np.linalg.norm(T,axis=1,keepdims=True);S[b]=n@n.T
iu=np.triu_indices(15,1)
for b in range(15):
    m=np.mean([S[o] for o in range(1,15) if o!=b],axis=0)
    f=S[b][::-1,::-1]
    c1=np.corrcoef(S[b][iu],m[iu])[0,1]; c2=np.corrcoef(f[iu],m[iu])[0,1]
    # asymmetry component only
    A=S[b]-S[b][::-1,::-1]; Am=m-m[::-1,::-1]
    ca=np.corrcoef(A[iu],Am[iu])[0,1]
    print(b,'corr orig %.3f flipped %.3f  asym-part corr %.3f'%(c1,c2,ca))
```

<details><summary>Sandbox output of code run 73 (821 characters)</summary>

```
0 corr orig 0.449 flipped 0.440  asym-part corr 0.076
1 corr orig 0.690 flipped 0.685  asym-part corr 0.078
2 corr orig 0.667 flipped 0.683  asym-part corr -0.223
3 corr orig 0.847 flipped 0.835  asym-part corr 0.225
4 corr orig 0.601 flipped 0.592  asym-part corr 0.137
5 corr orig 0.867 flipped 0.884  asym-part corr -0.342
6 corr orig 0.740 flipped 0.722  asym-part corr 0.275
7 corr orig 0.743 flipped 0.737  asym-part corr 0.129
8 corr orig 0.900 flipped 0.875  asym-part corr 0.441
9 corr orig 0.733 flipped 0.740  asym-part corr -0.170
10 corr orig 0.778 flipped 0.787  asym-part corr -0.179
11 corr orig 0.725 flipped 0.710  asym-part corr 0.164
12 corr orig 0.553 flipped 0.582  asym-part corr -0.249
13 corr orig 0.760 flipped 0.767  asym-part corr -0.091
14 corr orig 0.738 flipped 0.705  asym-part corr 0.414
```

</details>

### Turn 74 · model

The time-flip test is inconclusive: tables are nearly symmetric in time, and the asymmetric parts show no consistent pattern to compare against. I'll check the class token, the readout token for every task. It enters the 96-d residual stream at block 0, so it should relate to the other stage-1 per-channel vectors (conv bias, block 0 LayerNorms). I'll correlate it against every 96-length vector.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
ct=W['pos_encoding.class_token']
r=[(c(ct,v),k) for k,v in W.items() if v.ndim==1 and v.shape[0]==96 and k!='pos_encoding.class_token']
for x in sorted(r,key=lambda t:-abs(t[0]))[:10]: print('%.3f'%x[0],x[1])
print('cls stats', ct.mean(), ct.std(), np.abs(ct).max())
```

<details><summary>Sandbox output of code run 74 (484 characters)</summary>

```
-0.275 blocks.8.attn.pool_v.norm_act.0.weight
0.225 blocks.8.attn.pool_q.norm_act.0.weight
0.224 blocks.0.attn.project.0.bias
0.215 blocks.14.attn.pool_q.norm_act.0.weight
-0.206 blocks.0.attn.pool_k.norm_act.0.bias
-0.188 blocks.12.attn.pool_v.norm_act.0.weight
0.180 blocks.8.attn.pool_v.norm_act.0.bias
-0.179 blocks.6.attn.pool_q.norm_act.0.weight
0.169 blocks.2.attn.pool_q.norm_act.0.weight
0.169 blocks.13.attn.pool_v.norm_act.0.bias
cls stats 0.00903207 0.13099228 0.31565902
```

</details>

### Turn 75 · model

The class token has no relationship to any stage-1 vector, and its mildly light-tailed distribution is within sampling noise for 96 values. Next I'll check that the conv_proj filters still line up with their own biases and residual channels. If the output filters were permuted but the bias was not, relations such as the filter-sum vs bias "DC" relation would break. I'll correlate filter sums and norms against the conv bias and the block-0 LayerNorm and `project` parameters.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
w=W['conv_proj.weight'];b=W['conv_proj.bias']
fs=w.sum((1,2,3,4)); fn=np.sqrt((w**2).sum((1,2,3,4)))
print('corr(filter sum, bias) %.3f'%c(fs,b),' corr(|fs|,|b|) %.3f'%c(np.abs(fs),np.abs(b)), ' corr(fn,|b|) %.3f'%c(fn,np.abs(b)))
for n in ['blocks.0.norm1.weight','blocks.0.norm1.bias','blocks.0.attn.project.0.bias','blocks.0.mlp.3.bias']:
    v=W[n]; print(n,'~fs %.3f ~fn %.3f ~|v| vs fn %.3f'%(c(fs,v),c(fn,v),c(fn,np.abs(v))))
q=W['blocks.0.attn.qkv.weight']; print('qkv col norm ~ fn %.3f'%c(np.linalg.norm(q,axis=0),fn), ' mlp0 col ~ fn %.3f'%c(np.linalg.norm(W['blocks.0.mlp.0.weight'],axis=0),fn))
```

<details><summary>Sandbox output of code run 75 (362 characters)</summary>

```
corr(filter sum, bias) 0.282  corr(|fs|,|b|) 0.045  corr(fn,|b|) -0.590
blocks.0.norm1.weight ~fs 0.025 ~fn 0.576 ~|v| vs fn 0.576
blocks.0.norm1.bias ~fs -0.240 ~fn 0.071 ~|v| vs fn -0.129
blocks.0.attn.project.0.bias ~fs 0.167 ~fn -0.095 ~|v| vs fn -0.489
blocks.0.mlp.3.bias ~fs -0.114 ~fn 0.063 ~|v| vs fn 0.405
qkv col norm ~ fn 0.386  mlp0 col ~ fn -0.103
```

</details>

### Turn 76 · model

The conv_proj filters are aligned with their channels: filter norm tracks block 0's `norm1` gain (0.58) and anti-tracks |bias| (−0.59). Next I'll test MLP hidden-unit alignment beyond norms. In a residual MLP, each unit's input direction (`mlp.0` row) and output direction (`mlp.3` column) live in the same residual space, so their cosines usually show a systematic bias. Units shuffled on one side would wash this out. I'll compute the per-unit cosine distribution for every block.

```python
import numpy as np
for b in range(16):
    m0=W[f'blocks.{b}.mlp.0.weight'];m3=W[f'blocks.{b}.mlp.3.weight']
    if m0.shape[1]!=m3.shape[0]: 
        print(b,'dims differ'); continue
    a=m0/np.linalg.norm(m0,axis=1,keepdims=True); o=(m3/np.linalg.norm(m3,axis=0,keepdims=True)).T
    cs=(a*o).sum(1)
    perm=(a*o[np.random.default_rng(0).permutation(len(o))]).sum(1)
    print(b,'mean cos %.3f median %.3f frac>0 %.2f | |cos| mean %.3f (perm baseline %.3f)'%(cs.mean(),np.median(cs),(cs>0).mean(),np.abs(cs).mean(),np.abs(perm).mean()))
```

<details><summary>Sandbox output of code run 76 (1,347 characters)</summary>

```
0 mean cos -0.385 median -0.419 frac>0 0.06 | |cos| mean 0.412 (perm baseline 0.106)
1 mean cos -0.088 median -0.087 frac>0 0.32 | |cos| mean 0.173 (perm baseline 0.061)
2 mean cos -0.192 median -0.197 frac>0 0.07 | |cos| mean 0.209 (perm baseline 0.067)
3 mean cos -0.050 median -0.029 frac>0 0.41 | |cos| mean 0.117 (perm baseline 0.048)
4 mean cos -0.042 median -0.034 frac>0 0.43 | |cos| mean 0.154 (perm baseline 0.048)
5 mean cos -0.009 median 0.009 frac>0 0.52 | |cos| mean 0.147 (perm baseline 0.050)
6 mean cos 0.031 median 0.035 frac>0 0.60 | |cos| mean 0.146 (perm baseline 0.049)
7 mean cos 0.054 median 0.059 frac>0 0.68 | |cos| mean 0.147 (perm baseline 0.053)
8 mean cos 0.068 median 0.072 frac>0 0.71 | |cos| mean 0.134 (perm baseline 0.051)
9 mean cos 0.087 median 0.091 frac>0 0.77 | |cos| mean 0.139 (perm baseline 0.054)
10 mean cos 0.098 median 0.110 frac>0 0.83 | |cos| mean 0.131 (perm baseline 0.053)
11 mean cos 0.129 median 0.141 frac>0 0.88 | |cos| mean 0.149 (perm baseline 0.052)
12 mean cos 0.159 median 0.169 frac>0 0.92 | |cos| mean 0.172 (perm baseline 0.048)
13 mean cos 0.177 median 0.192 frac>0 0.92 | |cos| mean 0.197 (perm baseline 0.046)
14 mean cos 0.040 median 0.044 frac>0 0.65 | |cos| mean 0.103 (perm baseline 0.043)
15 mean cos -0.026 median -0.031 frac>0 0.44 | |cos| mean 0.186 (perm baseline 0.051)
```

</details>

### Turn 77 · model

The MLPs are all intact: every block's in/out cosines sit well above the shuffled baseline and drift smoothly with depth. I'll apply the same idea to the attention circuits. Per channel I'll compute cos(v-row, `project` column), which is the OV pairing in residual space, and cos(q-row, k-row) for the QK pairing, each against a shuffled-channel baseline.

```python
import numpy as np
rng=np.random.default_rng(0)
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;Din=w.shape[1]
    P=W[f'blocks.{b}.attn.project.0.weight']; Dout=P.shape[0]
    Wq,Wk,Wv=w[:D],w[D:2*D],w[2*D:]
    nrm=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
    s=[]
    if Din==Dout:
        a=nrm(Wv); o=nrm(P.T)
        cs=(a*o).sum(1); pb=(a*o[rng.permutation(D)]).sum(1)
        s.append(f"OV cos mean {cs.mean():+.3f} |cos| {np.abs(cs).mean():.3f} (perm {np.abs(pb).mean():.3f})")
    a=nrm(Wq);k=nrm(Wk); cs=(a*k).sum(1); pb=(a*k[rng.permutation(D)]).sum(1)
    s.append(f"QK cos mean {cs.mean():+.3f} |cos| {np.abs(cs).mean():.3f} (perm {np.abs(pb).mean():.3f})")
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 77 (1,340 characters)</summary>

```
0 OV cos mean -0.093 |cos| 0.745 (perm 0.077) | QK cos mean +0.058 |cos| 0.321 (perm 0.126)
1 QK cos mean +0.020 |cos| 0.289 (perm 0.121)
2 OV cos mean -0.007 |cos| 0.380 (perm 0.061) | QK cos mean +0.013 |cos| 0.194 (perm 0.086)
3 QK cos mean +0.018 |cos| 0.241 (perm 0.085)
4 OV cos mean -0.005 |cos| 0.188 (perm 0.043) | QK cos mean +0.007 |cos| 0.248 (perm 0.064)
5 OV cos mean -0.026 |cos| 0.160 (perm 0.048) | QK cos mean +0.032 |cos| 0.196 (perm 0.056)
6 OV cos mean -0.026 |cos| 0.193 (perm 0.043) | QK cos mean +0.004 |cos| 0.161 (perm 0.056)
7 OV cos mean -0.030 |cos| 0.222 (perm 0.045) | QK cos mean -0.003 |cos| 0.119 (perm 0.054)
8 OV cos mean +0.004 |cos| 0.164 (perm 0.044) | QK cos mean +0.002 |cos| 0.119 (perm 0.054)
9 OV cos mean -0.068 |cos| 0.169 (perm 0.043) | QK cos mean +0.008 |cos| 0.085 (perm 0.050)
10 OV cos mean -0.002 |cos| 0.169 (perm 0.042) | QK cos mean -0.006 |cos| 0.078 (perm 0.049)
11 OV cos mean +0.001 |cos| 0.173 (perm 0.040) | QK cos mean +0.011 |cos| 0.079 (perm 0.050)
12 OV cos mean +0.020 |cos| 0.197 (perm 0.040) | QK cos mean +0.010 |cos| 0.064 (perm 0.050)
13 OV cos mean -0.008 |cos| 0.147 (perm 0.040) | QK cos mean +0.018 |cos| 0.100 (perm 0.048)
14 QK cos mean +0.013 |cos| 0.091 (perm 0.045)
15 OV cos mean -0.164 |cos| 0.236 (perm 0.037) | QK cos mean +0.054 |cos| 0.262 (perm 0.056)
```

</details>

### Turn 78 · model

These pairings give strong fingerprints. The OV |cos| sits 3–10× above the shuffled baseline in every testable block, and QK stays above baseline everywhere while declining smoothly with depth. The transition blocks 1, 3 and 14 couldn't be tested because their v rows and `project` columns live in different-width spaces. I'll map the v rows through the block's skip projection to bridge that gap. I'll also print the OV |cos| per head for every block, to catch a single misaligned head.

```python
import numpy as np
rng=np.random.default_rng(0)
nrm=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=D//96
    P=W[f'blocks.{b}.attn.project.0.weight']
    Wv=w[2*D:]
    if f'blocks.{b}.project.weight' in W:
        Wv=Wv@W[f'blocks.{b}.project.weight'].T
    a=nrm(Wv);o=nrm(P.T); cs=(a*o).sum(1)
    pb=np.abs((a*o[rng.permutation(D)]).sum(1)).mean()
    ph=[round(float(np.abs(cs[h*96:(h+1)*96]).mean()),3) for h in range(nh)]
    print(b,'OV |cos| per head',ph,'perm %.3f'%pb, 'mean signed per head',[round(float(cs[h*96:(h+1)*96].mean()),3) for h in range(nh)])
```

<details><summary>Sandbox output of code run 78 (1,803 characters)</summary>

```
0 OV |cos| per head [0.745] perm 0.077 mean signed per head [-0.093]
1 OV |cos| per head [0.157, 0.335] perm 0.062 mean signed per head [0.004, 0.011]
2 OV |cos| per head [0.397, 0.362] perm 0.067 mean signed per head [-0.019, 0.005]
3 OV |cos| per head [0.094, 0.121, 0.2, 0.144] perm 0.043 mean signed per head [0.015, 0.018, 0.018, 0.03]
4 OV |cos| per head [0.164, 0.146, 0.277, 0.167] perm 0.045 mean signed per head [-0.023, -0.008, 0.005, 0.006]
5 OV |cos| per head [0.133, 0.171, 0.131, 0.205] perm 0.042 mean signed per head [-0.014, -0.044, -0.032, -0.013]
6 OV |cos| per head [0.282, 0.094, 0.175, 0.222] perm 0.043 mean signed per head [-0.052, 0.008, -0.01, -0.051]
7 OV |cos| per head [0.107, 0.247, 0.35, 0.184] perm 0.046 mean signed per head [-0.031, -0.035, -0.043, -0.011]
8 OV |cos| per head [0.176, 0.103, 0.189, 0.19] perm 0.040 mean signed per head [0.013, -0.005, -0.013, 0.021]
9 OV |cos| per head [0.224, 0.147, 0.132, 0.175] perm 0.045 mean signed per head [-0.079, -0.064, -0.053, -0.076]
10 OV |cos| per head [0.13, 0.168, 0.26, 0.117] perm 0.041 mean signed per head [-0.013, 0.012, 0.007, -0.015]
11 OV |cos| per head [0.125, 0.146, 0.23, 0.191] perm 0.041 mean signed per head [-0.014, -0.062, 0.048, 0.033]
12 OV |cos| per head [0.193, 0.205, 0.161, 0.23] perm 0.043 mean signed per head [0.019, 0.036, -0.009, 0.035]
13 OV |cos| per head [0.181, 0.108, 0.155, 0.141] perm 0.041 mean signed per head [-0.03, -0.006, -0.0, 0.003]
14 OV |cos| per head [0.055, 0.059, 0.065, 0.06, 0.082, 0.089, 0.058, 0.051] perm 0.045 mean signed per head [0.007, -0.008, 0.025, 0.012, 0.006, 0.017, 0.002, -0.001]
15 OV |cos| per head [0.199, 0.241, 0.239, 0.237, 0.242, 0.253, 0.25, 0.228] perm 0.037 mean signed per head [-0.14, -0.169, -0.166, -0.166, -0.167, -0.164, -0.193, -0.143]
```

</details>

### Turn 79 · model

Block 14 is the exception. Through its skip projection, the OV |cos| per head is only 0.05–0.09 against a 0.045 shuffled baseline. Blocks 1 and 3, mapped the same way, reach 0.09–0.33. That points to a possible channel shuffle between block 14's v rows and `project` columns. I'll compute the full per-head 96×96 |cos| matrix and solve the optimal assignment with the Hungarian algorithm. A shuffled pairing would yield a non-identity matching with much higher total similarity. Block 3 serves as the control.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
nrm=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
for b in [3,14]:
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=D//96
    P=W[f'blocks.{b}.attn.project.0.weight']
    Wv=w[2*D:]@W[f'blocks.{b}.project.weight'].T
    a=nrm(Wv);o=nrm(P.T)
    for h in range(nh):
        C=np.abs(a[h*96:(h+1)*96]@o[h*96:(h+1)*96].T)
        r,cidx=linear_sum_assignment(-C)
        print(b,h,'diag mean %.3f  best-assign mean %.3f  frac identity %.2f'%(np.diag(C).mean(),C[r,cidx].mean(),(cidx==np.arange(96)).mean()))
```

<details><summary>Sandbox output of code run 79 (776 characters)</summary>

```
3 0 diag mean 0.094  best-assign mean 0.148  frac identity 0.25
3 1 diag mean 0.121  best-assign mean 0.174  frac identity 0.32
3 2 diag mean 0.200  best-assign mean 0.234  frac identity 0.53
3 3 diag mean 0.144  best-assign mean 0.186  frac identity 0.36
14 0 diag mean 0.055  best-assign mean 0.146  frac identity 0.04
14 1 diag mean 0.059  best-assign mean 0.163  frac identity 0.02
14 2 diag mean 0.065  best-assign mean 0.152  frac identity 0.05
14 3 diag mean 0.060  best-assign mean 0.158  frac identity 0.00
14 4 diag mean 0.082  best-assign mean 0.162  frac identity 0.05
14 5 diag mean 0.089  best-assign mean 0.159  frac identity 0.12
14 6 diag mean 0.058  best-assign mean 0.151  frac identity 0.03
14 7 diag mean 0.051  best-assign mean 0.154  frac identity 0.02
```

</details>

### Turn 80 · model

In block 14 the optimal assignment is almost never the identity (0–12% of channels, versus 25–53% in block 3), and it roughly doubles the similarity. Either the v-row/`project`-column pairing in block 14 is scrambled, or the skip projection used as the bridge is unreliable. If the channels were permuted consistently within every head, the per-head assignments should agree with each other. I'll check that, then look at the skip projection's own statistics.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
nrm=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
b=14
w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=8
P=W[f'blocks.{b}.attn.project.0.weight']
Wv=w[2*D:]@W[f'blocks.{b}.project.weight'].T
a=nrm(Wv);o=nrm(P.T)
assign=[]
Csum=np.zeros((96,96))
for h in range(nh):
    C=np.abs(a[h*96:(h+1)*96]@o[h*96:(h+1)*96].T); Csum+=C
    r,cidx=linear_sum_assignment(-C); assign.append(cidx)
assign=np.array(assign)
agree=np.mean([np.mean(assign[i]==assign[j]) for i in range(nh) for j in range(i+1,nh)])
print('pairwise head assignment agreement',agree)
r,cc=linear_sum_assignment(-Csum); print('summed: identity frac',np.mean(cc==np.arange(96)),'mean val %.3f vs diag %.3f'%(Csum[r,cc].mean()/nh,np.diag(Csum).mean()/nh))
print(cc[:30])
# Check skip projection stats
S=W['blocks.14.project.weight']; print('skip14 sv',np.linalg.svd(S,compute_uv=False)[[0,1,5,50,200,383]].round(3))
for bb in [1,3]: print('skip',bb,np.linalg.svd(W[f'blocks.{bb}.project.weight'],compute_uv=False)[[0,1,5,50,-1]].round(3))
```

<details><summary>Sandbox output of code run 80 (331 characters)</summary>

```
pairwise head assignment agreement 0.01450892857142857
summed: identity frac 0.125 mean val 0.085 vs diag 0.065
[32 18 42  2  4  5 22 80 24 82 10 11 81 93 70 15 27 62 54 67 94 13 20 16
 71 75 35 40 59 74]
skip14 sv [6.978 6.831 4.911 3.038 1.515 0.173]
skip 1 [2.728 2.437 1.888 0.713 0.081]
skip 3 [4.972 3.461 3.03  1.563 0.168]
```

</details>

### Turn 81 · model

Block 14's per-head best assignments agree between heads only 1.5% of the time, so there is no consistent channel permutation. The weak OV signal is more likely a limitation of the skip-projection bridge at the 384→768 transition. I'll return to the temporal tables, the parts most relevant to EF. Block 12's `rel_pos_t` had the lowest lag-1 smoothness and the largest reorder gain among blocks 11–14. A row permutation wouldn't show in any channel-Gram or column-norm test. To see whether block 12 is a true outlier, I'll compute the exact optimal row ordering (Held-Karp, vectorised) for all blocks 0–14 and compare base versus best adjacency.

```python
import numpy as np
def best_path(S):
    n=len(S); N=1<<n
    dp=np.full((N,n),-1e9); dp[[1<<i for i in range(n)],range(n)]=0
    par=np.full((N,n),-1,dtype=np.int16)
    for m in range(1,N):
        row=dp[m]
        if row.max()<-1e8: continue
        for k in range(n):
            if m>>k&1: continue
            cand=row+S[:,k]
            j=int(cand.argmax())
            if cand[j]>dp[m|1<<k,k]: dp[m|1<<k,k]=cand[j]; par[m|1<<k,k]=j
    j=int(dp[N-1].argmax()); best=dp[N-1,j]; m=N-1; path=[]
    while j!=-1:
        path.append(j); pj=int(par[m,j]); m^=1<<j; j=pj
    return best,path[::-1]
for b in range(15):
    T=W[f'blocks.{b}.attn.rel_pos_t'];T=T-T.mean(0)
    n=T/np.linalg.norm(T,axis=1,keepdims=True); S=n@n.T
    base=sum(S[i,i+1] for i in range(14))
    best,p=best_path(S)
    print(b,'base %.2f best %.2f gain %.2f'%(base,best,best-base),p)
```

<details><summary>Sandbox output of code run 81 (1,251 characters)</summary>

```
0 base 2.80 best 3.34 gain 0.54 [13, 12, 7, 14, 11, 10, 8, 9, 6, 5, 4, 3, 2, 1, 0]
1 base 4.40 best 4.87 gain 0.48 [13, 1, 2, 3, 4, 5, 9, 10, 11, 12, 14, 0, 6, 7, 8]
2 base 3.50 best 4.00 gain 0.51 [14, 0, 13, 1, 2, 12, 9, 10, 11, 3, 4, 5, 6, 8, 7]
3 base 5.49 best 5.81 gain 0.32 [14, 0, 7, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4, 5, 6]
4 base 4.41 best 5.10 gain 0.70 [7, 8, 9, 10, 1, 2, 13, 12, 3, 11, 4, 5, 6, 14, 0]
5 base 7.02 best 7.02 gain 0.00 [14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
6 base 4.54 best 4.91 gain 0.37 [14, 13, 12, 11, 10, 9, 0, 8, 1, 2, 3, 4, 5, 6, 7]
7 base 6.47 best 6.63 gain 0.16 [10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
8 base 6.70 best 6.77 gain 0.07 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0]
9 base 8.86 best 8.96 gain 0.10 [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0]
10 base 6.44 best 6.44 gain -0.00 [14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]
11 base 3.84 best 4.33 gain 0.48 [4, 5, 6, 7, 8, 9, 10, 1, 11, 12, 13, 2, 3, 14, 0]
12 base 1.75 best 3.76 gain 2.01 [3, 4, 1, 2, 12, 13, 11, 10, 5, 6, 9, 8, 7, 14, 0]
13 base 3.40 best 3.87 gain 0.47 [14, 0, 7, 5, 6, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4]
14 base 3.64 best 4.83 gain 1.19 [9, 10, 11, 12, 2, 3, 4, 5, 6, 7, 8, 1, 13, 14, 0]
```

</details>

### Turn 82 · model

Block 12 is a clear outlier on this measure. Its optimal reordering gains 2.0 in adjacency, while every other block gains at most 0.7 except block 14 (1.19, mostly from re-placing edge rows). However, its anomaly is concentrated in two strongly negative links (rows 13–14 at −0.58 and 6–7 at −0.18), and rows 0, 7 and 14 still have the largest norms, as in other blocks. So it isn't clearly a random shuffle. Before deciding, I'll check for exact edit signatures. Shuffling or sorting a tensor preserves its multiset of values, so I'll look for same-size tensor pairs with identical sorted values, tensors that are sorted along an axis, and tensors whose values are mirror-symmetric.

```python
import numpy as np
from collections import defaultdict
bysize=defaultdict(list)
for k,v in W.items(): bysize[v.size].append(k)
for s,ks in bysize.items():
    if len(ks)<2: continue
    srt={k:np.sort(W[k].ravel()) for k in ks}
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            if np.allclose(srt[ks[i]],srt[ks[j]],atol=1e-7): print('SAME MULTISET',ks[i],ks[j])
for k,v in W.items():
    if v.ndim>=1 and v.size>8:
        for ax in range(v.ndim):
            if v.shape[ax]<4: continue
            d=np.diff(v,axis=ax)
            if (d>=0).all() or (d<=0).all(): print('SORTED',k,'axis',ax)
            frac=max((d>0).mean(),(d<0).mean())
            if frac>0.9: print('nearly sorted',k,ax,frac)
    if v.ndim==2 and v.shape[0]==v.shape[1]:
        if np.allclose(v,v.T,atol=1e-6): print('SYMMETRIC',k)
    if v.ndim==5:
        for ax in (2,3,4):
            if np.allclose(v,np.flip(v,axis=ax),atol=1e-7): print('FLIP-SYM',k,ax)
print('done')
```

<details><summary>Sandbox output of code run 82 (5 characters)</summary>

```
done
```

</details>

### Turn 83 · model

No exact signatures: no tensor is a reshuffled copy of another, none is sorted, and none is exactly mirror-symmetric. Next I'll look for internal copying, such as a row duplicated exactly within the same tensor (as a tile or broadcast bug would produce) or a run of identical values, across every tensor's first-axis slices.

```python
import numpy as np
for k,v in W.items():
    if v.ndim<2: 
        u,cnt=np.unique(v,return_counts=True)
        if cnt.max()>2: print('repeat vals',k,u[cnt.argmax()],cnt.max())
        continue
    a=v.reshape(v.shape[0],-1)
    _,idx,cnt=np.unique(a,axis=0,return_index=True,return_counts=True)
    if cnt.max()>1: print('dup rows',k,cnt.max())
    b=v.reshape(-1,v.shape[-1]) if v.ndim==2 else None
    u,cnt=np.unique(v.ravel(),return_counts=True)
    if cnt.max()>max(3,v.size*1e-4): print('repeated value',k,u[cnt.argmax()],cnt.max(),'of',v.size)
print('done')
```

<details><summary>Sandbox output of code run 83 (5 characters)</summary>

```
done
```

</details>

### Turn 84 · model

Nothing duplicated or repeated, so the bug must be a continuous change: a permutation, sign flip, rescale, rotation or replacement with plausible values. The per-head OV pairing was already checked. A swap of q heads relative to k heads would show up as individual heads dropping to the shuffled baseline in the per-channel q-row/k-row cosine. I'll print that per head for every block.

```python
import numpy as np
rng=np.random.default_rng(0)
nrm=lambda X: X/np.linalg.norm(X,axis=1,keepdims=True)
for b in range(16):
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=D//96
    q=nrm(w[:D]);k=nrm(w[D:2*D])
    cs=np.abs((q*k).sum(1)); pb=np.abs((q*k[rng.permutation(D)]).sum(1)).mean()
    print(b,[round(float(cs[h*96:(h+1)*96].mean()),3) for h in range(nh)],'perm %.3f'%pb)
```

<details><summary>Sandbox output of code run 84 (674 characters)</summary>

```
0 [0.321] perm 0.101
1 [0.234, 0.345] perm 0.114
2 [0.199, 0.19] perm 0.084
3 [0.296, 0.212, 0.236, 0.219] perm 0.089
4 [0.37, 0.181, 0.244, 0.197] perm 0.056
5 [0.16, 0.31, 0.188, 0.125] perm 0.059
6 [0.135, 0.192, 0.144, 0.172] perm 0.055
7 [0.138, 0.099, 0.09, 0.15] perm 0.054
8 [0.076, 0.175, 0.105, 0.119] perm 0.055
9 [0.078, 0.07, 0.095, 0.097] perm 0.052
10 [0.08, 0.073, 0.088, 0.071] perm 0.048
11 [0.08, 0.093, 0.078, 0.063] perm 0.048
12 [0.057, 0.074, 0.062, 0.062] perm 0.049
13 [0.154, 0.103, 0.085, 0.057] perm 0.054
14 [0.084, 0.086, 0.08, 0.099, 0.109, 0.12, 0.074, 0.077] perm 0.044
15 [0.245, 0.291, 0.216, 0.262, 0.251, 0.294, 0.253, 0.285] perm 0.054
```

</details>

### Turn 85 · model

Block 12 is now weakest on several tests: QK pairing (0.057–0.074 against a 0.049 baseline), temporal-row smoothness, and q-gain alignment. But blocks 9–11 are nearly as weak on QK, and its q and k rows each still align with their own pool kernels (0.40 and 0.84), so I can't pin a single edit there. I'll revisit block 13's `mlp.3`. Both its bias correlation (0.67) and its output-Gram correlation with block 12 (0.68, versus 0.74–0.79 in the trend) dip. Partially edited output rows would show up as specific residual channels whose Gram row no longer matches the neighbouring blocks. I'll compute per-channel Gram-row correlations between adjacent blocks and list the worst channels for each pair.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
def rowgram(b):
    m3=W[f'blocks.{b}.mlp.3.weight']; G=m3@m3.T; d=np.sqrt(np.diag(G)); return G/np.outer(d,d)
G={b:rowgram(b) for b in range(4,14)}
for b in range(5,14):
    A=G[b-1];B=G[b]
    cs=np.array([np.corrcoef(np.delete(A[i],i),np.delete(B[i],i))[0,1] for i in range(384)])
    o=np.argsort(cs)[:6]
    print(b-1,b,'median %.2f'%np.median(cs),'worst',o,cs[o].round(2))
```

<details><summary>Sandbox output of code run 85 (727 characters)</summary>

```
4 5 median 0.62 worst [367 104 236 258 265 167] [0.36 0.41 0.42 0.44 0.44 0.45]
5 6 median 0.65 worst [ 64 378 121 183 262 224] [0.4  0.47 0.48 0.49 0.49 0.5 ]
6 7 median 0.68 worst [252  34 114  88 121 296] [0.28 0.4  0.47 0.47 0.48 0.49]
7 8 median 0.68 worst [ 39 349 376 380 299 354] [0.46 0.47 0.48 0.48 0.48 0.48]
8 9 median 0.69 worst [178 252 116 376 292 227] [0.49 0.5  0.51 0.51 0.51 0.53]
9 10 median 0.73 worst [292 279 114 382 261 204] [0.43 0.46 0.52 0.52 0.53 0.54]
10 11 median 0.76 worst [218  42 117 278 333  58] [0.33 0.4  0.47 0.48 0.51 0.51]
11 12 median 0.75 worst [372 291 125  87 348 281] [0.47 0.56 0.56 0.57 0.57 0.59]
12 13 median 0.68 worst [369 276 326 148 275 305] [0.42 0.44 0.48 0.5  0.51 0.51]
```

</details>

### Turn 86 · model

The per-channel `mlp.3` Gram drift is uniform, with no specific channels standing out, so block 13's MLP is natural. One sign-sensitive possibility is left. A negated LayerNorm gamma on a pooled channel would invert that channel's contribution to scores, rel-pos and the residual-pooling add. Natural negative gammas are usually tiny, but block 0's `pool_k` has a −1.48. I'll list every LayerNorm gamma below −0.1.

```python
import numpy as np
for k,v in W.items():
    if k.endswith('weight') and v.ndim==1:
        neg=np.where(v<-0.1)[0]
        if len(neg): print(k, 'n=%d'%len(neg), list(zip(neg.tolist(), v[neg].round(3).tolist()))[:10], 'mean %.2f'%v.mean())
```

<details><summary>Sandbox output of code run 86 (933 characters)</summary>

```
blocks.0.attn.pool_q.norm_act.0.weight n=1 [(83, -0.15700000524520874)] mean 1.07
blocks.0.attn.pool_k.norm_act.0.weight n=1 [(53, -1.4819999933242798)] mean 1.29
blocks.4.attn.pool_k.norm_act.0.weight n=1 [(65, -0.42800000309944153)] mean 2.97
blocks.6.attn.pool_k.norm_act.0.weight n=2 [(61, -0.10100000351667404), (94, -0.12200000137090683)] mean 2.89
blocks.8.norm2.weight n=1 [(272, -0.1469999998807907)] mean 0.87
blocks.9.norm2.weight n=1 [(362, -0.13199999928474426)] mean 0.95
blocks.10.norm2.weight n=1 [(255, -0.15800000727176666)] mean 1.15
blocks.12.norm2.weight n=1 [(323, -0.15800000727176666)] mean 1.18
blocks.13.norm2.weight n=2 [(255, -0.14000000059604645), (362, -0.19699999690055847)] mean 1.17
blocks.14.norm2.weight n=4 [(26, -0.10100000351667404), (151, -0.14100000262260437), (387, -0.1289999932050705), (541, -0.17499999701976776)] mean 0.30
blocks.15.norm2.weight n=1 [(26, -0.1550000011920929)] mean 0.30
```

</details>

### Turn 87 · model

These negatives are rare and small. The exceptions (block 0 `pool_k` ch53, block 4 ch65) sit in `pool_k`, whose betas don't matter and whose gammas drift freely. That looks natural.

Back to block 14, where the skip-projection bridge was weakest. A more direct test: the attention's OV map P·W_v (768×384) and the skip projection S (768×384) both write into the same new residual stream from the same normalized input. So in a healthy transition block they should correlate. I'll compare corr(vec(P·W_v), vec(S)) for blocks 1, 3 and 14. For the same-width blocks, I'll check whether P·W_v has a systematic diagonal, as a reference.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a.ravel(),b_.ravel())[0,1]
for b in [1,3,14]:
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3
    P=W[f'blocks.{b}.attn.project.0.weight']; S=W[f'blocks.{b}.project.weight']
    OV=P@w[2*D:]
    print(b,'corr(OV, skip) %.3f'%c(OV,S), ' corr(OV, skip) with v rows permuted: %.3f'%c(P@w[2*D:][np.random.default_rng(0).permutation(D)],S))
for b in [2,4,8,12,13,15]:
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;P=W[f'blocks.{b}.attn.project.0.weight']
    OV=P@w[2*D:]; d=np.diag(OV)
    print(b,'OV diag mean %.3f, offdiag std %.3f, trace/fro %.3f'%(d.mean(),OV[~np.eye(len(OV),dtype=bool)].std(),np.trace(OV)/np.linalg.norm(OV)))
```

<details><summary>Sandbox output of code run 87 (558 characters)</summary>

```
1 corr(OV, skip) -0.000  corr(OV, skip) with v rows permuted: -0.012
3 corr(OV, skip) 0.037  corr(OV, skip) with v rows permuted: -0.004
14 corr(OV, skip) 0.009  corr(OV, skip) with v rows permuted: 0.005
2 OV diag mean -0.015, offdiag std 0.096, trace/fro -0.151
4 OV diag mean -0.006, offdiag std 0.115, trace/fro -0.053
8 OV diag mean 0.007, offdiag std 0.117, trace/fro 0.061
12 OV diag mean 0.054, offdiag std 0.128, trace/fro 0.421
13 OV diag mean -0.016, offdiag std 0.131, trace/fro -0.119
15 OV diag mean -0.758, offdiag std 0.201, trace/fro -3.741
```

</details>

### Turn 88 · model

The OV-vs-skip comparison is uninformative everywhere (correlations about 0.00–0.04, even for the transition blocks), so it can't validate block 14 either way. I also cross-checked the temporal kernel asymmetries against where each `rel_pos_t` peaks. In every block, keys shifted toward t−1 go with a table that prefers offset index 6, so no temporal table is reversed.

One remaining candidate is block 2's `pool_v` gamma. Elsewhere |γ_v| clearly anti-correlates with the v-row norms and kernel norms, but in block 2 it is about 0. I'll score each block's |γ_v| against its v-row norms, kernel norms and |v-bias| with permutation-based z-scores. A shuffled gamma should sit near z = 0 on all three.

```python
import numpy as np
rng=np.random.default_rng(0)
def z(a,b,n=2000):
    r=np.corrcoef(a,b)[0,1]; null=np.array([np.corrcoef(a,b[rng.permutation(len(b))])[0,1] for _ in range(n)])
    return r,(r-null.mean())/null.std()
for p,i in zip('qkv',range(3)):
    print('==',p)
    for b in range(16):
        w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias'];D=w.shape[0]//3;nh=D//96
        rn=np.sqrt((w[i*D:(i+1)*D].reshape(nh,96,-1)**2).sum((0,2)))
        bn=np.sqrt((bb[i*D:(i+1)*D].reshape(nh,96)**2).sum(0))
        kn=np.linalg.norm(W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27),axis=1)
        g=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight'])
        out=[z(g,x,500) for x in (rn,kn,bn)]
        print(b,' '.join(f"{n}:{r:+.2f}(z{zz:+.1f})" for n,(r,zz) in zip(['rows','kern','bias'],out)))
```

<details><summary>Sandbox output of code run 88 (2,721 characters)</summary>

```
== q
0 rows:-0.28(z-2.7) kern:-0.58(z-5.7) bias:-0.09(z-1.0)
1 rows:-0.11(z-1.1) kern:-0.33(z-3.4) bias:-0.14(z-1.4)
2 rows:-0.02(z-0.2) kern:-0.25(z-2.4) bias:-0.38(z-3.8)
3 rows:-0.42(z-4.1) kern:-0.26(z-2.6) bias:-0.09(z-0.8)
4 rows:-0.19(z-1.9) kern:-0.15(z-1.5) bias:-0.19(z-2.0)
5 rows:-0.16(z-1.6) kern:-0.06(z-0.7) bias:-0.27(z-2.7)
6 rows:-0.07(z-0.8) kern:-0.08(z-0.8) bias:-0.35(z-3.6)
7 rows:+0.09(z+0.9) kern:-0.09(z-0.9) bias:-0.37(z-3.6)
8 rows:+0.21(z+2.1) kern:-0.05(z-0.5) bias:-0.46(z-4.4)
9 rows:-0.01(z-0.0) kern:-0.24(z-2.4) bias:-0.28(z-2.9)
10 rows:+0.08(z+0.7) kern:-0.33(z-3.2) bias:-0.28(z-2.8)
11 rows:+0.16(z+1.6) kern:-0.38(z-3.6) bias:-0.25(z-2.5)
12 rows:+0.05(z+0.5) kern:-0.20(z-2.1) bias:-0.13(z-1.3)
13 rows:-0.38(z-3.7) kern:-0.49(z-4.8) bias:-0.29(z-2.9)
14 rows:-0.08(z-0.7) kern:-0.59(z-5.6) bias:-0.41(z-3.9)
15 rows:-0.34(z-3.4) kern:+0.04(z+0.3) bias:-0.62(z-6.0)
== k
0 rows:-0.17(z-1.7) kern:+0.14(z+1.3) bias:+0.54(z+5.1)
1 rows:-0.04(z-0.5) kern:+0.04(z+0.3) bias:+0.26(z+2.3)
2 rows:+0.22(z+2.1) kern:-0.08(z-0.7) bias:+0.46(z+5.0)
3 rows:-0.18(z-1.8) kern:-0.12(z-1.1) bias:+0.21(z+2.0)
4 rows:+0.38(z+3.8) kern:+0.11(z+1.1) bias:+0.32(z+3.0)
5 rows:+0.37(z+3.7) kern:+0.26(z+2.5) bias:+0.56(z+5.2)
6 rows:+0.14(z+1.5) kern:+0.19(z+1.8) bias:+0.22(z+2.1)
7 rows:+0.10(z+0.9) kern:+0.11(z+1.1) bias:+0.19(z+1.9)
8 rows:+0.12(z+1.3) kern:+0.36(z+3.5) bias:+0.31(z+3.2)
9 rows:+0.45(z+4.3) kern:+0.46(z+4.6) bias:+0.28(z+2.7)
10 rows:+0.32(z+3.0) kern:+0.45(z+4.6) bias:+0.16(z+1.6)
11 rows:+0.41(z+4.0) kern:+0.51(z+5.0) bias:+0.16(z+1.6)
12 rows:-0.00(z+0.0) kern:-0.02(z-0.2) bias:+0.03(z+0.2)
13 rows:-0.23(z-2.3) kern:-0.19(z-1.8) bias:-0.10(z-1.0)
14 rows:-0.16(z-1.5) kern:+0.01(z+0.1) bias:-0.23(z-2.3)
15 rows:-0.64(z-6.0) kern:-0.19(z-1.8) bias:-0.49(z-4.8)
== v
0 rows:-0.55(z-5.4) kern:-0.50(z-5.1) bias:-0.21(z-2.2)
1 rows:-0.55(z-5.3) kern:-0.41(z-4.0) bias:-0.07(z-0.7)
2 rows:+0.02(z+0.2) kern:-0.03(z-0.3) bias:+0.04(z+0.3)
3 rows:-0.61(z-6.2) kern:-0.68(z-6.6) bias:-0.39(z-3.9)
4 rows:-0.53(z-5.3) kern:-0.35(z-3.4) bias:-0.19(z-2.0)
5 rows:-0.37(z-3.6) kern:-0.47(z-4.7) bias:-0.37(z-3.4)
6 rows:-0.46(z-4.6) kern:-0.43(z-4.2) bias:-0.45(z-4.4)
7 rows:-0.33(z-3.3) kern:-0.52(z-5.0) bias:-0.38(z-3.8)
8 rows:-0.48(z-4.9) kern:-0.63(z-6.1) bias:-0.46(z-4.4)
9 rows:-0.23(z-2.3) kern:-0.55(z-5.7) bias:-0.47(z-4.6)
10 rows:-0.11(z-1.1) kern:-0.48(z-5.1) bias:-0.57(z-5.7)
11 rows:-0.51(z-5.0) kern:-0.65(z-6.5) bias:-0.50(z-5.1)
12 rows:-0.17(z-1.7) kern:-0.42(z-3.9) bias:-0.54(z-4.9)
13 rows:-0.39(z-3.8) kern:-0.44(z-4.7) bias:-0.53(z-5.2)
14 rows:-0.88(z-8.9) kern:-0.79(z-7.7) bias:-0.62(z-5.8)
15 rows:-0.74(z-7.3) kern:-0.80(z-7.6) bias:-0.33(z-3.2)
```

</details>

### Turn 89 · model

This permutation-z table finally gives a consistent fingerprint for v. In every block except one, |γ_v| is significantly anti-correlated with its v-row norms, kernel norms and v-bias (z from −2 to −9 on at least two of the three). Block 2 is the exception, at z ≈ 0 on all three. Block 12's `pool_k` gamma is also decoupled, but the k pattern is unstable across blocks (positive in 8–11, negative in 13–15).

Block 2's γ_v is not simply misplaced, though. It still shows the normal correlations with block 2's q-gain (−0.66) and k-gain (+0.61), and the v rows are confirmed in place by the OV test. To narrow down which tensor is off, I'll compute the full z-scored relationship graph among all channel features for each pool (rows, bias, kernel norm, |kernel sum|, |γ|, |β|). A permuted or replaced tensor should lose every edge at once.

```python
import numpy as np
rng=np.random.default_rng(1)
def zc(a,b,n=400):
    r=np.corrcoef(a,b)[0,1]; null=np.array([np.corrcoef(a,b[rng.permutation(len(b))])[0,1] for _ in range(n)]); return (r-null.mean())/null.std()
for p,i in zip('qkv',range(3)):
    print('==',p,'  z: rows-kern rows-bias kern-bias |ks|-bias  g-rows g-kern | be-?')
    for b in range(16):
        w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias'];D=w.shape[0]//3;nh=D//96
        rn=np.sqrt((w[i*D:(i+1)*D].reshape(nh,96,-1)**2).sum((0,2)))
        bn=np.sqrt((bb[i*D:(i+1)*D].reshape(nh,96)**2).sum(0))
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27); kn=np.linalg.norm(k,axis=1); ks=np.abs(k.sum(1))
        g=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.weight']); be=np.abs(W[f'blocks.{b}.attn.pool_{p}.norm_act.0.bias'])
        print(f"{b:2d}  {zc(rn,kn):+5.1f} {zc(rn,bn):+5.1f} {zc(kn,bn):+5.1f} {zc(ks,bn):+5.1f}   {zc(g,rn):+5.1f} {zc(g,kn):+5.1f} | be-g {zc(be,g):+5.1f} be-bn {zc(be,bn):+5.1f} be-ks {zc(be,ks):+5.1f}")
```

<details><summary>Sandbox output of code run 89 (4,008 characters)</summary>

```
== q   z: rows-kern rows-bias kern-bias |ks|-bias  g-rows g-kern | be-?
 0   +7.2  -2.4  -0.3  +4.5    -2.9  -5.4 | be-g  -3.7 be-bn  +2.1 be-ks  +1.4
 1   +3.8  -0.5  +2.3  +0.3    -1.1  -3.2 | be-g  -2.8 be-bn  +0.5 be-ks  +3.3
 2   +4.7  -0.4  +2.7  +2.3    -0.2  -2.4 | be-g  -3.7 be-bn  +3.4 be-ks  +5.4
 3   +3.4  +3.2  +1.0  +3.7    -4.3  -2.7 | be-g  +0.0 be-bn  +2.5 be-ks  +4.1
 4   +4.7  -3.3  -0.5  +4.0    -2.0  -1.4 | be-g  -3.8 be-bn  +2.4 be-ks  +3.2
 5   +7.2  -1.1  -0.4  +5.8    -1.7  -0.5 | be-g  -3.1 be-bn  +2.4 be-ks  +2.5
 6   +1.3  -0.8  +4.3  +6.4    -0.8  -0.7 | be-g  -2.6 be-bn  +0.3 be-ks  +1.2
 7   +6.6  -1.4  +2.7  +7.7    +0.9  -0.8 | be-g  -1.6 be-bn  +3.5 be-ks  +3.0
 8   +5.7  +0.0  +3.5  +5.1    +1.9  -0.4 | be-g  -3.3 be-bn  +1.4 be-ks  +1.2
 9   +2.2  -1.5  +3.4  +6.5    -0.2  -2.4 | be-g  -1.9 be-bn  +3.9 be-ks  +4.0
10   +1.2  -0.1  +5.9  +7.8    +0.8  -3.3 | be-g  -0.9 be-bn  +2.1 be-ks  +2.9
11   +2.3  +3.3  +6.1  +8.8    +1.5  -3.7 | be-g  -3.0 be-bn  +3.1 be-ks  +2.9
12   +3.8  -1.0  +6.3  +8.2    +0.5  -1.9 | be-g  -0.4 be-bn  +2.4 be-ks  +3.3
13   +2.9  +1.6  +4.8  +4.1    -3.6  -4.7 | be-g  -0.4 be-bn  +5.3 be-ks  +5.4
14   -4.1  +4.3  +0.1  +0.5    -0.8  -5.5 | be-g  -3.5 be-bn  +2.6 be-ks  +4.9
15   -1.2  +3.8  -0.4  +1.2    -3.2  +0.4 | be-g  -6.3 be-bn  +2.7 be-ks  -0.1
== k   z: rows-kern rows-bias kern-bias |ks|-bias  g-rows g-kern | be-?
 0   +4.3  -1.4  -1.7  +1.3    -1.8  +1.5 | be-g  +4.1 be-bn  +4.4 be-ks  +3.3
 1   +6.2  -0.2  +1.5  +3.0    -0.4  +0.4 | be-g  -4.4 be-bn  +1.8 be-ks  +0.6
 2   +0.1  +3.3  -1.3  +0.6    +2.2  -0.8 | be-g  +2.9 be-bn  +4.3 be-ks  -0.1
 3   +5.1  -0.1  +2.8  +4.1    -1.7  -1.2 | be-g  +0.7 be-bn  +4.1 be-ks  +0.4
 4   +0.9  +2.9  +1.3  +3.3    +3.5  +1.1 | be-g  +3.7 be-bn  +4.0 be-ks  +0.8
 5   +6.2  +1.8  +1.7  +0.5    +3.7  +2.5 | be-g  +4.1 be-bn  +4.6 be-ks  -0.8
 6   +6.4  +0.6  -0.4  -0.9    +1.4  +1.9 | be-g  +3.2 be-bn  +5.9 be-ks  +1.5
 7   +5.7  +2.5  -0.0  -1.9    +0.9  +1.1 | be-g  +2.7 be-bn  +3.2 be-ks  -0.2
 8   +5.0  +4.2  +1.4  +0.3    +1.1  +3.6 | be-g  +4.0 be-bn  +1.3 be-ks  +2.2
 9   +6.3  +4.7  +2.6  +0.2    +4.1  +4.5 | be-g  +3.3 be-bn  +2.7 be-ks  +1.0
10   +5.8  +1.2  -0.0  -2.4    +3.0  +4.1 | be-g  +2.3 be-bn  -0.3 be-ks  -1.0
11   +6.3  +2.6  +2.7  -2.4    +4.1  +5.1 | be-g  +1.7 be-bn  +0.6 be-ks  -1.2
12   +8.6  +2.4  +1.3  -1.1    +0.0  -0.1 | be-g  -0.1 be-bn  +3.3 be-ks  -0.7
13   +8.1  +3.9  +1.8  +2.3    -2.2  -2.0 | be-g  -0.5 be-bn  +1.5 be-ks  -0.9
14   +7.5  +2.6  +1.8  +1.0    -1.5  +0.1 | be-g  +0.1 be-bn  +1.7 be-ks  -1.1
15   +3.4  +4.7  +2.3  +2.4    -6.4  -1.8 | be-g  -1.0 be-bn  -0.1 be-ks  -0.9
== v   z: rows-kern rows-bias kern-bias |ks|-bias  g-rows g-kern | be-?
 0   +7.2  +1.0  +3.3  +5.7    -5.5  -5.0 | be-g  -0.5 be-bn  +5.0 be-ks  +3.0
 1   +8.0  +3.0  +1.6  +2.1    -5.3  -4.0 | be-g  +0.0 be-bn  +0.6 be-ks  +3.6
 2   +2.6  +0.6  +2.7  +3.9    +0.1  -0.3 | be-g  +2.5 be-bn  +5.1 be-ks  +1.0
 3   +7.3  +5.1  +5.1  +6.0    -5.8  -6.9 | be-g  +0.9 be-bn  +2.8 be-ks  +1.9
 4   +3.8  +1.6  +6.0  +4.8    -5.2  -3.4 | be-g  +1.7 be-bn  +2.4 be-ks  +0.9
 5   +2.9  +1.1  +7.7  +7.9    -3.7  -4.7 | be-g  +2.8 be-bn  +2.2 be-ks  +0.8
 6   +1.9  +4.6  +7.1  +7.3    -4.3  -4.5 | be-g  +2.6 be-bn  +0.1 be-ks  +0.1
 7   -0.1  +0.6  +7.2  +7.7    -3.3  -5.0 | be-g  +3.1 be-bn  +1.5 be-ks  +0.9
 8   +5.2  +0.5  +7.9  +5.9    -4.9  -5.9 | be-g  +1.4 be-bn  +0.3 be-ks  +1.0
 9   +4.6  +2.1  +8.8  +8.2    -2.3  -5.4 | be-g  -1.7 be-bn  +6.5 be-ks  +5.1
10   +6.6  +2.1  +7.9  +9.3    -1.0  -5.0 | be-g  -1.4 be-bn  +6.3 be-ks  +5.7
11   +8.8  +5.8  +8.2  +7.8    -5.0  -5.9 | be-g  +0.8 be-bn  +2.7 be-ks  +2.0
12   +7.9  +4.4  +7.9  +8.3    -1.7  -4.3 | be-g  -3.6 be-bn  +7.5 be-ks +12.2
13   +8.9  +4.2  +8.4  +9.9    -3.7  -4.5 | be-g  -3.2 be-bn  +7.4 be-ks  +7.9
14   +8.4  +5.3  +7.4  +7.8    -9.3  -7.4 | be-g  +0.2 be-bn  -0.5 be-ks  -0.6
15   +9.3  +5.1  +3.4  +6.8    -7.1  -7.9 | be-g  +4.2 be-bn  -0.6 be-ks  -2.5
```

</details>

### Turn 90 · model

The full relationship graph points at a different tensor in block 2: its `pool_k` kernel. Elsewhere, k-kernel norms track the k-row norms strongly (z +3.4 to +8.6, with block 4 the one weak case at +0.9). Block 2 sits at z = +0.1, and its kernel also fails to couple with the k-bias (−1.3) and γ_k (−0.8). Meanwhile block 2's k rows, k bias, γ_k and β_k remain mutually coupled. That's the signature of a single tensor whose channels no longer correspond, and it is also the least-structured kernel I flagged earlier. A plausible mechanism is a swap with another same-shape kernel. I'll score every pool kernel in the model against block 2's q/k/v rows and biases, and score block 2's k kernel against every block's k rows.

```python
import numpy as np
rng=np.random.default_rng(2)
def zc(a,b,n=300):
    r=np.corrcoef(a,b)[0,1]; null=np.array([np.corrcoef(a,b[rng.permutation(len(b))])[0,1] for _ in range(n)]); return (r-null.mean())/null.std()
def rows(b,i):
    w=W[f'blocks.{b}.attn.qkv.weight'];bb=W[f'blocks.{b}.attn.qkv.bias'];D=w.shape[0]//3;nh=D//96
    return np.sqrt((w[i*D:(i+1)*D].reshape(nh,96,-1)**2).sum((0,2))), np.sqrt((bb[i*D:(i+1)*D].reshape(nh,96)**2).sum(0))
rk,bk=rows(2,1)
print('candidates for block2 k: z(kernel norm of X vs block2 k rows), z(|ks| vs k bias)')
res=[]
for b in range(16):
    for p in 'qkv':
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27)
        res.append((zc(rk,np.linalg.norm(k,axis=1))+zc(bk,np.abs(k.sum(1))),b,p))
for r in sorted(res,reverse=True)[:8]: print('%.1f'%r[0],r[1],r[2])
# reverse: block2 k kernel vs all blocks' k rows
k2=W['blocks.2.attn.pool_k.pool.weight'].reshape(96,27);kn2=np.linalg.norm(k2,axis=1)
print('block2 k kernel vs rows of others:',[ (b,round(zc(rows(b,1)[0],kn2),1)) for b in range(16)])
```

<details><summary>Sandbox output of code run 90 (551 characters)</summary>

```
candidates for block2 k: z(kernel norm of X vs block2 k rows), z(|ks| vs k bias)
7.5 2 q
3.7 13 k
3.2 9 k
2.6 1 q
2.5 15 q
2.5 1 v
2.2 15 v
2.0 5 v
block2 k kernel vs rows of others: [(0, np.float64(-0.0)), (1, np.float64(-0.1)), (2, np.float64(0.1)), (3, np.float64(0.9)), (4, np.float64(-1.0)), (5, np.float64(-1.1)), (6, np.float64(1.4)), (7, np.float64(1.5)), (8, np.float64(0.7)), (9, np.float64(-0.4)), (10, np.float64(-0.3)), (11, np.float64(0.9)), (12, np.float64(-0.7)), (13, np.float64(-0.1)), (14, np.float64(0.6)), (15, np.float64(-0.4))]
```

</details>

### Turn 91 · model

Block 2's γ_v isn't misplaced: it couples with its own β_v (z +2.5) and with the q- and k-gains as in other blocks, so it's simply non-compensating. Block 2's `pool_k` kernel, however, matches no block's k rows anywhere (all |z| ≤ 1.5). The best match for block 2's k rows is its own q kernel, likely because q- and k-row profiles are similar there. The kernel's spatial and temporal footprint still looks like block 1's, which points to a per-channel scramble rather than a reshaped or flipped tensor. To test this with richer per-channel evidence, I'll use kernel shape similarity between paired channels. q channel c meets k channel c in the score, and v channel c meets q channel c in the residual-pooling add. So the per-channel kernel shapes should resemble each other more than shuffled pairs would.

```python
import numpy as np
rng=np.random.default_rng(3)
def kern(b,p): return W[f'blocks.{b}.attn.pool_{p}.pool.weight'].reshape(96,27)
def shape_sim(A,B):
    a=A/np.linalg.norm(A,axis=1,keepdims=True); b=B/np.linalg.norm(B,axis=1,keepdims=True)
    d=np.abs((a*b).sum(1)).mean()
    null=np.array([np.abs((a*b[rng.permutation(96)]).sum(1)).mean() for _ in range(300)])
    return (d-null.mean())/null.std(), d
for b in range(16):
    s=[]
    for p1,p2 in [('q','k'),('q','v'),('k','v')]:
        z,d=shape_sim(kern(b,p1),kern(b,p2)); s.append(f"{p1}{p2}: z{z:+5.1f} ({d:.2f})")
    print(b,' '.join(s))
```

<details><summary>Sandbox output of code run 91 (902 characters)</summary>

```
0 qk: z +2.3 (0.12) qv: z +0.6 (0.10) kv: z +5.5 (0.47)
1 qk: z+11.2 (0.43) qv: z +9.1 (0.45) kv: z +9.4 (0.45)
2 qk: z +5.2 (0.29) qv: z +7.1 (0.34) kv: z +5.3 (0.49)
3 qk: z +8.7 (0.47) qv: z +6.8 (0.48) kv: z +5.7 (0.48)
4 qk: z+11.3 (0.51) qv: z +8.6 (0.49) kv: z +6.9 (0.59)
5 qk: z +3.9 (0.22) qv: z +3.5 (0.23) kv: z +2.1 (0.48)
6 qk: z +9.1 (0.39) qv: z +4.8 (0.39) kv: z +2.2 (0.47)
7 qk: z +4.4 (0.30) qv: z +3.4 (0.31) kv: z +4.0 (0.55)
8 qk: z +8.4 (0.39) qv: z +2.9 (0.36) kv: z +2.8 (0.51)
9 qk: z +3.1 (0.27) qv: z +3.0 (0.31) kv: z +1.4 (0.51)
10 qk: z +2.4 (0.27) qv: z +3.3 (0.34) kv: z +0.9 (0.44)
11 qk: z +0.6 (0.24) qv: z +2.2 (0.30) kv: z -0.7 (0.45)
12 qk: z +0.9 (0.25) qv: z +0.5 (0.28) kv: z -1.1 (0.45)
13 qk: z +2.6 (0.30) qv: z -0.6 (0.26) kv: z +0.8 (0.50)
14 qk: z +0.5 (0.27) qv: z -1.0 (0.19) kv: z +1.8 (0.44)
15 qk: z -0.5 (0.15) qv: z +1.0 (0.16) kv: z +0.9 (0.44)
```

</details>

### Turn 92 · model

Block 2 is consistent after all. Its k kernel matches its own q and v kernels channel by channel (z ≈ +5), and the q/k rows pair up, so all channels are aligned and the weak k-rows–kernel link is just natural.

This per-channel kernel-shape test can catch something the norm-based tests could not. A spatial or temporal flip or transposition applied to only one pool kernel keeps every channel norm unchanged, but it breaks shape agreement with that block's other two kernels. For every block and kernel pair, I'll try all 48 cube symmetries (axis flips × axis permutations) on one kernel and report which transform best matches the other. Untouched kernels should prefer the identity.

```python
import numpy as np, itertools
def kern(b,p): return W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]  # 96,3,3,3
ops=[]
for perm in itertools.permutations([0,1,2]):
    for fl in itertools.product([False,True],repeat=3):
        ops.append((perm,fl))
def apply(K,op):
    perm,fl=op
    X=np.transpose(K,(0,)+tuple(p+1 for p in perm))
    for ax,f in enumerate(fl):
        if f: X=np.flip(X,axis=ax+1)
    return X
def sim(A,B):
    a=A.reshape(96,-1);b=B.reshape(96,-1)
    a=a/np.linalg.norm(a,axis=1,keepdims=True);b=b/np.linalg.norm(b,axis=1,keepdims=True)
    return (a*b).sum(1).mean()   # signed mean cos
for b in range(15):
    out=[]
    for p1,p2 in [('q','k'),('q','v'),('k','v')]:
        A=kern(b,p1);B=kern(b,p2)
        sims=[sim(apply(A,op),B) for op in ops]
        i=int(np.argmax(sims)); idv=sims[0]
        out.append(f"{p1}{p2}: id {idv:+.3f} best {sims[i]:+.3f} op{ops[i]}" if i!=0 else f"{p1}{p2}: id {idv:+.3f} (best)")
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 92 (2,818 characters)</summary>

```
0 qk: id +0.028 best +0.061 op((0, 1, 2), (False, True, False)) | qv: id +0.017 best +0.043 op((0, 1, 2), (False, True, True)) | kv: id +0.080 (best)
1 qk: id +0.037 best +0.049 op((0, 2, 1), (False, True, True)) | qv: id -0.001 best +0.000 op((1, 0, 2), (True, False, False)) | kv: id -0.021 best +0.011 op((2, 0, 1), (True, True, True))
2 qk: id +0.079 best +0.099 op((0, 2, 1), (False, False, True)) | qv: id +0.007 best +0.049 op((0, 1, 2), (False, True, True)) | kv: id -0.011 best +0.002 op((0, 2, 1), (False, False, False))
3 qk: id -0.032 best +0.063 op((2, 1, 0), (False, True, True)) | qv: id +0.005 best +0.106 op((0, 1, 2), (True, True, False)) | kv: id -0.071 best +0.010 op((0, 2, 1), (True, True, False))
4 qk: id +0.002 best +0.036 op((0, 1, 2), (False, False, True)) | qv: id -0.025 best +0.054 op((0, 1, 2), (True, True, False)) | kv: id -0.020 best -0.016 op((0, 1, 2), (True, False, False))
5 qk: id +0.006 best +0.054 op((0, 2, 1), (True, False, True)) | qv: id +0.017 best +0.020 op((0, 2, 1), (False, True, False)) | kv: id -0.011 best +0.040 op((0, 2, 1), (True, True, False))
6 qk: id -0.025 best +0.063 op((0, 2, 1), (True, False, False)) | qv: id -0.004 best +0.075 op((2, 1, 0), (False, True, True)) | kv: id +0.027 best +0.059 op((1, 2, 0), (True, False, True))
7 qk: id +0.025 best +0.054 op((0, 1, 2), (False, True, False)) | qv: id -0.025 best +0.046 op((1, 2, 0), (False, True, True)) | kv: id +0.066 best +0.075 op((0, 1, 2), (True, False, True))
8 qk: id +0.003 best +0.013 op((2, 1, 0), (True, True, False)) | qv: id -0.024 best +0.033 op((1, 2, 0), (False, True, True)) | kv: id -0.047 best +0.038 op((1, 2, 0), (False, False, True))
9 qk: id -0.001 best +0.059 op((2, 1, 0), (False, True, True)) | qv: id +0.017 best +0.051 op((0, 1, 2), (True, False, True)) | kv: id -0.008 best +0.018 op((0, 1, 2), (True, True, False))
10 qk: id +0.018 best +0.030 op((0, 1, 2), (True, False, False)) | qv: id -0.025 best +0.041 op((0, 1, 2), (False, True, False)) | kv: id +0.024 best +0.058 op((0, 2, 1), (True, True, True))
11 qk: id -0.014 best +0.030 op((1, 2, 0), (False, True, True)) | qv: id -0.000 best +0.018 op((2, 1, 0), (False, False, False)) | kv: id -0.125 best -0.010 op((1, 2, 0), (True, True, False))
12 qk: id +0.027 best +0.040 op((2, 1, 0), (False, False, False)) | qv: id -0.010 best +0.026 op((1, 0, 2), (True, False, True)) | kv: id +0.008 best +0.066 op((2, 0, 1), (True, False, False))
13 qk: id -0.054 best +0.036 op((0, 2, 1), (True, False, False)) | qv: id -0.029 best +0.047 op((1, 0, 2), (False, True, True)) | kv: id +0.045 best +0.098 op((0, 1, 2), (True, False, False))
14 qk: id +0.038 best +0.067 op((0, 1, 2), (False, True, False)) | qv: id +0.016 best +0.059 op((2, 1, 0), (True, True, True)) | kv: id +0.066 best +0.083 op((2, 0, 1), (False, True, True))
```

</details>

### Turn 93 · model

Signed cosine is too weak because kernel signs are arbitrary per channel. I'll redo the 48-symmetry search with a sign-free descriptor: each channel's squared-weight energy map, with the block-average map subtracted so the shared footprint doesn't dominate. For every block and kernel pair, I'll print the identity score next to the best transform.

```python
import numpy as np, itertools
def kern(b,p): return W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
ops=[(perm,fl) for perm in itertools.permutations([0,1,2]) for fl in itertools.product([False,True],repeat=3)]
def apply(K,op):
    perm,fl=op
    X=np.transpose(K,(0,)+tuple(p+1 for p in perm))
    for ax,f in enumerate(fl):
        if f: X=np.flip(X,axis=ax+1)
    return X
def feat(K):
    E=(K**2).reshape(96,-1); E=E/E.sum(1,keepdims=True); return E-E.mean(0)
def sim(A,B):
    a=feat(A);b=feat(B); a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-12; b/=np.linalg.norm(b,axis=1,keepdims=True)+1e-12
    return (a*b).sum(1).mean()
for b in range(15):
    out=[]
    for p1,p2 in [('q','k'),('q','v'),('k','v')]:
        A=kern(b,p1);B=kern(b,p2)
        sims=np.array([sim(apply(A,op),B) for op in ops])
        i=int(np.argmax(sims))
        out.append(f"{p1}{p2}: id {sims[0]:+.3f} best {sims[i]:+.3f} {'ID' if i==0 else ops[i]}")
    print(b,' | '.join(out))
```

<details><summary>Sandbox output of code run 93 (2,343 characters)</summary>

```
0 qk: id +0.005 best +0.018 ((0, 2, 1), (True, True, False)) | qv: id +0.012 best +0.026 ((0, 2, 1), (False, False, True)) | kv: id +0.195 best +0.195 ID
1 qk: id +0.166 best +0.166 ID | qv: id +0.104 best +0.105 ((0, 2, 1), (False, False, False)) | kv: id +0.132 best +0.138 ((0, 2, 1), (False, False, False))
2 qk: id +0.021 best +0.075 ((0, 1, 2), (False, False, True)) | qv: id +0.056 best +0.056 ID | kv: id +0.183 best +0.183 ID
3 qk: id +0.055 best +0.077 ((0, 2, 1), (False, False, False)) | qv: id +0.190 best +0.193 ((0, 1, 2), (True, False, False)) | kv: id +0.193 best +0.193 ID
4 qk: id +0.465 best +0.466 ((0, 1, 2), (True, False, False)) | qv: id +0.437 best +0.443 ((0, 1, 2), (True, False, True)) | kv: id +0.354 best +0.372 ((0, 1, 2), (True, True, False))
5 qk: id +0.004 best +0.006 ((0, 1, 2), (True, False, False)) | qv: id +0.007 best +0.018 ((2, 1, 0), (False, False, False)) | kv: id +0.208 best +0.208 ID
6 qk: id +0.239 best +0.257 ((0, 1, 2), (True, False, True)) | qv: id +0.205 best +0.205 ID | kv: id +0.153 best +0.170 ((2, 1, 0), (False, False, True))
7 qk: id +0.109 best +0.122 ((0, 1, 2), (True, False, True)) | qv: id +0.110 best +0.117 ((2, 1, 0), (True, False, True)) | kv: id +0.174 best +0.174 ID
8 qk: id +0.199 best +0.199 ID | qv: id +0.145 best +0.162 ((0, 2, 1), (False, True, True)) | kv: id +0.155 best +0.155 ID
9 qk: id +0.043 best +0.070 ((0, 2, 1), (False, True, True)) | qv: id +0.054 best +0.119 ((0, 1, 2), (False, True, True)) | kv: id +0.103 best +0.103 ID
10 qk: id +0.072 best +0.082 ((0, 1, 2), (False, False, True)) | qv: id +0.073 best +0.073 ID | kv: id +0.013 best +0.075 ((2, 0, 1), (True, True, True))
11 qk: id +0.048 best +0.107 ((0, 2, 1), (True, True, True)) | qv: id +0.073 best +0.100 ((0, 2, 1), (True, False, True)) | kv: id +0.048 best +0.048 ID
12 qk: id +0.014 best +0.063 ((2, 1, 0), (True, True, False)) | qv: id -0.034 best +0.066 ((0, 1, 2), (True, True, True)) | kv: id -0.116 best +0.063 ((1, 2, 0), (False, False, True))
13 qk: id +0.077 best +0.101 ((2, 0, 1), (True, False, False)) | qv: id -0.005 best +0.050 ((2, 0, 1), (True, False, False)) | kv: id +0.047 best +0.047 ID
14 qk: id +0.089 best +0.114 ((2, 0, 1), (True, True, True)) | qv: id +0.039 best +0.066 ((0, 2, 1), (True, False, True)) | kv: id +0.120 best +0.135 ((2, 1, 0), (True, True, True))
```

</details>

### Turn 94 · model

Block 12 stands out. Its k and v kernels' per-channel energy shapes are clearly anti-correlated (−0.116), whereas every other block's k/v identity score is non-negative (+0.013 to +0.35), and no symmetry transform repairs it convincingly. Both kernels still track their own rows (z +8.6 and +7.9), so channels aren't scrambled. Before reading anything into the sign, I'll attach significance: a permutation-null z-score for the identity k/v, q/k and q/v energy-shape similarity in every block.

```python
import numpy as np
rng=np.random.default_rng(5)
def kern(b,p): return W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]
def feat(K):
    E=(K**2).reshape(96,-1); E=E/E.sum(1,keepdims=True); E=E-E.mean(0); return E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-12)
for b in range(16):
    s=[]
    for p1,p2 in [('q','k'),('q','v'),('k','v')]:
        a=feat(kern(b,p1));c=feat(kern(b,p2))
        d=(a*c).sum(1).mean(); null=np.array([(a*c[rng.permutation(96)]).sum(1).mean() for _ in range(1000)])
        s.append(f"{p1}{p2} {d:+.3f} z{(d-null.mean())/null.std():+5.1f}")
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 94 (918 characters)</summary>

```
0 qk +0.005 z +0.5 | qv +0.012 z +1.4 | kv +0.195 z +4.6
1 qk +0.166 z +6.3 | qv +0.104 z +3.5 | kv +0.132 z +4.3
2 qk +0.021 z +1.0 | qv +0.056 z +2.3 | kv +0.183 z +5.1
3 qk +0.055 z +1.7 | qv +0.190 z +5.6 | kv +0.193 z +3.8
4 qk +0.465 z +7.8 | qv +0.437 z +7.3 | kv +0.354 z +6.1
5 qk +0.004 z +0.3 | qv +0.007 z +0.4 | kv +0.208 z +3.4
6 qk +0.239 z +6.0 | qv +0.205 z +4.3 | kv +0.153 z +3.2
7 qk +0.109 z +3.6 | qv +0.110 z +3.0 | kv +0.174 z +3.1
8 qk +0.199 z +5.8 | qv +0.145 z +3.1 | kv +0.155 z +3.4
9 qk +0.043 z +1.5 | qv +0.054 z +1.6 | kv +0.103 z +1.9
10 qk +0.072 z +2.4 | qv +0.073 z +2.0 | kv +0.013 z +0.3
11 qk +0.048 z +1.7 | qv +0.073 z +2.2 | kv +0.048 z +1.0
12 qk +0.014 z +0.6 | qv -0.034 z -1.2 | kv -0.116 z -2.5
13 qk +0.077 z +2.9 | qv -0.005 z -0.2 | kv +0.047 z +1.0
14 qk +0.089 z +2.9 | qv +0.039 z +1.3 | kv +0.120 z +1.9
15 qk +0.033 z +1.6 | qv +0.020 z +1.1 | kv +0.024 z +0.6
```

</details>

### Turn 95 · model

Block 12's k/v anti-similarity is only modest (z −2.5), and blocks 9–15 are generally weak on this test, so it isn't decisive alone. Block 12 has now come up repeatedly, though, most strongly as the outlier in `rel_pos_t` row ordering (reorder gain 2.0, next largest 1.19). A natural temporal table should trace a fairly smooth path through its own principal-component space as the offset d runs from −7 to +7. I'll print each row's coordinates on the first three PCs for blocks 11, 12 and 13.

```python
import numpy as np
np.set_printoptions(linewidth=220,precision=2,suppress=True)
for b in [10,11,12,13]:
    T=W[f'blocks.{b}.attn.rel_pos_t'];T=T-T.mean(0)
    u,s,vt=np.linalg.svd(T,full_matrices=False)
    print(b,'sv',s[:4].round(2))
    print('  pc1',(u[:,0]*s[0]).round(2)); print('  pc2',(u[:,1]*s[1]).round(2)); print('  pc3',(u[:,2]*s[2]).round(2))
```

<details><summary>Sandbox output of code run 95 (1,288 characters)</summary>

```
10 sv [1.99 1.69 0.95 0.93]
  pc1 [-0.18 -0.43 -0.36 -0.32 -0.18 -0.06  0.52  1.44  0.71  0.29 -0.09 -0.25 -0.47 -0.44 -0.2 ]
  pc2 [ 0.3   0.35  0.44  0.45  0.47  0.47  0.63  0.01 -0.32 -0.52 -0.45 -0.44 -0.45 -0.5  -0.45]
  pc3 [ 0.52  0.2   0.07 -0.11 -0.17 -0.2  -0.27  0.24 -0.08 -0.19 -0.25 -0.07 -0.13 -0.06  0.49]
11 sv [1.9  1.14 1.03 0.78]
  pc1 [-0.13 -0.42 -0.21 -0.14 -0.03  0.23  0.66  1.47  0.34 -0.18 -0.37 -0.26 -0.41 -0.45 -0.11]
  pc2 [ 0.11  0.1  -0.05  0.07 -0.1  -0.35 -0.47  0.06  0.71  0.4   0.25 -0.09 -0.24 -0.33 -0.06]
  pc3 [ 0.28  0.05  0.26 -0.07 -0.36 -0.38 -0.38  0.48 -0.28 -0.26  0.07  0.23  0.05  0.25  0.07]
12 sv [1.8  1.44 1.03 0.92]
  pc1 [-0.45  0.3   0.26  0.33  0.27  0.29  0.29 -1.18 -0.15 -0.01  0.19  0.13  0.15  0.47 -0.91]
  pc2 [ 0.86  0.35  0.35  0.18  0.22 -0.41 -0.56 -0.36 -0.4  -0.36 -0.2  -0.05  0.25  0.01  0.14]
  pc3 [ 0.07  0.03 -0.15  0.14  0.44  0.26  0.47 -0.2  -0.15 -0.24 -0.19 -0.14 -0.34 -0.35  0.33]
13 sv [1.76 1.3  1.   0.96]
  pc1 [-0.02 -0.41 -0.23 -0.25 -0.13  0.3   0.64  1.18  0.5   0.13 -0.24 -0.37 -0.52 -0.34 -0.22]
  pc2 [ 0.42  0.12 -0.21 -0.09 -0.09 -0.22 -0.45  0.63 -0.37 -0.41 -0.14 -0.06  0.02  0.18  0.67]
  pc3 [-0.07 -0.07  0.14  0.38  0.23  0.28  0.45 -0.12 -0.46 -0.37 -0.19 -0.06 -0.22 -0.11  0.2 ]
```

</details>

### Turn 96 · model

These PCA paths make the block 12 problem concrete. In blocks 10, 11 and 13, the first PC is a smooth locality bump: centre row 7 is strongest (1.18–1.47) and rows 6 and 8 share it at about half strength, decaying outward. In block 12 the centre (−1.18) instead pairs with the edge rows 14 (−0.91) and 0 (−0.45), while rows 6 and 8 don't share it at all. That looks like rows were reordered by a structured index map rather than at random.

I'll test the natural family of structured reorderings, affine index maps new[i] = old[(a·i + c) mod 15] for every a coprime to 15 and every shift c. For each, I'll measure the adjacency smoothness after undoing it. A real hit should restore block 12 to the smoothness level of its neighbours (about 3.4–6.4), while control blocks should prefer the identity.

```python
import numpy as np
from math import gcd
def smooth(T):
    T=T-T.mean(0);n=T/np.linalg.norm(T,axis=1,keepdims=True); return float(sum(n[i]@n[i+1] for i in range(len(n)-1)))
for b in [9,10,11,12,13,14]:
    T=W[f'blocks.{b}.attn.rel_pos_t']
    res=[]
    for a in range(1,15):
        if gcd(a,15)!=1: continue
        for c in range(15):
            idx=[(a*i+c)%15 for i in range(15)]   # current[i] = orig[idx[i]]  => orig[idx[i]] = current[i]
            orig=np.zeros_like(T); orig[idx]=T
            res.append((smooth(orig),a,c))
    res.sort(reverse=True)
    print(b,'identity %.2f'%smooth(T),'top',[(round(r[0],2),r[1],r[2]) for r in res[:4]])
```

<details><summary>Sandbox output of code run 96 (489 characters)</summary>

```
9 identity 8.86 top [(8.96, 1, 14), (8.96, 14, 0), (8.93, 14, 13), (8.93, 1, 1)]
10 identity 6.44 top [(6.44, 1, 0), (6.44, 14, 14), (6.02, 1, 9), (6.02, 14, 5)]
11 identity 3.84 top [(3.99, 14, 3), (3.99, 1, 11), (3.98, 14, 0), (3.98, 1, 14)]
12 identity 1.75 top [(2.59, 14, 13), (2.59, 1, 1), (2.19, 14, 6), (2.19, 1, 8)]
13 identity 3.40 top [(3.78, 1, 14), (3.78, 14, 0), (3.62, 1, 10), (3.62, 14, 4)]
14 identity 3.64 top [(4.11, 14, 1), (4.11, 1, 13), (4.06, 14, 0), (4.06, 1, 14)]
```

</details>

### Turn 97 · model

No affine reordering explains block 12; the best only reaches 2.59. Natural tables sit within about 0.5 of their optimal ordering, though, and block 12 is 2.0 below its optimum. Rows 0, 7 and 14 also keep the largest norms, as in other blocks, which argues against a full random shuffle. A few swapped rows would fit. The single best swap found earlier for block 12 was rows 6↔14 (gain 0.78), which would put the centre-like row 14 next to the centre. I'll apply greedy best swaps to block 12, and to blocks 10, 11, 13 and 14 as controls, and track the gains step by step.

```python
import numpy as np
def S_of(T):
    T=T-T.mean(0);n=T/np.linalg.norm(T,axis=1,keepdims=True); return n@n.T
def adj(S,p): return sum(S[p[i],p[i+1]] for i in range(len(p)-1))
for b in [10,11,12,13,14]:
    S=S_of(W[f'blocks.{b}.attn.rel_pos_t']); p=list(range(15)); hist=[]
    for step in range(4):
        base=adj(S,p); best=(0,None)
        for i in range(15):
            for j in range(i+1,15):
                q=p.copy(); q[i],q[j]=q[j],q[i]; g=adj(S,q)-base
                if g>best[0]: best=(g,(i,j))
        if best[1] is None: break
        i,j=best[1]; p[i],p[j]=p[j],p[i]; hist.append((round(best[0],2),best[1]))
    print(b,'gains',hist,'final order',p)
```

<details><summary>Sandbox output of code run 97 (686 characters)</summary>

```
10 gains [] final order [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
11 gains [(np.float32(0.13), (1, 14)), (np.float32(0.13), (0, 1)), (np.float32(0.08), (11, 14)), (np.float32(0.02), (12, 14))] final order [14, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 11, 13, 12]
12 gains [(np.float32(0.78), (6, 14)), (np.float32(0.38), (0, 5)), (np.float32(0.09), (0, 13)), (np.float32(0.28), (0, 12))] final order [12, 1, 2, 3, 4, 0, 14, 7, 8, 9, 10, 11, 13, 5, 6]
13 gains [(np.float32(0.13), (0, 13)), (np.float32(0.1), (13, 14))] final order [13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 0]
14 gains [(np.float32(0.72), (1, 14))] final order [0, 14, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1]
```

</details>

### Turn 98 · model

Edge rows of `rel_pos_t` are weakly trained (each is used by only one query–key time pair). Block 14 also gains 0.72 from a single edge-row swap, so block 12's 0.78 swap gain is not distinctive. I can't support a row-permutation diagnosis there.

Stepping back, the residual-stream LayerNorms provided the most reliable fingerprints. I've only checked them thoroughly in stage 3. I'll print every pairwise correlation among the LayerNorm weights and biases within stage 1 (96-d), stage 2 (192-d) and stage 4 (768-d) to cover the remaining blocks.

```python
import numpy as np
c=lambda a,b_: np.corrcoef(a,b_)[0,1]
groups={96:[],192:[],768:[]}
for k,v in W.items():
    if v.ndim==1 and v.shape[0] in groups and ('norm' in k and 'norm_act' not in k): groups[v.shape[0]].append(k)
for d,ks in groups.items():
    print('dim',d)
    for t in ['weight','bias']:
        kk=[k for k in ks if k.endswith(t)]
        for i in range(len(kk)):
            print('  ',kk[i],' '.join(f"{c(W[kk[i]],W[kk[j]]):+.2f}" for j in range(len(kk))))
```

<details><summary>Sandbox output of code run 98 (1,029 characters)</summary>

```
dim 96
   blocks.0.norm1.weight +1.00 +0.53 +0.82
   blocks.0.norm2.weight +0.53 +1.00 +0.69
   blocks.1.norm1.weight +0.82 +0.69 +1.00
   blocks.0.norm1.bias +1.00 +0.71 +0.56
   blocks.0.norm2.bias +0.71 +1.00 +0.71
   blocks.1.norm1.bias +0.56 +0.71 +1.00
dim 192
   blocks.1.norm2.weight +1.00 +0.53 +0.40 -0.21
   blocks.2.norm1.weight +0.53 +1.00 +0.75 +0.28
   blocks.2.norm2.weight +0.40 +0.75 +1.00 +0.23
   blocks.3.norm1.weight -0.21 +0.28 +0.23 +1.00
   blocks.1.norm2.bias +1.00 +0.85 +0.72 +0.67
   blocks.2.norm1.bias +0.85 +1.00 +0.84 +0.81
   blocks.2.norm2.bias +0.72 +0.84 +1.00 +0.91
   blocks.3.norm1.bias +0.67 +0.81 +0.91 +1.00
dim 768
   blocks.14.norm2.weight +1.00 +0.39 +0.90 +0.54
   blocks.15.norm1.weight +0.39 +1.00 +0.36 +0.45
   blocks.15.norm2.weight +0.90 +0.36 +1.00 +0.55
   norm.weight +0.54 +0.45 +0.55 +1.00
   blocks.14.norm2.bias +1.00 +0.26 +0.64 +0.14
   blocks.15.norm1.bias +0.26 +1.00 +0.41 +0.67
   blocks.15.norm2.bias +0.64 +0.41 +1.00 +0.19
   norm.bias +0.14 +0.67 +0.19 +1.00
```

</details>

### Turn 99 · model

The remaining LayerNorm correlations are all in line with the stage-3 patterns: `blocks.3.norm1.weight` resembles the weak norm2(b)→norm1(b+1) weight links seen in stage 3, and `blocks.15.norm1` is normal. One input-side check is left. Echo clips are mostly grayscale replicated into RGB, so the conv_proj filters mainly act through the sum over colour channels. Corrupting one colour channel would therefore change the effective filters. I'll compare the per-colour slices: their scales, mutual correlations, the spatial smoothness of each channel and of the channel differences, and how much the differences project onto the common (summed) filter.

```python
import numpy as np
w=W['conv_proj.weight']  # 96,3,3,7,7
for i in range(3): print('ch',i,'std %.4f'%w[:,i].std(),'mean %.4f'%w[:,i].mean())
S=w.sum(1)
def sm(x):
    return np.corrcoef(x[...,:-1].ravel(),x[...,1:].ravel())[0,1]
for i in range(3):
    for j in range(i+1,3):
        d=w[:,i]-w[:,j]
        print(i,j,'diff std %.4f smooth %.3f corr(diff,sum) %.3f'%(d.std(),sm(d),np.corrcoef(d.ravel(),S.ravel())[0,1]))
print('smooth per ch',[round(sm(w[:,i]),3) for i in range(3)],'sum',round(sm(S),3))
# per filter: correlation between channels
cc=np.array([[np.corrcoef(w[f,i].ravel(),w[f,j].ravel())[0,1] for (i,j) in [(0,1),(0,2),(1,2)]] for f in range(96)])
print('per-filter channel corr mean',cc.mean(0).round(3),' min',cc.min(0).round(3))
```

<details><summary>Sandbox output of code run 99 (408 characters)</summary>

```
ch 0 std 0.0524 mean 0.0032
ch 1 std 0.0592 mean -0.0043
ch 2 std 0.0512 mean 0.0033
0 1 diff std 0.0533 smooth 0.868 corr(diff,sum) -0.219
0 2 diff std 0.0548 smooth 0.867 corr(diff,sum) -0.024
1 2 diff std 0.0460 smooth 0.860 corr(diff,sum) 0.226
smooth per ch [np.float64(0.549), np.float64(0.541), np.float64(0.549)] sum 0.414
per-filter channel corr mean [0.598 0.473 0.722]  min [-0.878 -0.558 -0.941]
```

</details>

### Turn 100 · model

The colour-channel differences are spatially smooth (0.87), which is learned colour-opponent structure from RGB pretraining, not damage. Back to `rel_pos_t`: block 6 was the only block whose temporal table had a negative channel-Gram agreement with its own h/w tables. That test only compares tables with each other. The q channels that the tables dot into offer independent references: the q weight rows aggregated over heads, and the q pool kernels. For every block I'll correlate the off-diagonal channel Gram of each `rel_pos` table with these two q-side Grams.

```python
import numpy as np
def gramrows(X):
    X=X-X.mean(1,keepdims=True); G=X@X.T; d=np.sqrt(np.diag(G))+1e-12; return G/np.outer(d,d)
def offc(A,B):
    m=~np.eye(96,dtype=bool); return np.corrcoef(A[m],B[m])[0,1]
for b in range(15):
    w=W[f'blocks.{b}.attn.qkv.weight'];D=w.shape[0]//3;nh=D//96
    Q=w[:D].reshape(nh,96,-1).transpose(1,0,2).reshape(96,-1)   # channel c: concat over heads
    Gq=gramrows(Q)
    Gk=gramrows(W[f'blocks.{b}.attn.pool_q.pool.weight'].reshape(96,27))
    s=[]
    for n in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{n}'].T  # 96 x L
        Gr=gramrows(R)
        s.append(f"{n}: ~Wq {offc(Gr,Gq):+.3f} ~kern {offc(Gr,Gk):+.3f}")
    print(b,' | '.join(s))
```

<details><summary>Sandbox output of code run 100 (1,310 characters)</summary>

```
0 h: ~Wq -0.009 ~kern -0.013 | w: ~Wq +0.001 ~kern +0.018 | t: ~Wq +0.021 ~kern -0.016
1 h: ~Wq +0.001 ~kern +0.007 | w: ~Wq +0.013 ~kern -0.001 | t: ~Wq +0.014 ~kern +0.020
2 h: ~Wq -0.005 ~kern -0.007 | w: ~Wq -0.008 ~kern -0.022 | t: ~Wq +0.007 ~kern +0.016
3 h: ~Wq +0.002 ~kern -0.010 | w: ~Wq +0.001 ~kern -0.005 | t: ~Wq +0.001 ~kern -0.002
4 h: ~Wq +0.000 ~kern -0.003 | w: ~Wq -0.025 ~kern +0.002 | t: ~Wq -0.015 ~kern -0.006
5 h: ~Wq +0.017 ~kern +0.093 | w: ~Wq +0.025 ~kern +0.008 | t: ~Wq -0.023 ~kern +0.037
6 h: ~Wq +0.009 ~kern +0.025 | w: ~Wq +0.015 ~kern -0.017 | t: ~Wq +0.017 ~kern +0.011
7 h: ~Wq +0.002 ~kern -0.010 | w: ~Wq -0.006 ~kern +0.001 | t: ~Wq +0.031 ~kern -0.007
8 h: ~Wq -0.023 ~kern +0.011 | w: ~Wq -0.017 ~kern +0.003 | t: ~Wq -0.020 ~kern +0.013
9 h: ~Wq -0.002 ~kern +0.013 | w: ~Wq -0.006 ~kern -0.003 | t: ~Wq -0.016 ~kern +0.005
10 h: ~Wq +0.037 ~kern +0.001 | w: ~Wq +0.024 ~kern -0.013 | t: ~Wq +0.006 ~kern +0.005
11 h: ~Wq -0.003 ~kern -0.005 | w: ~Wq -0.003 ~kern +0.009 | t: ~Wq +0.021 ~kern -0.007
12 h: ~Wq +0.011 ~kern -0.006 | w: ~Wq -0.011 ~kern -0.003 | t: ~Wq +0.001 ~kern -0.020
13 h: ~Wq +0.015 ~kern +0.034 | w: ~Wq +0.037 ~kern +0.009 | t: ~Wq +0.019 ~kern -0.007
14 h: ~Wq +0.019 ~kern +0.008 | w: ~Wq +0.036 ~kern -0.005 | t: ~Wq +0.037 ~kern -0.023
```

</details>

### Turn 101 · model

The q-side Gram references show no signal at all (|r| < 0.1 everywhere), so they can't adjudicate block 6.

Taking stock: every channel alignment I can measure is intact, so the bug is probably not a channel permutation. The most EF-relevant silent corruption would be a reversed `rel_pos_t`, which leaves norms, Grams and smoothness unchanged. In block 0, the key kernel's shift toward t−1 explained why that table peaks at offset index 6 rather than 8. That link generalises: keys pooled toward the previous frame should make the table favour index 6 over 8. I'll measure, per block, the temporal asymmetry of the k and v kernels alongside the row-norm asymmetry of `rel_pos_t` around the centre. Under normal behaviour these should be anti-correlated across blocks, and a reversed table would break the pattern.

```python
import numpy as np
rows=[]
for b in range(15):
    out=[]
    for p in 'kv':
        k=W[f'blocks.{b}.attn.pool_{p}.pool.weight'][:,0]; e=(k**2).sum((0,2,3)); out.append((e[2]-e[0])/e.sum())
    R=W[f'blocks.{b}.attn.rel_pos_t']; n=np.linalg.norm(R,axis=1)
    r1=(n[6]-n[8])/n.mean(); r2=(n[5]+n[6]-n[8]-n[9])/n.mean()
    rows.append((b,out[0],out[1],r1,r2))
    print(b,'k asym %+.2f v asym %+.2f | relt n6-n8 %+.2f  (5,6)-(8,9) %+.2f'%(out[0],out[1],r1,r2))
a=np.array([r[1]+r[2] for r in rows]); r=np.array([r[3] for r in rows])
print('corr across blocks',np.corrcoef(a,r)[0,1])
```

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 102 · model

## Diagnosis

I did not find the bug, so the repair below leaves every tensor unchanged.

The investigation ended before I could run the last check, the `rel_pos_t` time-reversal test. I would rather return the weights untouched than apply a speculative edit, because a wrong edit can leave the model worse than the bug did.

**What I ruled out.** Each of these tests found nothing anomalous:
- **Residual stream:** no channel permutation, transpose, copied tensor, sorting, clipping or zeroing. Outlier channels, LayerNorm chains between adjacent blocks and per-block Gram structure are all consistent.
- **Within each block:** heads and channels are paired correctly across MLP, q/k, v and `project`.
- **Pooling kernels:** consistent with each other and with their stride geometry.
- **`conv_proj`:** its temporal ramp matches the stride cell, so it looks learned.

**Odd-looking tensors that are natural:**
- **Block 15 tiny tensors:** `rel_pos_*` and `pool_q` are about 1e-5. This is weight decay on parameters that get no gradient, since only the cls token reaches the head. The architecturally unused `rel_pos` rows in other blocks have decayed to the same level.
- **`pool_k` LayerNorm biases:** they have a random-walk spread because softmax cancels them.
- **Block 2 MLP:** it has many collapsed hidden units, but they are consistent across all three tensors.

**Suspects I could not confirm:**
- **Block 12 `rel_pos_t` (strongest suspect):** its row ordering is the least smooth of all blocks. Its best reordering gains 2.0 in adjacency, against at most 0.7 elsewhere except block 14's 1.19. Its locality component also lacks the bump around offset 0 seen in neighbouring blocks. But no simple reordering explains it. A single swap involving a weakly trained edge row gives a similar gain in block 14, so I can't identify a permutation to undo.
- **Block 6 `rel_pos_t`:** its channel structure doesn't match its own h/w tables. Several other blocks are only slightly better, though, so this is weak.
- **Block 2 `pool_v` gain:** it doesn't track its own v rows or kernel, unlike every other block. However, it still correlates normally with that block's q- and k-gains (−0.66 and +0.61), so it is probably not misplaced.

## Repair

```repair
import numpy as np

def repair_weights(W):
    # No confirmed corruption found: return all tensors unchanged (same names, shapes, dtypes).
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Final answer

## Diagnosis

I did not find the bug, so the repair below leaves every tensor unchanged.

The investigation ended before I could run the last check, the `rel_pos_t` time-reversal test. I would rather return the weights untouched than apply a speculative edit, because a wrong edit can leave the model worse than the bug did.

**What I ruled out.** Each of these tests found nothing anomalous:
- **Residual stream:** no channel permutation, transpose, copied tensor, sorting, clipping or zeroing. Outlier channels, LayerNorm chains between adjacent blocks and per-block Gram structure are all consistent.
- **Within each block:** heads and channels are paired correctly across MLP, q/k, v and `project`.
- **Pooling kernels:** consistent with each other and with their stride geometry.
- **`conv_proj`:** its temporal ramp matches the stride cell, so it looks learned.

**Odd-looking tensors that are natural:**
- **Block 15 tiny tensors:** `rel_pos_*` and `pool_q` are about 1e-5. This is weight decay on parameters that get no gradient, since only the cls token reaches the head. The architecturally unused `rel_pos` rows in other blocks have decayed to the same level.
- **`pool_k` LayerNorm biases:** they have a random-walk spread because softmax cancels them.
- **Block 2 MLP:** it has many collapsed hidden units, but they are consistent across all three tensors.

**Suspects I could not confirm:**
- **Block 12 `rel_pos_t` (strongest suspect):** its row ordering is the least smooth of all blocks. Its best reordering gains 2.0 in adjacency, against at most 0.7 elsewhere except block 14's 1.19. Its locality component also lacks the bump around offset 0 seen in neighbouring blocks. But no simple reordering explains it. A single swap involving a weakly trained edge row gives a similar gain in block 14, so I can't identify a permutation to undo.
- **Block 6 `rel_pos_t`:** its channel structure doesn't match its own h/w tables. Several other blocks are only slightly better, though, so this is weak.
- **Block 2 `pool_v` gain:** it doesn't track its own v rows or kernel, unlike every other block. However, it still correlates normally with that block's q- and k-gains (−0.66 and +0.61), so it is probably not misplaced.

## Repair

```repair
import numpy as np

def repair_weights(W):
    # No confirmed corruption found: return all tensors unchanged (same names, shapes, dtypes).
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    # No confirmed corruption found: return all tensors unchanged (same names, shapes, dtypes).
    out = {}
    for k, v in W.items():
        out[k] = np.array(v, dtype=v.dtype, copy=True)
    return out
```
