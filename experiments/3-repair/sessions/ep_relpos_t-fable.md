# Repair · ep_relpos_t · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_relpos_t |
| Status | repaired |
| Code runs | 32 |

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

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
# General scan: non-finite, exact zeros, row/col norm outliers for every tensor
for k,v in W.items():
    a=v.astype(np.float64)
    msg=[]
    if not np.isfinite(a).all(): msg.append("NONFINITE")
    nz=(a==0).sum()
    if nz>0: msg.append(f"zeros={nz}/{a.size}")
    if a.ndim>=2:
        m=a.reshape(a.shape[0],-1)
        rn=np.linalg.norm(m,axis=1)
        med=np.median(rn); mad=np.median(np.abs(rn-med))+1e-12
        z=(rn-med)/mad
        msg.append(f"rownorm med={med:.3f} min={rn.min():.3f}(z{z.min():.1f},i{rn.argmin()}) max={rn.max():.3f}(z{z.max():.1f},i{rn.argmax()})")
        if a.ndim==2:
            cn=np.linalg.norm(m,axis=0)
            med=np.median(cn); mad=np.median(np.abs(cn-med))+1e-12
            z=(cn-med)/mad
            msg.append(f"colnorm med={med:.3f} min={cn.min():.3f}(z{z.min():.1f},i{cn.argmin()}) max={cn.max():.3f}(z{z.max():.1f},i{cn.argmax()})")
    else:
        med=np.median(a); mad=np.median(np.abs(a-med))+1e-12
        z=(a-med)/mad
        msg.append(f"med={med:.3f} min z{z.min():.1f} i{a.argmin()} max z{z.max():.1f} i{a.argmax()}")
    print(k, v.shape, v.dtype, " | ".join(msg))
```

<details><summary>Sandbox output of code run 1 (20,033 characters)</summary>

```
conv_proj.weight (96, 3, 3, 7, 7) float32 rownorm med=1.505 min=0.478(z-7.0,i7) max=1.799(z2.0,i48)
conv_proj.bias (96,) float32 med=-0.034 min z-7.6 i20 max z7.7 i57
pos_encoding.class_token (96,) float32 med=-0.006 min z-2.4 i69 max z3.0 i28
blocks.0.norm1.weight (96,) float32 med=0.909 min z-2.7 i41 max z3.6 i27
blocks.0.norm1.bias (96,) float32 med=0.019 min z-2.2 i46 max z3.3 i53
blocks.0.norm2.weight (96,) float32 med=1.390 min z-4.9 i49 max z5.4 i81
blocks.0.norm2.bias (96,) float32 med=0.009 min z-3.7 i57 max z3.9 i20
blocks.0.attn.rel_pos_h (111, 96) float32 rownorm med=0.582 min=0.000(z-7.3,i110) max=1.237(z8.2,i0) | colnorm med=0.585 min=0.371(z-3.1,i48) max=1.164(z8.4,i73)
blocks.0.attn.rel_pos_w (111, 96) float32 rownorm med=0.554 min=0.000(z-6.4,i109) max=1.606(z12.1,i0) | colnorm med=0.584 min=0.442(z-2.1,i24) max=1.408(z12.0,i73)
blocks.0.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.0.attn.qkv.weight (288, 96) float32 rownorm med=0.799 min=0.358(z-4.8,i157) max=1.415(z6.7,i269) | colnorm med=1.411 min=0.563(z-12.7,i88) max=1.688(z4.1,i43)
blocks.0.attn.qkv.bias (288,) float32 med=0.003 min z-78.7 i122 max z67.7 i157
blocks.0.attn.project.0.weight (96, 96) float32 rownorm med=0.855 min=0.224(z-6.9,i85) max=1.143(z3.1,i74) | colnorm med=0.827 min=0.707(z-2.3,i18) max=1.276(z8.4,i43)
blocks.0.attn.project.0.bias (96,) float32 med=0.033 min z-5.7 i35 max z6.5 i57
blocks.0.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.386 min=0.188(z-5.2,i54) max=0.572(z4.8,i83)
blocks.0.attn.pool_q.norm_act.0.weight (96,) float32 med=1.094 min z-4.6 i83 max z4.3 i2
blocks.0.attn.pool_q.norm_act.0.bias (96,) float32 med=-0.059 min z-18.0 i93 max z22.6 i26
blocks.0.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.377 min=0.167(z-5.2,i76) max=0.770(z9.8,i18)
blocks.0.attn.pool_k.norm_act.0.weight (96,) float32 med=1.133 min z-6.3 i53 max z10.0 i18
blocks.0.attn.pool_k.norm_act.0.bias (96,) float32 med=-0.035 min z-4.5 i93 max z5.2 i71
blocks.0.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.422 min=0.216(z-4.2,i53) max=0.680(z5.3,i21)
blocks.0.attn.pool_v.norm_act.0.weight (96,) float32 med=0.918 min z-4.5 i85 max z6.2 i18
blocks.0.attn.pool_v.norm_act.0.bias (96,) float32 med=0.016 min z-10.7 i21 max z12.4 i61
blocks.0.mlp.0.weight (384, 96) float32 rownorm med=0.881 min=0.066(z-7.7,i241) max=1.427(z5.2,i93) | colnorm med=1.720 min=0.478(z-16.4,i49) max=2.404(z9.1,i57)
blocks.0.mlp.0.bias (384,) float32 med=-0.485 min z-4.0 i234 max z6.8 i63
blocks.0.mlp.3.weight (96, 384) float32 rownorm med=1.789 min=1.400(z-3.3,i22) max=2.492(z5.9,i71) | colnorm med=0.941 min=0.020(z-8.0,i185) max=1.637(z6.1,i355)
blocks.0.mlp.3.bias (96,) float32 med=0.044 min z-3.0 i46 max z2.7 i62
blocks.1.norm1.weight (96,) float32 med=1.761 min z-4.4 i19 max z2.6 i53
blocks.1.norm1.bias (96,) float32 med=0.068 min z-3.1 i57 max z3.0 i35
blocks.1.norm2.weight (192,) float32 med=0.895 min z-7.0 i149 max z4.1 i135
blocks.1.norm2.bias (192,) float32 med=0.098 min z-3.7 i170 max z6.5 i93
blocks.1.attn.rel_pos_h (55, 96) float32 rownorm med=0.729 min=0.000(z-8.3,i54) max=1.204(z5.4,i3) | colnorm med=0.536 min=0.369(z-2.7,i73) max=1.279(z11.9,i72)
blocks.1.attn.rel_pos_w (55, 96) float32 rownorm med=0.686 min=0.000(z-7.5,i54) max=0.979(z3.2,i26) | colnorm med=0.481 min=0.337(z-2.4,i71) max=1.049(z9.5,i72)
blocks.1.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.1.attn.qkv.weight (576, 96) float32 rownorm med=0.772 min=0.320(z-4.3,i142) max=1.664(z8.5,i457) | colnorm med=1.965 min=1.013(z-10.7,i19) max=2.488(z5.9,i38)
blocks.1.attn.qkv.bias (576,) float32 med=-0.005 min z-16.4 i374 max z26.3 i0
blocks.1.attn.project.0.weight (192, 192) float32 rownorm med=1.035 min=0.451(z-4.8,i85) max=3.129(z17.3,i93) | colnorm med=1.063 min=0.376(z-6.2,i169) max=1.767(z6.4,i189)
blocks.1.attn.project.0.bias (192,) float32 med=0.021 min z-14.5 i93 max z4.0 i94
blocks.1.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.380 min=0.241(z-3.9,i55) max=0.587(z5.8,i73)
blocks.1.attn.pool_q.norm_act.0.weight (96,) float32 med=0.422 min z-3.1 i10 max z2.9 i6
blocks.1.attn.pool_q.norm_act.0.bias (96,) float32 med=-0.014 min z-14.9 i93 max z23.6 i89
blocks.1.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.349 min=0.204(z-2.5,i1) max=0.692(z5.8,i44)
blocks.1.attn.pool_k.norm_act.0.weight (96,) float32 med=1.998 min z-2.0 i50 max z3.6 i95
blocks.1.attn.pool_k.norm_act.0.bias (96,) float32 med=-0.163 min z-11.0 i93 max z11.2 i9
blocks.1.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.392 min=0.213(z-2.4,i28) max=0.658(z3.6,i86)
blocks.1.attn.pool_v.norm_act.0.weight (96,) float32 med=0.367 min z-1.6 i19 max z3.7 i81
blocks.1.attn.pool_v.norm_act.0.bias (96,) float32 med=0.008 min z-11.6 i89 max z14.3 i93
blocks.1.mlp.0.weight (768, 192) float32 rownorm med=1.173 min=0.929(z-3.4,i618) max=1.578(z5.6,i673) | colnorm med=2.370 min=0.861(z-20.7,i108) max=3.279(z12.5,i93)
blocks.1.mlp.0.bias (768,) float32 med=-0.769 min z-5.2 i130 max z3.0 i618
blocks.1.mlp.3.weight (192, 768) float32 rownorm med=2.152 min=1.711(z-3.6,i104) max=4.383(z18.1,i93) | colnorm med=1.066 min=0.773(z-3.1,i383) max=2.140(z11.5,i311)
blocks.1.mlp.3.bias (192,) float32 med=0.003 min z-34.2 i93 max z11.2 i170
blocks.1.project.weight (192, 96) float32 rownorm med=0.759 min=0.253(z-3.6,i6) max=1.087(z2.3,i113) | colnorm med=1.094 min=0.177(z-24.3,i19) max=1.187(z2.5,i62)
blocks.1.project.bias (192,) float32 med=0.020 min z-19.8 i93 max z7.0 i16
blocks.2.norm1.weight (192,) float32 med=0.965 min z-3.1 i75 max z5.8 i27
blocks.2.norm1.bias (192,) float32 med=0.015 min z-4.9 i170 max z10.8 i93
blocks.2.norm2.weight (192,) float32 med=0.829 min z-4.2 i170 max z3.5 i27
blocks.2.norm2.bias (192,) float32 med=0.011 min z-4.0 i61 max z10.4 i93
blocks.2.attn.rel_pos_h (55, 96) float32 rownorm med=0.818 min=0.000(z-8.9,i52) max=1.287(z5.1,i47) | colnorm med=0.570 min=0.333(z-2.3,i68) max=1.707(z11.2,i77)
blocks.2.attn.rel_pos_w (55, 96) float32 rownorm med=0.771 min=0.000(z-8.5,i53) max=1.170(z4.4,i51) | colnorm med=0.550 min=0.337(z-2.0,i9) max=1.131(z5.4,i83)
blocks.2.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.2.attn.qkv.weight (576, 192) float32 rownorm med=1.090 min=0.749(z-4.2,i268) max=2.831(z21.5,i223) | colnorm med=1.906 min=1.645(z-4.0,i24) max=2.596(z10.6,i93)
blocks.2.attn.qkv.bias (576,) float32 med=-0.006 min z-39.2 i78 max z21.2 i158
blocks.2.attn.project.0.weight (192, 192) float32 rownorm med=1.086 min=0.543(z-3.7,i104) max=3.501(z16.3,i93) | colnorm med=1.085 min=0.821(z-3.5,i10) max=1.525(z5.7,i31)
blocks.2.attn.project.0.bias (192,) float32 med=-0.003 min z-15.7 i93 max z6.3 i148
blocks.2.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.362 min=0.230(z-6.5,i3) max=0.632(z13.2,i31)
blocks.2.attn.pool_q.norm_act.0.weight (96,) float32 med=0.797 min z-2.0 i78 max z3.5 i45
blocks.2.attn.pool_q.norm_act.0.bias (96,) float32 med=0.036 min z-13.6 i81 max z20.9 i31
blocks.2.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.391 min=0.187(z-4.0,i31) max=0.646(z5.1,i50)
blocks.2.attn.pool_k.norm_act.0.weight (96,) float32 med=0.944 min z-1.2 i25 max z2.6 i92
blocks.2.attn.pool_k.norm_act.0.bias (96,) float32 med=0.011 min z-5.1 i57 max z4.4 i62
blocks.2.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.357 min=0.217(z-3.0,i53) max=0.684(z7.0,i9)
blocks.2.attn.pool_v.norm_act.0.weight (96,) float32 med=0.480 min z-2.2 i46 max z3.9 i44
blocks.2.attn.pool_v.norm_act.0.bias (96,) float32 med=-0.010 min z-21.3 i31 max z12.7 i81
blocks.2.mlp.0.weight (768, 192) float32 rownorm med=0.116 min=0.082(z-3.0,i290) max=1.868(z154.1,i583) | colnorm med=1.305 min=1.085(z-5.8,i172) max=1.955(z17.1,i93)
blocks.2.mlp.0.bias (768,) float32 med=-0.019 min z-267.0 i442 max z3.1 i477
blocks.2.mlp.3.weight (192, 768) float32 rownorm med=1.403 min=0.981(z-3.9,i175) max=5.657(z39.5,i93) | colnorm med=0.101 min=0.070(z-2.2,i519) max=2.449(z172.4,i442)
blocks.2.mlp.3.bias (192,) float32 med=0.007 min z-41.4 i93 max z7.4 i170
blocks.3.norm1.weight (192,) float32 med=1.202 min z-6.4 i93 max z7.8 i149
blocks.3.norm1.bias (192,) float32 med=-0.035 min z-6.7 i170 max z7.0 i93
blocks.3.norm2.weight (384,) float32 med=0.599 min z-5.2 i163 max z3.3 i128
blocks.3.norm2.bias (384,) float32 med=0.103 min z-9.3 i101 max z4.7 i199
blocks.3.attn.rel_pos_h (27, 96) float32 rownorm med=1.604 min=1.091(z-2.4,i11) max=1.982(z1.8,i22) | colnorm med=0.702 min=0.281(z-2.0,i51) max=1.997(z6.1,i55)
blocks.3.attn.rel_pos_w (27, 96) float32 rownorm med=1.299 min=1.116(z-1.7,i15) max=1.805(z4.6,i13) | colnorm med=0.505 min=0.191(z-2.6,i44) max=1.827(z10.8,i33)
blocks.3.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.3.attn.qkv.weight (1152, 192) float32 rownorm med=1.081 min=0.699(z-5.1,i416) max=2.977(z25.2,i298) | colnorm med=2.721 min=2.187(z-5.9,i24) max=3.396(z7.5,i93)
blocks.3.attn.qkv.bias (1152,) float32 med=0.009 min z-13.2 i544 max z20.6 i160
blocks.3.attn.project.0.weight (384, 384) float32 rownorm med=1.400 min=1.023(z-5.6,i255) max=2.371(z14.4,i381) | colnorm med=1.406 min=0.989(z-5.2,i46) max=1.663(z3.2,i32)
blocks.3.attn.project.0.bias (384,) float32 med=-0.005 min z-6.7 i336 max z19.6 i101
blocks.3.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.369 min=0.147(z-5.5,i68) max=0.645(z6.8,i25)
blocks.3.attn.pool_q.norm_act.0.weight (96,) float32 med=0.284 min z-2.4 i25 max z3.1 i62
blocks.3.attn.pool_q.norm_act.0.bias (96,) float32 med=-0.001 min z-10.4 i27 max z28.8 i5
blocks.3.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.336 min=0.187(z-3.3,i58) max=0.540(z4.5,i15)
blocks.3.attn.pool_k.norm_act.0.weight (96,) float32 med=3.521 min z-4.8 i75 max z5.6 i56
blocks.3.attn.pool_k.norm_act.0.bias (96,) float32 med=0.061 min z-9.1 i61 max z10.7 i5
blocks.3.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.347 min=0.279(z-2.4,i27) max=0.676(z11.4,i26)
blocks.3.attn.pool_v.norm_act.0.weight (96,) float32 med=1.013 min z-4.1 i13 max z3.0 i63
blocks.3.attn.pool_v.norm_act.0.bias (96,) float32 med=0.014 min z-14.8 i5 max z13.9 i74
blocks.3.mlp.0.weight (1536, 384) float32 rownorm med=1.624 min=1.273(z-4.0,i1460) max=2.020(z4.5,i1521) | colnorm med=3.291 min=1.669(z-16.3,i63) max=3.985(z7.0,i381)
blocks.3.mlp.0.bias (1536,) float32 med=-0.760 min z-9.2 i1340 max z3.6 i793
blocks.3.mlp.3.weight (384, 1536) float32 rownorm med=2.833 min=2.557(z-5.5,i98) max=6.007(z63.0,i101) | colnorm med=1.388 min=1.116(z-2.6,i236) max=2.655(z11.9,i299)
blocks.3.mlp.3.bias (384,) float32 med=-0.011 min z-4.6 i290 max z27.5 i101
blocks.3.project.weight (384, 192) float32 rownorm med=0.937 min=0.662(z-2.5,i177) max=1.615(z6.2,i243) | colnorm med=1.379 min=1.189(z-3.3,i30) max=2.131(z13.1,i93)
blocks.3.project.bias (384,) float32 med=-0.018 min z-9.1 i205 max z23.1 i381
blocks.4.norm1.weight (384,) float32 med=1.089 min z-5.5 i38 max z11.1 i276
blocks.4.norm1.bias (384,) float32 med=0.039 min z-11.9 i101 max z5.4 i205
blocks.4.norm2.weight (384,) float32 med=0.674 min z-8.9 i172 max z5.7 i98
blocks.4.norm2.bias (384,) float32 med=0.080 min z-8.9 i101 max z5.5 i199
blocks.4.attn.rel_pos_h (27, 96) float32 rownorm med=1.060 min=0.000(z-18.2,i26) max=1.342(z4.8,i11) | colnorm med=0.413 min=0.212(z-1.9,i26) max=1.462(z9.8,i90)
blocks.4.attn.rel_pos_w (27, 96) float32 rownorm med=1.010 min=0.000(z-7.9,i26) max=1.408(z3.1,i12) | colnorm med=0.418 min=0.208(z-2.1,i41) max=1.762(z13.4,i49)
blocks.4.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.4.attn.qkv.weight (1152, 384) float32 rownorm med=1.523 min=1.001(z-6.1,i409) max=2.362(z9.9,i395) | colnorm med=2.668 min=1.463(z-20.6,i59) max=2.978(z5.3,i276)
blocks.4.attn.qkv.bias (1152,) float32 med=0.001 min z-18.5 i368 max z22.2 i274
blocks.4.attn.project.0.weight (384, 384) float32 rownorm med=1.430 min=0.942(z-7.2,i168) max=3.197(z26.0,i101) | colnorm med=1.452 min=0.935(z-7.0,i80) max=1.790(z4.6,i227)
blocks.4.attn.project.0.bias (384,) float32 med=-0.005 min z-5.0 i225 max z20.8 i101
blocks.4.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.357 min=0.170(z-7.0,i76) max=0.553(z7.4,i54)
blocks.4.attn.pool_q.norm_act.0.weight (96,) float32 med=0.378 min z-2.9 i62 max z4.8 i61
blocks.4.attn.pool_q.norm_act.0.bias (96,) float32 med=-0.037 min z-28.2 i11 max z26.1 i29
blocks.4.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.330 min=0.124(z-3.7,i11) max=0.567(z4.2,i30)
blocks.4.attn.pool_k.norm_act.0.weight (96,) float32 med=3.209 min z-3.8 i65 max z2.4 i29
blocks.4.attn.pool_k.norm_act.0.bias (96,) float32 med=-0.005 min z-16.7 i80 max z13.3 i29
blocks.4.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.348 min=0.206(z-5.5,i58) max=0.865(z19.9,i80)
blocks.4.attn.pool_v.norm_act.0.weight (96,) float32 med=0.708 min z-3.6 i61 max z2.5 i86
blocks.4.attn.pool_v.norm_act.0.bias (96,) float32 med=0.032 min z-24.3 i29 max z25.8 i11
blocks.4.mlp.0.weight (1536, 384) float32 rownorm med=1.639 min=1.310(z-4.4,i272) max=2.076(z5.8,i1528) | colnorm med=3.317 min=1.754(z-28.2,i218) max=3.802(z8.7,i342)
blocks.4.mlp.0.bias (1536,) float32 med=-0.711 min z-11.5 i285 max z4.5 i1226
blocks.4.mlp.3.weight (384, 1536) float32 rownorm med=2.979 min=2.732(z-4.3,i225) max=7.753(z83.2,i101) | colnorm med=1.464 min=1.153(z-3.4,i1109) max=2.268(z8.7,i228)
blocks.4.mlp.3.bias (384,) float32 med=-0.020 min z-5.3 i205 max z37.0 i101
blocks.5.norm1.weight (384,) float32 med=1.100 min z-6.9 i381 max z16.9 i276
blocks.5.norm1.bias (384,) float32 med=0.041 min z-13.6 i101 max z6.6 i205
blocks.5.norm2.weight (384,) float32 med=0.717 min z-11.1 i289 max z6.9 i98
blocks.5.norm2.bias (384,) float32 med=0.075 min z-8.3 i101 max z6.3 i253
blocks.5.attn.rel_pos_h (27, 96) float32 rownorm med=1.494 min=0.000(z-7.9,i26) max=1.994(z2.6,i21) | colnorm med=0.591 min=0.285(z-1.7,i40) max=2.202(z8.7,i48)
blocks.5.attn.rel_pos_w (27, 96) float32 rownorm med=1.274 min=0.000(z-14.4,i26) max=1.740(z5.3,i13) | colnorm med=0.433 min=0.233(z-2.0,i19) max=2.113(z16.7,i81)
blocks.5.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.5.attn.qkv.weight (1152, 384) float32 rownorm med=1.528 min=1.122(z-5.0,i160) max=2.236(z8.7,i922) | colnorm med=2.654 min=2.181(z-7.9,i131) max=3.050(z6.6,i101)
blocks.5.attn.qkv.bias (1152,) float32 med=0.004 min z-14.7 i1120 max z22.9 i352
blocks.5.attn.project.0.weight (384, 384) float32 rownorm med=1.429 min=1.001(z-6.6,i168) max=3.183(z27.2,i101) | colnorm med=1.441 min=0.599(z-12.1,i64) max=1.706(z3.8,i326)
blocks.5.attn.project.0.bias (384,) float32 med=0.000 min z-6.8 i381 max z21.4 i101
blocks.5.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.340 min=0.149(z-6.7,i52) max=0.606(z9.3,i64)
blocks.5.attn.pool_q.norm_act.0.weight (96,) float32 med=0.376 min z-3.5 i65 max z3.6 i55
blocks.5.attn.pool_q.norm_act.0.bias (96,) float32 med=0.024 min z-18.7 i61 max z10.2 i48
blocks.5.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.298 min=0.150(z-3.2,i61) max=0.586(z6.3,i90)
blocks.5.attn.pool_k.norm_act.0.weight (96,) float32 med=2.820 min z-3.3 i59 max z4.5 i77
blocks.5.attn.pool_k.norm_act.0.bias (96,) float32 med=-0.070 min z-11.2 i12 max z15.7 i64
blocks.5.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.357 min=0.278(z-2.7,i52) max=0.787(z14.8,i64)
blocks.5.attn.pool_v.norm_act.0.weight (96,) float32 med=0.966 min z-5.4 i64 max z5.9 i39
blocks.5.attn.pool_v.norm_act.0.bias (96,) float32 med=-0.046 min z-12.0 i48 max z17.2 i61
blocks.5.mlp.0.weight (1536, 384) float32 rownorm med=1.645 min=1.348(z-5.1,i793) max=2.249(z10.4,i1318) | colnorm med=3.337 min=1.726(z-39.7,i345) max=3.588(z6.2,i342)
blocks.5.mlp.0.bias (1536,) float32 med=-0.692 min z-7.5 i687 max z8.1 i931
blocks.5.mlp.3.weight (384, 1536) float32 rownorm med=3.173 min=2.854(z-5.3,i221) max=10.867(z127.9,i101) | colnorm med=1.575 min=1.265(z-3.5,i442) max=3.124(z17.3,i1318)
blocks.5.mlp.3.bias (384,) float32 med=-0.011 min z-4.3 i322 max z36.4 i101
blocks.6.norm1.weight (384,) float32 med=1.144 min z-6.2 i101 max z6.2 i276
blocks.6.norm1.bias (384,) float32 med=0.042 min z-13.8 i101 max z7.5 i122
blocks.6.norm2.weight (384,) float32 med=0.759 min z-11.7 i272 max z6.5 i8
blocks.6.norm2.bias (384,) float32 med=0.073 min z-8.2 i101 max z4.9 i253
blocks.6.attn.rel_pos_h (27, 96) float32 rownorm med=1.372 min=0.000(z-14.2,i26) max=1.739(z3.8,i12) | colnorm med=0.498 min=0.227(z-1.6,i18) max=1.918(z8.4,i86)
blocks.6.attn.rel_pos_w (27, 96) float32 rownorm med=1.350 min=0.000(z-10.2,i26) max=1.872(z3.9,i12) | colnorm med=0.412 min=0.220(z-2.1,i26) max=2.172(z19.4,i48)
blocks.6.attn.rel_pos_t (15, 96) float32 zeros=1440/1440 | rownorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0) | colnorm med=0.000 min=0.000(z0.0,i0) max=0.000(z0.0,i0)
blocks.6.attn.qkv.weight (1152, 384) float32 rownorm med=1.541 min=1.122(z-5.3,i1096) max=3.613(z26.0,i1064) | colnorm med=2.701 min=2.397(z-5.9,i221) max=3.077(z7.3,i276)
blocks.6.attn.qkv.bias (1152,) float32 med=0.004 min z-14.9 i279 max z17.6 i4
blocks.6.attn.project.0.weight (384, 384) float32 rownorm med=1.452 min=1.010(z-6.8,i86) max=3.367(z29.3,i101) | colnorm med=1.477 min=1.000(z-6.2,i288) max=1.795(z4.1,i105)
blocks.6.attn.project.0.bias (384,) float32 med=-0.005 min z-3.6 i307 max z10.5 i101
blocks.6.attn.pool_q.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.352 min=0.219(z-6.2,i75) max=0.799(z20.8,i87)
blocks.6.attn.pool_q.norm_act.0.weight (96,) float32 med=0.412 min z-3.6 i13 max z7.4 i25
blocks.6.attn.pool_q.norm_act.0.bias (96,) float32 med=-0.004 min z-30.4 i38 max z24.5 i92
blocks.6.attn.pool_k.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.341 min=0.182(z-2.6,i3) max=0.618(z4.5,i34)
blocks.6.attn.pool_k.norm_act.0.weight (96,) float32 med=2.996 min z-3.2 i94 max z2.7 i63
blocks.6.attn.pool_k.norm_act.0.bias (96,) float32 med=-0.118 min z-10.3 i38 max z10.2 i92
blocks.6.attn.pool_v.pool.weight (96, 1, 3, 3, 3) float32 rownorm med=0.366 min=0.217(z-3.9,i56) max=0.876(z13.4,i87)
blocks.6.attn.pool_v.norm_act.0.weight (96,) float32 med=0.860 min z-4.6 i24 max z3.9 i21
blocks.6.attn.pool_v.norm_act.0.bias (96,) float32 med=-0.008 min z-17.4 i92 max z16.9 i38
blocks.6.mlp.0.weight (1536, 384) float32 rownorm med=1.645 min=1.368(z-5.2,i808) max=2.667(z19.0,i593) | colnorm med=3.330 min=1.738(z-38.7,i345) max=3.535(z5.0,i198)
blocks.6.mlp.0.bias (1536,) float32 med=-0.668 min z-8.7 i1529 max z8.6 i610
blocks.6.mlp.3.weight (384, 1536) float32 rownorm med=3.357 min=2.927(z-6.3,i221) max=12.258(z130.8,i101) | colnorm med=1.675 min=1.301(z-4.7,i1162) max=3.301(z20.2,i593)
blocks.6.mlp.3.bias (384,) float32 med=-0.012 min z-5.2 i336 max z46.9 i101
blocks.7.norm1.weight (384,) float32 med=1.114 min z-6.1 i336 max z7.7 i265
blocks.7.norm1.bias (384,) float32 med=0.046 min z-11.6 i101 max z8.0 i205
blocks.7.norm2.weight (384,) float32 med=0.806 min z-12.7 i163 max z8.6 i334
blocks.7.norm2.bias (384,) float32 med=0.066 min z-9.8 i101 max z4.9 i253
blocks.7.attn.rel_pos_h (27, 96) float32 rownorm med=1.342 min=0.000(z-10.3,i26) max=2.010(z5.1,i14) | colnorm med=0.560 min=0.240(z-1.8,i22) max=1.939(z7.6,i75)
blocks.7.attn.rel_pos_w (27, 96) float32 rownorm med=1.429 min=0.000(z-10.5,i26) max=1.9
[output cut at 20000 characters]
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
keys=list(W.keys())
start=[i for i,k in enumerate(keys) if k.startswith('blocks.7.attn.rel_pos_w')][0]
for k in keys[start:]:
    v=W[k]; a=v.astype(np.float64)
    msg=[]
    if not np.isfinite(a).all(): msg.append("NONFINITE")
    nz=(a==0).sum()
    if nz>0: msg.append(f"zeros={nz}")
    if a.ndim>=2:
        m=a.reshape(a.shape[0],-1)
        rn=np.linalg.norm(m,axis=1)
        med=np.median(rn); mad=np.median(np.abs(rn-med))+1e-12
        z=(rn-med)/mad
        msg.append(f"rn med={med:.2f} min={rn.min():.2f}(z{z.min():.0f},i{rn.argmin()}) max={rn.max():.2f}(z{z.max():.0f},i{rn.argmax()})")
        if a.ndim==2:
            cn=np.linalg.norm(m,axis=0)
            med=np.median(cn); mad=np.median(np.abs(cn-med))+1e-12
            z=(cn-med)/mad
            msg.append(f"cn med={med:.2f} min={cn.min():.2f}(z{z.min():.0f},i{cn.argmin()}) max={cn.max():.2f}(z{z.max():.0f},i{cn.argmax()})")
    else:
        med=np.median(a); mad=np.median(np.abs(a-med))+1e-12
        z=(a-med)/mad
        msg.append(f"min z{z.min():.0f} i{a.argmin()} max z{z.max():.0f} i{a.argmax()}")
    print(k.replace('blocks.','b').replace('norm_act.0','n').replace('weight','w').replace('attn.',''), "|".join(msg))
```

<details><summary>Sandbox output of code run 2 (13,847 characters)</summary>

```
b7.rel_pos_w rn med=1.43 min=0.00(z-10,i26) max=1.94(z4,i12)|cn med=0.49 min=0.22(z-2,i22) max=1.99(z9,i6)
b7.rel_pos_t zeros=1440|rn med=0.00 min=0.00(z0,i0) max=0.00(z0,i0)|cn med=0.00 min=0.00(z0,i0) max=0.00(z0,i0)
b7.qkv.w rn med=1.56 min=1.16(z-6,i264) max=4.14(z38,i813)|cn med=2.72 min=2.34(z-7,i86) max=3.08(z7,i381)
b7.qkv.bias min z-12 i313 max z24 i277
b7.project.0.w rn med=1.45 min=1.05(z-6,i168) max=3.37(z29,i101)|cn med=1.47 min=1.04(z-5,i21) max=1.76(z4,i192)
b7.project.0.bias min z-4 i375 max z10 i101
b7.pool_q.pool.w rn med=0.34 min=0.25(z-4,i86) max=0.77(z19,i85)
b7.pool_q.n.w min z-4 i51 max z11 i27
b7.pool_q.n.bias min z-12 i85 max z6 i18
b7.pool_k.pool.w rn med=0.33 min=0.16(z-4,i87) max=0.65(z8,i78)
b7.pool_k.n.w min z-3 i27 max z6 i60
b7.pool_k.n.bias min z-5 i90 max z8 i85
b7.pool_v.pool.w rn med=0.35 min=0.21(z-4,i45) max=0.91(z17,i21)
b7.pool_v.n.w min z-5 i27 max z3 i25
b7.pool_v.n.bias min z-8 i80 max z10 i91
b7.mlp.0.w rn med=1.64 min=1.39(z-5,i1031) max=2.98(z24,i303)|cn med=3.32 min=1.81(z-40,i86) max=3.54(z6,i68)
b7.mlp.0.bias min z-9 i1353 max z10 i919
b7.mlp.3.w rn med=3.50 min=2.96(z-7,i221) max=14.80(z157,i101)|cn med=1.74 min=1.38(z-4,i411) max=3.17(z17,i303)
b7.mlp.3.bias min z-7 i336 max z55 i101
b8.norm1.w min z-8 i101 max z8 i276
b8.norm1.bias min z-16 i381 max z8 i205
b8.norm2.w min z-13 i272 max z9 i334
b8.norm2.bias min z-9 i101 max z4 i221
b8.rel_pos_h rn med=1.37 min=0.00(z-8,i26) max=1.78(z2,i0)|cn med=0.54 min=0.25(z-2,i20) max=1.59(z8,i53)
b8.rel_pos_w rn med=1.31 min=0.00(z-12,i26) max=1.61(z3,i0)|cn med=0.49 min=0.25(z-2,i12) max=1.85(z11,i46)
b8.rel_pos_t rn med=0.90 min=0.80(z-2,i0) max=1.44(z10,i7)|cn med=0.27 min=0.12(z-2,i76) max=1.30(z16,i63)
b8.qkv.w rn med=1.56 min=1.26(z-4,i718) max=2.22(z9,i228)|cn med=2.71 min=2.39(z-5,i86) max=3.23(z8,i381)
b8.qkv.bias min z-17 i72 max z20 i13
b8.project.0.w rn med=1.44 min=0.95(z-7,i59) max=4.10(z40,i101)|cn med=1.46 min=0.84(z-9,i109) max=1.74(z4,i74)
b8.project.0.bias min z-4 i98 max z12 i101
b8.pool_q.pool.w rn med=0.33 min=0.19(z-5,i12) max=0.71(z13,i72)
b8.pool_q.n.w min z-4 i30 max z9 i78
b8.pool_q.n.bias min z-14 i88 max z13 i83
b8.pool_k.pool.w rn med=0.33 min=0.22(z-3,i65) max=0.58(z6,i14)
b8.pool_k.n.w min z-3 i70 max z5 i3
b8.pool_k.n.bias min z-7 i88 max z8 i80
b8.pool_v.pool.w rn med=0.35 min=0.26(z-3,i76) max=0.99(z19,i13)
b8.pool_v.n.w min z-8 i74 max z4 i76
b8.pool_v.n.bias min z-8 i83 max z6 i88
b8.mlp.0.w rn med=1.65 min=1.40(z-4,i1059) max=3.38(z31,i1023)|cn med=3.32 min=1.76(z-36,i345) max=3.46(z3,i375)
b8.mlp.0.bias min z-7 i884 max z11 i1023
b8.mlp.3.w rn med=3.65 min=3.14(z-6,i243) max=14.52(z136,i101)|cn med=1.82 min=1.46(z-3,i902) max=3.31(z14,i1535)
b8.mlp.3.bias min z-5 i0 max z51 i101
b9.norm1.w min z-8 i101 max z4 i276
b9.norm1.bias min z-22 i381 max z7 i98
b9.norm2.w min z-13 i362 max z10 i122
b9.norm2.bias min z-5 i172 max z5 i253
b9.rel_pos_h rn med=1.16 min=0.00(z-16,i26) max=1.58(z6,i12)|cn med=0.54 min=0.24(z-2,i18) max=1.41(z6,i15)
b9.rel_pos_w rn med=1.16 min=0.00(z-14,i26) max=1.42(z3,i13)|cn med=0.44 min=0.20(z-2,i37) max=2.50(z22,i91)
b9.rel_pos_t rn med=1.06 min=0.92(z-7,i5) max=1.50(z21,i7)|cn med=0.30 min=0.13(z-2,i31) max=1.65(z16,i36)
b9.qkv.w rn med=1.56 min=1.21(z-6,i689) max=2.42(z14,i335)|cn med=2.69 min=2.34(z-6,i221) max=3.28(z10,i381)
b9.qkv.bias min z-17 i2 max z21 i229
b9.project.0.w rn med=1.45 min=1.05(z-6,i59) max=4.04(z39,i101)|cn med=1.49 min=0.77(z-12,i365) max=1.87(z6,i364)
b9.project.0.bias min z-5 i205 max z10 i101
b9.pool_q.pool.w rn med=0.32 min=0.15(z-7,i25) max=0.59(z10,i37)
b9.pool_q.n.w min z-4 i47 max z7 i4
b9.pool_q.n.bias min z-15 i13 max z18 i92
b9.pool_k.pool.w rn med=0.30 min=0.16(z-3,i83) max=0.76(z10,i77)
b9.pool_k.n.w min z-3 i10 max z6 i77
b9.pool_k.n.bias min z-6 i13 max z14 i37
b9.pool_v.pool.w rn med=0.34 min=0.26(z-2,i55) max=1.16(z24,i77)
b9.pool_v.n.w min z-5 i77 max z3 i58
b9.pool_v.n.bias min z-15 i77 max z14 i2
b9.mlp.0.w rn med=1.64 min=1.38(z-4,i1263) max=2.64(z17,i409)|cn med=3.29 min=1.81(z-29,i86) max=3.48(z4,i108)
b9.mlp.0.bias min z-8 i132 max z14 i409
b9.mlp.3.w rn med=3.78 min=3.25(z-6,i163) max=15.20(z124,i101)|cn med=1.87 min=1.46(z-4,i968) max=3.24(z12,i1453)
b9.mlp.3.bias min z-5 i336 max z50 i101
b10.norm1.w min z-9 i357 max z4 i341
b10.norm1.bias min z-17 i381 max z6 i62
b10.norm2.w min z-13 i255 max z10 i8
b10.norm2.bias min z-7 i101 max z4 i325
b10.rel_pos_h rn med=1.28 min=0.00(z-6,i26) max=1.58(z2,i11)|cn med=0.58 min=0.32(z-2,i45) max=1.87(z10,i31)
b10.rel_pos_w rn med=1.17 min=0.00(z-6,i26) max=1.66(z2,i25)|cn med=0.47 min=0.26(z-2,i12) max=2.29(z19,i41)
b10.rel_pos_t rn med=0.96 min=0.78(z-3,i10) max=1.26(z4,i7)|cn med=0.29 min=0.16(z-2,i15) max=1.43(z21,i36)
b10.qkv.w rn med=1.55 min=1.20(z-6,i137) max=2.09(z9,i1009)|cn med=2.69 min=1.48(z-22,i101) max=3.59(z16,i381)
b10.qkv.bias min z-17 i1105 max z27 i241
b10.project.0.w rn med=1.48 min=1.15(z-6,i168) max=4.29(z50,i101)|cn med=1.51 min=0.94(z-11,i337) max=1.73(z4,i112)
b10.project.0.bias min z-6 i276 max z14 i101
b10.pool_q.pool.w rn med=0.32 min=0.24(z-3,i77) max=0.82(z20,i49)
b10.pool_q.n.w min z-2 i49 max z9 i38
b10.pool_q.n.bias min z-10 i66 max z12 i17
b10.pool_k.pool.w rn med=0.35 min=0.20(z-4,i46) max=0.59(z6,i52)
b10.pool_k.n.w min z-4 i32 max z6 i13
b10.pool_k.n.bias min z-6 i71 max z8 i49
b10.pool_v.pool.w rn med=0.37 min=0.23(z-4,i24) max=0.88(z14,i49)
b10.pool_v.n.w min z-12 i6 max z5 i72
b10.pool_v.n.bias min z-9 i17 max z19 i49
b10.mlp.0.w rn med=1.63 min=1.27(z-5,i1402) max=2.44(z12,i1335)|cn med=3.28 min=2.16(z-18,i86) max=3.47(z3,i182)
b10.mlp.0.bias min z-5 i1257 max z16 i1335
b10.mlp.3.w rn med=4.01 min=3.21(z-7,i243) max=13.49(z82,i101)|cn med=1.94 min=1.41(z-4,i524) max=3.76(z13,i234)
b10.mlp.3.bias min z-4 i165 max z49 i101
b11.norm1.w min z-8 i357 max z5 i341
b11.norm1.bias min z-23 i381 max z8 i98
b11.norm2.w min z-12 i362 max z10 i243
b11.norm2.bias min z-6 i101 max z4 i221
b11.rel_pos_h rn med=0.88 min=0.00(z-11,i26) max=1.07(z3,i14)|cn med=0.40 min=0.21(z-3,i6) max=1.58(z18,i4)
b11.rel_pos_w rn med=1.03 min=0.00(z-7,i26) max=1.62(z4,i13)|cn med=0.44 min=0.24(z-2,i85) max=1.76(z15,i90)
b11.rel_pos_t rn med=0.72 min=0.55(z-4,i3) max=1.56(z20,i7)|cn med=0.28 min=0.15(z-3,i90) max=0.89(z13,i10)
b11.qkv.w rn med=1.55 min=1.25(z-6,i513) max=2.11(z10,i802)|cn med=2.69 min=2.39(z-5,i357) max=4.23(z26,i381)
b11.qkv.bias min z-24 i322 max z20 i130
b11.project.0.w rn med=1.46 min=1.21(z-5,i59) max=4.95(z75,i101)|cn med=1.50 min=0.91(z-11,i130) max=1.76(z5,i315)
b11.project.0.bias min z-5 i276 max z20 i101
b11.pool_q.pool.w rn med=0.31 min=0.16(z-4,i56) max=1.03(z20,i34)
b11.pool_q.n.w min z-5 i72 max z7 i78
b11.pool_q.n.bias min z-12 i94 max z15 i77
b11.pool_k.pool.w rn med=0.31 min=0.13(z-4,i81) max=0.65(z7,i88)
b11.pool_k.n.w min z-4 i20 max z9 i34
b11.pool_k.n.bias min z-4 i49 max z5 i34
b11.pool_v.pool.w rn med=0.35 min=0.24(z-2,i46) max=1.09(z16,i34)
b11.pool_v.n.w min z-7 i34 max z3 i77
b11.pool_v.n.bias min z-12 i77 max z9 i57
b11.mlp.0.w rn med=1.64 min=1.28(z-5,i740) max=2.19(z8,i522)|cn med=3.28 min=2.14(z-17,i345) max=3.50(z3,i173)
b11.mlp.0.bias min z-6 i929 max z15 i84
b11.mlp.3.w rn med=4.08 min=3.33(z-7,i243) max=14.12(z93,i101)|cn med=2.00 min=1.40(z-4,i1297) max=3.38(z9,i672)
b11.mlp.3.bias min z-4 i96 max z47 i101
b12.norm1.w min z-11 i101 max z4 i226
b12.norm1.bias min z-21 i381 max z5 i276
b12.norm2.w min z-14 i323 max z9 i253
b12.norm2.bias min z-5 i101 max z4 i144
b12.rel_pos_h rn med=0.90 min=0.00(z-9,i26) max=1.15(z2,i13)|cn med=0.44 min=0.23(z-3,i33) max=1.30(z13,i95)
b12.rel_pos_w rn med=0.82 min=0.00(z-9,i26) max=1.39(z6,i13)|cn med=0.42 min=0.26(z-3,i86) max=1.21(z13,i95)
b12.rel_pos_t rn med=0.87 min=0.64(z-3,i11) max=1.22(z5,i0)|cn med=0.32 min=0.20(z-2,i18) max=0.83(z10,i72)
b12.qkv.w rn med=1.56 min=1.18(z-7,i5) max=2.11(z11,i677)|cn med=2.69 min=2.48(z-4,i276) max=4.65(z43,i381)
b12.qkv.bias min z-13 i698 max z34 i148
b12.project.0.w rn med=1.54 min=1.21(z-7,i243) max=5.23(z83,i101)|cn med=1.57 min=1.12(z-8,i52) max=2.05(z9,i33)
b12.project.0.bias min z-4 i95 max z17 i101
b12.pool_q.pool.w rn med=0.33 min=0.16(z-3,i40) max=1.68(z25,i52)
b12.pool_q.n.w min z-4 i66 max z11 i33
b12.pool_q.n.bias min z-3 i36 max z8 i6
b12.pool_k.pool.w rn med=0.34 min=0.14(z-4,i56) max=0.82(z8,i5)
b12.pool_k.n.w min z-4 i83 max z12 i52
b12.pool_k.n.bias min z-4 i61 max z5 i51
b12.pool_v.pool.w rn med=0.37 min=0.25(z-3,i2) max=1.06(z17,i52)
b12.pool_v.n.w min z-7 i52 max z3 i46
b12.pool_v.n.bias min z-50 i52 max z4 i57
b12.mlp.0.w rn med=1.66 min=1.33(z-6,i177) max=2.49(z14,i509)|cn med=3.34 min=1.92(z-22,i345) max=3.67(z5,i381)
b12.mlp.0.bias min z-6 i154 max z16 i509
b12.mlp.3.w rn med=4.07 min=3.32(z-8,i253) max=17.72(z150,i101)|cn med=2.04 min=1.36(z-4,i468) max=3.43(z8,i1488)
b12.mlp.3.bias min z-5 i96 max z52 i101
b13.norm1.w min z-10 i101 max z4 i276
b13.norm1.bias min z-25 i381 max z6 i276
b13.norm2.w min z-14 i362 max z6 i144
b13.norm2.bias min z-8 i101 max z5 i206
b13.rel_pos_h rn med=0.87 min=0.00(z-16,i26) max=1.03(z3,i4)|cn med=0.43 min=0.24(z-3,i5) max=0.81(z7,i13)
b13.rel_pos_w rn med=0.83 min=0.00(z-8,i26) max=1.24(z4,i1)|cn med=0.40 min=0.26(z-2,i55) max=0.78(z5,i77)
b13.rel_pos_t rn med=0.82 min=0.57(z-3,i4) max=1.29(z5,i7)|cn med=0.32 min=0.14(z-3,i8) max=0.63(z5,i22)
b13.qkv.w rn med=1.56 min=1.08(z-9,i282) max=2.10(z10,i262)|cn med=2.72 min=2.39(z-7,i276) max=4.87(z46,i381)
b13.qkv.bias min z-17 i378 max z36 i358
b13.project.0.w rn med=1.56 min=1.32(z-5,i243) max=6.09(z103,i101)|cn med=1.59 min=1.03(z-9,i262) max=2.05(z7,i140)
b13.project.0.bias min z-10 i276 max z17 i101
b13.pool_q.pool.w rn med=0.33 min=0.15(z-3,i16) max=1.36(z18,i70)
b13.pool_q.n.w min z-4 i28 max z5 i52
b13.pool_q.n.bias min z-11 i70 max z4 i89
b13.pool_k.pool.w rn med=0.32 min=0.18(z-2,i22) max=0.67(z4,i31)
b13.pool_k.n.w min z-3 i32 max z11 i70
b13.pool_k.n.bias min z-4 i79 max z4 i16
b13.pool_v.pool.w rn med=0.38 min=0.25(z-4,i40) max=1.00(z18,i70)
b13.pool_v.n.w min z-10 i70 max z2 i79
b13.pool_v.n.bias min z-32 i70 max z3 i52
b13.mlp.0.w rn med=1.68 min=1.34(z-7,i579) max=2.35(z13,i188)|cn med=3.37 min=2.51(z-14,i345) max=3.79(z7,i381)
b13.mlp.0.bias min z-11 i1103 max z15 i1317
b13.mlp.3.w rn med=3.98 min=3.35(z-7,i49) max=17.55(z146,i101)|cn med=2.00 min=1.46(z-4,i527) max=3.07(z8,i188)
b13.mlp.3.bias min z-5 i94 max z19 i101
b14.norm1.w min z-15 i101 max z5 i131
b14.norm1.bias min z-26 i381 max z6 i62
b14.norm2.w min z-3 i541 max z2 i347
b14.norm2.bias min z-7 i587 max z13 i378
b14.rel_pos_h rn med=0.96 min=0.00(z-14,i26) max=1.32(z5,i25)|cn med=0.37 min=0.11(z-4,i7) max=1.62(z19,i51)
b14.rel_pos_w rn med=0.92 min=0.00(z-9,i26) max=1.35(z4,i13)|cn med=0.36 min=0.16(z-2,i66) max=1.51(z13,i43)
b14.rel_pos_t rn med=0.84 min=0.73(z-1,i11) max=1.48(z7,i7)|cn med=0.29 min=0.18(z-2,i83) max=0.93(z9,i81)
b14.qkv.w rn med=1.56 min=1.21(z-6,i143) max=2.66(z19,i148)|cn med=3.85 min=3.50(z-7,i8) max=5.22(z27,i381)
b14.qkv.bias min z-14 i631 max z15 i41
b14.project.0.w rn med=2.02 min=1.65(z-5,i724) max=5.92(z58,i378)|cn med=2.03 min=1.35(z-11,i420) max=3.27(z20,i335)
b14.project.0.bias min z-65 i378 max z6 i74
b14.pool_q.pool.w rn med=0.19 min=0.10(z-2,i60) max=1.76(z33,i20)
b14.pool_q.n.w min z-3 i66 max z6 i47
b14.pool_q.n.bias min z-20 i66 max z26 i7
b14.pool_k.pool.w rn med=0.29 min=0.17(z-3,i4) max=0.71(z10,i40)
b14.pool_k.n.w min z-7 i61 max z19 i36
b14.pool_k.n.bias min z-3 i14 max z4 i29
b14.pool_v.pool.w rn med=0.34 min=0.28(z-3,i85) max=1.07(z32,i36)
b14.pool_v.n.w min z-9 i36 max z3 i74
b14.pool_v.n.bias min z-11 i7 max z9 i37
b14.mlp.0.w rn med=2.15 min=1.75(z-4,i2828) max=3.20(z11,i2397)|cn med=4.46 min=3.08(z-7,i563) max=5.21(z4,i378)
b14.mlp.0.bias min z-5 i1640 max z4 i123
b14.mlp.3.w rn med=4.91 min=4.43(z-6,i510) max=14.38(z112,i378)|cn med=2.44 min=1.78(z-4,i2828) max=4.76(z14,i2397)
b14.mlp.3.bias min z-92 i378 max z9 i732
b14.project.w rn med=1.50 min=1.31(z-4,i690) max=6.30(z96,i378)|cn med=2.14 min=1.88(z-6,i345) max=4.18(z43,i101)
b14.project.bias min z-56 i378 max z14 i732
b15.norm1.w min z-4 i457 max z5 i755
b15.norm1.bias min z-11 i510 max z16 i378
b15.norm2.w min z-4 i26 max z4 i665
b15.norm2.bias min z-5 i734 max z15 i378
b15.rel_pos_h rn med=0.00 min=0.00(z-3,i6) max=0.00(z3,i9)|cn med=0.00 min=0.00(z-3,i78) max=0.00(z4,i48)
b15.rel_pos_w rn med=0.00 min=0.00(z-3,i0) max=0.00(z4,i2)|cn med=0.00 min=0.00(z-2,i92) max=0.00(z4,i72)
b15.rel_pos_t rn med=0.00 min=0.00(z-2,i8) max=0.00(z2,i0)|cn med=0.00 min=0.00(z-4,i42) max=0.00(z4,i39)
b15.qkv.w rn med=2.16 min=1.68(z-5,i756) max=3.46(z15,i523)|cn med=3.82 min=2.42(z-26,i383) max=4.82(z19,i378)
b15.qkv.bias min z-11 i1488 max z9 i1392
b15.project.0.w rn med=2.13 min=1.86(z-5,i518) max=6.75(z91,i378)|cn med=2.15 min=1.12(z-17,i285) max=2.45(z5,i671)
b15.project.0.bias min z-63 i378 max z5 i353
b15.pool_q.pool.w rn med=0.00 min=0.00(z-2,i77) max=0.00(z4,i45)
b15.pool_q.n.w min z-5 i64 max z2 i95
b15.pool_q.n.bias min z-10 i23 max z8 i91
b15.pool_k.pool.w rn med=0.35 min=0.16(z-3,i6) max=0.68(z5,i84)
b15.pool_k.n.w min z-5 i52 max z5 i23
b15.pool_k.n.bias min z-3 i36 max z3 i11
b15.pool_v.pool.w rn med=0.38 min=0.28(z-3,i76) max=0.87(z15,i64)
b15.pool_v.n.w min z-7 i93 max z2 i32
b15.pool_v.n.bias min z-5 i12 max z4 i83
b15.mlp.0.w rn med=2.18 min=1.62(z-6,i2091) max=2.69(z6,i1949)|cn med=4.54 min=2.85(z-14,i512) max=6.49(z16,i378)
b15.mlp.0.bias min z-2 i1244 max z4 i1589
b15.mlp.3.w rn med=5.01 min=4.67(z-4,i135) max=18.83(z166,i378)|cn med=2.45 min=1.85(z-4,i2073) max=5.10(z16,i1425)
b15.mlp.3.bias min z-106 i378 max z6 i732
norm.w min z-16 i378 max z4 i115
norm.bias min z-5 i74 max z12 i378
head.1.w rn med=1.32 min=0.87(z-7,i135) max=1.65(z5,i483)|cn med=1.07 min=0.92(z-5,i471) max=1.55(z14,i378)
head.1.bias min z-4 i424 max z4 i185
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for b in range(16):
    for ax in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{ax}'].astype(np.float64)
        rn=np.linalg.norm(R,axis=1)
        d=np.linalg.norm(np.diff(R,axis=0),axis=1)
        # smoothness ratio: mean ||diff|| / (sqrt2*mean norm)
        nzr=(rn>1e-3).sum()
        sm=d[:max(nzr-1,1)].mean()/(np.sqrt(2)*rn[:max(nzr,1)].mean()+1e-30)
        print(b,ax,R.shape,'nonzero rows',nzr,'exact zeros',(R==0).sum(),'smooth ratio %.3f'%sm, 'tail rownorms',rn[-8:] if ax!='t' else rn)
```

<details><summary>Sandbox output of code run 3 (6,294 characters)</summary>

```
0 h (111, 96) nonzero rows 104 exact zeros 0 smooth ratio 1.017 tail rownorms [1.22 0.   0.   0.   0.   0.   0.   0.  ]
0 w (111, 96) nonzero rows 104 exact zeros 0 smooth ratio 1.024 tail rownorms [1.135 0.    0.    0.    0.    0.    0.    0.   ]
0 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
1 h (55, 96) nonzero rows 54 exact zeros 0 smooth ratio 0.770 tail rownorms [0.779 0.652 0.874 0.662 0.721 0.674 1.001 0.   ]
1 w (55, 96) nonzero rows 54 exact zeros 0 smooth ratio 0.796 tail rownorms [0.748 0.618 0.796 0.728 0.766 0.879 0.752 0.   ]
1 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
2 h (55, 96) nonzero rows 52 exact zeros 0 smooth ratio 0.894 tail rownorms [1.287 0.928 0.796 1.045 1.274 0.    0.    0.   ]
2 w (55, 96) nonzero rows 52 exact zeros 0 smooth ratio 0.905 tail rownorms [1.074 0.909 0.833 1.007 1.17  0.    0.    0.   ]
2 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
3 h (27, 96) nonzero rows 27 exact zeros 0 smooth ratio 0.454 tail rownorms [1.604 1.806 1.902 1.982 1.784 1.688 1.742 1.41 ]
3 w (27, 96) nonzero rows 27 exact zeros 0 smooth ratio 0.520 tail rownorms [1.299 1.326 1.21  1.159 1.124 1.286 1.212 1.292]
3 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
4 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.670 tail rownorms [1.044 1.025 1.038 1.176 1.273 1.109 1.037 0.   ]
4 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.591 tail rownorms [0.893 1.025 0.781 0.962 1.01  1.065 1.09  0.   ]
4 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
5 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.461 tail rownorms [1.741 1.796 1.994 1.688 1.788 1.683 1.718 0.   ]
5 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.561 tail rownorms [1.431 1.329 1.274 1.22  1.176 1.045 1.327 0.   ]
5 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
6 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.506 tail rownorms [1.475 1.429 1.475 1.285 1.276 1.35  1.367 0.   ]
6 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.507 tail rownorms [1.208 1.233 1.066 1.217 1.23  1.349 1.256 0.   ]
6 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
7 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.461 tail rownorms [1.289 1.342 1.304 1.364 1.372 1.288 1.411 0.   ]
7 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.465 tail rownorms [1.452 1.458 1.241 1.449 1.407 1.349 1.224 0.   ]
7 t (15, 96) nonzero rows 0 exact zeros 1440 smooth ratio 0.000 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
8 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.466 tail rownorms [1.077 1.37  1.493 1.573 1.432 1.524 1.647 0.   ]
8 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.494 tail rownorms [1.262 1.31  1.017 1.334 1.201 1.182 1.212 0.   ]
8 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.668 tail rownorms [0.798 0.828 0.897 0.858 0.856 1.112 1.3   1.441 1.184 0.88  0.888 0.919 0.95  0.97  0.894]
9 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.560 tail rownorms [1.089 1.092 1.065 1.088 1.231 1.253 1.303 0.   ]
9 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.539 tail rownorms [1.061 1.095 1.123 1.16  1.174 1.245 1.27  0.   ]
9 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.573 tail rownorms [1.005 1.078 1.05  1.05  1.056 0.92  1.058 1.495 0.992 1.05  1.07  1.145 1.133 1.071 1.093]
10 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.562 tail rownorms [1.148 1.068 1.047 1.251 1.157 1.278 1.457 0.   ]
10 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.598 tail rownorms [0.955 1.193 1.303 1.319 1.595 1.374 1.657 0.   ]
10 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.681 tail rownorms [1.081 1.009 0.957 0.968 0.934 0.863 0.995 1.259 0.793 0.782 0.779 0.869 1.029 0.991 0.959]
11 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.713 tail rownorms [0.684 0.807 0.795 0.764 0.87  0.749 0.938 0.   ]
11 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.551 tail rownorms [0.81  0.905 1.028 1.004 1.105 1.306 1.169 0.   ]
11 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.808 tail rownorms [0.759 0.731 0.683 0.554 0.654 0.718 0.953 1.558 0.935 0.691 0.693 0.716 0.712 0.939 0.594]
12 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.762 tail rownorms [0.803 0.825 0.922 0.727 0.833 0.918 0.999 0.   ]
12 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.732 tail rownorms [0.841 0.848 1.002 0.809 0.937 0.711 1.    0.   ]
12 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.890 tail rownorms [1.221 0.889 0.897 0.837 0.869 0.847 0.928 1.141 0.712 0.682 0.711 0.636 0.791 0.872 1.047]
13 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.822 tail rownorms [0.928 0.829 0.965 0.878 0.932 0.841 0.983 0.   ]
13 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.778 tail rownorms [0.725 0.722 1.014 0.76  0.83  0.806 0.958 0.   ]
13 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.854 tail rownorms [0.816 0.831 0.732 0.73  0.574 0.689 1.015 1.292 0.939 0.769 0.721 0.729 0.828 0.835 0.967]
14 h (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.630 tail rownorms [1.115 0.977 1.    0.914 0.993 1.    1.319 0.   ]
14 w (27, 96) nonzero rows 26 exact zeros 0 smooth ratio 0.671 tail rownorms [0.818 0.836 0.869 0.712 1.134 1.02  1.354 0.   ]
14 t (15, 96) nonzero rows 15 exact zeros 0 smooth ratio 0.843 tail rownorms [0.956 0.778 0.777 0.839 0.754 0.845 0.911 1.477 0.964 0.759 0.759 0.732 0.939 0.982 0.883]
15 h (13, 96) nonzero rows 0 exact zeros 0 smooth ratio 0.940 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0.]
15 w (13, 96) nonzero rows 0 exact zeros 0 smooth ratio 0.959 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0.]
15 t (15, 96) nonzero rows 0 exact zeros 0 smooth ratio 0.867 tail rownorms [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
```

</details>

### Turn 4 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def sp(a,b): return spearmanr(a,b)[0]
print("MLP hidden-unit consistency: corr(rownorm mlp0, colnorm mlp3), corr(bias, colnorm mlp3), corr(bias,rownorm)")
for b in range(16):
    A=W[f'blocks.{b}.mlp.0.weight'].astype(np.float64); bb=W[f'blocks.{b}.mlp.0.bias'].astype(np.float64); C=W[f'blocks.{b}.mlp.3.weight'].astype(np.float64)
    rn=np.linalg.norm(A,axis=1); cn=np.linalg.norm(C,axis=0)
    print(b, '%.3f %.3f %.3f'%(sp(rn,cn), sp(bb,cn), sp(bb,rn)), ' mean cos of rows->? ', 'frac bias>0 %.3f'%(bb>0).mean())
```

<details><summary>Sandbox output of code run 4 (1,104 characters)</summary>

```
MLP hidden-unit consistency: corr(rownorm mlp0, colnorm mlp3), corr(bias, colnorm mlp3), corr(bias,rownorm)
0 0.729 -0.537 -0.407  mean cos of rows->?  frac bias>0 0.021
1 0.348 -0.091 -0.387  mean cos of rows->?  frac bias>0 0.000
2 0.852 -0.627 -0.668  mean cos of rows->?  frac bias>0 0.005
3 0.257 -0.459 -0.583  mean cos of rows->?  frac bias>0 0.000
4 0.320 -0.300 -0.581  mean cos of rows->?  frac bias>0 0.000
5 0.387 -0.405 -0.428  mean cos of rows->?  frac bias>0 0.001
6 0.410 -0.315 -0.209  mean cos of rows->?  frac bias>0 0.002
7 0.540 -0.306 -0.138  mean cos of rows->?  frac bias>0 0.005
8 0.638 -0.323 -0.116  mean cos of rows->?  frac bias>0 0.007
9 0.628 -0.275 -0.004  mean cos of rows->?  frac bias>0 0.003
10 0.634 -0.378 -0.141  mean cos of rows->?  frac bias>0 0.008
11 0.590 -0.289 -0.061  mean cos of rows->?  frac bias>0 0.007
12 0.523 -0.312 -0.178  mean cos of rows->?  frac bias>0 0.004
13 0.409 -0.277 -0.070  mean cos of rows->?  frac bias>0 0.003
14 0.367 -0.435 0.083  mean cos of rows->?  frac bias>0 0.000
15 0.317 -0.379 0.072  mean cos of rows->?  frac bias>0 0.002
```

</details>

### Turn 5 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def sp(a,b): return spearmanr(a,b)[0]
hdr=None
for b in range(16):
    p=f'blocks.{b}.attn.'
    Q=W[p+'qkv.weight'].astype(np.float64); dout=Q.shape[0]//3; H=dout//96
    Q=Q.reshape(3,H,96,-1)
    qb=W[p+'qkv.bias'].astype(np.float64).reshape(3,H,96)
    rn=np.linalg.norm(Q,axis=-1)  # 3,H,96
    qn,kn,vn=rn.mean(1)
    g={x:np.abs(W[p+f'pool_{x}.norm_act.0.weight'].astype(np.float64)) for x in 'qkv'}
    c={x:np.linalg.norm(W[p+f'pool_{x}.pool.weight'].astype(np.float64).reshape(96,-1),axis=1) for x in 'qkv'}
    r={x:np.linalg.norm(W[p+f'rel_pos_{x}'].astype(np.float64),axis=0) for x in 'hwt'}
    P=W[p+'project.0.weight'].astype(np.float64)
    pn=np.linalg.norm(P,axis=0).reshape(H,96).mean(0)
    pairs={'gq-gk':(g['q'],g['k']),'gq-rh':(g['q'],r['h']),'gq-rw':(g['q'],r['w']),'gq-rt':(g['q'],r['t']),'rh-rw':(r['h'],r['w']),'rh-rt':(r['h'],r['t']),
           'gv-pn':(g['v'],pn),'cq-ck':(c['q'],c['k']),'cq-gq':(c['q'],g['q']),'ck-gk':(c['k'],g['k']),'cv-gv':(c['v'],g['v']),'qn-kn':(qn,kn),'qn-gq':(qn,g['q']),'kn-gk':(kn,g['k']),'vn-gv':(vn,g['v']),'vn-pn':(vn,pn),'cq-rh':(c['q'],r['h']),'qn-rh':(qn,r['h'])}
    if hdr is None:
        hdr=list(pairs.keys()); print('blk H '+' '.join('%6s'%h for h in hdr))
    vals=[]
    for h in hdr:
        a,bv=pairs[h]
        vals.append(sp(a,bv) if a.std()>0 and bv.std()>0 else np.nan)
    print('%2d %d '%(b,H)+' '.join('%6.2f'%v for v in vals))
```

<details><summary>Sandbox output of code run 5 (2,228 characters)</summary>

```
blk H  gq-gk  gq-rh  gq-rw  gq-rt  rh-rw  rh-rt  gv-pn  cq-ck  cq-gq  ck-gk  cv-gv  qn-kn  qn-gq  kn-gk  vn-gv  vn-pn  cq-rh  qn-rh
 0 1  -0.36  -0.46  -0.58    nan   0.71    nan  -0.09  -0.18  -0.45  -0.08  -0.45   0.13  -0.14  -0.15  -0.54   0.28   0.25   0.33
 1 2   0.26  -0.10  -0.05    nan   0.30    nan  -0.21   0.00  -0.26  -0.04  -0.46   0.01  -0.03  -0.11  -0.64   0.19  -0.25  -0.02
 2 2  -0.61  -0.55  -0.35    nan   0.51    nan  -0.18  -0.04  -0.13  -0.14   0.15  -0.08   0.05   0.29  -0.06   0.02  -0.23  -0.05
 3 4   0.20  -0.44  -0.07    nan   0.42    nan  -0.24   0.13  -0.10  -0.15  -0.66  -0.17  -0.43  -0.23  -0.56  -0.02  -0.26   0.19
 4 4  -0.44  -0.34  -0.11    nan   0.18    nan  -0.50   0.38  -0.19   0.15  -0.09   0.32  -0.13   0.41  -0.47   0.10  -0.26  -0.26
 5 4  -0.39  -0.38  -0.38    nan   0.38    nan  -0.38   0.41   0.12   0.19  -0.43   0.41  -0.02   0.40  -0.23   0.14  -0.28  -0.16
 6 4  -0.38  -0.51  -0.43    nan   0.39    nan  -0.38  -0.07   0.17   0.26  -0.29   0.00   0.26   0.25  -0.20  -0.08  -0.21  -0.18
 7 4  -0.62  -0.38  -0.41    nan   0.53    nan  -0.43   0.01   0.14   0.03  -0.41  -0.08   0.26   0.18  -0.19   0.17  -0.26  -0.18
 8 4  -0.37  -0.23  -0.06  -0.22   0.16   0.21  -0.11  -0.17   0.16   0.38  -0.26  -0.11   0.27   0.14  -0.33   0.05  -0.22  -0.25
 9 4  -0.29  -0.19  -0.30  -0.29   0.09   0.02  -0.23   0.06  -0.18   0.28  -0.46  -0.34   0.25   0.49  -0.15   0.32  -0.11  -0.02
10 4  -0.54  -0.13  -0.39  -0.50   0.31   0.04  -0.17   0.15  -0.29   0.31   0.02  -0.28   0.21   0.39   0.11   0.42  -0.06  -0.20
11 4  -0.37  -0.17  -0.12  -0.25   0.20   0.10  -0.23   0.08  -0.30   0.26  -0.45  -0.13   0.16   0.17  -0.29   0.49  -0.06  -0.04
12 4  -0.22  -0.10   0.08   0.07   0.46   0.15  -0.01   0.09  -0.15  -0.14  -0.03  -0.03  -0.12  -0.07   0.09   0.70   0.04  -0.04
13 4   0.17   0.01  -0.18  -0.16   0.18   0.26  -0.17   0.25  -0.54  -0.19  -0.02   0.13  -0.28  -0.31  -0.10   0.52   0.06   0.16
14 8  -0.20   0.05   0.09  -0.07   0.62   0.57  -0.30   0.35  -0.64  -0.08  -0.77   0.09   0.00  -0.10  -0.86   0.22   0.10   0.01
15 8   0.73  -0.07  -0.17   0.01   0.08   0.01  -0.41  -0.06   0.04  -0.28  -0.72   0.53  -0.30  -0.70  -0.58   0.54  -0.08  -0.06
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def tstats(K):
    # K: (C, T=3, ...) -> energy per t-slice fraction, temporal-mean energy fraction, antisym fraction
    K=K.astype(np.float64); C=K.shape[0]
    K=K.reshape(C,3,-1)
    e=(K**2).sum(-1)  # C,3
    tot=e.sum(1,keepdims=True)+1e-30
    mean=K.mean(1,keepdims=True)
    dc=(3*(mean**2).sum(-1))[:,0]/tot[:,0]
    anti=((K[:,0]-K[:,2])**2).sum(-1)/2/tot[:,0]
    return (e/tot).mean(0), dc.mean(), anti.mean(), e.sum(0)
cp=W['conv_proj.weight']
# conv_proj: (96,3,3,7,7) = out, in(rgb), t, h, w
K=np.transpose(cp,(0,2,1,3,4))  # out,t,in,h,w
print('conv_proj', tstats(K))
# rgb structure
Kc=cp.astype(np.float64).reshape(96,3,-1)
e=(Kc**2).sum(-1); print('rgb energy', e.sum(0)); 
m=Kc.mean(1,keepdims=True); print('gray frac', (3*(m**2).sum(-1)[:,0]).sum()/e.sum())
# correlations between rgb channels
for i in range(3):
    for j in range(i+1,3):
        print('rgb cos',i,j,(Kc[:,i]*Kc[:,j]).sum()/np.sqrt((Kc[:,i]**2).sum()*(Kc[:,j]**2).sum()))
# temporal slices cos
Kt=K.astype(np.float64).reshape(96,3,-1)
for i in range(3):
    for j in range(i+1,3):
        print('t cos',i,j,(Kt[:,i]*Kt[:,j]).sum()/np.sqrt((Kt[:,i]**2).sum()*(Kt[:,j]**2).sum()))
for b in range(16):
    for x in 'qkv':
        K=W[f'blocks.{b}.attn.pool_{x}.pool.weight'][:,0]
        fr,dc,anti,e=tstats(K)
        Ks=K.astype(np.float64)
        # spatial: center weight frac, h-slices, w-slices
        eh=(Ks**2).sum((0,1,3)); ew=(Ks**2).sum((0,1,2))
        cen=(Ks[:,1,1,1]**2).sum()/(Ks**2).sum()
        print(b,x,'t-frac',fr,'dc %.3f anti %.3f'%(dc,anti),'h-frac',eh/eh.sum(),'w-frac',ew/ew.sum(),'center %.3f'%cen, 'mean center %.3f'%Ks[:,1,1,1].mean(), 'sum mean %.3f'%Ks.sum((1,2,3)).mean())
```

<details><summary>Sandbox output of code run 6 (7,692 characters)</summary>

```
conv_proj (array([0.061, 0.213, 0.726]), np.float64(0.41371751933064466), np.float64(0.37663645701109044), array([ 11.431,  41.821, 149.878]))
rgb energy [62.313 80.67  60.148]
gray frac 0.7195984280575434
rgb cos 0 1 0.5655499059843277
rgb cos 0 2 0.4825978380044791
rgb cos 1 2 0.6898211947883172
t cos 0 1 0.15714900980344002
t cos 0 2 0.06806401408496995
t cos 1 2 0.19546100948441672
0 q t-frac [0.106 0.816 0.078] dc 0.423 anti 0.060 h-frac [0.166 0.581 0.253] w-frac [0.168 0.545 0.286] center 0.229 mean center 0.011 sum mean -0.020
0 k t-frac [0.703 0.159 0.138] dc 0.455 anti 0.360 h-frac [0.525 0.292 0.183] w-frac [0.548 0.282 0.17 ] center 0.009 mean center -0.010 sum mean -0.120
0 v t-frac [0.778 0.127 0.096] dc 0.481 anti 0.377 h-frac [0.599 0.255 0.146] w-frac [0.642 0.217 0.141] center 0.007 mean center 0.002 sum mean 0.101
1 q t-frac [0.15  0.696 0.155] dc 0.356 anti 0.139 h-frac [0.234 0.459 0.307] w-frac [0.237 0.449 0.315] center 0.170 mean center 0.009 sum mean 0.017
1 k t-frac [0.26 0.48 0.26] dc 0.537 anti 0.161 h-frac [0.281 0.287 0.432] w-frac [0.307 0.289 0.404] center 0.040 mean center -0.007 sum mean -0.106
1 v t-frac [0.16 0.67 0.17] dc 0.371 anti 0.156 h-frac [0.298 0.262 0.44 ] w-frac [0.3   0.278 0.422] center 0.044 mean center 0.000 sum mean -0.049
2 q t-frac [0.122 0.715 0.164] dc 0.500 anti 0.076 h-frac [0.18  0.577 0.244] w-frac [0.182 0.564 0.254] center 0.197 mean center -0.002 sum mean 0.046
2 k t-frac [0.248 0.492 0.26 ] dc 0.526 anti 0.126 h-frac [0.301 0.284 0.415] w-frac [0.288 0.288 0.424] center 0.047 mean center 0.012 sum mean 0.090
2 v t-frac [0.162 0.673 0.164] dc 0.498 anti 0.088 h-frac [0.319 0.226 0.455] w-frac [0.302 0.227 0.471] center 0.027 mean center -0.007 sum mean -0.051
3 q t-frac [0.114 0.781 0.105] dc 0.369 anti 0.068 h-frac [0.268 0.387 0.345] w-frac [0.25  0.423 0.326] center 0.155 mean center -0.005 sum mean -0.002
3 k t-frac [0.119 0.744 0.137] dc 0.577 anti 0.070 h-frac [0.094 0.321 0.586] w-frac [0.09  0.321 0.589] center 0.091 mean center 0.009 sum mean 0.111
3 v t-frac [0.08  0.831 0.09 ] dc 0.393 anti 0.045 h-frac [0.131 0.32  0.549] w-frac [0.122 0.338 0.54 ] center 0.093 mean center -0.001 sum mean 0.023
4 q t-frac [0.094 0.812 0.094] dc 0.514 anti 0.037 h-frac [0.115 0.732 0.153] w-frac [0.104 0.77  0.126] center 0.542 mean center -0.002 sum mean 0.060
4 k t-frac [0.151 0.716 0.133] dc 0.563 anti 0.068 h-frac [0.191 0.511 0.298] w-frac [0.139 0.532 0.329] center 0.282 mean center 0.025 sum mean 0.108
4 v t-frac [0.083 0.837 0.08 ] dc 0.396 anti 0.035 h-frac [0.177 0.485 0.338] w-frac [0.131 0.503 0.366] center 0.236 mean center 0.008 sum mean -0.001
5 q t-frac [0.086 0.824 0.09 ] dc 0.462 anti 0.049 h-frac [0.116 0.747 0.137] w-frac [0.1   0.803 0.097] center 0.604 mean center -0.031 sum mean 0.030
5 k t-frac [0.139 0.712 0.149] dc 0.539 anti 0.087 h-frac [0.136 0.215 0.649] w-frac [0.098 0.183 0.72 ] center 0.020 mean center -0.001 sum mean -0.010
5 v t-frac [0.078 0.854 0.068] dc 0.430 anti 0.032 h-frac [0.171 0.242 0.586] w-frac [0.13  0.203 0.668] center 0.036 mean center -0.004 sum mean 0.014
6 q t-frac [0.095 0.817 0.088] dc 0.503 anti 0.036 h-frac [0.151 0.685 0.165] w-frac [0.137 0.735 0.128] center 0.506 mean center 0.018 sum mean 0.049
6 k t-frac [0.172 0.655 0.173] dc 0.482 anti 0.126 h-frac [0.196 0.385 0.419] w-frac [0.241 0.508 0.252] center 0.166 mean center -0.018 sum mean -0.061
6 v t-frac [0.098 0.806 0.096] dc 0.394 anti 0.061 h-frac [0.196 0.354 0.45 ] w-frac [0.187 0.558 0.255] center 0.168 mean center 0.016 sum mean 0.030
7 q t-frac [0.077 0.844 0.08 ] dc 0.462 anti 0.038 h-frac [0.141 0.715 0.144] w-frac [0.123 0.755 0.122] center 0.546 mean center 0.017 sum mean 0.099
7 k t-frac [0.132 0.739 0.129] dc 0.528 anti 0.065 h-frac [0.247 0.336 0.417] w-frac [0.139 0.343 0.518] center 0.099 mean center 0.016 sum mean 0.098
7 v t-frac [0.078 0.843 0.079] dc 0.435 anti 0.026 h-frac [0.19  0.304 0.505] w-frac [0.098 0.393 0.509] center 0.101 mean center 0.007 sum mean 0.046
8 q t-frac [0.096 0.808 0.095] dc 0.492 anti 0.052 h-frac [0.16  0.672 0.168] w-frac [0.129 0.734 0.137] center 0.514 mean center -0.037 sum mean -0.017
8 k t-frac [0.133 0.732 0.136] dc 0.509 anti 0.070 h-frac [0.32  0.431 0.249] w-frac [0.148 0.363 0.489] center 0.138 mean center -0.003 sum mean 0.001
8 v t-frac [0.085 0.831 0.084] dc 0.372 anti 0.041 h-frac [0.313 0.396 0.291] w-frac [0.082 0.42  0.498] center 0.139 mean center -0.011 sum mean -0.006
9 q t-frac [0.121 0.762 0.117] dc 0.516 anti 0.055 h-frac [0.179 0.61  0.211] w-frac [0.149 0.699 0.151] center 0.458 mean center -0.016 sum mean -0.011
9 k t-frac [0.177 0.67  0.153] dc 0.566 anti 0.062 h-frac [0.166 0.353 0.481] w-frac [0.127 0.361 0.513] center 0.101 mean center 0.008 sum mean 0.106
9 v t-frac [0.108 0.809 0.083] dc 0.393 anti 0.027 h-frac [0.148 0.334 0.519] w-frac [0.085 0.404 0.511] center 0.113 mean center 0.025 sum mean 0.129
10 q t-frac [0.142 0.721 0.137] dc 0.536 anti 0.061 h-frac [0.18  0.587 0.234] w-frac [0.161 0.674 0.166] center 0.433 mean center -0.021 sum mean 0.072
10 k t-frac [0.305 0.547 0.147] dc 0.501 anti 0.131 h-frac [0.377 0.385 0.238] w-frac [0.15  0.378 0.473] center 0.097 mean center 0.007 sum mean 0.106
10 v t-frac [0.241 0.659 0.1  ] dc 0.387 anti 0.135 h-frac [0.366 0.369 0.265] w-frac [0.101 0.43  0.469] center 0.101 mean center -0.013 sum mean -0.002
11 q t-frac [0.21  0.607 0.183] dc 0.598 anti 0.087 h-frac [0.236 0.492 0.272] w-frac [0.207 0.602 0.191] center 0.283 mean center 0.015 sum mean -0.000
11 k t-frac [0.18  0.611 0.209] dc 0.493 anti 0.104 h-frac [0.198 0.412 0.39 ] w-frac [0.139 0.392 0.468] center 0.128 mean center 0.005 sum mean -0.035
11 v t-frac [0.113 0.727 0.16 ] dc 0.356 anti 0.103 h-frac [0.227 0.377 0.397] w-frac [0.105 0.415 0.481] center 0.135 mean center -0.038 sum mean -0.167
12 q t-frac [0.262 0.485 0.252] dc 0.602 anti 0.135 h-frac [0.296 0.412 0.292] w-frac [0.259 0.508 0.233] center 0.172 mean center 0.018 sum mean -0.091
12 k t-frac [0.384 0.476 0.14 ] dc 0.421 anti 0.216 h-frac [0.202 0.35  0.448] w-frac [0.126 0.408 0.466] center 0.076 mean center -0.005 sum mean -0.036
12 v t-frac [0.309 0.594 0.097] dc 0.381 anti 0.195 h-frac [0.207 0.365 0.428] w-frac [0.095 0.449 0.456] center 0.091 mean center -0.020 sum mean 0.011
13 q t-frac [0.298 0.435 0.268] dc 0.579 anti 0.182 h-frac [0.283 0.397 0.32 ] w-frac [0.227 0.542 0.231] center 0.137 mean center 0.016 sum mean -0.095
13 k t-frac [0.291 0.427 0.282] dc 0.388 anti 0.296 h-frac [0.154 0.409 0.437] w-frac [0.107 0.417 0.475] center 0.082 mean center 0.017 sum mean -0.045
13 v t-frac [0.273 0.448 0.279] dc 0.281 anti 0.373 h-frac [0.139 0.444 0.417] w-frac [0.076 0.462 0.462] center 0.108 mean center -0.020 sum mean -0.026
14 q t-frac [0.286 0.454 0.261] dc 0.529 anti 0.190 h-frac [0.169 0.489 0.342] w-frac [0.15  0.508 0.342] center 0.242 mean center 0.040 sum mean 0.245
14 k t-frac [0.144 0.65  0.206] dc 0.502 anti 0.132 h-frac [0.222 0.509 0.269] w-frac [0.11 0.76 0.13] center 0.303 mean center 0.013 sum mean -0.067
14 v t-frac [0.101 0.757 0.142] dc 0.434 anti 0.136 h-frac [0.184 0.564 0.253] w-frac [0.058 0.857 0.086] center 0.397 mean center 0.026 sum mean 0.018
15 q t-frac [0.334 0.33  0.337] dc 0.344 anti 0.335 h-frac [0.327 0.334 0.339] w-frac [0.317 0.341 0.342] center 0.038 mean center -0.000 sum mean 0.000
15 k t-frac [0.326 0.366 0.309] dc 0.463 anti 0.341 h-frac [0.191 0.436 0.373] w-frac [0.186 0.543 0.271] center 0.126 mean center 0.031 sum mean 0.036
15 v t-frac [0.321 0.364 0.315] dc 0.473 anti 0.363 h-frac [0.224 0.418 0.359] w-frac [0.183 0.561 0.256] center 0.110 mean center -0.062 sum mean -0.004
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for b in [0,1,2,3,5]:
    for x in 'qkv':
        K=W[f'blocks.{b}.attn.pool_{x}.pool.weight'][:,0].astype(np.float64)
        E=(K**2).sum(0); E/=E.sum()
        print(b,x,'energy map (t rows; each 3x3 flattened)'); print(E.reshape(3,9))
        am=np.abs(K).reshape(96,-1).argmax(1)
        print('  argmax hist',np.bincount(am,minlength=27))
        print('  mean kernel', K.mean(0).reshape(3,9))
```

<details><summary>Sandbox output of code run 7 (7,890 characters)</summary>

```
0 q energy map (t rows; each 3x3 flattened)
[[0.003 0.009 0.007 0.005 0.062 0.014 0.006 0.01  0.008]
 [0.027 0.07  0.034 0.075 0.229 0.142 0.039 0.106 0.064]
 [0.005 0.007 0.004 0.004 0.044 0.006 0.005 0.008 0.007]]
  argmax hist [ 0  0  0  0  6  0  0  0  0  1  7  1  6 38 15  3  9  7  0  0  0  0  3  0  0  0  0]
  mean kernel [[ 0.001  0.002 -0.004 -0.001 -0.001 -0.006 -0.002 -0.007  0.002]
 [-0.002 -0.002  0.     0.005  0.011  0.001 -0.011 -0.014 -0.003]
 [ 0.003  0.001 -0.002  0.004  0.016  0.002 -0.004 -0.006 -0.005]]
0 k energy map (t rows; each 3x3 flattened)
[[0.246 0.1   0.043 0.123 0.071 0.036 0.048 0.035 0.025]
 [0.042 0.024 0.016 0.014 0.009 0.009 0.02  0.009 0.009]
 [0.023 0.015 0.016 0.014 0.008 0.008 0.018 0.011 0.008]]
  argmax hist [50  8  3 13  8  1  2  0  4  3  1  0  0  0  0  0  0  0  2  0  0  0  1  0  0  0  0]
  mean kernel [[-0.023 -0.023 -0.002 -0.012  0.013 -0.001  0.004  0.011  0.001]
 [-0.014 -0.008 -0.003 -0.005 -0.01  -0.012 -0.005 -0.004  0.001]
 [-0.012 -0.007  0.     0.001  0.002 -0.001 -0.006 -0.004 -0.   ]]
0 v energy map (t rows; each 3x3 flattened)
[[0.278 0.105 0.044 0.133 0.046 0.028 0.05  0.022 0.024]
 [0.073 0.013 0.012 0.016 0.007 0.006 0.015 0.005 0.007]
 [0.056 0.007 0.01  0.008 0.006 0.006 0.013 0.005 0.005]]
  argmax hist [63  4  2 14  2  0  1  0  0  6  0  0  0  0  0  0  0  0  4  0  0  0  0  0  0  0  0]
  mean kernel [[ 0.023  0.018  0.011  0.014  0.006  0.008  0.01   0.005  0.003]
 [ 0.009  0.003 -0.     0.004  0.002  0.003  0.001 -0.    -0.001]
 [ 0.    -0.005 -0.004  0.002  0.002  0.    -0.005 -0.003 -0.007]]
1 q energy map (t rows; each 3x3 flattened)
[[0.013 0.016 0.012 0.017 0.033 0.018 0.012 0.02  0.017]
 [0.046 0.052 0.048 0.055 0.17  0.093 0.044 0.094 0.069]
 [0.015 0.015 0.016 0.019 0.03  0.024 0.015 0.019 0.017]]
  argmax hist [ 1  0  0  0  6  0  0  1  1  6  1  3  2 42  5  1  7  8  2  0  0  2  5  2  0  0  1]
  mean kernel [[-0.005 -0.003 -0.002  0.003  0.003  0.001 -0.004  0.003 -0.005]
 [-0.007 -0.009 -0.001  0.008  0.009  0.01   0.008  0.016  0.008]
 [ 0.001 -0.002 -0.002  0.002 -0.004 -0.007  0.001 -0.    -0.001]]
1 k energy map (t rows; each 3x3 flattened)
[[0.024 0.021 0.026 0.02  0.023 0.031 0.027 0.03  0.042]
 [0.052 0.037 0.06  0.04  0.04  0.051 0.061 0.068 0.099]
 [0.025 0.017 0.02  0.024 0.026 0.031 0.034 0.028 0.044]]
  argmax hist [ 2  3  2  1  0  1  0  4  5  9  3  8  2  2  1  5  5 24  2  1  1  3  1  2  3  0  6]
  mean kernel [[-0.004  0.006 -0.001 -0.001 -0.004  0.001  0.002 -0.002 -0.006]
 [-0.007  0.003  0.001 -0.007 -0.007 -0.002 -0.007 -0.018 -0.011]
 [-0.004  0.002 -0.005 -0.004 -0.002 -0.006  0.001 -0.011 -0.013]]
1 v energy map (t rows; each 3x3 flattened)
[[0.02  0.015 0.019 0.016 0.018 0.023 0.021 0.022 0.026]
 [0.058 0.046 0.08  0.045 0.044 0.068 0.083 0.081 0.132]
 [0.02  0.016 0.024 0.015 0.016 0.018 0.022 0.02  0.032]]
  argmax hist [ 0  0  0  0  2  0  1  0  1  4  2 11  1  2  3 11  7 40  1  0  2  1  0  0  0  1  6]
  mean kernel [[-0.011 -0.01  -0.003 -0.005 -0.006  0.    -0.007 -0.013 -0.004]
 [-0.012 -0.012 -0.008  0.     0.     0.002 -0.01   0.007  0.006]
 [ 0.009  0.004  0.005  0.011  0.002  0.003  0.     0.001 -0.001]]
2 q energy map (t rows; each 3x3 flattened)
[[0.005 0.009 0.006 0.012 0.058 0.014 0.006 0.01  0.01 ]
 [0.029 0.07  0.033 0.073 0.197 0.099 0.034 0.097 0.058]
 [0.007 0.014 0.007 0.012 0.097 0.016 0.006 0.012 0.011]]
  argmax hist [ 0  0  0  0  6  0  0  0  0  1  7  1  5 32 13  1 13  6  0  0  0  0 10  1  0  0  0]
  mean kernel [[-0.001  0.001 -0.003  0.001  0.001  0.003  0.002  0.003  0.003]
 [ 0.006  0.009  0.004  0.002 -0.002  0.004 -0.003 -0.008  0.011]
 [-0.002  0.002 -0.     0.004  0.     0.003  0.002  0.001  0.004]]
2 k energy map (t rows; each 3x3 flattened)
[[0.022 0.022 0.03  0.02  0.023 0.027 0.029 0.028 0.041]
 [0.039 0.045 0.065 0.042 0.047 0.056 0.056 0.058 0.093]
 [0.021 0.016 0.039 0.023 0.018 0.029 0.035 0.031 0.045]]
  argmax hist [ 0  2  3  1  0  0  1  2  7  3  6 10  4  5  1  4  2 23  1  0  5  1  1  1  6  2  5]
  mean kernel [[-0.003  0.003  0.     0.    -0.001  0.     0.008  0.004  0.001]
 [ 0.006  0.005 -0.008  0.008  0.012  0.003  0.008  0.015  0.003]
 [-0.003  0.001 -0.002 -0.001  0.008  0.005  0.005  0.008  0.004]]
2 v energy map (t rows; each 3x3 flattened)
[[0.02  0.013 0.016 0.011 0.012 0.018 0.018 0.022 0.034]
 [0.066 0.043 0.106 0.045 0.027 0.08  0.089 0.071 0.154]
 [0.021 0.012 0.022 0.01  0.009 0.013 0.022 0.017 0.029]]
  argmax hist [ 2  0  0  0  0  1  1  3  2  5  0 15  0  0  5  3  3 45  3  0  3  0  0  0  1  0  4]
  mean kernel [[ 0.003  0.     0.     0.002 -0.002 -0.002  0.002 -0.    -0.001]
 [-0.005 -0.009 -0.013 -0.004 -0.007 -0.015 -0.001 -0.007 -0.014]
 [ 0.004  0.003  0.002  0.005  0.001 -0.001  0.004  0.003  0.001]]
3 q energy map (t rows; each 3x3 flattened)
[[0.009 0.011 0.012 0.012 0.016 0.014 0.011 0.013 0.013]
 [0.053 0.08  0.069 0.065 0.155 0.087 0.065 0.107 0.097]
 [0.011 0.013 0.011 0.012 0.015 0.013 0.013 0.014 0.013]]
  argmax hist [ 1  0  0  0  3  1  0  0  0  4  6  3  4 46  2  2  8 12  0  0  0  0  1  3  0  0  0]
  mean kernel [[-0.005 -0.004 -0.004 -0.008 -0.008 -0.009 -0.009 -0.009 -0.006]
 [-0.001  0.007  0.005 -0.003 -0.005  0.     0.005  0.009  0.009]
 [ 0.003  0.009  0.008  0.002  0.004  0.003  0.     0.002  0.002]]
3 k energy map (t rows; each 3x3 flattened)
[[0.006 0.006 0.008 0.006 0.011 0.018 0.008 0.015 0.028]
 [0.009 0.014 0.03  0.015 0.091 0.14  0.025 0.149 0.3  ]
 [0.007 0.006 0.009 0.006 0.012 0.021 0.008 0.017 0.035]]
  argmax hist [ 0  0  0  0  0  0  0  1  1  0  0  6  0  4 13  3  8 55  0  0  0  0  0  1  0  0  4]
  mean kernel [[-0.004 -0.001 -0.    -0.002  0.001  0.003 -0.003 -0.     0.005]
 [ 0.003  0.006  0.007  0.001  0.009  0.015  0.003  0.009  0.004]
 [ 0.002  0.003  0.006  0.004  0.004  0.012  0.001  0.009  0.014]]
3 v energy map (t rows; each 3x3 flattened)
[[0.003 0.004 0.006 0.004 0.01  0.012 0.006 0.011 0.017]
 [0.015 0.035 0.057 0.032 0.093 0.139 0.049 0.154 0.27 ]
 [0.003 0.004 0.006 0.004 0.011 0.014 0.006 0.015 0.021]]
  argmax hist [ 0  0  0  0  0  0  0  0  3  0  2  7  0  2  4  6  3 63  0  0  0  0  0  0  0  0  6]
  mean kernel [[-0.005 -0.004 -0.005 -0.001  0.002  0.005 -0.003  0.007  0.009]
 [-0.007 -0.01  -0.014  0.002 -0.001 -0.007  0.008  0.02   0.013]
 [-0.001 -0.001 -0.002  0.001  0.001  0.003 -0.002  0.008  0.007]]
5 q energy map (t rows; each 3x3 flattened)
[[0.005 0.007 0.004 0.006 0.022 0.007 0.005 0.01  0.005]
 [0.014 0.054 0.012 0.034 0.604 0.034 0.018 0.061 0.021]
 [0.006 0.009 0.005 0.007 0.027 0.006 0.006 0.008 0.004]]
  argmax hist [ 0  0  0  0  3  0  0  0  0  0  6  0  1 68  4  1 10  0  0  0  0  0  3  0  0  0  0]
  mean kernel [[-0.002 -0.001 -0.001  0.     0.003 -0.002 -0.001  0.005  0.001]
 [ 0.001  0.003 -0.     0.004 -0.031  0.003  0.007  0.018  0.012]
 [-0.001 -0.001 -0.001  0.     0.001  0.001 -0.     0.007  0.005]]
5 k energy map (t rows; each 3x3 flattened)
[[0.008 0.011 0.013 0.007 0.008 0.013 0.011 0.014 0.024]
 [0.013 0.017 0.035 0.012 0.02  0.126 0.015 0.082 0.459]
 [0.012 0.011 0.016 0.008 0.007 0.013 0.011 0.012 0.021]]
  argmax hist [ 0  0  0  0  0  0  0  0  2  2  0  6  0  0  6  1  3 72  0  0  2  1  0  0  0  0  1]
  mean kernel [[-0.003 -0.003  0.005  0.002  0.001  0.003  0.005  0.003  0.003]
 [-0.007 -0.001 -0.001  0.001 -0.001  0.003  0.002 -0.    -0.004]
 [-0.009 -0.005 -0.004  0.006  0.     0.002  0.001 -0.004 -0.005]]
5 v energy map (t rows; each 3x3 flattened)
[[0.004 0.006 0.01  0.007 0.007 0.013 0.009 0.012 0.022]
 [0.012 0.035 0.086 0.024 0.036 0.137 0.055 0.089 0.363]
 [0.004 0.006 0.009 0.005 0.004 0.01  0.009 0.009 0.018]]
  argmax hist [ 0  0  0  0  0  0  0  0  2  0  0 11  0  0 11  5  0 65  0  0  0  0  0  1  0  0  1]
  mean kernel [[-0.003 -0.002 -0.002 -0.003  0.002  0.004 -0.003  0.002  0.012]
 [-0.005 -0.01  -0.013 -0.007 -0.004 -0.004 -0.004  0.001  0.009]
 [ 0.002  0.001  0.001  0.001  0.006  0.01  -0.002  0.007  0.015]]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def sym_center(R, used):
    R=R[:used].astype(np.float64)
    G=R@R.T
    n=used
    best=[]
    for c2 in range(2*4, 2*(n-4)-1):  # center = c2/2
        s=0; cnt=0
        num=0; den=0
        for i in range(n):
            j=c2-i
            if 0<=j<n and j>i:
                # compare gram rows reflected: G[i,k] vs G[j,c2-k]
                ks=[k for k in range(n) if 0<=c2-k<n]
                a=G[i,ks]; b=G[j,[c2-k for k in ks]]
                num+=(a*b).sum(); den+=np.sqrt((a*a).sum()*(b*b).sum())
        best.append((num/den if den>0 else 0, c2/2))
    best.sort(reverse=True)
    return best[:3]
info={0:(56,7,8),1:(28,14,2),2:(28,7,4),3:(14,14,1)}
for b in range(15):
    if b>=4 and b<14: q,k,r=14,7,2
    elif b==14: q,k,r=7,7,1
    else: q,k,r=info[b]
    used=(q-1)+(k-1)*r+1
    zero_idx=(k-1)*r
    for ax in 'hw':
        R=W[f'blocks.{b}.attn.rel_pos_{ax}']
        rn=np.linalg.norm(R[:used],axis=1)
        print(b,ax,'used',used,'zero-offset idx',zero_idx,'sym centers',[(round(s,3),c) for s,c in sym_center(R,used)],'norm argmax',rn.argmax())
```

<details><summary>Sandbox output of code run 8 (4,149 characters)</summary>

```
0 h used 104 zero-offset idx 48 sym centers [(np.float64(0.95), 4.0), (np.float64(0.866), 8.0), (np.float64(0.836), 4.5)] norm argmax 0
0 w used 104 zero-offset idx 48 sym centers [(np.float64(0.874), 98.5), (np.float64(0.857), 4.0), (np.float64(0.821), 99.0)] norm argmax 0
1 h used 54 zero-offset idx 26 sym centers [(np.float64(0.944), 49.0), (np.float64(0.929), 48.0), (np.float64(0.914), 4.0)] norm argmax 3
1 w used 54 zero-offset idx 26 sym centers [(np.float64(0.935), 4.5), (np.float64(0.935), 4.0), (np.float64(0.926), 5.0)] norm argmax 26
2 h used 52 zero-offset idx 24 sym centers [(np.float64(0.945), 6.5), (np.float64(0.943), 5.5), (np.float64(0.94), 10.0)] norm argmax 47
2 w used 52 zero-offset idx 24 sym centers [(np.float64(0.956), 5.0), (np.float64(0.953), 4.0), (np.float64(0.946), 4.5)] norm argmax 51
3 h used 27 zero-offset idx 13 sym centers [(np.float64(0.998), 21.5), (np.float64(0.992), 22.0), (np.float64(0.986), 21.0)] norm argmax 22
3 w used 27 zero-offset idx 13 sym centers [(np.float64(0.97), 5.5), (np.float64(0.957), 5.0), (np.float64(0.956), 22.0)] norm argmax 13
4 h used 26 zero-offset idx 12 sym centers [(np.float64(0.983), 21.0), (np.float64(0.97), 20.5), (np.float64(0.969), 20.0)] norm argmax 11
4 w used 26 zero-offset idx 12 sym centers [(np.float64(0.971), 20.5), (np.float64(0.971), 21.0), (np.float64(0.969), 20.0)] norm argmax 12
5 h used 26 zero-offset idx 12 sym centers [(np.float64(0.997), 21.0), (np.float64(0.989), 4.0), (np.float64(0.984), 20.5)] norm argmax 21
5 w used 26 zero-offset idx 12 sym centers [(np.float64(0.972), 21.0), (np.float64(0.96), 20.5), (np.float64(0.949), 13.0)] norm argmax 13
6 h used 26 zero-offset idx 12 sym centers [(np.float64(0.986), 19.5), (np.float64(0.985), 4.5), (np.float64(0.984), 4.0)] norm argmax 12
6 w used 26 zero-offset idx 12 sym centers [(np.float64(0.989), 4.5), (np.float64(0.987), 4.0), (np.float64(0.98), 5.0)] norm argmax 12
7 h used 26 zero-offset idx 12 sym centers [(np.float64(0.992), 21.0), (np.float64(0.975), 20.5), (np.float64(0.954), 4.0)] norm argmax 14
7 w used 26 zero-offset idx 12 sym centers [(np.float64(0.983), 21.0), (np.float64(0.982), 20.5), (np.float64(0.981), 12.5)] norm argmax 12
8 h used 26 zero-offset idx 12 sym centers [(np.float64(0.985), 4.0), (np.float64(0.985), 5.0), (np.float64(0.985), 4.5)] norm argmax 0
8 w used 26 zero-offset idx 12 sym centers [(np.float64(0.988), 21.0), (np.float64(0.966), 4.0), (np.float64(0.949), 20.5)] norm argmax 0
9 h used 26 zero-offset idx 12 sym centers [(np.float64(0.976), 21.0), (np.float64(0.963), 20.5), (np.float64(0.946), 12.0)] norm argmax 12
9 w used 26 zero-offset idx 12 sym centers [(np.float64(0.985), 21.0), (np.float64(0.973), 4.0), (np.float64(0.971), 20.5)] norm argmax 13
10 h used 26 zero-offset idx 12 sym centers [(np.float64(0.978), 5.0), (np.float64(0.976), 4.5), (np.float64(0.975), 4.0)] norm argmax 11
10 w used 26 zero-offset idx 12 sym centers [(np.float64(0.969), 12.5), (np.float64(0.939), 12.0), (np.float64(0.936), 13.0)] norm argmax 25
11 h used 26 zero-offset idx 12 sym centers [(np.float64(0.943), 21.0), (np.float64(0.915), 20.0), (np.float64(0.914), 5.0)] norm argmax 14
11 w used 26 zero-offset idx 12 sym centers [(np.float64(0.957), 13.0), (np.float64(0.94), 17.5), (np.float64(0.931), 12.5)] norm argmax 13
12 h used 26 zero-offset idx 12 sym centers [(np.float64(0.96), 4.0), (np.float64(0.952), 4.5), (np.float64(0.917), 5.0)] norm argmax 13
12 w used 26 zero-offset idx 12 sym centers [(np.float64(0.939), 21.0), (np.float64(0.93), 4.0), (np.float64(0.916), 20.5)] norm argmax 13
13 h used 26 zero-offset idx 12 sym centers [(np.float64(0.942), 4.0), (np.float64(0.927), 21.0), (np.float64(0.881), 4.5)] norm argmax 4
13 w used 26 zero-offset idx 12 sym centers [(np.float64(0.941), 21.0), (np.float64(0.923), 20.5), (np.float64(0.918), 4.0)] norm argmax 1
14 h used 13 zero-offset idx 6 sym centers [(np.float64(0.975), 4.0), (np.float64(0.963), 5.0), (np.float64(0.948), 4.5)] norm argmax 2
14 w used 13 zero-offset idx 6 sym centers [(np.float64(0.972), 4.0), (np.float64(0.918), 4.5), (np.float64(0.872), 8.0)] norm argmax 12
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cosadj(R,lag=1):
    R=R.astype(np.float64)
    n=np.linalg.norm(R,axis=1)+1e-30
    return (R[:-lag]*R[lag:]).sum(1)/(n[:-lag]*n[lag:])
for b in range(16):
    for ax in 'hwt':
        R=W[f'blocks.{b}.attn.rel_pos_{ax}']
        if np.abs(R).max()==0: continue
        c=cosadj(R)
        if len(c)>30:
            print(b,ax,'adjcos mean %.2f min %.2f at %d'%(c[:-8].mean(),c[:-8].min(),c[:-8].argmin()), ' lag2 mean %.2f'%cosadj(R,2)[:-8].mean(), 'first/last few',c[:6],c[-12:])
        else:
            print(b,ax,c)
```

<details><summary>Sandbox output of code run 9 (5,321 characters)</summary>

```
0 h adjcos mean -0.04 min -0.36 at 79  lag2 mean 0.25 first/last few [ 0.27  0.08 -0.24 -0.19  0.09  0.14] [-0.15 -0.25 -0.24  0.32  0.06  0.07 -0.03 -0.03  0.23 -0.11  0.02 -0.03]
0 w adjcos mean -0.05 min -0.56 at 40  lag2 mean 0.19 first/last few [ 0.06 -0.2   0.4   0.17 -0.03 -0.05] [-0.12  0.01 -0.2   0.12 -0.26  0.06  0.02 -0.05  0.05  0.01  0.02  0.13]
1 h adjcos mean 0.42 min 0.04 at 1  lag2 mean 0.53 first/last few [0.35 0.04 0.13 0.5  0.43 0.5 ] [0.68 0.62 0.53 0.32 0.17 0.32 0.59 0.25 0.23 0.2  0.32 0.15]
1 w adjcos mean 0.39 min 0.10 at 45  lag2 mean 0.42 first/last few [0.11 0.31 0.27 0.37 0.42 0.2 ] [0.33 0.51 0.52 0.1  0.43 0.23 0.16 0.06 0.03 0.18 0.34 0.04]
2 h adjcos mean 0.19 min -0.15 at 38  lag2 mean 0.58 first/last few [-0.02  0.3   0.18  0.1   0.28  0.32] [ 0.09  0.03  0.17  0.43  0.3   0.25  0.37  0.39  0.2   0.    0.   -0.06]
2 w adjcos mean 0.16 min -0.20 at 38  lag2 mean 0.52 first/last few [0.08 0.34 0.39 0.16 0.37 0.38] [-0.09  0.04  0.14  0.31  0.26  0.12  0.32  0.35  0.08  0.03 -0.12 -0.11]
3 h [0.29 0.82 0.85 0.86 0.89 0.88 0.87 0.89 0.81 0.86 0.77 0.45 0.07 0.27 0.2  0.59 0.81 0.91 0.94 0.94 0.93 0.93 0.93 0.94 0.9  0.73]
3 w [0.31 0.75 0.82 0.78 0.86 0.87 0.87 0.9  0.84 0.87 0.8  0.52 0.08 0.29 0.19 0.78 0.85 0.87 0.85 0.82 0.85 0.79 0.74 0.74 0.73 0.6 ]
4 h [0.42 0.45 0.35 0.37 0.47 0.5  0.57 0.59 0.63 0.69 0.53 0.57 0.75 0.29 0.64 0.74 0.68 0.59 0.54 0.66 0.61 0.64 0.56 0.45 0.38 0.04]
4 w [0.62 0.53 0.74 0.71 0.5  0.68 0.72 0.68 0.74 0.84 0.74 0.46 0.81 0.55 0.76 0.77 0.65 0.7  0.51 0.57 0.61 0.56 0.57 0.62 0.61 0.03]
5 h [0.62 0.76 0.8  0.86 0.84 0.86 0.78 0.84 0.78 0.79 0.77 0.55 0.65 0.62 0.33 0.74 0.85 0.86 0.89 0.88 0.9  0.91 0.84 0.77 0.7  0.07]
5 w [ 0.59  0.49  0.46  0.55  0.63  0.76  0.77  0.83  0.79  0.77  0.72  0.32  0.7   0.72  0.45  0.67  0.7   0.79  0.84  0.78  0.75  0.75  0.74  0.66  0.63 -0.03]
6 h [0.72 0.7  0.71 0.81 0.78 0.73 0.73 0.83 0.73 0.61 0.78 0.72 0.8  0.6  0.66 0.75 0.8  0.81 0.87 0.88 0.8  0.77 0.69 0.67 0.56 0.16]
6 w [0.74 0.61 0.72 0.79 0.85 0.83 0.83 0.84 0.86 0.75 0.69 0.77 0.63 0.67 0.83 0.8  0.86 0.86 0.84 0.81 0.56 0.59 0.62 0.41 0.64 0.06]
7 h [0.67 0.73 0.68 0.77 0.72 0.7  0.72 0.83 0.79 0.66 0.81 0.7  0.81 0.79 0.81 0.88 0.83 0.85 0.87 0.83 0.86 0.9  0.88 0.81 0.68 0.05]
7 w [0.66 0.69 0.84 0.81 0.78 0.82 0.87 0.86 0.81 0.76 0.73 0.79 0.69 0.73 0.78 0.75 0.81 0.85 0.91 0.85 0.81 0.75 0.83 0.78 0.68 0.04]
8 h [0.78 0.81 0.77 0.85 0.81 0.81 0.81 0.81 0.85 0.81 0.64 0.67 0.76 0.55 0.7  0.74 0.67 0.81 0.63 0.77 0.86 0.87 0.85 0.83 0.78 0.05]
8 w [ 0.73  0.76  0.85  0.67  0.85  0.82  0.79  0.84  0.68  0.81  0.75  0.7   0.77  0.66  0.75  0.8   0.79  0.8   0.77  0.83  0.75  0.72  0.81  0.61  0.61 -0.17]
8 t [0.48 0.66 0.81 0.62 0.54 0.63 0.14 0.32 0.32 0.64 0.73 0.76 0.74 0.59]
9 h [0.55 0.53 0.55 0.58 0.73 0.5  0.56 0.68 0.73 0.82 0.75 0.76 0.77 0.64 0.56 0.71 0.77 0.69 0.74 0.8  0.66 0.66 0.78 0.75 0.72 0.01]
9 w [0.61 0.79 0.83 0.76 0.82 0.6  0.8  0.72 0.67 0.64 0.67 0.63 0.77 0.64 0.45 0.7  0.79 0.74 0.75 0.7  0.82 0.69 0.72 0.67 0.63 0.07]
9 t [0.65 0.83 0.8  0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79 0.84 0.77 0.65]
10 h [0.38 0.65 0.74 0.73 0.71 0.78 0.76 0.77 0.8  0.78 0.71 0.72 0.63 0.63 0.51 0.59 0.64 0.64 0.69 0.6  0.69 0.71 0.74 0.69 0.61 0.16]
10 w [ 0.56  0.71  0.76  0.66  0.69  0.68  0.5   0.61  0.59  0.48  0.56  0.63  0.76  0.58  0.51  0.58  0.6   0.64  0.63  0.61  0.77  0.68  0.65  0.66  0.66 -0.03]
10 t [0.58 0.68 0.7  0.6  0.6  0.35 0.18 0.34 0.3  0.48 0.65 0.65 0.77 0.48]
11 h [0.27 0.32 0.38 0.26 0.36 0.22 0.58 0.67 0.6  0.63 0.57 0.49 0.55 0.53 0.54 0.7  0.7  0.56 0.51 0.42 0.42 0.58 0.37 0.33 0.45 0.08]
11 w [0.69 0.68 0.81 0.77 0.8  0.49 0.59 0.52 0.61 0.53 0.7  0.72 0.89 0.79 0.58 0.71 0.63 0.49 0.5  0.74 0.65 0.81 0.86 0.7  0.68 0.11]
11 t [0.15 0.4  0.41 0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37 0.53 0.65 0.32]
12 h [ 0.37  0.36  0.3   0.13  0.3   0.32  0.39  0.41  0.56  0.26  0.62  0.44  0.6   0.73  0.61  0.26  0.42  0.52  0.44  0.3   0.44  0.3   0.26  0.22  0.45 -0.1 ]
12 w [ 0.59  0.19  0.31  0.39  0.59  0.46  0.48  0.36  0.41  0.29  0.64  0.46  0.82  0.69  0.5   0.26  0.38  0.24  0.57  0.5   0.46  0.45  0.48  0.26  0.18 -0.06]
12 t [ 0.2   0.43  0.39  0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29  0.21  0.41 -0.56]
13 h [0.32 0.42 0.38 0.34 0.23 0.42 0.66 0.53 0.44 0.27 0.44 0.36 0.3  0.29 0.26 0.44 0.48 0.37 0.02 0.28 0.12 0.14 0.02 0.14 0.33 0.  ]
13 w [ 0.41  0.65  0.66  0.49  0.46  0.26  0.44  0.38  0.36  0.4   0.28  0.34  0.61  0.28  0.22  0.4   0.31  0.54  0.49  0.33  0.23  0.09  0.44  0.38  0.32 -0.09]
13 t [-0.08  0.34  0.42  0.42  0.08  0.45  0.14  0.1   0.33  0.32  0.35  0.48  0.43  0.1 ]
14 h [0.39 0.39 0.54 0.62 0.57 0.68 0.71 0.62 0.59 0.6  0.56 0.5  0.6  0.53 0.39 0.65 0.68 0.67 0.78 0.69 0.68 0.61 0.67 0.63 0.57 0.11]
14 w [ 0.5   0.58  0.63  0.67  0.5   0.56  0.39  0.51  0.49  0.58  0.56  0.47  0.66  0.65  0.32  0.54  0.59  0.41  0.51  0.54  0.61  0.65  0.56  0.65  0.44 -0.15]
14 t [-0.11 -0.06  0.47  0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42  0.56  0.31  0.26]
15 h [ 0.12 -0.33  0.15  0.1  -0.04 -0.19 -0.05 -0.07 -0.1   0.09  0.06 -0.16]
15 w [ 0.17 -0.02 -0.01  0.11  0.03 -0.09  0.14 -0.13 -0.08  0.1  -0.13  0.01]
15 t [ 0.19  0.05  0.05  0.02 -0.13 -0.09  0.01 -0.08 -0.04 -0.15 -0.06  0.14  0.04 -0.07]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def lagcos(R,used,maxlag):
    R=R[:used].astype(np.float64)
    R=R/(np.linalg.norm(R,axis=1,keepdims=True)+1e-30)
    G=R@R.T
    return np.array([np.diag(G,l).mean() for l in range(1,maxlag+1)])
for b,used in [(0,104),(1,54),(2,52),(3,27),(5,26),(8,26),(13,26)]:
    for ax in 'hw':
        print(b,ax,lagcos(W[f'blocks.{b}.attn.rel_pos_{ax}'],used,min(20,used-2)))
# block 0: gram matrix structure view - print coarse gram of rows
R=W['blocks.0.attn.rel_pos_h'][:104].astype(np.float64)
Rn=R/np.linalg.norm(R,axis=1,keepdims=True)
G=Rn@Rn.T
print(G[40:60,40:60])
```

<details><summary>Sandbox output of code run 10 (4,207 characters)</summary>

```
0 h [-0.04  0.24 -0.05  0.23 -0.07  0.2  -0.07  0.22 -0.07  0.17 -0.08  0.15 -0.07  0.13 -0.09  0.1  -0.06  0.07 -0.07  0.07]
0 w [-0.05  0.18 -0.05  0.17 -0.06  0.16 -0.06  0.16 -0.08  0.12 -0.05  0.1  -0.06  0.05 -0.05  0.02 -0.08  0.03 -0.07 -0.  ]
1 h [ 0.4   0.52  0.28  0.33  0.15  0.17  0.05  0.06 -0.03 -0.05 -0.1  -0.11 -0.12 -0.17 -0.12 -0.17 -0.12 -0.16 -0.11 -0.17]
1 w [ 0.36  0.4   0.21  0.21  0.12  0.1   0.03  0.02 -0.02 -0.04 -0.06 -0.1  -0.1  -0.12 -0.1  -0.12 -0.08 -0.09 -0.02 -0.04]
2 h [ 0.2   0.57  0.07  0.53 -0.03  0.3  -0.11  0.25 -0.16  0.1  -0.22  0.06 -0.26 -0.02 -0.26 -0.02 -0.28 -0.06 -0.29 -0.02]
2 w [ 0.17  0.5   0.06  0.5  -0.05  0.23 -0.14  0.2  -0.2   0.05 -0.26  0.04 -0.29 -0.02 -0.28  0.03 -0.27  0.01 -0.26  0.07]
3 h [0.74 0.57 0.42 0.32 0.23 0.16 0.11 0.07 0.03 0.02 0.05 0.12 0.25 0.4  0.53 0.58 0.6  0.62 0.59 0.6 ]
3 w [ 0.71  0.51  0.34  0.2   0.1   0.01 -0.04 -0.05 -0.02  0.    0.02  0.04  0.16  0.27  0.37  0.43  0.46  0.48  0.48  0.44]
5 h [ 0.77  0.65  0.42  0.27  0.08 -0.04 -0.19 -0.26 -0.32 -0.31 -0.27 -0.15  0.01  0.19  0.35  0.45  0.55  0.59  0.67  0.64]
5 w [ 0.67  0.53  0.25  0.14 -0.   -0.03 -0.15 -0.14 -0.19 -0.13 -0.12  0.01  0.05  0.2   0.26  0.33  0.34  0.39  0.38  0.41]
8 h [ 0.77  0.6   0.37  0.22  0.05 -0.08 -0.2  -0.25 -0.33 -0.36 -0.42 -0.41 -0.37 -0.26 -0.15 -0.02  0.11  0.26  0.38  0.45]
8 w [ 0.76  0.58  0.32  0.13 -0.05 -0.17 -0.27 -0.32 -0.34 -0.3  -0.27 -0.23 -0.22 -0.18 -0.13 -0.04  0.04  0.13  0.21  0.27]
13 h [ 0.32  0.25  0.02 -0.04 -0.07 -0.13 -0.05 -0.12 -0.05 -0.12 -0.11 -0.07 -0.01  0.04 -0.01 -0.    0.01  0.01 -0.05 -0.02]
13 w [ 0.39  0.27  0.1  -0.01 -0.04 -0.17 -0.14 -0.22 -0.16 -0.15 -0.16 -0.1  -0.1  -0.02  0.01  0.04  0.03  0.04  0.17  0.23]
[[ 1.   -0.32  0.1  -0.41  0.06 -0.35 -0.1  -0.38 -0.51 -0.24 -0.2   0.02 -0.27 -0.09 -0.26  0.06 -0.29  0.13 -0.18  0.02]
 [-0.32  1.   -0.19  0.6  -0.06  0.49  0.07  0.55  0.19  0.26  0.23  0.3   0.13  0.24  0.3  -0.11  0.39 -0.19  0.1  -0.12]
 [ 0.1  -0.19  1.   -0.25  0.21 -0.09  0.03 -0.18  0.22 -0.04 -0.15  0.01 -0.06 -0.2  -0.07  0.04 -0.21 -0.23 -0.2  -0.06]
 [-0.41  0.6  -0.25  1.   -0.12  0.52  0.14  0.59  0.16  0.45  0.15  0.25  0.15  0.34  0.3  -0.19  0.38 -0.17  0.13 -0.22]
 [ 0.06 -0.06  0.21 -0.12  1.    0.02 -0.17 -0.01  0.18  0.05 -0.11 -0.01  0.02  0.07  0.14  0.28  0.19 -0.03 -0.06 -0.02]
 [-0.35  0.49 -0.09  0.52  0.02  1.    0.18  0.66  0.16  0.42  0.25  0.36  0.47  0.14  0.17  0.18  0.5  -0.05  0.11 -0.04]
 [-0.1   0.07  0.03  0.14 -0.17  0.18  1.    0.29 -0.04  0.26  0.2   0.15  0.07 -0.08 -0.21  0.07  0.16  0.04  0.06  0.22]
 [-0.38  0.55 -0.18  0.59 -0.01  0.66  0.29  1.    0.11  0.48  0.32  0.31  0.36  0.27  0.27 -0.01  0.42 -0.06  0.11  0.04]
 [-0.51  0.19  0.22  0.16  0.18  0.16 -0.04  0.11  1.    0.2   0.2   0.15  0.15  0.25  0.3  -0.02  0.14 -0.19 -0.02 -0.17]
 [-0.24  0.26 -0.04  0.45  0.05  0.42  0.26  0.48  0.2   1.    0.19  0.48  0.31  0.38  0.09  0.13  0.34 -0.29  0.04  0.08]
 [-0.2   0.23 -0.15  0.15 -0.11  0.25  0.2   0.32  0.2   0.19  1.    0.13  0.12 -0.02  0.05 -0.24  0.15  0.03  0.07  0.01]
 [ 0.02  0.3   0.01  0.25 -0.01  0.36  0.15  0.31  0.15  0.48  0.13  1.    0.17  0.32  0.02  0.16  0.11  0.02 -0.16 -0.07]
 [-0.27  0.13 -0.06  0.15  0.02  0.47  0.07  0.36  0.15  0.31  0.12  0.17  1.    0.11 -0.    0.17  0.31 -0.1   0.14  0.04]
 [-0.09  0.24 -0.2   0.34  0.07  0.14 -0.08  0.27  0.25  0.38 -0.02  0.32  0.11  1.    0.3   0.16  0.15 -0.01 -0.01 -0.01]
 [-0.26  0.3  -0.07  0.3   0.14  0.17 -0.21  0.27  0.3   0.09  0.05  0.02 -0.    0.3   1.    0.09  0.39 -0.07  0.15 -0.03]
 [ 0.06 -0.11  0.04 -0.19  0.28  0.18  0.07 -0.01 -0.02  0.13 -0.24  0.16  0.17  0.16  0.09  1.    0.23  0.16  0.04  0.24]
 [-0.29  0.39 -0.21  0.38  0.19  0.5   0.16  0.42  0.14  0.34  0.15  0.11  0.31  0.15  0.39  0.23  1.    0.16  0.19 -0.1 ]
 [ 0.13 -0.19 -0.23 -0.17 -0.03 -0.05  0.04 -0.06 -0.19 -0.29  0.03  0.02 -0.1  -0.01 -0.07  0.16  0.16  1.    0.04  0.11]
 [-0.18  0.1  -0.2   0.13 -0.06  0.11  0.06  0.11 -0.02  0.04  0.07 -0.16  0.14 -0.01  0.15  0.04  0.19  0.04  1.    0.2 ]
 [ 0.02 -0.12 -0.06 -0.22 -0.02 -0.04  0.22  0.04 -0.17  0.08  0.01 -0.07  0.04 -0.01 -0.03  0.24 -0.1   0.11  0.2   1.  ]]
```

</details>

### Turn 11 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def prof(stage_blocks_in, stage_blocks_out, extra=None):
    P={}
    for b in stage_blocks_in:   # blocks whose input dim is this stage
        P[f'b{b}.norm1.w']=np.abs(f(f'blocks.{b}.norm1.weight'))
        P[f'b{b}.norm1.b']=np.abs(f(f'blocks.{b}.norm1.bias'))
        P[f'b{b}.qkv.cn']=np.linalg.norm(f(f'blocks.{b}.attn.qkv.weight'),axis=0)
        if f'blocks.{b}.project.weight' in W:
            P[f'b{b}.proj.cn']=np.linalg.norm(f(f'blocks.{b}.project.weight'),axis=0)
    for b in stage_blocks_out:  # blocks whose output dim is this stage
        P[f'b{b}.norm2.w']=np.abs(f(f'blocks.{b}.norm2.weight'))
        P[f'b{b}.norm2.b']=np.abs(f(f'blocks.{b}.norm2.bias'))
        P[f'b{b}.mlp0.cn']=np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=0)
        P[f'b{b}.aproj.rn']=np.linalg.norm(f(f'blocks.{b}.attn.project.0.weight'),axis=1)
        P[f'b{b}.aproj.b']=np.abs(f(f'blocks.{b}.attn.project.0.bias'))
        P[f'b{b}.mlp3.rn']=np.linalg.norm(f(f'blocks.{b}.mlp.3.weight'),axis=1)
        P[f'b{b}.mlp3.b']=np.abs(f(f'blocks.{b}.mlp.3.bias'))
        if f'blocks.{b}.project.weight' in W:
            P[f'b{b}.proj.rn']=np.linalg.norm(f(f'blocks.{b}.project.weight'),axis=1)
            P[f'b{b}.proj.b']=np.abs(f(f'blocks.{b}.project.bias'))
    if extra: P.update(extra)
    return P
def report(P,title):
    print('=====',title)
    names=list(P.keys())
    types=sorted(set(n.split('.',1)[1] for n in names))
    for t in types:
        ns=[n for n in names if n.split('.',1)[1]==t]
        if len(ns)<2: 
            continue
        M=np.array([P[n] for n in ns])
        C=spearmanr(M.T)[0] if len(ns)>2 else np.array([[1,spearmanr(M[0],M[1])[0]],[spearmanr(M[0],M[1])[0],1]])
        # adjacent-block correlations
        adj=[C[i,i+1] for i in range(len(ns)-1)]
        print('%-9s'%t, ' '.join('%s:%.2f'%(ns[i].split('.')[0]+'-'+ns[i+1].split('.')[0],adj[i]) for i in range(len(adj))))
    return
P96=prof([0,1],[0],{'bX.cp.rn':np.linalg.norm(f('conv_proj.weight').reshape(96,-1),axis=1)})
report(P96,'96')
report(prof([2,3],[1,2]),'192')
report(prof(list(range(4,15)),list(range(3,14))),'384')
report(prof([15],[14,15],{'bN.norm2.w':np.abs(f('norm.weight')),'bN.norm2.b':np.abs(f('norm.bias')),'bN.mlp0.cn':np.linalg.norm(f('head.1.weight'),axis=0)}),'768')
```

<details><summary>Sandbox output of code run 11 (1,788 characters)</summary>

```
===== 96
norm1.b   b0-b1:0.24
norm1.w   b0-b1:0.80
qkv.cn    b0-b1:0.33
===== 192
aproj.b   b1-b2:0.12
aproj.rn  b1-b2:0.71
mlp0.cn   b1-b2:0.35
mlp3.b    b1-b2:0.07
mlp3.rn   b1-b2:0.56
norm1.b   b2-b3:0.55
norm1.w   b2-b3:0.34
norm2.b   b1-b2:0.43
norm2.w   b1-b2:0.42
qkv.cn    b2-b3:0.44
===== 384
aproj.b   b3-b4:-0.01 b4-b5:0.26 b5-b6:0.33 b6-b7:0.43 b7-b8:0.34 b8-b9:0.47 b9-b10:0.46 b10-b11:0.25 b11-b12:0.17 b12-b13:0.26
aproj.rn  b3-b4:0.40 b4-b5:0.69 b5-b6:0.69 b6-b7:0.70 b7-b8:0.65 b8-b9:0.66 b9-b10:0.53 b10-b11:0.44 b11-b12:0.37 b12-b13:0.44
mlp0.cn   b3-b4:0.46 b4-b5:0.45 b5-b6:0.40 b6-b7:0.35 b7-b8:0.28 b8-b9:0.41 b9-b10:0.50 b10-b11:0.61 b11-b12:0.61 b12-b13:0.65
mlp3.b    b3-b4:0.36 b4-b5:0.45 b5-b6:0.44 b6-b7:0.43 b7-b8:0.40 b8-b9:0.39 b9-b10:0.34 b10-b11:0.64 b11-b12:0.61 b12-b13:0.34
mlp3.rn   b3-b4:0.38 b4-b5:0.39 b5-b6:0.54 b6-b7:0.55 b7-b8:0.58 b8-b9:0.62 b9-b10:0.67 b10-b11:0.77 b11-b12:0.66 b12-b13:0.52
norm1.b   b4-b5:0.57 b5-b6:0.70 b6-b7:0.70 b7-b8:0.68 b8-b9:0.80 b9-b10:0.79 b10-b11:0.80 b11-b12:0.84 b12-b13:0.90 b13-b14:0.87
norm1.w   b4-b5:0.71 b5-b6:0.83 b6-b7:0.85 b7-b8:0.89 b8-b9:0.87 b9-b10:0.86 b10-b11:0.82 b11-b12:0.75 b12-b13:0.77 b13-b14:0.67
norm2.b   b3-b4:0.52 b4-b5:0.75 b5-b6:0.80 b6-b7:0.77 b7-b8:0.78 b8-b9:0.73 b9-b10:0.76 b10-b11:0.77 b11-b12:0.77 b12-b13:0.80
norm2.w   b3-b4:0.74 b4-b5:0.66 b5-b6:0.79 b6-b7:0.81 b7-b8:0.80 b8-b9:0.84 b9-b10:0.87 b10-b11:0.87 b11-b12:0.86 b12-b13:0.82
qkv.cn    b4-b5:0.47 b5-b6:0.51 b6-b7:0.49 b7-b8:0.56 b8-b9:0.60 b9-b10:0.48 b10-b11:0.41 b11-b12:0.27 b12-b13:0.24 b13-b14:0.24
===== 768
aproj.b   b14-b15:0.26
aproj.rn  b14-b15:-0.06
mlp0.cn   b14-b15:0.71 b15-bN:0.26
mlp3.b    b14-b15:0.27
mlp3.rn   b14-b15:0.37
norm2.b   b14-b15:0.50 b15-bN:-0.05
norm2.w   b14-b15:0.90 b15-bN:0.55
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def spec(M):
    s=np.linalg.svd(M.astype(np.float64),compute_uv=False)
    p=s**2/np.sum(s**2)
    er=np.exp(-(p*np.log(p+1e-30)).sum())
    return s,er
for t in ['attn.qkv.weight','attn.project.0.weight','mlp.0.weight','mlp.3.weight','project.weight']:
    print('==',t)
    for b in range(16):
        k=f'blocks.{b}.{t}'
        if k not in W: continue
        M=W[k]
        s,er=spec(M)
        n=min(M.shape)
        print('%2d'%b, M.shape, 'top5',s[:5],'med %.2f min %.3f'%(np.median(s),s[-1]),'effrank/n %.3f'%(er/n), 'kurt %.1f'%(((M-M.mean())**4).mean()/M.var()**2))
    if t=='attn.qkv.weight':
        for part,name in enumerate('qkv'):
            print(' part',name)
            for b in range(16):
                M=W[f'blocks.{b}.{t}']; d=M.shape[0]//3
                Mp=M[part*d:(part+1)*d]
                s,er=spec(Mp)
                print('  %2d'%b,'fro %.2f'%np.linalg.norm(Mp),'top3',s[:3],'med %.2f min %.3f'%(np.median(s),s[-1]),'effrank/n %.3f'%(er/min(Mp.shape)),'bias norm %.2f'%np.linalg.norm(W[f'blocks.{b}.attn.qkv.bias'][part*d:(part+1)*d]))
s,er=spec(W['head.1.weight']); print('head',s[:5],np.median(s),s[-1],er/512)
s,er=spec(W['conv_proj.weight'].reshape(96,-1)); print('conv_proj',s[:5],np.median(s),s[-1],er/96)
```

<details><summary>Sandbox output of code run 12 (10,712 characters)</summary>

```
== attn.qkv.weight
 0 (288, 96) top5 [3.49 3.2  3.18 2.95 2.73] med 0.93 min 0.194 effrank/n 0.507 kurt 3.8
 1 (576, 96) top5 [5.5  4.8  4.35 4.1  4.05] med 1.31 min 0.360 effrank/n 0.514 kurt 3.7
 2 (576, 192) top5 [5.31 5.19 4.85 4.57 4.42] med 1.24 min 0.331 effrank/n 0.502 kurt 3.7
 3 (1152, 192) top5 [7.   6.63 6.46 6.3  6.09] med 1.97 min 0.481 effrank/n 0.577 kurt 3.6
 4 (1152, 384) top5 [8.24 7.6  7.16 7.03 6.56] med 1.76 min 0.395 effrank/n 0.514 kurt 3.5
 5 (1152, 384) top5 [7.25 6.96 6.78 6.35 6.2 ] med 1.93 min 0.375 effrank/n 0.575 kurt 3.3
 6 (1152, 384) top5 [7.58 7.24 6.58 6.32 6.16] med 2.04 min 0.336 effrank/n 0.598 kurt 3.3
 7 (1152, 384) top5 [7.61 7.14 6.4  6.2  6.1 ] med 2.05 min 0.334 effrank/n 0.609 kurt 3.2
 8 (1152, 384) top5 [7.41 6.69 6.28 5.93 5.83] med 2.13 min 0.338 effrank/n 0.640 kurt 3.2
 9 (1152, 384) top5 [6.99 6.25 6.11 5.85 5.68] med 2.17 min 0.330 effrank/n 0.662 kurt 3.2
10 (1152, 384) top5 [6.66 6.24 5.84 5.76 5.65] med 2.22 min 0.354 effrank/n 0.685 kurt 3.2
11 (1152, 384) top5 [7.33 6.24 5.86 5.75 5.62] med 2.21 min 0.371 effrank/n 0.681 kurt 3.3
12 (1152, 384) top5 [7.89 6.25 6.16 5.97 5.77] med 2.23 min 0.386 effrank/n 0.682 kurt 3.2
13 (1152, 384) top5 [7.72 7.44 6.56 6.18 5.73] med 2.21 min 0.519 effrank/n 0.663 kurt 3.3
14 (2304, 384) top5 [10.2   8.12  8.09  7.45  7.17] med 3.43 min 0.759 effrank/n 0.780 kurt 3.3
15 (2304, 768) top5 [19.64 13.98 12.01 11.36 11.31] med 2.17 min 0.536 effrank/n 0.422 kurt 3.2
 part q
   0 fro 7.98 top3 [2.53 2.41 2.32] med 0.25 min 0.000 effrank/n 0.292 bias norm 2.45
   1 fro 11.04 top3 [3.52 2.82 2.51] med 0.64 min 0.107 effrank/n 0.434 bias norm 9.36
   2 fro 15.27 top3 [3.29 3.25 2.94] med 0.60 min 0.003 effrank/n 0.405 bias norm 11.03
   3 fro 22.53 top3 [5.33 4.64 4.26] med 1.02 min 0.187 effrank/n 0.464 bias norm 12.65
   4 fro 30.39 top3 [4.78 4.64 4.37] med 0.86 min 0.002 effrank/n 0.417 bias norm 13.85
   5 fro 30.26 top3 [4.82 4.48 4.19] med 0.93 min 0.002 effrank/n 0.447 bias norm 11.40
   6 fro 30.76 top3 [5.35 4.49 4.25] med 0.98 min 0.001 effrank/n 0.452 bias norm 11.83
   7 fro 30.79 top3 [5.15 4.58 4.15] med 0.98 min 0.001 effrank/n 0.460 bias norm 12.59
   8 fro 30.96 top3 [5.49 4.44 4.16] med 1.00 min 0.003 effrank/n 0.464 bias norm 11.54
   9 fro 30.89 top3 [5.06 4.19 4.  ] med 1.04 min 0.002 effrank/n 0.488 bias norm 9.10
  10 fro 30.76 top3 [4.62 3.89 3.86] med 1.05 min 0.003 effrank/n 0.495 bias norm 7.83
  11 fro 30.61 top3 [5.17 3.96 3.83] med 1.04 min 0.001 effrank/n 0.490 bias norm 7.64
  12 fro 30.66 top3 [5.34 4.14 4.08] med 1.02 min 0.001 effrank/n 0.476 bias norm 8.00
  13 fro 31.36 top3 [6.41 4.74 4.44] med 0.97 min 0.001 effrank/n 0.430 bias norm 10.31
  14 fro 45.13 top3 [8.94 6.73 6.09] med 1.57 min 0.272 effrank/n 0.512 bias norm 17.10
  15 fro 60.81 top3 [14.78  9.94  8.1 ] med 0.75 min 0.000 effrank/n 0.251 bias norm 23.33
 part k
   0 fro 7.44 top3 [2.38 2.11 1.85] med 0.27 min 0.001 effrank/n 0.321 bias norm 5.72
   1 fro 10.45 top3 [3.02 2.61 2.42] med 0.66 min 0.138 effrank/n 0.464 bias norm 6.97
   2 fro 15.13 top3 [3.79 3.53 3.03] med 0.54 min 0.001 effrank/n 0.350 bias norm 6.76
   3 fro 20.74 top3 [4.24 4.11 3.95] med 0.98 min 0.161 effrank/n 0.499 bias norm 8.18
   4 fro 29.37 top3 [5.92 5.55 4.9 ] med 0.74 min 0.001 effrank/n 0.352 bias norm 11.49
   5 fro 29.23 top3 [5.3  4.89 4.41] med 0.82 min 0.001 effrank/n 0.393 bias norm 8.84
   6 fro 30.14 top3 [5.37 4.72 4.53] med 0.90 min 0.002 effrank/n 0.414 bias norm 11.37
   7 fro 30.43 top3 [5.43 5.14 4.48] med 0.91 min 0.004 effrank/n 0.416 bias norm 13.58
   8 fro 30.48 top3 [5.22 5.   4.58] med 0.92 min 0.000 effrank/n 0.422 bias norm 10.06
   9 fro 29.80 top3 [5.36 4.85 4.52] med 0.91 min 0.001 effrank/n 0.425 bias norm 6.89
  10 fro 29.96 top3 [5.41 5.06 4.8 ] med 0.90 min 0.001 effrank/n 0.415 bias norm 6.65
  11 fro 30.05 top3 [5.51 5.06 4.72] med 0.91 min 0.001 effrank/n 0.416 bias norm 6.25
  12 fro 30.44 top3 [6.72 5.21 5.08] med 0.91 min 0.002 effrank/n 0.396 bias norm 5.23
  13 fro 30.48 top3 [6.06 5.48 5.21] med 0.90 min 0.000 effrank/n 0.395 bias norm 6.31
  14 fro 42.58 top3 [6.06 5.96 5.79] med 1.61 min 0.164 effrank/n 0.576 bias norm 10.65
  15 fro 61.08 top3 [14.21 11.47  9.04] med 0.94 min 0.000 effrank/n 0.277 bias norm 23.24
 part v
   0 fro 8.33 top3 [2.11 1.81 1.76] med 0.67 min 0.001 effrank/n 0.522 bias norm 2.14
   1 fro 12.06 top3 [3.61 3.4  3.1 ] med 0.70 min 0.125 effrank/n 0.425 bias norm 4.54
   2 fro 15.34 top3 [3.76 3.28 2.95] med 0.50 min 0.001 effrank/n 0.359 bias norm 3.75
   3 fro 21.76 top3 [4.27 4.21 4.  ] med 1.00 min 0.194 effrank/n 0.487 bias norm 5.11
   4 fro 30.29 top3 [4.71 4.49 4.26] med 0.79 min 0.000 effrank/n 0.395 bias norm 6.63
   5 fro 30.43 top3 [4.34 4.3  4.18] med 0.90 min 0.000 effrank/n 0.431 bias norm 5.95
   6 fro 30.63 top3 [4.96 4.1  4.03] med 0.94 min 0.003 effrank/n 0.444 bias norm 6.21
   7 fro 30.86 top3 [4.91 4.29 4.28] med 0.92 min 0.001 effrank/n 0.433 bias norm 5.37
   8 fro 30.74 top3 [3.99 3.96 3.84] med 0.99 min 0.002 effrank/n 0.477 bias norm 5.41
   9 fro 30.78 top3 [4.03 3.79 3.78] med 0.99 min 0.001 effrank/n 0.476 bias norm 5.17
  10 fro 30.56 top3 [3.71 3.47 3.45] med 1.09 min 0.001 effrank/n 0.525 bias norm 4.26
  11 fro 30.81 top3 [3.99 3.76 3.52] med 1.07 min 0.001 effrank/n 0.510 bias norm 4.37
  12 fro 30.53 top3 [3.58 3.47 3.41] med 1.10 min 0.003 effrank/n 0.530 bias norm 4.25
  13 fro 30.70 top3 [3.86 3.59 3.51] med 1.07 min 0.001 effrank/n 0.513 bias norm 3.19
  14 fro 43.56 top3 [4.28 4.27 4.23] med 1.88 min 0.188 effrank/n 0.694 bias norm 2.71
  15 fro 60.51 top3 [7.53 6.98 6.55] med 1.08 min 0.000 effrank/n 0.387 bias norm 7.20
== attn.project.0.weight
 0 (96, 96) top5 [1.77 1.7  1.64 1.61 1.57] med 0.68 min 0.001 effrank/n 0.547 kurt 3.7
 1 (192, 192) top5 [4.06 2.7  2.54 2.48 2.44] med 0.47 min 0.000 effrank/n 0.367 kurt 11.7
 2 (192, 192) top5 [3.98 2.47 2.41 2.38 2.29] med 0.55 min 0.000 effrank/n 0.417 kurt 8.2
 3 (384, 384) top5 [3.74 3.4  3.24 3.19 3.16] med 0.88 min 0.002 effrank/n 0.488 kurt 3.5
 4 (384, 384) top5 [4.31 3.35 3.2  3.15 3.14] med 0.93 min 0.002 effrank/n 0.498 kurt 3.5
 5 (384, 384) top5 [4.05 3.3  3.28 3.16 3.13] med 0.98 min 0.002 effrank/n 0.513 kurt 3.5
 6 (384, 384) top5 [4.13 3.43 3.42 3.25 3.22] med 0.99 min 0.000 effrank/n 0.510 kurt 3.6
 7 (384, 384) top5 [4.11 3.48 3.39 3.35 3.24] med 0.98 min 0.002 effrank/n 0.505 kurt 3.3
 8 (384, 384) top5 [4.74 3.43 3.32 3.27 3.16] med 1.00 min 0.000 effrank/n 0.510 kurt 3.7
 9 (384, 384) top5 [4.63 3.46 3.29 3.23 3.18] med 0.99 min 0.001 effrank/n 0.506 kurt 4.1
10 (384, 384) top5 [4.84 3.43 3.24 3.21 3.2 ] med 1.05 min 0.001 effrank/n 0.520 kurt 3.8
11 (384, 384) top5 [5.42 3.43 3.36 3.33 3.31] med 0.99 min 0.001 effrank/n 0.490 kurt 4.8
12 (384, 384) top5 [5.71 3.6  3.52 3.51 3.47] med 1.00 min 0.002 effrank/n 0.477 kurt 4.8
13 (384, 384) top5 [6.87 3.89 3.78 3.7  3.61] med 0.93 min 0.001 effrank/n 0.438 kurt 5.5
14 (768, 768) top5 [7.17 6.   5.9  5.89 5.81] med 1.06 min 0.001 effrank/n 0.398 kurt 4.3
15 (768, 768) top5 [7.91 7.55 7.25 7.22 6.98] med 1.08 min 0.001 effrank/n 0.363 kurt 3.5
== mlp.0.weight
 0 (384, 96) top5 [6.66 3.31 3.18 3.07 3.05] med 1.16 min 0.201 effrank/n 0.453 kurt 4.3
 1 (768, 192) top5 [10.47  5.62  4.97  4.69  4.64] med 1.64 min 0.536 effrank/n 0.508 kurt 5.0
 2 (768, 192) top5 [4.46 3.39 3.21 3.03 2.95] med 0.76 min 0.088 effrank/n 0.450 kurt 15.6
 3 (1536, 384) top5 [18.02  9.25  8.37  8.3   7.95] med 2.03 min 0.630 effrank/n 0.450 kurt 3.9
 4 (1536, 384) top5 [15.83  8.87  8.3   7.86  7.52] med 2.37 min 0.699 effrank/n 0.537 kurt 3.5
 5 (1536, 384) top5 [15.18  8.1   8.02  7.71  7.53] med 2.42 min 0.779 effrank/n 0.562 kurt 3.2
 6 (1536, 384) top5 [15.22  7.96  7.8   7.5   7.19] med 2.47 min 0.771 effrank/n 0.578 kurt 3.2
 7 (1536, 384) top5 [15.17  8.08  7.83  7.14  6.96] med 2.54 min 0.778 effrank/n 0.596 kurt 3.2
 8 (1536, 384) top5 [14.18  7.77  7.6   7.21  7.09] med 2.56 min 0.673 effrank/n 0.617 kurt 3.3
 9 (1536, 384) top5 [13.74  8.06  7.63  7.23  7.09] med 2.59 min 0.654 effrank/n 0.629 kurt 3.1
10 (1536, 384) top5 [13.27  7.49  6.93  6.77  6.66] med 2.65 min 0.649 effrank/n 0.660 kurt 3.2
11 (1536, 384) top5 [13.17  7.34  6.96  6.85  6.69] med 2.68 min 0.607 effrank/n 0.669 kurt 3.1
12 (1536, 384) top5 [13.33  7.43  7.33  7.09  6.82] med 2.74 min 0.680 effrank/n 0.675 kurt 3.1
13 (1536, 384) top5 [13.97  7.51  7.22  7.03  6.85] med 2.76 min 0.730 effrank/n 0.670 kurt 3.1
14 (3072, 768) top5 [24.25 17.93 16.96 15.76 15.12] med 2.57 min 0.695 effrank/n 0.377 kurt 3.2
15 (3072, 768) top5 [28.7  19.03 18.06 16.13 15.73] med 2.52 min 0.756 effrank/n 0.353 kurt 3.2
== mlp.3.weight
 0 (96, 384) top5 [5.39 4.85 4.38 4.17 3.86] med 1.01 min 0.128 effrank/n 0.435 kurt 4.9
 1 (192, 768) top5 [6.38 5.16 4.68 4.65 4.47] med 1.54 min 0.223 effrank/n 0.556 kurt 5.1
 2 (192, 768) top5 [7.44 4.12 3.82 3.68 3.63] med 0.64 min 0.060 effrank/n 0.307 kurt 43.1
 3 (384, 1536) top5 [8.85 7.57 7.   6.61 6.36] med 2.21 min 0.207 effrank/n 0.635 kurt 4.1
 4 (384, 1536) top5 [10.87  7.62  6.97  6.86  6.76] med 2.33 min 0.181 effrank/n 0.630 kurt 5.0
 5 (384, 1536) top5 [12.9   8.9   7.53  7.33  6.79] med 2.54 min 0.190 effrank/n 0.636 kurt 10.0
 6 (384, 1536) top5 [14.15  9.8   8.18  7.43  7.37] med 2.68 min 0.197 effrank/n 0.626 kurt 15.4
 7 (384, 1536) top5 [16.75 10.61  8.63  8.24  7.92] med 2.78 min 0.219 effrank/n 0.597 kurt 18.1
 8 (384, 1536) top5 [16.65 11.31  8.62  8.28  8.19] med 2.94 min 0.275 effrank/n 0.607 kurt 13.7
 9 (384, 1536) top5 [18.38 12.87  9.07  8.26  8.06] med 3.01 min 0.278 effrank/n 0.590 kurt 10.8
10 (384, 1536) top5 [19.22 15.18  9.38  9.13  8.84] med 3.08 min 0.341 effrank/n 0.565 kurt 7.0
11 (384, 1536) top5 [18.8  15.08  9.26  9.02  8.83] med 3.09 min 0.310 effrank/n 0.564 kurt 7.5
12 (384, 1536) top5 [20.17 14.13  9.29  8.84  8.58] med 3.10 min 0.280 effrank/n 0.555 kurt 11.4
13 (384, 1536) top5 [19.5  10.77  9.67  9.04  8.97] med 3.02 min 0.282 effrank/n 0.558 kurt 14.8
14 (768, 3072) top5 [19.48 18.27 17.61 17.05 16.41] med 3.17 min 0.547 effrank/n 0.448 kurt 3.5
15 (768, 3072) top5 [25.01 22.3  20.66 19.44 18.02] med 2.96 min 0.448 effrank/n 0.371 kurt 3.7
== project.weight
 1 (192, 96) top5 [2.73 2.44 2.15 2.09 1.97] med 0.77 min 0.081 effrank/n 0.517 kurt 3.7
 3 (384, 192) top5 [4.97 3.46 3.38 3.26 3.2 ] med 0.97 min 0.168 effrank/n 0.503 kurt 4.1
14 (768, 384) top5 [6.98 6.83 5.9  5.37 5.11] med 1.58 min 0.173 effrank/n 0.531 kurt 4.4
head [5.5  5.46 5.1  4.97 4.82] 0.41664522657155556 0.08480066441519138 0.15220309577977598
conv_proj [3.93 3.76 3.7  3.65 3.39] 0.5031073106607906 0.03357833792682193 0.3341205443561775
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
cp=W['conv_proj.weight'].astype(np.float64)  # 96,3(rgb),3(t),7,7
E=(cp**2).sum((1,3,4))  # 96,3 (t)
print('per-filter t-energy argmax hist',np.bincount(E.argmax(1),minlength=3))
print(np.round(E,2).T)
# cos between t slices per filter
K=cp.transpose(0,2,1,3,4).reshape(96,3,-1)
def cos(a,b): return (a*b).sum(-1)/np.sqrt((a*a).sum(-1)*(b*b).sum(-1)+1e-30)
print('cos01',np.round(cos(K[:,0],K[:,1]),2))
print('cos12',np.round(cos(K[:,1],K[:,2]),2))
print('cos02',np.round(cos(K[:,0],K[:,2]),2))
# spatial energy map
Es=(cp**2).sum((0,1,2)); print('spatial energy map'); print(Es/Es.sum()*49)
# per t spatial energy
for t in range(3):
    Et=(cp[:,:,t]**2).sum((0,1)); print('t',t); print(np.round(Et,2))
# DC (sum over all taps) per filter per t
print('sum per t', np.round(cp.sum((1,3,4)),2).T)
```

<details><summary>Sandbox output of code run 13 (6,163 characters)</summary>

```
per-filter t-energy argmax hist [ 0  1 95]
[[0.13 0.06 0.09 0.11 0.13 0.11 0.13 0.03 0.12 0.17 0.07 0.1  0.1  0.1  0.1  0.18 0.12 0.14 0.25 0.1  0.05 0.16 0.08 0.18 0.12 0.14 0.03 0.11 0.13 0.12 0.08 0.09 0.12 0.1  0.11 0.06 0.18 0.12 0.08 0.19 0.14 0.02 0.08 0.11 0.16 0.11 0.13 0.08 0.17
  0.15 0.11 0.13 0.06 0.04 0.09 0.21 0.08 0.04 0.2  0.2  0.13 0.1  0.14 0.23 0.06 0.09 0.13 0.1  0.15 0.17 0.09 0.05 0.17 0.15 0.32 0.13 0.08 0.07 0.1  0.12 0.13 0.04 0.05 0.24 0.25 0.07 0.08 0.13 0.07 0.08 0.1  0.21 0.11 0.06 0.09 0.21]
 [0.46 0.48 0.16 0.31 0.56 0.3  0.75 0.03 0.46 0.36 0.41 0.5  0.35 0.69 0.57 0.54 0.45 0.56 0.51 0.72 0.08 0.45 0.29 0.12 0.5  0.41 0.38 0.43 0.41 0.53 0.33 0.31 0.39 0.42 0.56 0.13 0.39 0.31 0.31 0.63 0.52 0.18 0.47 0.35 0.65 0.23 0.37 0.51 1.52
  0.56 0.35 0.37 0.45 0.31 0.35 0.83 0.24 0.18 0.64 0.51 0.32 0.36 0.57 0.83 0.28 0.28 0.16 0.43 0.73 0.54 0.5  0.54 0.28 0.24 0.39 0.38 0.5  0.16 0.35 0.58 0.52 0.47 0.39 0.58 0.32 0.43 0.42 0.42 0.21 0.55 0.51 0.4  0.66 0.32 0.77 0.3 ]
 [1.25 1.69 0.92 1.53 2.35 1.7  1.57 0.17 2.14 2.25 0.63 1.88 1.5  1.09 1.97 1.62 1.95 1.91 1.4  0.39 0.3  2.05 1.29 0.74 1.68 1.94 1.07 2.23 1.3  1.63 1.93 0.68 1.15 1.82 1.72 0.79 2.09 1.27 1.58 1.97 2.45 0.7  1.   1.52 2.09 2.4  2.23 2.35 1.55
  1.11 0.92 1.75 1.47 2.38 2.44 1.9  2.5  0.19 1.63 1.77 2.16 2.29 2.3  1.95 0.83 1.62 0.44 0.89 1.7  1.06 1.99 0.74 1.13 2.3  1.64 1.17 1.67 0.95 2.13 1.71 2.06 1.34 0.92 1.34 1.24 1.47 1.58 1.8  0.61 2.13 2.59 0.73 2.35 2.1  1.71 1.76]]
cos01 [-0.26  0.25  0.52  0.34 -0.22 -0.1   0.43  0.91  0.17  0.14 -0.52  0.33  0.23 -0.08  0.04 -0.17 -0.2   0.41 -0.29  0.32  0.32 -0.04  0.2   0.05  0.05  0.03  0.69  0.32  0.33  0.22 -0.15  0.2   0.34  0.02  0.13  0.32  0.01  0.33  0.02 -0.24 -0.28
  0.57  0.34  0.28  0.04  0.2   0.46  0.17  0.68 -0.1   0.5  -0.14  0.16  0.18  0.17 -0.09  0.31  0.15  0.71 -0.1   0.07 -0.32  0.14  0.67 -0.52 -0.    0.56  0.04  0.16  0.54  0.4   0.86  0.15  0.43  0.73  0.15 -0.28  0.5   0.2  -0.17  0.05  0.47
  0.65  0.78 -0.52  0.9  -0.26  0.21 -0.04  0.53  0.06 -0.48  0.09  0.25  0.02  0.28]
cos12 [ 0.12  0.08  0.17  0.51 -0.03  0.55 -0.17  0.84  0.47  0.15 -0.21  0.28 -0.26 -0.04  0.22  0.12  0.09  0.2  -0.06 -0.01  0.54  0.08  0.12  0.42 -0.16  0.38  0.82  0.19  0.11 -0.03 -0.1  -0.13  0.15  0.09  0.07  0.55  0.53  0.18  0.22  0.24 -0.07
  0.96  0.16  0.33  0.15  0.41  0.36  0.12 -0.01  0.32  0.15 -0.13  0.29  0.01  0.28  0.22  0.16  0.01  0.32  0.22 -0.07 -0.01  0.38  0.32 -0.33  0.44  0.14  0.15 -0.09  0.42  0.06  0.95  0.06  0.71  0.53  0.31  0.44  0.17  0.2   0.53  0.34  0.98
  0.34  0.48  0.04  0.98  0.33  0.13  0.91  0.15  0.24 -0.06 -0.17  0.29 -0.2   0.02]
cos02 [ 0.05 -0.14 -0.51  0.48 -0.16  0.09 -0.22  0.79  0.33  0.14  0.3   0.01 -0.17  0.22 -0.03  0.08  0.11  0.28 -0.24  0.42  0.34  0.07  0.28 -0.42 -0.1  -0.05  0.72 -0.02 -0.12 -0.46  0.02  0.08  0.35  0.02  0.13  0.14 -0.03 -0.13  0.18 -0.04 -0.2
  0.46  0.23 -0.09  0.11 -0.22  0.31 -0.09  0.09 -0.39 -0.17  0.23 -0.04 -0.08 -0.02  0.14  0.25 -0.03  0.34 -0.13  0.01  0.11  0.15  0.52  0.12  0.07 -0.22  0.01 -0.21  0.36 -0.01  0.9  -0.26  0.38  0.4   0.23 -0.08 -0.12 -0.01  0.05  0.35  0.55
  0.44  0.29 -0.24  0.9  -0.03  0.1   0.27 -0.16  0.16  0.42 -0.3   0.19 -0.07  0.1 ]
spatial energy map
[[0.203 0.19  0.247 0.418 0.371 0.399 0.31 ]
 [0.238 0.28  0.339 0.676 0.745 0.641 0.53 ]
 [0.315 0.403 0.729 1.037 0.954 1.053 0.736]
 [0.441 0.856 1.05  2.332 2.536 1.827 1.558]
 [0.476 0.784 0.946 2.437 2.487 2.215 1.475]
 [0.377 0.682 0.915 2.242 2.136 1.979 1.28 ]
 [0.374 0.525 0.796 1.426 1.838 1.275 0.921]]
t 0
[[0.11 0.1  0.11 0.16 0.13 0.15 0.19]
 [0.13 0.13 0.12 0.17 0.15 0.13 0.17]
 [0.15 0.16 0.12 0.22 0.2  0.21 0.24]
 [0.12 0.17 0.17 0.37 0.57 0.52 0.37]
 [0.12 0.16 0.17 0.42 0.51 0.4  0.33]
 [0.12 0.17 0.15 0.47 0.49 0.35 0.24]
 [0.12 0.15 0.18 0.4  0.32 0.29 0.32]]
t 1
[[0.27 0.26 0.26 0.4  0.35 0.42 0.35]
 [0.37 0.34 0.48 0.52 0.83 0.72 0.62]
 [0.28 0.32 0.77 0.87 0.94 0.88 0.81]
 [0.47 0.55 0.73 2.28 2.05 1.72 1.45]
 [0.48 0.64 0.79 1.74 1.61 1.53 1.49]
 [0.32 0.44 0.64 1.89 1.39 1.27 0.9 ]
 [0.46 0.56 0.63 1.22 1.29 1.04 1.18]]
t 2
[[0.46 0.43 0.66 1.18 1.05 1.09 0.75]
 [0.49 0.7  0.81 2.12 2.12 1.81 1.4 ]
 [0.87 1.19 2.12 3.21 2.82 3.28 2.  ]
 [1.24 2.82 3.45 7.02 7.89 5.33 4.64]
 [1.37 2.45 2.97 7.94 8.19 7.25 4.29]
 [1.12 2.21 3.   6.93 6.97 6.59 4.17]
 [0.97 1.46 2.49 4.29 6.01 3.96 2.32]]
sum per t [[-2.12 -0.07  1.84  0.31  0.24  0.26  0.08 -1.79 -0.18  0.07 -2.31 -0.26  0.1  -0.18  0.25  0.41 -1.77 -0.04 -0.44  0.56 -0.32  0.04 -0.3   3.97  0.13  0.25 -0.4   0.12  0.29  0.15 -0.36  0.33  0.56 -0.15 -0.38 -0.24 -0.94 -0.73  0.19 -0.23  0.35
  -0.47  0.36  0.6  -0.04 -0.56 -0.03 -0.2  -0.08 -0.44  0.84  0.15 -0.14  0.37 -0.7  -0.29 -0.09 -0.46  0.24 -0.14  0.5   0.89 -0.15  0.09  1.36 -0.29 -1.22  0.15 -0.17 -0.7   0.16  0.05  1.85 -0.78  0.18 -0.34 -0.32  0.21 -0.55 -0.55 -0.36 -1.6
   1.01 -1.34  2.21  0.89 -0.09 -0.42  2.56 -0.28 -0.53  2.19 -0.39 -0.05 -0.51  0.21]
 [ 2.42  0.35  2.05  0.39 -0.04 -0.55 -2.24 -1.88  0.57 -0.76  6.34 -0.79 -0.49  0.9   0.32 -0.47  1.33  0.16  0.29 -0.57  0.26 -0.45 -0.38  1.14  0.66  0.29  1.83 -0.33 -1.41 -0.93  1.28 -1.9  -0.59 -0.58 -0.35 -0.2   1.54  0.83 -0.72  0.44 -1.24
  -0.72  0.12  0.4   0.08 -0.11 -0.81  0.52  1.49  0.39  0.65  0.51  0.97 -0.28  0.73  0.89 -0.65 -0.57 -0.71  0.63  0.   -0.47 -0.02 -0.29 -5.14 -0.38 -0.37 -0.86 -1.28  0.29  0.69  1.46  0.12 -0.84  0.07 -0.64 -1.14  1.02  0.27 -0.67 -0.32  1.66
   4.28  0.35 -1.92 -0.4  -0.05  0.34 -2.33 -1.13  0.34 -4.15 -0.62 -0.37 -0.06 -0.73]
 [ 0.09  0.22 -3.98 -0.32  0.34  0.89  2.76 -4.16 -0.31  1.18 -2.85  1.27  0.53 -0.34  0.2   0.45  0.31  0.64  0.79  0.58  0.89  0.97  0.27 -3.89  0.43  0.52 -1.64  0.38  1.44  1.08 -0.64  2.63  0.31  1.19  1.14  0.39  0.29  0.02  0.33 -0.08  0.87
  -0.15  0.58  0.66  0.54  0.42  1.47 -0.1  -0.62  0.38 -0.3  -0.74 -0.63  0.04  0.43  0.08  0.87  1.62  1.55  0.25 -0.06 -0.13  0.62  0.65  4.21  0.78  2.63  0.86  1.86  0.65 -0.24 -0.94 -2.16  1.82  0.32  0.39  1.44  0.47  0.57  1.69  0.58  1.13
  -4.78  1.55  0.3   0.42  0.37  0.17 -0.61  1.89  0.2   2.23  1.12  0.76  0.49  1.4 ]]
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
def rowcos(A,B):
    A=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-30); B=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-30)
    return A@B.T
for b in range(16):
    p=f'blocks.{b}.attn.'
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    Wq,Wk,Wv=Q[:d],Q[d:2*d],Q[2*d:]
    gq=f(p+'pool_q.norm_act.0.weight'); gk=f(p+'pool_k.norm_act.0.weight'); gv=f(p+'pool_v.norm_act.0.weight')
    sg=np.sign(np.tile(gq*gk,H))
    C=rowcos(Wq,Wk)
    diag=np.diag(C)*sg
    off=C[~np.eye(d,dtype=bool)]
    # same channel, different head
    sc=[]
    for h1 in range(H):
        for h2 in range(H):
            if h1!=h2: sc.append(np.diag(C[h1*96:(h1+1)*96,h2*96:(h2+1)*96]))
    sc=np.array(sc).ravel() if H>1 else np.array([0.])
    Cqv=rowcos(Wq,Wv); Ckv=rowcos(Wk,Wv)
    print('%2d H%d'%(b,H),'q-k matched: mean signed %.3f mean|.| %.3f | off mean|.| %.3f | same-ch other head mean|.| %.3f || q-v diag|.| %.3f off %.3f | k-v diag|.| %.3f off %.3f'%(diag.mean(),np.abs(diag).mean(),np.abs(off).mean(),np.abs(sc).mean(), np.abs(np.diag(Cqv)).mean(), np.abs(Cqv[~np.eye(d,dtype=bool)]).mean(), np.abs(np.diag(Ckv)).mean(), np.abs(Ckv[~np.eye(d,dtype=bool)]).mean()))
```

<details><summary>Sandbox output of code run 14 (2,674 characters)</summary>

```
 0 H1 q-k matched: mean signed 0.064 mean|.| 0.321 | off mean|.| 0.124 | same-ch other head mean|.| 0.000 || q-v diag|.| 0.347 off 0.098 | k-v diag|.| 0.315 off 0.101
 1 H2 q-k matched: mean signed 0.026 mean|.| 0.289 | off mean|.| 0.118 | same-ch other head mean|.| 0.118 || q-v diag|.| 0.344 off 0.119 | k-v diag|.| 0.259 off 0.117
 2 H2 q-k matched: mean signed 0.016 mean|.| 0.194 | off mean|.| 0.083 | same-ch other head mean|.| 0.083 || q-v diag|.| 0.276 off 0.079 | k-v diag|.| 0.182 off 0.087
 3 H4 q-k matched: mean signed 0.018 mean|.| 0.241 | off mean|.| 0.083 | same-ch other head mean|.| 0.098 || q-v diag|.| 0.255 off 0.082 | k-v diag|.| 0.202 off 0.080
 4 H4 q-k matched: mean signed 0.007 mean|.| 0.248 | off mean|.| 0.062 | same-ch other head mean|.| 0.070 || q-v diag|.| 0.219 off 0.059 | k-v diag|.| 0.171 off 0.062
 5 H4 q-k matched: mean signed 0.029 mean|.| 0.196 | off mean|.| 0.057 | same-ch other head mean|.| 0.064 || q-v diag|.| 0.190 off 0.054 | k-v diag|.| 0.118 off 0.056
 6 H4 q-k matched: mean signed 0.004 mean|.| 0.161 | off mean|.| 0.054 | same-ch other head mean|.| 0.061 || q-v diag|.| 0.166 off 0.052 | k-v diag|.| 0.100 off 0.054
 7 H4 q-k matched: mean signed -0.003 mean|.| 0.119 | off mean|.| 0.054 | same-ch other head mean|.| 0.064 || q-v diag|.| 0.164 off 0.052 | k-v diag|.| 0.098 off 0.054
 8 H4 q-k matched: mean signed 0.002 mean|.| 0.119 | off mean|.| 0.053 | same-ch other head mean|.| 0.061 || q-v diag|.| 0.141 off 0.049 | k-v diag|.| 0.081 off 0.050
 9 H4 q-k matched: mean signed 0.008 mean|.| 0.085 | off mean|.| 0.050 | same-ch other head mean|.| 0.059 || q-v diag|.| 0.125 off 0.048 | k-v diag|.| 0.067 off 0.049
10 H4 q-k matched: mean signed -0.007 mean|.| 0.078 | off mean|.| 0.049 | same-ch other head mean|.| 0.054 || q-v diag|.| 0.104 off 0.046 | k-v diag|.| 0.068 off 0.047
11 H4 q-k matched: mean signed 0.012 mean|.| 0.079 | off mean|.| 0.050 | same-ch other head mean|.| 0.054 || q-v diag|.| 0.091 off 0.046 | k-v diag|.| 0.057 off 0.047
12 H4 q-k matched: mean signed 0.010 mean|.| 0.064 | off mean|.| 0.050 | same-ch other head mean|.| 0.050 || q-v diag|.| 0.070 off 0.045 | k-v diag|.| 0.050 off 0.046
13 H4 q-k matched: mean signed 0.018 mean|.| 0.100 | off mean|.| 0.050 | same-ch other head mean|.| 0.054 || q-v diag|.| 0.052 off 0.044 | k-v diag|.| 0.054 off 0.048
14 H8 q-k matched: mean signed 0.014 mean|.| 0.091 | off mean|.| 0.046 | same-ch other head mean|.| 0.053 || q-v diag|.| 0.045 off 0.041 | k-v diag|.| 0.049 off 0.044
15 H8 q-k matched: mean signed 0.054 mean|.| 0.262 | off mean|.| 0.054 | same-ch other head mean|.| 0.062 || q-v diag|.| 0.047 off 0.043 | k-v diag|.| 0.047 off 0.046
```

</details>

### Turn 15 · model

```python
import numpy as np
rng=np.random.default_rng(0)
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
def stats(M):
    s=np.linalg.svd(M,compute_uv=False)
    return np.array([np.sum(s**2), s[0], np.sum(s**4)/np.sum(s**2)**2, np.trace(M) if M.shape[0]==M.shape[1] else 0.0])
def ztest(make, n, nperm=20):
    t=stats(make(np.arange(n)))
    ps=np.array([stats(make(rng.permutation(n))) for _ in range(nperm)])
    return (t-ps.mean(0))/(ps.std(0)+1e-12)
print('z-scores [fro2, top sv, sv4 ratio, trace]')
for b in range(16):
    p=f'blocks.{b}.'
    Q=f(p+'attn.qkv.weight'); d=Q.shape[0]//3; H=d//96
    Wq,Wk,Wv=Q[:d],Q[d:2*d],Q[2*d:]
    P=f(p+'attn.project.0.weight')
    gq=np.tile(f(p+'attn.pool_q.norm_act.0.weight'),H); gk=np.tile(f(p+'attn.pool_k.norm_act.0.weight'),H); gv=np.tile(f(p+'attn.pool_v.norm_act.0.weight'),H)
    A=f(p+'mlp.0.weight'); C=f(p+'mlp.3.weight')
    n2=f(p+'norm2.weight')
    r={}
    r['P.Wv (perm ch)']=ztest(lambda pm: (P[:,pm]*gv[pm][None,:])@Wv, d, 12)
    r['P.Wv gv only']=ztest(lambda pm: (P*gv[pm][None,:])@Wv, d, 12)
    r['P.Wq (perm ch)']=ztest(lambda pm: (P[:,pm]*gq[pm][None,:])@Wq, d, 12)
    r['QK (perm k)']=ztest(lambda pm: Wq.T@((gq*gk)[:,None]*Wk[pm]), d, 12)
    r['mlp C.A']=ztest(lambda pm: C[:,pm]@A, A.shape[0], 6)
    print(b, ' | '.join('%s: %s'%(k,np.round(v,1)) for k,v in r.items()))
```

<details><summary>Sandbox output of code run 15 (3,056 characters)</summary>

```
z-scores [fro2, top sv, sv4 ratio, trace]
0 P.Wv (perm ch): [-2.   0.1 -1.8 -4.6] | P.Wv gv only: [-2.1 -0.7 -1.8  1.2] | P.Wq (perm ch): [ 0.6  0.  -0.5  0.2] | QK (perm k): [-0.6 -0.9 -1.   6.3] | mlp C.A: [ 37.9   6.1  -1.3 -54.3]
1 P.Wv (perm ch): [-2.1  2.8  6.   0. ] | P.Wv gv only: [-2.8  3.3  7.4  0. ] | P.Wq (perm ch): [1.5 2.4 3.5 0. ] | QK (perm k): [0.2 1.  1.1 4.2] | mlp C.A: [ 33.1  10.    1.4 -21.2]
2 P.Wv (perm ch): [13.7  8.5 16.8  4.5] | P.Wv gv only: [4.3 3.9 6.5 3.6] | P.Wq (perm ch): [1.  3.7 2.6 1.6] | QK (perm k): [-0.6 -0.6 -0.8  1.7] | mlp C.A: [ 29.2  10.5   5.2 -62.3]
3 P.Wv (perm ch): [-1.8  0.1 -1.7  0. ] | P.Wv gv only: [-9.4 -0.2 -1.2  0. ] | P.Wq (perm ch): [-3.8 -1.   0.4  0. ] | QK (perm k): [1.4 2.8 2.8 5.4] | mlp C.A: [ 72.6  50.5  15.3 -43.6]
4 P.Wv (perm ch): [  1.3   9.8   9.  -12.3] | P.Wv gv only: [-4.1  0.6  2.  -3.8] | P.Wq (perm ch): [1.2 2.2 2.  3.1] | QK (perm k): [-1.2  1.7  0.8  6.8] | mlp C.A: [ 76.9  36.8  30.2 -27. ]
5 P.Wv (perm ch): [ 1.5  3.3  2.7 -8.2] | P.Wv gv only: [-4.9  0.  -0.9 -0.6] | P.Wq (perm ch): [ 3.3  0.9  1.2 25.4] | QK (perm k): [ 1.5  3.3  2.1 12.2] | mlp C.A: [82.9 65.7 77.5  1. ]
6 P.Wv (perm ch): [-0.3 -0.3  0.7 -7.9] | P.Wv gv only: [-3.4 -0.5 -0.2 -0.2] | P.Wq (perm ch): [ 0.3 -0.6 -0.8  1. ] | QK (perm k): [0.1 1.2 1.2 3.3] | mlp C.A: [69.4 26.1 26.8 29. ]
7 P.Wv (perm ch): [-1.5 -0.5 -0.5 -8.6] | P.Wv gv only: [-5.4 -1.8 -1.3  2.7] | P.Wq (perm ch): [ 2.7  0.6 -1.1 -6. ] | QK (perm k): [-1.4  0.6  0.7  0.5] | mlp C.A: [49.9 24.4 18.2 35. ]
8 P.Wv (perm ch): [-0.2  0.5  0.1  1. ] | P.Wv gv only: [-1.2  1.3  0.8 -0.4] | P.Wq (perm ch): [ 4.7 -1.4 -0.7 21.2] | QK (perm k): [-0.3  1.5  2.5  1.3] | mlp C.A: [44.5 28.  17.1 35.9]
9 P.Wv (perm ch): [  2.7   1.1   0.6 -30.3] | P.Wv gv only: [-2.4 -2.  -2.8  1.7] | P.Wq (perm ch): [2.6 2.5 1.  5.5] | QK (perm k): [2.2 5.7 2.6 4.1] | mlp C.A: [34.5 15.8  5.3 72.5]
10 P.Wv (perm ch): [ 3.4 -0.2  1.2 -0.3] | P.Wv gv only: [ 1.1 -1.4 -1.9  0.1] | P.Wq (perm ch): [ 0.2 -1.2 -1.2  8.1] | QK (perm k): [ 3.   4.8  4.  -2.9] | mlp C.A: [25.6 11.4  1.3 83.5]
11 P.Wv (perm ch): [12.6 -0.5  3.7  0.6] | P.Wv gv only: [-0.2 -4.4 -2.4 -0.6] | P.Wq (perm ch): [ 1.7  2.3  3.  -0.8] | QK (perm k): [ 8.9 10.4 14.4  6.2] | mlp C.A: [55.2 19.6 -3.1 89.6]
12 P.Wv (perm ch): [14.6  0.4  5.9 12.9] | P.Wv gv only: [ 2.5 -3.7 -1.9  0.7] | P.Wq (perm ch): [ 3.4  2.2  2.7 -8. ] | QK (perm k): [6.9 4.  5.6 5.2] | mlp C.A: [ 58.4  21.6  -8.2 172.5]
13 P.Wv (perm ch): [ 9.5  1.   1.2 -2.6] | P.Wv gv only: [-2.2 -5.  -5.9 -2.1] | P.Wq (perm ch): [-0.9  0.9  0.6 -3.5] | QK (perm k): [ 1.4  0.9 -1.6  5. ] | mlp C.A: [ 68.8  24.8   4.7 143.6]
14 P.Wv (perm ch): [1.8 0.1 3.2 0. ] | P.Wv gv only: [-5.  -5.9 -4.8  0. ] | P.Wq (perm ch): [1.4 6.5 8.6 0. ] | QK (perm k): [3.6 5.3 3.5 6.5] | mlp C.A: [165.5  20.9 -21.4  45.5]
15 P.Wv (perm ch): [ 89.3  27.2  42.6 -68.2] | P.Wv gv only: [ 15.   -2.9  -2.6 -24.6] | P.Wq (perm ch): [-3.5 -4.6 -3.7 -0.3] | QK (perm k): [28.8 23.5 54.2 20.2] | mlp C.A: [139.8  20.  -42.9 -34.8]
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
for b in range(16):
    p=f'blocks.{b}.attn.'
    gq=f(p+'pool_q.norm_act.0.weight'); bq=f(p+'pool_q.norm_act.0.bias')
    gk=f(p+'pool_k.norm_act.0.weight'); bk=f(p+'pool_k.norm_act.0.bias')
    r={x:np.linalg.norm(f(p+f'rel_pos_{x}'),axis=0) for x in 'hwt'}
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    qn=np.linalg.norm(Q[:d],axis=1).reshape(H,96).mean(0)
    qb=f(p+'qkv.bias')[:d].reshape(H,96)
    idx=set(np.argsort(-np.abs(bq))[:5])|set(np.argsort(-r['h'])[:3])|set(np.argsort(-r['w'])[:3])|set(np.argsort(-r['t'])[:3])
    print('block',b,' medians: |bq| %.2f gq %.2f rh %.2f rw %.2f rt %.2f qn %.2f |bk| %.2f gk %.2f'%(np.median(np.abs(bq)),np.median(np.abs(gq)),np.median(r['h']),np.median(r['w']),np.median(r['t']),np.median(qn),np.median(np.abs(bk)),np.median(np.abs(gk))))
    for c in sorted(idx, key=lambda c:-abs(bq[c])):
        print('   ch %2d bq %6.2f gq %5.2f | rh %.2f rw %.2f rt %.2f | qn %.2f qbias(heads) %s | bk %5.2f gk %5.2f'%(c,bq[c],gq[c],r['h'][c],r['w'][c],r['t'][c],qn[c],np.round(qb[:,c],1),bk[c],gk[c]))
```

<details><summary>Sandbox output of code run 16 (20,033 characters)</summary>

```
block 0  medians: |bq| 0.08 gq 1.09 rh 0.58 rw 0.58 rt 0.00 qn 0.77 |bk| 0.22 gk 1.17
   ch 26 bq   1.39 gq  0.04 | rh 1.13 rw 1.16 rt 0.00 | qn 1.13 qbias(heads) [0.] | bk  1.00 gk  4.01
   ch 38 bq   1.26 gq  0.00 | rh 1.12 rw 1.15 rt 0.00 | qn 1.13 qbias(heads) [-0.] | bk  1.03 gk  3.46
   ch 93 bq  -1.21 gq  0.11 | rh 1.12 rw 1.17 rt 0.00 | qn 1.17 qbias(heads) [-0.] | bk -1.03 gk  2.89
   ch 73 bq  -0.77 gq  1.67 | rh 1.16 rw 1.41 rt 0.00 | qn 0.59 qbias(heads) [-0.5] | bk  0.38 gk  3.17
   ch 61 bq   0.52 gq  0.93 | rh 0.75 rw 0.59 rt 0.00 | qn 0.63 qbias(heads) [1.] | bk  0.35 gk  3.91
   ch 16 bq  -0.35 gq  0.07 | rh 1.13 rw 1.13 rt 0.00 | qn 1.13 qbias(heads) [-0.1] | bk -0.51 gk  0.17
   ch  2 bq  -0.07 gq  2.28 | rh 0.59 rw 0.57 rt 0.00 | qn 1.11 qbias(heads) [0.] | bk -0.35 gk  0.67
   ch  0 bq  -0.07 gq  1.08 | rh 0.53 rw 0.54 rt 0.00 | qn 0.78 qbias(heads) [-0.] | bk  0.01 gk  0.82
   ch  1 bq   0.05 gq  0.93 | rh 0.57 rw 0.64 rt 0.00 | qn 0.90 qbias(heads) [0.] | bk  0.20 gk  0.43
block 1  medians: |bq| 0.04 gq 0.42 rh 0.54 rw 0.48 rt 0.00 qn 0.79 |bk| 0.57 gk 2.00
   ch 89 bq   0.85 gq  0.32 | rh 0.81 rw 0.65 rt 0.00 | qn 0.73 qbias(heads) [-0.3 -0.1] | bk  3.69 gk  3.23
   ch  9 bq   0.60 gq -0.04 | rh 0.54 rw 0.44 rt 0.00 | qn 0.71 qbias(heads) [-0.1  0. ] | bk  5.52 gk  0.18
   ch 93 bq  -0.56 gq -0.01 | rh 0.54 rw 0.44 rt 0.00 | qn 0.87 qbias(heads) [-1.2  0.2] | bk -5.74 gk  2.19
   ch  8 bq   0.51 gq  0.43 | rh 1.02 rw 0.50 rt 0.00 | qn 0.72 qbias(heads) [0.5 0.2] | bk  0.86 gk  3.12
   ch 26 bq  -0.50 gq  0.17 | rh 0.48 rw 0.56 rt 0.00 | qn 0.79 qbias(heads) [0.2 0.2] | bk -5.61 gk  2.35
   ch 72 bq  -0.21 gq  0.20 | rh 1.28 rw 1.05 rt 0.00 | qn 0.88 qbias(heads) [-0.5  0.5] | bk -0.02 gk  0.82
   ch 67 bq   0.16 gq  0.61 | rh 0.88 rw 0.61 rt 0.00 | qn 0.68 qbias(heads) [ 0.3 -0.3] | bk  0.21 gk  3.81
   ch  1 bq  -0.03 gq  0.44 | rh 0.75 rw 0.89 rt 0.00 | qn 0.89 qbias(heads) [-0.1  0. ] | bk  0.22 gk  3.60
   ch  0 bq  -0.03 gq  0.46 | rh 0.62 rw 0.59 rt 0.00 | qn 0.63 qbias(heads) [ 3.8 -0.6] | bk -1.07 gk  1.37
   ch  2 bq  -0.01 gq  0.13 | rh 0.62 rw 0.56 rt 0.00 | qn 0.79 qbias(heads) [0. 0.] | bk -0.06 gk  0.85
   ch 49 bq   0.01 gq  0.29 | rh 0.72 rw 0.88 rt 0.00 | qn 0.86 qbias(heads) [0.4 1.1] | bk  0.05 gk  3.33
block 2  medians: |bq| 0.07 gq 0.80 rh 0.57 rw 0.55 rt 0.00 qn 1.09 |bk| 0.26 gk 0.94
   ch 31 bq   1.32 gq  0.14 | rh 0.69 rw 0.59 rt 0.00 | qn 1.23 qbias(heads) [ 1.3 -0.4] | bk -0.59 gk  1.77
   ch 81 bq  -0.80 gq  0.26 | rh 0.84 rw 0.56 rt 0.00 | qn 1.06 qbias(heads) [ 1.7 -0.9] | bk  1.10 gk  2.02
   ch 29 bq  -0.42 gq  0.67 | rh 0.69 rw 0.73 rt 0.00 | qn 1.11 qbias(heads) [-1.1 -2.9] | bk -0.20 gk  0.74
   ch 61 bq  -0.38 gq  0.55 | rh 0.49 rw 0.48 rt 0.00 | qn 1.07 qbias(heads) [ 0.2 -0.3] | bk  0.20 gk  1.40
   ch 73 bq   0.32 gq  0.48 | rh 0.68 rw 0.63 rt 0.00 | qn 1.02 qbias(heads) [ 0.3 -0.1] | bk  0.34 gk  2.72
   ch 77 bq   0.17 gq  0.56 | rh 1.71 rw 0.45 rt 0.00 | qn 1.10 qbias(heads) [0.5 0.2] | bk -0.26 gk  0.93
   ch 57 bq   0.15 gq  1.04 | rh 0.73 rw 0.87 rt 0.00 | qn 1.11 qbias(heads) [ 2.8 -1.4] | bk -1.33 gk  1.12
   ch 83 bq   0.12 gq  0.50 | rh 0.59 rw 1.13 rt 0.00 | qn 1.15 qbias(heads) [1.6 1.4] | bk -0.01 gk  0.12
   ch  2 bq   0.10 gq  0.76 | rh 0.61 rw 0.77 rt 0.00 | qn 1.21 qbias(heads) [-0.2 -0. ] | bk  0.43 gk  0.71
   ch 10 bq  -0.07 gq  0.46 | rh 1.14 rw 0.73 rt 0.00 | qn 1.06 qbias(heads) [-0.2  0.5] | bk -0.08 gk  2.09
   ch 66 bq   0.04 gq  0.40 | rh 1.33 rw 0.97 rt 0.00 | qn 1.10 qbias(heads) [0.4 0. ] | bk  0.53 gk  1.99
   ch  1 bq   0.02 gq  1.19 | rh 0.45 rw 0.49 rt 0.00 | qn 1.10 qbias(heads) [ 0.1 -0.1] | bk -0.36 gk -0.01
   ch  0 bq  -0.01 gq  1.03 | rh 0.58 rw 0.49 rt 0.00 | qn 1.08 qbias(heads) [ 0.1 -0. ] | bk -0.05 gk -0.02
block 3  medians: |bq| 0.04 gq 0.28 rh 0.70 rw 0.51 rt 0.00 qn 1.11 |bk| 0.82 gk 3.52
   ch  5 bq   1.08 gq  0.25 | rh 0.89 rw 0.46 rt 0.00 | qn 1.21 qbias(heads) [-1.2 -0.   0.7  0.2] | bk  9.08 gk  3.52
   ch 27 bq  -0.39 gq  0.40 | rh 0.58 rw 1.09 rt 0.00 | qn 1.04 qbias(heads) [ 1.7 -1.5 -0.2  0.1] | bk -4.39 gk  1.63
   ch 63 bq  -0.31 gq  0.03 | rh 1.05 rw 0.38 rt 0.00 | qn 1.19 qbias(heads) [ 0.7  0.4  1.5 -1.4] | bk -7.58 gk  3.63
   ch 11 bq   0.30 gq  0.06 | rh 0.86 rw 0.42 rt 0.00 | qn 1.23 qbias(heads) [-0.2 -0.6 -0.3  0.6] | bk  7.83 gk  3.87
   ch 64 bq   0.27 gq  0.37 | rh 0.41 rw 0.44 rt 0.00 | qn 1.11 qbias(heads) [ 0.5  3.5 -0.3  0.5] | bk -4.14 gk  3.48
   ch 72 bq  -0.07 gq  0.30 | rh 1.73 rw 1.51 rt 0.00 | qn 1.12 qbias(heads) [-0.2  0.2 -0.   0.3] | bk -1.02 gk  2.17
   ch 55 bq  -0.06 gq  0.33 | rh 2.00 rw 1.61 rt 0.00 | qn 1.11 qbias(heads) [-1.1  0.9 -0.9 -1.2] | bk -3.58 gk  3.72
   ch  1 bq   0.03 gq  0.35 | rh 0.77 rw 0.95 rt 0.00 | qn 1.09 qbias(heads) [0.  0.1 0.9 0.5] | bk  0.04 gk  6.34
   ch  0 bq   0.02 gq  0.31 | rh 0.85 rw 0.52 rt 0.00 | qn 1.04 qbias(heads) [ 1.5 -1.6  0.6  0.9] | bk  1.31 gk  1.80
   ch  2 bq   0.02 gq  0.29 | rh 0.78 rw 0.60 rt 0.00 | qn 1.08 qbias(heads) [-0.   0.1 -0.2  0. ] | bk  0.41 gk  0.70
   ch 33 bq  -0.00 gq  0.29 | rh 0.40 rw 1.83 rt 0.00 | qn 1.11 qbias(heads) [ 0.3 -0.1  0.3  0.1] | bk -0.05 gk  3.36
   ch  8 bq   0.00 gq  0.38 | rh 1.60 rw 0.62 rt 0.00 | qn 1.12 qbias(heads) [ 0.2 -1.2  0.6  0.4] | bk  1.31 gk  4.56
block 4  medians: |bq| 0.05 gq 0.38 rh 0.41 rw 0.42 rt 0.00 qn 1.54 |bk| 0.29 gk 3.21
   ch 11 bq  -0.89 gq  0.07 | rh 0.38 rw 0.29 rt 0.00 | qn 1.71 qbias(heads) [ 0.1  0.3 -0.   0.2] | bk -3.27 gk  5.40
   ch 29 bq   0.75 gq  0.07 | rh 0.36 rw 0.29 rt 0.00 | qn 1.80 qbias(heads) [-0.2  0.1 -0.3 -0.1] | bk  3.80 gk  5.52
   ch 76 bq   0.56 gq  0.25 | rh 0.62 rw 0.46 rt 0.00 | qn 1.46 qbias(heads) [ 0.2 -1.4 -0.2 -0.3] | bk  3.55 gk  4.22
   ch 80 bq  -0.56 gq  0.10 | rh 0.28 rw 0.32 rt 0.00 | qn 1.54 qbias(heads) [-0.8 -3.4 -0.1 -3.4] | bk -4.81 gk  3.99
   ch 62 bq   0.50 gq  0.04 | rh 0.38 rw 0.31 rt 0.00 | qn 1.52 qbias(heads) [-1.1 -1.5  0.2 -1. ] | bk  1.85 gk  5.33
   ch 12 bq  -0.21 gq  0.28 | rh 0.48 rw 1.53 rt 0.00 | qn 1.50 qbias(heads) [-0.5  0.6 -0.   1.1] | bk -2.06 gk  3.73
   ch 90 bq  -0.20 gq  0.29 | rh 1.46 rw 0.39 rt 0.00 | qn 1.54 qbias(heads) [ 0.4  0.6  0.1 -0.2] | bk -1.12 gk  3.82
   ch 56 bq  -0.08 gq  0.28 | rh 1.45 rw 0.68 rt 0.00 | qn 1.51 qbias(heads) [-0.6 -0.7  0.4 -0. ] | bk  0.27 gk  3.93
   ch 70 bq  -0.05 gq  0.11 | rh 0.62 rw 1.55 rt 0.00 | qn 1.53 qbias(heads) [-0.1  0.3  0.2 -0.2] | bk -0.02 gk  0.47
   ch  1 bq  -0.05 gq  0.38 | rh 0.77 rw 0.62 rt 0.00 | qn 1.50 qbias(heads) [0.  0.3 0.7 0.4] | bk  0.02 gk  0.00
   ch  2 bq  -0.03 gq  0.41 | rh 0.26 rw 0.27 rt 0.00 | qn 1.52 qbias(heads) [-0.3  0.  -0.  -0.2] | bk -0.15 gk  4.49
   ch 49 bq  -0.03 gq  0.39 | rh 0.31 rw 1.76 rt 0.00 | qn 1.48 qbias(heads) [ 0.3 -0.7  0.2  0.3] | bk  0.44 gk  3.42
   ch  0 bq  -0.03 gq  0.42 | rh 0.43 rw 0.31 rt 0.00 | qn 1.57 qbias(heads) [-0.1  0.3 -0.  -0.2] | bk  0.07 gk  3.01
   ch 43 bq   0.01 gq  0.36 | rh 1.41 rw 0.45 rt 0.00 | qn 1.51 qbias(heads) [-0.3 -0.2 -0.9 -0.2] | bk  0.32 gk  3.25
block 5  medians: |bq| 0.04 gq 0.38 rh 0.59 rw 0.43 rt 0.00 qn 1.54 |bk| 0.22 gk 2.82
   ch 61 bq  -0.75 gq  0.07 | rh 0.83 rw 0.46 rt 0.00 | qn 1.62 qbias(heads) [-0.8 -0.4  0.  -1.8] | bk -2.27 gk  4.60
   ch 12 bq  -0.65 gq  0.21 | rh 0.37 rw 0.36 rt 0.00 | qn 1.49 qbias(heads) [-0.4  0.5  0.6  1.2] | bk -2.68 gk  3.78
   ch 21 bq  -0.57 gq -0.03 | rh 0.84 rw 0.47 rt 0.00 | qn 1.72 qbias(heads) [-0.4  0.1  0.3 -0.4] | bk -2.20 gk  4.68
   ch 48 bq   0.45 gq  0.52 | rh 2.20 rw 0.37 rt 0.00 | qn 1.30 qbias(heads) [-1.4  1.7 -0.6  0.4] | bk  1.79 gk  2.81
   ch 65 bq  -0.44 gq -0.06 | rh 0.88 rw 0.46 rt 0.00 | qn 1.59 qbias(heads) [-0.   0.2  0.1 -0.1] | bk -1.50 gk  3.90
   ch 44 bq   0.07 gq  0.37 | rh 0.59 rw 1.77 rt 0.00 | qn 1.45 qbias(heads) [ 0.9  0.   0.1 -0.6] | bk  0.76 gk  3.23
   ch 81 bq   0.03 gq  0.38 | rh 0.51 rw 2.11 rt 0.00 | qn 1.54 qbias(heads) [-0.5 -0.3  0.  -0. ] | bk  0.46 gk  3.60
   ch 36 bq   0.03 gq  0.36 | rh 2.07 rw 1.29 rt 0.00 | qn 1.45 qbias(heads) [ 0.3 -0.7  0.7  1.5] | bk -0.17 gk  0.85
   ch  0 bq  -0.02 gq  0.30 | rh 0.69 rw 0.40 rt 0.00 | qn 1.58 qbias(heads) [-0.3  0.2  0.   0.5] | bk -0.07 gk  3.27
   ch 50 bq  -0.02 gq  0.30 | rh 2.08 rw 0.83 rt 0.00 | qn 1.53 qbias(heads) [-0.5  0.7 -0.7  0.8] | bk -0.05 gk  3.66
   ch 95 bq   0.01 gq  0.43 | rh 0.41 rw 1.86 rt 0.00 | qn 1.48 qbias(heads) [ 0.1  0.5 -0.2 -0.4] | bk  0.11 gk  3.23
   ch  2 bq   0.00 gq  0.28 | rh 0.45 rw 0.39 rt 0.00 | qn 1.45 qbias(heads) [ 0.1  0.  -0.2  0.1] | bk -0.28 gk  1.35
   ch  1 bq  -0.00 gq  0.25 | rh 0.56 rw 1.00 rt 0.00 | qn 1.55 qbias(heads) [0.4 0.3 0.4 0.3] | bk -0.29 gk  1.41
block 6  medians: |bq| 0.02 gq 0.41 rh 0.50 rw 0.41 rt 0.00 qn 1.56 |bk| 0.32 gk 3.00
   ch 38 bq  -0.59 gq  0.12 | rh 0.42 rw 0.37 rt 0.00 | qn 1.52 qbias(heads) [ 0.1 -0.3 -0.1 -0.5] | bk -3.21 gk  3.81
   ch 92 bq   0.47 gq  0.32 | rh 0.52 rw 0.34 rt 0.00 | qn 1.66 qbias(heads) [0.2 0.2 0.5 0. ] | bk  2.96 gk  4.02
   ch 13 bq  -0.37 gq  0.01 | rh 0.44 rw 0.35 rt 0.00 | qn 2.48 qbias(heads) [-0.5 -0.5  0.4  0.1] | bk -2.14 gk  3.62
   ch 86 bq  -0.22 gq  0.36 | rh 1.92 rw 1.26 rt 0.00 | qn 1.43 qbias(heads) [ 0.5 -0.8 -2.2  0.3] | bk -2.79 gk  3.68
   ch 90 bq   0.19 gq  0.26 | rh 1.07 rw 0.31 rt 0.00 | qn 1.54 qbias(heads) [1.1 0.2 0.4 0.2] | bk  0.99 gk  4.27
   ch 48 bq  -0.10 gq  0.27 | rh 0.36 rw 2.17 rt 0.00 | qn 1.51 qbias(heads) [ 0.5 -0.4  0.  -0.2] | bk -0.24 gk  3.04
   ch  2 bq   0.07 gq  0.24 | rh 0.84 rw 0.54 rt 0.00 | qn 1.57 qbias(heads) [ 0.9  0.1 -0.1 -0.5] | bk  0.41 gk  2.44
   ch  1 bq  -0.04 gq  0.25 | rh 1.71 rw 0.66 rt 0.00 | qn 1.50 qbias(heads) [-0.6  0.5 -0.2  0.4] | bk -0.10 gk  4.19
   ch  0 bq   0.01 gq  0.39 | rh 0.78 rw 1.98 rt 0.00 | qn 1.48 qbias(heads) [ 0.  -0.1  0.6  0.9] | bk -0.89 gk  3.24
   ch 28 bq   0.00 gq  0.37 | rh 1.70 rw 1.35 rt 0.00 | qn 1.50 qbias(heads) [ 0.4 -1.2 -0.1  0.6] | bk  1.06 gk  3.57
   ch 29 bq  -0.00 gq  0.29 | rh 0.37 rw 2.05 rt 0.00 | qn 1.55 qbias(heads) [ 0.1 -0.2 -0.1 -0.1] | bk -0.21 gk  0.65
block 7  medians: |bq| 0.07 gq 0.43 rh 0.56 rw 0.49 rt 0.00 qn 1.56 |bk| 0.26 gk 2.65
   ch 85 bq  -0.51 gq  0.16 | rh 0.88 rw 0.46 rt 0.00 | qn 1.75 qbias(heads) [2.5 2.9 4.6 1.2] | bk  1.57 gk  3.36
   ch 91 bq  -0.46 gq  0.14 | rh 0.37 rw 0.35 rt 0.00 | qn 1.59 qbias(heads) [-0.1  0.   0.  -0.3] | bk  0.94 gk  3.98
   ch 18 bq   0.35 gq  0.28 | rh 1.81 rw 0.66 rt 0.00 | qn 1.50 qbias(heads) [ 1.6  1.4 -1.1 -2. ] | bk -0.52 gk  3.68
   ch 80 bq   0.33 gq  0.46 | rh 0.82 rw 0.64 rt 0.00 | qn 1.52 qbias(heads) [ 1.   0.2 -0.1 -0. ] | bk -0.61 gk  3.01
   ch 69 bq  -0.30 gq  0.41 | rh 0.46 rw 0.47 rt 0.00 | qn 1.52 qbias(heads) [ 0.  -0.7  1.2 -0. ] | bk  0.22 gk  1.88
   ch 93 bq   0.15 gq  0.24 | rh 0.67 rw 1.69 rt 0.00 | qn 1.53 qbias(heads) [-0.8  0.3 -0.1 -0.1] | bk -0.14 gk  1.65
   ch 75 bq   0.14 gq  0.63 | rh 1.94 rw 1.18 rt 0.00 | qn 1.44 qbias(heads) [-2.2 -1.   1.1  1.1] | bk -1.06 gk  1.70
   ch 15 bq   0.09 gq  0.42 | rh 0.74 rw 1.69 rt 0.00 | qn 1.54 qbias(heads) [-0.1 -0.5  0.3 -0.1] | bk  0.08 gk  3.26
   ch  1 bq   0.08 gq  0.88 | rh 0.52 rw 0.66 rt 0.00 | qn 1.63 qbias(heads) [-0.2  0.1  0.   0.2] | bk  0.02 gk  1.32
   ch  0 bq   0.08 gq  0.61 | rh 0.40 rw 0.36 rt 0.00 | qn 1.60 qbias(heads) [ 0.1  0.1 -0.3 -0.4] | bk -0.17 gk  1.77
   ch 46 bq   0.02 gq  0.44 | rh 1.69 rw 0.95 rt 0.00 | qn 1.51 qbias(heads) [-1.3  0.2  0.8  0.5] | bk -0.09 gk  2.99
   ch  2 bq   0.02 gq  0.42 | rh 0.38 rw 0.41 rt 0.00 | qn 1.56 qbias(heads) [-0.  -0.5 -0.2 -0.9] | bk  0.42 gk  2.70
   ch  6 bq   0.00 gq  0.41 | rh 0.43 rw 1.99 rt 0.00 | qn 1.48 qbias(heads) [-0.   0.1 -0.3 -0. ] | bk -0.17 gk  2.67
block 8  medians: |bq| 0.05 gq 0.40 rh 0.54 rw 0.49 rt 0.27 qn 1.56 |bk| 0.23 gk 2.83
   ch 83 bq   0.50 gq  0.10 | rh 0.56 rw 0.28 rt 0.14 | qn 1.62 qbias(heads) [-0.   0.2 -0.3 -0.4] | bk -0.14 gk  4.12
   ch 88 bq  -0.49 gq  0.32 | rh 1.24 rw 0.35 rt 0.52 | qn 1.48 qbias(heads) [ 1.6 -1.8  1.2 -0.1] | bk -1.62 gk  3.78
   ch 85 bq   0.47 gq  0.14 | rh 0.53 rw 0.32 rt 0.30 | qn 1.51 qbias(heads) [-0.6  0.  -1.3  0.3] | bk  0.48 gk  3.81
   ch 76 bq   0.35 gq  0.34 | rh 0.52 rw 0.25 rt 0.12 | qn 1.61 qbias(heads) [-0.1  0.4 -0.5 -0.1] | bk  0.24 gk  3.63
   ch 12 bq  -0.27 gq  0.20 | rh 0.33 rw 0.25 rt 0.38 | qn 1.50 qbias(heads) [ 0.7  0.1 -0.9  0.3] | bk -0.05 gk  4.31
   ch 61 bq   0.16 gq  0.43 | rh 1.47 rw 0.67 rt 0.23 | qn 1.52 qbias(heads) [-0.3  0.4 -0.  -0.6] | bk  0.01 gk  3.03
   ch 20 bq   0.13 gq  0.21 | rh 0.25 rw 0.30 rt 1.23 | qn 1.45 qbias(heads) [-0.4 -0.5 -1.2 -0.5] | bk -0.19 gk  4.08
   ch 53 bq   0.09 gq  0.38 | rh 1.59 rw 0.84 rt 0.93 | qn 1.55 qbias(heads) [-0.1 -0.5  0.2  0.2] | bk  1.01 gk  3.30
   ch 59 bq   0.09 gq  0.39 | rh 0.51 rw 1.70 rt 0.20 | qn 1.56 qbias(heads) [ 0.  -0.2  0.  -0. ] | bk  0.66 gk  2.95
   ch 63 bq   0.06 gq  0.29 | rh 0.39 rw 0.44 rt 1.30 | qn 1.53 qbias(heads) [ 0.3 -0.5  0.1  0.1] | bk  0.13 gk  2.98
   ch 47 bq   0.05 gq  0.56 | rh 0.48 rw 1.78 rt 0.21 | qn 1.51 qbias(heads) [-0.3 -0.  -0.   0.1] | bk  0.37 gk  2.85
   ch 46 bq   0.02 gq  0.36 | rh 0.31 rw 1.85 rt 0.18 | qn 1.59 qbias(heads) [-0.7 -0.  -0.3  0.6] | bk  0.18 gk  2.69
   ch 81 bq   0.00 gq  0.34 | rh 1.47 rw 0.29 rt 0.33 | qn 1.51 qbias(heads) [-0.1  0.9 -0.2  0.2] | bk -0.37 gk  4.07
block 9  medians: |bq| 0.04 gq 0.38 rh 0.54 rw 0.44 rt 0.30 qn 1.57 |bk| 0.14 gk 2.07
   ch 92 bq   0.50 gq  0.21 | rh 0.24 rw 0.45 rt 0.25 | qn 1.56 qbias(heads) [ 0.2 -0.1 -0.3  0. ] | bk  0.83 gk  3.97
   ch 18 bq   0.43 gq  0.04 | rh 0.24 rw 0.52 rt 0.21 | qn 1.51 qbias(heads) [-1.5  0.2  0.3 -0.3] | bk  1.30 gk  2.52
   ch 13 bq  -0.37 gq  0.20 | rh 0.30 rw 0.42 rt 0.21 | qn 1.53 qbias(heads) [-0.3 -0.1  0.3 -0.2] | bk -0.87 gk  3.55
   ch 37 bq   0.31 gq  0.16 | rh 0.74 rw 0.20 rt 0.20 | qn 1.58 qbias(heads) [-2.   2.5  2.8  2.5] | bk  2.00 gk  3.48
   ch 58 bq   0.18 gq  0.46 | rh 0.64 rw 0.34 rt 0.14 | qn 1.64 qbias(heads) [-0.1  0.4  0.7 -0.1] | bk  0.37 gk  2.66
   ch 16 bq   0.12 gq  0.51 | rh 1.38 rw 0.86 rt 0.31 | qn 1.52 qbias(heads) [ 1.3 -0.4 -1.5  0.3] | bk  0.01 gk  2.65
   ch 15 bq  -0.10 gq  0.26 | rh 1.41 rw 0.46 rt 0.24 | qn 1.55 qbias(heads) [ 1.  -0.3 -0.6  0.2] | bk -0.34 gk  2.70
   ch  0 bq   0.09 gq  0.33 | rh 1.06 rw 0.88 rt 0.23 | qn 1.55 qbias(heads) [ 0.2 -0.  -0.5  0.5] | bk -0.32 gk  3.64
   ch 41 bq  -0.06 gq  0.23 | rh 0.70 rw 0.66 rt 1.35 | qn 1.55 qbias(heads) [-1.2  0.1 -0.1  0.2] | bk -0.11 gk  2.18
   ch 51 bq   0.04 gq  0.35 | rh 0.57 rw 1.58 rt 0.47 | qn 1.49 qbias(heads) [-0.5 -0.2  0.8  0.5] | bk  0.07 gk  2.15
   ch  6 bq   0.04 gq  0.47 | rh 0.37 rw 1.69 rt 0.33 | qn 1.57 qbias(heads) [-0.2 -0.2 -0.   0.1] | bk -0.20 gk  1.86
   ch 36 bq   0.01 gq  0.30 | rh 0.42 rw 0.45 rt 1.65 | qn 1.51 qbias(heads) [-0.1 -0.1  0.1 -0.2] | bk -0.17 gk  1.15
   ch 33 bq   0.01 gq  0.27 | rh 0.30 rw 0.46 rt 1.51 | qn 1.54 qbias(heads) [ 0.1 -0.1 -0.1  0.1] | bk -0.06 gk  1.62
   ch 91 bq  -0.00 gq  0.39 | rh 0.30 rw 2.50 rt 0.36 | qn 1.53 qbias(heads) [-0.2 -0.3 -0.2  0.1] | bk  0.15 gk  0.57
block 10  medians: |bq| 0.05 gq 0.34 rh 0.58 rw 0.47 rt 0.29 qn 1.57 |bk| 0.20 gk 2.13
   ch 17 bq   0.41 gq  0.14 | rh 0.42 rw 0.54 rt 0.30 | qn 1.64 qbias(heads) [ 0.3 -0.3  0.   0. ] | bk  0.60 gk  3.80
   ch 52 bq   0.39 gq  0.32 | rh 0.44 rw 0.60 rt 0.32 | qn 1.50 qbias(heads) [ 0.3  1.5 -0.4 -0.2] | bk  0.53 gk  2.69
   ch 66 bq  -0.30 gq  0.27 | rh 0.38 rw 0.52 rt 0.27 | qn 1.53 qbias(heads) [-0.   0.4  0.1  0.3] | bk -0.03 gk  3.67
   ch 28 bq  -0.30 gq  0.25 | rh 0.53 rw 0.50 rt 0.28 | qn 1.51 qbias(heads) [-0.3 -0.2 -0.  -0. ] | bk -0.36 gk  3.35
   ch 31 bq  -0.23 gq  0.35 | rh 1.87 rw 0.87 rt 0.25 | qn 1.51 qbias(heads) [-0.7 -0.4  0.5  0.5] | bk -0.79 gk  2.98
   ch  2 bq   0.17 gq  0.35 | rh 1.71 rw 0.36 rt 0.26 | qn 1.47 qbias(heads) [-0.1 -0.6 -0.1 -0.1] | bk -0.01 gk  3.09
   ch 41 bq   0.08 gq  0.52 | rh 0.42 rw 2.29 rt 0.20 | qn 1.47 qbias(heads) [ 0.2  0.1 -0.  -0.1] | bk  0.19 gk  2.86
   ch  3 bq  -0.08 gq  0.14 | rh 1.54 rw 0.85 rt 0.22 | qn 1.61 qbias(heads) [ 0.2 -0.1 -0.1  0.2] | bk -0.01 gk  3.13
   ch 36 bq   0.08 gq  0.29 | rh 0.41 rw 0.44 rt 1.43 | qn 1.50 qbias(heads) [-0.   0.1  0.3  0. ] | bk  0.00 gk  3.14
   ch  6 bq   0.07 gq  0.30 | rh 0.72 rw 0.54 rt 0.82 | qn 1.55 qbias(heads) [-0.  -0.2 -0.1 -0.6] | bk -0.12 gk  2.15
   ch 72 bq   0.03 gq  0.30 | rh 1.14 rw 2.26 rt 0.29 | qn 1.49 qbias(heads) [-0.3  0.5  0.9 -0.3] | bk -0.06 gk  3.88
   ch 42 bq  -0.01 gq  0.21 | rh 0.99 rw 1.28 rt 1.35 | qn 1.52 qbias(heads) [-0.1  0.3 -0.1 -0.3] | bk -0.11 gk  1.09
block 11  medians: |bq| 0.03 gq 0.56 rh 0.40 rw 0.44 rt 0.28 qn 1.56 |bk| 0.21 gk 1.45
   ch 77 bq   0.52 gq  0.28 | rh 0.31 rw 0.43 rt 0.31 | qn 1.52 qbias(heads) [ 0.2  0.2 -0.5  0.3] | bk  0.08 gk  3.16
   ch 94 bq  -0.42 gq  0.24 | rh 0.31 rw 0.33 rt 0.28 | qn 1.49 qbias(heads) [0.1 0.1 0.4 0.1] | bk -0.54 gk  3.17
   ch 57 bq  -0.35 gq  0.21 | rh 0.31 rw 0.35 rt 0.28 | qn 1.48 qbias(heads) [-0.2 -0.2 -0.2  0.2] | bk -0.38 gk  2.99
   ch 72 bq   0.26 gq -0.03 | rh 0.32 rw 0.50 rt 0.27 | qn 1.57 qbias(heads) [ 0.8 -1.   0.9  0.6] | bk  0.45 gk  2.98
   ch 34 bq   0.22 gq  0.16 | rh 0.22 rw 0.25 rt 0.15 | qn 1.67 qbias(heads) [-2.3  2.4 -2.5 -2.8] | bk  0.82 gk  4.43
   ch 95 bq   0.02 gq  0.61 | rh 0.35 rw 0.37 rt 0.71 | qn 1.55 qbias(heads) [0.  0.2 0.4 0.1] | bk  0.13 gk  1.03
   ch 10 bq  -0.02 gq  0.28 | rh 0.94 rw 1.48 rt 0.89 | qn 1.54 qbias(heads) [0.1 0.  0.9 0.1] | bk  0.02 gk  1.66
   ch  4 bq  -0.02 gq  0.48 | rh 1.58 rw 0.42 rt 0.20 | qn 1.53 qbias(heads) [ 0.  -0.1  0.4 -0.1] | bk -0.13 gk  0.28
   ch 86 bq  -0.02 gq  0.36 | rh 0.66 rw 1.32 rt 0.37 | qn 1.53 qbias(heads) [-0.1  0.2 -0.7 -0.1] | bk  0.71 gk  1.58
   ch 17 bq  -0.01 gq  0.53 | rh 0.76 rw 0.37 rt 0.17 | qn 1.55 qbias(heads) [-0.  -0.  -0.1  0.1] | bk -0.14 gk  1.60
   ch 85 bq  -0.01 gq  0.35 | rh 0.35 rw 0.24 rt 0.57 | qn 1.58 qbias(heads) [-0.1  0.4 -0.1  0.1] | bk -0.26 gk  0.61
   ch 90 bq   0.00 gq  1.17 | rh 0.37 rw 1.76 rt 0.15 | qn 1.53 qbias(heads) [-0.3 -0.1 -0.2 -0. ] | bk  0.14 gk  0.57
block 12  medians: |bq| 0.04 gq 0.61 rh 0.44 rw 0.42 rt 0.32 qn 1.56 |bk| 0.21 gk 1.26
   ch  6 bq   0.19 gq  0.25 | rh 0.50 rw 0.36 rt 0.31 | qn 1.53 qbias(heads) [-0.2  0.1  0.3  0.6] | bk -0.28 gk  2.07
   ch 18 bq   0.17 gq  0.25 | rh 0.39 rw 0.31 rt 0.20 | qn 1.50 qbias(heads) [0.2 0.6 0.2 0.1] | bk  0.04 gk  1.71
   ch 36 bq  -0.12 gq  0.70 | rh 0.43 rw 0.35 rt 0.32 | qn 1.58 qbias(heads) [-0.3  0.1 -0.6 -0.1] | bk  0.24 gk  0.89
   ch 50 bq   0.12 gq  0.44 | rh 0.36 rw 0.32 rt 0.28 | qn 1.52 qbias(heads) [0.1 0.6 0.2 0.2] | bk -0.07 gk  1.64
   ch 52 bq  -0.12 gq  0.11 | rh 0.30 rw 0.29 rt 0.26 | qn 1.65 qbias(heads) [2.7 2.9 2.8 2.8] | bk -0.38 gk  3.83
   ch 72 bq  -0.10 gq  0.82 | rh 0.39 rw 0.58 rt 0.83 | qn 1.52 qbias(heads) [ 0.2 -0.3  0.6 -0.9] | bk -0.66 gk  1.28
   ch 69 bq  -0.09 gq  0.25 | rh 0.54 rw 0.77 rt 0.59 | qn 1.54 qbias(heads) [-0.   0.5 -0.8 -0. ] | bk  0.21 gk  1.37
   ch 28 bq  -0.06 gq  0.51 | rh 0.74 rw 0.46 rt 0.28 | qn 1.55 qbias(heads) [ 0.  -0.3 -0.4  0.1] | bk  0.04 gk  1.02
   ch 95 bq  -0.06 gq  0.50 | rh 1.30 rw 1.21 rt 0.44 | qn 1.55 qbias(heads) [ 0.   0.4 -0.1 -0.2] | bk -0.50 gk  0.54
   ch 75 bq  -0.04 gq  0.60 | rh 0.49 rw 0.68 rt 0.39 | qn 1.53 qbias(heads) [ 0.3  0.2 -0.5 -0.2] | bk  0.19 gk  1.14
   ch 84 bq   0.01 gq  0.56 | rh 0.56 rw 0.58 rt 0.66 | qn 1.60 qbias(heads) [ 0.3  0.1 -0.   0.1] | bk  0.35 gk  1.12
   ch 56 bq   0.01 gq  0.37 | rh 0.73 rw 0.48 rt 0.61 | qn 1.60 qbias(heads) [-0.  -0.1 -0.1 -0.2] | bk -0.02 gk  1.11
block 13  medians: |bq| 0.05 gq 0.66 rh 0.43 rw 0.40 rt 0.32 qn 1.58 |bk| 0.47 gk 1.42
   ch 70 bq  -0.48 gq  0.08 | rh 0.34 rw 0.30 rt 0.20 | qn 1.93 qbias(heads) [2.7 2.7 3.5 4. ] | bk  0.80 gk  4.28
   ch 62 bq  -0.21 gq  0.40 | rh 0.39 rw 0.45 rt 0.29 | qn 1.52 qbias(heads) [-0.5 -0.4 -0.6 -1. ] | bk  0.07 gk  1.58
   ch 12 bq  -0.21 gq  1.32 | rh 0.42 rw 0.49 rt 0.30 | qn 1.63 qbias(heads) [-0.6  0.1
[output cut at 20000 characters]
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
for b in range(1,15):
    p=f'blocks.{b}.attn.'
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    Wq=Q[:d].reshape(H,96,-1); Wk=Q[d:2*d].reshape(H,96,-1)
    def xh(Wx):
        Wn=Wx/np.linalg.norm(Wx,axis=-1,keepdims=True)
        s=np.zeros(96); cnt=0
        for h1 in range(H):
            for h2 in range(h1+1,H):
                s+=(Wn[h1]*Wn[h2]).sum(-1); cnt+=1
        return s/cnt
    xq=xh(Wq); xk=xh(Wk)
    r={x:np.linalg.norm(f(p+f'rel_pos_{x}'),axis=0) for x in 'hwt'}
    gq=f(p+'pool_q.norm_act.0.weight'); gk=f(p+'pool_k.norm_act.0.weight')
    cq=np.linalg.norm(f(p+'pool_q.pool.weight').reshape(96,-1),axis=1)
    order=np.argsort(-np.abs(xq))[:10]
    print('block',b,'median |xq| %.3f |xk| %.3f; rel medians h %.2f w %.2f t %.2f'%(np.median(np.abs(xq)),np.median(np.abs(xk)),np.median(r['h']),np.median(r['w']),np.median(r['t'])))
    for c in order:
        print('    ch %2d xq %5.2f xk %5.2f | rh %.2f rw %.2f rt %.2f | gq %5.2f gk %5.2f cq %.2f'%(c,xq[c],xk[c],r['h'][c],r['w'][c],r['t'][c],gq[c],gk[c],cq[c]))
    from scipy.stats import spearmanr
    print('    spearman |xq| vs rh %.2f rw %.2f rt %.2f max(rh,rw,rt) %.2f'%(spearmanr(np.abs(xq),r['h'])[0],spearmanr(np.abs(xq),r['w'])[0],spearmanr(np.abs(xq),r['t'])[0] if r['t'].std()>0 else np.nan,spearmanr(np.abs(xq),np.maximum(np.maximum(r['h'],r['w']),r['t']))[0]))
```

<details><summary>Sandbox output of code run 17 (13,385 characters)</summary>

```
block 1 median |xq| 0.089 |xk| 0.105; rel medians h 0.54 w 0.48 t 0.00
    ch 79 xq -0.60 xk  0.26 | rh 0.38 rw 0.49 rt 0.00 | gq  0.56 gk  4.49 cq 0.45
    ch 65 xq -0.49 xk -0.11 | rh 0.56 rw 0.62 rt 0.00 | gq  0.38 gk  1.24 cq 0.39
    ch  1 xq  0.45 xk -0.04 | rh 0.75 rw 0.89 rt 0.00 | gq  0.44 gk  3.60 cq 0.39
    ch 86 xq -0.34 xk -0.07 | rh 0.58 rw 0.56 rt 0.00 | gq  0.49 gk  3.16 cq 0.42
    ch 28 xq  0.32 xk  0.29 | rh 0.40 rw 0.57 rt 0.00 | gq  0.74 gk  2.22 cq 0.38
    ch 53 xq  0.31 xk  0.30 | rh 0.58 rw 0.43 rt 0.00 | gq  0.48 gk  1.66 cq 0.40
    ch  2 xq -0.29 xk -0.33 | rh 0.62 rw 0.56 rt 0.00 | gq  0.13 gk  0.85 cq 0.37
    ch 13 xq -0.29 xk -0.17 | rh 0.53 rw 0.44 rt 0.00 | gq  0.01 gk  0.01 cq 0.34
    ch 85 xq  0.28 xk -0.03 | rh 0.55 rw 0.50 rt 0.00 | gq  0.69 gk  2.26 cq 0.39
    ch 40 xq  0.28 xk -0.12 | rh 0.55 rw 0.55 rt 0.00 | gq  0.59 gk  1.54 cq 0.37
    spearman |xq| vs rh -0.12 rw 0.06 rt nan max(rh,rw,rt) -0.06
block 2 median |xq| 0.079 |xk| 0.101; rel medians h 0.57 w 0.55 t 0.00
    ch 58 xq -0.34 xk  0.28 | rh 0.70 rw 0.43 rt 0.00 | gq  0.82 gk  0.90 cq 0.39
    ch 73 xq  0.30 xk  0.15 | rh 0.68 rw 0.63 rt 0.00 | gq  0.48 gk  2.72 cq 0.30
    ch 88 xq -0.29 xk -0.23 | rh 0.51 rw 0.37 rt 0.00 | gq  0.95 gk  2.25 cq 0.38
    ch 62 xq  0.28 xk -0.13 | rh 0.73 rw 0.63 rt 0.00 | gq  0.44 gk  0.82 cq 0.35
    ch 93 xq -0.27 xk  0.11 | rh 0.54 rw 0.47 rt 0.00 | gq  0.67 gk  2.20 cq 0.33
    ch 57 xq  0.26 xk  0.17 | rh 0.73 rw 0.87 rt 0.00 | gq  1.04 gk  1.12 cq 0.34
    ch 89 xq  0.25 xk  0.14 | rh 0.68 rw 0.69 rt 0.00 | gq  0.98 gk  1.20 cq 0.36
    ch 61 xq -0.22 xk  0.25 | rh 0.49 rw 0.48 rt 0.00 | gq  0.55 gk  1.40 cq 0.34
    ch 52 xq -0.20 xk -0.21 | rh 0.51 rw 0.45 rt 0.00 | gq  1.39 gk  0.03 cq 0.32
    ch 51 xq  0.19 xk  0.05 | rh 0.81 rw 0.80 rt 0.00 | gq  0.40 gk  2.87 cq 0.24
    spearman |xq| vs rh 0.13 rw 0.00 rt nan max(rh,rw,rt) 0.04
block 3 median |xq| 0.065 |xk| 0.047; rel medians h 0.70 w 0.51 t 0.00
    ch 46 xq  0.42 xk  0.03 | rh 0.94 rw 1.38 rt 0.00 | gq  0.39 gk  4.23 cq 0.24
    ch 57 xq  0.33 xk  0.08 | rh 1.56 rw 1.42 rt 0.00 | gq  0.36 gk  2.98 cq 0.39
    ch 72 xq  0.31 xk  0.05 | rh 1.73 rw 1.51 rt 0.00 | gq  0.30 gk  2.17 cq 0.31
    ch 55 xq  0.29 xk  0.17 | rh 2.00 rw 1.61 rt 0.00 | gq  0.33 gk  3.72 cq 0.26
    ch 74 xq  0.28 xk  0.14 | rh 1.20 rw 0.79 rt 0.00 | gq  0.34 gk  3.67 cq 0.46
    ch 50 xq  0.27 xk  0.05 | rh 1.11 rw 1.18 rt 0.00 | gq  0.25 gk  3.22 cq 0.35
    ch 29 xq  0.26 xk  0.03 | rh 1.10 rw 1.36 rt 0.00 | gq  0.15 gk  0.97 cq 0.29
    ch 69 xq  0.23 xk  0.06 | rh 0.72 rw 0.90 rt 0.00 | gq  0.22 gk  4.50 cq 0.34
    ch 31 xq  0.19 xk  0.08 | rh 0.73 rw 0.45 rt 0.00 | gq  0.51 gk  3.85 cq 0.39
    ch 17 xq  0.18 xk  0.08 | rh 0.65 rw 0.79 rt 0.00 | gq  0.20 gk  3.77 cq 0.36
    spearman |xq| vs rh 0.23 rw 0.29 rt nan max(rh,rw,rt) 0.32
block 4 median |xq| 0.032 |xk| 0.032; rel medians h 0.41 w 0.42 t 0.00
    ch 62 xq  0.25 xk  0.36 | rh 0.38 rw 0.31 rt 0.00 | gq  0.04 gk  5.33 cq 0.43
    ch 29 xq  0.24 xk  0.33 | rh 0.36 rw 0.29 rt 0.00 | gq  0.07 gk  5.52 cq 0.25
    ch 80 xq  0.21 xk  0.32 | rh 0.28 rw 0.32 rt 0.00 | gq  0.10 gk  3.99 cq 0.47
    ch 11 xq  0.17 xk  0.42 | rh 0.38 rw 0.29 rt 0.00 | gq  0.07 gk  5.40 cq 0.21
    ch 25 xq  0.16 xk  0.01 | rh 0.50 rw 0.42 rt 0.00 | gq  0.30 gk -0.04 cq 0.35
    ch 12 xq  0.13 xk  0.00 | rh 0.48 rw 1.53 rt 0.00 | gq  0.28 gk  3.73 cq 0.20
    ch 17 xq -0.13 xk -0.04 | rh 0.27 rw 0.46 rt 0.00 | gq  0.37 gk  3.23 cq 0.43
    ch 90 xq  0.11 xk -0.00 | rh 1.46 rw 0.39 rt 0.00 | gq  0.29 gk  3.82 cq 0.33
    ch 20 xq  0.09 xk  0.04 | rh 0.54 rw 0.74 rt 0.00 | gq  0.58 gk  2.47 cq 0.35
    ch  2 xq  0.09 xk  0.08 | rh 0.26 rw 0.27 rt 0.00 | gq  0.41 gk  4.49 cq 0.35
    spearman |xq| vs rh 0.14 rw -0.07 rt nan max(rh,rw,rt) 0.06
block 5 median |xq| 0.030 |xk| 0.030; rel medians h 0.59 w 0.43 t 0.00
    ch 64 xq  0.40 xk  0.12 | rh 0.76 rw 0.56 rt 0.00 | gq -0.02 gk  4.35 cq 0.61
    ch 50 xq  0.18 xk  0.05 | rh 2.08 rw 0.83 rt 0.00 | gq  0.30 gk  3.66 cq 0.39
    ch 73 xq  0.15 xk  0.01 | rh 0.43 rw 0.43 rt 0.00 | gq  0.57 gk  2.81 cq 0.38
    ch 36 xq  0.15 xk  0.03 | rh 2.07 rw 1.29 rt 0.00 | gq  0.36 gk  0.85 cq 0.19
    ch 72 xq  0.13 xk -0.02 | rh 0.90 rw 1.01 rt 0.00 | gq  0.52 gk  2.98 cq 0.35
    ch 81 xq  0.13 xk  0.01 | rh 0.51 rw 2.11 rt 0.00 | gq  0.38 gk  3.60 cq 0.30
    ch 53 xq  0.12 xk  0.09 | rh 0.50 rw 0.32 rt 0.00 | gq  0.39 gk  1.83 cq 0.33
    ch 12 xq  0.12 xk  0.17 | rh 0.37 rw 0.36 rt 0.00 | gq  0.21 gk  3.78 cq 0.18
    ch 95 xq  0.11 xk  0.04 | rh 0.41 rw 1.86 rt 0.00 | gq  0.43 gk  3.23 cq 0.30
    ch 90 xq  0.11 xk  0.04 | rh 0.56 rw 0.43 rt 0.00 | gq  0.29 gk  4.26 cq 0.51
    spearman |xq| vs rh 0.11 rw 0.20 rt nan max(rh,rw,rt) 0.14
block 6 median |xq| 0.026 |xk| 0.025; rel medians h 0.50 w 0.41 t 0.00
    ch 87 xq -0.19 xk -0.00 | rh 0.69 rw 0.54 rt 0.00 | gq  0.04 gk  3.52 cq 0.80
    ch 28 xq  0.11 xk -0.02 | rh 1.70 rw 1.35 rt 0.00 | gq  0.37 gk  3.57 cq 0.34
    ch 44 xq  0.10 xk  0.03 | rh 0.34 rw 0.39 rt 0.00 | gq  0.69 gk  1.61 cq 0.38
    ch 71 xq  0.09 xk -0.02 | rh 1.13 rw 0.40 rt 0.00 | gq  0.30 gk  0.66 cq 0.37
    ch 31 xq -0.08 xk -0.08 | rh 0.74 rw 0.60 rt 0.00 | gq  0.29 gk  2.71 cq 0.40
    ch 91 xq -0.08 xk  0.01 | rh 1.56 rw 0.55 rt 0.00 | gq  0.31 gk  2.98 cq 0.34
    ch 57 xq -0.08 xk -0.03 | rh 0.69 rw 0.46 rt 0.00 | gq  0.43 gk  3.83 cq 0.32
    ch 38 xq  0.07 xk  0.22 | rh 0.42 rw 0.37 rt 0.00 | gq  0.12 gk  3.81 cq 0.30
    ch 69 xq -0.07 xk  0.01 | rh 0.41 rw 0.34 rt 0.00 | gq  0.72 gk  1.45 cq 0.35
    ch 90 xq -0.07 xk  0.03 | rh 1.07 rw 0.31 rt 0.00 | gq  0.26 gk  4.27 cq 0.32
    spearman |xq| vs rh 0.18 rw 0.11 rt nan max(rh,rw,rt) 0.15
block 7 median |xq| 0.031 |xk| 0.023; rel medians h 0.56 w 0.49 t 0.00
    ch 85 xq  0.38 xk  0.09 | rh 0.88 rw 0.46 rt 0.00 | gq  0.16 gk  3.36 cq 0.77
    ch 41 xq  0.16 xk  0.15 | rh 0.36 rw 0.76 rt 0.00 | gq  0.56 gk  2.24 cq 0.34
    ch 91 xq  0.12 xk  0.25 | rh 0.37 rw 0.35 rt 0.00 | gq  0.14 gk  3.98 cq 0.33
    ch 17 xq -0.12 xk  0.01 | rh 1.06 rw 0.58 rt 0.00 | gq  0.29 gk  1.84 cq 0.35
    ch 16 xq  0.12 xk  0.07 | rh 0.82 rw 0.76 rt 0.00 | gq  0.41 gk  3.22 cq 0.25
    ch 69 xq  0.11 xk -0.00 | rh 0.46 rw 0.47 rt 0.00 | gq  0.41 gk  1.88 cq 0.26
    ch 75 xq  0.10 xk -0.05 | rh 1.94 rw 1.18 rt 0.00 | gq  0.63 gk  1.70 cq 0.26
    ch 30 xq -0.09 xk  0.07 | rh 0.56 rw 1.41 rt 0.00 | gq  0.43 gk  2.81 cq 0.34
    ch 58 xq -0.09 xk  0.00 | rh 0.25 rw 0.29 rt 0.00 | gq  0.75 gk  1.75 cq 0.34
    ch 49 xq -0.09 xk -0.07 | rh 0.39 rw 0.34 rt 0.00 | gq  0.35 gk  4.90 cq 0.40
    spearman |xq| vs rh -0.08 rw -0.12 rt nan max(rh,rw,rt) -0.06
block 8 median |xq| 0.025 |xk| 0.025; rel medians h 0.54 w 0.49 t 0.27
    ch 72 xq -0.21 xk  0.02 | rh 0.58 rw 0.50 rt 0.23 | gq -0.01 gk  1.02 cq 0.71
    ch 20 xq  0.20 xk  0.21 | rh 0.25 rw 0.30 rt 1.23 | gq  0.21 gk  4.08 cq 0.26
    ch 14 xq  0.16 xk  0.05 | rh 0.67 rw 0.40 rt 0.22 | gq  0.29 gk  4.32 cq 0.35
    ch 88 xq  0.14 xk  0.06 | rh 1.24 rw 0.35 rt 0.52 | gq  0.32 gk  3.78 cq 0.22
    ch 47 xq -0.13 xk  0.07 | rh 0.48 rw 1.78 rt 0.21 | gq  0.56 gk  2.85 cq 0.31
    ch 76 xq  0.12 xk  0.07 | rh 0.52 rw 0.25 rt 0.12 | gq  0.34 gk  3.63 cq 0.37
    ch 59 xq -0.10 xk  0.03 | rh 0.51 rw 1.70 rt 0.20 | gq  0.39 gk  2.95 cq 0.35
    ch 53 xq  0.10 xk  0.02 | rh 1.59 rw 0.84 rt 0.93 | gq  0.38 gk  3.30 cq 0.31
    ch 50 xq  0.10 xk  0.06 | rh 1.12 rw 0.76 rt 0.31 | gq  0.48 gk  3.16 cq 0.31
    ch 30 xq -0.09 xk  0.01 | rh 0.64 rw 0.54 rt 0.21 | gq -0.01 gk  1.20 cq 0.63
    spearman |xq| vs rh 0.14 rw 0.10 rt 0.05 max(rh,rw,rt) 0.19
block 9 median |xq| 0.028 |xk| 0.023; rel medians h 0.54 w 0.44 t 0.30
    ch 77 xq  0.16 xk  0.12 | rh 0.42 rw 0.45 rt 0.22 | gq  0.17 gk  5.90 cq 0.54
    ch 36 xq  0.16 xk -0.02 | rh 0.42 rw 0.45 rt 1.65 | gq  0.30 gk  1.15 cq 0.32
    ch 33 xq  0.15 xk  0.05 | rh 0.30 rw 0.46 rt 1.51 | gq  0.27 gk  1.62 cq 0.33
    ch 41 xq  0.14 xk -0.02 | rh 0.70 rw 0.66 rt 1.35 | gq  0.23 gk  2.18 cq 0.25
    ch 66 xq  0.12 xk -0.05 | rh 0.94 rw 0.97 rt 0.36 | gq  0.21 gk  3.00 cq 0.31
    ch  2 xq  0.11 xk  0.04 | rh 0.92 rw 0.35 rt 0.24 | gq  0.30 gk  3.14 cq 0.44
    ch 51 xq  0.10 xk -0.02 | rh 0.57 rw 1.58 rt 0.47 | gq  0.35 gk  2.15 cq 0.23
    ch 95 xq  0.10 xk  0.04 | rh 1.00 rw 0.39 rt 0.80 | gq  0.34 gk  3.11 cq 0.24
    ch 80 xq -0.08 xk -0.01 | rh 0.80 rw 0.44 rt 0.25 | gq  0.31 gk  4.38 cq 0.29
    ch 93 xq -0.08 xk -0.02 | rh 0.58 rw 0.41 rt 0.24 | gq  0.41 gk  1.75 cq 0.38
    spearman |xq| vs rh -0.02 rw 0.13 rt 0.22 max(rh,rw,rt) 0.24
block 10 median |xq| 0.026 |xk| 0.025; rel medians h 0.58 w 0.47 t 0.29
    ch 13 xq  0.41 xk  0.13 | rh 0.54 rw 0.32 rt 0.34 | gq  0.22 gk  5.14 cq 0.52
    ch 49 xq  0.31 xk  0.14 | rh 0.43 rw 0.50 rt 0.26 | gq  0.08 gk  3.93 cq 0.82
    ch 88 xq  0.14 xk  0.01 | rh 0.70 rw 0.60 rt 0.74 | gq  0.21 gk  3.41 cq 0.45
    ch 86 xq  0.14 xk -0.02 | rh 0.75 rw 0.63 rt 0.32 | gq  0.20 gk  4.97 cq 0.47
    ch 42 xq  0.14 xk  0.05 | rh 0.99 rw 1.28 rt 1.35 | gq  0.21 gk  1.09 cq 0.24
    ch 36 xq  0.13 xk -0.03 | rh 0.41 rw 0.44 rt 1.43 | gq  0.29 gk  3.14 cq 0.34
    ch 71 xq  0.12 xk  0.05 | rh 1.13 rw 0.97 rt 0.20 | gq  0.31 gk  3.17 cq 0.30
    ch 76 xq  0.12 xk  0.16 | rh 0.81 rw 0.62 rt 0.30 | gq  1.04 gk  1.88 cq 0.25
    ch  0 xq  0.10 xk -0.00 | rh 0.47 rw 0.35 rt 0.20 | gq  0.71 gk  1.15 cq 0.34
    ch 17 xq  0.09 xk  0.08 | rh 0.42 rw 0.54 rt 0.30 | gq  0.14 gk  3.80 cq 0.34
    spearman |xq| vs rh 0.13 rw 0.21 rt 0.27 max(rh,rw,rt) 0.16
block 11 median |xq| 0.021 |xk| 0.021; rel medians h 0.40 w 0.44 t 0.28
    ch  2 xq  0.13 xk  0.02 | rh 0.24 rw 0.28 rt 0.31 | gq  0.88 gk  0.65 cq 0.40
    ch 36 xq  0.13 xk  0.20 | rh 0.37 rw 0.45 rt 0.31 | gq  0.25 gk  4.35 cq 0.63
    ch 10 xq  0.09 xk  0.03 | rh 0.94 rw 1.48 rt 0.89 | gq  0.28 gk  1.66 cq 0.34
    ch 12 xq  0.08 xk -0.03 | rh 0.36 rw 0.39 rt 0.17 | gq  0.75 gk  0.69 cq 0.30
    ch 63 xq -0.07 xk -0.05 | rh 0.25 rw 0.30 rt 0.32 | gq  1.24 gk  1.00 cq 0.37
    ch 47 xq -0.06 xk  0.01 | rh 0.43 rw 0.61 rt 0.17 | gq  0.67 gk  1.44 cq 0.30
    ch 90 xq  0.06 xk  0.05 | rh 0.37 rw 1.76 rt 0.15 | gq  1.17 gk  0.57 cq 0.41
    ch 93 xq -0.06 xk -0.00 | rh 0.29 rw 0.42 rt 0.15 | gq  0.85 gk  1.91 cq 0.32
    ch 62 xq -0.06 xk  0.04 | rh 0.33 rw 0.34 rt 0.20 | gq  1.31 gk  0.74 cq 0.31
    ch  0 xq -0.06 xk  0.01 | rh 0.29 rw 0.45 rt 0.39 | gq  0.58 gk  2.09 cq 0.23
    spearman |xq| vs rh -0.07 rw 0.01 rt -0.05 max(rh,rw,rt) -0.01
block 12 median |xq| 0.026 |xk| 0.029; rel medians h 0.44 w 0.42 t 0.32
    ch 76 xq  0.28 xk -0.02 | rh 0.33 rw 0.42 rt 0.38 | gq  1.23 gk  0.47 cq 0.41
    ch 13 xq  0.17 xk  0.02 | rh 0.37 rw 0.42 rt 0.37 | gq  0.98 gk  0.40 cq 0.41
    ch 52 xq  0.15 xk  0.03 | rh 0.30 rw 0.29 rt 0.26 | gq  0.11 gk  3.83 cq 1.68
    ch 18 xq  0.12 xk  0.23 | rh 0.39 rw 0.31 rt 0.20 | gq  0.25 gk  1.71 cq 0.33
    ch 66 xq  0.09 xk  0.06 | rh 0.38 rw 0.28 rt 0.21 | gq  0.09 gk  1.42 cq 0.43
    ch 12 xq -0.09 xk -0.02 | rh 0.47 rw 0.38 rt 0.33 | gq  0.62 gk  1.47 cq 0.24
    ch 40 xq  0.09 xk -0.03 | rh 0.47 rw 0.54 rt 0.26 | gq  0.47 gk  1.27 cq 0.16
    ch 85 xq -0.08 xk -0.09 | rh 0.40 rw 0.39 rt 0.20 | gq  0.92 gk  0.93 cq 0.42
    ch 33 xq  0.08 xk  0.02 | rh 0.23 rw 0.31 rt 0.22 | gq  2.06 gk  0.54 cq 0.39
    ch 80 xq -0.08 xk  0.03 | rh 0.64 rw 0.62 rt 0.42 | gq  0.46 gk  1.04 cq 0.25
    spearman |xq| vs rh -0.01 rw -0.18 rt -0.11 max(rh,rw,rt) -0.06
block 13 median |xq| 0.022 |xk| 0.025; rel medians h 0.43 w 0.40 t 0.32
    ch 70 xq  0.33 xk  0.45 | rh 0.34 rw 0.30 rt 0.20 | gq  0.08 gk  4.28 cq 1.36
    ch 77 xq  0.11 xk  0.00 | rh 0.44 rw 0.78 rt 0.58 | gq  0.40 gk  1.35 cq 0.38
    ch 61 xq  0.11 xk  0.13 | rh 0.39 rw 0.38 rt 0.48 | gq  0.29 gk  1.87 cq 1.12
    ch 57 xq  0.11 xk -0.00 | rh 0.35 rw 0.34 rt 0.38 | gq  0.76 gk  0.75 cq 0.43
    ch 72 xq -0.10 xk -0.01 | rh 0.40 rw 0.30 rt 0.36 | gq  0.36 gk  1.01 cq 0.37
    ch 48 xq  0.10 xk -0.06 | rh 0.37 rw 0.40 rt 0.17 | gq  0.56 gk  1.32 cq 0.33
    ch 66 xq  0.10 xk -0.00 | rh 0.34 rw 0.35 rt 0.23 | gq  0.46 gk  0.98 cq 0.32
    ch 14 xq  0.10 xk  0.02 | rh 0.51 rw 0.37 rt 0.34 | gq  1.14 gk  1.35 cq 0.45
    ch  5 xq  0.09 xk  0.10 | rh 0.24 rw 0.27 rt 0.19 | gq  0.68 gk  1.79 cq 0.23
    ch 85 xq -0.09 xk -0.11 | rh 0.47 rw 0.41 rt 0.24 | gq  0.65 gk  1.19 cq 0.21
    spearman |xq| vs rh -0.29 rw 0.00 rt -0.14 max(rh,rw,rt) -0.23
block 14 median |xq| 0.027 |xk| 0.016; rel medians h 0.37 w 0.36 t 0.29
    ch 66 xq  0.28 xk  0.34 | rh 0.14 rw 0.16 rt 0.23 | gq -0.02 gk  4.20 cq 1.06
    ch 81 xq  0.21 xk  0.04 | rh 1.12 rw 1.23 rt 0.93 | gq  0.49 gk  1.04 cq 0.17
    ch 47 xq  0.21 xk  0.05 | rh 0.32 rw 0.49 rt 0.35 | gq  1.18 gk  1.54 cq 0.33
    ch 29 xq  0.20 xk  0.25 | rh 0.46 rw 0.58 rt 0.61 | gq  0.51 gk  1.42 cq 0.31
    ch 61 xq  0.18 xk  0.01 | rh 1.60 rw 1.37 rt 0.55 | gq  0.43 gk -0.01 cq 0.27
    ch 80 xq  0.15 xk  0.11 | rh 0.38 rw 0.54 rt 0.28 | gq  0.16 gk  4.54 cq 0.75
    ch 20 xq  0.14 xk  0.12 | rh 0.40 rw 0.39 rt 0.38 | gq  0.11 gk  5.17 cq 1.76
    ch 54 xq  0.13 xk  0.04 | rh 0.26 rw 1.23 rt 0.29 | gq  0.65 gk  1.66 cq 0.17
    ch 51 xq  0.13 xk  0.02 | rh 1.62 rw 0.81 rt 0.65 | gq  0.51 gk  2.35 cq 0.24
    ch 43 xq  0.13 xk  0.02 | rh 0.42 rw 1.51 rt 0.30 | gq  0.48 gk  1.62 cq 0.20
    spearman |xq| vs rh 0.12 rw 0.22 rt 0.14 max(rh,rw,rt) 0.26
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def qrows(b):
    Q=f(f'blocks.{b}.attn.qkv.weight'); d=Q.shape[0]//3; H=d//96
    n1=f(f'blocks.{b}.norm1.weight')
    Wq=(Q[:d]*n1[None,:]).reshape(H,96,-1)   # include LN gain so it's in normalized-residual coords
    return Wq.mean(0)  # 96 x 384
ded={}
for b in range(4,14):
    p=f'blocks.{b}.attn.'
    r={x:np.linalg.norm(f(p+f'rel_pos_{x}'),axis=0) for x in 'hwt'}
    ded[b]={x:[c for c in np.argsort(-r[x])[:3] if r[x][c]>1.2] for x in 'hwt'}
    print(b,ded[b])
rows=[];labs=[]
for b in range(4,14):
    M=qrows(b)
    for x in 'hwt':
        for c in ded[b][x]:
            rows.append(M[c]/np.linalg.norm(M[c])); labs.append(f'{b}{x}{c}')
R=np.array(rows); G=R@R.T
print(labs)
for i,l in enumerate(labs):
    print('%6s'%l, ' '.join('%5.2f'%g for g in G[i]))
```

<details><summary>Sandbox output of code run 18 (19,325 characters)</summary>

```
4 {'h': [np.int64(90), np.int64(56), np.int64(43)], 'w': [np.int64(49), np.int64(70), np.int64(12)], 't': []}
5 {'h': [np.int64(48), np.int64(50), np.int64(36)], 'w': [np.int64(81), np.int64(95), np.int64(44)], 't': []}
6 {'h': [np.int64(86), np.int64(1), np.int64(28)], 'w': [np.int64(48), np.int64(29), np.int64(0)], 't': []}
7 {'h': [np.int64(75), np.int64(18), np.int64(46)], 'w': [np.int64(6), np.int64(93), np.int64(15)], 't': []}
8 {'h': [np.int64(53), np.int64(81), np.int64(61)], 'w': [np.int64(46), np.int64(47), np.int64(59)], 't': [np.int64(63), np.int64(20)]}
9 {'h': [np.int64(15), np.int64(16)], 'w': [np.int64(91), np.int64(6), np.int64(51)], 't': [np.int64(36), np.int64(33), np.int64(41)]}
10 {'h': [np.int64(31), np.int64(2), np.int64(3)], 'w': [np.int64(41), np.int64(72), np.int64(42)], 't': [np.int64(36), np.int64(42)]}
11 {'h': [np.int64(4)], 'w': [np.int64(90), np.int64(10), np.int64(86)], 't': []}
12 {'h': [np.int64(95)], 'w': [np.int64(95)], 't': []}
13 {'h': [], 'w': [], 't': []}
['4h90', '4h56', '4h43', '4w49', '4w70', '4w12', '5h48', '5h50', '5h36', '5w81', '5w95', '5w44', '6h86', '6h1', '6h28', '6w48', '6w29', '6w0', '7h75', '7h18', '7h46', '7w6', '7w93', '7w15', '8h53', '8h81', '8h61', '8w46', '8w47', '8w59', '8t63', '8t20', '9h15', '9h16', '9w91', '9w6', '9w51', '9t36', '9t33', '9t41', '10h31', '10h2', '10h3', '10w41', '10w72', '10w42', '10t36', '10t42', '11h4', '11w90', '11w10', '11w86', '12h95', '12w95']
  4h90  1.00 -0.00  0.06  0.07  0.04 -0.02  0.06 -0.00  0.15 -0.13 -0.08 -0.09 -0.14  0.00 -0.12  0.02 -0.08  0.07 -0.09 -0.15  0.00 -0.02  0.00 -0.12 -0.04  0.11 -0.01  0.08 -0.01  0.03  0.03 -0.04 -0.08  0.02  0.01  0.04 -0.02 -0.00 -0.03 -0.00  0.04 -0.07  0.01 -0.06 -0.03 -0.03  0.02 -0.03 -0.11 -0.04  0.07  0.02 -0.04 -0.04
  4h56 -0.00  1.00 -0.11  0.04  0.05 -0.20 -0.19 -0.36 -0.09  0.13  0.01 -0.28 -0.07 -0.17  0.24 -0.01 -0.07 -0.25  0.22  0.04  0.04 -0.05 -0.08 -0.12  0.14 -0.02 -0.18  0.06  0.05 -0.03  0.04 -0.14 -0.05  0.05  0.01 -0.05  0.05 -0.12 -0.17 -0.02  0.05  0.08 -0.11  0.05  0.16  0.06 -0.12  0.06 -0.00 -0.05 -0.10 -0.08  0.06  0.06
  4h43  0.06 -0.11  1.00 -0.24 -0.26 -0.21  0.13 -0.10  0.14  0.01  0.00 -0.05 -0.08 -0.09 -0.03  0.14 -0.02  0.05  0.06 -0.00  0.07  0.04  0.08 -0.06  0.11  0.07  0.03  0.10 -0.04 -0.05 -0.08  0.04 -0.12  0.06  0.08  0.03 -0.03 -0.00  0.05 -0.00  0.18  0.01 -0.01 -0.05  0.01  0.01  0.02  0.01 -0.07 -0.03  0.02  0.07  0.08  0.08
  4w49  0.07  0.04 -0.24  1.00  0.26 -0.13  0.03  0.13  0.12 -0.03 -0.29  0.19 -0.02  0.07 -0.05 -0.02 -0.05 -0.05 -0.03 -0.21  0.03  0.01 -0.12 -0.06 -0.07 -0.08 -0.01 -0.03 -0.07 -0.06  0.00 -0.01 -0.04 -0.04 -0.05  0.01  0.00  0.02 -0.05 -0.04 -0.00  0.05  0.08  0.05 -0.08 -0.03  0.01 -0.03 -0.02  0.16  0.07  0.09  0.00  0.00
  4w70  0.04  0.05 -0.26  0.26  1.00  0.11 -0.05  0.07  0.13  0.00 -0.03  0.02  0.10  0.28 -0.07 -0.11 -0.04 -0.06 -0.08 -0.18  0.03 -0.03 -0.06 -0.02 -0.08 -0.10 -0.02 -0.04 -0.00  0.03 -0.01 -0.02 -0.02 -0.13 -0.02 -0.01 -0.03  0.04 -0.01  0.03 -0.13  0.01  0.09  0.04 -0.07 -0.06 -0.01 -0.06  0.03  0.06  0.06 -0.02 -0.00 -0.00
  4w12 -0.02 -0.20 -0.21 -0.13  0.11  1.00 -0.14  0.18 -0.24 -0.18  0.09  0.04  0.11  0.01 -0.04 -0.14 -0.05  0.21 -0.16  0.00 -0.17 -0.01  0.03  0.09 -0.18 -0.12  0.06 -0.04  0.11  0.06  0.04  0.00  0.06 -0.07 -0.03 -0.02 -0.06 -0.01  0.02 -0.02 -0.13 -0.04  0.10  0.01 -0.10  0.07  0.00  0.07  0.10 -0.01  0.01 -0.02  0.02  0.02
  5h48  0.06 -0.19  0.13  0.03 -0.05 -0.14  1.00  0.26  0.00 -0.02 -0.04  0.26 -0.11  0.13 -0.36  0.09  0.03 -0.05 -0.10 -0.11 -0.13 -0.03  0.11 -0.01 -0.00  0.05  0.25  0.04  0.00  0.05 -0.06  0.25 -0.09 -0.05  0.09  0.06 -0.26  0.13  0.13  0.26 -0.11 -0.01  0.10 -0.07 -0.22 -0.22  0.17 -0.22 -0.07 -0.04 -0.03  0.07 -0.03 -0.03
  5h50 -0.00 -0.36 -0.10  0.13  0.07  0.18  0.26  1.00  0.05 -0.19 -0.06  0.32 -0.04  0.13 -0.44  0.03 -0.03  0.29 -0.41 -0.24 -0.14 -0.12  0.06  0.08 -0.32 -0.01  0.34 -0.08  0.07  0.06 -0.01  0.10 -0.14 -0.11 -0.05 -0.04 -0.25  0.11  0.09  0.03 -0.28 -0.08  0.20  0.00 -0.27  0.01 -0.00  0.01 -0.01  0.05  0.05  0.16 -0.06 -0.06
  5h36  0.15 -0.09  0.14  0.12  0.13 -0.24  0.00  0.05  1.00  0.04 -0.14 -0.04 -0.24  0.22 -0.01  0.05 -0.06  0.05 -0.13 -0.17  0.11  0.05  0.01 -0.09 -0.13  0.03  0.06  0.23 -0.06 -0.13 -0.04 -0.11 -0.10 -0.02  0.13  0.03  0.13 -0.01 -0.03 -0.20  0.01  0.01  0.12  0.03  0.01  0.11 -0.16  0.11 -0.01 -0.02  0.17  0.12  0.06  0.06
  5w81 -0.13  0.13  0.01 -0.03  0.00 -0.18 -0.02 -0.19  0.04  1.00 -0.08 -0.27  0.04  0.05  0.20  0.07 -0.01 -0.38  0.14  0.17  0.16 -0.02 -0.06  0.01  0.15  0.16 -0.06 -0.03 -0.01 -0.13  0.08 -0.01 -0.07  0.07 -0.13  0.01  0.09 -0.02 -0.01  0.19  0.16 -0.02 -0.01  0.09  0.07 -0.12 -0.05 -0.12  0.02  0.08 -0.02 -0.02 -0.08 -0.08
  5w95 -0.08  0.01  0.00 -0.29 -0.03  0.09 -0.04 -0.06 -0.14 -0.08  1.00 -0.04  0.14  0.03 -0.00 -0.17  0.23  0.05  0.05  0.07 -0.12 -0.05  0.03  0.01  0.11  0.09 -0.11 -0.07  0.24  0.08 -0.07 -0.08  0.07 -0.02 -0.02 -0.05  0.05 -0.11 -0.08  0.03 -0.03 -0.00 -0.09 -0.10  0.09 -0.00 -0.02 -0.00  0.07 -0.05 -0.09 -0.04 -0.10 -0.10
  5w44 -0.09 -0.28 -0.05  0.19  0.02  0.04  0.26  0.32 -0.04 -0.27 -0.04  1.00  0.02  0.07 -0.33  0.09  0.05  0.22 -0.22 -0.26 -0.12 -0.04  0.09  0.08 -0.11  0.06  0.25 -0.01  0.01  0.06 -0.04  0.12  0.11 -0.05  0.07 -0.04 -0.17  0.14  0.06  0.01 -0.12 -0.06 -0.06 -0.04 -0.17 -0.05  0.15 -0.05 -0.11  0.06 -0.09  0.06 -0.04 -0.04
  6h86 -0.14 -0.07 -0.08 -0.02  0.10  0.11 -0.11 -0.04 -0.24  0.04  0.14  0.02  1.00 -0.04  0.17 -0.19  0.15 -0.12  0.10  0.02  0.03 -0.04  0.01 -0.04  0.16  0.02 -0.14 -0.07  0.08  0.09 -0.01 -0.04  0.10  0.06 -0.13 -0.01  0.03 -0.09 -0.07  0.12  0.06  0.03 -0.06  0.02  0.11 -0.06  0.03 -0.06 -0.05  0.04 -0.16 -0.03 -0.07 -0.07
   6h1  0.00 -0.17 -0.09  0.07  0.28  0.01  0.13  0.13  0.22  0.05  0.03  0.07 -0.04  1.00 -0.20 -0.09 -0.02  0.06 -0.18 -0.07 -0.07  0.05 -0.03  0.09 -0.14  0.10  0.04 -0.08 -0.03  0.03 -0.03  0.00 -0.05 -0.13  0.04 -0.07  0.10  0.02 -0.04  0.12 -0.13  0.06  0.28  0.00 -0.10 -0.26 -0.04 -0.26  0.07  0.07  0.05 -0.01 -0.05 -0.05
  6h28 -0.12  0.24 -0.03 -0.05 -0.07 -0.04 -0.36 -0.44 -0.01  0.20 -0.00 -0.33  0.17 -0.20  1.00  0.01  0.01 -0.20  0.43  0.16  0.11 -0.01 -0.03 -0.01  0.23 -0.10 -0.27  0.05  0.02 -0.03  0.06 -0.14  0.08  0.13  0.02 -0.02  0.20 -0.06 -0.09 -0.09  0.25  0.03 -0.14  0.07  0.22  0.09 -0.08  0.09  0.00  0.00 -0.09 -0.06  0.04  0.04
  6w48  0.02 -0.01  0.14 -0.02 -0.11 -0.14  0.09  0.03  0.05  0.07 -0.17  0.09 -0.19 -0.09  0.01  1.00 -0.22  0.02  0.01 -0.08  0.00 -0.04  0.16 -0.11  0.10  0.09  0.08  0.14 -0.08 -0.02  0.00  0.05  0.01  0.13  0.12  0.14 -0.07  0.14  0.12 -0.04 -0.08  0.04 -0.00 -0.14  0.03  0.10  0.07  0.10 -0.19 -0.14 -0.06  0.01 -0.01 -0.01
  6w29 -0.08 -0.07 -0.02 -0.05 -0.04 -0.05  0.03 -0.03 -0.06 -0.01  0.23  0.05  0.15 -0.02  0.01 -0.22  1.00 -0.09  0.02 -0.00 -0.08 -0.14 -0.08  0.19  0.07  0.05  0.03 -0.01  0.03  0.08  0.02 -0.07  0.12 -0.05 -0.11 -0.17  0.06 -0.12 -0.06  0.04  0.06 -0.02 -0.08  0.09  0.03 -0.04 -0.01 -0.04  0.02  0.04 -0.04 -0.05 -0.07 -0.07
   6w0  0.07 -0.25  0.05 -0.05 -0.06  0.21 -0.05  0.29  0.05 -0.38  0.05  0.22 -0.12  0.06 -0.20  0.02 -0.09  1.00 -0.44 -0.20 -0.07 -0.02  0.01  0.04 -0.32 -0.03  0.23 -0.03  0.03  0.03 -0.02 -0.12 -0.04  0.00 -0.01 -0.05 -0.19 -0.07 -0.06 -0.22 -0.15 -0.03  0.18 -0.06 -0.29  0.19 -0.16  0.19 -0.06  0.01  0.13  0.21 -0.05 -0.05
  7h75 -0.09  0.22  0.06 -0.03 -0.08 -0.16 -0.10 -0.41 -0.13  0.14  0.05 -0.22  0.10 -0.18  0.43  0.01  0.02 -0.44  1.00  0.32  0.05 -0.03  0.04 -0.03  0.33  0.05 -0.25  0.04 -0.05 -0.03  0.03  0.13  0.13  0.07  0.12  0.05  0.31  0.05  0.01  0.09  0.31  0.04 -0.27  0.06  0.38 -0.06  0.10 -0.06  0.12 -0.03 -0.12 -0.20  0.03  0.03
  7h18 -0.15  0.04 -0.00 -0.21 -0.18  0.00 -0.11 -0.24 -0.17  0.17  0.07 -0.26  0.02 -0.07  0.16 -0.08 -0.00 -0.20  0.32  1.00  0.06  0.09  0.02  0.06  0.09  0.00 -0.02  0.03  0.03 -0.04  0.08  0.05  0.11 -0.08  0.06 -0.00  0.33 -0.02 -0.01  0.03  0.15  0.02 -0.12 -0.01  0.23  0.03 -0.05  0.03  0.11 -0.01 -0.10 -0.19  0.09  0.09
  7h46  0.00  0.04  0.07  0.03  0.03 -0.17 -0.13 -0.14  0.11  0.16 -0.12 -0.12  0.03 -0.07  0.11  0.00 -0.08 -0.07  0.05  0.06  1.00  0.15 -0.11 -0.06 -0.10  0.03 -0.05 -0.06 -0.02 -0.03 -0.09 -0.12  0.14 -0.12 -0.03  0.04  0.12 -0.09 -0.10 -0.12  0.21 -0.05 -0.16 -0.10  0.02 -0.03 -0.03 -0.03 -0.02  0.06  0.00  0.01  0.08  0.08
   7w6 -0.02 -0.05  0.04  0.01 -0.03 -0.01 -0.03 -0.12  0.05 -0.02 -0.05 -0.04 -0.04  0.05 -0.01 -0.04 -0.14 -0.02 -0.03  0.09  0.15  1.00 -0.04 -0.02 -0.05  0.01 -0.09  0.00 -0.10  0.05 -0.06 -0.01  0.08 -0.06 -0.02  0.14  0.07  0.01  0.01 -0.06  0.02  0.02  0.00 -0.01  0.04 -0.02 -0.01 -0.02  0.07  0.05  0.12  0.00 -0.00 -0.00
  7w93  0.00 -0.08  0.08 -0.12 -0.06  0.03  0.11  0.06  0.01 -0.06  0.03  0.09  0.01 -0.03 -0.03  0.16 -0.08  0.01  0.04  0.02 -0.11 -0.04  1.00  0.00  0.03 -0.04  0.10  0.19 -0.20  0.09 -0.06  0.07  0.03  0.08  0.34  0.11 -0.01  0.11  0.14 -0.05 -0.03 -0.14 -0.04 -0.18 -0.01  0.06 -0.08  0.06 -0.18 -0.19 -0.10  0.02  0.11  0.11
  7w15 -0.12 -0.12 -0.06 -0.06 -0.02  0.09 -0.01  0.08 -0.09  0.01  0.01  0.08 -0.04  0.09 -0.01 -0.11  0.19  0.04 -0.03  0.06 -0.06 -0.02  0.00  1.00 -0.04  0.05  0.03  0.00 -0.02  0.17  0.01 -0.00  0.18 -0.07 -0.09 -0.20  0.03 -0.03 -0.03  0.05 -0.02 -0.11 -0.05  0.02 -0.05 -0.06 -0.04 -0.06  0.01 -0.04  0.02 -0.09  0.08  0.08
  8h53 -0.04  0.14  0.11 -0.07 -0.08 -0.18 -0.00 -0.32 -0.13  0.15  0.11 -0.11  0.16 -0.14  0.23  0.10  0.07 -0.32  0.33  0.09 -0.10 -0.05  0.03 -0.04  1.00  0.08 -0.26  0.09  0.12  0.05  0.06  0.10 -0.11  0.23 -0.01  0.04 -0.04  0.07  0.10  0.27  0.22  0.11 -0.09 -0.07  0.21 -0.11  0.12 -0.11 -0.07 -0.07 -0.14 -0.13 -0.09 -0.09
  8h81  0.11 -0.02  0.07 -0.08 -0.10 -0.12  0.05 -0.01  0.03  0.16  0.09  0.06  0.02  0.10 -0.10  0.09  0.05 -0.03  0.05  0.00  0.03  0.01 -0.04  0.05  0.08  1.00 -0.02  0.04  0.04  0.11  0.01  0.05  0.01  0.11 -0.03 -0.13  0.03 -0.06 -0.06  0.17  0.03 -0.10 -0.11  0.08  0.08 -0.17  0.08 -0.17  0.01  0.06 -0.16 -0.10 -0.06 -0.06
  8h61 -0.01 -0.18  0.03 -0.01 -0.02  0.06  0.25  0.34  0.06 -0.06 -0.11  0.25 -0.14  0.04 -0.27  0.08  0.03  0.23 -0.25 -0.02 -0.05 -0.09  0.10  0.03 -0.26 -0.02  1.00  0.13  0.09 -0.00 -0.07  0.02 -0.05 -0.15  0.10  0.00 -0.14  0.08  0.05  0.01 -0.17 -0.13  0.15 -0.12 -0.23 -0.03  0.03 -0.03 -0.02 -0.03  0.10  0.13 -0.03 -0.03
  8w46  0.08  0.06  0.10 -0.03 -0.04 -0.04  0.04 -0.08  0.23 -0.03 -0.07 -0.01 -0.07 -0.08  0.05  0.14 -0.01 -0.03  0.04  0.03 -0.06  0.00  0.19  0.00  0.09  0.04  0.13  1.00 -0.01  0.09  0.04 -0.03  0.04  0.02  0.36  0.17  0.13  0.01  0.01 -0.09  0.01 -0.12 -0.17 -0.11  0.03  0.09  0.04  0.09  0.00 -0.38  0.03 -0.04  0.13  0.13
  8w47 -0.01  0.05 -0.04 -0.07 -0.00  0.11  0.00  0.07 -0.06 -0.01  0.24  0.01  0.08 -0.03  0.02 -0.08  0.03  0.03 -0.05  0.03 -0.02 -0.10 -0.20 -0.02  0.12  0.04  0.09 -0.01  1.00  0.12  0.03 -0.00 -0.05  0.09 -0.10  0.02 -0.09 -0.04 -0.05  0.08 -0.02  0.04  0.06  0.02  0.01 -0.08  0.03 -0.08 -0.04 -0.06 -0.12  0.10 -0.17 -0.17
  8w59  0.03 -0.03 -0.05 -0.06  0.03  0.06  0.05  0.06 -0.13 -0.13  0.08  0.06  0.09  0.03 -0.03 -0.02  0.08  0.03 -0.03 -0.04 -0.03  0.05  0.09  0.17  0.05  0.11 -0.00  0.09  0.12  1.00 -0.04  0.12  0.04 -0.11 -0.09 -0.01 -0.09  0.06  0.11  0.12 -0.05 -0.01  0.04  0.02 -0.01 -0.09  0.10 -0.09 -0.09 -0.07 -0.13  0.02 -0.11 -0.11
  8t63  0.03  0.04 -0.08  0.00 -0.01  0.04 -0.06 -0.01 -0.04  0.08 -0.07 -0.04 -0.01 -0.03  0.06  0.00  0.02 -0.02  0.03  0.08 -0.09 -0.06 -0.06  0.01  0.06  0.01 -0.07  0.04  0.03 -0.04  1.00 -0.26 -0.04  0.04 -0.06 -0.07  0.15 -0.26 -0.25  0.01 -0.05  0.07 -0.00  0.12  0.08  0.02 -0.29  0.02  0.08  0.01 -0.03 -0.06 -0.05 -0.05
  8t20 -0.04 -0.14  0.04 -0.01 -0.02  0.00  0.25  0.10 -0.11 -0.01 -0.08  0.12 -0.04  0.00 -0.14  0.05 -0.07 -0.12  0.13  0.05 -0.12 -0.01  0.07 -0.00  0.10  0.05  0.02 -0.03 -0.00  0.12 -0.26  1.00 -0.14  0.05  0.11  0.04 -0.18  0.47  0.46  0.31  0.05 -0.03 -0.04 -0.02 -0.02 -0.28  0.48 -0.28 -0.03 -0.02 -0.18 -0.07  0.05  0.05
  9h15 -0.08 -0.05 -0.12 -0.04 -0.02  0.06 -0.09 -0.14 -0.10 -0.07  0.07  0.11  0.10 -0.05  0.08  0.01  0.12 -0.04  0.13  0.11  0.14  0.08  0.03  0.18 -0.11  0.01 -0.05  0.04 -0.05  0.04 -0.04 -0.14  1.00 -0.11  0.05 -0.03  0.11 -0.07 -0.13 -0.14  0.04 -0.09 -0.27 -0.09  0.17  0.14 -0.09  0.14  0.05 -0.01 -0.03 -0.18  0.13  0.13
  9h16  0.02  0.05  0.06 -0.04 -0.13 -0.07 -0.05 -0.11 -0.02  0.07 -0.02 -0.05  0.06 -0.13  0.13  0.13 -0.05  0.00  0.07 -0.08 -0.12 -0.06  0.08 -0.07  0.23  0.11 -0.15  0.02  0.09 -0.11  0.04  0.05 -0.11  1.00 -0.04  0.03 -0.16 -0.01  0.01  0.06  0.13  0.02 -0.00 -0.08  0.06  0.07  0.02  0.07 -0.14 -0.10 -0.24  0.10 -0.10 -0.10
  9w91  0.01  0.01  0.08 -0.05 -0.02 -0.03  0.09 -0.05  0.13 -0.13 -0.02  0.07 -0.13  0.04  0.02  0.12 -0.11 -0.01  0.12  0.06 -0.03 -0.02  0.34 -0.09 -0.01 -0.03  0.10  0.36 -0.10 -0.09 -0.06  0.11  0.05 -0.04  1.00  0.11  0.04  0.15  0.06 -0.02  0.00 -0.09 -0.11 -0.26  0.07 -0.02  0.06 -0.02 -0.04 -0.27  0.02 -0.08  0.17  0.17
   9w6  0.04 -0.05  0.03  0.01 -0.01 -0.02  0.06 -0.04  0.03  0.01 -0.05 -0.04 -0.01 -0.07 -0.02  0.14 -0.17 -0.05  0.05 -0.00  0.04  0.14  0.11 -0.20  0.04 -0.13  0.00  0.17  0.02 -0.01 -0.07  0.04 -0.03  0.03  0.11  1.00 -0.05  0.15 -0.01 -0.07  0.06  0.08 -0.03 -0.34 -0.02  0.03  0.07  0.03 -0.10  0.03  0.16  0.09 -0.12 -0.12
  9w51 -0.02  0.05 -0.03  0.00 -0.03 -0.06 -0.26 -0.25  0.13  0.09  0.05 -0.17  0.03  0.10  0.20 -0.07  0.06 -0.19  0.31  0.33  0.12  0.07 -0.01  0.03 -0.04  0.03 -0.14  0.13 -0.09 -0.09  0.15 -0.18  0.11 -0.16  0.04 -0.05  1.00 -0.13 -0.17 -0.15  0.17  0.10 -0.10  0.10  0.26  0.13 -0.16  0.13  0.12 -0.09  0.10 -0.16  0.01  0.01
  9t36 -0.00 -0.12 -0.00  0.02  0.04 -0.01  0.13  0.11 -0.01 -0.02 -0.11  0.14 -0.09  0.02 -0.06  0.14 -0.12 -0.07  0.05 -0.02 -0.09  0.01  0.11 -0.03  0.07 -0.06  0.08  0.01 -0.04  0.06 -0.26  0.47 -0.07 -0.01  0.15  0.15 -0.13  1.00  0.61  0.08  0.06  0.07  0.00 -0.02 -0.11 -0.05  0.45 -0.05 -0.05  0.00  0.02 -0.03  0.00  0.00
  9t33 -0.03 -0.17  0.05 -0.05 -0.01  0.02  0.13  0.09 -0.03 -0.01 -0.08  0.06 -0.07 -0.04 -0.09  0.12 -0.06 -0.06  0.01 -0.01 -0.10  0.01  0.14 -0.03  0.10 -0.06  0.05  0.01 -0.05  0.11 -0.25  0.46 -0.13  0.01  0.06 -0.01 -0.17  0.61  1.00  0.16  0.00  0.02  0.06 -0.01 -0.11 -0.05  0.46 -0.05  0.03 -0.02 -0.02 -0.05  0.01  0.01
  9t41 -0.00 -0.02 -0.00 -0.04  0.03 -0.02  0.26  0.03 -0.20  0.19  0.03  0.01  0.12  0.12 -0.09 -0.04  0.04 -0.22  0.09  0.03 -0.12 -0.06 -0.05  0.05  0.27  0.17  0.01 -0.09  0.08  0.12  0.01  0.31 -0.14  0.06 -0.02 -0.07 -0.15  0.08  0.16  1.00 -0.01  0.00  0.00  0.02  0.11 -0.37  0.21 -0.37  0.06  0.08 -0.16 -0.19 -0.06 -0.06
 10h31  0.04  0.05  0.18 -0.00 -0.13 -0.13 -0.11 -0.28  0.01  0.16 -0.03 -0.12  0.06 -0.13  0.25 -0.08  0.06 -0.15  0.31  0.15  0.21  0.02 -0.03 -0.02  0.22  0.03 -0.17  0.01 -0.02 -0.05 -0.05  0.05  0.04  0.13  0.00  0.06  0.17  0.06  0.00 -0.01  1.00  0.10 -0.22 -0.05  0.10  0.05  0.07  0.05 -0.05  0.04 -0.06 -0.01  0.00  0.00
  10h2 -0.07  0.08  0.01  0.05  0.01 -0.04 -0.01 -0.08  0.01 -0.02 -0.00 -0.06  0.03  0.06  0.03  0.04 -0.02 -0.03  0.04  0.02 -0.05  0.02 -0.14 -0.11  0.11 -0.10 -0.13 -0.12  0.04 -0.01  0.07 -0.03 -0.09  0.02 -0.09  0.08  0.10  0.07  0.02  0.00  0.10  1.00  0.19  0.08  0.09  0.05 -0.04  0.05 -0.10  0.00  0.01 -0.02 -0.11 -0.11
  10h3  0.01 -0.11 -0.01  0.08  0.09  0.10  0.10  0.20  0.12 -0.01 -0.09 -0.06 -0.06  0.28 -0.14 -0.00 -0.08  0.18 -0.27 -0.12 -0.16  0.00 -0.04 -0.05 -0.09 -0.11  0.15 -0.17  0.06  0.04 -0.00 -0.04 -0.27 -0.00 -0.11 -0.03 -0.10  0.00  0.06  0.00 -0.22  0.19  1.00  0.05 -0.34 -0.10 -0.10 -0.10 -0.08  0.07  0.07  0.25 -0.12 -0.12
 10w41 -0.06  0.05 -0.05  0.05  0.04  0.01 -0.07  0.00  0.03  0.09 -0.10 -0.04  0.02  0.00  0.07 -0.14  0.09 -0.06  0.06 -0.01 -0.10 -0.01 -0.18  0.02 -0.07  0.08 -0.12 -0.11  0.02  0.02  0.12 -0.02 -0.09 -0.08 -0.26 -0.34  0.10 -0.02 -0.01  0.02 -0.05  0.08  0.05  1.00  0.07  0.07 -0.05  0.07  0.14  0.13 -0.02  0.02 -0.07 -0.07
 10w72 -0.03  0.16  0.01 -0.08 -0.07 -0.10 -0.22 -0.27  0.01  0.07  0.09 -0.17  0.11 -0.10  0.22  0.03  0.03 -0.29  0.38  0.23  0.02  0.04 -0.01 -0.05  0.21  0.08 -0.23  0.03  0.01 -0.01  0.08 -0.02  0.17  0.06  0.07 -0.02  0.26 -0.11 -0.11  0.11  0.10  0.09 -0.34  0.07  1.00  0.04 -0.06  0.04  0.14 -0.07 -0.11 -0.24  0.03  0.03
 10w42 -0.03  0.06  0.01 -0.03 -0.06  0.07 -0.22  0.01  0.11 -0.12 -0.00 -0.05 -0.06 -0.26  0.09  0.10 -0.04  0.19 -0.06  0.03 -0.03 -0.02  0.06 -0.06 -0.11 -0.17 -0.03  0.09 -0.08 -0.09  0.02 -0.28  0.14  0.07 -0.02  0.03  0.13 -0.05 -0.05 -0.37  0.05  0.05 -0.10  0.07  0.04  1.00 -0.12  1.00  0.04 -0.15  0.18  0.13  0.02  0.02
 10t36  0.02 -0.12  0.02  0.01 -0.01  0.00  0.17 -0.00 -0.16 -0.05 -0.02  0.15  0.03 -0.04 -0.08  0.07 -0.01 -0.16  0.10 -0.05 -0.03 -0.01 -0.08 -0.04  0.12  0.08  0.03  0.04  0.03  0.10 -0.29  0.48 -0.09  0.02  0.06  0.07 -0.16  0.45  0.46  0.21  0.07 -0.04 -0.10 -0.05 -0.06 -0.12  1.00 -0.12 -0.03 -0.05 -0.04 -0.05 -0.00 -0.00
 10t42 -0.03  0.06  0.01 -0.03 -0.06  0.07 -0.22  0.01  0.11 -0.12 -0.00 -0.05 -0.06 -0.26  0.09  0.10 -0.04  0.19 -0.06  0.03 -0.03 -0.02  0.06 -0.06 -0.11 -0.17 -0.03  0.09 -0.08 -0.09  0.02 -0.28  0.14  0.07 -0.02  0.03  0.13 -0.05 -0.05 -0.37  0.05  0.05 -0.10  0.07  0.04  1.00 -0.12  1.00  0.04 -0.15  0.18  0.13  0.02  0.02
  11h4 -0.11 -0.00 -0.07 -0.02  0.03  0.10 -0.07 -0.01 -0.01  0.02  0.07 -0.11 -0.05  0.07  0.00 -0.19  0.02 -0.06  0.12  0.11 -0.02  0.07 -0.18  0.01 -0.07  0.01 -0.02  0.00 -0.04 -0.09  0.08 -0.03  0.05 -0.14 -0.04 -0.10  0.12 -0.05  0.03  0.06 -0.05 -0.10 -0.08  0.14  0.14  0.04 -0.03  0.04  1.00  0.14  0.09 -0.04  0.02  0.02
 11w90 -0.04 -0.05 -0.03  0.16  0.06 -0.01 -0.04  0.05 -0.02  0.08 -0.05  0.06  0.04  0.07  0.00 -0.14  0.04  0.01 -0.03 -0.01  0.06  0.05 -0.19 -0.04 -0.07  0.06 -0.03 -0.38 -0.06 -0.07  0.01 -0.02 -0.01 -0.10 -0.27  0.03 -0.09  0.00 -0.02  0.08  0.04  0.00  0.07  0.13 -0.07 -0.15 -0.05 -0.15  0.14  1.00 -0.03  0.08 -0.05 -0.05
 11w10  0.07 -0.10  0.02  0.07  0.06  0.01 -0.03  0.05  0.17 -0.02 -0.09 -0.09 -0.16  0.05 -0.09 -0.06 -0.04  0.13 -0.12 -0.10  0.00  0.12 -0.10  0.02 -0.14 -0.16  0.10  0.03 -0.12 -0.13 -0.03 -0.18 -0.03 -0.24  0.02  0.16  0.10  0.02 -0.02 -0.16 -0.06  0.01  0.07 -0.02 -0.11  0.18 -0.04  0.18  0.09 -0.03  1.00 -0.04 -0.04 -0.04
 11w86  0.02 -0.08  0.07  0.09 -0.02 -0.02  0.07  0.16  0.12 -0.02 -0.04  0.06 -0.03 -0.01 -0.06  0.01 -0.05  0.21 -0.20 -0.19  0.01  0.00  0.02 -0.09 -0.13 -0.10  0.13 -0.04  0.10  0.02 -0.06 -0.07 -0.18  0.10 -0.08  0.09 -0.16 -0.03 -0.05 -0.19 -0.01 -0.02  0.25  0.02 -0.24  0.13 -0.05  0.13 -0.04  0.08 -0.04  1.00 -0.09 -0.09
 12h95 -0.04  0.06  0.08  0.00 -0.00  0.02 -0.03 -0.06  0.06 -0.08 -0.10 -0.04 -0.07 -0.05  0.04 -0.01 -0.07 -0.05  0.03  0.09  0.08 -0.00  0.11  0.08 -0.09 -0.06 -0.03  0.13 -0.17 -0.11 -0.05  0.05  0.13 -0.10  0.17 -0.12  0.01  0.00  0.01 -0.06  0.00 -0.11 -0.12 -0.07  0.03  0.02 -0.00  0.02  0.02 -0.05 -0.04 -0.09  1.00  1.00
 12w95 -0.04  0.06  0.08  0.00 -0.00  0.02 -0.03 -0.06  0.06 -0.08 -0.10 -0.04 -0.07 -0.05  0.04 -0.01 -0.07 -0.05  0.03  0.09  0.08 -0.00  0.11  0.08 -0.09 -0.06 -0.03  0.13 -0.17 -0.11 -0.05  0.05  0.13 -0.10  0.17 -0.12  0.01  0.00  0.01 -0.06  0.00 -0.11 -0.12 -0.07  0.03  0.02 -0.00  0.02  0.02 -0.05 -0.04 -0.09  1.00  1.00
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def qrows(b,part=0):
    Q=f(f'blocks.{b}.attn.qkv.weight'); d=Q.shape[0]//3; H=d//96
    n1=f(f'blocks.{b}.norm1.weight')
    Wq=(Q[part*d:(part+1)*d]*n1[None,:]).reshape(H,96,-1)
    return Wq
def unit(v): return v/np.linalg.norm(v)
M={b:qrows(b).mean(0) for b in range(4,15)}
dt=unit(unit(M[8][20])+unit(M[9][36])+unit(M[9][33])+unit(M[10][36]))
print('top components of d_t (residual channels):',np.argsort(-np.abs(dt))[:12], dt[np.argsort(-np.abs(dt))[:12]])
for b in range(4,15):
    p=f'blocks.{b}.attn.'
    r={x:np.linalg.norm(f(p+f'rel_pos_{x}'),axis=0) for x in 'hwt'}
    Mb=M[b]; cs=(Mb@dt)/np.linalg.norm(Mb,axis=1)
    o=np.argsort(-np.abs(cs))[:6]
    gq=f(p+'pool_q.norm_act.0.weight')
    print('block',b,'bg std %.3f'%cs.std(), ' | '.join('ch%d cos %.2f (rh %.2f rw %.2f rt %.2f gq %.2f)'%(c,cs[c],r['h'][c],r['w'][c],r['t'][c],gq[c]) for c in o))
```

<details><summary>Sandbox output of code run 19 (3,701 characters)</summary>

```
top components of d_t (residual channels): [ 54 230  20 181 192 159 267  31  45 271 355 140] [ 0.16  0.16 -0.15 -0.14  0.14  0.12 -0.12 -0.12 -0.12 -0.11 -0.11 -0.11]
block 4 bg std 0.062 ch56 cos -0.18 (rh 1.45 rw 0.68 rt 0.00 gq 0.28) | ch3 cos 0.17 (rh 0.38 rw 0.49 rt 0.00 gq 0.46) | ch22 cos 0.16 (rh 0.28 rw 0.34 rt 0.00 gq 0.37) | ch2 cos 0.12 (rh 0.26 rw 0.27 rt 0.00 gq 0.41) | ch27 cos 0.11 (rh 0.73 rw 0.30 rt 0.00 gq 0.37) | ch92 cos -0.11 (rh 0.42 rw 0.31 rt 0.00 gq 0.44)
block 5 bg std 0.082 ch2 cos -0.36 (rh 0.45 rw 0.39 rt 0.00 gq 0.28) | ch48 cos 0.22 (rh 2.20 rw 0.37 rt 0.00 gq 0.52) | ch60 cos 0.21 (rh 0.43 rw 0.26 rt 0.00 gq 0.34) | ch30 cos -0.19 (rh 0.36 rw 0.35 rt 0.00 gq 0.27) | ch38 cos -0.18 (rh 0.38 rw 0.38 rt 0.00 gq 0.36) | ch67 cos 0.17 (rh 0.51 rw 0.40 rt 0.00 gq 0.32)
block 6 bg std 0.082 ch79 cos -0.34 (rh 0.31 rw 0.30 rt 0.00 gq 0.35) | ch9 cos 0.19 (rh 0.38 rw 0.32 rt 0.00 gq 0.41) | ch60 cos 0.19 (rh 0.50 rw 0.51 rt 0.00 gq 0.43) | ch7 cos 0.18 (rh 0.89 rw 1.54 rt 0.00 gq 0.37) | ch63 cos 0.17 (rh 0.37 rw 0.34 rt 0.00 gq 0.27) | ch85 cos -0.16 (rh 1.31 rw 1.13 rt 0.00 gq 0.48)
block 7 bg std 0.075 ch69 cos 0.26 (rh 0.46 rw 0.47 rt 0.00 gq 0.41) | ch5 cos 0.22 (rh 1.09 rw 1.37 rt 0.00 gq 0.48) | ch31 cos -0.18 (rh 0.56 rw 1.51 rt 0.00 gq 0.34) | ch59 cos -0.15 (rh 0.51 rw 0.72 rt 0.00 gq 0.35) | ch53 cos -0.14 (rh 0.79 rw 0.65 rt 0.00 gq 0.41) | ch35 cos 0.13 (rh 0.28 rw 1.65 rt 0.00 gq 0.49)
block 8 bg std 0.123 ch20 cos 0.77 (rh 0.25 rw 0.30 rt 1.23 gq 0.21) | ch63 cos -0.34 (rh 0.39 rw 0.44 rt 1.30 gq 0.29) | ch92 cos -0.32 (rh 0.40 rw 0.44 rt 0.76 gq 0.24) | ch36 cos -0.24 (rh 0.32 rw 0.33 rt 0.91 gq 0.31) | ch93 cos -0.23 (rh 0.56 rw 0.48 rt 0.34 gq 0.51) | ch9 cos -0.20 (rh 0.94 rw 1.13 rt 0.69 gq 0.36)
block 9 bg std 0.138 ch33 cos 0.81 (rh 0.30 rw 0.46 rt 1.51 gq 0.27) | ch36 cos 0.80 (rh 0.42 rw 0.45 rt 1.65 gq 0.30) | ch41 cos 0.24 (rh 0.70 rw 0.66 rt 1.35 gq 0.23) | ch95 cos 0.21 (rh 1.00 rw 0.39 rt 0.80 gq 0.34) | ch51 cos -0.21 (rh 0.57 rw 1.58 rt 0.47 gq 0.35) | ch17 cos 0.19 (rh 0.58 rw 0.35 rt 0.18 gq 0.57)
block 10 bg std 0.099 ch36 cos 0.76 (rh 0.41 rw 0.44 rt 1.43 gq 0.29) | ch5 cos -0.19 (rh 0.50 rw 0.53 rt 0.77 gq 0.28) | ch88 cos -0.18 (rh 0.70 rw 0.60 rt 0.74 gq 0.21) | ch6 cos -0.17 (rh 0.72 rw 0.54 rt 0.82 gq 0.30) | ch42 cos -0.16 (rh 0.99 rw 1.28 rt 1.35 gq 0.21) | ch91 cos 0.15 (rh 0.41 rw 0.39 rt 0.27 gq 0.47)
block 11 bg std 0.058 ch95 cos -0.17 (rh 0.35 rw 0.37 rt 0.71 gq 0.61) | ch11 cos -0.15 (rh 0.45 rw 0.75 rt 0.42 gq 0.04) | ch0 cos -0.13 (rh 0.29 rw 0.45 rt 0.39 gq 0.58) | ch75 cos 0.12 (rh 0.48 rw 0.59 rt 0.28 gq 0.57) | ch30 cos 0.11 (rh 0.51 rw 0.41 rt 0.37 gq 0.55) | ch65 cos -0.11 (rh 0.45 rw 0.35 rt 0.25 gq 0.57)
block 12 bg std 0.066 ch45 cos -0.21 (rh 0.48 rw 0.47 rt 0.47 gq 0.58) | ch76 cos 0.19 (rh 0.33 rw 0.42 rt 0.38 gq 1.23) | ch81 cos 0.15 (rh 0.47 rw 0.43 rt 0.37 gq 0.51) | ch80 cos 0.14 (rh 0.64 rw 0.62 rt 0.42 gq 0.46) | ch57 cos 0.13 (rh 0.59 rw 0.58 rt 0.39 gq 0.65) | ch78 cos 0.13 (rh 0.69 rw 0.39 rt 0.39 gq 0.57)
block 13 bg std 0.048 ch67 cos 0.17 (rh 0.47 rw 0.71 rt 0.34 gq 0.70) | ch28 cos -0.10 (rh 0.37 rw 0.35 rt 0.22 gq 0.04) | ch58 cos -0.10 (rh 0.41 rw 0.37 rt 0.39 gq 0.77) | ch84 cos -0.10 (rh 0.29 rw 0.49 rt 0.24 gq 0.79) | ch32 cos 0.09 (rh 0.40 rw 0.33 rt 0.27 gq 0.88) | ch2 cos -0.09 (rh 0.50 rw 0.41 rt 0.21 gq 0.71)
block 14 bg std 0.055 ch6 cos 0.15 (rh 0.44 rw 0.36 rt 0.41 gq 0.29) | ch10 cos -0.14 (rh 0.63 rw 0.62 rt 0.40 gq 0.54) | ch93 cos -0.12 (rh 0.92 rw 0.66 rt 0.67 gq 0.20) | ch70 cos 0.12 (rh 0.32 rw 0.54 rt 0.22 gq 0.38) | ch48 cos 0.12 (rh 0.44 rw 0.50 rt 0.31 gq 0.55) | ch41 cos -0.10 (rh 0.38 rw 0.59 rt 0.41 gq 0.35)
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def Bmat(b,ax,nrows=None):
    p=f'blocks.{b}.attn.'
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    n1=f(f'blocks.{b}.norm1.weight')
    Wq=(Q[:d]*n1[None,:]).reshape(H,96,-1).mean(0)   # 96 x D, head-avg
    gq=f(p+'pool_q.norm_act.0.weight'); bq=f(p+'pool_q.norm_act.0.bias')
    R=f(p+f'rel_pos_{ax}')
    if nrows: R=R[:nrows]
    return Wq.T@(gq[:,None]*R.T), R@bq   # D x L , L
def cosm(A,B): return (A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum()+1e-30)
for ax,blocks,nr in [('t',range(8,15),None),('h',range(4,14),26),('w',range(4,14),26)]:
    Bs={b:Bmat(b,ax,nr) for b in blocks}
    print('axis',ax,'B cosine across blocks')
    for b in blocks: print(b,' '.join('%5.2f'%cosm(Bs[b][0],Bs[c][0]) for c in blocks), '  ||B|| %.2f'%np.linalg.norm(Bs[b][0]))
    print(' const profile c=R@bq cos across blocks')
    for b in blocks: print(b,' '.join('%5.2f'%cosm(Bs[b][1],Bs[c][1]) for c in blocks), '  ||c|| %.2f'%np.linalg.norm(Bs[b][1]), Bs[b][1] if ax=='t' else '')
```

<details><summary>Sandbox output of code run 20 (4,698 characters)</summary>

```
axis t B cosine across blocks
8  1.00  0.06  0.03 -0.01  0.05 -0.02  0.00   ||B|| 1.47
9  0.06  1.00 -0.04 -0.01  0.02 -0.04  0.02   ||B|| 1.43
10  0.03 -0.04  1.00  0.01 -0.00  0.01  0.01   ||B|| 1.42
11 -0.01 -0.01  0.01  1.00  0.04  0.04  0.01   ||B|| 1.72
12  0.05  0.02 -0.00  0.04  1.00 -0.05  0.04   ||B|| 2.19
13 -0.02 -0.04  0.01  0.04 -0.05  1.00  0.02   ||B|| 2.12
14  0.00  0.02  0.01  0.01  0.04  0.02  1.00   ||B|| 1.24
 const profile c=R@bq cos across blocks
8  1.00  0.54  0.68  0.51 -0.05  0.48 -0.30   ||c|| 0.34 [-0.14 -0.24 -0.09  0.02  0.01 -0.06 -0.   -0.1  -0.04 -0.01 -0.02 -0.06  0.05 -0.03 -0.03]
9  0.54  1.00  0.71  0.28 -0.26  0.09  0.17   ||c|| 0.77 [-0.22 -0.35 -0.34 -0.23 -0.16  0.02  0.08  0.08  0.14  0.04 -0.18 -0.15 -0.26 -0.21 -0.14]
10  0.68  0.71  1.00  0.37  0.29  0.21 -0.03   ||c|| 0.90 [-0.59 -0.38 -0.13 -0.09 -0.21 -0.2  -0.14  0.06  0.04 -0.17 -0.15 -0.27 -0.22 -0.05 -0.02]
11  0.51  0.28  0.37  1.00  0.23  0.17 -0.06   ||c|| 0.86 [-0.14 -0.03 -0.25 -0.05 -0.19 -0.19 -0.27 -0.53 -0.24 -0.06 -0.05 -0.15 -0.01 -0.37 -0.08]
12 -0.05 -0.26  0.29  0.23  1.00 -0.25 -0.28   ||c|| 0.27 [-0.1   0.07  0.09 -0.02 -0.14 -0.09 -0.09 -0.   -0.07 -0.02  0.07 -0.03  0.03  0.07  0.01]
13  0.48  0.09  0.21  0.17 -0.25  1.00 -0.03   ||c|| 0.21 [-0.06 -0.1  -0.01  0.11  0.07  0.04 -0.03 -0.04 -0.04 -0.02  0.04  0.04 -0.06 -0.03 -0.03]
14 -0.30  0.17 -0.03 -0.06 -0.28 -0.03  1.00   ||c|| 0.70 [ 0.27  0.    0.05 -0.05 -0.04  0.13 -0.01 -0.07  0.32 -0.2   0.06 -0.15 -0.41 -0.12  0.18]
axis h B cosine across blocks
4  1.00 -0.05  0.05  0.03 -0.03 -0.03 -0.02  0.00 -0.01 -0.03   ||B|| 1.90
5 -0.05  1.00  0.11  0.04  0.01  0.01  0.00  0.02 -0.00  0.01   ||B|| 3.03
6  0.05  0.11  1.00  0.06  0.02 -0.01 -0.04 -0.01  0.00 -0.02   ||B|| 2.73
7  0.03  0.04  0.06  1.00  0.04 -0.03  0.04 -0.00 -0.03 -0.00   ||B|| 2.98
8 -0.03  0.01  0.02  0.04  1.00 -0.03  0.07  0.04 -0.01 -0.00   ||B|| 2.83
9 -0.03  0.01 -0.01 -0.03 -0.03  1.00  0.00 -0.03 -0.01  0.01   ||B|| 2.35
10 -0.02  0.00 -0.04  0.04  0.07  0.00  1.00 -0.03  0.00 -0.00   ||B|| 2.92
11  0.00  0.02 -0.01 -0.00  0.04 -0.03 -0.03  1.00 -0.01 -0.02   ||B|| 2.41
12 -0.01 -0.00  0.00 -0.03 -0.01 -0.01  0.00 -0.01  1.00  0.02   ||B|| 2.90
13 -0.03  0.01 -0.02 -0.00 -0.00  0.01 -0.00 -0.02  0.02  1.00   ||B|| 3.01
 const profile c=R@bq cos across blocks
4  1.00  0.24 -0.07  0.33  0.18  0.28  0.28  0.23 -0.06 -0.25   ||c|| 1.67 
5  0.24  1.00  0.88  0.08  0.64  0.07  0.40  0.17 -0.05 -0.29   ||c|| 3.92 
6 -0.07  0.88  1.00 -0.16  0.58 -0.21  0.30 -0.07  0.16 -0.28   ||c|| 1.58 
7  0.33  0.08 -0.16  1.00 -0.49  0.33 -0.45  0.32 -0.48  0.11   ||c|| 3.16 
8  0.18  0.64  0.58 -0.49  1.00  0.17  0.85 -0.17  0.03 -0.28   ||c|| 2.25 
9  0.28  0.07 -0.21  0.33  0.17  1.00  0.24  0.15 -0.52  0.04   ||c|| 0.72 
10  0.28  0.40  0.30 -0.45  0.85  0.24  1.00  0.05  0.20 -0.02   ||c|| 2.28 
11  0.23  0.17 -0.07  0.32 -0.17  0.15  0.05  1.00 -0.14  0.32   ||c|| 0.88 
12 -0.06 -0.05  0.16 -0.48  0.03 -0.52  0.20 -0.14  1.00 -0.06   ||c|| 0.56 
13 -0.25 -0.29 -0.28  0.11 -0.28  0.04 -0.02  0.32 -0.06  1.00   ||c|| 0.55 
axis w B cosine across blocks
4  1.00 -0.03 -0.00  0.03 -0.01 -0.00 -0.01 -0.02 -0.01  0.03   ||B|| 1.78
5 -0.03  1.00  0.07 -0.04  0.03  0.04 -0.01  0.03  0.04 -0.01   ||B|| 2.38
6 -0.00  0.07  1.00 -0.03  0.01 -0.05 -0.02 -0.03 -0.00 -0.00   ||B|| 2.55
7  0.03 -0.04 -0.03  1.00 -0.05 -0.03  0.02  0.02  0.01  0.01   ||B|| 2.83
8 -0.01  0.03  0.01 -0.05  1.00  0.07  0.09 -0.03 -0.01  0.00   ||B|| 2.82
9 -0.00  0.04 -0.05 -0.03  0.07  1.00 -0.00 -0.04  0.01  0.02   ||B|| 2.38
10 -0.01 -0.01 -0.02  0.02  0.09 -0.00  1.00 -0.03 -0.01 -0.01   ||B|| 2.65
11 -0.02  0.03 -0.03  0.02 -0.03 -0.04 -0.03  1.00 -0.02 -0.01   ||B|| 3.50
12 -0.01  0.04 -0.00  0.01 -0.01  0.01 -0.01 -0.02  1.00  0.03   ||B|| 2.86
13  0.03 -0.01 -0.00  0.01  0.00  0.02 -0.01 -0.01  0.03  1.00   ||B|| 2.97
 const profile c=R@bq cos across blocks
4  1.00  0.21  0.32  0.39  0.54  0.33  0.16  0.63  0.19 -0.08   ||c|| 1.26 
5  0.21  1.00  0.44  0.58 -0.01  0.40  0.49  0.11  0.48  0.09   ||c|| 2.08 
6  0.32  0.44  1.00  0.85  0.58  0.79  0.68  0.10  0.63 -0.31   ||c|| 0.91 
7  0.39  0.58  0.85  1.00  0.48  0.80  0.87 -0.00  0.62 -0.47   ||c|| 1.49 
8  0.54 -0.01  0.58  0.48  1.00  0.58  0.34  0.38  0.32 -0.16   ||c|| 0.93 
9  0.33  0.40  0.79  0.80  0.58  1.00  0.76  0.09  0.71 -0.25   ||c|| 1.14 
10  0.16  0.49  0.68  0.87  0.34  0.76  1.00 -0.30  0.64 -0.51   ||c|| 2.17 
11  0.63  0.11  0.10 -0.00  0.38  0.09 -0.30  1.00 -0.01  0.48   ||c|| 1.37 
12  0.19  0.48  0.63  0.62  0.32  0.71  0.64 -0.01  1.00 -0.12   ||c|| 0.47 
13 -0.08  0.09 -0.31 -0.47 -0.16 -0.25 -0.51  0.48 -0.12  1.00   ||c|| 0.64
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def rows(b,part):
    Q=f(f'blocks.{b}.attn.qkv.weight'); d=Q.shape[0]//3; H=d//96
    n1=f(f'blocks.{b}.norm1.weight')
    return (Q[part*d:(part+1)*d]*n1[None,:]).reshape(H,96,-1)
def unit(v): return v/np.linalg.norm(v)
Mq={b:rows(b,0) for b in range(4,15)}
dt=unit(unit(Mq[8].mean(0)[20])+unit(Mq[9].mean(0)[36])+unit(Mq[9].mean(0)[33])+unit(Mq[10].mean(0)[36]))
for b,chs in [(5,[2,48,60]),(6,[79,9,60]),(7,[69,5]),(8,[20,63,92,36]),(9,[33,36,41]),(10,[36,42])]:
    Mk=rows(b,1); Mv=rows(b,2)
    p=f'blocks.{b}.attn.'
    gq=f(p+'pool_q.norm_act.0.weight'); gk=f(p+'pool_k.norm_act.0.weight'); bq=f(p+'pool_q.norm_act.0.bias'); bk=f(p+'pool_k.norm_act.0.bias')
    qb=f(p+'qkv.bias'); d=qb.shape[0]//3; H=d//96; qb=qb.reshape(3,H,96)
    for c in chs:
        cq=[(Mq[b][h,c]@dt)/np.linalg.norm(Mq[b][h,c]) for h in range(H)]
        ck=[(Mk[h,c]@dt)/np.linalg.norm(Mk[h,c]) for h in range(H)]
        qk=[(Mq[b][h,c]@Mk[h,c])/np.linalg.norm(Mq[b][h,c])/np.linalg.norm(Mk[h,c]) for h in range(H)]
        print('b%d ch%2d q.dt per head %s | k.dt per head %s | q.k %s | gq %.2f bq %.2f gk %.2f bk %.2f | qbias %s kbias %s'%(b,c,np.round(cq,2),np.round(ck,2),np.round(qk,2),gq[c],bq[c],gk[c],bk[c],np.round(qb[0,:,c],1),np.round(qb[1,:,c],1)))
# what is d_t? relation to norm biases / writers in 384 stage
print('cos(dt, norm1.bias*?)')
for b in range(4,15):
    n1w=f(f'blocks.{b}.norm1.weight'); n1b=f(f'blocks.{b}.norm1.bias')
    print(b,'cos with norm1.bias %.2f'%(unit(n1b)@dt), ' top |dt| comps frac energy top10 %.2f'%(np.sort(dt**2)[-10:].sum()))
# writers along dt (un-normalised coords approx: divide by norm1.weight of block 8)
n1w8=f('blocks.8.norm1.weight')
dres=unit(dt*n1w8)   # direction in residual coords such that LN-scaled read is dt-ish (approx)
for b in range(3,14):
    P=f(f'blocks.{b}.attn.project.0.weight'); C=f(f'blocks.{b}.mlp.3.weight')
    pb=f(f'blocks.{b}.attn.project.0.bias'); cb=f(f'blocks.{b}.mlp.3.bias')
    print(b,'attn.project: ||dres^T P|| %.2f (rand exp %.2f) bias·dres %.2f | mlp.3: ||dres^T C|| %.2f (rand %.2f) bias·dres %.2f'%(np.linalg.norm(dres@P),np.linalg.norm(P)/np.sqrt(384),pb@dres,np.linalg.norm(dres@C),np.linalg.norm(C)/np.sqrt(384),cb@dres))
```

<details><summary>Sandbox output of code run 21 (5,663 characters)</summary>

```
b5 ch 2 q.dt per head [-0.22 -0.19 -0.2  -0.19] | k.dt per head [0.07 0.03 0.14 0.02] | q.k [-0.1  -0.06 -0.1  -0.05] | gq 0.28 bq 0.00 gk 1.35 bk -0.28 | qbias [ 0.1  0.  -0.2  0.1] kbias [ 0.1 -0.1 -0.1 -0. ]
b5 ch48 q.dt per head [0.07 0.19 0.06 0.17] | k.dt per head [-0.02  0.04  0.02 -0.11] | q.k [ 0.13  0.2   0.21 -0.02] | gq 0.52 bq 0.45 gk 2.81 bk 1.79 | qbias [-1.4  1.7 -0.6  0.4] kbias [-0.4  0.6  0.1  1.6]
b5 ch60 q.dt per head [ 0.05 -0.    0.28  0.11] | k.dt per head [0.19 0.   0.03 0.07] | q.k [-0.03  0.15  0.05 -0.03] | gq 0.34 bq 0.01 gk 1.12 bk 0.11 | qbias [-0.1 -0.3  0.2 -0. ] kbias [0.2 0.1 0.  0.1]
b6 ch79 q.dt per head [-0.03 -0.38 -0.21 -0.04] | k.dt per head [ 0.02 -0.08  0.29 -0.02] | q.k [ 0.27  0.13 -0.03  0.28] | gq 0.35 bq 0.00 gk 3.82 bk -0.01 | qbias [ 0.3 -0.3  0.4  0.3] kbias [-0.3 -1.2 -1.3  0.1]
b6 ch 9 q.dt per head [ 0.17  0.17  0.1  -0.07] | k.dt per head [ 0.02  0.07  0.08 -0.12] | q.k [ 0.05  0.1   0.07 -0.07] | gq 0.41 bq -0.04 gk 1.44 bk -0.07 | qbias [ 0.   0.1 -0.1  0.1] kbias [-0.5  0.2 -0.6 -0.3]
b6 ch60 q.dt per head [0.18 0.07 0.06 0.05] | k.dt per head [0.12 0.07 0.05 0.04] | q.k [ 0.04 -0.08 -0.1   0.02] | gq 0.43 bq 0.01 gk 1.81 bk -0.07 | qbias [-0.3  0.6 -0.2 -1.2] kbias [-0.1  0.4  0.2  0.1]
b7 ch69 q.dt per head [0.11 0.21 0.03 0.27] | k.dt per head [ 0.05 -0.09 -0.15  0.1 ] | q.k [ 0.14 -0.04 -0.11  0.13] | gq 0.41 bq -0.30 gk 1.88 bk 0.22 | qbias [ 0.  -0.7  1.2 -0. ] kbias [-1.2 -1.   1.9  0.5]
b7 ch 5 q.dt per head [0.1  0.12 0.06 0.18] | k.dt per head [ 0.06 -0.11 -0.03 -0.03] | q.k [-0.25 -0.34  0.06 -0.68] | gq 0.48 bq 0.05 gk 2.58 bk 0.37 | qbias [ 2.1 -0.2 -0.9  0. ] kbias [-0.7  0.8 -1.4 -0.1]
b8 ch20 q.dt per head [0.41 0.49 0.53 0.51] | k.dt per head [0.08 0.36 0.58 0.5 ] | q.k [0.2  0.16 0.36 0.22] | gq 0.21 bq 0.13 gk 4.08 bk -0.19 | qbias [-0.4 -0.5 -1.2 -0.5] kbias [-0.5 -1.4 -1.8 -1. ]
b8 ch63 q.dt per head [-0.23 -0.06 -0.17 -0.19] | k.dt per head [ 0.31 -0.23  0.05  0.16] | q.k [-0.06  0.14  0.15  0.02] | gq 0.29 bq 0.06 gk 2.98 bk 0.13 | qbias [ 0.3 -0.5  0.1  0.1] kbias [-0.4 -0.2 -0.2 -0.1]
b8 ch92 q.dt per head [-0.14 -0.22 -0.08 -0.16] | k.dt per head [0.17 0.12 0.02 0.15] | q.k [-0.02  0.02  0.08  0.04] | gq 0.24 bq 0.04 gk 0.84 bk -0.06 | qbias [-0.  -0.1  0.1  0.2] kbias [0.2 0.2 0.1 0.2]
b8 ch36 q.dt per head [ 0.03 -0.15 -0.15 -0.24] | k.dt per head [ 0.08  0.09 -0.1  -0.01] | q.k [-0.02  0.03 -0.09  0.12] | gq 0.31 bq 0.04 gk 0.70 bk 0.02 | qbias [ 0.7 -0.3 -0.2 -0. ] kbias [-0.2  0.1  0.1  0. ]
b9 ch33 q.dt per head [0.54 0.61 0.56 0.26] | k.dt per head [-0.26 -0.2  -0.18 -0.12] | q.k [-0.09 -0.05 -0.15 -0.09] | gq 0.27 bq 0.01 gk 1.62 bk -0.06 | qbias [ 0.1 -0.1 -0.1  0.1] kbias [-0.   0.3  0.3 -0.3]
b9 ch36 q.dt per head [0.46 0.58 0.53 0.36] | k.dt per head [ 0.26  0.17  0.31 -0.04] | q.k [ 0.18  0.02  0.06 -0.16] | gq 0.30 bq 0.01 gk 1.15 bk -0.17 | qbias [-0.1 -0.1  0.1 -0.2] kbias [-0.3  0.1 -0.4 -0.3]
b9 ch41 q.dt per head [0.19 0.18 0.22 0.01] | k.dt per head [ 0.   -0.05  0.02  0.04] | q.k [ 0.03 -0.01 -0.04 -0.21] | gq 0.23 bq -0.06 gk 2.18 bk -0.11 | qbias [-1.2  0.1 -0.1  0.2] kbias [ 0.1 -0.2 -0.4  0.1]
b10 ch36 q.dt per head [0.67 0.43 0.23 0.45] | k.dt per head [-0.5  -0.12  0.18 -0.21] | q.k [-0.37 -0.04 -0.16 -0.1 ] | gq 0.29 bq 0.08 gk 3.14 bk 0.00 | qbias [-0.   0.1  0.3  0. ] kbias [ 1.2 -0.2 -0.2  0.3]
b10 ch42 q.dt per head [-0.21 -0.13 -0.   -0.02] | k.dt per head [0.03 0.1  0.03 0.01] | q.k [ 0.02  0.08  0.14 -0.01] | gq 0.21 bq -0.01 gk 1.09 bk -0.11 | qbias [-0.1  0.3 -0.1 -0.3] kbias [ 0.2 -0.   0.   0.3]
cos(dt, norm1.bias*?)
4 cos with norm1.bias 0.04  top |dt| comps frac energy top10 0.18
5 cos with norm1.bias 0.04  top |dt| comps frac energy top10 0.18
6 cos with norm1.bias 0.02  top |dt| comps frac energy top10 0.18
7 cos with norm1.bias 0.08  top |dt| comps frac energy top10 0.18
8 cos with norm1.bias 0.09  top |dt| comps frac energy top10 0.18
9 cos with norm1.bias 0.08  top |dt| comps frac energy top10 0.18
10 cos with norm1.bias 0.10  top |dt| comps frac energy top10 0.18
11 cos with norm1.bias 0.09  top |dt| comps frac energy top10 0.18
12 cos with norm1.bias 0.09  top |dt| comps frac energy top10 0.18
13 cos with norm1.bias 0.07  top |dt| comps frac energy top10 0.18
14 cos with norm1.bias 0.06  top |dt| comps frac energy top10 0.18
3 attn.project: ||dres^T P|| 1.38 (rand exp 1.40) bias·dres -0.22 | mlp.3: ||dres^T C|| 2.82 (rand 2.87) bias·dres 0.12
4 attn.project: ||dres^T P|| 1.81 (rand exp 1.44) bias·dres 0.08 | mlp.3: ||dres^T C|| 3.08 (rand 3.02) bias·dres 0.03
5 attn.project: ||dres^T P|| 1.57 (rand exp 1.43) bias·dres -0.12 | mlp.3: ||dres^T C|| 3.17 (rand 3.22) bias·dres 0.08
6 attn.project: ||dres^T P|| 1.58 (rand exp 1.46) bias·dres -0.33 | mlp.3: ||dres^T C|| 3.42 (rand 3.41) bias·dres 0.05
7 attn.project: ||dres^T P|| 1.50 (rand exp 1.46) bias·dres 0.06 | mlp.3: ||dres^T C|| 3.71 (rand 3.57) bias·dres -0.06
8 attn.project: ||dres^T P|| 1.44 (rand exp 1.46) bias·dres -0.06 | mlp.3: ||dres^T C|| 3.58 (rand 3.72) bias·dres -0.14
9 attn.project: ||dres^T P|| 1.54 (rand exp 1.47) bias·dres -0.08 | mlp.3: ||dres^T C|| 3.67 (rand 3.85) bias·dres -0.14
10 attn.project: ||dres^T P|| 1.37 (rand exp 1.49) bias·dres -0.09 | mlp.3: ||dres^T C|| 3.97 (rand 4.06) bias·dres -0.10
11 attn.project: ||dres^T P|| 1.42 (rand exp 1.49) bias·dres 0.04 | mlp.3: ||dres^T C|| 3.97 (rand 4.14) bias·dres -0.12
12 attn.project: ||dres^T P|| 1.49 (rand exp 1.56) bias·dres -0.01 | mlp.3: ||dres^T C|| 4.02 (rand 4.16) bias·dres -0.21
13 attn.project: ||dres^T P|| 1.59 (rand exp 1.60) bias·dres -0.24 | mlp.3: ||dres^T C|| 3.80 (rand 4.06) bias·dres -0.30
```

</details>

### Turn 22 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
for b,chs in [(8,[20,63,92,36]),(9,[33,36,41]),(10,[36,42,6]),(11,[95,10]),(12,[72]),(14,[81])]:
    R=f(f'blocks.{b}.attn.rel_pos_t'); gq=f(f'blocks.{b}.attn.pool_q.norm_act.0.weight')
    for c in chs:
        print('b%d ch%2d gq %.2f col:'%(b,c,gq[c]), R[:,c])
# top singular vectors of R_t (row space profile) per block
for b in range(8,15):
    R=f(f'blocks.{b}.attn.rel_pos_t')
    U,s,Vt=np.linalg.svd(R,full_matrices=False)
    print('block',b,'sv',s[:6]); 
    for i in range(3): print('   u%d'%i, U[:,i]*np.sign(U[7,i]))
```

<details><summary>Sandbox output of code run 22 (3,953 characters)</summary>

```
b8 ch20 gq 0.21 col: [-0.14 -0.21 -0.27 -0.28 -0.41 -0.49 -0.26 -0.    0.18  0.3   0.38  0.46  0.46  0.31  0.19]
b8 ch63 gq 0.29 col: [-0.04 -0.25 -0.08 -0.17  0.12  0.7   0.77 -0.31 -0.54 -0.18 -0.15  0.02 -0.1  -0.08  0.2 ]
b8 ch92 gq 0.24 col: [-0.03 -0.21 -0.16 -0.2  -0.13  0.04  0.2   0.21  0.29 -0.27 -0.09 -0.15 -0.3  -0.27 -0.08]
b8 ch36 gq 0.31 col: [ 0.06 -0.06 -0.02  0.04 -0.17 -0.41 -0.39 -0.05  0.32  0.44  0.3   0.1   0.08 -0.22 -0.11]
b9 ch33 gq 0.27 col: [ 0.08  0.24  0.38  0.45  0.49  0.42  0.38 -0.03 -0.26 -0.57 -0.51 -0.51 -0.48 -0.38 -0.14]
b9 ch36 gq 0.30 col: [-0.3  -0.3  -0.33 -0.52 -0.58 -0.57 -0.44  0.12  0.47  0.55  0.45  0.48  0.47  0.37  0.07]
b9 ch41 gq 0.23 col: [ 0.35  0.39  0.4   0.33  0.35  0.1  -0.26 -0.53 -0.3   0.05  0.32  0.38  0.37  0.33  0.46]
b10 ch36 gq 0.29 col: [ 0.18  0.28  0.41  0.37  0.48  0.42  0.48  0.13 -0.27 -0.46 -0.36 -0.36 -0.45 -0.4  -0.27]
b10 ch42 gq 0.21 col: [ 0.33  0.37  0.44  0.33  0.27  0.23  0.03 -0.71 -0.31 -0.06  0.16  0.37  0.45  0.38  0.19]
b10 ch 6 gq 0.30 col: [-0.27 -0.2  -0.24 -0.19 -0.22 -0.07  0.15  0.31  0.11  0.08 -0.08 -0.15 -0.3  -0.27 -0.26]
b11 ch95 gq 0.61 col: [-0.03 -0.06 -0.02  0.01  0.04  0.26  0.38  0.02 -0.47 -0.15 -0.15  0.05  0.06  0.09  0.04]
b11 ch10 gq 0.28 col: [ 0.18  0.24  0.21  0.18  0.08 -0.11 -0.33 -0.58  0.05  0.02  0.17  0.15  0.21  0.23  0.11]
b12 ch72 gq 0.82 col: [-0.27  0.11  0.17  0.14  0.1   0.23  0.18 -0.38  0.07  0.15  0.12  0.16  0.17  0.28 -0.37]
b14 ch81 gq 0.49 col: [-0.33 -0.21 -0.15  0.03  0.11  0.48  0.34  0.34 -0.17  0.1  -0.09 -0.15 -0.16 -0.28 -0.22]
block 8 sv [2.52 1.88 1.21 0.95 0.79 0.66]
   u0 [-0.21 -0.22 -0.26 -0.26 -0.19 -0.03  0.21  0.51  0.16 -0.18 -0.26 -0.28 -0.29 -0.31 -0.23]
   u1 [ 0.    0.03 -0.07 -0.03 -0.2  -0.54 -0.55  0.18  0.46  0.25  0.19  0.06  0.11 -0.01 -0.09]
   u2 [-0.22 -0.19 -0.32 -0.28 -0.35 -0.19  0.2   0.13 -0.36 -0.03  0.19  0.36  0.3   0.24  0.27]
block 9 sv [2.86 2.3  1.04 0.81 0.73 0.69]
   u0 [-0.27 -0.31 -0.26 -0.23 -0.18 -0.03  0.22  0.47  0.22 -0.06 -0.23 -0.26 -0.26 -0.25 -0.33]
   u1 [-0.13 -0.18 -0.23 -0.31 -0.35 -0.33 -0.25  0.06  0.24  0.35  0.29  0.31  0.3   0.23  0.05]
   u2 [ 0.07  0.17  0.15  0.02 -0.26 -0.27  0.04  0.48 -0.2  -0.52 -0.25  0.1   0.21  0.35  0.14]
block 10 sv [2.3  1.7  1.02 0.95 0.83 0.75]
   u0 [-0.26 -0.34 -0.29 -0.28 -0.24 -0.18  0.05  0.48  0.18 -0.01 -0.16 -0.23 -0.32 -0.29 -0.18]
   u1 [ 0.19  0.19  0.25  0.26  0.28  0.29  0.42  0.12 -0.12 -0.26 -0.25 -0.25 -0.27 -0.3  -0.26]
   u2 [ 0.62  0.07 -0.24 -0.3   0.1   0.14  0.19  0.21  0.14  0.38  0.13  0.3   0.13 -0.1  -0.24]
block 11 sv [1.91 1.23 1.1  0.91 0.75 0.65]
   u0 [-0.09 -0.24 -0.15 -0.1  -0.05  0.09  0.31  0.73  0.16 -0.11 -0.22 -0.17 -0.24 -0.28 -0.08]
   u1 [ 0.14  0.07  0.32  0.05  0.11  0.24  0.26  0.39 -0.25 -0.2   0.02  0.32  0.27  0.54  0.12]
   u2 [ 0.26  0.14  0.21  0.05 -0.18 -0.35 -0.46  0.42  0.43  0.16  0.26  0.17 -0.07  0.08  0.01]
block 12 sv [1.89 1.51 1.03 0.92 0.8  0.75]
   u0 [ 0.05 -0.27 -0.25 -0.27 -0.25 -0.2  -0.18  0.58  0.03 -0.04 -0.16 -0.15 -0.18 -0.32  0.36]
   u1 [-0.69 -0.25 -0.24 -0.14 -0.19  0.23  0.33  0.02  0.16  0.16  0.09 -0.02 -0.2   0.01 -0.29]
   u2 [-0.09 -0.03  0.16 -0.13 -0.44 -0.29 -0.49  0.14  0.08  0.17  0.16  0.1   0.32  0.33 -0.35]
block 13 sv [1.8  1.32 1.   0.96 0.85 0.8 ]
   u0 [-0.06 -0.28 -0.19 -0.19 -0.13  0.1   0.29  0.62  0.21  0.01 -0.19 -0.26 -0.34 -0.24 -0.16]
   u1 [ 0.28  0.07 -0.18 -0.09 -0.1  -0.22 -0.42  0.39 -0.34 -0.35 -0.14 -0.07 -0.01  0.11  0.46]
   u2 [ 0.06  0.08 -0.14 -0.38 -0.23 -0.28 -0.45  0.12  0.45  0.37  0.18  0.06  0.22  0.11 -0.21]
block 14 sv [2.02 1.36 1.21 1.09 0.94 0.85]
   u0 [-0.14 -0.1  -0.2  -0.25 -0.15  0.13  0.24  0.67  0.15 -0.07 -0.18 -0.25 -0.26 -0.34 -0.11]
   u1 [ 0.39  0.19 -0.15 -0.34 -0.36 -0.44 -0.22  0.01  0.37 -0.13 -0.05  0.03 -0.14  0.18  0.31]
   u2 [ 0.23 -0.23  0.31  0.08 -0.21 -0.21 -0.19  0.39 -0.5  -0.   -0.21 -0.    0.41 -0.11  0.22]
```

</details>

### Turn 23 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
feat={}
for b in range(16):
    p=f'blocks.{b}.attn.'
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    rn=np.linalg.norm(Q,axis=1).reshape(3,H,96).mean(1)
    qb=np.abs(f(p+'qkv.bias').reshape(3,H,96)).mean(1)
    P=f(p+'project.0.weight')
    F={'qn':rn[0],'kn':rn[1],'vn':rn[2],'qb':qb[0],'kb':qb[1],'vb':qb[2],'pn':np.linalg.norm(P,axis=0).reshape(H,96).mean(0)}
    for x in 'qkv':
        F['g'+x]=np.abs(f(p+f'pool_{x}.norm_act.0.weight')); F['b'+x]=np.abs(f(p+f'pool_{x}.norm_act.0.bias')); F['c'+x]=np.linalg.norm(f(p+f'pool_{x}.pool.weight').reshape(96,-1),axis=1)
        K=f(p+f'pool_{x}.pool.weight').reshape(96,-1); F['s'+x]=K.sum(1)   # DC gain signed
    for x in 'hwt': F['r'+x]=np.linalg.norm(f(p+f'rel_pos_{x}'),axis=0)
    feat[b]=F
def cross(a,bn,blocks):
    M=np.array([[spearmanr(feat[i][a],feat[j][bn])[0] if feat[i][a].std()>0 and feat[j][bn].std()>0 else np.nan for j in blocks] for i in blocks])
    return M
blocks=list(range(16))
pairs=[('gq','gk'),('gq','rh'),('gq','rw'),('gq','rt'),('rh','rw'),('gq','cq'),('gk','ck'),('gv','cv'),('gv','vn'),('gv','pn'),('gq','bq'),('gk','bk'),('gv','bv'),('bq','bk'),('bq','bv'),('gk','kn'),('gq','qn'),('cq','qn'),('ck','kn'),('cv','vn'),('bk','kb'),('bq','qb'),('gq','pn'),('bq','rh')]
for a,bn in pairs:
    M=cross(a,bn,blocks)
    d=np.diag(M)
    off=M[~np.eye(16,dtype=bool)]
    z=(d-np.nanmean(off))/np.nanstd(off)
    print('%s(row blk) vs %s(col blk): diag'%(a,bn),np.round(d,2),' offstd %.2f'%np.nanstd(off))
    # flag strong off-diagonal entries
    thr=4*np.nanstd(off)
    idx=np.argwhere((np.abs(M-np.nanmean(off))>thr)&~np.eye(16,dtype=bool))
    if len(idx): print('    strong off-diag:',[(int(i),int(j),round(M[i,j],2)) for i,j in idx])
```

<details><summary>Sandbox output of code run 23 (3,459 characters)</summary>

```
gq(row blk) vs gk(col blk): diag [-0.36  0.26 -0.61  0.2  -0.44 -0.39 -0.38 -0.62 -0.37 -0.29 -0.54 -0.37 -0.22  0.17 -0.2   0.73]  offstd 0.10
gq(row blk) vs rh(col blk): diag [-0.46 -0.1  -0.55 -0.44 -0.34 -0.38 -0.51 -0.38 -0.23 -0.19 -0.13 -0.17 -0.1   0.01  0.05 -0.07]  offstd 0.10
gq(row blk) vs rw(col blk): diag [-0.58 -0.05 -0.35 -0.07 -0.11 -0.38 -0.43 -0.41 -0.06 -0.3  -0.39 -0.12  0.08 -0.18  0.09 -0.17]  offstd 0.10
gq(row blk) vs rt(col blk): diag [  nan   nan   nan   nan   nan   nan   nan   nan -0.22 -0.29 -0.5  -0.25  0.07 -0.16 -0.07  0.01]  offstd 0.10
rh(row blk) vs rw(col blk): diag [0.71 0.3  0.51 0.42 0.18 0.38 0.39 0.53 0.16 0.09 0.31 0.2  0.46 0.18 0.62 0.08]  offstd 0.11
gq(row blk) vs cq(col blk): diag [-0.45 -0.26 -0.13 -0.1  -0.19  0.12  0.17  0.14  0.16 -0.18 -0.29 -0.3  -0.15 -0.54 -0.64  0.04]  offstd 0.10
gk(row blk) vs ck(col blk): diag [-0.08 -0.04 -0.14 -0.15  0.15  0.19  0.26  0.03  0.38  0.28  0.31  0.26 -0.14 -0.19 -0.08 -0.28]  offstd 0.10
gv(row blk) vs cv(col blk): diag [-0.45 -0.46  0.15 -0.66 -0.09 -0.43 -0.29 -0.41 -0.26 -0.46  0.02 -0.45 -0.03 -0.02 -0.77 -0.72]  offstd 0.11
gv(row blk) vs vn(col blk): diag [-0.54 -0.64 -0.06 -0.56 -0.47 -0.23 -0.2  -0.19 -0.33 -0.15  0.11 -0.29  0.09 -0.1  -0.86 -0.58]  offstd 0.10
gv(row blk) vs pn(col blk): diag [-0.09 -0.21 -0.18 -0.24 -0.5  -0.38 -0.38 -0.43 -0.11 -0.23 -0.17 -0.23 -0.01 -0.17 -0.3  -0.41]  offstd 0.10
gq(row blk) vs bq(col blk): diag [-0.14 -0.01 -0.43  0.12 -0.12 -0.01 -0.15  0.03 -0.35 -0.04 -0.05 -0.12  0.06 -0.01 -0.37 -0.38]  offstd 0.10
gk(row blk) vs bk(col blk): diag [ 0.12 -0.31  0.28  0.1   0.32  0.24  0.34  0.31  0.41  0.24  0.16  0.16 -0.02 -0.08  0.05 -0.15]  offstd 0.10
gv(row blk) vs bv(col blk): diag [ 0.05  0.12  0.21  0.03  0.17  0.27  0.25  0.32  0.1  -0.02  0.24  0.09  0.38  0.25 -0.03  0.38]  offstd 0.10
bq(row blk) vs bk(col blk): diag [ 0.35  0.65  0.16  0.67  0.34  0.27  0.37  0.13  0.25  0.25  0.37  0.12  0.07 -0.06  0.07  0.19]  offstd 0.10
bq(row blk) vs bv(col blk): diag [ 0.41  0.81  0.49  0.68  0.45  0.36  0.41  0.35  0.44 -0.25  0.46  0.37  0.15  0.2   0.47 -0.05]  offstd 0.10
gk(row blk) vs kn(col blk): diag [-0.15 -0.11  0.29 -0.23  0.41  0.4   0.25  0.18  0.14  0.49  0.39  0.17 -0.07 -0.31 -0.1  -0.7 ]  offstd 0.10
gq(row blk) vs qn(col blk): diag [-0.14 -0.03  0.05 -0.43 -0.13 -0.02  0.26  0.26  0.27  0.25  0.21  0.16 -0.12 -0.28  0.   -0.3 ]  offstd 0.10
cq(row blk) vs qn(col blk): diag [ 0.72  0.46  0.59  0.51  0.6   0.75  0.66  0.59  0.68  0.21  0.25  0.19  0.59  0.38 -0.37 -0.01]  offstd 0.10
ck(row blk) vs kn(col blk): diag [0.63 0.63 0.34 0.51 0.34 0.59 0.7  0.66 0.61 0.72 0.61 0.74 0.75 0.83 0.73 0.5 ]  offstd 0.10
cv(row blk) vs vn(col blk): diag [0.78 0.76 0.22 0.78 0.18 0.48 0.21 0.54 0.66 0.68 0.82 0.63 0.74 0.88 0.83 0.66]  offstd 0.10
bk(row blk) vs kb(col blk): diag [ 0.23  0.27  0.36  0.32  0.33  0.25  0.31  0.19  0.15  0.11 -0.01  0.1   0.29  0.    0.12  0.07]  offstd 0.10
bq(row blk) vs qb(col blk): diag [ 0.09  0.12  0.47  0.31  0.19  0.08  0.04 -0.08  0.28  0.3   0.05  0.27  0.18  0.03  0.32  0.36]  offstd 0.10
gq(row blk) vs pn(col blk): diag [ 0.01  0.15  0.29 -0.21  0.61  0.59  0.55  0.47  0.46  0.26  0.4   0.33  0.25  0.29  0.38  0.04]  offstd 0.10
bq(row blk) vs rh(col blk): diag [ 0.41  0.03  0.45  0.17 -0.   -0.21  0.13  0.1   0.18  0.04 -0.14 -0.27 -0.16 -0.01 -0.15  0.17]  offstd 0.10
    strong off-diag: [(13, 10, np.float64(-0.41))]
```

</details>

### Turn 24 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
for b in [1,3,12,13,14]:
    p=f'blocks.{b}.attn.'
    K=f(p+'pool_q.pool.weight')[:,0]
    cn=np.linalg.norm(K.reshape(96,-1),axis=1)
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    qn=np.linalg.norm(Q[:d],axis=1).reshape(H,96)
    gq=f(p+'pool_q.norm_act.0.weight'); bq=f(p+'pool_q.norm_act.0.bias')
    print('block',b,'sorted conv norms:',np.sort(cn)[[0,5,24,48,72,90,93,94,95]],'argsort top',np.argsort(-cn)[:6])
    print('   qn mean per channel sorted:',np.sort(qn.mean(0))[[0,5,24,48,72,90,95]],' corr(cn,qn)=%.2f corr(cn,|gq|)=%.2f corr(cn,|bq|)=%.2f'%(spearmanr(cn,qn.mean(0))[0],spearmanr(cn,np.abs(gq))[0],spearmanr(cn,np.abs(bq))[0]))
    E=(K**2).sum(0); print('   energy map',(E/E.sum()).reshape(3,9))
    # same but median-normalised (per-channel normalised kernel) to remove outlier channels
    Kn=K/cn[:,None,None,None]; E=(Kn**2).mean(0); print('   per-channel-normalised energy map',E.reshape(3,9))
    print('   DC sum per channel: mean %.3f, median %.3f; frac positive %.2f'%(K.sum((1,2,3)).mean(),np.median(K.sum((1,2,3))),(K.sum((1,2,3))>0).mean()))
    for c in np.argsort(-cn)[:4]:
        print('   ch',c,'norm %.2f gq %.2f bq %.2f qn %.2f'%(cn[c],gq[c],bq[c],qn.mean(0)[c]),'kernel',K[c].reshape(3,9)[1])
```

<details><summary>Sandbox output of code run 24 (5,801 characters)</summary>

```
block 1 sorted conv norms: [0.241 0.284 0.352 0.38  0.421 0.489 0.516 0.571 0.587] argsort top [73 50 82 27 48 93]
   qn mean per channel sorted: [0.527 0.642 0.754 0.788 0.84  0.896 0.945]  corr(cn,qn)=0.46 corr(cn,|gq|)=-0.26 corr(cn,|bq|)=-0.27
   energy map [[0.013 0.016 0.012 0.017 0.033 0.018 0.012 0.02  0.017]
 [0.046 0.052 0.048 0.055 0.17  0.093 0.044 0.094 0.069]
 [0.015 0.015 0.016 0.019 0.03  0.024 0.015 0.019 0.017]]
   per-channel-normalised energy map [[0.011 0.014 0.011 0.016 0.033 0.018 0.011 0.019 0.016]
 [0.048 0.053 0.048 0.057 0.184 0.096 0.044 0.095 0.071]
 [0.014 0.014 0.014 0.017 0.029 0.022 0.012 0.017 0.015]]
   DC sum per channel: mean 0.017, median 0.005; frac positive 0.51
   ch 73 norm 0.59 gq -0.01 bq 0.01 qn 0.75 kernel [ 0.007 -0.011  0.015  0.009  0.015 -0.008 -0.002  0.008  0.002]
   ch 50 norm 0.57 gq 0.01 bq 0.30 qn 0.80 kernel [0.045 0.09  0.063 0.094 0.1   0.084 0.088 0.106 0.114]
   ch 82 norm 0.52 gq 0.00 bq -0.00 qn 0.81 kernel [-0.192 -0.145 -0.158 -0.163 -0.093 -0.142 -0.188 -0.15  -0.164]
   ch 27 norm 0.49 gq 0.39 bq -0.00 qn 0.90 kernel [-0.008  0.018  0.003  0.039  0.113  0.099 -0.045  0.017  0.012]
block 3 sorted conv norms: [0.147 0.258 0.331 0.37  0.414 0.557 0.617 0.642 0.645] argsort top [25 11 52 83 63 36]
   qn mean per channel sorted: [0.996 1.031 1.07  1.11  1.138 1.332 2.254]  corr(cn,qn)=0.51 corr(cn,|gq|)=-0.10 corr(cn,|bq|)=-0.06
   energy map [[0.009 0.011 0.012 0.012 0.016 0.014 0.011 0.013 0.013]
 [0.053 0.08  0.069 0.065 0.155 0.087 0.065 0.107 0.097]
 [0.011 0.013 0.011 0.012 0.015 0.013 0.013 0.014 0.013]]
   per-channel-normalised energy map [[0.01  0.012 0.011 0.013 0.018 0.013 0.011 0.013 0.013]
 [0.055 0.076 0.068 0.062 0.163 0.084 0.066 0.107 0.099]
 [0.011 0.012 0.01  0.011 0.014 0.01  0.012 0.012 0.012]]
   DC sum per channel: mean -0.002, median 0.023; frac positive 0.51
   ch 25 norm 0.64 gq -0.00 bq 0.22 qn 1.38 kernel [-0.178 -0.199 -0.169 -0.199 -0.251 -0.248 -0.175 -0.277 -0.184]
   ch 11 norm 0.64 gq 0.06 bq 0.30 qn 1.23 kernel [-0.086 -0.202 -0.182 -0.165 -0.215 -0.198 -0.128 -0.191 -0.151]
   ch 52 norm 0.62 gq 0.01 bq -0.02 qn 1.44 kernel [0.045 0.231 0.135 0.148 0.273 0.202 0.092 0.191 0.118]
   ch 83 norm 0.58 gq 0.04 bq 0.01 qn 1.35 kernel [-0.131 -0.211 -0.136 -0.216 -0.206 -0.165 -0.141 -0.183 -0.166]
block 12 sorted conv norms: [0.159 0.231 0.282 0.336 0.389 0.437 0.475 0.513 1.68 ] argsort top [52 45 86  6 56 69]
   qn mean per channel sorted: [1.34  1.469 1.53  1.562 1.598 1.648 1.706]  corr(cn,qn)=0.59 corr(cn,|gq|)=-0.15 corr(cn,|bq|)=0.11
   energy map [[0.028 0.029 0.02  0.022 0.041 0.016 0.02  0.028 0.017]
 [0.046 0.07  0.039 0.043 0.172 0.035 0.046 0.074 0.046]
 [0.018 0.028 0.018 0.018 0.046 0.019 0.019 0.021 0.022]]
   per-channel-normalised energy map [[0.035 0.032 0.027 0.025 0.037 0.019 0.028 0.037 0.023]
 [0.039 0.059 0.035 0.026 0.144 0.02  0.048 0.064 0.051]
 [0.022 0.033 0.024 0.021 0.046 0.023 0.025 0.026 0.032]]
   DC sum per channel: mean -0.091, median -0.002; frac positive 0.50
   ch 52 norm 1.68 gq 0.11 bq -0.12 qn 1.65 kernel [-0.424 -0.593 -0.341 -0.565 -0.837 -0.516 -0.281 -0.543 -0.247]
   ch 45 norm 0.51 gq 0.58 bq -0.04 qn 1.59 kernel [ 0.144  0.145  0.104 -0.039 -0.102 -0.03   0.047  0.122  0.111]
   ch 86 norm 0.48 gq 0.36 bq 0.11 qn 1.69 kernel [-0.004  0.018  0.037 -0.03  -0.087  0.003 -0.154 -0.151 -0.112]
   ch 6 norm 0.47 gq 0.25 bq 0.19 qn 1.53 kernel [0.122 0.163 0.163 0.179 0.101 0.168 0.08  0.121 0.084]
block 13 sorted conv norms: [0.155 0.214 0.277 0.327 0.386 0.49  0.595 1.119 1.357] argsort top [70 61 62 54  4 28]
   qn mean per channel sorted: [1.307 1.471 1.55  1.583 1.625 1.756 1.938]  corr(cn,qn)=0.38 corr(cn,|gq|)=-0.54 corr(cn,|bq|)=0.08
   energy map [[0.022 0.033 0.02  0.022 0.059 0.019 0.022 0.033 0.026]
 [0.037 0.074 0.034 0.035 0.137 0.037 0.038 0.096 0.041]
 [0.016 0.031 0.017 0.018 0.053 0.018 0.018 0.026 0.021]]
   per-channel-normalised energy map [[0.029 0.037 0.031 0.026 0.049 0.026 0.028 0.037 0.034]
 [0.035 0.051 0.032 0.023 0.092 0.028 0.041 0.084 0.048]
 [0.022 0.036 0.022 0.023 0.056 0.021 0.027 0.033 0.029]]
   DC sum per channel: mean -0.095, median -0.068; frac positive 0.43
   ch 70 norm 1.36 gq 0.08 bq -0.48 qn 1.93 kernel [-0.291 -0.556 -0.257 -0.379 -0.648 -0.313 -0.273 -0.478 -0.177]
   ch 61 norm 1.12 gq 0.29 bq -0.09 qn 1.41 kernel [-0.194 -0.364 -0.298 -0.237 -0.568 -0.354 -0.156 -0.411 -0.181]
   ch 62 norm 0.60 gq 0.40 bq -0.21 qn 1.52 kernel [-0.072 -0.201 -0.034 -0.127 -0.366 -0.1   -0.044 -0.216 -0.046]
   ch 54 norm 0.53 gq 0.42 bq 0.02 qn 1.55 kernel [0.095 0.171 0.109 0.124 0.256 0.106 0.045 0.214 0.114]
block 14 sorted conv norms: [0.095 0.119 0.15  0.193 0.266 0.849 1.144 1.513 1.763] argsort top [20 62 58 66 36 53]
   qn mean per channel sorted: [1.399 1.45  1.546 1.599 1.673 1.855 2.072]  corr(cn,qn)=-0.37 corr(cn,|gq|)=-0.64 corr(cn,|bq|)=0.42
   energy map [[0.026 0.01  0.007 0.012 0.015 0.01  0.01  0.012 0.033]
 [0.014 0.051 0.034 0.028 0.242 0.141 0.021 0.145 0.081]
 [0.015 0.007 0.005 0.018 0.012 0.012 0.007 0.015 0.018]]
   per-channel-normalised energy map [[0.037 0.018 0.023 0.03  0.038 0.032 0.031 0.037 0.04 ]
 [0.026 0.039 0.039 0.03  0.102 0.069 0.028 0.068 0.053]
 [0.03  0.027 0.026 0.032 0.03  0.029 0.029 0.027 0.031]]
   DC sum per channel: mean 0.245, median 0.140; frac positive 0.66
   ch 20 norm 1.76 gq 0.11 bq -0.02 qn 1.40 kernel [0.204 0.374 0.283 0.261 0.97  0.705 0.174 0.708 0.505]
   ch 62 norm 1.51 gq 0.10 bq 0.05 qn 1.48 kernel [0.188 0.357 0.269 0.254 0.817 0.603 0.206 0.615 0.424]
   ch 58 norm 1.14 gq 0.13 bq 0.04 qn 1.44 kernel [0.026 0.246 0.17  0.13  0.639 0.488 0.107 0.483 0.323]
   ch 66 norm 1.06 gq -0.02 bq -0.55 qn 1.71 kernel [0.111 0.28  0.229 0.237 0.453 0.352 0.21  0.394 0.348]
```

</details>

### Turn 25 · model

```python
import numpy as np
from scipy.stats import spearmanr
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def crossmat(fa,fb,blocks):
    A=[fa(b) for b in blocks]; B=[fb(b) for b in blocks]
    return np.array([[spearmanr(a,bv)[0] for bv in B] for a in A])
def show(name,M,blocks):
    d=np.diag(M); off=M[~np.eye(len(blocks),dtype=bool)]
    best=[blocks[int(np.argmax(np.abs(M[i]-off.mean())))] for i in range(len(blocks))]
    print(name,'diag',np.round(d,2),'off mean %.2f std %.2f'%(off.mean(),off.std()),'row-argmax block',best)
B384=list(range(4,14))
show('mlp0.bias vs mlp0.rownorm',crossmat(lambda b:f(f'blocks.{b}.mlp.0.bias'),lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=1),B384),B384)
show('mlp0.bias vs mlp3.colnorm',crossmat(lambda b:f(f'blocks.{b}.mlp.0.bias'),lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.3.weight'),axis=0),B384),B384)
show('mlp0.rownorm vs mlp3.colnorm',crossmat(lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=1),lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.3.weight'),axis=0),B384),B384)
show('|qkv.bias| vs qkv.rownorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.attn.qkv.bias')),lambda b:np.linalg.norm(f(f'blocks.{b}.attn.qkv.weight'),axis=1),B384),B384)
show('norm1.w vs qkv.colnorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm1.weight')),lambda b:np.linalg.norm(f(f'blocks.{b}.attn.qkv.weight'),axis=0),B384),B384)
show('norm1.b vs qkv.colnorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm1.bias')),lambda b:np.linalg.norm(f(f'blocks.{b}.attn.qkv.weight'),axis=0),B384),B384)
show('norm1.w vs norm1.b',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm1.weight')),lambda b:np.abs(f(f'blocks.{b}.norm1.bias')),B384),B384)
show('norm2.w vs mlp0.colnorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm2.weight')),lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=0),B384),B384)
show('norm2.b vs mlp0.colnorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm2.bias')),lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.0.weight'),axis=0),B384),B384)
show('norm2.w vs norm2.b',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm2.weight')),lambda b:np.abs(f(f'blocks.{b}.norm2.bias')),B384),B384)
show('aproj.bias vs aproj.rownorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.attn.project.0.bias')),lambda b:np.linalg.norm(f(f'blocks.{b}.attn.project.0.weight'),axis=1),B384),B384)
show('mlp3.bias vs mlp3.rownorm',crossmat(lambda b:np.abs(f(f'blocks.{b}.mlp.3.bias')),lambda b:np.linalg.norm(f(f'blocks.{b}.mlp.3.weight'),axis=1),B384),B384)
show('norm2.w(b) vs aproj.rownorm(b)',crossmat(lambda b:np.abs(f(f'blocks.{b}.norm2.weight')),lambda b:np.linalg.norm(f(f'blocks.{b}.attn.project.0.weight'),axis=1),B384),B384)
# exact norm2.weight * mlp0 direct: mean mlp.0.weight negative sign check & row sums of outlier channel
for b in range(16):
    C=f(f'blocks.{b}.mlp.3.weight'); A=f(f'blocks.{b}.mlp.0.weight'); P=f(f'blocks.{b}.attn.project.0.weight')
    oc={96:57,192:93,384:101,768:378}[C.shape[0]]
    n2w=f(f'blocks.{b}.norm2.weight'); n2b=f(f'blocks.{b}.norm2.bias')
    pre=A@n2b+f(f'blocks.{b}.mlp.0.bias')
    print(b,'mlp3 row[%d] mean %.4f, bias %.2f | attn.proj row mean %.4f bias %.2f | mlp0 mean %.4f | mlp0 "const-input" preact mean %.2f frac>0 %.3f | norm2.w[oc] %.3f norm2.b[oc] %.2f'%(oc,C[oc].mean(),f(f'blocks.{b}.mlp.3.bias')[oc],P[oc].mean(),f(f'blocks.{b}.attn.project.0.bias')[oc],A.mean(),pre.mean(),(pre>0).mean(),n2w[oc],n2b[oc]))
```

<details><summary>Sandbox output of code run 25 (5,184 characters)</summary>

```
mlp0.bias vs mlp0.rownorm diag [-0.58 -0.43 -0.21 -0.14 -0.12 -0.   -0.14 -0.06 -0.18 -0.07] off mean -0.00 std 0.03 row-argmax block [4, 5, 6, 7, 8, 5, 10, 11, 12, 13]
mlp0.bias vs mlp3.colnorm diag [-0.3  -0.41 -0.32 -0.31 -0.32 -0.27 -0.38 -0.29 -0.31 -0.28] off mean 0.00 std 0.03 row-argmax block [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
mlp0.rownorm vs mlp3.colnorm diag [0.32 0.39 0.41 0.54 0.64 0.63 0.63 0.59 0.52 0.41] off mean 0.00 std 0.02 row-argmax block [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
|qkv.bias| vs qkv.rownorm diag [ 0.02 -0.09  0.04  0.04  0.01 -0.01 -0.03 -0.04 -0.02  0.05] off mean -0.03 std 0.04 row-argmax block [7, 11, 6, 7, 6, 8, 6, 9, 11, 13]
norm1.w vs qkv.colnorm diag [-0.08 -0.02 -0.26 -0.42 -0.49 -0.42 -0.45 -0.39 -0.3  -0.34] off mean -0.18 std 0.15 row-argmax block [5, 4, 4, 4, 8, 8, 10, 5, 5, 5]
norm1.b vs qkv.colnorm diag [ 0.01 -0.09  0.01  0.02 -0.01  0.07  0.1  -0.05  0.11  0.15] off mean 0.05 std 0.05 row-argmax block [10, 5, 5, 5, 5, 5, 5, 13, 13, 13]
norm1.w vs norm1.b diag [ 0.08 -0.08 -0.12 -0.11 -0.12 -0.08  0.    0.01 -0.1  -0.06] off mean -0.11 std 0.04 row-argmax block [4, 4, 4, 8, 11, 10, 10, 10, 5, 5]
norm2.w vs mlp0.colnorm diag [-0.04  0.19  0.21  0.2   0.03 -0.06 -0.31 -0.3  -0.29 -0.22] off mean 0.01 std 0.19 row-argmax block [9, 4, 4, 4, 4, 4, 10, 10, 11, 12]
norm2.b vs mlp0.colnorm diag [ 0.4   0.39  0.21  0.05 -0.13 -0.23 -0.41 -0.31 -0.24 -0.22] off mean -0.03 std 0.15 row-argmax block [4, 5, 5, 4, 10, 10, 10, 11, 12, 13]
norm2.w vs norm2.b diag [0.12 0.23 0.38 0.34 0.33 0.34 0.45 0.41 0.34 0.27] off mean 0.22 std 0.11 row-argmax block [5, 13, 6, 6, 6, 10, 10, 10, 10, 11]
aproj.bias vs aproj.rownorm diag [ 0.14  0.09  0.05  0.16  0.01 -0.01  0.04  0.14  0.1   0.06] off mean 0.04 std 0.06 row-argmax block [5, 7, 7, 9, 12, 12, 12, 11, 4, 6]
mlp3.bias vs mlp3.rownorm diag [ 0.05  0.05  0.08  0.02 -0.01 -0.02 -0.13 -0.18 -0.08  0.04] off mean -0.02 std 0.07 row-argmax block [10, 7, 6, 6, 13, 11, 11, 10, 13, 10]
norm2.w(b) vs aproj.rownorm(b) diag [ 0.41  0.44  0.4   0.38  0.51  0.45  0.34  0.27 -0.02  0.19] off mean 0.24 std 0.13 row-argmax block [12, 12, 12, 12, 8, 8, 8, 12, 12, 12]
0 mlp3 row[57] mean -0.0069, bias 0.09 | attn.proj row mean -0.0200 bias 2.65 | mlp0 mean -0.0003 | mlp0 "const-input" preact mean 0.00 frac>0 0.380 | norm2.w[oc] 0.361 norm2.b[oc] -0.81
1 mlp3 row[93] mean 0.0285, bias -5.13 | attn.proj row mean -0.0263 bias -2.04 | mlp0 mean -0.0193 | mlp0 "const-input" preact mean -0.90 frac>0 0.081 | norm2.w[oc] 0.300 norm2.b[oc] 1.33
2 mlp3 row[93] mean -0.0191, bias -6.06 | attn.proj row mean -0.0014 bias -2.81 | mlp0 mean -0.0010 | mlp0 "const-input" preact mean -0.21 frac>0 0.087 | norm2.w[oc] 0.202 norm2.b[oc] 1.50
3 mlp3 row[101] mean 0.0428, bias 3.71 | attn.proj row mean -0.0005 bias 2.10 | mlp0 mean -0.0127 | mlp0 "const-input" preact mean -1.62 frac>0 0.001 | norm2.w[oc] 0.246 norm2.b[oc] -0.71
4 mlp3 row[101] mean -0.0106, bias 3.86 | attn.proj row mean 0.0132 bias 2.15 | mlp0 mean -0.0095 | mlp0 "const-input" preact mean -1.71 frac>0 0.000 | norm2.w[oc] 0.147 norm2.b[oc] -0.80
5 mlp3 row[101] mean -0.0300, bias 3.47 | attn.proj row mean -0.0114 bias 1.65 | mlp0 mean -0.0069 | mlp0 "const-input" preact mean -1.75 frac>0 0.001 | norm2.w[oc] 0.114 norm2.b[oc] -0.84
6 mlp3 row[101] mean -0.0510, bias 4.00 | attn.proj row mean -0.0155 bias 1.22 | mlp0 mean -0.0056 | mlp0 "const-input" preact mean -1.81 frac>0 0.001 | norm2.w[oc] 0.096 norm2.b[oc] -0.84
7 mlp3 row[101] mean -0.0937, bias 4.37 | attn.proj row mean -0.0250 bias 1.08 | mlp0 mean -0.0040 | mlp0 "const-input" preact mean -1.81 frac>0 0.002 | norm2.w[oc] 0.124 norm2.b[oc] -1.18
8 mlp3 row[101] mean -0.1305, bias 4.18 | attn.proj row mean -0.0096 bias 1.56 | mlp0 mean -0.0026 | mlp0 "const-input" preact mean -1.88 frac>0 0.005 | norm2.w[oc] 0.116 norm2.b[oc] -1.16
9 mlp3 row[101] mean -0.1802, bias 4.14 | attn.proj row mean -0.0128 bias 1.11 | mlp0 mean -0.0022 | mlp0 "const-input" preact mean -1.96 frac>0 0.005 | norm2.w[oc] 0.028 norm2.b[oc] -0.38
10 mlp3 row[101] mean -0.1627, bias 5.56 | attn.proj row mean -0.0288 bias 1.40 | mlp0 mean -0.0018 | mlp0 "const-input" preact mean -2.46 frac>0 0.007 | norm2.w[oc] 0.092 norm2.b[oc] -1.49
11 mlp3 row[101] mean -0.1509, bias 6.00 | attn.proj row mean 0.0238 bias 1.87 | mlp0 mean -0.0014 | mlp0 "const-input" preact mean -2.35 frac>0 0.005 | norm2.w[oc] 0.040 norm2.b[oc] -1.12
12 mlp3 row[101] mean -0.2083, bias 6.44 | attn.proj row mean 0.0516 bias 1.87 | mlp0 mean -0.0016 | mlp0 "const-input" preact mean -2.22 frac>0 0.007 | norm2.w[oc] -0.012 norm2.b[oc] -0.85
13 mlp3 row[101] mean -0.1227, bias 2.61 | attn.proj row mean 0.0898 bias 1.60 | mlp0 mean -0.0018 | mlp0 "const-input" preact mean -2.20 frac>0 0.008 | norm2.w[oc] 0.025 norm2.b[oc] -1.33
14 mlp3 row[378] mean 0.0577, bias -9.08 | attn.proj row mean 0.0003 bias -6.79 | mlp0 mean -0.0023 | mlp0 "const-input" preact mean -2.71 frac>0 0.001 | norm2.w[oc] 0.069 norm2.b[oc] 1.18
15 mlp3 row[378] mean 0.1549, bias -8.49 | attn.proj row mean -0.0274 bias -7.00 | mlp0 mean -0.0055 | mlp0 "const-input" preact mean -2.71 frac>0 0.013 | norm2.w[oc] 0.076 norm2.b[oc] 1.18
```

</details>

### Turn 26 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
# (c) duplicates / high correlations among same-shaped tensors
from collections import defaultdict
groups=defaultdict(list)
for k,v in W.items(): groups[v.shape].append(k)
found=0
for shp,ks in groups.items():
    if len(ks)<2: continue
    X=np.array([f(k).ravel() for k in ks])
    if X.shape[1]<2: continue
    n=np.linalg.norm(X,axis=1); n[n==0]=1
    Xn=X/n[:,None]
    C=Xn@Xn.T
    np.fill_diagonal(C,0)
    idx=np.argwhere(np.abs(C)>0.3)
    for i,j in idx:
        if i<j:
            # skip trivially correlated LN weights (all positive)
            print('corr %.3f'%C[i,j], ks[i], ks[j]); found+=1
print('pairs flagged',found)
```

<details><summary>Sandbox output of code run 26 (20,033 characters)</summary>

```
corr -0.802 conv_proj.bias blocks.0.norm1.bias
corr -0.789 conv_proj.bias blocks.0.norm2.bias
corr 0.814 conv_proj.bias blocks.0.attn.project.0.bias
corr -0.665 conv_proj.bias blocks.1.norm1.bias
corr 0.922 blocks.0.norm1.weight blocks.0.norm2.weight
corr 0.793 blocks.0.norm1.weight blocks.0.attn.pool_q.norm_act.0.weight
corr 0.736 blocks.0.norm1.weight blocks.0.attn.pool_k.norm_act.0.weight
corr 0.833 blocks.0.norm1.weight blocks.0.attn.pool_v.norm_act.0.weight
corr 0.966 blocks.0.norm1.weight blocks.1.norm1.weight
corr 0.787 blocks.0.norm1.weight blocks.1.attn.pool_q.norm_act.0.weight
corr 0.782 blocks.0.norm1.weight blocks.1.attn.pool_k.norm_act.0.weight
corr 0.670 blocks.0.norm1.weight blocks.1.attn.pool_v.norm_act.0.weight
corr 0.835 blocks.0.norm1.weight blocks.2.attn.pool_q.norm_act.0.weight
corr 0.698 blocks.0.norm1.weight blocks.2.attn.pool_k.norm_act.0.weight
corr 0.705 blocks.0.norm1.weight blocks.2.attn.pool_v.norm_act.0.weight
corr 0.783 blocks.0.norm1.weight blocks.3.attn.pool_q.norm_act.0.weight
corr 0.844 blocks.0.norm1.weight blocks.3.attn.pool_k.norm_act.0.weight
corr 0.839 blocks.0.norm1.weight blocks.3.attn.pool_v.norm_act.0.weight
corr 0.799 blocks.0.norm1.weight blocks.4.attn.pool_q.norm_act.0.weight
corr 0.809 blocks.0.norm1.weight blocks.4.attn.pool_k.norm_act.0.weight
corr 0.824 blocks.0.norm1.weight blocks.4.attn.pool_v.norm_act.0.weight
corr 0.824 blocks.0.norm1.weight blocks.5.attn.pool_q.norm_act.0.weight
corr 0.840 blocks.0.norm1.weight blocks.5.attn.pool_k.norm_act.0.weight
corr 0.840 blocks.0.norm1.weight blocks.5.attn.pool_v.norm_act.0.weight
corr 0.813 blocks.0.norm1.weight blocks.6.attn.pool_q.norm_act.0.weight
corr 0.811 blocks.0.norm1.weight blocks.6.attn.pool_k.norm_act.0.weight
corr 0.833 blocks.0.norm1.weight blocks.6.attn.pool_v.norm_act.0.weight
corr 0.801 blocks.0.norm1.weight blocks.7.attn.pool_q.norm_act.0.weight
corr 0.341 blocks.0.norm1.weight blocks.7.attn.pool_q.norm_act.0.bias
corr 0.826 blocks.0.norm1.weight blocks.7.attn.pool_k.norm_act.0.weight
corr 0.822 blocks.0.norm1.weight blocks.7.attn.pool_v.norm_act.0.weight
corr 0.836 blocks.0.norm1.weight blocks.8.attn.pool_q.norm_act.0.weight
corr 0.808 blocks.0.norm1.weight blocks.8.attn.pool_k.norm_act.0.weight
corr 0.891 blocks.0.norm1.weight blocks.8.attn.pool_v.norm_act.0.weight
corr 0.824 blocks.0.norm1.weight blocks.9.attn.pool_q.norm_act.0.weight
corr 0.331 blocks.0.norm1.weight blocks.9.attn.pool_q.norm_act.0.bias
corr 0.798 blocks.0.norm1.weight blocks.9.attn.pool_k.norm_act.0.weight
corr 0.868 blocks.0.norm1.weight blocks.9.attn.pool_v.norm_act.0.weight
corr 0.331 blocks.0.norm1.weight blocks.9.attn.pool_v.norm_act.0.bias
corr 0.815 blocks.0.norm1.weight blocks.10.attn.pool_q.norm_act.0.weight
corr 0.803 blocks.0.norm1.weight blocks.10.attn.pool_k.norm_act.0.weight
corr 0.888 blocks.0.norm1.weight blocks.10.attn.pool_v.norm_act.0.weight
corr -0.404 blocks.0.norm1.weight blocks.10.attn.pool_v.norm_act.0.bias
corr 0.853 blocks.0.norm1.weight blocks.11.attn.pool_q.norm_act.0.weight
corr 0.783 blocks.0.norm1.weight blocks.11.attn.pool_k.norm_act.0.weight
corr 0.879 blocks.0.norm1.weight blocks.11.attn.pool_v.norm_act.0.weight
corr 0.374 blocks.0.norm1.weight blocks.11.attn.pool_v.norm_act.0.bias
corr 0.827 blocks.0.norm1.weight blocks.12.attn.pool_q.norm_act.0.weight
corr 0.851 blocks.0.norm1.weight blocks.12.attn.pool_k.norm_act.0.weight
corr 0.889 blocks.0.norm1.weight blocks.12.attn.pool_v.norm_act.0.weight
corr 0.633 blocks.0.norm1.weight blocks.12.attn.pool_v.norm_act.0.bias
corr 0.836 blocks.0.norm1.weight blocks.13.attn.pool_q.norm_act.0.weight
corr -0.309 blocks.0.norm1.weight blocks.13.attn.pool_q.norm_act.0.bias
corr 0.871 blocks.0.norm1.weight blocks.13.attn.pool_k.norm_act.0.weight
corr -0.441 blocks.0.norm1.weight blocks.13.attn.pool_k.norm_act.0.bias
corr 0.874 blocks.0.norm1.weight blocks.13.attn.pool_v.norm_act.0.weight
corr 0.641 blocks.0.norm1.weight blocks.13.attn.pool_v.norm_act.0.bias
corr 0.827 blocks.0.norm1.weight blocks.14.attn.pool_q.norm_act.0.weight
corr 0.791 blocks.0.norm1.weight blocks.14.attn.pool_k.norm_act.0.weight
corr 0.883 blocks.0.norm1.weight blocks.14.attn.pool_v.norm_act.0.weight
corr 0.868 blocks.0.norm1.weight blocks.15.attn.pool_q.norm_act.0.weight
corr 0.881 blocks.0.norm1.weight blocks.15.attn.pool_k.norm_act.0.weight
corr 0.868 blocks.0.norm1.weight blocks.15.attn.pool_v.norm_act.0.weight
corr -0.757 blocks.0.norm1.weight blocks.15.attn.pool_v.norm_act.0.bias
corr 0.706 blocks.0.norm1.bias blocks.0.norm2.bias
corr -0.621 blocks.0.norm1.bias blocks.0.attn.project.0.bias
corr 0.560 blocks.0.norm1.bias blocks.1.norm1.bias
corr 0.841 blocks.0.norm2.weight blocks.0.attn.pool_q.norm_act.0.weight
corr 0.739 blocks.0.norm2.weight blocks.0.attn.pool_k.norm_act.0.weight
corr 0.852 blocks.0.norm2.weight blocks.0.attn.pool_v.norm_act.0.weight
corr 0.965 blocks.0.norm2.weight blocks.1.norm1.weight
corr 0.808 blocks.0.norm2.weight blocks.1.attn.pool_q.norm_act.0.weight
corr 0.783 blocks.0.norm2.weight blocks.1.attn.pool_k.norm_act.0.weight
corr 0.736 blocks.0.norm2.weight blocks.1.attn.pool_v.norm_act.0.weight
corr 0.839 blocks.0.norm2.weight blocks.2.attn.pool_q.norm_act.0.weight
corr 0.765 blocks.0.norm2.weight blocks.2.attn.pool_k.norm_act.0.weight
corr 0.748 blocks.0.norm2.weight blocks.2.attn.pool_v.norm_act.0.weight
corr 0.776 blocks.0.norm2.weight blocks.3.attn.pool_q.norm_act.0.weight
corr 0.854 blocks.0.norm2.weight blocks.3.attn.pool_k.norm_act.0.weight
corr 0.892 blocks.0.norm2.weight blocks.3.attn.pool_v.norm_act.0.weight
corr 0.843 blocks.0.norm2.weight blocks.4.attn.pool_q.norm_act.0.weight
corr 0.848 blocks.0.norm2.weight blocks.4.attn.pool_k.norm_act.0.weight
corr 0.853 blocks.0.norm2.weight blocks.4.attn.pool_v.norm_act.0.weight
corr 0.854 blocks.0.norm2.weight blocks.5.attn.pool_q.norm_act.0.weight
corr 0.844 blocks.0.norm2.weight blocks.5.attn.pool_k.norm_act.0.weight
corr 0.893 blocks.0.norm2.weight blocks.5.attn.pool_v.norm_act.0.weight
corr 0.856 blocks.0.norm2.weight blocks.6.attn.pool_q.norm_act.0.weight
corr 0.857 blocks.0.norm2.weight blocks.6.attn.pool_k.norm_act.0.weight
corr 0.891 blocks.0.norm2.weight blocks.6.attn.pool_v.norm_act.0.weight
corr 0.831 blocks.0.norm2.weight blocks.7.attn.pool_q.norm_act.0.weight
corr 0.850 blocks.0.norm2.weight blocks.7.attn.pool_k.norm_act.0.weight
corr 0.880 blocks.0.norm2.weight blocks.7.attn.pool_v.norm_act.0.weight
corr 0.838 blocks.0.norm2.weight blocks.8.attn.pool_q.norm_act.0.weight
corr 0.871 blocks.0.norm2.weight blocks.8.attn.pool_k.norm_act.0.weight
corr 0.925 blocks.0.norm2.weight blocks.8.attn.pool_v.norm_act.0.weight
corr 0.848 blocks.0.norm2.weight blocks.9.attn.pool_q.norm_act.0.weight
corr 0.324 blocks.0.norm2.weight blocks.9.attn.pool_q.norm_act.0.bias
corr 0.810 blocks.0.norm2.weight blocks.9.attn.pool_k.norm_act.0.weight
corr 0.899 blocks.0.norm2.weight blocks.9.attn.pool_v.norm_act.0.weight
corr 0.373 blocks.0.norm2.weight blocks.9.attn.pool_v.norm_act.0.bias
corr 0.823 blocks.0.norm2.weight blocks.10.attn.pool_q.norm_act.0.weight
corr 0.851 blocks.0.norm2.weight blocks.10.attn.pool_k.norm_act.0.weight
corr 0.932 blocks.0.norm2.weight blocks.10.attn.pool_v.norm_act.0.weight
corr -0.492 blocks.0.norm2.weight blocks.10.attn.pool_v.norm_act.0.bias
corr 0.865 blocks.0.norm2.weight blocks.11.attn.pool_q.norm_act.0.weight
corr 0.814 blocks.0.norm2.weight blocks.11.attn.pool_k.norm_act.0.weight
corr -0.330 blocks.0.norm2.weight blocks.11.attn.pool_k.norm_act.0.bias
corr 0.904 blocks.0.norm2.weight blocks.11.attn.pool_v.norm_act.0.weight
corr 0.421 blocks.0.norm2.weight blocks.11.attn.pool_v.norm_act.0.bias
corr 0.861 blocks.0.norm2.weight blocks.12.attn.pool_q.norm_act.0.weight
corr -0.303 blocks.0.norm2.weight blocks.12.attn.pool_q.norm_act.0.bias
corr 0.878 blocks.0.norm2.weight blocks.12.attn.pool_k.norm_act.0.weight
corr 0.914 blocks.0.norm2.weight blocks.12.attn.pool_v.norm_act.0.weight
corr 0.649 blocks.0.norm2.weight blocks.12.attn.pool_v.norm_act.0.bias
corr 0.882 blocks.0.norm2.weight blocks.13.attn.pool_q.norm_act.0.weight
corr -0.337 blocks.0.norm2.weight blocks.13.attn.pool_q.norm_act.0.bias
corr 0.893 blocks.0.norm2.weight blocks.13.attn.pool_k.norm_act.0.weight
corr -0.475 blocks.0.norm2.weight blocks.13.attn.pool_k.norm_act.0.bias
corr 0.919 blocks.0.norm2.weight blocks.13.attn.pool_v.norm_act.0.weight
corr 0.697 blocks.0.norm2.weight blocks.13.attn.pool_v.norm_act.0.bias
corr 0.847 blocks.0.norm2.weight blocks.14.attn.pool_q.norm_act.0.weight
corr 0.810 blocks.0.norm2.weight blocks.14.attn.pool_k.norm_act.0.weight
corr 0.916 blocks.0.norm2.weight blocks.14.attn.pool_v.norm_act.0.weight
corr 0.900 blocks.0.norm2.weight blocks.15.attn.pool_q.norm_act.0.weight
corr 0.917 blocks.0.norm2.weight blocks.15.attn.pool_k.norm_act.0.weight
corr 0.893 blocks.0.norm2.weight blocks.15.attn.pool_v.norm_act.0.weight
corr -0.785 blocks.0.norm2.weight blocks.15.attn.pool_v.norm_act.0.bias
corr -0.773 blocks.0.norm2.bias blocks.0.attn.project.0.bias
corr 0.705 blocks.0.norm2.bias blocks.1.norm1.bias
corr -0.573 blocks.0.attn.project.0.bias blocks.1.norm1.bias
corr 0.656 blocks.0.attn.pool_q.norm_act.0.weight blocks.0.attn.pool_k.norm_act.0.weight
corr 0.854 blocks.0.attn.pool_q.norm_act.0.weight blocks.0.attn.pool_v.norm_act.0.weight
corr 0.854 blocks.0.attn.pool_q.norm_act.0.weight blocks.1.norm1.weight
corr 0.806 blocks.0.attn.pool_q.norm_act.0.weight blocks.1.attn.pool_q.norm_act.0.weight
corr 0.751 blocks.0.attn.pool_q.norm_act.0.weight blocks.1.attn.pool_k.norm_act.0.weight
corr 0.701 blocks.0.attn.pool_q.norm_act.0.weight blocks.1.attn.pool_v.norm_act.0.weight
corr 0.829 blocks.0.attn.pool_q.norm_act.0.weight blocks.2.attn.pool_q.norm_act.0.weight
corr 0.729 blocks.0.attn.pool_q.norm_act.0.weight blocks.2.attn.pool_k.norm_act.0.weight
corr 0.762 blocks.0.attn.pool_q.norm_act.0.weight blocks.2.attn.pool_v.norm_act.0.weight
corr 0.817 blocks.0.attn.pool_q.norm_act.0.weight blocks.3.attn.pool_q.norm_act.0.weight
corr 0.856 blocks.0.attn.pool_q.norm_act.0.weight blocks.3.attn.pool_k.norm_act.0.weight
corr 0.850 blocks.0.attn.pool_q.norm_act.0.weight blocks.3.attn.pool_v.norm_act.0.weight
corr 0.812 blocks.0.attn.pool_q.norm_act.0.weight blocks.4.attn.pool_q.norm_act.0.weight
corr 0.817 blocks.0.attn.pool_q.norm_act.0.weight blocks.4.attn.pool_k.norm_act.0.weight
corr 0.844 blocks.0.attn.pool_q.norm_act.0.weight blocks.4.attn.pool_v.norm_act.0.weight
corr 0.306 blocks.0.attn.pool_q.norm_act.0.weight blocks.4.attn.pool_v.norm_act.0.bias
corr 0.819 blocks.0.attn.pool_q.norm_act.0.weight blocks.5.attn.pool_q.norm_act.0.weight
corr 0.861 blocks.0.attn.pool_q.norm_act.0.weight blocks.5.attn.pool_k.norm_act.0.weight
corr 0.891 blocks.0.attn.pool_q.norm_act.0.weight blocks.5.attn.pool_v.norm_act.0.weight
corr 0.808 blocks.0.attn.pool_q.norm_act.0.weight blocks.6.attn.pool_q.norm_act.0.weight
corr 0.819 blocks.0.attn.pool_q.norm_act.0.weight blocks.6.attn.pool_k.norm_act.0.weight
corr 0.843 blocks.0.attn.pool_q.norm_act.0.weight blocks.6.attn.pool_v.norm_act.0.weight
corr 0.781 blocks.0.attn.pool_q.norm_act.0.weight blocks.7.attn.pool_q.norm_act.0.weight
corr 0.849 blocks.0.attn.pool_q.norm_act.0.weight blocks.7.attn.pool_k.norm_act.0.weight
corr 0.860 blocks.0.attn.pool_q.norm_act.0.weight blocks.7.attn.pool_v.norm_act.0.weight
corr 0.853 blocks.0.attn.pool_q.norm_act.0.weight blocks.8.attn.pool_q.norm_act.0.weight
corr 0.846 blocks.0.attn.pool_q.norm_act.0.weight blocks.8.attn.pool_k.norm_act.0.weight
corr 0.861 blocks.0.attn.pool_q.norm_act.0.weight blocks.8.attn.pool_v.norm_act.0.weight
corr 0.792 blocks.0.attn.pool_q.norm_act.0.weight blocks.9.attn.pool_q.norm_act.0.weight
corr 0.844 blocks.0.attn.pool_q.norm_act.0.weight blocks.9.attn.pool_k.norm_act.0.weight
corr 0.867 blocks.0.attn.pool_q.norm_act.0.weight blocks.9.attn.pool_v.norm_act.0.weight
corr 0.384 blocks.0.attn.pool_q.norm_act.0.weight blocks.9.attn.pool_v.norm_act.0.bias
corr 0.754 blocks.0.attn.pool_q.norm_act.0.weight blocks.10.attn.pool_q.norm_act.0.weight
corr 0.862 blocks.0.attn.pool_q.norm_act.0.weight blocks.10.attn.pool_k.norm_act.0.weight
corr 0.881 blocks.0.attn.pool_q.norm_act.0.weight blocks.10.attn.pool_v.norm_act.0.weight
corr -0.390 blocks.0.attn.pool_q.norm_act.0.weight blocks.10.attn.pool_v.norm_act.0.bias
corr 0.812 blocks.0.attn.pool_q.norm_act.0.weight blocks.11.attn.pool_q.norm_act.0.weight
corr 0.813 blocks.0.attn.pool_q.norm_act.0.weight blocks.11.attn.pool_k.norm_act.0.weight
corr -0.302 blocks.0.attn.pool_q.norm_act.0.weight blocks.11.attn.pool_k.norm_act.0.bias
corr 0.882 blocks.0.attn.pool_q.norm_act.0.weight blocks.11.attn.pool_v.norm_act.0.weight
corr 0.384 blocks.0.attn.pool_q.norm_act.0.weight blocks.11.attn.pool_v.norm_act.0.bias
corr 0.839 blocks.0.attn.pool_q.norm_act.0.weight blocks.12.attn.pool_q.norm_act.0.weight
corr 0.871 blocks.0.attn.pool_q.norm_act.0.weight blocks.12.attn.pool_k.norm_act.0.weight
corr 0.903 blocks.0.attn.pool_q.norm_act.0.weight blocks.12.attn.pool_v.norm_act.0.weight
corr 0.606 blocks.0.attn.pool_q.norm_act.0.weight blocks.12.attn.pool_v.norm_act.0.bias
corr 0.861 blocks.0.attn.pool_q.norm_act.0.weight blocks.13.attn.pool_q.norm_act.0.weight
corr 0.860 blocks.0.attn.pool_q.norm_act.0.weight blocks.13.attn.pool_k.norm_act.0.weight
corr -0.447 blocks.0.attn.pool_q.norm_act.0.weight blocks.13.attn.pool_k.norm_act.0.bias
corr 0.914 blocks.0.attn.pool_q.norm_act.0.weight blocks.13.attn.pool_v.norm_act.0.weight
corr 0.700 blocks.0.attn.pool_q.norm_act.0.weight blocks.13.attn.pool_v.norm_act.0.bias
corr 0.836 blocks.0.attn.pool_q.norm_act.0.weight blocks.14.attn.pool_q.norm_act.0.weight
corr 0.765 blocks.0.attn.pool_q.norm_act.0.weight blocks.14.attn.pool_k.norm_act.0.weight
corr 0.894 blocks.0.attn.pool_q.norm_act.0.weight blocks.14.attn.pool_v.norm_act.0.weight
corr 0.892 blocks.0.attn.pool_q.norm_act.0.weight blocks.15.attn.pool_q.norm_act.0.weight
corr 0.902 blocks.0.attn.pool_q.norm_act.0.weight blocks.15.attn.pool_k.norm_act.0.weight
corr 0.902 blocks.0.attn.pool_q.norm_act.0.weight blocks.15.attn.pool_v.norm_act.0.weight
corr -0.777 blocks.0.attn.pool_q.norm_act.0.weight blocks.15.attn.pool_v.norm_act.0.bias
corr 0.552 blocks.0.attn.pool_q.norm_act.0.bias blocks.0.attn.pool_k.norm_act.0.bias
corr -0.305 blocks.0.attn.pool_q.norm_act.0.bias blocks.6.attn.pool_q.norm_act.0.bias
corr 0.745 blocks.0.attn.pool_k.norm_act.0.weight blocks.0.attn.pool_v.norm_act.0.weight
corr 0.769 blocks.0.attn.pool_k.norm_act.0.weight blocks.1.norm1.weight
corr 0.628 blocks.0.attn.pool_k.norm_act.0.weight blocks.1.attn.pool_q.norm_act.0.weight
corr 0.669 blocks.0.attn.pool_k.norm_act.0.weight blocks.1.attn.pool_k.norm_act.0.weight
corr 0.560 blocks.0.attn.pool_k.norm_act.0.weight blocks.1.attn.pool_v.norm_act.0.weight
corr 0.695 blocks.0.attn.pool_k.norm_act.0.weight blocks.2.attn.pool_q.norm_act.0.weight
corr 0.661 blocks.0.attn.pool_k.norm_act.0.weight blocks.2.attn.pool_k.norm_act.0.weight
corr 0.662 blocks.0.attn.pool_k.norm_act.0.weight blocks.2.attn.pool_v.norm_act.0.weight
corr 0.703 blocks.0.attn.pool_k.norm_act.0.weight blocks.3.attn.pool_q.norm_act.0.weight
corr 0.747 blocks.0.attn.pool_k.norm_act.0.weight blocks.3.attn.pool_k.norm_act.0.weight
corr 0.728 blocks.0.attn.pool_k.norm_act.0.weight blocks.3.attn.pool_v.norm_act.0.weight
corr 0.761 blocks.0.attn.pool_k.norm_act.0.weight blocks.4.attn.pool_q.norm_act.0.weight
corr 0.766 blocks.0.attn.pool_k.norm_act.0.weight blocks.4.attn.pool_k.norm_act.0.weight
corr 0.714 blocks.0.attn.pool_k.norm_act.0.weight blocks.4.attn.pool_v.norm_act.0.weight
corr 0.709 blocks.0.attn.pool_k.norm_act.0.weight blocks.5.attn.pool_q.norm_act.0.weight
corr 0.749 blocks.0.attn.pool_k.norm_act.0.weight blocks.5.attn.pool_k.norm_act.0.weight
corr 0.746 blocks.0.attn.pool_k.norm_act.0.weight blocks.5.attn.pool_v.norm_act.0.weight
corr 0.715 blocks.0.attn.pool_k.norm_act.0.weight blocks.6.attn.pool_q.norm_act.0.weight
corr 0.679 blocks.0.attn.pool_k.norm_act.0.weight blocks.6.attn.pool_k.norm_act.0.weight
corr 0.748 blocks.0.attn.pool_k.norm_act.0.weight blocks.6.attn.pool_v.norm_act.0.weight
corr 0.710 blocks.0.attn.pool_k.norm_act.0.weight blocks.7.attn.pool_q.norm_act.0.weight
corr 0.352 blocks.0.attn.pool_k.norm_act.0.weight blocks.7.attn.pool_q.norm_act.0.bias
corr 0.753 blocks.0.attn.pool_k.norm_act.0.weight blocks.7.attn.pool_k.norm_act.0.weight
corr 0.719 blocks.0.attn.pool_k.norm_act.0.weight blocks.7.attn.pool_v.norm_act.0.weight
corr 0.666 blocks.0.attn.pool_k.norm_act.0.weight blocks.8.attn.pool_q.norm_act.0.weight
corr 0.705 blocks.0.attn.pool_k.norm_act.0.weight blocks.8.attn.pool_k.norm_act.0.weight
corr 0.764 blocks.0.attn.pool_k.norm_act.0.weight blocks.8.attn.pool_v.norm_act.0.weight
corr 0.685 blocks.0.attn.pool_k.norm_act.0.weight blocks.9.attn.pool_q.norm_act.0.weight
corr 0.380 blocks.0.attn.pool_k.norm_act.0.weight blocks.9.attn.pool_q.norm_act.0.bias
corr 0.721 blocks.0.attn.pool_k.norm_act.0.weight blocks.9.attn.pool_k.norm_act.0.weight
corr 0.763 blocks.0.attn.pool_k.norm_act.0.weight blocks.9.attn.pool_v.norm_act.0.weight
corr 0.720 blocks.0.attn.pool_k.norm_act.0.weight blocks.10.attn.pool_q.norm_act.0.weight
corr 0.703 blocks.0.attn.pool_k.norm_act.0.weight blocks.10.attn.pool_k.norm_act.0.weight
corr 0.770 blocks.0.attn.pool_k.norm_act.0.weight blocks.10.attn.pool_v.norm_act.0.weight
corr 0.715 blocks.0.attn.pool_k.norm_act.0.weight blocks.11.attn.pool_q.norm_act.0.weight
corr 0.716 blocks.0.attn.pool_k.norm_act.0.weight blocks.11.attn.pool_k.norm_act.0.weight
corr 0.793 blocks.0.attn.pool_k.norm_act.0.weight blocks.11.attn.pool_v.norm_act.0.weight
corr 0.697 blocks.0.attn.pool_k.norm_act.0.weight blocks.12.attn.pool_q.norm_act.0.weight
corr 0.744 blocks.0.attn.pool_k.norm_act.0.weight blocks.12.attn.pool_k.norm_act.0.weight
corr 0.781 blocks.0.attn.pool_k.norm_act.0.weight blocks.12.attn.pool_v.norm_act.0.weight
corr 0.589 blocks.0.attn.pool_k.norm_act.0.weight blocks.12.attn.pool_v.norm_act.0.bias
corr 0.723 blocks.0.attn.pool_k.norm_act.0.weight blocks.13.attn.pool_q.norm_act.0.weight
corr 0.770 blocks.0.attn.pool_k.norm_act.0.weight blocks.13.attn.pool_k.norm_act.0.weight
corr -0.354 blocks.0.attn.pool_k.norm_act.0.weight blocks.13.attn.pool_k.norm_act.0.bias
corr 0.773 blocks.0.attn.pool_k.norm_act.0.weight blocks.13.attn.pool_v.norm_act.0.weight
corr 0.597 blocks.0.attn.pool_k.norm_act.0.weight blocks.13.attn.pool_v.norm_act.0.bias
corr 0.739 blocks.0.attn.pool_k.norm_act.0.weight blocks.14.attn.pool_q.norm_act.0.weight
corr 0.641 blocks.0.attn.pool_k.norm_act.0.weight blocks.14.attn.pool_k.norm_act.0.weight
corr 0.773 blocks.0.attn.pool_k.norm_act.0.weight blocks.14.attn.pool_v.norm_act.0.weight
corr 0.755 blocks.0.attn.pool_k.norm_act.0.weight blocks.15.attn.pool_q.norm_act.0.weight
corr 0.755 blocks.0.attn.pool_k.norm_act.0.weight blocks.15.attn.pool_k.norm_act.0.weight
corr 0.759 blocks.0.attn.pool_k.norm_act.0.weight blocks.15.attn.pool_v.norm_act.0.weight
corr -0.655 blocks.0.attn.pool_k.norm_act.0.weight blocks.15.attn.pool_v.norm_act.0.bias
corr 0.875 blocks.0.attn.pool_v.norm_act.0.weight blocks.1.norm1.weight
corr 0.790 blocks.0.attn.pool_v.norm_act.0.weight blocks.1.attn.pool_q.norm_act.0.weight
corr 0.759 blocks.0.attn.pool_v.norm_act.0.weight blocks.1.attn.pool_k.norm_act.0.weight
corr 0.725 blocks.0.attn.pool_v.norm_act.0.weight blocks.1.attn.pool_v.norm_act.0.weight
corr 0.817 blocks.0.attn.pool_v.norm_act.0.weight blocks.2.attn.pool_q.norm_act.0.weight
corr 0.698 blocks.0.attn.pool_v.norm_act.0.weight blocks.2.attn.pool_k.norm_act.0.weight
corr 0.735 blocks.0.attn.pool_v.norm_act.0.weight blocks.2.attn.pool_v.norm_act.0.weight
corr 0.784 blocks.0.attn.pool_v.norm_act.0.weight blocks.3.attn.pool_q.norm_act.0.weight
corr 0.854 blocks.0.attn.pool_v.norm_act.0.weight blocks.3.attn.pool_k.norm_act.0.weight
corr 0.828 blocks.0.attn.pool_v.norm_act.0.weight blocks.3.attn.pool_v.norm_act.0.weight
corr 0.802 blocks.0.attn.pool_v.norm
[output cut at 20000 characters]
```

</details>

### Turn 27 · model

```python
import numpy as np
from collections import defaultdict
def f(k): return W[k].astype(np.float64)
groups=defaultdict(list)
for k,v in W.items(): groups[v.shape].append(k)
for shp,ks in groups.items():
    if len(ks)<2: continue
    X=np.array([f(k).ravel() for k in ks])
    X=X-X.mean(1,keepdims=True)
    n=np.linalg.norm(X,axis=1); n[n==0]=1
    Xn=X/n[:,None]
    C=Xn@Xn.T; np.fill_diagonal(C,0)
    thr=0.5 if len(shp)==1 else 0.1
    # for conv kernels also test flips
    out=[]
    for i,j in np.argwhere(np.abs(C)>thr):
        if i<j: out.append('%.2f %s ~ %s'%(C[i,j],ks[i].replace('blocks.','b'),ks[j].replace('blocks.','b')))
    print(shp,len(ks),'tensors; max|corr| %.3f;'%np.abs(C).max(), ' ; '.join(out[:25]))
```

<details><summary>Sandbox output of code run 27 (7,580 characters)</summary>

```
(96,) 106 tensors; max|corr| 0.928; -0.80 conv_proj.bias ~ b0.norm1.bias ; -0.79 conv_proj.bias ~ b0.norm2.bias ; 0.81 conv_proj.bias ~ b0.attn.project.0.bias ; -0.66 conv_proj.bias ~ b1.norm1.bias ; 0.53 b0.norm1.weight ~ b0.norm2.weight ; 0.82 b0.norm1.weight ~ b1.norm1.weight ; 0.71 b0.norm1.bias ~ b0.norm2.bias ; -0.62 b0.norm1.bias ~ b0.attn.project.0.bias ; 0.56 b0.norm1.bias ~ b1.norm1.bias ; 0.69 b0.norm2.weight ~ b1.norm1.weight ; -0.77 b0.norm2.bias ~ b0.attn.project.0.bias ; 0.71 b0.norm2.bias ~ b1.norm1.bias ; -0.57 b0.attn.project.0.bias ~ b1.norm1.bias ; 0.55 b0.attn.pool_q.norm_act.0.bias ~ b0.attn.pool_k.norm_act.0.bias ; 0.83 b1.attn.pool_q.norm_act.0.bias ~ b1.attn.pool_k.norm_act.0.bias ; -0.86 b1.attn.pool_q.norm_act.0.bias ~ b1.attn.pool_v.norm_act.0.bias ; -0.83 b1.attn.pool_k.norm_act.0.bias ~ b1.attn.pool_v.norm_act.0.bias ; -0.58 b2.attn.pool_q.norm_act.0.weight ~ b2.attn.pool_k.norm_act.0.weight ; -0.66 b2.attn.pool_q.norm_act.0.weight ~ b2.attn.pool_v.norm_act.0.weight ; -0.82 b2.attn.pool_q.norm_act.0.bias ~ b2.attn.pool_v.norm_act.0.bias ; 0.61 b2.attn.pool_k.norm_act.0.weight ~ b2.attn.pool_v.norm_act.0.weight ; -0.60 b3.attn.pool_q.norm_act.0.weight ~ b3.attn.pool_v.norm_act.0.weight ; 0.64 b3.attn.pool_q.norm_act.0.bias ~ b3.attn.pool_k.norm_act.0.bias ; -0.69 b3.attn.pool_k.norm_act.0.bias ~ b3.attn.pool_v.norm_act.0.bias ; -0.52 b4.attn.pool_q.norm_act.0.weight ~ b4.attn.pool_v.norm_act.0.weight
(111, 96) 2 tensors; max|corr| 0.253; 0.25 b0.attn.rel_pos_h ~ b0.attn.rel_pos_w
(15, 96) 16 tensors; max|corr| 0.136; -0.14 b9.attn.rel_pos_t ~ b10.attn.rel_pos_t ; 0.14 b9.attn.rel_pos_t ~ b11.attn.rel_pos_t ; 0.12 b9.attn.rel_pos_t ~ b12.attn.rel_pos_t
(96, 1, 3, 3, 3) 48 tensors; max|corr| 0.140; 0.12 b1.attn.pool_q.pool.weight ~ b2.attn.pool_v.pool.weight ; -0.11 b1.attn.pool_v.pool.weight ~ b9.attn.pool_v.pool.weight ; 0.10 b2.attn.pool_v.pool.weight ~ b5.attn.pool_k.pool.weight ; -0.11 b2.attn.pool_v.pool.weight ~ b8.attn.pool_v.pool.weight ; -0.11 b3.attn.pool_q.pool.weight ~ b14.attn.pool_q.pool.weight ; 0.10 b3.attn.pool_v.pool.weight ~ b10.attn.pool_v.pool.weight ; -0.11 b4.attn.pool_q.pool.weight ~ b6.attn.pool_v.pool.weight ; 0.11 b4.attn.pool_q.pool.weight ~ b8.attn.pool_q.pool.weight ; -0.10 b4.attn.pool_q.pool.weight ~ b11.attn.pool_q.pool.weight ; 0.14 b4.attn.pool_k.pool.weight ~ b9.attn.pool_q.pool.weight ; 0.10 b4.attn.pool_k.pool.weight ~ b9.attn.pool_k.pool.weight ; 0.12 b4.attn.pool_v.pool.weight ~ b8.attn.pool_v.pool.weight ; -0.11 b4.attn.pool_v.pool.weight ~ b9.attn.pool_v.pool.weight ; -0.12 b5.attn.pool_k.pool.weight ~ b11.attn.pool_v.pool.weight ; 0.12 b6.attn.pool_k.pool.weight ~ b13.attn.pool_v.pool.weight ; 0.12 b7.attn.pool_q.pool.weight ~ b9.attn.pool_q.pool.weight ; -0.13 b8.attn.pool_q.pool.weight ~ b14.attn.pool_v.pool.weight ; 0.13 b8.attn.pool_k.pool.weight ~ b9.attn.pool_k.pool.weight ; 0.12 b8.attn.pool_k.pool.weight ~ b14.attn.pool_q.pool.weight ; 0.11 b9.attn.pool_k.pool.weight ~ b14.attn.pool_q.pool.weight ; -0.11 b9.attn.pool_v.pool.weight ~ b12.attn.pool_v.pool.weight ; -0.11 b11.attn.pool_k.pool.weight ~ b11.attn.pool_v.pool.weight ; -0.10 b11.attn.pool_v.pool.weight ~ b12.attn.pool_v.pool.weight ; -0.10 b12.attn.pool_q.pool.weight ~ b12.attn.pool_v.pool.weight
(384,) 68 tensors; max|corr| 0.964; 0.58 b3.norm2.weight ~ b4.norm1.weight ; 0.76 b3.norm2.weight ~ b4.norm2.weight ; 0.52 b3.norm2.weight ~ b5.norm2.weight ; 0.58 b3.norm2.bias ~ b4.norm1.bias ; 0.73 b3.norm2.bias ~ b4.norm2.bias ; 0.60 b3.norm2.bias ~ b5.norm2.bias ; 0.51 b3.norm2.bias ~ b6.norm2.bias ; -0.55 b3.attn.project.0.bias ~ b4.norm1.bias ; -0.55 b3.attn.project.0.bias ~ b5.norm1.bias ; -0.56 b3.attn.project.0.bias ~ b6.norm1.bias ; 0.52 b3.attn.project.0.bias ~ b6.mlp.3.bias ; 0.55 b3.attn.project.0.bias ~ b7.mlp.3.bias ; -0.51 b3.attn.project.0.bias ~ b8.norm1.bias ; 0.55 b3.attn.project.0.bias ~ b8.mlp.3.bias ; -0.51 b3.attn.project.0.bias ~ b9.norm1.bias ; 0.54 b3.attn.project.0.bias ~ b9.mlp.3.bias ; 0.55 b3.attn.project.0.bias ~ b10.mlp.3.bias ; 0.51 b3.attn.project.0.bias ~ b11.mlp.3.bias ; 0.51 b3.attn.project.0.bias ~ b12.mlp.3.bias ; -0.55 b3.attn.project.0.bias ~ b13.norm1.bias ; -0.51 b3.attn.project.0.bias ~ b14.norm1.bias ; 0.61 b3.mlp.3.bias ~ b3.project.bias ; 0.86 b3.mlp.3.bias ~ b4.mlp.3.bias ; 0.78 b3.mlp.3.bias ~ b5.mlp.3.bias ; 0.77 b3.mlp.3.bias ~ b6.mlp.3.bias
(192,) 13 tensors; max|corr| 0.913; 0.53 b1.norm2.weight ~ b2.norm1.weight ; 0.85 b1.norm2.bias ~ b2.norm1.bias ; 0.72 b1.norm2.bias ~ b2.norm2.bias ; 0.67 b1.norm2.bias ~ b3.norm1.bias ; 0.54 b1.attn.project.0.bias ~ b2.mlp.3.bias ; 0.65 b1.mlp.3.bias ~ b1.project.bias ; -0.59 b1.mlp.3.bias ~ b2.norm1.bias ; -0.61 b1.mlp.3.bias ~ b2.norm2.bias ; 0.61 b1.mlp.3.bias ~ b2.attn.project.0.bias ; 0.81 b1.mlp.3.bias ~ b2.mlp.3.bias ; -0.59 b1.mlp.3.bias ~ b3.norm1.bias ; -0.58 b1.project.bias ~ b2.norm1.bias ; 0.53 b1.project.bias ~ b2.mlp.3.bias ; 0.75 b2.norm1.weight ~ b2.norm2.weight ; 0.84 b2.norm1.bias ~ b2.norm2.bias ; 0.81 b2.norm1.bias ~ b3.norm1.bias ; -0.52 b2.norm2.bias ~ b2.attn.project.0.bias ; -0.51 b2.norm2.bias ~ b2.mlp.3.bias ; 0.91 b2.norm2.bias ~ b3.norm1.bias ; 0.59 b2.attn.project.0.bias ~ b2.mlp.3.bias
(55, 96) 4 tensors; max|corr| 0.244; 0.18 b1.attn.rel_pos_h ~ b1.attn.rel_pos_w ; 0.24 b2.attn.rel_pos_h ~ b2.attn.rel_pos_w
(576,) 2 tensors; max|corr| 0.063; 
(192, 192) 2 tensors; max|corr| 0.008; 
(768, 192) 2 tensors; max|corr| 0.011; 
(768,) 15 tensors; max|corr| 0.919; 0.90 b14.norm2.weight ~ b15.norm2.weight ; 0.54 b14.norm2.weight ~ norm.weight ; 0.64 b14.norm2.bias ~ b15.norm2.bias ; 0.81 b14.attn.project.0.bias ~ b14.mlp.3.bias ; 0.77 b14.attn.project.0.bias ~ b14.project.bias ; -0.56 b14.attn.project.0.bias ~ b15.norm1.bias ; 0.87 b14.attn.project.0.bias ~ b15.attn.project.0.bias ; 0.86 b14.attn.project.0.bias ~ b15.mlp.3.bias ; -0.62 b14.attn.project.0.bias ~ norm.bias ; 0.74 b14.mlp.3.bias ~ b14.project.bias ; 0.79 b14.mlp.3.bias ~ b15.attn.project.0.bias ; 0.92 b14.mlp.3.bias ~ b15.mlp.3.bias ; -0.63 b14.project.bias ~ b15.norm1.bias ; 0.72 b14.project.bias ~ b15.attn.project.0.bias ; 0.75 b14.project.bias ~ b15.mlp.3.bias ; -0.66 b14.project.bias ~ norm.bias ; 0.67 b15.norm1.bias ~ norm.bias ; 0.55 b15.norm2.weight ~ norm.weight ; 0.84 b15.attn.project.0.bias ~ b15.mlp.3.bias ; -0.51 b15.attn.project.0.bias ~ norm.bias
(192, 768) 2 tensors; max|corr| 0.002; 
(27, 96) 24 tensors; max|corr| 0.270; 0.25 b3.attn.rel_pos_h ~ b3.attn.rel_pos_w ; 0.11 b5.attn.rel_pos_h ~ b5.attn.rel_pos_w ; 0.10 b5.attn.rel_pos_h ~ b10.attn.rel_pos_h ; 0.17 b6.attn.rel_pos_h ~ b6.attn.rel_pos_w ; 0.11 b6.attn.rel_pos_h ~ b9.attn.rel_pos_w ; 0.13 b6.attn.rel_pos_w ~ b9.attn.rel_pos_w ; 0.11 b7.attn.rel_pos_h ~ b11.attn.rel_pos_w ; 0.12 b7.attn.rel_pos_w ~ b9.attn.rel_pos_w ; 0.20 b8.attn.rel_pos_h ~ b8.attn.rel_pos_w ; 0.10 b8.attn.rel_pos_w ~ b14.attn.rel_pos_w ; 0.21 b10.attn.rel_pos_h ~ b10.attn.rel_pos_w ; 0.26 b12.attn.rel_pos_h ~ b12.attn.rel_pos_w ; 0.20 b13.attn.rel_pos_h ~ b13.attn.rel_pos_w ; 0.27 b14.attn.rel_pos_h ~ b14.attn.rel_pos_w
(1152,) 11 tensors; max|corr| 0.072; 
(384, 384) 11 tensors; max|corr| 0.008; 
(1536, 384) 11 tensors; max|corr| 0.043; 
(1536,) 11 tensors; max|corr| 0.062; 
(384, 1536) 11 tensors; max|corr| 0.013; 
(1152, 384) 10 tensors; max|corr| 0.004; 
(2304,) 2 tensors; max|corr| 0.002; 
(768, 768) 2 tensors; max|corr| 0.002; 
(3072, 768) 2 tensors; max|corr| 0.023; 
(3072,) 2 tensors; max|corr| 0.001; 
(768, 3072) 2 tensors; max|corr| 0.003; 
(13, 96) 2 tensors; max|corr| 0.005;
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
used={0:104,1:54,2:52,3:27}
for b in range(15):
    u=used.get(b,26)
    Rh=f(f'blocks.{b}.attn.rel_pos_h')[:u]; Rw=f(f'blocks.{b}.attn.rel_pos_w')[:u]
    def c(A,B): 
        A=A-A.mean(); B=B-B.mean(); return (A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum())
    # also best shift
    shifts={}
    for s in range(-3,4):
        if s>=0: shifts[s]=c(Rh[s:],Rw[:u-s])
        else: shifts[s]=c(Rh[:u+s],Rw[-s:])
    # row-gram correlation (basis-free): compare Gram of h and w, and reversed
    Gh=Rh@Rh.T; Gw=Rw@Rw.T
    print(b,'corr(h,w) %.3f  corr(h,flip w) %.3f | shifts'%(c(Rh,Rw),c(Rh,Rw[::-1])),' '.join('%d:%.2f'%(s,v) for s,v in shifts.items()),'| gram corr %.3f gram corr flipped %.3f'%(c(Gh,Gw),c(Gh,Gw[::-1,::-1])))
```

<details><summary>Sandbox output of code run 28 (2,164 characters)</summary>

```
0 corr(h,w) 0.253  corr(h,flip w) 0.093 | shifts -3:-0.06 -2:0.13 -1:-0.08 0:0.25 1:-0.06 2:0.15 3:-0.08 | gram corr 0.677 gram corr flipped 0.193
1 corr(h,w) 0.178  corr(h,flip w) 0.176 | shifts -3:0.11 -2:0.15 -1:0.14 0:0.18 1:0.15 2:0.17 3:0.13 | gram corr 0.732 gram corr flipped 0.611
2 corr(h,w) 0.244  corr(h,flip w) 0.081 | shifts -3:0.05 -2:0.19 -1:0.07 0:0.24 1:0.07 2:0.17 3:0.01 | gram corr 0.871 gram corr flipped 0.698
3 corr(h,w) 0.252  corr(h,flip w) 0.192 | shifts -3:0.14 -2:0.18 -1:0.20 0:0.25 1:0.22 2:0.19 3:0.13 | gram corr 0.876 gram corr flipped 0.854
4 corr(h,w) 0.066  corr(h,flip w) 0.054 | shifts -3:0.03 -2:0.03 -1:0.02 0:0.07 1:0.04 2:0.09 3:0.07 | gram corr 0.923 gram corr flipped 0.900
5 corr(h,w) 0.108  corr(h,flip w) 0.039 | shifts -3:0.01 -2:0.03 -1:0.06 0:0.11 1:0.12 2:0.14 3:0.15 | gram corr 0.823 gram corr flipped 0.802
6 corr(h,w) 0.170  corr(h,flip w) 0.181 | shifts -3:0.10 -2:0.13 -1:0.16 0:0.17 1:0.18 2:0.16 3:0.14 | gram corr 0.920 gram corr flipped 0.895
7 corr(h,w) -0.039  corr(h,flip w) -0.031 | shifts -3:0.07 -2:0.04 -1:-0.01 0:-0.04 1:-0.06 2:-0.06 3:-0.05 | gram corr 0.864 gram corr flipped 0.861
8 corr(h,w) 0.203  corr(h,flip w) 0.172 | shifts -3:0.08 -2:0.14 -1:0.16 0:0.20 1:0.17 2:0.17 3:0.11 | gram corr 0.867 gram corr flipped 0.859
9 corr(h,w) 0.060  corr(h,flip w) 0.059 | shifts -3:-0.00 -2:0.01 -1:0.02 0:0.06 1:0.04 2:0.03 3:0.01 | gram corr 0.847 gram corr flipped 0.849
10 corr(h,w) 0.212  corr(h,flip w) 0.190 | shifts -3:0.03 -2:0.11 -1:0.14 0:0.21 1:0.21 2:0.23 3:0.19 | gram corr 0.738 gram corr flipped 0.745
11 corr(h,w) 0.050  corr(h,flip w) 0.036 | shifts -3:0.05 -2:0.05 -1:0.05 0:0.05 1:0.01 2:0.02 3:-0.02 | gram corr 0.585 gram corr flipped 0.560
12 corr(h,w) 0.262  corr(h,flip w) 0.222 | shifts -3:0.07 -2:0.15 -1:0.21 0:0.26 1:0.28 2:0.20 3:0.11 | gram corr 0.754 gram corr flipped 0.730
13 corr(h,w) 0.198  corr(h,flip w) 0.108 | shifts -3:-0.02 -2:0.06 -1:0.04 0:0.20 1:0.13 2:0.16 3:0.06 | gram corr 0.740 gram corr flipped 0.671
14 corr(h,w) 0.270  corr(h,flip w) 0.227 | shifts -3:0.07 -2:0.14 -1:0.20 0:0.27 1:0.19 2:0.18 3:0.10 | gram corr 0.785 gram corr flipped 0.770
```

</details>

### Turn 29 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
def c(A,B): 
    A=A-A.mean(); B=B-B.mean(); return (A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum())
G={}
for b in range(8,15):
    R=f(f'blocks.{b}.attn.rel_pos_t'); 
    g=R@R.T
    G[b]=g
print('corr(G_a,G_b) - corr(G_a,flip G_b)   (offdiag part only)')
mask=~np.eye(15,dtype=bool)
for a in range(8,15):
    print(a,' '.join('%6.3f'%(c(G[a][mask],G[b][mask])-c(G[a][mask],G[b][::-1,::-1][mask])) for b in range(8,15)),'  self-asym: corr(G,flipG)=%.3f'%c(G[a][mask],G[a][::-1,::-1][mask]))
# antisymmetric component of each block's table: project rows onto reversal-odd/even
for b in range(8,15):
    R=f(f'blocks.{b}.attn.rel_pos_t')
    even=(R+R[::-1])/2; odd=(R-R[::-1])/2
    print(b,'even energy frac %.3f'%((even**2).sum()/(R**2).sum()), 'row norms', np.round(np.linalg.norm(R,axis=1),2))
```

<details><summary>Sandbox output of code run 29 (1,439 characters)</summary>

```
corr(G_a,G_b) - corr(G_a,flip G_b)   (offdiag part only)
8  0.095  0.003 -0.028  0.050 -0.027  0.021  0.090   self-asym: corr(G,flipG)=0.905
9  0.003  0.030 -0.006  0.006 -0.029  0.015 -0.018   self-asym: corr(G,flipG)=0.970
10 -0.028 -0.006  0.118 -0.045  0.082 -0.000 -0.043   self-asym: corr(G,flipG)=0.882
11  0.050  0.006 -0.045  0.344 -0.158  0.090  0.130   self-asym: corr(G,flipG)=0.656
12 -0.027 -0.029  0.082 -0.158  0.445 -0.111 -0.066   self-asym: corr(G,flipG)=0.555
13  0.021  0.015 -0.000  0.090 -0.111  0.154  0.023   self-asym: corr(G,flipG)=0.846
14  0.090 -0.018 -0.043  0.130 -0.066  0.023  0.277   self-asym: corr(G,flipG)=0.723
8 even energy frac 0.608 row norms [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89]
9 even energy frac 0.620 row norms [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
10 even energy frac 0.615 row norms [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
11 even energy frac 0.681 row norms [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
12 even energy frac 0.648 row norms [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
13 even energy frac 0.659 row norms [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
14 even energy frac 0.678 row norms [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
```

</details>

### Turn 30 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def f(k): return W[k].astype(np.float64)
def cs(a,b): return (a@b)/np.linalg.norm(a)/np.linalg.norm(b)
# check tiny unused rows std
for b in [0,4,9]:
    R=f(f'blocks.{b}.attn.rel_pos_h'); print('unused rows std block',b, R[-1].std(), 'block15 std', f('blocks.15.attn.rel_pos_t').std())
for b in range(8,15):
    p=f'blocks.{b}.attn.'
    Rt=f(p+'rel_pos_t'); Rh=f(p+'rel_pos_h')[:26]; Rw=f(p+'rel_pos_w')[:26]
    bq=f(p+'pool_q.norm_act.0.bias'); gq=f(p+'pool_q.norm_act.0.weight')
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    qb=f(p+'qkv.bias')[:d].reshape(H,96).mean(0)
    n1b=f(f'blocks.{b}.norm1.bias')
    qconst=(Q[:d]@n1b).reshape(H,96).mean(0)+qb
    K=f(p+'pool_q.pool.weight').reshape(96,-1).sum(1)
    Ut,st,Vt=np.linalg.svd(Rt,full_matrices=False)
    Uh,sh,Vh=np.linalg.svd(Rh,full_matrices=False); Uw,sw,Vw=np.linalg.svd(Rw,full_matrices=False)
    mt=Rt.mean(0); mh=Rh.mean(0); mw=Rw.mean(0)
    print('block',b,'| v0t·bq %.2f v0t·gq %.2f v0t·qconst %.2f v0t·(qconst*K) %.2f | mean-row t vs h %.2f t vs w %.2f h vs w %.2f | row7_t vs row12_h %.2f row13_h %.2f | subspace overlap top3 t-vs-h %.2f t-vs-w %.2f h-vs-w %.2f | mean t·bq %.2f'%(
        cs(Vt[0],bq),cs(Vt[0],np.abs(gq)),cs(Vt[0],qconst),cs(Vt[0],qconst*K), cs(mt,mh),cs(mt,mw),cs(mh,mw), cs(Rt[7],Rh[12]),cs(Rt[7],Rh[13]),
        np.linalg.norm(Vt[:3]@Vh[:3].T)**2/3,np.linalg.norm(Vt[:3]@Vw[:3].T)**2/3,np.linalg.norm(Vh[:3]@Vw[:3].T)**2/3, cs(mt,bq)))
    print('     sign of u0[7]*: v0t·mean_h %.2f v0t·mean_w %.2f; |cos| of v0t,v1t with top-3 h: %s %s ; energy of R_t in span(top5 Vh,Vw): %.2f'%(cs(Vt[0]*np.sign(Ut[7,0]),mh),cs(Vt[0]*np.sign(Ut[7,0]),mw),np.round(Vt[0]@Vh[:3].T,2),np.round(Vt[1]@Vh[:3].T,2), np.linalg.norm(Rt@np.linalg.qr(np.vstack([Vh[:5],Vw[:5]]).T)[0])**2/np.linalg.norm(Rt)**2))
```

<details><summary>Sandbox output of code run 30 (3,079 characters)</summary>

```
unused rows std block 0 8.78987867666561e-06 block15 std 1.0392811690618462e-05
unused rows std block 4 1.1799718066459366e-05 block15 std 1.0392811690618462e-05
unused rows std block 9 9.525172827279954e-06 block15 std 1.0392811690618462e-05
block 8 | v0t·bq 0.02 v0t·gq -0.20 v0t·qconst 0.13 v0t·(qconst*K) -0.00 | mean-row t vs h 0.18 t vs w 0.21 h vs w 0.51 | row7_t vs row12_h -0.32 row13_h -0.13 | subspace overlap top3 t-vs-h 0.01 t-vs-w 0.03 h-vs-w 0.13 | mean t·bq -0.13
     sign of u0[7]*: v0t·mean_h -0.06 v0t·mean_w -0.10; |cos| of v0t,v1t with top-3 h: [ 0.01 -0.1   0.08] [-0.02  0.03  0.05] ; energy of R_t in span(top5 Vh,Vw): 0.12
block 9 | v0t·bq 0.24 v0t·gq 0.45 v0t·qconst 0.05 v0t·(qconst*K) -0.03 | mean-row t vs h 0.11 t vs w 0.37 h vs w 0.19 | row7_t vs row12_h -0.14 row13_h -0.11 | subspace overlap top3 t-vs-h 0.03 t-vs-w 0.04 h-vs-w 0.02 | mean t·bq -0.36
     sign of u0[7]*: v0t·mean_h -0.04 v0t·mean_w -0.22; |cos| of v0t,v1t with top-3 h: [-0.12  0.04 -0.13] [ 0.05  0.05 -0.02] ; energy of R_t in span(top5 Vh,Vw): 0.18
block 10 | v0t·bq 0.27 v0t·gq 0.10 v0t·qconst 0.10 v0t·(qconst*K) 0.05 | mean-row t vs h 0.33 t vs w 0.53 h vs w 0.62 | row7_t vs row12_h 0.00 row13_h -0.12 | subspace overlap top3 t-vs-h 0.06 t-vs-w 0.14 h-vs-w 0.20 | mean t·bq -0.48
     sign of u0[7]*: v0t·mean_h -0.21 v0t·mean_w -0.40; |cos| of v0t,v1t with top-3 h: [ 0.16  0.03 -0.17] [-0.01 -0.1   0.18] ; energy of R_t in span(top5 Vh,Vw): 0.18
block 11 | v0t·bq -0.16 v0t·gq 0.44 v0t·qconst -0.08 v0t·(qconst*K) -0.06 | mean-row t vs h 0.64 t vs w 0.41 h vs w 0.39 | row7_t vs row12_h 0.53 row13_h 0.41 | subspace overlap top3 t-vs-h 0.16 t-vs-w 0.09 h-vs-w 0.12 | mean t·bq -0.67
     sign of u0[7]*: v0t·mean_h -0.24 v0t·mean_w 0.35; |cos| of v0t,v1t with top-3 h: [-0.16 -0.47 -0.17] [-0.04 -0.02 -0.4 ] ; energy of R_t in span(top5 Vh,Vw): 0.28
block 12 | v0t·bq 0.00 v0t·gq -0.34 v0t·qconst 0.06 v0t·(qconst*K) -0.10 | mean-row t vs h -0.00 t vs w 0.36 h vs w 0.61 | row7_t vs row12_h -0.01 row13_h 0.01 | subspace overlap top3 t-vs-h 0.24 t-vs-w 0.19 h-vs-w 0.41 | mean t·bq -0.13
     sign of u0[7]*: v0t·mean_h 0.02 v0t·mean_w -0.06; |cos| of v0t,v1t with top-3 h: [-0.03 -0.23 -0.06] [-0.34 -0.07 -0.51] ; energy of R_t in span(top5 Vh,Vw): 0.24
block 13 | v0t·bq -0.01 v0t·gq -0.05 v0t·qconst -0.15 v0t·(qconst*K) -0.11 | mean-row t vs h 0.09 t vs w 0.07 h vs w 0.47 | row7_t vs row12_h 0.11 row13_h -0.03 | subspace overlap top3 t-vs-h 0.11 t-vs-w 0.10 h-vs-w 0.29 | mean t·bq -0.07
     sign of u0[7]*: v0t·mean_h 0.05 v0t·mean_w -0.05; |cos| of v0t,v1t with top-3 h: [0.09 0.2  0.22] [-0.35 -0.2  -0.01] ; energy of R_t in span(top5 Vh,Vw): 0.18
block 14 | v0t·bq 0.05 v0t·gq -0.17 v0t·qconst -0.02 v0t·(qconst*K) 0.00 | mean-row t vs h 0.02 t vs w -0.05 h vs w 0.49 | row7_t vs row12_h 0.15 row13_h 0.04 | subspace overlap top3 t-vs-h 0.07 t-vs-w 0.08 h-vs-w 0.21 | mean t·bq -0.01
     sign of u0[7]*: v0t·mean_h -0.12 v0t·mean_w -0.03; |cos| of v0t,v1t with top-3 h: [-0.08 -0.18  0.03] [-0.17  0.18 -0.28] ; energy of R_t in span(top5 Vh,Vw): 0.17
```

</details>

### Turn 31 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
print('normalized traces per head: QK = <gq*Wq, gk*Wk>, QV = <gq*Wq, gv*Wv>, KV; and with norm1 weight^2 metric')
for b in range(16):
    p=f'blocks.{b}.attn.'
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96
    n1=f(f'blocks.{b}.norm1.weight')
    Wq,Wk,Wv=[Q[i*d:(i+1)*d].reshape(H,96,-1) for i in range(3)]
    gq=f(p+'pool_q.norm_act.0.weight'); gk=f(p+'pool_k.norm_act.0.weight'); gv=f(p+'pool_v.norm_act.0.weight')
    def nt(A,ga,B,gb,metric=None):
        out=[]
        for h in range(H):
            a=A[h]*ga[:,None]; bb=B[h]*gb[:,None]
            if metric is not None: a=a*metric[None,:]; bb=bb*metric[None,:]
            out.append((a*bb).sum()/np.linalg.norm(a)/np.linalg.norm(bb))
        return np.array(out)
    print('%2d'%b,'QK',nt(Wq,gq,Wk,gk),'| QK(n1)',nt(Wq,gq,Wk,gk,n1),'| QV',nt(Wq,gq,Wv,gv),'| KV',nt(Wk,gk,Wv,gv))
```

<details><summary>Sandbox output of code run 31 (2,365 characters)</summary>

```
normalized traces per head: QK = <gq*Wq, gk*Wk>, QV = <gq*Wq, gv*Wv>, KV; and with norm1 weight^2 metric
 0 QK [0.08] | QK(n1) [0.069] | QV [0.] | KV [0.053]
 1 QK [0.031 0.042] | QK(n1) [0.023 0.024] | QV [-0.009 -0.041] | KV [-0.005  0.022]
 2 QK [0.007 0.021] | QK(n1) [0.016 0.022] | QV [-0.023 -0.031] | KV [-0.118  0.047]
 3 QK [0.012 0.05  0.021 0.038] | QK(n1) [-0.004  0.035  0.021  0.044] | QV [-0.073 -0.032 -0.059 -0.031] | KV [ 0.024 -0.01  -0.008  0.02 ]
 4 QK [0.002 0.004 0.015 0.031] | QK(n1) [-0.005 -0.     0.013  0.025] | QV [ 0.017 -0.001 -0.012 -0.003] | KV [0.024 0.032 0.001 0.044]
 5 QK [0.027 0.048 0.037 0.008] | QK(n1) [0.027 0.035 0.033 0.006] | QV [-0.002 -0.022  0.    -0.005] | KV [0.001 0.018 0.01  0.008]
 6 QK [ 0.003  0.034  0.005 -0.014] | QK(n1) [ 0.005  0.032  0.003 -0.014] | QV [-0.001  0.006 -0.01  -0.008] | KV [ 0.008 -0.009 -0.019 -0.01 ]
 7 QK [ 0.007  0.002 -0.013  0.005] | QK(n1) [ 0.009  0.009 -0.013 -0.004] | QV [0.006 0.012 0.018 0.013] | KV [-0.009  0.004 -0.002 -0.004]
 8 QK [ 0.01  -0.018  0.005  0.014] | QK(n1) [ 0.008 -0.025  0.004  0.021] | QV [0.028 0.013 0.019 0.025] | KV [-0.01   0.008 -0.004 -0.001]
 9 QK [0.011 0.013 0.006 0.012] | QK(n1) [0.016 0.017 0.009 0.012] | QV [-0.028 -0.016 -0.011 -0.015] | KV [-0.006 -0.005  0.     0.   ]
10 QK [-0.012 -0.01   0.007 -0.01 ] | QK(n1) [-0.011 -0.012  0.009 -0.012] | QV [ 0.01   0.014 -0.005  0.009] | KV [ 0.002 -0.012 -0.005 -0.006]
11 QK [0.026 0.003 0.014 0.014] | QK(n1) [0.031 0.005 0.016 0.011] | QV [ 0.01  -0.003  0.008  0.007] | KV [ 0.007  0.01  -0.004 -0.007]
12 QK [ 0.005 -0.     0.022  0.01 ] | QK(n1) [ 0.006 -0.     0.025  0.007] | QV [-0.002 -0.003  0.001  0.013] | KV [ 0.009 -0.006 -0.006  0.011]
13 QK [0.029 0.028 0.014 0.006] | QK(n1) [0.024 0.03  0.014 0.003] | QV [-0.004  0.008 -0.001  0.005] | KV [ 0.007  0.003  0.009 -0.005]
14 QK [ 0.012 -0.     0.016 -0.009  0.006  0.014  0.005  0.01 ] | QK(n1) [ 0.012  0.001  0.016 -0.008  0.005  0.015  0.008  0.013] | QV [-0.008 -0.006 -0.     0.006  0.001 -0.006  0.002  0.   ] | KV [-0.005 -0.005 -0.003 -0.005 -0.003  0.001 -0.007 -0.004]
15 QK [0.057 0.059 0.044 0.043 0.055 0.044 0.068 0.056] | QK(n1) [0.049 0.051 0.043 0.028 0.051 0.033 0.057 0.035] | QV [-0.001  0.003 -0.006 -0.004 -0.005  0.009 -0.004  0.009] | KV [ 0.003  0.002 -0.013 -0.     0.003  0.004 -0.007  0.002]
```

</details>

### Turn 32 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def f(k): return W[k].astype(np.float64)
print('QK trace with pool-kernel DC gains: <gq*sq*Wq, gk*sk*Wk> normalized, per head; and sum over heads z (sqrt(96*D) units)')
for b in range(16):
    p=f'blocks.{b}.attn.'
    Q=f(p+'qkv.weight'); d=Q.shape[0]//3; H=d//96; D=Q.shape[1]
    Wq,Wk,Wv=[Q[i*d:(i+1)*d].reshape(H,96,-1) for i in range(3)]
    g={x:f(p+f'pool_{x}.norm_act.0.weight') for x in 'qkv'}
    s={x:f(p+f'pool_{x}.pool.weight').reshape(96,-1).sum(1) for x in 'qkv'}
    n={x:np.linalg.norm(f(p+f'pool_{x}.pool.weight').reshape(96,-1),axis=1) for x in 'qkv'}
    def nt(A,ga,B,gb):
        out=[]
        for h in range(H):
            a=A[h]*ga[:,None]; bb=B[h]*gb[:,None]
            out.append((a*bb).sum()/np.linalg.norm(a)/np.linalg.norm(bb))
        return np.array(out)
    eq=g['q']*s['q']/n['q']; ek=g['k']*s['k']/n['k']; ev=g['v']*s['v']/n['v']
    t1=nt(Wq,eq,Wk,ek); t2=nt(Wq,eq,Wv,ev); t3=nt(Wk,ek,Wv,ev)
    print('%2d'%b,'QK',t1,' mean*sqrt(96D)= %.1f'%(t1.mean()*np.sqrt(96*D)),'| QV',t2,'| frac neg DC q %.2f k %.2f v %.2f'%((s['q']<0).mean(),(s['k']<0).mean(),(s['v']<0).mean()))
```

<details><summary>Sandbox output of code run 32 (2,135 characters)</summary>

```
QK trace with pool-kernel DC gains: <gq*sq*Wq, gk*sk*Wk> normalized, per head; and sum over heads z (sqrt(96*D) units)
 0 QK [0.247]  mean*sqrt(96D)= 23.7 | QV [-0.173] | frac neg DC q 0.53 k 0.54 v 0.43
 1 QK [0.077 0.602]  mean*sqrt(96D)= 32.6 | QV [-0.224 -0.668] | frac neg DC q 0.49 k 0.52 v 0.49
 2 QK [0.191 0.33 ]  mean*sqrt(96D)= 35.4 | QV [-0.335 -0.327] | frac neg DC q 0.48 k 0.54 v 0.50
 3 QK [0.364 0.277 0.307 0.271]  mean*sqrt(96D)= 41.4 | QV [-0.526 -0.439 -0.505 -0.498] | frac neg DC q 0.49 k 0.41 v 0.49
 4 QK [0.395 0.247 0.298 0.205]  mean*sqrt(96D)= 54.9 | QV [-0.262 -0.284 -0.268 -0.248] | frac neg DC q 0.50 k 0.54 v 0.46
 5 QK [0.13  0.17  0.164 0.06 ]  mean*sqrt(96D)= 25.1 | QV [-0.181 -0.234 -0.219 -0.059] | frac neg DC q 0.47 k 0.52 v 0.53
 6 QK [ 0.147  0.267  0.183 -0.209]  mean*sqrt(96D)= 18.6 | QV [-0.209 -0.219 -0.215 -0.026] | frac neg DC q 0.40 k 0.56 v 0.50
 7 QK [0.099 0.068 0.005 0.174]  mean*sqrt(96D)= 16.6 | QV [-0.171 -0.185 -0.161 -0.197] | frac neg DC q 0.40 k 0.42 v 0.45
 8 QK [-0.011  0.163  0.065  0.124]  mean*sqrt(96D)= 16.4 | QV [-0.119 -0.219 -0.133 -0.153] | frac neg DC q 0.46 k 0.49 v 0.59
 9 QK [0.027 0.024 0.065 0.049]  mean*sqrt(96D)= 8.0 | QV [-0.125 -0.113 -0.127 -0.131] | frac neg DC q 0.46 k 0.45 v 0.44
10 QK [ 0.063  0.037 -0.081  0.033]  mean*sqrt(96D)= 2.5 | QV [-0.058 -0.045 -0.026 -0.054] | frac neg DC q 0.45 k 0.42 v 0.49
11 QK [0.019 0.078 0.041 0.038]  mean*sqrt(96D)= 8.4 | QV [-0.043 -0.005 -0.099 -0.068] | frac neg DC q 0.52 k 0.49 v 0.70
12 QK [ 0.008 -0.017  0.014  0.012]  mean*sqrt(96D)= 0.8 | QV [-0.042 -0.053 -0.038 -0.034] | frac neg DC q 0.50 k 0.52 v 0.56
13 QK [0.071 0.055 0.039 0.012]  mean*sqrt(96D)= 8.5 | QV [-0.03  -0.037 -0.013 -0.01 ] | frac neg DC q 0.57 k 0.52 v 0.46
14 QK [0.012 0.027 0.009 0.019 0.013 0.009 0.021 0.022]  mean*sqrt(96D)= 3.1 | QV [-0.003  0.    -0.007  0.005  0.002 -0.006 -0.009  0.013] | frac neg DC q 0.34 k 0.59 v 0.59
15 QK [-0.034 -0.044 -0.028 -0.032 -0.046 -0.057 -0.024 -0.043]  mean*sqrt(96D)= -10.5 | QV [ 0.011  0.011  0.008 -0.007  0.    -0.002 -0.004  0.01 ] | frac neg DC q 0.53 k 0.43 v 0.55
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 33 · model

**Diagnosis**

The only anomaly I found is that `blocks.0`–`blocks.7` `attn.rel_pos_t` (8 tensors, 15×96 each) are exactly zero. I could not recover their values, so my repair leaves the weights unchanged; it does not fix the bug.

Why I believe the zeros are the bug:

- **Exact zeros appear nowhere else in the checkpoint.** Parameters that never receive gradient here are not zero: they sit at about 1e-5 (the unused `rel_pos_h/w` rows, all of block 15's rel-pos tables, block 15's `pool_q` conv). Training cannot produce exact zeros in a table that every block's attention uses.
- **Blocks 8–14 have fully learned temporal tables.** Their row norms are about 0.8–1.5, they peak at the same-frame row, and they are smooth across offsets. The switch from exactly 0 in block 7 to full strength in block 8 is abrupt, and block 8 is not a stage boundary.
- **It fits the symptom.** Removing temporal relative position from the first half of the network should hurt a motion-dependent task like ejection fraction more than a mostly structural one like aortic stenosis.
- **Weak supporting evidence in blocks 5–7.** A few query channels there read the same residual direction that the temporal-table channels of blocks 8–10 read, while carrying little spatial rel-pos weight. This is suggestive only.

Everything else I tested looked consistent:

- scales and singular-value spectra of every matrix across depth;
- q/k/v channel alignment and sign in every block;
- MLP hidden-unit alignment between `mlp.0` weight, bias and `mlp.3`;
- residual-channel profiles across neighbouring blocks;
- row ordering and h/w consistency of the spatial rel-pos tables;
- k/v pooling-kernel agreement within each block, and the conv_proj temporal layout;
- duplicated or swapped tensors.

Two caveats on coverage: I could not verify the alignment of the attention output projection to the value channels in most blocks, and a sign flip of a whole rel-pos table would not show up in these tests.

**Why the repair is a no-op**

The zeroing destroyed the values, and nothing left in `W` predicts them. I checked this on the spatial tables, where the truth is known in every block. The map from residual direction to positional bias (query weights × pool-norm gain × table) is essentially uncorrelated between blocks, with cosine about 0.0–0.1 even for adjacent ones. The same holds for the temporal tables of blocks 8–14.

Each table lives in its own block's query-channel basis, so copying, averaging or regressing from blocks 8–14 would insert tables unrelated to the originals. That would add error in weight space and inject arbitrary temporal attention biases. Measured against that, keeping the tables at zero is the least-harm estimate I can justify.

This function was not run before submission; it only copies the tensors and guards against non-finite values.

```repair
import numpy as np

def repair_weights(W):
    # Diagnosis: blocks.0-7 attn.rel_pos_t were zeroed (exact zeros; the rest of
    # the checkpoint contains no exact zeros, and blocks 8-14 carry learned
    # temporal tables).  The destroyed values are not recoverable from the rest
    # of W: positional-bias operators are uncorrelated across blocks (measured on
    # the intact spatial tables and on temporal tables of blocks 8-14), and each
    # table lives in its own block's query-channel basis.  Any transplanted or
    # regressed table would be uncorrelated with the original and would add
    # error, so the least-harm estimate is to keep these tables at zero and
    # leave every other tensor untouched.
    out = {}
    for k, v in W.items():
        a = np.array(v, dtype=v.dtype, copy=True)
        if not np.isfinite(a).all():
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(v.dtype)
        out[k] = a
    return out
```

## Final answer

**Diagnosis**

The only anomaly I found is that `blocks.0`–`blocks.7` `attn.rel_pos_t` (8 tensors, 15×96 each) are exactly zero. I could not recover their values, so my repair leaves the weights unchanged; it does not fix the bug.

Why I believe the zeros are the bug:

- **Exact zeros appear nowhere else in the checkpoint.** Parameters that never receive gradient here are not zero: they sit at about 1e-5 (the unused `rel_pos_h/w` rows, all of block 15's rel-pos tables, block 15's `pool_q` conv). Training cannot produce exact zeros in a table that every block's attention uses.
- **Blocks 8–14 have fully learned temporal tables.** Their row norms are about 0.8–1.5, they peak at the same-frame row, and they are smooth across offsets. The switch from exactly 0 in block 7 to full strength in block 8 is abrupt, and block 8 is not a stage boundary.
- **It fits the symptom.** Removing temporal relative position from the first half of the network should hurt a motion-dependent task like ejection fraction more than a mostly structural one like aortic stenosis.
- **Weak supporting evidence in blocks 5–7.** A few query channels there read the same residual direction that the temporal-table channels of blocks 8–10 read, while carrying little spatial rel-pos weight. This is suggestive only.

Everything else I tested looked consistent:

- scales and singular-value spectra of every matrix across depth;
- q/k/v channel alignment and sign in every block;
- MLP hidden-unit alignment between `mlp.0` weight, bias and `mlp.3`;
- residual-channel profiles across neighbouring blocks;
- row ordering and h/w consistency of the spatial rel-pos tables;
- k/v pooling-kernel agreement within each block, and the conv_proj temporal layout;
- duplicated or swapped tensors.

Two caveats on coverage: I could not verify the alignment of the attention output projection to the value channels in most blocks, and a sign flip of a whole rel-pos table would not show up in these tests.

**Why the repair is a no-op**

The zeroing destroyed the values, and nothing left in `W` predicts them. I checked this on the spatial tables, where the truth is known in every block. The map from residual direction to positional bias (query weights × pool-norm gain × table) is essentially uncorrelated between blocks, with cosine about 0.0–0.1 even for adjacent ones. The same holds for the temporal tables of blocks 8–14.

Each table lives in its own block's query-channel basis, so copying, averaging or regressing from blocks 8–14 would insert tables unrelated to the originals. That would add error in weight space and inject arbitrary temporal attention biases. Measured against that, keeping the tables at zero is the least-harm estimate I can justify.

This function was not run before submission; it only copies the tensors and guards against non-finite values.

```repair
import numpy as np

def repair_weights(W):
    # Diagnosis: blocks.0-7 attn.rel_pos_t were zeroed (exact zeros; the rest of
    # the checkpoint contains no exact zeros, and blocks 8-14 carry learned
    # temporal tables).  The destroyed values are not recoverable from the rest
    # of W: positional-bias operators are uncorrelated across blocks (measured on
    # the intact spatial tables and on temporal tables of blocks 8-14), and each
    # table lives in its own block's query-channel basis.  Any transplanted or
    # regressed table would be uncorrelated with the original and would add
    # error, so the least-harm estimate is to keep these tables at zero and
    # leave every other tensor untouched.
    out = {}
    for k, v in W.items():
        a = np.array(v, dtype=v.dtype, copy=True)
        if not np.isfinite(a).all():
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(v.dtype)
        out[k] = a
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    # Diagnosis: blocks.0-7 attn.rel_pos_t were zeroed (exact zeros; the rest of
    # the checkpoint contains no exact zeros, and blocks 8-14 carry learned
    # temporal tables).  The destroyed values are not recoverable from the rest
    # of W: positional-bias operators are uncorrelated across blocks (measured on
    # the intact spatial tables and on temporal tables of blocks 8-14), and each
    # table lives in its own block's query-channel basis.  Any transplanted or
    # regressed table would be uncorrelated with the original and would add
    # error, so the least-harm estimate is to keep these tables at zero and
    # leave every other tensor untouched.
    out = {}
    for k, v in W.items():
        a = np.array(v, dtype=v.dtype, copy=True)
        if not np.isfinite(a).all():
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(v.dtype)
        out[k] = a
    return out
```
