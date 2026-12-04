# Repair · ep_time_collapse · Claude Fable 5.2

|  |  |
|---|---|
| Frontier model | Claude Fable 5.2 |
| Echo model | EchoPrime |
| Fault case | ep_time_collapse |
| Status | repaired |
| Code runs | 28 |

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
np.set_printoptions(linewidth=200, precision=4, suppress=True)
def sv(x):
    x = x.reshape(x.shape[0], -1)
    return np.linalg.svd(x, compute_uv=False)
for i in range(16):
    p = f'blocks.{i}.'
    print('=== block', i)
    qkv = W[p+'attn.qkv.weight']; b = W[p+'attn.qkv.bias']
    d = qkv.shape[0]//3
    for j, n in enumerate('qkv'):
        w = qkv[j*d:(j+1)*d]; bb = b[j*d:(j+1)*d]
        s = sv(w)
        print(f'  {n}: std {w.std():.4f} fro {np.linalg.norm(w):.2f} bias std {bb.std():.3f} absmax {np.abs(bb).max():.3f} sv top {s[:3]} min {s[-3:]}  rownorm min/max {np.linalg.norm(w,axis=1).min():.3f} {np.linalg.norm(w,axis=1).max():.3f}')
    for n in ['attn.project.0.weight', 'mlp.0.weight', 'mlp.3.weight', 'project.weight']:
        if p+n in W:
            w = W[p+n]; s = sv(w)
            rn = np.linalg.norm(w, axis=1); cn = np.linalg.norm(w, axis=0)
            print(f'  {n}: std {w.std():.4f} sv top {s[:4]} min {s[-3:]} rown [{rn.min():.3f},{np.median(rn):.3f},{rn.max():.3f}] coln [{cn.min():.3f},{np.median(cn):.3f},{cn.max():.3f}]')
    for n in ['pool_q', 'pool_k', 'pool_v']:
        w = W[p+f'attn.{n}.pool.weight'].reshape(96, 27)
        rn = np.linalg.norm(w, axis=1)
        print(f'  {n}: rown [{rn.min():.4f},{np.median(rn):.4f},{rn.max():.4f}] center abs mean {np.abs(w[:,13]).mean():.4f} mean abs {np.abs(w).mean():.4f} sum mean {w.sum(1).mean():.4f}')
```

<details><summary>Sandbox output of code run 1 (18,864 characters)</summary>

```
=== block 0
  q: std 0.0831 fro 7.98 bias std 0.250 absmax 1.726 sv top [2.5346 2.4052 2.3178] min [0.0063 0.003  0.0002]  rownorm min/max 0.376 1.197
  k: std 0.0775 fro 7.44 bias std 0.583 absmax 3.000 sv top [2.3833 2.1085 1.8545] min [0.0126 0.0071 0.0014]  rownorm min/max 0.358 1.353
  v: std 0.0868 fro 8.33 bias std 0.217 absmax 1.653 sv top [2.1103 1.8111 1.7624] min [0.0087 0.006  0.0008]  rownorm min/max 0.650 1.415
  attn.project.0.weight: std 0.0863 sv top [1.7744 1.6999 1.6353 1.6124] min [0.0081 0.0029 0.0012] rown [0.224,0.855,1.143] coln [0.707,0.827,1.276]
  mlp.0.weight: std 0.0881 sv top [6.6584 3.3095 3.1786 3.0722] min [0.2283 0.2099 0.2011] rown [0.066,0.881,1.427] coln [0.478,1.720,2.404]
  mlp.3.weight: std 0.0947 sv top [5.3893 4.8505 4.379  4.172 ] min [0.191  0.1655 0.1283] rown [1.400,1.789,2.492] coln [0.020,0.941,1.637]
  pool_q: rown [0.0484,0.4136,0.8803] center abs mean 0.2099 mean abs 0.0363 sum mean -0.0198
  pool_k: rown [0.1657,0.4263,1.2387] center abs mean 0.0947 mean abs 0.0395 sum mean -0.1198
  pool_v: rown [0.2249,0.4750,1.1306] center abs mean 0.0914 mean abs 0.0461 sum mean 0.1006
=== block 1
  q: std 0.0813 fro 11.04 bias std 0.675 absmax 3.818 sv top [3.523  2.8216 2.5066] min [0.1282 0.1126 0.107 ]  rownorm min/max 0.320 1.101
  k: std 0.0770 fro 10.45 bias std 0.502 absmax 2.382 sv top [3.0215 2.6104 2.4191] min [0.1525 0.1435 0.138 ]  rownorm min/max 0.446 1.232
  v: std 0.0889 fro 12.06 bias std 0.326 absmax 1.780 sv top [3.615  3.4027 3.0987] min [0.1404 0.1395 0.1249]  rownorm min/max 0.428 1.664
  attn.project.0.weight: std 0.0764 sv top [4.0636 2.6998 2.5423 2.4756] min [0.0052 0.0011 0.0005] rown [0.451,1.035,3.129] coln [0.376,1.063,1.767]
  mlp.0.weight: std 0.0835 sv top [10.4712  5.6214  4.9669  4.6911] min [0.5814 0.5578 0.5358] rown [0.929,1.173,1.578] coln [0.861,2.370,3.279]
  mlp.3.weight: std 0.0788 sv top [6.3799 5.1583 4.6797 4.6515] min [0.3669 0.3446 0.2229] rown [1.711,2.152,4.383] coln [0.773,1.066,2.140]
  project.weight: std 0.0778 sv top [2.7277 2.437  2.149  2.093 ] min [0.102  0.0977 0.081 ] rown [0.253,0.759,1.087] coln [0.177,1.094,1.187]
  pool_q: rown [0.0733,0.3723,0.7435] center abs mean 0.1550 mean abs 0.0337 sum mean 0.0168
  pool_k: rown [0.1152,0.4492,0.9287] center abs mean 0.1163 mean abs 0.0416 sum mean -0.1056
  pool_v: rown [0.0949,0.3533,0.9227] center abs mean 0.0927 mean abs 0.0367 sum mean -0.0486
=== block 2
  q: std 0.0795 fro 15.27 bias std 0.796 absmax 5.627 sv top [3.2865 3.2527 2.9439] min [0.0133 0.0084 0.0027]  rownorm min/max 0.828 1.430
  k: std 0.0788 fro 15.13 bias std 0.488 absmax 2.468 sv top [3.7891 3.5282 3.0273] min [0.0108 0.0042 0.0012]  rownorm min/max 0.749 2.831
  v: std 0.0799 fro 15.34 bias std 0.270 absmax 2.546 sv top [3.758  3.2784 2.9542] min [0.0086 0.0053 0.0009]  rownorm min/max 0.811 1.796
  attn.project.0.weight: std 0.0787 sv top [3.9778 2.4676 2.4099 2.3793] min [0.0095 0.0075 0.0003] rown [0.543,1.086,3.501] coln [0.821,1.085,1.525]
  mlp.0.weight: std 0.0473 sv top [4.464  3.393  3.213  3.0273] min [0.1016 0.0962 0.0884] rown [0.082,0.116,1.868] coln [1.085,1.305,1.955]
  mlp.3.weight: std 0.0527 sv top [7.4378 4.1161 3.8172 3.6836] min [0.0816 0.0747 0.0602] rown [0.981,1.403,5.657] coln [0.070,0.101,2.449]
  pool_q: rown [0.1604,0.4302,1.0032] center abs mean 0.2018 mean abs 0.0374 sum mean 0.0460
  pool_k: rown [0.1289,0.4605,1.0455] center abs mean 0.1079 mean abs 0.0461 sum mean 0.0904
  pool_v: rown [0.1053,0.3903,0.9806] center abs mean 0.0708 mean abs 0.0410 sum mean -0.0514
=== block 3
  q: std 0.0830 fro 22.53 bias std 0.644 absmax 3.465 sv top [5.3251 4.6355 4.2569] min [0.2402 0.2351 0.1873]  rownorm min/max 0.739 2.977
  k: std 0.0764 fro 20.74 bias std 0.417 absmax 2.202 sv top [4.2407 4.1122 3.9501] min [0.2413 0.228  0.1612]  rownorm min/max 0.699 1.498
  v: std 0.0801 fro 21.76 bias std 0.261 absmax 1.994 sv top [4.2744 4.2141 3.9962] min [0.2331 0.2177 0.1943]  rownorm min/max 0.880 1.570
  attn.project.0.weight: std 0.0715 sv top [3.7434 3.4005 3.2406 3.1949] min [0.0083 0.0043 0.002 ] rown [1.023,1.400,2.371] coln [0.989,1.406,1.663]
  mlp.0.weight: std 0.0818 sv top [18.0231  9.25    8.3688  8.2993] min [0.6957 0.6387 0.6297] rown [1.273,1.624,2.020] coln [1.669,3.291,3.985]
  mlp.3.weight: std 0.0731 sv top [8.8493 7.5695 6.9988 6.6066] min [0.9184 0.9092 0.2066] rown [2.557,2.833,6.007] coln [1.116,1.388,2.655]
  project.weight: std 0.0710 sv top [4.9716 3.4612 3.3836 3.2565] min [0.2202 0.2138 0.1679] rown [0.662,0.937,1.615] coln [1.189,1.379,2.131]
  pool_q: rown [0.0988,0.3583,0.7355] center abs mean 0.1398 mean abs 0.0348 sum mean -0.0017
  pool_k: rown [0.1163,0.4645,0.7157] center abs mean 0.1292 mean abs 0.0391 sum mean 0.1112
  pool_v: rown [0.0604,0.3819,0.8109] center abs mean 0.1092 mean abs 0.0357 sum mean 0.0229
=== block 4
  q: std 0.0791 fro 30.39 bias std 0.706 absmax 4.142 sv top [4.7814 4.6407 4.3732] min [0.0097 0.003  0.0024]  rownorm min/max 1.052 2.177
  k: std 0.0765 fro 29.37 bias std 0.587 absmax 2.795 sv top [5.9164 5.5489 4.8986] min [0.0072 0.0058 0.0006]  rownorm min/max 1.001 2.362
  v: std 0.0789 fro 30.29 bias std 0.338 absmax 2.536 sv top [4.706  4.4904 4.2613] min [0.0058 0.0024 0.0004]  rownorm min/max 1.170 2.152
  attn.project.0.weight: std 0.0735 sv top [4.3076 3.3457 3.2029 3.1495] min [0.009  0.0037 0.0017] rown [0.942,1.430,3.197] coln [0.935,1.452,1.790]
  mlp.0.weight: std 0.0834 sv top [15.8306  8.8689  8.3047  7.8587] min [0.7844 0.7607 0.6986] rown [1.310,1.639,2.076] coln [1.754,3.317,3.802]
  mlp.3.weight: std 0.0770 sv top [10.874   7.6192  6.9742  6.8594] min [0.9744 0.9609 0.1814] rown [2.732,2.979,7.753] coln [1.153,1.464,2.268]
  pool_q: rown [0.1092,0.4561,0.6562] center abs mean 0.2956 mean abs 0.0338 sum mean 0.0603
  pool_k: rown [0.1067,0.4579,0.7300] center abs mean 0.2014 mean abs 0.0428 sum mean 0.1079
  pool_v: rown [0.0688,0.3496,1.0950] center abs mean 0.1723 mean abs 0.0359 sum mean -0.0006
=== block 5
  q: std 0.0788 fro 30.26 bias std 0.581 absmax 4.015 sv top [4.8169 4.4763 4.1938] min [0.0119 0.0031 0.0022]  rownorm min/max 1.122 2.091
  k: std 0.0761 fro 29.23 bias std 0.451 absmax 2.040 sv top [5.2956 4.8868 4.4109] min [0.0064 0.0033 0.0012]  rownorm min/max 1.135 2.100
  v: std 0.0792 fro 30.43 bias std 0.301 absmax 2.566 sv top [4.3447 4.2983 4.1781] min [0.0114 0.0086 0.    ]  rownorm min/max 1.277 2.236
  attn.project.0.weight: std 0.0731 sv top [4.0474 3.2974 3.2758 3.1633] min [0.0048 0.0044 0.0017] rown [1.001,1.429,3.183] coln [0.599,1.441,1.706]
  mlp.0.weight: std 0.0842 sv top [15.1824  8.1029  8.0206  7.7074] min [0.828  0.8003 0.7787] rown [1.348,1.645,2.249] coln [1.726,3.337,3.588]
  mlp.3.weight: std 0.0821 sv top [12.9036  8.8993  7.5336  7.3342] min [1.0688 1.0581 0.1898] rown [2.854,3.173,10.867] coln [1.265,1.575,3.124]
  pool_q: rown [0.0942,0.4055,0.8037] center abs mean 0.2638 mean abs 0.0304 sum mean 0.0305
  pool_k: rown [0.0961,0.3851,0.7037] center abs mean 0.0611 mean abs 0.0343 sum mean -0.0101
  pool_v: rown [0.1111,0.3905,1.0919] center abs mean 0.0594 mean abs 0.0364 sum mean 0.0140
=== block 6
  q: std 0.0801 fro 30.76 bias std 0.604 absmax 3.570 sv top [5.3504 4.4888 4.2511] min [0.0075 0.0048 0.0012]  rownorm min/max 1.185 2.886
  k: std 0.0785 fro 30.14 bias std 0.579 absmax 2.918 sv top [5.3678 4.7235 4.5279] min [0.0082 0.0067 0.002 ]  rownorm min/max 1.192 2.158
  v: std 0.0798 fro 30.63 bias std 0.316 absmax 2.055 sv top [4.9607 4.0985 4.0315] min [0.0061 0.0054 0.003 ]  rownorm min/max 1.122 3.613
  attn.project.0.weight: std 0.0746 sv top [4.13   3.4252 3.4161 3.2547] min [0.0087 0.0038 0.0003] rown [1.010,1.452,3.367] coln [1.000,1.477,1.795]
  mlp.0.weight: std 0.0844 sv top [15.2203  7.9635  7.7954  7.5049] min [0.8593 0.833  0.771 ] rown [1.368,1.645,2.667] coln [1.738,3.330,3.535]
  mlp.3.weight: std 0.0869 sv top [14.1515  9.8031  8.1792  7.4301] min [1.1    1.0906 0.1966] rown [2.927,3.357,12.258] coln [1.301,1.675,3.301]
  pool_q: rown [0.1105,0.4197,1.0534] center abs mean 0.2509 mean abs 0.0350 sum mean 0.0494
  pool_k: rown [0.1531,0.3910,0.6636] center abs mean 0.1496 mean abs 0.0382 sum mean -0.0613
  pool_v: rown [0.1087,0.3669,1.2370] center abs mean 0.1369 mean abs 0.0364 sum mean 0.0298
=== block 7
  q: std 0.0802 fro 30.79 bias std 0.642 absmax 4.557 sv top [5.1533 4.5823 4.1541] min [0.0069 0.0031 0.001 ]  rownorm min/max 1.159 2.102
  k: std 0.0792 fro 30.43 bias std 0.693 absmax 3.222 sv top [5.4307 5.1363 4.4834] min [0.0088 0.0072 0.0035]  rownorm min/max 1.174 2.041
  v: std 0.0804 fro 30.86 bias std 0.274 absmax 1.789 sv top [4.9095 4.2889 4.2834] min [0.0119 0.0035 0.0005]  rownorm min/max 1.356 4.144
  attn.project.0.weight: std 0.0743 sv top [4.1055 3.4789 3.3909 3.3456] min [0.007  0.0054 0.0021] rown [1.051,1.452,3.373] coln [1.044,1.465,1.762]
  mlp.0.weight: std 0.0845 sv top [15.1662  8.0779  7.8332  7.1407] min [0.905  0.883  0.7778] rown [1.392,1.644,2.976] coln [1.811,3.325,3.540]
  mlp.3.weight: std 0.0911 sv top [16.7521 10.6144  8.6278  8.2428] min [1.0933 1.0311 0.2195] rown [2.960,3.497,14.800] coln [1.377,1.743,3.173]
  pool_q: rown [0.1038,0.3920,1.0405] center abs mean 0.2482 mean abs 0.0323 sum mean 0.0995
  pool_k: rown [0.1447,0.4221,0.7072] center abs mean 0.1082 mean abs 0.0402 sum mean 0.0978
  pool_v: rown [0.1902,0.3688,1.2536] center abs mean 0.1127 mean abs 0.0389 sum mean 0.0458
=== block 8
  q: std 0.0806 fro 30.96 bias std 0.589 absmax 3.320 sv top [5.4865 4.4387 4.1622] min [0.0131 0.0049 0.0027]  rownorm min/max 1.265 2.216
  k: std 0.0794 fro 30.48 bias std 0.511 absmax 1.801 sv top [5.2196 5.0039 4.5785] min [0.0091 0.0078 0.    ]  rownorm min/max 1.258 2.067
  v: std 0.0800 fro 30.74 bias std 0.276 absmax 2.318 sv top [3.9889 3.9552 3.8367] min [0.0096 0.0081 0.0024]  rownorm min/max 1.343 2.113
  attn.project.0.weight: std 0.0743 sv top [4.7413 3.428  3.3233 3.2692] min [0.0083 0.0022 0.0003] rown [0.952,1.440,4.098] coln [0.837,1.463,1.739]
  mlp.0.weight: std 0.0842 sv top [14.1813  7.7708  7.5971  7.212 ] min [0.9772 0.9204 0.6731] rown [1.398,1.645,3.378] coln [1.757,3.317,3.463]
  mlp.3.weight: std 0.0948 sv top [16.6531 11.307   8.6226  8.284 ] min [1.1002 1.0013 0.2749] rown [3.136,3.650,14.525] coln [1.456,1.819,3.307]
  pool_q: rown [0.1421,0.3959,0.8593] center abs mean 0.2329 mean abs 0.0329 sum mean -0.0173
  pool_k: rown [0.1401,0.4049,0.6689] center abs mean 0.1199 mean abs 0.0384 sum mean 0.0011
  pool_v: rown [0.1275,0.3333,1.3098] center abs mean 0.0998 mean abs 0.0355 sum mean -0.0057
=== block 9
  q: std 0.0804 fro 30.89 bias std 0.464 absmax 2.758 sv top [5.0609 4.1869 4.0026] min [0.0136 0.0038 0.0018]  rownorm min/max 1.292 2.424
  k: std 0.0776 fro 29.80 bias std 0.351 absmax 1.243 sv top [5.3621 4.8519 4.5176] min [0.0075 0.0057 0.0011]  rownorm min/max 1.209 1.951
  v: std 0.0802 fro 30.78 bias std 0.264 absmax 2.234 sv top [4.028  3.7902 3.7813] min [0.0088 0.0042 0.0006]  rownorm min/max 1.352 1.835
  attn.project.0.weight: std 0.0752 sv top [4.6315 3.4624 3.2862 3.2284] min [0.0084 0.0038 0.0012] rown [1.047,1.452,4.044] coln [0.772,1.486,1.870]
  mlp.0.weight: std 0.0835 sv top [13.7447  8.0556  7.6338  7.2334] min [0.9768 0.9702 0.6536] rown [1.379,1.641,2.638] coln [1.811,3.294,3.481]
  mlp.3.weight: std 0.0983 sv top [18.3804 12.8678  9.068   8.265 ] min [1.1375 1.068  0.2776] rown [3.249,3.781,15.203] coln [1.464,1.867,3.238]
  pool_q: rown [0.1603,0.3894,0.7746] center abs mean 0.2203 mean abs 0.0345 sum mean -0.0107
  pool_k: rown [0.2002,0.3970,0.6365] center abs mean 0.1126 mean abs 0.0369 sum mean 0.1057
  pool_v: rown [0.1778,0.3513,1.5864] center abs mean 0.1019 mean abs 0.0367 sum mean 0.1287
=== block 10
  q: std 0.0801 fro 30.76 bias std 0.399 absmax 3.218 sv top [4.6178 3.8875 3.861 ] min [0.0082 0.0063 0.0034]  rownorm min/max 1.197 1.977
  k: std 0.0780 fro 29.96 bias std 0.338 absmax 1.188 sv top [5.4097 5.0558 4.8036] min [0.0067 0.0053 0.0009]  rownorm min/max 1.213 1.930
  v: std 0.0796 fro 30.56 bias std 0.217 absmax 2.006 sv top [3.7109 3.4688 3.453 ] min [0.0058 0.0033 0.001 ]  rownorm min/max 1.348 2.091
  attn.project.0.weight: std 0.0760 sv top [4.8401 3.4275 3.2383 3.2147] min [0.0089 0.0021 0.0014] rown [1.147,1.476,4.294] coln [0.940,1.509,1.726]
  mlp.0.weight: std 0.0829 sv top [13.2726  7.4944  6.9311  6.7675] min [1.0514 0.9919 0.6486] rown [1.272,1.630,2.438] coln [2.164,3.282,3.466]
  mlp.3.weight: std 0.1037 sv top [19.2153 15.1776  9.3783  9.133 ] min [1.1341 1.0625 0.3406] rown [3.209,4.012,13.492] coln [1.410,1.938,3.758]
  pool_q: rown [0.1983,0.4044,1.1781] center abs mean 0.2186 mean abs 0.0356 sum mean 0.0716
  pool_k: rown [0.1857,0.4228,0.6167] center abs mean 0.1184 mean abs 0.0385 sum mean 0.1056
  pool_v: rown [0.1551,0.3631,1.3098] center abs mean 0.0845 mean abs 0.0376 sum mean -0.0020
=== block 11
  q: std 0.0797 fro 30.61 bias std 0.390 absmax 2.767 sv top [5.1718 3.9626 3.8323] min [0.0098 0.0019 0.0015]  rownorm min/max 1.260 2.091
  k: std 0.0783 fro 30.05 bias std 0.319 absmax 1.070 sv top [5.5105 5.0632 4.7187] min [0.0126 0.0035 0.0005]  rownorm min/max 1.247 1.973
  v: std 0.0802 fro 30.81 bias std 0.223 absmax 2.309 sv top [3.9878 3.7551 3.5172] min [0.0098 0.0078 0.0005]  rownorm min/max 1.345 2.106
  attn.project.0.weight: std 0.0762 sv top [5.4186 3.4276 3.363  3.3278] min [0.0089 0.0071 0.0009] rown [1.214,1.463,4.954] coln [0.908,1.502,1.763]
  mlp.0.weight: std 0.0832 sv top [13.1662  7.3392  6.962   6.8519] min [1.0693 1.0242 0.6074] rown [1.285,1.637,2.191] coln [2.141,3.283,3.495]
  mlp.3.weight: std 0.1056 sv top [18.7983 15.0823  9.2627  9.025 ] min [1.0655 0.9928 0.3102] rown [3.335,4.083,14.122] coln [1.402,1.996,3.381]
  pool_q: rown [0.1437,0.4058,1.3821] center abs mean 0.1868 mean abs 0.0391 sum mean -0.0002
  pool_k: rown [0.1385,0.3746,0.7104] center abs mean 0.1267 mean abs 0.0346 sum mean -0.0350
  pool_v: rown [0.1201,0.3183,1.4237] center abs mean 0.1218 mean abs 0.0358 sum mean -0.1674
=== block 12
  q: std 0.0798 fro 30.66 bias std 0.405 absmax 2.880 sv top [5.3416 4.1381 4.0804] min [0.0067 0.0021 0.0012]  rownorm min/max 1.181 1.939
  k: std 0.0793 fro 30.44 bias std 0.267 absmax 1.091 sv top [6.7172 5.2058 5.082 ] min [0.0046 0.0043 0.002 ]  rownorm min/max 1.315 2.106
  v: std 0.0795 fro 30.53 bias std 0.216 absmax 2.205 sv top [3.5829 3.4733 3.4078] min [0.0126 0.0048 0.0033]  rownorm min/max 1.344 1.792
  attn.project.0.weight: std 0.0797 sv top [5.7059 3.6034 3.5221 3.5109] min [0.0083 0.0045 0.0021] rown [1.210,1.540,5.233] coln [1.119,1.565,2.053]
  mlp.0.weight: std 0.0846 sv top [13.329   7.4298  7.3269  7.0891] min [1.1174 1.0934 0.6796] rown [1.325,1.662,2.492] coln [1.916,3.345,3.668]
  mlp.3.weight: std 0.1062 sv top [20.1651 14.1306  9.2874  8.8351] min [1.0597 0.9963 0.2799] rown [3.315,4.075,17.722] coln [1.363,2.036,3.427]
  pool_q: rown [0.1805,0.4380,2.4097] center abs mean 0.1744 mean abs 0.0425 sum mean -0.0915
  pool_k: rown [0.1066,0.3461,0.9186] center abs mean 0.0931 mean abs 0.0340 sum mean -0.0363
  pool_v: rown [0.1317,0.3615,1.5100] center abs mean 0.0693 mean abs 0.0367 sum mean 0.0111
=== block 13
  q: std 0.0817 fro 31.36 bias std 0.524 absmax 3.979 sv top [6.4103 4.7441 4.4426] min [0.007  0.0045 0.0011]  rownorm min/max 1.080 2.097
  k: std 0.0794 fro 30.48 bias std 0.322 absmax 1.348 sv top [6.0586 5.4774 5.2056] min [0.0092 0.0043 0.0001]  rownorm min/max 1.345 1.974
  v: std 0.0800 fro 30.70 bias std 0.162 absmax 1.636 sv top [3.8637 3.5861 3.5106] min [0.008  0.0024 0.0012]  rownorm min/max 1.380 1.883
  attn.project.0.weight: std 0.0814 sv top [6.8689 3.8876 3.7833 3.7022] min [0.0051 0.0022 0.0014] rown [1.321,1.560,6.086] coln [1.035,1.594,2.053]
  mlp.0.weight: std 0.0855 sv top [13.9665  7.5112  7.2237  7.0274] min [1.1804 1.1082 0.7303] rown [1.338,1.677,2.353] coln [2.507,3.366,3.787]
  mlp.3.weight: std 0.1037 sv top [19.5029 10.7747  9.6693  9.0403] min [0.9373 0.9175 0.2823] rown [3.348,3.978,17.555] coln [1.463,1.997,3.072]
  pool_q: rown [0.1741,0.4130,1.9864] center abs mean 0.1765 mean abs 0.0416 sum mean -0.0946
  pool_k: rown [0.1454,0.3025,0.9263] center abs mean 0.0952 mean abs 0.0323 sum mean -0.0453
  pool_v: rown [0.0818,0.3258,1.4250] center abs mean 0.0780 mean abs 0.0321 sum mean -0.0265
=== block 14
  q: std 0.0831 fro 45.13 bias std 0.615 absmax 1.969 sv top [8.9401 6.7348 6.0926] min [0.3924 0.3717 0.2715]  rownorm min/max 1.211 2.660
  k: std 0.0784 fro 42.58 bias std 0.383 absmax 1.806 sv top [6.0631 5.962  5.7947] min [0.4301 0.4177 0.1639]  rownorm min/max 1.218 2.035
  v: std 0.0802 fro 43.56 bias std 0.098 absmax 1.382 sv top [4.2755 4.2655 4.2271] min [0.5029 0.3809 0.1876]  rownorm min/max 1.274 1.909
  attn.project.0.weight: std 0.0730 sv top [7.1728 6.0048 5.9025 5.8897] min [0.0054 0.0019 0.0005] rown [1.647,2.017,5.925] coln [1.350,2.027,3.269]
  mlp.0.weight: std 0.0778 sv top [24.2522 17.9259 16.9643 15.7559] min [0.7147 0.6984 0.6954] rown [1.745,2.149,3.200] coln [3.078,4.463,5.206]
  mlp.3.weight: std 0.0893 sv top [19.4806 18.2708 17.6094 17.0463] min [1.2691 1.2444 0.5472] rown [4.432,4.908,14.381] coln [1.778,2.442,4.761]
  project.weight: std 0.0781 sv top [6.978  6.8306 5.8977 5.3674] min [0.3592 0.3488 0.1726] rown [1.306,1.495,6.300] coln [1.875,2.141,4.182]
  pool_q: rown [0.1237,0.2437,1.6856] center abs mean 0.1525 mean abs 0.0334 sum mean 0.2450
  pool_k: rown [0.1413,0.3439,0.8375] center abs mean 0.1979 mean abs 0.0313 sum mean -0.0665
  pool_v: rown [0.1196,0.3952,1.4563] center abs mean 0.2456 mean abs 0.0314 sum mean 0.0181
=== block 15
  q: std 0.0792 fro 60.81 bias std 0.842 absmax 2.412 sv top [14.781   9.9376  8.1028] min [0.0015 0.0008 0.0001]  rownorm min/max 1.684 3.461
  k: std 0.0795 fro 61.08 bias std 0.838 absmax 3.331 sv top [14.2055 11.4744  9.0406] min [0.004  0.0017 0.0004]  rownorm min/max 1.777 3.013
  v: std 0.0788 fro 60.51 bias std 0.260 absmax 1.512 sv top [7.5328 6.9819 6.5458] min [0.0062 0.0037 0.0005]  rownorm min/max 1.861 3.059
  attn.project.0.weight: std 0.0774 sv top [7.9074 7.5494 7.2479 7.2184] min [0.0041 0.0031 0.0013] rown [1.856,2.133,6.746] coln [1.123,2.150,2.450]
  mlp.0.weight: std 0.0787 sv top [28.7017 19.0331 18.0605 16.1265] min [0.7758 0.7687 0.7562] rown [1.615,2.184,2.691] coln [2.855,4.537,6.490]
  mlp.3.weight: std 0.0915 sv top [25.007  22.2987 20.6552 19.4447] min [1.3388 1.3065 0.4479] rown [4.672,5.006,18.826] coln [1.851,2.455,5.097]
  pool_q: rown [0.0001,0.0003,0.0004] center abs mean 0.0001 mean abs 0.0000 sum mean 0.0000
  pool_k: rown [0.1272,0.3702,0.9391] center abs mean 0.2042 mean abs 0.0372 sum mean 0.0358
  pool_v: rown [0.3137,0.4489,1.1723] center abs mean 0.1984 mean abs 0.0417 sum mean -0.0037
```

</details>

### Turn 2 · model

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=4, suppress=True)
for i in range(16):
    p = f'blocks.{i}.'
    w0 = W[p+'mlp.0.weight']; b0 = W[p+'mlp.0.bias']; w3 = W[p+'mlp.3.weight']
    rn = np.linalg.norm(w0, axis=1); cn = np.linalg.norm(w3, axis=0)
    q = [0,1,5,25,50,75,95,99,100]
    print('block', i, 'corr(rn,cn) %.3f corr(rn,b) %.3f corr(cn,b) %.3f' % (np.corrcoef(rn,cn)[0,1], np.corrcoef(rn,b0)[0,1], np.corrcoef(cn,b0)[0,1]))
    print('   rn pct', np.percentile(rn,q))
    print('   cn pct', np.percentile(cn,q))
    print('   b0 pct', np.percentile(b0,q))
    print('   rn*cn pct', np.percentile(rn*cn,q))
```

<details><summary>Sandbox output of code run 2 (6,010 characters)</summary>

```
block 0 corr(rn,cn) 0.908 corr(rn,b) -0.550 corr(cn,b) -0.611
   rn pct [0.0659 0.0883 0.142  0.7672 0.8807 0.9769 1.162  1.2788 1.4273]
   cn pct [0.0205 0.026  0.0343 0.8226 0.9407 1.0519 1.3313 1.5537 1.6375]
   b0 pct [-1.1749 -1.1099 -0.9486 -0.6322 -0.4847 -0.2515 -0.0176  0.1373  0.6914]
   rn*cn pct [0.0014 0.0021 0.0048 0.6464 0.8489 1.027  1.378  1.8839 2.2435]
block 1 corr(rn,cn) 0.425 corr(rn,b) -0.402 corr(cn,b) -0.154
   rn pct [0.9285 0.9892 1.0225 1.1047 1.1731 1.2494 1.3776 1.4765 1.5777]
   cn pct [0.7729 0.8183 0.8646 0.9745 1.066  1.1628 1.3192 1.6286 2.1396]
   b0 pct [-1.9329 -1.6789 -1.4262 -0.9954 -0.7688 -0.5535 -0.333  -0.1917 -0.0985]
   rn*cn pct [0.8299 0.8727 0.9464 1.0954 1.2465 1.4079 1.7495 2.1838 3.1805]
block 2 corr(rn,cn) 0.989 corr(rn,b) -0.967 corr(cn,b) -0.960
   rn pct [0.0816 0.092  0.0974 0.1071 0.1159 1.1153 1.3407 1.4908 1.8683]
   cn pct [0.0705 0.0749 0.0806 0.0901 0.1006 1.0357 1.5533 1.8278 2.4492]
   b0 pct [-1.8889 -1.056  -0.8882 -0.4239 -0.0189 -0.0132 -0.0062 -0.0017  0.0029]
   rn*cn pct [0.0064 0.0071 0.0079 0.0097 0.0116 1.2444 1.9966 2.758  4.4869]
block 3 corr(rn,cn) 0.272 corr(rn,b) -0.367 corr(cn,b) -0.604
   rn pct [1.2732 1.3295 1.4037 1.5284 1.6238 1.7058 1.8319 1.9027 2.0202]
   cn pct [1.116  1.156  1.2092 1.2999 1.3882 1.5303 1.7254 1.871  2.6553]
   b0 pct [-2.322  -2.1855 -1.9494 -0.9761 -0.7599 -0.6151 -0.4542 -0.3594 -0.1421]
   rn*cn pct [1.5664 1.7256 1.8314 2.0289 2.2268 2.5628 2.955  3.342  4.2495]
block 4 corr(rn,cn) 0.355 corr(rn,b) -0.442 corr(cn,b) -0.443
   rn pct [1.3101 1.4018 1.4677 1.5623 1.6394 1.7113 1.828  1.9148 2.0756]
   cn pct [1.1528 1.2385 1.2995 1.3876 1.4643 1.5855 1.8017 1.9367 2.2679]
   b0 pct [-2.0389 -1.4972 -1.2635 -0.8478 -0.7113 -0.6131 -0.4704 -0.365  -0.1871]
   rn*cn pct [1.6771 1.8985 2.0025 2.204  2.3989 2.6854 3.1075 3.5591 4.6206]
block 5 corr(rn,cn) 0.459 corr(rn,b) -0.363 corr(cn,b) -0.371
   rn pct [1.3478 1.4286 1.5057 1.5908 1.6448 1.7075 1.8277 1.9437 2.2486]
   cn pct [1.2645 1.3402 1.4052 1.4951 1.575  1.6743 1.8699 2.1356 3.1237]
   b0 pct [-1.4449 -1.2249 -1.0656 -0.7945 -0.6916 -0.595  -0.4351 -0.3057  0.1189]
   rn*cn pct [1.7802 2.0594 2.1973 2.4081 2.5988 2.8176 3.3301 3.917  7.0241]
block 6 corr(rn,cn) 0.531 corr(rn,b) -0.074 corr(cn,b) -0.160
   rn pct [1.3676 1.4658 1.5266 1.5953 1.6453 1.7025 1.8042 1.9109 2.6667]
   cn pct [1.3014 1.4326 1.4989 1.6    1.6754 1.7635 1.941  2.1856 3.3014]
   b0 pct [-1.5171 -1.2848 -1.074  -0.7773 -0.6684 -0.577  -0.4198 -0.2517  0.17  ]
   rn*cn pct [2.063  2.2336 2.3597 2.5837 2.7533 2.9527 3.4342 3.9492 8.8038]
block 7 corr(rn,cn) 0.650 corr(rn,b) 0.082 corr(cn,b) -0.063
   rn pct [1.3919 1.4791 1.5198 1.5929 1.6443 1.7045 1.8033 1.9013 2.9764]
   cn pct [1.3768 1.4899 1.5615 1.6669 1.7432 1.8498 2.0689 2.3604 3.173 ]
   b0 pct [-1.5379 -1.2839 -1.0156 -0.7674 -0.655  -0.5678 -0.4178 -0.2416  0.3647]
   rn*cn pct [2.1508 2.2849 2.4523 2.6849 2.8567 3.1238 3.6385 4.3427 9.4442]
block 8 corr(rn,cn) 0.639 corr(rn,b) 0.129 corr(cn,b) -0.098
   rn pct [1.3979 1.4604 1.5015 1.5876 1.6454 1.7016 1.7842 1.8541 3.3784]
   cn pct [1.4558 1.5469 1.6235 1.7278 1.8192 1.945  2.1537 2.4292 3.3074]
   b0 pct [-1.3366 -1.1699 -0.9832 -0.7563 -0.6455 -0.5447 -0.4053 -0.2126  0.518 ]
   rn*cn pct [ 2.1414  2.3642  2.5028  2.7514  2.973   3.2726  3.7922  4.2871 10.4872]
block 9 corr(rn,cn) 0.586 corr(rn,b) 0.145 corr(cn,b) -0.152
   rn pct [1.3787 1.4284 1.4664 1.5756 1.6408 1.696  1.7739 1.8357 2.6381]
   cn pct [1.464  1.5882 1.6583 1.7685 1.8673 2.0051 2.3247 2.7094 3.2381]
   b0 pct [-1.4587 -1.1431 -0.9718 -0.7547 -0.6413 -0.5383 -0.3919 -0.2541  0.8763]
   rn*cn pct [2.1768 2.3799 2.5304 2.7807 3.0426 3.3657 4.0463 4.6836 8.3284]
block 10 corr(rn,cn) 0.512 corr(rn,b) -0.028 corr(cn,b) -0.289
   rn pct [1.2723 1.3389 1.4035 1.5563 1.63   1.6877 1.7906 1.8707 2.4377]
   cn pct [1.4098 1.573  1.6757 1.8124 1.9384 2.1267 2.6136 2.9675 3.7577]
   b0 pct [-1.2429 -1.0633 -0.9793 -0.7712 -0.6385 -0.5321 -0.3739 -0.0753  1.313 ]
   rn*cn pct [2.0362 2.3053 2.4825 2.8083 3.1681 3.5902 4.4714 5.1662 6.4708]
block 11 corr(rn,cn) 0.520 corr(rn,b) 0.074 corr(cn,b) -0.207
   rn pct [1.2845 1.347  1.4141 1.5653 1.6374 1.7004 1.793  1.8717 2.1908]
   cn pct [1.4022 1.6069 1.6932 1.8558 1.9957 2.1945 2.5716 2.8854 3.3806]
   b0 pct [-1.4403 -1.1883 -1.039  -0.8028 -0.6643 -0.5492 -0.378  -0.1837  1.2364]
   rn*cn pct [1.9883 2.3433 2.5422 2.893  3.2596 3.7056 4.4759 5.123  6.3311]
block 12 corr(rn,cn) 0.459 corr(rn,b) -0.049 corr(cn,b) -0.249
   rn pct [1.3253 1.3785 1.4601 1.5987 1.662  1.7187 1.8062 1.878  2.4916]
   cn pct [1.3628 1.5977 1.7025 1.8876 2.0364 2.2263 2.5185 2.7147 3.4269]
   b0 pct [-1.4403 -1.2206 -1.0433 -0.7954 -0.6627 -0.5525 -0.3817 -0.2135  1.3081]
   rn*cn pct [1.9286 2.4427 2.6486 3.0325 3.3574 3.7407 4.4432 4.934  7.3498]
block 13 corr(rn,cn) 0.286 corr(rn,b) 0.079 corr(cn,b) -0.166
   rn pct [1.3381 1.388  1.5133 1.6251 1.6774 1.7293 1.81   1.8728 2.3528]
   cn pct [1.4629 1.5748 1.7044 1.8791 1.997  2.137  2.4064 2.5884 3.0719]
   b0 pct [-1.9842 -1.5355 -1.264  -0.8016 -0.666  -0.5649 -0.4186 -0.2512  1.0583]
   rn*cn pct [2.2196 2.4384 2.7008 3.1047 3.3478 3.6378 4.1732 4.6397 7.2275]
block 14 corr(rn,cn) 0.437 corr(rn,b) 0.155 corr(cn,b) -0.320
   rn pct [1.7452 1.8413 1.9376 2.0541 2.1488 2.2425 2.3825 2.4854 3.1997]
   cn pct [1.7776 1.9676 2.0884 2.2808 2.4421 2.6054 2.9108 3.1996 4.7614]
   b0 pct [-1.6069 -1.4835 -1.3373 -1.0371 -0.7108 -0.5873 -0.4373 -0.2969 -0.0011]
   rn*cn pct [ 3.1023  3.8036  4.2368  4.8135  5.2014  5.7083  6.7209  7.6863 15.2347]
block 15 corr(rn,cn) 0.306 corr(rn,b) 0.065 corr(cn,b) -0.360
   rn pct [1.6153 1.8914 1.9697 2.096  2.1843 2.2724 2.4007 2.5065 2.6909]
   cn pct [1.8507 1.9844 2.1056 2.3054 2.4546 2.6515 3.1328 3.6291 5.0971]
   b0 pct [-1.6689 -1.507  -1.4202 -1.2339 -0.9363 -0.6333 -0.3532 -0.186   0.2382]
   rn*cn pct [ 3.1861  3.8286  4.3126  4.9381  5.3745  5.9113  7.1328  8.5115 11.232 ]
```

</details>

### Turn 3 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
def cm(vs):
    return np.corrcoef(np.array(vs))
# 384-dim residual stream: blocks 3(out) .. 14(in)
def show(name, vs, labels):
    c = cm(vs)
    print(name)
    print('     ' + ' '.join(f'{l:>6}' for l in labels))
    for l, r in zip(labels, c):
        print(f'{l:>5}', ' '.join(f'{x:6.2f}' for x in r))
blks = list(range(4, 14))
show('norm1.weight', [W[f'blocks.{i}.norm1.weight'] for i in blks+[14]], blks+[14])
show('norm1.bias', [W[f'blocks.{i}.norm1.bias'] for i in blks+[14]], blks+[14])
show('norm2.weight', [W[f'blocks.{i}.norm2.weight'] for i in [3]+blks], [3]+blks)
show('norm2.bias', [W[f'blocks.{i}.norm2.bias'] for i in [3]+blks], [3]+blks)
show('mlp3.bias', [W[f'blocks.{i}.mlp.3.bias'] for i in [3]+blks], [3]+blks)
show('attnproj.bias', [W[f'blocks.{i}.attn.project.0.bias'] for i in [3]+blks], [3]+blks)
show('mlp3 rownorm', [np.linalg.norm(W[f'blocks.{i}.mlp.3.weight'],axis=1) for i in [3]+blks], [3]+blks)
show('attnproj rownorm', [np.linalg.norm(W[f'blocks.{i}.attn.project.0.weight'],axis=1) for i in [3]+blks], [3]+blks)
show('mlp0 colnorm', [np.linalg.norm(W[f'blocks.{i}.mlp.0.weight'],axis=0) for i in [3]+blks], [3]+blks)
show('qkv colnorm', [np.linalg.norm(W[f'blocks.{i}.attn.qkv.weight'],axis=0) for i in blks+[14]], blks+[14])
```

<details><summary>Sandbox output of code run 3 (10,077 characters)</summary>

```
norm1.weight
          4      5      6      7      8      9     10     11     12     13     14
    4   1.00   0.82   0.75   0.62   0.58   0.52   0.52   0.48   0.43   0.45   0.11
    5   0.82   1.00   0.85   0.77   0.75   0.66   0.63   0.56   0.44   0.49   0.18
    6   0.75   0.85   1.00   0.90   0.86   0.79   0.74   0.69   0.53   0.54   0.32
    7   0.62   0.77   0.90   1.00   0.94   0.86   0.79   0.73   0.52   0.55   0.36
    8   0.58   0.75   0.86   0.94   1.00   0.91   0.83   0.78   0.57   0.58   0.42
    9   0.52   0.66   0.79   0.86   0.91   1.00   0.90   0.87   0.71   0.71   0.54
   10   0.52   0.63   0.74   0.79   0.83   0.90   1.00   0.88   0.79   0.79   0.63
   11   0.48   0.56   0.69   0.73   0.78   0.87   0.88   1.00   0.84   0.83   0.67
   12   0.43   0.44   0.53   0.52   0.57   0.71   0.79   0.84   1.00   0.89   0.74
   13   0.45   0.49   0.54   0.55   0.58   0.71   0.79   0.83   0.89   1.00   0.73
   14   0.11   0.18   0.32   0.36   0.42   0.54   0.63   0.67   0.74   0.73   1.00
norm1.bias
          4      5      6      7      8      9     10     11     12     13     14
    4   1.00   0.87   0.79   0.67   0.62   0.55   0.44   0.45   0.37   0.43   0.43
    5   0.87   1.00   0.93   0.84   0.77   0.66   0.54   0.53   0.44   0.49   0.48
    6   0.79   0.93   1.00   0.91   0.83   0.73   0.60   0.58   0.49   0.53   0.52
    7   0.67   0.84   0.91   1.00   0.92   0.82   0.72   0.68   0.58   0.59   0.57
    8   0.62   0.77   0.83   0.92   1.00   0.93   0.86   0.82   0.74   0.72   0.71
    9   0.55   0.66   0.73   0.82   0.93   1.00   0.92   0.93   0.86   0.82   0.81
   10   0.44   0.54   0.60   0.72   0.86   0.92   1.00   0.92   0.91   0.79   0.79
   11   0.45   0.53   0.58   0.68   0.82   0.93   0.92   1.00   0.96   0.92   0.91
   12   0.37   0.44   0.49   0.58   0.74   0.86   0.91   0.96   1.00   0.93   0.93
   13   0.43   0.49   0.53   0.59   0.72   0.82   0.79   0.92   0.93   1.00   0.96
   14   0.43   0.48   0.52   0.57   0.71   0.81   0.79   0.91   0.93   0.96   1.00
norm2.weight
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.76   0.52   0.40   0.29   0.19   0.17   0.14   0.11   0.13   0.16
    4   0.76   1.00   0.84   0.74   0.59   0.46   0.38   0.34   0.30   0.32   0.33
    5   0.52   0.84   1.00   0.92   0.80   0.69   0.61   0.55   0.50   0.49   0.46
    6   0.40   0.74   0.92   1.00   0.89   0.81   0.71   0.64   0.58   0.54   0.50
    7   0.29   0.59   0.80   0.89   1.00   0.91   0.84   0.78   0.72   0.66   0.58
    8   0.19   0.46   0.69   0.81   0.91   1.00   0.92   0.88   0.81   0.74   0.64
    9   0.17   0.38   0.61   0.71   0.84   0.92   1.00   0.95   0.88   0.80   0.71
   10   0.14   0.34   0.55   0.64   0.78   0.88   0.95   1.00   0.93   0.86   0.77
   11   0.11   0.30   0.50   0.58   0.72   0.81   0.88   0.93   1.00   0.93   0.85
   12   0.13   0.32   0.49   0.54   0.66   0.74   0.80   0.86   0.93   1.00   0.91
   13   0.16   0.33   0.46   0.50   0.58   0.64   0.71   0.77   0.85   0.91   1.00
norm2.bias
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.73   0.60   0.51   0.41   0.33   0.26   0.29   0.25   0.22   0.23
    4   0.73   1.00   0.88   0.79   0.70   0.61   0.53   0.54   0.50   0.46   0.44
    5   0.60   0.88   1.00   0.92   0.84   0.74   0.66   0.65   0.61   0.56   0.52
    6   0.51   0.79   0.92   1.00   0.92   0.85   0.74   0.74   0.68   0.63   0.60
    7   0.41   0.70   0.84   0.92   1.00   0.94   0.85   0.83   0.77   0.70   0.67
    8   0.33   0.61   0.74   0.85   0.94   1.00   0.89   0.89   0.80   0.74   0.71
    9   0.26   0.53   0.66   0.74   0.85   0.89   1.00   0.91   0.82   0.75   0.68
   10   0.29   0.54   0.65   0.74   0.83   0.89   0.91   1.00   0.91   0.84   0.78
   11   0.25   0.50   0.61   0.68   0.77   0.80   0.82   0.91   1.00   0.91   0.85
   12   0.22   0.46   0.56   0.63   0.70   0.74   0.75   0.84   0.91   1.00   0.92
   13   0.23   0.44   0.52   0.60   0.67   0.71   0.68   0.78   0.85   0.92   1.00
mlp3.bias
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.86   0.78   0.77   0.73   0.68   0.64   0.59   0.57   0.58   0.20
    4   0.86   1.00   0.91   0.88   0.84   0.77   0.74   0.68   0.67   0.68   0.25
    5   0.78   0.91   1.00   0.92   0.87   0.80   0.75   0.69   0.68   0.70   0.26
    6   0.77   0.88   0.92   1.00   0.94   0.88   0.84   0.77   0.76   0.78   0.35
    7   0.73   0.84   0.87   0.94   1.00   0.94   0.90   0.83   0.81   0.83   0.42
    8   0.68   0.77   0.80   0.88   0.94   1.00   0.94   0.88   0.86   0.86   0.48
    9   0.64   0.74   0.75   0.84   0.90   0.94   1.00   0.92   0.89   0.87   0.51
   10   0.59   0.68   0.69   0.77   0.83   0.88   0.92   1.00   0.96   0.93   0.62
   11   0.57   0.67   0.68   0.76   0.81   0.86   0.89   0.96   1.00   0.96   0.66
   12   0.58   0.68   0.70   0.78   0.83   0.86   0.87   0.93   0.96   1.00   0.67
   13   0.20   0.25   0.26   0.35   0.42   0.48   0.51   0.62   0.66   0.67   1.00
attnproj.bias
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.28   0.32   0.17   0.19   0.28   0.22   0.32   0.35   0.30   0.21
    4   0.28   1.00   0.74   0.50   0.46   0.40   0.30   0.37   0.35   0.28   0.15
    5   0.32   0.74   1.00   0.71   0.63   0.51   0.39   0.43   0.36   0.21   0.10
    6   0.17   0.50   0.71   1.00   0.77   0.57   0.49   0.47   0.37   0.24   0.07
    7   0.19   0.46   0.63   0.77   1.00   0.73   0.62   0.56   0.42   0.24   0.07
    8   0.28   0.40   0.51   0.57   0.73   1.00   0.83   0.78   0.60   0.34   0.22
    9   0.22   0.30   0.39   0.49   0.62   0.83   1.00   0.81   0.65   0.32   0.24
   10   0.32   0.37   0.43   0.47   0.56   0.78   0.81   1.00   0.70   0.38   0.23
   11   0.35   0.35   0.36   0.37   0.42   0.60   0.65   0.70   1.00   0.60   0.44
   12   0.30   0.28   0.21   0.24   0.24   0.34   0.32   0.38   0.60   1.00   0.69
   13   0.21   0.15   0.10   0.07   0.07   0.22   0.24   0.23   0.44   0.69   1.00
mlp3 rownorm
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.91   0.84   0.76   0.72   0.70   0.70   0.64   0.66   0.70   0.73
    4   0.91   1.00   0.93   0.86   0.82   0.81   0.80   0.74   0.76   0.80   0.83
    5   0.84   0.93   1.00   0.97   0.95   0.94   0.93   0.88   0.89   0.92   0.93
    6   0.76   0.86   0.97   1.00   0.98   0.97   0.96   0.91   0.93   0.95   0.96
    7   0.72   0.82   0.95   0.98   1.00   0.98   0.97   0.93   0.94   0.96   0.96
    8   0.70   0.81   0.94   0.97   0.98   1.00   0.98   0.95   0.95   0.97   0.96
    9   0.70   0.80   0.93   0.96   0.97   0.98   1.00   0.96   0.97   0.98   0.96
   10   0.64   0.74   0.88   0.91   0.93   0.95   0.96   1.00   0.97   0.95   0.92
   11   0.66   0.76   0.89   0.93   0.94   0.95   0.97   0.97   1.00   0.97   0.95
   12   0.70   0.80   0.92   0.95   0.96   0.97   0.98   0.95   0.97   1.00   0.98
   13   0.73   0.83   0.93   0.96   0.96   0.96   0.96   0.92   0.95   0.98   1.00
attnproj rownorm
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.55   0.50   0.41   0.38   0.41   0.41   0.41   0.39   0.34   0.40
    4   0.55   1.00   0.85   0.77   0.75   0.71   0.67   0.68   0.68   0.64   0.67
    5   0.50   0.85   1.00   0.85   0.82   0.79   0.74   0.72   0.70   0.65   0.66
    6   0.41   0.77   0.85   1.00   0.87   0.83   0.78   0.76   0.73   0.66   0.66
    7   0.38   0.75   0.82   0.87   1.00   0.85   0.80   0.78   0.74   0.69   0.69
    8   0.41   0.71   0.79   0.83   0.85   1.00   0.89   0.86   0.84   0.78   0.77
    9   0.41   0.67   0.74   0.78   0.80   0.89   1.00   0.86   0.86   0.79   0.79
   10   0.41   0.68   0.72   0.76   0.78   0.86   0.86   1.00   0.89   0.85   0.85
   11   0.39   0.68   0.70   0.73   0.74   0.84   0.86   0.89   1.00   0.92   0.91
   12   0.34   0.64   0.65   0.66   0.69   0.78   0.79   0.85   0.92   1.00   0.93
   13   0.40   0.67   0.66   0.66   0.69   0.77   0.79   0.85   0.91   0.93   1.00
mlp0 colnorm
          3      4      5      6      7      8      9     10     11     12     13
    3   1.00   0.35   0.28   0.22   0.12   0.17   0.12   0.05   0.13   0.16   0.15
    4   0.35   1.00   0.81   0.63   0.52   0.46   0.39   0.31   0.32   0.30   0.27
    5   0.28   0.81   1.00   0.76   0.61   0.57   0.49   0.36   0.39   0.35   0.28
    6   0.22   0.63   0.76   1.00   0.59   0.55   0.46   0.35   0.33   0.30   0.20
    7   0.12   0.52   0.61   0.59   1.00   0.83   0.68   0.46   0.43   0.37   0.21
    8   0.17   0.46   0.57   0.55   0.83   1.00   0.79   0.61   0.60   0.53   0.32
    9   0.12   0.39   0.49   0.46   0.68   0.79   1.00   0.76   0.72   0.60   0.41
   10   0.05   0.31   0.36   0.35   0.46   0.61   0.76   1.00   0.80   0.64   0.47
   11   0.13   0.32   0.39   0.33   0.43   0.60   0.72   0.80   1.00   0.81   0.67
   12   0.16   0.30   0.35   0.30   0.37   0.53   0.60   0.64   0.81   1.00   0.81
   13   0.15   0.27   0.28   0.20   0.21   0.32   0.41   0.47   0.67   0.81   1.00
qkv colnorm
          4      5      6      7      8      9     10     11     12     13     14
    4   1.00   0.49   0.38   0.21   0.22   0.18   0.04   0.06   0.00   0.01   0.11
    5   0.49   1.00   0.58   0.40   0.42   0.32   0.10   0.25   0.13   0.12   0.18
    6   0.38   0.58   1.00   0.54   0.45   0.41   0.22   0.21   0.03   0.05   0.16
    7   0.21   0.40   0.54   1.00   0.67   0.61   0.34   0.40   0.17   0.16   0.20
    8   0.22   0.42   0.45   0.67   1.00   0.68   0.41   0.48   0.26   0.23   0.22
    9   0.18   0.32   0.41   0.61   0.68   1.00   0.58   0.56   0.33   0.22   0.21
   10   0.04   0.10   0.22   0.34   0.41   0.58   1.00   0.55   0.44   0.21   0.11
   11   0.06   0.25   0.21   0.40   0.48   0.56   0.55   1.00   0.66   0.56   0.39
   12   0.00   0.13   0.03   0.17   0.26   0.33   0.44   0.66   1.00   0.69   0.45
   13   0.01   0.12   0.05   0.16   0.23   0.22   0.21   0.56   0.69   1.00   0.56
   14   0.11   0.18   0.16   0.20   0.22   0.21   0.11   0.39   0.45   0.56   1.00
```

</details>

### Turn 4 · model

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for i in range(3, 14):
    b = W[f'blocks.{i}.mlp.3.bias']
    idx = np.argsort(-np.abs(b))[:6]
    print(i, 'mlp3.bias top idx', idx, b[idx], ' std', b.std())
for i in range(3, 14):
    b = W[f'blocks.{i}.attn.project.0.bias']
    idx = np.argsort(-np.abs(b))[:6]
    print(i, 'attnproj.bias top idx', idx, b[idx])
for i in range(4, 15):
    b = W[f'blocks.{i}.norm1.bias']
    idx = np.argsort(-np.abs(b))[:6]
    print(i, 'norm1.bias top idx', idx, b[idx])
for i in range(3, 14):
    b = np.linalg.norm(W[f'blocks.{i}.mlp.3.weight'],axis=1)
    idx = np.argsort(-np.abs(b))[:6]
    print(i, 'mlp3 rown top idx', idx, b[idx])
# regress block13 mlp3 bias on block 12
b12 = W['blocks.12.mlp.3.bias']; b13 = W['blocks.13.mlp.3.bias']; b11=W['blocks.11.mlp.3.bias']
print('slope 13 on 12', (b12@b13)/(b12@b12), ' 12 on 11', (b11@b12)/(b11@b11))
r = b13 - (b12@b13)/(b12@b12)*b12
print('resid std', r.std(), np.argsort(-np.abs(r))[:10], r[np.argsort(-np.abs(r))[:10]])
# 768 stage
for n in ['blocks.14.mlp.3.bias','blocks.15.mlp.3.bias','blocks.14.attn.project.0.bias','blocks.15.attn.project.0.bias','blocks.14.project.bias','blocks.15.norm1.bias','blocks.14.norm2.bias','blocks.15.norm2.bias','norm.bias']:
    b = W[n]; idx = np.argsort(-np.abs(b))[:6]; print(n, idx, b[idx])
v = [W[n] for n in ['blocks.14.mlp.3.bias','blocks.15.mlp.3.bias','blocks.14.attn.project.0.bias','blocks.15.attn.project.0.bias','blocks.14.project.bias']]
print(np.corrcoef(v))
v = [W[n] for n in ['blocks.14.norm2.weight','blocks.15.norm1.weight','blocks.15.norm2.weight','norm.weight']]
print(np.corrcoef(v))
v = [W[n] for n in ['blocks.14.norm2.bias','blocks.15.norm1.bias','blocks.15.norm2.bias','norm.bias']]
print(np.corrcoef(v))
# 192 stage
v = [W[n] for n in ['blocks.1.mlp.3.bias','blocks.2.mlp.3.bias','blocks.1.attn.project.0.bias','blocks.2.attn.project.0.bias','blocks.1.project.bias']]
print(np.corrcoef(v))
v = [W[n] for n in ['blocks.1.norm2.weight','blocks.2.norm1.weight','blocks.2.norm2.weight','blocks.3.norm1.weight']]
print(np.corrcoef(v))
v = [W[n] for n in ['blocks.1.norm2.bias','blocks.2.norm1.bias','blocks.2.norm2.bias','blocks.3.norm1.bias']]
print(np.corrcoef(v))
v = [W[n] for n in ['blocks.0.norm1.weight','blocks.0.norm2.weight','blocks.1.norm1.weight']]
print(np.corrcoef(v))
v = [W[n] for n in ['blocks.0.norm1.bias','blocks.0.norm2.bias','blocks.1.norm1.bias', 'blocks.0.mlp.3.bias','blocks.0.attn.project.0.bias','conv_proj.bias','pos_encoding.class_token']]
print(np.corrcoef(v))
```

<details><summary>Sandbox output of code run 4 (6,401 characters)</summary>

```
3 mlp3.bias top idx [101 381 290 190 139 301] [ 3.714  3.171 -0.637 -0.631 -0.629  0.599]  std 0.32255277
4 mlp3.bias top idx [101 381 205  71 370  94] [ 3.862  1.588 -0.576  0.51   0.455  0.444]  std 0.2686925
5 mlp3.bias top idx [101 381  67 322 248 190] [ 3.468  1.1    0.434 -0.425  0.424 -0.411]  std 0.23479621
6 mlp3.bias top idx [101 381 336   8 243 297] [ 3.997  1.424 -0.461 -0.418  0.417  0.401]  std 0.25574476
7 mlp3.bias top idx [101 381 336 180   8 297] [ 4.372  1.529 -0.598  0.436 -0.426  0.394]  std 0.27033946
8 mlp3.bias top idx [101 381   0 336  16 318] [ 4.181  1.377 -0.405 -0.404  0.384 -0.363]  std 0.261689
9 mlp3.bias top idx [101 381 336 263   8 243] [ 4.145  1.439 -0.44   0.383 -0.36   0.358]  std 0.2607041
10 mlp3.bias top idx [101 381   2 339 142 165] [ 5.556  1.735  0.631  0.483  0.48  -0.476]  std 0.34266362
11 mlp3.bias top idx [101 381  16 180 307   2] [6.003 1.746 0.598 0.583 0.55  0.511]  std 0.3719437
12 mlp3.bias top idx [101 381 339 334 144  96] [ 6.437  1.949  1.085  0.753  0.602 -0.599]  std 0.39933482
13 mlp3.bias top idx [101 334 381   8  94 253] [ 2.61   1.39   0.814  0.788 -0.756 -0.717]  std 0.27348375
3 attnproj.bias top idx [101 381 336 190 374 105] [ 2.096  1.523 -0.723 -0.585 -0.581 -0.58 ]
4 attnproj.bias top idx [101 225 151  71 371 135] [ 2.154 -0.525 -0.442 -0.406  0.397  0.388]
5 attnproj.bias top idx [101 381 272 105 113 253] [ 1.65  -0.528 -0.327 -0.326 -0.3    0.299]
6 attnproj.bias top idx [101 307 109 169 243 351] [ 1.216 -0.428  0.413 -0.411  0.41   0.393]
7 attnproj.bias top idx [101 282 221 375 180 355] [ 1.082  0.508  0.473 -0.468 -0.444 -0.41 ]
8 attnproj.bias top idx [101 381 282 221 243   0] [1.561 0.877 0.581 0.58  0.522 0.494]
9 attnproj.bias top idx [101 381 243 282 205 172] [ 1.113  1.029  0.642  0.634 -0.627 -0.495]
10 attnproj.bias top idx [101 381 276  16 282 221] [ 1.401  0.928 -0.618 -0.515  0.486  0.438]
11 attnproj.bias top idx [101 381 276 253 190 379] [ 1.873  0.965 -0.436  0.39   0.364  0.358]
12 attnproj.bias top idx [101 381  95 122 334 190] [ 1.869  0.648 -0.47   0.422  0.408  0.383]
13 attnproj.bias top idx [101 276 334 190  96 279] [ 1.599 -0.998  0.667  0.482 -0.476  0.441]
4 norm1.bias top idx [101 381 205 122  98 352] [-1.819 -0.938  0.89   0.86   0.775  0.708]
5 norm1.bias top idx [101 381 205 382 122 352] [-1.651 -1.061  0.862 -0.773  0.745  0.695]
6 norm1.bias top idx [101 381 122 205 382  94] [-1.403 -1.049  0.824  0.792 -0.617 -0.582]
7 norm1.bias top idx [101 381 205 122 243 382] [-1.004 -0.929  0.777  0.71  -0.52  -0.472]
8 norm1.bias top idx [381 101 205 243 122 216] [-1.346 -0.877  0.774 -0.703  0.522  0.484]
9 norm1.bias top idx [381 101  98 243 205 122] [-1.995 -0.759  0.697 -0.603  0.551  0.545]
10 norm1.bias top idx [381  62 243  98 205 122] [-1.574  0.596 -0.536  0.53   0.512  0.432]
11 norm1.bias top idx [381 101  98 243  62 276] [-2.108 -0.847  0.794 -0.643  0.545  0.523]
12 norm1.bias top idx [381 276  62 299  98 101] [-2.152  0.521  0.514  0.505  0.504 -0.498]
13 norm1.bias top idx [381 101 276 243  62  98] [-2.519 -1.972  0.695 -0.585  0.582  0.553]
14 norm1.bias top idx [381 101 243  62  98 336] [-2.992 -1.664 -0.9    0.77   0.75   0.617]
3 mlp3 rown top idx [101 381 251  68 306 190] [6.007 5.487 3.485 3.243 3.102 3.093]
4 mlp3 rown top idx [101 381 131 251  37 163] [7.753 5.942 3.342 3.307 3.264 3.204]
5 mlp3 rown top idx [101 381 247   8 163 143] [10.867  5.478  3.375  3.37   3.357  3.356]
6 mlp3 rown top idx [101 381 144 171 105 143] [12.258  4.494  3.657  3.632  3.608  3.596]
7 mlp3 rown top idx [101 381 357   8 293 171] [14.8    4.124  4.024  4.017  3.868  3.848]
8 mlp3 rown top idx [101 293 381 171 355  80] [14.525  4.276  4.005  3.975  3.934  3.93 ]
9 mlp3 rown top idx [101 293   2 381 171 140] [15.203  4.37   4.325  4.175  4.113  4.058]
10 mlp3 rown top idx [101 293   2 331 276 307] [13.492  4.642  4.64   4.627  4.606  4.523]
11 mlp3 rown top idx [101 276   2 120  21 206] [14.122  4.812  4.738  4.654  4.502  4.482]
12 mlp3 rown top idx [101 276   2 206 381 120] [17.722  5.109  4.566  4.553  4.549  4.489]
13 mlp3 rown top idx [101 381 276  90 357  50] [17.555  4.998  4.638  4.371  4.343  4.31 ]
slope 13 on 12 0.46048865  12 on 11 1.0341064
resid std 0.20245166 [334   8 145 339 253 357 374 122  94 176] [ 1.043  0.77   0.762 -0.731 -0.643 -0.592  0.566  0.535 -0.508 -0.477]
blocks.14.mlp.3.bias [378 732  42 394  95 364] [-9.082  0.931  0.848  0.699  0.607 -0.55 ]
blocks.15.mlp.3.bias [378 732  74 142 290 325] [-8.487  0.481  0.477  0.454  0.425  0.42 ]
blocks.14.attn.project.0.bias [378  74 740  94 497 708] [-6.788  0.697  0.578 -0.489  0.478 -0.445]
blocks.15.attn.project.0.bias [378 665 353 199 475 408] [-6.996 -0.967  0.63   0.621 -0.564 -0.502]
blocks.14.project.bias [378 732  42 394 691 383] [-9.458  2.346  1.773  1.54   1.296  1.262]
blocks.15.norm1.bias [378 510 755 740 639  92] [ 2.256 -1.475  0.943 -0.86   0.793  0.777]
blocks.14.norm2.bias [378 639 641 587 213 489] [ 1.18   0.851  0.685 -0.631  0.619  0.617]
blocks.15.norm2.bias [378 639 628 187 734 641] [ 1.184  0.491  0.42   0.42  -0.408  0.407]
norm.bias [378  74 641 394  42 496] [ 0.464 -0.209  0.206 -0.168 -0.163 -0.159]
[[1.    0.919 0.812 0.793 0.744]
 [0.919 1.    0.859 0.84  0.747]
 [0.812 0.859 1.    0.871 0.769]
 [0.793 0.84  0.871 1.    0.725]
 [0.744 0.747 0.769 0.725 1.   ]]
[[1.    0.394 0.897 0.536]
 [0.394 1.    0.359 0.448]
 [0.897 0.359 1.    0.551]
 [0.536 0.448 0.551 1.   ]]
[[1.    0.258 0.641 0.139]
 [0.258 1.    0.412 0.666]
 [0.641 0.412 1.    0.19 ]
 [0.139 0.666 0.19  1.   ]]
[[1.    0.81  0.413 0.613 0.647]
 [0.81  1.    0.541 0.592 0.534]
 [0.413 0.541 1.    0.478 0.333]
 [0.613 0.592 0.478 1.    0.365]
 [0.647 0.534 0.333 0.365 1.   ]]
[[ 1.     0.528  0.399 -0.206]
 [ 0.528  1.     0.749  0.282]
 [ 0.399  0.749  1.     0.231]
 [-0.206  0.282  0.231  1.   ]]
[[1.    0.85  0.717 0.672]
 [0.85  1.    0.84  0.811]
 [0.717 0.84  1.    0.913]
 [0.672 0.811 0.913 1.   ]]
[[1.    0.527 0.822]
 [0.527 1.    0.695]
 [0.822 0.695 1.   ]]
[[ 1.     0.706  0.561  0.292 -0.624 -0.805  0.143]
 [ 0.706  1.     0.705  0.017 -0.773 -0.789 -0.075]
 [ 0.561  0.705  1.    -0.498 -0.573 -0.665  0.006]
 [ 0.292  0.017 -0.498  1.    -0.208 -0.167  0.053]
 [-0.624 -0.773 -0.573 -0.208  1.     0.815  0.224]
 [-0.805 -0.789 -0.665 -0.167  0.815  1.    -0.16 ]
 [ 0.143 -0.075  0.006  0.053  0.224 -0.16   1.   ]]
```

</details>

### Turn 5 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def adjcos(R):
    a = R[:-1]; b = R[1:]
    return (a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
for i in range(16):
    for n in 'thw':
        R = W[f'blocks.{i}.attn.rel_pos_{n}']
        rn = np.linalg.norm(R, axis=1)
        ac = adjcos(R)
        L = R.shape[0]
        if L > 30:
            # subsample
            idx = np.linspace(0, L-1, 28).astype(int)
            print(i, n, 'rn', rn[idx]); 
            print('     adjcos', ac[np.minimum(idx, L-2)], 'min adjcos', ac.min(), ac.argmin())
        else:
            print(i, n, 'rn', rn); print('     adjcos', ac)
```

<details><summary>Sandbox output of code run 5 (12,276 characters)</summary>

```
0 t rn [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45]
     adjcos [ 0.41  0.6   0.42  0.24  0.4   0.17 -0.19 -0.14  0.09  0.16  0.28  0.08  0.36 -0.  ]
0 h rn [1.24 0.66 1.08 0.71 0.91 0.64 0.87 0.61 0.82 0.39 0.65 0.45 0.8  0.45 0.53 0.39 0.6  0.56 0.61 0.69 0.6  0.68 0.59 0.84 0.77 1.   0.   0.  ]
     adjcos [ 0.27  0.09  0.07 -0.19  0.05 -0.16 -0.12 -0.04 -0.01 -0.08 -0.32  0.02  0.2   0.11  0.04  0.07  0.01  0.07 -0.07 -0.22 -0.16 -0.11 -0.14 -0.05 -0.19  0.32 -0.03 -0.03] min adjcos -0.35956642 79
0 w rn [1.61 0.66 1.07 0.51 0.89 0.56 0.92 0.59 0.88 0.47 0.87 0.44 0.86 0.44 0.46 0.46 0.55 0.48 0.64 0.7  0.74 0.69 0.74 0.75 0.9  0.71 0.   0.  ]
     adjcos [ 0.06 -0.03  0.02 -0.04  0.17  0.02  0.13  0.22 -0.13 -0.31 -0.56 -0.27  0.12 -0.26 -0.08  0.26  0.07 -0.12 -0.07 -0.01 -0.31 -0.18 -0.2  -0.11  0.16  0.12 -0.05  0.13] min adjcos -0.5641227 40
1 t rn [1.03 0.76 0.8  0.96 0.93 1.09 0.75 1.48 0.64 0.99 1.01 0.91 0.83 0.95 1.2 ]
     adjcos [ 0.59  0.74  0.76  0.8   0.81  0.59 -0.61 -0.32  0.29  0.81  0.83  0.77  0.66  0.45]
1 h rn [0.85 0.7  0.73 0.71 0.81 0.56 0.59 0.71 0.59 0.54 0.52 0.73 0.69 0.84 0.82 0.71 0.56 0.56 0.69 0.74 0.91 0.76 0.78 0.73 0.65 0.66 0.67 0.  ]
     adjcos [0.35 0.13 0.43 0.39 0.24 0.22 0.28 0.23 0.32 0.29 0.43 0.48 0.51 0.53 0.58 0.69 0.3  0.22 0.61 0.47 0.66 0.68 0.53 0.17 0.59 0.23 0.32 0.15] min adjcos 0.040253423 1
1 w rn [0.85 0.82 0.7  0.72 0.72 0.65 0.58 0.57 0.61 0.66 0.59 0.65 0.74 0.98 0.74 0.47 0.56 0.55 0.69 0.68 0.71 0.72 0.72 0.59 0.62 0.73 0.88 0.  ]
     adjcos [0.11 0.27 0.42 0.42 0.57 0.49 0.37 0.18 0.48 0.51 0.2  0.38 0.54 0.45 0.5  0.49 0.3  0.18 0.42 0.5  0.22 0.33 0.52 0.43 0.16 0.03 0.34 0.04] min adjcos 0.026003584 50
2 t rn [0.81 0.72 0.71 0.6  0.6  0.65 0.67 1.25 0.71 0.69 0.58 0.61 0.65 0.78 0.71]
     adjcos [ 0.34  0.6   0.45  0.7   0.72  0.34 -0.19 -0.07  0.21  0.5   0.61  0.35  0.5   0.15]
2 h rn [1.02 0.95 1.06 0.88 1.02 0.95 1.   0.76 0.88 0.81 0.83 0.89 1.05 0.96 0.9  0.76 0.84 0.77 0.73 0.8  0.73 0.68 0.81 0.76 0.93 1.05 0.   0.  ]
     adjcos [-0.02  0.18  0.28  0.32  0.24  0.21  0.17  0.3   0.21  0.3   0.16  0.53  0.51  0.26  0.14  0.13 -0.02 -0.02  0.04 -0.15  0.12  0.09  0.17  0.3   0.37  0.2   0.   -0.06] min adjcos -0.14899386 38
2 w rn [1.02 0.93 0.88 0.83 0.78 0.68 0.88 0.73 0.82 0.82 0.86 0.8  0.92 0.91 0.88 0.87 0.86 0.72 0.73 0.66 0.82 0.69 0.68 0.77 0.91 1.01 0.   0.  ]
     adjcos [ 0.08  0.39  0.37  0.34  0.21  0.22  0.07  0.27  0.02  0.36  0.17  0.42  0.44  0.4   0.27  0.07  0.11 -0.13 -0.05 -0.2  -0.18 -0.09  0.14  0.26  0.32  0.08 -0.12 -0.11] min adjcos -0.19751531 38
3 t rn [0.79 0.78 0.92 1.07 1.   1.23 1.32 2.37 1.11 1.2  0.99 0.97 0.92 0.88 0.82]
     adjcos [ 0.39  0.58  0.76  0.78  0.83  0.52 -0.37 -0.14  0.34  0.71  0.78  0.86  0.71  0.5 ]
3 h rn [1.23 1.85 1.8  1.85 1.65 1.67 1.57 1.51 1.3  1.19 1.18 1.09 1.26 1.82 1.61 1.16 1.16 1.38 1.58 1.6  1.81 1.9  1.98 1.78 1.69 1.74 1.41]
     adjcos [0.29 0.82 0.85 0.86 0.89 0.88 0.87 0.89 0.81 0.86 0.77 0.45 0.07 0.27 0.2  0.59 0.81 0.91 0.94 0.94 0.93 0.93 0.93 0.94 0.9  0.73]
3 w rn [1.14 1.41 1.56 1.16 1.18 1.34 1.46 1.45 1.44 1.42 1.36 1.22 1.23 1.8  1.37 1.12 1.22 1.36 1.44 1.3  1.33 1.21 1.16 1.12 1.29 1.21 1.29]
     adjcos [0.31 0.75 0.82 0.78 0.86 0.87 0.87 0.9  0.84 0.87 0.8  0.52 0.08 0.29 0.19 0.78 0.85 0.87 0.85 0.82 0.85 0.79 0.74 0.74 0.73 0.6 ]
4 t rn [0.86 0.97 0.88 0.98 0.93 1.2  1.32 2.01 1.19 1.21 0.96 1.13 0.96 0.96 0.73]
     adjcos [ 0.62  0.69  0.67  0.8   0.8   0.4  -0.19 -0.09  0.41  0.74  0.74  0.82  0.75  0.56]
4 h rn [1.23 1.21 1.09 1.09 1.02 0.95 1.06 1.06 0.97 1.   1.02 1.34 1.34 1.25 1.16 1.   1.2  0.92 1.06 1.04 1.02 1.04 1.18 1.27 1.11 1.04 0.  ]
     adjcos [0.42 0.45 0.35 0.37 0.47 0.5  0.57 0.59 0.63 0.69 0.53 0.57 0.75 0.29 0.64 0.74 0.68 0.59 0.54 0.66 0.61 0.64 0.56 0.45 0.38 0.04]
4 w rn [1.08 0.95 1.22 0.84 0.96 0.84 0.88 0.93 0.98 1.18 1.25 1.37 1.41 1.26 1.29 1.01 1.15 0.88 0.97 0.89 1.03 0.78 0.96 1.01 1.07 1.09 0.  ]
     adjcos [0.62 0.53 0.74 0.71 0.5  0.68 0.72 0.68 0.74 0.84 0.74 0.46 0.81 0.55 0.76 0.77 0.65 0.7  0.51 0.57 0.61 0.56 0.57 0.62 0.61 0.03]
5 t rn [0.98 0.98 1.12 0.95 1.12 1.24 1.67 2.17 1.57 1.26 1.03 1.07 1.13 0.85 0.73]
     adjcos [0.52 0.68 0.83 0.72 0.64 0.33 0.17 0.32 0.39 0.66 0.75 0.79 0.65 0.44]
5 h rn [1.44 1.63 1.71 1.69 1.69 1.51 1.49 1.48 1.42 1.45 1.39 1.47 1.36 1.39 1.06 1.25 1.3  1.48 1.6  1.74 1.8  1.99 1.69 1.79 1.68 1.72 0.  ]
     adjcos [0.62 0.76 0.8  0.86 0.84 0.86 0.78 0.84 0.78 0.79 0.77 0.55 0.65 0.62 0.33 0.74 0.85 0.86 0.89 0.88 0.9  0.91 0.84 0.77 0.7  0.07]
5 w rn [1.24 1.04 1.09 1.   0.98 1.19 1.28 1.33 1.35 1.41 1.31 1.47 1.4  1.74 1.31 1.2  1.19 1.21 1.38 1.43 1.33 1.27 1.22 1.18 1.05 1.33 0.  ]
     adjcos [ 0.59  0.49  0.46  0.55  0.63  0.76  0.77  0.83  0.79  0.77  0.72  0.32  0.7   0.72  0.45  0.67  0.7   0.79  0.84  0.78  0.75  0.75  0.74  0.66  0.63 -0.03]
6 t rn [0.77 0.86 0.87 0.85 0.88 1.05 1.61 1.69 1.55 0.99 0.79 0.81 0.83 0.78 0.7 ]
     adjcos [ 0.52  0.65  0.48  0.45  0.5   0.27  0.05 -0.23  0.18  0.57  0.67  0.6   0.58  0.42]
6 h rn [1.58 1.37 1.52 1.37 1.48 1.3  1.33 1.28 1.15 1.19 1.47 1.67 1.74 1.57 1.4  1.38 1.33 1.3  1.55 1.47 1.43 1.48 1.28 1.28 1.35 1.37 0.  ]
     adjcos [0.72 0.7  0.71 0.81 0.78 0.73 0.73 0.83 0.73 0.61 0.78 0.72 0.8  0.6  0.66 0.75 0.8  0.81 0.87 0.88 0.8  0.77 0.69 0.67 0.56 0.16]
6 w rn [1.49 1.37 1.16 1.29 1.21 1.35 1.32 1.43 1.35 1.51 1.48 1.66 1.87 1.55 1.61 1.5  1.47 1.33 1.5  1.21 1.23 1.07 1.22 1.23 1.35 1.26 0.  ]
     adjcos [0.74 0.61 0.72 0.79 0.85 0.83 0.83 0.84 0.86 0.75 0.69 0.77 0.63 0.67 0.83 0.8  0.86 0.86 0.84 0.81 0.56 0.59 0.62 0.41 0.64 0.06]
7 t rn [1.12 1.32 1.34 1.32 1.15 1.2  1.45 1.7  1.56 1.18 1.2  1.35 1.32 1.41 1.21]
     adjcos [ 0.82  0.88  0.85  0.76  0.66  0.52  0.01 -0.02  0.54  0.58  0.89  0.85  0.86  0.77]
7 h rn [1.44 1.47 1.3  1.11 1.23 1.   1.05 1.18 1.18 1.28 1.21 1.52 1.75 1.95 2.01 1.72 1.78 1.35 1.38 1.29 1.34 1.3  1.36 1.37 1.29 1.41 0.  ]
     adjcos [0.67 0.73 0.68 0.77 0.72 0.7  0.72 0.83 0.79 0.66 0.81 0.7  0.81 0.79 0.81 0.88 0.83 0.85 0.87 0.83 0.86 0.9  0.88 0.81 0.68 0.05]
7 w rn [1.32 1.15 1.52 1.41 1.24 1.29 1.29 1.41 1.43 1.42 1.57 1.76 1.94 1.78 1.78 1.52 1.54 1.61 1.6  1.45 1.46 1.24 1.45 1.41 1.35 1.22 0.  ]
     adjcos [0.66 0.69 0.84 0.81 0.78 0.82 0.87 0.86 0.81 0.76 0.73 0.79 0.69 0.73 0.78 0.75 0.81 0.85 0.91 0.85 0.81 0.75 0.83 0.78 0.68 0.04]
8 t rn [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89]
     adjcos [0.48 0.66 0.81 0.62 0.54 0.63 0.14 0.32 0.32 0.64 0.73 0.76 0.74 0.59]
8 h rn [1.78 1.56 1.71 1.6  1.46 1.29 1.39 1.39 1.34 1.33 1.44 1.26 1.32 1.2  1.11 1.05 1.15 1.1  1.05 1.08 1.37 1.49 1.57 1.43 1.52 1.65 0.  ]
     adjcos [0.78 0.81 0.77 0.85 0.81 0.81 0.81 0.81 0.85 0.81 0.64 0.67 0.76 0.55 0.7  0.74 0.67 0.81 0.63 0.77 0.86 0.87 0.85 0.83 0.78 0.05]
8 w rn [1.61 1.33 1.46 1.35 1.24 1.16 1.19 1.39 1.26 1.26 1.34 1.57 1.55 1.61 1.5  1.39 1.46 1.17 1.28 1.26 1.31 1.02 1.33 1.2  1.18 1.21 0.  ]
     adjcos [ 0.73  0.76  0.85  0.67  0.85  0.82  0.79  0.84  0.68  0.81  0.75  0.7   0.77  0.66  0.75  0.8   0.79  0.8   0.77  0.83  0.75  0.72  0.81  0.61  0.61 -0.17]
9 t rn [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
     adjcos [0.65 0.83 0.8  0.82 0.73 0.44 0.43 0.53 0.43 0.63 0.79 0.84 0.77 0.65]
9 h rn [1.36 1.2  1.18 1.14 1.15 1.14 0.91 0.96 1.16 1.15 1.37 1.36 1.58 1.46 1.3  1.17 1.15 0.95 1.16 1.09 1.09 1.06 1.09 1.23 1.25 1.3  0.  ]
     adjcos [0.55 0.53 0.55 0.58 0.73 0.5  0.56 0.68 0.73 0.82 0.75 0.76 0.77 0.64 0.56 0.71 0.77 0.69 0.74 0.8  0.66 0.66 0.78 0.75 0.72 0.01]
9 w rn [1.27 1.26 1.32 1.27 1.35 1.16 1.13 1.16 1.04 1.08 1.06 1.14 1.34 1.42 1.22 1.02 1.13 1.09 1.18 1.06 1.1  1.12 1.16 1.17 1.24 1.27 0.  ]
     adjcos [0.61 0.79 0.83 0.76 0.82 0.6  0.8  0.72 0.67 0.64 0.67 0.63 0.77 0.64 0.45 0.7  0.79 0.74 0.75 0.7  0.82 0.69 0.72 0.67 0.63 0.07]
10 t rn [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
     adjcos [0.58 0.68 0.7  0.6  0.6  0.35 0.18 0.34 0.3  0.48 0.65 0.65 0.77 0.48]
10 h rn [1.13 1.54 1.54 1.35 1.49 1.43 1.4  1.47 1.48 1.52 1.54 1.58 1.36 1.28 1.16 1.03 1.06 0.98 1.03 1.15 1.07 1.05 1.25 1.16 1.28 1.46 0.  ]
     adjcos [0.38 0.65 0.74 0.73 0.71 0.78 0.76 0.77 0.8  0.78 0.71 0.72 0.63 0.63 0.51 0.59 0.64 0.64 0.69 0.6  0.69 0.71 0.74 0.69 0.61 0.16]
10 w rn [1.37 1.47 1.49 1.17 1.23 1.28 0.99 0.89 0.88 0.85 0.95 0.99 1.19 1.23 0.91 1.14 1.04 0.91 1.02 0.96 1.19 1.3  1.32 1.6  1.37 1.66 0.  ]
     adjcos [ 0.56  0.71  0.76  0.66  0.69  0.68  0.5   0.61  0.59  0.48  0.56  0.63  0.76  0.58  0.51  0.58  0.6   0.64  0.63  0.61  0.77  0.68  0.65  0.66  0.66 -0.03]
11 t rn [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
     adjcos [0.15 0.4  0.41 0.16 0.43 0.56 0.47 0.26 0.21 0.38 0.37 0.53 0.65 0.32]
11 h rn [0.81 0.91 0.75 0.78 0.8  0.91 0.95 0.93 0.92 0.95 0.98 0.93 0.98 0.86 1.07 0.95 1.03 0.88 0.78 0.68 0.81 0.79 0.76 0.87 0.75 0.94 0.  ]
     adjcos [0.27 0.32 0.38 0.26 0.36 0.22 0.58 0.67 0.6  0.63 0.57 0.49 0.55 0.53 0.54 0.7  0.7  0.56 0.51 0.42 0.42 0.58 0.37 0.33 0.45 0.08]
11 w rn [1.52 1.49 1.12 1.11 0.92 1.1  0.77 0.85 0.74 0.86 0.99 1.14 1.56 1.62 1.24 1.14 0.98 0.71 0.89 0.81 0.9  1.03 1.   1.1  1.31 1.17 0.  ]
     adjcos [0.69 0.68 0.81 0.77 0.8  0.49 0.59 0.52 0.61 0.53 0.7  0.72 0.89 0.79 0.58 0.71 0.63 0.49 0.5  0.74 0.65 0.81 0.86 0.7  0.68 0.11]
12 t rn [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
     adjcos [ 0.2   0.43  0.39  0.44  0.26  0.37 -0.4   0.04  0.21  0.15  0.29  0.21  0.41 -0.56]
12 h rn [1.06 0.9  0.9  0.74 0.74 0.88 0.82 0.84 0.83 1.12 1.11 1.02 1.09 1.15 1.01 1.08 0.93 0.73 0.92 0.8  0.83 0.92 0.73 0.83 0.92 1.   0.  ]
     adjcos [ 0.37  0.36  0.3   0.13  0.3   0.32  0.39  0.41  0.56  0.26  0.62  0.44  0.6   0.73  0.61  0.26  0.42  0.52  0.44  0.3   0.44  0.3   0.26  0.22  0.45 -0.1 ]
12 w rn [1.12 0.89 0.81 0.69 0.8  0.8  0.86 0.82 0.75 0.71 0.86 1.02 1.09 1.39 1.05 0.81 0.78 0.73 0.65 0.84 0.85 1.   0.81 0.94 0.71 1.   0.  ]
     adjcos [ 0.59  0.19  0.31  0.39  0.59  0.46  0.48  0.36  0.41  0.29  0.64  0.46  0.82  0.69  0.5   0.26  0.38  0.24  0.57  0.5   0.46  0.45  0.48  0.26  0.18 -0.06]
13 t rn [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
     adjcos [-0.08  0.34  0.42  0.42  0.08  0.45  0.14  0.1   0.33  0.32  0.35  0.48  0.43  0.1 ]
13 h rn [0.83 0.9  0.84 0.98 1.03 0.85 0.85 0.98 0.78 0.85 0.82 0.91 0.9  1.01 0.85 0.97 0.87 0.8  0.66 0.93 0.83 0.96 0.88 0.93 0.84 0.98 0.  ]
     adjcos [0.32 0.42 0.38 0.34 0.23 0.42 0.66 0.53 0.44 0.27 0.44 0.36 0.3  0.29 0.26 0.44 0.48 0.37 0.02 0.28 0.12 0.14 0.02 0.14 0.33 0.  ]
13 w rn [0.75 1.24 1.06 0.95 0.96 0.88 0.7  0.79 0.69 0.85 0.7  0.86 0.99 0.84 0.73 0.84 0.71 0.75 0.9  0.72 0.72 1.01 0.76 0.83 0.81 0.96 0.  ]
     adjcos [ 0.41  0.65  0.66  0.49  0.46  0.26  0.44  0.38  0.36  0.4   0.28  0.34  0.61  0.28  0.22  0.4   0.31  0.54  0.49  0.33  0.23  0.09  0.44  0.38  0.32 -0.09]
14 t rn [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
     adjcos [-0.11 -0.06  0.47  0.62  0.43  0.42  0.31  0.1  -0.03  0.44  0.42  0.56  0.31  0.26]
14 h rn [1.07 0.86 1.2  0.96 1.04 0.96 0.94 0.87 1.02 0.94 0.92 0.79 1.03 0.96 0.86 0.86 0.91 1.06 1.06 1.11 0.98 1.   0.91 0.99 1.   1.32 0.  ]
     adjcos [0.39 0.39 0.54 0.62 0.57 0.68 0.71 0.62 0.59 0.6  0.56 0.5  0.6  0.53 0.39 0.65 0.68 0.67 0.78 0.69 0.68 0.61 0.67 0.63 0.57 0.11]
14 w rn [1.15 0.96 1.13 0.96 0.96 0.94 0.92 0.73 0.82 0.82 0.85 1.02 1.23 1.35 0.99 0.9  0.75 0.9  0.72 0.82 0.84 0.87 0.71 1.13 1.02 1.35 0.  ]
     adjcos [ 0.5   0.58  0.63  0.67  0.5   0.56  0.39  0.51  0.49  0.58  0.56  0.47  0.66  0.65  0.32  0.54  0.59  0.41  0.51  0.54  0.61  0.65  0.56  0.65  0.44 -0.15]
15 t rn [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
     adjcos [ 0.19  0.05  0.05  0.02 -0.13 -0.09  0.01 -0.08 -0.04 -0.15 -0.06  0.14  0.04 -0.07]
15 h rn [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
     adjcos [ 0.12 -0.33  0.15  0.1  -0.04 -0.19 -0.05 -0.07 -0.1   0.09  0.06 -0.16]
15 w rn [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
     adjcos [ 0.17 -0.02 -0.01  0.11  0.03 -0.09  0.14 -0.13 -0.08  0.1  -0.13  0.01]
```

</details>

### Turn 6 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for i in range(15):
    for n in 'hw':
        R = W[f'blocks.{i}.attn.rel_pos_{n}']
        rn = np.linalg.norm(R, axis=1)
        print(i, n, R.shape, 'small rows', np.where(rn < 0.05)[0], rn[rn<0.05], ' min of others', rn[rn>=0.05].min())
def cosm(R):
    Rn = R/np.linalg.norm(R,axis=1,keepdims=True)
    return Rn@Rn.T
for i in [10,11,12,13,14]:
    print('block', i, 'rel_pos_t cos')
    print(cosm(W[f'blocks.{i}.attn.rel_pos_t']))
```

<details><summary>Sandbox output of code run 6 (8,987 characters)</summary>

```
0 h (111, 96) small rows [104 105 106 107 108 109 110] [0. 0. 0. 0. 0. 0. 0.]  min of others 0.39202616
0 w (111, 96) small rows [104 105 106 107 108 109 110] [0. 0. 0. 0. 0. 0. 0.]  min of others 0.37951386
1 h (55, 96) small rows [54] [0.]  min of others 0.51962185
1 w (55, 96) small rows [54] [0.]  min of others 0.46537462
2 h (55, 96) small rows [52 53 54] [0. 0. 0.]  min of others 0.6248968
2 w (55, 96) small rows [52 53 54] [0. 0. 0.]  min of others 0.62167805
3 h (27, 96) small rows [] []  min of others 1.0908124
3 w (27, 96) small rows [] []  min of others 1.1163445
4 h (27, 96) small rows [26] [0.]  min of others 0.92294604
4 w (27, 96) small rows [26] [0.]  min of others 0.78120893
5 h (27, 96) small rows [26] [0.]  min of others 1.0582932
5 w (27, 96) small rows [26] [0.]  min of others 0.97606474
6 h (27, 96) small rows [26] [0.]  min of others 1.1460044
6 w (27, 96) small rows [26] [0.]  min of others 1.065555
7 h (27, 96) small rows [26] [0.]  min of others 1.0021741
7 w (27, 96) small rows [26] [0.]  min of others 1.1464508
8 h (27, 96) small rows [26] [0.]  min of others 1.0533715
8 w (27, 96) small rows [26] [0.]  min of others 1.0167722
9 h (27, 96) small rows [26] [0.]  min of others 0.9081126
9 w (27, 96) small rows [26] [0.]  min of others 1.01931
10 h (27, 96) small rows [26] [0.]  min of others 0.98468846
10 w (27, 96) small rows [26] [0.]  min of others 0.8465173
11 h (27, 96) small rows [26] [0.]  min of others 0.68397677
11 w (27, 96) small rows [26] [0.]  min of others 0.7083632
12 h (27, 96) small rows [26] [0.]  min of others 0.72744155
12 w (27, 96) small rows [26] [0.]  min of others 0.6525127
13 h (27, 96) small rows [26] [0.]  min of others 0.6617713
13 w (27, 96) small rows [26] [0.]  min of others 0.692448
14 h (27, 96) small rows [26] [0.]  min of others 0.7880172
14 w (27, 96) small rows [26] [0.]  min of others 0.71164197
block 10 rel_pos_t cos
[[ 1.    0.58  0.42  0.31  0.42  0.4   0.13 -0.29 -0.27  0.01  0.08  0.32  0.25  0.12  0.16]
 [ 0.58  1.    0.68  0.59  0.54  0.47  0.12 -0.56 -0.42 -0.17  0.07  0.3   0.43  0.39  0.21]
 [ 0.42  0.68  1.    0.7   0.51  0.46  0.18 -0.56 -0.47 -0.29 -0.    0.09  0.3   0.29  0.15]
 [ 0.31  0.59  0.7   1.    0.6   0.46  0.16 -0.56 -0.41 -0.29  0.15  0.1   0.19  0.18  0.11]
 [ 0.42  0.54  0.51  0.6   1.    0.6   0.23 -0.41 -0.39 -0.24  0.11  0.22  0.19  0.05 -0.05]
 [ 0.4   0.47  0.46  0.46  0.6   1.    0.35 -0.35 -0.49 -0.17 -0.01  0.07  0.11  0.04 -0.15]
 [ 0.13  0.12  0.18  0.16  0.23  0.35  1.    0.18 -0.13 -0.21 -0.34 -0.37 -0.27 -0.36 -0.43]
 [-0.29 -0.56 -0.56 -0.56 -0.41 -0.35  0.18  1.    0.34 -0.08 -0.5  -0.54 -0.64 -0.64 -0.41]
 [-0.27 -0.42 -0.47 -0.41 -0.39 -0.49 -0.13  0.34  1.    0.3  -0.06 -0.18 -0.26 -0.33 -0.24]
 [ 0.01 -0.17 -0.29 -0.29 -0.24 -0.17 -0.21 -0.08  0.3   1.    0.48  0.36  0.3   0.25  0.09]
 [ 0.08  0.07 -0.    0.15  0.11 -0.01 -0.34 -0.5  -0.06  0.48  1.    0.65  0.52  0.49  0.33]
 [ 0.32  0.3   0.09  0.1   0.22  0.07 -0.37 -0.54 -0.18  0.36  0.65  1.    0.65  0.59  0.34]
 [ 0.25  0.43  0.3   0.19  0.19  0.11 -0.27 -0.64 -0.26  0.3   0.52  0.65  1.    0.77  0.39]
 [ 0.12  0.39  0.29  0.18  0.05  0.04 -0.36 -0.64 -0.33  0.25  0.49  0.59  0.77  1.    0.48]
 [ 0.16  0.21  0.15  0.11 -0.05 -0.15 -0.43 -0.41 -0.24  0.09  0.33  0.34  0.39  0.48  1.  ]]
block 11 rel_pos_t cos
[[ 1.    0.15  0.34 -0.04  0.08 -0.19 -0.26 -0.06 -0.09 -0.02  0.26  0.15  0.12  0.23  0.24]
 [ 0.15  1.    0.4   0.2  -0.03 -0.14 -0.41 -0.47 -0.08  0.18  0.35  0.43  0.38  0.45  0.1 ]
 [ 0.34  0.4   1.    0.41  0.13 -0.11 -0.18 -0.12 -0.13  0.02  0.33  0.51  0.46  0.57  0.24]
 [-0.04  0.2   0.41  1.    0.16 -0.05 -0.2  -0.23 -0.05  0.17  0.26  0.26  0.21  0.21  0.05]
 [ 0.08 -0.03  0.13  0.16  1.    0.43  0.17 -0.16  0.01  0.15  0.04  0.04  0.13  0.23  0.08]
 [-0.19 -0.14 -0.11 -0.05  0.43  1.    0.56  0.17 -0.05 -0.2  -0.26  0.06  0.09  0.09 -0.04]
 [-0.26 -0.41 -0.18 -0.2   0.17  0.56  1.    0.47 -0.02 -0.33 -0.52 -0.26 -0.24 -0.13 -0.18]
 [-0.06 -0.47 -0.12 -0.23 -0.16  0.17  0.47  1.    0.26 -0.29 -0.4  -0.16 -0.47 -0.28 -0.15]
 [-0.09 -0.08 -0.13 -0.05  0.01 -0.05 -0.02  0.26  1.    0.21  0.01 -0.15 -0.32 -0.26 -0.25]
 [-0.02  0.18  0.02  0.17  0.15 -0.2  -0.33 -0.29  0.21  1.    0.38  0.03 -0.07  0.05 -0.05]
 [ 0.26  0.35  0.33  0.26  0.04 -0.26 -0.52 -0.4   0.01  0.38  1.    0.37  0.34  0.44  0.13]
 [ 0.15  0.43  0.51  0.26  0.04  0.06 -0.26 -0.16 -0.15  0.03  0.37  1.    0.53  0.59  0.05]
 [ 0.12  0.38  0.46  0.21  0.13  0.09 -0.24 -0.47 -0.32 -0.07  0.34  0.53  1.    0.65  0.22]
 [ 0.23  0.45  0.57  0.21  0.23  0.09 -0.13 -0.28 -0.26  0.05  0.44  0.59  0.65  1.    0.32]
 [ 0.24  0.1   0.24  0.05  0.08 -0.04 -0.18 -0.15 -0.25 -0.05  0.13  0.05  0.22  0.32  1.  ]]
block 12 rel_pos_t cos
[[ 1.    0.2   0.18  0.09  0.23 -0.29 -0.36  0.02 -0.16 -0.18 -0.17  0.05  0.11 -0.05  0.28]
 [ 0.2   1.    0.43  0.38  0.41  0.07 -0.01 -0.52 -0.2  -0.17  0.06  0.22  0.37  0.34 -0.18]
 [ 0.18  0.43  1.    0.39  0.26  0.02 -0.09 -0.46 -0.36  0.03  0.11  0.09  0.39  0.3  -0.18]
 [ 0.09  0.38  0.39  1.    0.44  0.09  0.12 -0.58 -0.1  -0.14  0.2   0.17  0.28  0.27 -0.23]
 [ 0.23  0.41  0.26  0.44  1.    0.26  0.17 -0.57 -0.1  -0.15 -0.01  0.22  0.17  0.21 -0.08]
 [-0.29  0.07  0.02  0.09  0.26  1.    0.37 -0.44 -0.04  0.16  0.24  0.12 -0.03  0.04 -0.38]
 [-0.36 -0.01 -0.09  0.12  0.17  0.37  1.   -0.4   0.04  0.08  0.04 -0.01 -0.27  0.16 -0.3 ]
 [ 0.02 -0.52 -0.46 -0.58 -0.57 -0.44 -0.4   1.    0.04 -0.15 -0.44 -0.43 -0.38 -0.61  0.5 ]
 [-0.16 -0.2  -0.36 -0.1  -0.1  -0.04  0.04  0.04  1.    0.21 -0.08  0.02 -0.21  0.   -0.21]
 [-0.18 -0.17  0.03 -0.14 -0.15  0.16  0.08 -0.15  0.21  1.    0.15  0.06 -0.09  0.04 -0.35]
 [-0.17  0.06  0.11  0.2  -0.01  0.24  0.04 -0.44 -0.08  0.15  1.    0.29  0.1   0.25 -0.34]
 [ 0.05  0.22  0.09  0.17  0.22  0.12 -0.01 -0.43  0.02  0.06  0.29  1.    0.21  0.34 -0.3 ]
 [ 0.11  0.37  0.39  0.28  0.17 -0.03 -0.27 -0.38 -0.21 -0.09  0.1   0.21  1.    0.41 -0.13]
 [-0.05  0.34  0.3   0.27  0.21  0.04  0.16 -0.61  0.    0.04  0.25  0.34  0.41  1.   -0.56]
 [ 0.28 -0.18 -0.18 -0.23 -0.08 -0.38 -0.3   0.5  -0.21 -0.35 -0.34 -0.3  -0.13 -0.56  1.  ]]
block 13 rel_pos_t cos
[[ 1.   -0.08 -0.15 -0.1  -0.16 -0.28 -0.21 -0.05 -0.22 -0.2   0.    0.09  0.1  -0.01  0.24]
 [-0.08  1.    0.34  0.19  0.11 -0.14 -0.45 -0.39 -0.25 -0.2   0.15  0.33  0.44  0.23  0.08]
 [-0.15  0.34  1.    0.42  0.3  -0.01 -0.14 -0.43 -0.2   0.01  0.21  0.24  0.19  0.09 -0.26]
 [-0.1   0.19  0.42  1.    0.42 -0.02 -0.12 -0.48 -0.31 -0.15  0.11  0.22  0.07  0.1   0.02]
 [-0.16  0.11  0.3   0.42  1.    0.08 -0.03 -0.48 -0.15 -0.1   0.07  0.13  0.18  0.07  0.05]
 [-0.28 -0.14 -0.01 -0.02  0.08  1.    0.45  0.01  0.13  0.11 -0.31 -0.15 -0.17 -0.28 -0.18]
 [-0.21 -0.45 -0.14 -0.12 -0.03  0.45  1.    0.14  0.22  0.12 -0.14 -0.24 -0.39 -0.3  -0.32]
 [-0.05 -0.39 -0.43 -0.48 -0.48  0.01  0.14  1.    0.1  -0.2  -0.47 -0.59 -0.62 -0.32 -0.16]
 [-0.22 -0.25 -0.2  -0.31 -0.15  0.13  0.22  0.1   1.    0.33 -0.13 -0.16 -0.19 -0.36 -0.31]
 [-0.2  -0.2   0.01 -0.15 -0.1   0.11  0.12 -0.2   0.33  1.    0.32  0.    0.08 -0.04 -0.38]
 [ 0.    0.15  0.21  0.11  0.07 -0.31 -0.14 -0.47 -0.13  0.32  1.    0.35  0.24  0.2  -0.05]
 [ 0.09  0.33  0.24  0.22  0.13 -0.15 -0.24 -0.59 -0.16  0.    0.35  1.    0.48  0.18  0.1 ]
 [ 0.1   0.44  0.19  0.07  0.18 -0.17 -0.39 -0.62 -0.19  0.08  0.24  0.48  1.    0.43  0.18]
 [-0.01  0.23  0.09  0.1   0.07 -0.28 -0.3  -0.32 -0.36 -0.04  0.2   0.18  0.43  1.    0.1 ]
 [ 0.24  0.08 -0.26  0.02  0.05 -0.18 -0.32 -0.16 -0.31 -0.38 -0.05  0.1   0.18  0.1   1.  ]]
block 14 rel_pos_t cos
[[ 1.   -0.11  0.16 -0.11 -0.2  -0.4  -0.33 -0.28 -0.01 -0.16 -0.07  0.08  0.08  0.16  0.3 ]
 [-0.11  1.   -0.06 -0.01 -0.07 -0.3  -0.21 -0.3   0.19 -0.12  0.13  0.26 -0.05  0.27  0.1 ]
 [ 0.16 -0.06  1.    0.47  0.28 -0.09 -0.38 -0.35 -0.5   0.06  0.12  0.26  0.46  0.06  0.2 ]
 [-0.11 -0.01  0.47  1.    0.62  0.1  -0.22 -0.51 -0.54  0.13  0.24  0.26  0.39  0.25  0.03]
 [-0.2  -0.07  0.28  0.62  1.    0.43  0.04 -0.5  -0.26  0.04  0.27  0.07  0.05  0.13 -0.2 ]
 [-0.4  -0.3  -0.09  0.1   0.43  1.    0.42  0.13 -0.14 -0.   -0.02 -0.25 -0.28 -0.41 -0.38]
 [-0.33 -0.21 -0.38 -0.22  0.04  0.42  1.    0.31  0.   -0.35 -0.42 -0.47 -0.33 -0.21 -0.28]
 [-0.28 -0.3  -0.35 -0.51 -0.5   0.13  0.31  1.    0.1  -0.12 -0.47 -0.59 -0.32 -0.64 -0.18]
 [-0.01  0.19 -0.5  -0.54 -0.26 -0.14  0.    0.1   1.   -0.03  0.03 -0.13 -0.5  -0.15 -0.15]
 [-0.16 -0.12  0.06  0.13  0.04 -0.   -0.35 -0.12 -0.03  1.    0.44  0.28  0.28 -0.07 -0.32]
 [-0.07  0.13  0.12  0.24  0.27 -0.02 -0.42 -0.47  0.03  0.44  1.    0.42  0.07  0.2  -0.02]
 [ 0.08  0.26  0.26  0.26  0.07 -0.25 -0.47 -0.59 -0.13  0.28  0.42  1.    0.56  0.47  0.04]
 [ 0.08 -0.05  0.46  0.39  0.05 -0.28 -0.33 -0.32 -0.5   0.28  0.07  0.56  1.    0.31 -0.05]
 [ 0.16  0.27  0.06  0.25  0.13 -0.41 -0.21 -0.64 -0.15 -0.07  0.2   0.47  0.31  1.    0.26]
 [ 0.3   0.1   0.2   0.03 -0.2  -0.38 -0.28 -0.18 -0.15 -0.32 -0.02  0.04 -0.05  0.26  1.  ]]
```

</details>

### Turn 7 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for i in range(16):
    p = f'blocks.{i}.attn.'
    H = heads[i]
    qkv = W[p+'qkv.weight']; b = W[p+'qkv.bias']
    proj = W[p+'project.0.weight']
    print('block', i)
    for j, n in enumerate('qkv'):
        w = qkv[j*H*96:(j+1)*H*96].reshape(H, 96, -1); bb = b[j*H*96:(j+1)*H*96].reshape(H, 96)
        print(f'  {n} head fro', np.linalg.norm(w, axis=(1,2)), 'bias norm', np.linalg.norm(bb, axis=1), 'bias mean', bb.mean(1))
    pc = np.linalg.norm(proj.reshape(proj.shape[0], H, 96), axis=(0,2))
    print('  proj col-head fro', pc)
    for n in 'qkv':
        g = W[p+f'pool_{n}.norm_act.0.weight']; bb = W[p+f'pool_{n}.norm_act.0.bias']
        print(f'  norm_{n}: g mean {g.mean():.3f} |g| pct', np.percentile(np.abs(g), [0,10,50,90,100]), 'neg frac', (g<0).mean(), 'bias pct', np.percentile(bb, [0,10,50,90,100]))
```

<details><summary>Sandbox output of code run 7 (12,829 characters)</summary>

```
block 0
  q head fro [7.978] bias norm [2.45] bias mean [0.003]
  k head fro [7.439] bias norm [5.721] bias mean [0.035]
  v head fro [8.334] bias norm [2.138] bias mean [-0.019]
  proj col-head fro [8.288]
  norm_q: g mean 1.069 |g| pct [0.002 0.296 1.094 1.566 2.278] neg frac 0.020833333333333332 bias pct [-1.214 -0.168 -0.059  0.105  1.388]
  norm_k: g mean 1.295 |g| pct [0.024 0.381 1.166 2.327 5.284] neg frac 0.03125 bias pct [-1.034 -0.527 -0.035  0.526  1.117]
  norm_v: g mean 0.965 |g| pct [0.005 0.493 0.918 1.538 2.261] neg frac 0.03125 bias pct [-0.979 -0.174  0.016  0.174  1.176]
block 1
  q head fro [8.07  7.527] bias norm [8.19  4.534] bias mean [-0.028  0.087]
  k head fro [7.643 7.124] bias norm [4.494 5.322] bias mean [ 0.045 -0.077]
  v head fro [9.158 7.851] bias norm [3.32  3.089] bias mean [-0.013 -0.037]
  proj col-head fro [10.398 10.359]
  norm_q: g mean 0.384 |g| pct [0.001 0.021 0.422 0.681 0.863] neg frac 0.09375 bias pct [-0.563 -0.207 -0.014  0.164  0.855]
  norm_k: g mean 2.117 |g| pct [0.006 0.386 1.998 3.771 5.691] neg frac 0.020833333333333332 bias pct [-5.744 -3.289 -0.163  1.102  5.525]
  norm_v: g mean 0.413 |g| pct [0.001 0.005 0.367 0.903 1.388] neg frac 0.125 bias pct [-0.465 -0.089  0.008  0.21   0.59 ]
block 2
  q head fro [10.888 10.709] bias norm [8.745 6.728] bias mean [ 0.041 -0.098]
  k head fro [10.811 10.591] bias norm [3.25  5.931] bias mean [-0.055  0.061]
  v head fro [10.917 10.779] bias norm [2.022 3.154] bias mean [ 0.018 -0.025]
  proj col-head fro [10.933 10.439]
  norm_q: g mean 0.799 |g| pct [0.136 0.402 0.797 1.269 1.925] neg frac 0.0 bias pct [-0.801 -0.078  0.036  0.19   1.323]
  norm_k: g mean 1.238 |g| pct [0.002 0.032 0.944 2.799 3.076] neg frac 0.08333333333333333 bias pct [-1.332 -0.548  0.011  0.494  1.156]
  norm_v: g mean 0.523 |g| pct [0.003 0.048 0.48  1.001 1.513] neg frac 0.052083333333333336 bias pct [-0.875 -0.143 -0.01   0.09   0.508]
block 3
  q head fro [11.027 11.599 10.9   11.524] bias norm [6.696 7.273 5.537 5.635] bias mean [0.006 0.097 0.039 0.067]
  k head fro [ 9.785 10.883 10.116 10.651] bias norm [3.001 5.516 3.521 3.876] bias mean [0.039 0.041 0.011 0.008]
  v head fro [10.778 10.857 10.912 10.974] bias norm [2.922 2.312 2.187 2.736] bias mean [-0.025  0.01  -0.039 -0.005]
  proj col-head fro [14.051 14.162 13.208 13.436]
  norm_q: g mean 0.297 |g| pct [0.001 0.068 0.284 0.542 0.661] neg frac 0.010416666666666666 bias pct [-0.39  -0.155 -0.001  0.102  1.079]
  norm_k: g mean 3.495 |g| pct [0.213 1.719 3.521 4.931 7.365] neg frac 0.0 bias pct [-7.651 -2.841  0.061  2.132  9.082]
  norm_v: g mean 0.969 |g| pct [0.04  0.564 1.013 1.408 1.726] neg frac 0.0 bias pct [-0.722 -0.098  0.014  0.169  0.706]
block 4
  q head fro [14.854 15.249 15.275 15.388] bias norm [6.264 6.948 8.015 6.331] bias mean [-0.029 -0.112  0.058 -0.001]
  k head fro [14.189 14.824 14.796 14.913] bias norm [3.096 5.243 8.858 4.073] bias mean [ 0.041  0.098 -0.186  0.034]
  v head fro [15.419 14.905 15.145 15.114] bias norm [3.673 3.313 3.212 3.029] bias mean [-0.008 -0.041  0.01  -0.05 ]
  proj col-head fro [14.301 13.909 14.563 13.674]
  norm_q: g mean 0.438 |g| pct [0.045 0.236 0.378 0.743 0.932] neg frac 0.0 bias pct [-0.893 -0.12  -0.037  0.052  0.754]
  norm_k: g mean 2.968 |g| pct [0.001 1.113 3.209 4.503 5.519] neg frac 0.020833333333333332 bias pct [-4.81  -0.813 -0.005  0.496  3.8  ]
  norm_v: g mean 0.645 |g| pct [0.023 0.22  0.708 0.982 1.22 ] neg frac 0.010416666666666666 bias pct [-0.715 -0.034  0.032  0.12   0.826]
block 5
  q head fro [15.03  14.88  15.063 15.545] bias norm [5.988 5.185 4.675 6.729] bias mean [-0.03   0.048  0.045  0.068]
  k head fro [14.465 14.491 14.187 15.291] bias norm [4.793 2.798 3.6   5.86 ] bias mean [ 0.008  0.051  0.032 -0.006]
  v head fro [15.253 15.106 15.241 15.255] bias norm [2.817 2.881 3.159 3.038] bias mean [-0.038 -0.054 -0.011 -0.048]
  proj col-head fro [14.193 13.661 13.936 14.312]
  norm_q: g mean 0.409 |g| pct [0.021 0.232 0.376 0.642 0.824] neg frac 0.03125 bias pct [-0.755 -0.06   0.024  0.091  0.449]
  norm_k: g mean 2.775 |g| pct [0.315 1.098 2.82  4.014 6.268] neg frac 0.0 bias pct [-2.679 -0.655 -0.07   0.404  3.574]
  norm_v: g mean 0.941 |g| pct [0.011 0.514 0.966 1.3   2.029] neg frac 0.010416666666666666 bias pct [-0.527 -0.118 -0.046  0.048  0.64 ]
block 6
  q head fro [15.582 15.246 15.391 15.304] bias norm [6.613 5.388 6.297 5.244] bias mean [ 0.044  0.009 -0.034 -0.042]
  k head fro [15.369 14.619 15.213 15.059] bias norm [5.66  3.427 6.063 6.986] bias mean [-0.173 -0.015  0.028  0.025]
  v head fro [15.019 15.387 15.678 15.169] bias norm [2.058 3.221 3.059 3.816] bias mean [-0.025  0.012  0.02   0.052]
  proj col-head fro [14.626 14.467 14.61  13.569]
  norm_q: g mean 0.460 |g| pct [0.015 0.25  0.412 0.782 1.227] neg frac 0.0 bias pct [-0.594 -0.057 -0.004  0.047  0.473]
  norm_k: g mean 2.889 |g| pct [0.101 1.173 2.996 4.605 5.633] neg frac 0.020833333333333332 bias pct [-3.213 -0.696 -0.118  0.636  2.962]
  norm_v: g mean 0.830 |g| pct [0.001 0.454 0.86  1.188 1.595] neg frac 0.010416666666666666 bias pct [-0.554 -0.073 -0.008  0.07   0.522]
block 7
  q head fro [15.39  15.445 15.662 15.083] bias norm [6.659 6.456 6.197 5.828] bias mean [-0.01   0.025  0.002 -0.01 ]
  k head fro [15.323 15.101 15.936 14.458] bias norm [5.898 7.317 8.506 4.863] bias mean [-0.047 -0.105  0.132  0.026]
  v head fro [15.787 15.485 15.125 15.324] bias norm [2.384 2.796 2.787 2.752] bias mean [-0.029  0.012  0.004 -0.037]
  proj col-head fro [14.265 14.171 14.485 14.146]
  norm_q: g mean 0.500 |g| pct [0.019 0.264 0.434 0.923 1.411] neg frac 0.0 bias pct [-0.506 -0.057  0.055  0.133  0.348]
  norm_k: g mean 2.571 |g| pct [0.249 1.273 2.65  3.925 6.702] neg frac 0.0 bias pct [-1.295 -0.523 -0.129  0.418  1.573]
  norm_v: g mean 1.027 |g| pct [0.01  0.543 1.058 1.499 1.723] neg frac 0.0 bias pct [-0.311 -0.09  -0.013  0.089  0.375]
block 8
  q head fro [15.8   15.225 15.526 15.363] bias norm [6.827 4.914 6.148 4.97 ] bias mean [ 0.057 -0.01  -0.042  0.016]
  k head fro [15.574 15.168 15.142 15.074] bias norm [5.973 4.42  4.506 5.069] bias mean [ 0.01  -0.075 -0.097 -0.04 ]
  v head fro [15.544 15.39  15.158 15.38 ] bias norm [3.163 2.349 3.038 2.137] bias mean [ 0.012  0.026 -0.005 -0.023]
  proj col-head fro [14.149 14.391 14.489 14.04 ]
  norm_q: g mean 0.454 |g| pct [0.007 0.221 0.402 0.728 1.295] neg frac 0.020833333333333332 bias pct [-0.49  -0.071  0.028  0.13   0.497]
  norm_k: g mean 2.762 |g| pct [0.306 1.428 2.83  4.009 7.06 ] neg frac 0.0 bias pct [-1.619 -0.489  0.094  0.6    1.931]
  norm_v: g mean 1.156 |g| pct [0.02  0.854 1.191 1.46  1.799] neg frac 0.0 bias pct [-0.393 -0.099 -0.001  0.093  0.294]
block 9
  q head fro [15.552 15.431 15.424 15.374] bias norm [4.775 4.441 4.594 4.39 ] bias mean [-0.026  0.028  0.032  0.031]
  k head fro [14.931 15.018 14.96  14.683] bias norm [3.522 3.485 3.413 3.348] bias mean [ 0.012 -0.025 -0.025 -0.016]
  v head fro [15.479 15.381 15.353 15.351] bias norm [3.202 2.653 2.161 2.192] bias mean [ 0.034  0.016  0.009 -0.005]
  proj col-head fro [14.413 14.553 14.15  14.639]
  norm_q: g mean 0.418 |g| pct [0.029 0.212 0.384 0.667 1.088] neg frac 0.0 bias pct [-0.369 -0.026  0.027  0.117  0.495]
  norm_k: g mean 2.227 |g| pct [0.031 0.976 2.068 3.554 5.9  ] neg frac 0.0 bias pct [-0.872 -0.292 -0.02   0.343  1.996]
  norm_v: g mean 1.277 |g| pct [0.076 0.784 1.309 1.73  1.945] neg frac 0.0 bias pct [-0.459 -0.022  0.049  0.121  0.526]
block 10
  q head fro [15.31  15.413 15.32  15.48 ] bias norm [3.44  4.044 4.266 3.86 ] bias mean [-0.004  0.025  0.023  0.016]
  k head fro [15.211 14.734 14.864 15.102] bias norm [3.632 3.236 3.245 3.169] bias mean [ 0.017 -0.051 -0.031 -0.037]
  v head fro [15.223 15.411 15.155 15.33 ] bias norm [1.868 1.937 2.258 2.413] bias mean [-0.011 -0.013 -0.012 -0.027]
  proj col-head fro [14.354 14.729 14.582 14.729]
  norm_q: g mean 0.439 |g| pct [0.081 0.211 0.344 0.67  1.425] neg frac 0.0 bias pct [-0.304 -0.07   0.033  0.11   0.413]
  norm_k: g mean 2.200 |g| pct [0.095 1.159 2.126 3.38  5.145] neg frac 0.010416666666666666 bias pct [-1.111 -0.397 -0.026  0.326  1.514]
  norm_v: g mean 1.390 |g| pct [0.045 1.015 1.45  1.658 2.048] neg frac 0.0 bias pct [-0.421 -0.132 -0.061  0.014  0.714]
block 11
  q head fro [15.371 15.272 15.384 15.191] bias norm [3.594 3.744 4.08  3.855] bias mean [-0.025  0.025  0.012 -0.021]
  k head fro [15.241 14.684 15.344 14.827] bias norm [3.086 3.676 2.75  2.916] bias mean [ 0.043 -0.03  -0.02   0.041]
  v head fro [15.494 15.229 15.39  15.5  ] bias norm [2.513 1.856 2.067 2.252] bias mean [-0.02   0.012 -0.031 -0.021]
  proj col-head fro [14.533 14.352 14.621 15.011]
  norm_q: g mean 0.568 |g| pct [0.031 0.287 0.555 0.834 1.4  ] neg frac 0.010416666666666666 bias pct [-0.425 -0.08  -0.008  0.07   0.515]
  norm_k: g mean 1.543 |g| pct [0.194 0.668 1.45  2.735 4.43 ] neg frac 0.0 bias pct [-0.899 -0.621 -0.132  0.301  0.822]
  norm_v: g mean 1.330 |g| pct [0.133 0.927 1.38  1.674 1.951] neg frac 0.0 bias pct [-0.39  -0.043  0.038  0.104  0.354]
block 12
  q head fro [15.42  15.374 15.318 15.202] bias norm [3.735 3.943 3.821 4.461] bias mean [0.034 0.089 0.032 0.051]
  k head fro [15.257 15.262 15.318 15.037] bias norm [1.987 2.434 2.862 3.051] bias mean [-0.029 -0.01   0.065 -0.001]
  v head fro [15.283 15.233 15.349 15.198] bias norm [2.097 2.104 2.254 2.032] bias mean [0.013 0.022 0.018 0.024]
  proj col-head fro [15.165 15.064 15.245 15.711]
  norm_q: g mean 0.627 |g| pct [0.092 0.381 0.612 0.868 2.06 ] neg frac 0.0 bias pct [-0.122 -0.08  -0.031  0.05   0.191]
  norm_k: g mean 1.227 |g| pct [0.312 0.736 1.257 1.597 3.832] neg frac 0.0 bias pct [-0.818 -0.51   0.028  0.35   1.005]
  norm_v: g mean 2.011 |g| pct [0.243 1.636 2.024 2.412 2.643] neg frac 0.0 bias pct [-1.152  0.095  0.149  0.199  0.252]
block 13
  q head fro [15.617 15.93  15.7   15.47 ] bias norm [4.839 4.724 5.069 5.902] bias mean [-0.007  0.049  0.073  0.085]
  k head fro [15.142 15.148 15.356 15.321] bias norm [3.28  3.288 2.659 3.353] bias mean [-0.014 -0.001 -0.009 -0.016]
  v head fro [15.344 15.363 15.374 15.323] bias norm [1.547 1.481 1.637 1.699] bias mean [-0.002 -0.004 -0.009 -0.018]
  proj col-head fro [15.586 15.829 15.022 16.069]
  norm_q: g mean 0.647 |g| pct [0.039 0.388 0.662 0.873 1.399] neg frac 0.0 bias pct [-0.479 -0.12  -0.025  0.056  0.153]
  norm_k: g mean 1.429 |g| pct [0.519 0.977 1.417 1.878 4.283] neg frac 0.0 bias pct [-1.893 -1.196 -0.34   0.477  1.356]
  norm_v: g mean 2.181 |g| pct [0.229 1.669 2.282 2.536 2.663] neg frac 0.0 bias pct [-0.936  0.07   0.152  0.204  0.267]
block 14
  q head fro [16.099 15.809 16.003 15.9   15.884 15.916 15.982 16.063] bias norm [6.638 6.923 5.489 5.52  6.357 5.756 5.934 5.561] bias mean [-0.037 -0.033 -0.02  -0.023 -0.019 -0.103 -0.065 -0.039]
  k head fro [15.166 14.849 15.08  15.222 14.8   15.146 15.05  15.122] bias norm [3.61  4.628 3.327 3.703 3.482 3.762 3.812 3.646] bias mean [-0.068 -0.006 -0.029  0.001 -0.029 -0.038 -0.046 -0.032]
  v head fro [15.352 15.55  15.361 15.289 15.482 15.389 15.383 15.397] bias norm [0.863 0.675 0.673 0.74  1.564 0.694 0.783 1.269] bias mean [ 0.006 -0.     0.003 -0.     0.01  -0.007  0.002 -0.004]
  proj col-head fro [20.011 19.939 19.883 19.75  19.871 19.569 20.076 19.465]
  norm_q: g mean 0.391 |g| pct [0.024 0.139 0.397 0.608 1.177] neg frac 0.010416666666666666 bias pct [-0.546 -0.083 -0.01   0.058  0.696]
  norm_k: g mean 2.131 |g| pct [0.01  1.134 1.825 4.18  6.782] neg frac 0.010416666666666666 bias pct [-0.856 -0.517  0.042  0.478  1.366]
  norm_v: g mean 2.024 |g| pct [0.016 1.53  2.104 2.453 2.739] neg frac 0.0 bias pct [-0.339 -0.05  -0.006  0.062  0.255]
block 15
  q head fro [21.57  21.406 21.528 21.744 21.554 21.321 21.405 21.467] bias norm [9.083 7.196 8.629 8.361 8.148 8.165 8.867 7.334] bias mean [ 0.     0.035 -0.013 -0.015 -0.031 -0.022 -0.01   0.026]
  k head fro [21.584 21.623 21.549 21.596 21.647 21.568 21.533 21.67 ] bias norm [7.51  8.159 8.371 8.306 7.888 8.594 7.985 8.834] bias mean [-0.022  0.033 -0.017 -0.038 -0.037  0.101 -0.026 -0.081]
  v head fro [21.41  21.346 21.403 21.351 21.422 21.422 21.454 21.35 ] bias norm [2.365 2.574 2.645 2.605 2.213 2.708 2.423 2.784] bias mean [-0.037 -0.021  0.005 -0.019  0.028  0.025  0.036  0.003]
  proj col-head fro [20.965 20.845 21.131 21.086 20.634 21.39  21.175 20.875]
  norm_q: g mean 0.850 |g| pct [0.186 0.53  0.907 1.085 1.149] neg frac 0.0 bias pct [-1.48  -0.387  0.     0.361  1.248]
  norm_k: g mean 0.848 |g| pct [0.395 0.635 0.885 1.03  1.403] neg frac 0.0 bias pct [-0.901 -0.459  0.01   0.492  0.906]
  norm_v: g mean 1.313 |g| pct [0.    1.054 1.341 1.616 1.725] neg frac 0.010416666666666666 bias pct [-0.144 -0.082 -0.047 -0.018  0.036]
```

</details>

### Turn 8 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w = W['conv_proj.weight']; b = W['conv_proj.bias']
fn = np.linalg.norm(w.reshape(96,-1), axis=1)
print('filter norms', np.sort(fn))
print('bias sorted', np.sort(b))
# RGB correlation
for a,c in [(0,1),(0,2),(1,2)]:
    x = w[:,a].reshape(96,-1); y = w[:,c].reshape(96,-1)
    cs = (x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    print('rgb cos', a, c, np.percentile(cs,[0,5,25,50,75,95,100]))
print('per in-channel fro', np.linalg.norm(w, axis=(0,2,3,4)))
print('per time fro', np.linalg.norm(w, axis=(0,1,3,4)))
print('per-h fro', np.linalg.norm(w, axis=(0,1,2,4)))
print('per-w fro', np.linalg.norm(w, axis=(0,1,2,3)))
# temporal cos
for a,c in [(0,1),(0,2),(1,2)]:
    x = w[:,:,a].reshape(96,-1); y = w[:,:,c].reshape(96,-1)
    cs = (x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    print('time cos', a, c, np.percentile(cs,[0,5,25,50,75,95,100]))
# spatial smoothness: adjacent pixel correlation
x = w
print('adj corr h', np.corrcoef(x[...,:-1,:].ravel(), x[...,1:,:].ravel())[0,1], 'w', np.corrcoef(x[...,:,:-1].ravel(), x[...,:,1:].ravel())[0,1])
# per-filter smoothness
sm = []
for f in range(96):
    xf = w[f]
    sm.append((np.corrcoef(xf[...,:-1,:].ravel(), xf[...,1:,:].ravel())[0,1], np.corrcoef(xf[...,:,:-1].ravel(), xf[...,:,1:].ravel())[0,1]))
sm = np.array(sm)
print('per-filter adj corr h pct', np.percentile(sm[:,0],[0,5,25,50,75,95,100]), 'w', np.percentile(sm[:,1],[0,5,25,50,75,95,100]))
print('filters with low smoothness', np.where(sm.min(1)<0.2)[0], sm[sm.min(1)<0.2])
print('per filter sum', np.sort(w.reshape(96,-1).sum(1)))
ct = W['pos_encoding.class_token']; print('cls', ct)
print('norm.weight sorted', np.sort(W['norm.weight'])[:10], np.sort(W['norm.weight'])[-10:])
hw = W['head.1.weight']; print('head rown pct', np.percentile(np.linalg.norm(hw,axis=1),[0,5,50,95,100]), 'coln pct', np.percentile(np.linalg.norm(hw,axis=0),[0,5,50,95,100]))
print('head sv', np.linalg.svd(hw, compute_uv=False)[[0,1,2,3,10,100,300,500,509,510,511]])
print('head bias pct', np.percentile(W['head.1.bias'],[0,5,50,95,100]))
```

<details><summary>Sandbox output of code run 8 (1,884 characters)</summary>

```
filter norms [0.655 0.717 0.851 0.879 0.921 0.932 0.994 1.027 1.062 1.139 1.148 1.158 1.206 1.219 1.237 1.24  1.248 1.279 1.283 1.285 1.335 1.384 1.385 1.393 1.393 1.394 1.401 1.431 1.432 1.434 1.436 1.465 1.467 1.47  1.483 1.508 1.508 1.526 1.542 1.556 1.56
 1.572 1.573 1.578 1.588 1.59  1.597 1.598 1.599 1.621 1.634 1.638 1.638 1.641 1.65  1.654 1.661 1.692 1.693 1.7   1.705 1.716 1.729 1.741 1.759 1.76  1.767 1.767 1.779 1.779 1.781 1.782 1.783 1.786 1.803 1.818 1.836 1.848 1.849 1.854 1.874 1.898
 1.898 1.947 1.954 1.976 1.98  1.988 1.999 2.002 2.012 2.035 2.077 2.082 2.112 2.262]
bias sorted [-4.19  -3.111 -2.277 -1.731 -1.591 -1.353 -1.324 -1.278 -1.108 -1.079 -1.051 -0.995 -0.905 -0.745 -0.744 -0.722 -0.708 -0.693 -0.656 -0.653 -0.648 -0.643 -0.611 -0.52  -0.446 -0.438 -0.402 -0.366 -0.363 -0.359 -0.322 -0.313 -0.31  -0.306 -0.294
 -0.266 -0.264 -0.255 -0.254 -0.239 -0.226 -0.216 -0.2   -0.165 -0.134 -0.085 -0.078 -0.047 -0.022 -0.019 -0.018 -0.013  0.036  0.074  0.077  0.136  0.149  0.154  0.154  0.183  0.206  0.217  0.256  0.316  0.318  0.326  0.401  0.446  0.455  0.491
  0.507  0.52   0.529  0.539  0.545  0.56   0.591  0.594  0.754  0.764  0.775  0.881  0.894  0.897  0.963  1.031  1.04   1.107  1.27   1.276  1.331  2.004  2.079  2.405  2.779  4.211]
rgb cos 0 1 [-0.979 -0.015  0.385  0.583  0.752  0.9    0.953]
rgb cos 0 2 [-0.838 -0.193  0.237  0.475  0.733  0.891  0.977]
rgb cos 1 2 [-0.99  -0.008  0.529  0.738  0.839  0.939  0.99 ]
Traceback (most recent call last):
  File "<string>", line 14, in <module>
    print('per in-channel fro', np.linalg.norm(w, axis=(0,2,3,4)))
                                ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^
  File "/usr/local/lib/python3.14/site-packages/numpy/linalg/_linalg.py", line 2871, in norm
    raise ValueError("Improper number of dimensions to norm.")
ValueError: Improper number of dimensions to norm.
```

</details>

### Turn 9 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
w = W['conv_proj.weight']; b = W['conv_proj.bias']
def fro(x, keep):
    ax = tuple(a for a in range(x.ndim) if a != keep)
    return np.sqrt((x**2).sum(axis=ax))
print('per in-channel fro', fro(w,1))
print('per time fro', fro(w,2))
print('per-h fro', fro(w,3))
print('per-w fro', fro(w,4))
cs_all = []
for a,c in [(0,1),(0,2),(1,2)]:
    x = w[:,a].reshape(96,-1); y = w[:,c].reshape(96,-1)
    cs = (x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    cs_all.append(cs)
cs_all = np.array(cs_all)
print('rgb cos per filter (01,02,12):'); print(cs_all.T[:96])
for a,c in [(0,1),(0,2),(1,2)]:
    x = w[:,:,a].reshape(96,-1); y = w[:,:,c].reshape(96,-1)
    cs = (x*y).sum(1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    print('time cos', a, c, np.percentile(cs,[0,5,25,50,75,95,100]))
sm = []
for f in range(96):
    xf = w[f]
    sm.append((np.corrcoef(xf[...,:-1,:].ravel(), xf[...,1:,:].ravel())[0,1], np.corrcoef(xf[...,:,:-1].ravel(), xf[...,:,1:].ravel())[0,1]))
sm = np.array(sm)
print('per-filter adj corr h pct', np.percentile(sm[:,0],[0,5,25,50,75,95,100]), 'w', np.percentile(sm[:,1],[0,5,25,50,75,95,100]))
print('per filter sum', np.sort(w.reshape(96,-1).sum(1)))
print('per filter per channel sum'); print(w.sum(axis=(2,3,4))[:96])
ct = W['pos_encoding.class_token']; print('cls', ct)
print('norm.weight sorted', np.sort(W['norm.weight'])[:10], np.sort(W['norm.weight'])[-10:])
hw = W['head.1.weight']; print('head rown pct', np.percentile(np.linalg.norm(hw,axis=1),[0,5,50,95,100]), 'coln pct', np.percentile(np.linalg.norm(hw,axis=0),[0,5,50,95,100]))
print('head sv', np.linalg.svd(hw, compute_uv=False)[[0,1,2,3,10,100,300,500,509,510,511]])
print('head bias pct', np.percentile(W['head.1.bias'],[0,5,50,95,100]))
```

<details><summary>Sandbox output of code run 9 (6,895 characters)</summary>

```
per in-channel fro [8.776 9.863 8.503]
per time fro [ 0.    15.703  0.   ]
per-h fro [3.354 4.103 5.186 7.359 7.194 6.852 6.225]
per-w fro [3.496 4.305 5.114 7.439 7.444 6.762 5.763]
rgb cos per filter (01,02,12):
[[ 0.586  0.822  0.413]
 [ 0.461  0.283  0.89 ]
 [-0.321  0.733 -0.254]
 [ 0.165  0.064  0.934]
 [ 0.035  0.551  0.536]
 [ 0.583  0.298  0.832]
 [ 0.293  0.276  0.2  ]
 [ 0.953  0.917  0.962]
 [ 0.892  0.746  0.861]
 [ 0.849  0.074  0.458]
 [ 0.359  0.699  0.339]
 [ 0.686  0.683  0.883]
 [ 0.788 -0.164  0.135]
 [ 0.616  0.799  0.519]
 [ 0.5    0.411  0.261]
 [ 0.62   0.353  0.675]
 [ 0.611  0.733  0.822]
 [ 0.761  0.566  0.649]
 [ 0.29   0.341  0.838]
 [ 0.914  0.977  0.915]
 [ 0.654  0.359 -0.082]
 [ 0.58  -0.058  0.6  ]
 [ 0.562  0.544  0.387]
 [ 0.844  0.592  0.594]
 [ 0.197  0.783  0.376]
 [ 0.867  0.728  0.865]
 [ 0.926  0.833  0.967]
 [ 0.731  0.875  0.763]
 [ 0.747  0.36   0.752]
 [ 0.489  0.165  0.531]
 [ 0.432  0.264  0.72 ]
 [ 0.749  0.295  0.715]
 [ 0.679  0.593  0.832]
 [ 0.892  0.292  0.366]
 [ 0.888  0.624  0.836]
 [ 0.614  0.66   0.933]
 [ 0.62   0.349  0.828]
 [ 0.446  0.162  0.577]
 [ 0.464  0.252  0.85 ]
 [ 0.864  0.864  0.776]
 [ 0.532  0.72   0.748]
 [-0.665  0.883 -0.824]
 [ 0.265  0.43   0.881]
 [ 0.392  0.183  0.521]
 [ 0.583  0.654  0.624]
 [ 0.845  0.123  0.502]
 [ 0.517  0.402  0.802]
 [ 0.802  0.701  0.447]
 [ 0.572  0.375  0.726]
 [ 0.88   0.782  0.874]
 [ 0.709  0.85   0.759]
 [ 0.339  0.52   0.191]
 [ 0.743  0.698  0.803]
 [ 0.343  0.03   0.921]
 [ 0.871  0.972  0.859]
 [ 0.623  0.269  0.764]
 [ 0.564  0.322  0.901]
 [ 0.73   0.779  0.711]
 [ 0.42   0.168  0.836]
 [ 0.344  0.105  0.592]
 [ 0.668  0.779  0.684]
 [ 0.641  0.157  0.595]
 [ 0.649  0.238  0.788]
 [ 0.769  0.878  0.896]
 [ 0.561  0.385  0.803]
 [ 0.365  0.591  0.79 ]
 [ 0.715  0.813  0.705]
 [ 0.895  0.403  0.5  ]
 [ 0.505  0.283  0.689]
 [ 0.604  0.769  0.742]
 [ 0.296  0.667  0.541]
 [ 0.943  0.964  0.99 ]
 [-0.003 -0.173  0.797]
 [ 0.581  0.451  0.856]
 [ 0.851  0.58   0.229]
 [ 0.792  0.724  0.952]
 [ 0.317 -0.541  0.016]
 [ 0.399  0.615  0.33 ]
 [ 0.087 -0.441  0.801]
 [ 0.688  0.915  0.778]
 [ 0.244  0.065  0.911]
 [-0.979  0.498 -0.409]
 [ 0.935  0.838  0.623]
 [ 0.71  -0.03   0.573]
 [ 0.362  0.394  0.745]
 [ 0.582 -0.557 -0.99 ]
 [ 0.124  0.814  0.402]
 [ 0.481  0.064  0.68 ]
 [-0.794 -0.838  0.98 ]
 [ 0.496  0.021  0.54 ]
 [ 0.452  0.236  0.864]
 [ 0.827  0.879  0.733]
 [ 0.818  0.711  0.684]
 [-0.05  -0.253  0.861]
 [ 0.247  0.079  0.839]
 [ 0.445  0.618  0.836]]
<string>:22: RuntimeWarning: invalid value encountered in divide
time cos 0 1 [nan nan nan nan nan nan nan]
time cos 0 2 [nan nan nan nan nan nan nan]
time cos 1 2 [nan nan nan nan nan nan nan]
per-filter adj corr h pct [0.013 0.178 0.369 0.501 0.649 0.938 0.986] w [-0.017  0.156  0.404  0.54   0.665  0.915  0.984]
per filter sum [-7.831 -1.341 -0.591 -0.421 -0.39  -0.243 -0.213 -0.21  -0.185 -0.139 -0.103 -0.091 -0.081 -0.078 -0.056 -0.029 -0.015  0.016  0.076  0.084  0.101  0.107  0.118  0.125  0.13   0.133  0.138  0.141  0.166  0.195  0.202  0.218  0.23   0.237  0.24
  0.272  0.276  0.278  0.282  0.288  0.303  0.315  0.325  0.342  0.383  0.385  0.389  0.39   0.405  0.413  0.431  0.448  0.452  0.453  0.456  0.459  0.47   0.473  0.485  0.492  0.517  0.54   0.558  0.562  0.563  0.566  0.569  0.57   0.588  0.589
  0.591  0.605  0.613  0.635  0.641  0.674  0.736  0.763  0.769  0.79   0.841  0.883  0.9    0.901  1.033  1.057  1.06   1.066  1.075  1.173  1.19   1.191  1.213  1.215  1.656  1.704]
per filter per channel sum
[[ 1.673 -3.148  1.863]
 [ 0.591 -0.611  0.511]
 [ 1.295 -3.961  2.575]
 [ 0.414 -0.241  0.212]
 [ 0.772 -0.711  0.479]
 [ 0.87  -0.769  0.504]
 [ 1.212 -2.291  1.67 ]
 [-1.904 -3.138 -2.789]
 [ 0.209 -0.288  0.155]
 [ 0.432 -0.29   0.342]
 [ 1.171 -2.162  2.164]
 [-0.512  1.381 -0.64 ]
 [ 0.74  -0.428 -0.174]
 [ 0.518 -1.333  1.198]
 [ 0.047  0.327  0.395]
 [ 0.225 -1.04   1.205]
 [ 0.772 -1.966  1.055]
 [ 0.603 -0.357  0.517]
 [-0.001  0.079  0.557]
 [ 0.187  0.071  0.312]
 [ 0.982 -1.019  0.878]
 [ 0.147 -0.317  0.729]
 [-0.322  0.612 -0.711]
 [ 0.596 -0.864  1.483]
 [ 1.339 -2.213  2.087]
 [ 1.188 -0.477  0.346]
 [ 1.295 -0.252 -1.256]
 [ 0.312 -0.553  0.407]
 [ 0.043  0.458 -0.187]
 [ 0.684 -1.959  1.579]
 [ 0.503 -1.092  0.867]
 [ 0.579  0.37   0.112]
 [ 1.249 -1.739  0.766]
 [ 0.347 -0.275  0.381]
 [ 0.121  0.411 -0.127]
 [ 0.464 -0.985  0.465]
 [ 0.54  -1.267  1.627]
 [ 1.055 -1.811  0.874]
 [ 0.547 -1.106  0.349]
 [ 0.413 -0.263 -0.025]
 [ 0.464 -1.222  0.743]
 [-1.758  5.416 -5.   ]
 [ 0.437 -0.232  0.861]
 [ 0.79  -0.111  0.977]
 [ 1.19  -1.278  0.658]
 [ 0.523 -1.022  0.256]
 [ 0.942 -1.749  1.449]
 [ 0.354 -0.848  0.711]
 [ 1.266 -2.397  1.921]
 [ 0.73  -0.365 -0.04 ]
 [ 1.031 -1.563  1.722]
 [-0.13   0.304 -0.252]
 [ 0.985 -2.015  1.232]
 [ 0.212  0.237 -0.316]
 [ 0.864 -1.267  0.859]
 [ 1.102  0.061 -0.489]
 [ 0.561 -0.683  0.251]
 [-0.043  0.835 -0.203]
 [ 0.862 -1.109  1.322]
 [ 0.956 -2.586  2.367]
 [ 1.23  -2.428  1.646]
 [ 0.813 -1.764  1.233]
 [ 0.175 -0.527  0.804]
 [ 0.707 -1.147  0.899]
 [ 1.169 -0.135 -0.604]
 [ 1.351 -2.329  1.086]
 [ 1.095 -0.726  0.664]
 [-0.067  0.081  0.128]
 [ 1.497 -2.025  0.941]
 [ 1.828 -3.126  1.539]
 [ 0.974 -1.059  0.698]
 [ 1.463 -0.782 -0.118]
 [-0.153 -1.248  1.215]
 [ 1.393 -2.293  1.095]
 [ 1.192 -0.657  0.032]
 [ 0.735 -1.029 -0.297]
 [ 0.678 -1.965  1.258]
 [ 1.757 -2.215  2.161]
 [ 0.409 -0.453  0.332]
 [ 1.72  -2.495  1.248]
 [ 0.514 -1.324  0.708]
 [-8.186  9.975 -0.598]
 [ 0.055  2.459 -1.997]
 [ 0.679 -0.913  0.797]
 [ 0.862 -0.994  0.72 ]
 [ 0.34  10.259 -9.697]
 [ 1.726 -3.126  1.637]
 [ 0.474 -1.126  0.736]
 [-6.42   3.053  2.977]
 [-0.18   0.237  0.413]
 [ 1.295 -1.275 -0.005]
 [ 0.737 -1.791  1.325]
 [ 0.939 -0.686 -0.153]
 [ 0.078 -0.004  0.269]
 [-0.214 -0.906  1.04 ]
 [ 0.322  0.116  0.445]]
cls [ 0.193  0.047  0.047  0.231 -0.14   0.128 -0.014 -0.061  0.125 -0.048  0.05  -0.16  -0.167  0.091 -0.106  0.096  0.158 -0.07  -0.134  0.056  0.099  0.174 -0.053 -0.153 -0.106  0.151  0.196  0.015  0.316 -0.059 -0.18  -0.063 -0.052 -0.037 -0.057
 -0.063  0.017  0.179  0.027 -0.197  0.127  0.002 -0.111 -0.255 -0.123  0.141 -0.14   0.216  0.107  0.133  0.168 -0.102  0.079 -0.064  0.145 -0.137 -0.113 -0.049 -0.049 -0.044 -0.048  0.239 -0.129  0.115  0.019 -0.209 -0.037  0.144 -0.02  -0.257
 -0.187 -0.078 -0.06  -0.205  0.267  0.035 -0.093 -0.089  0.224  0.125  0.091 -0.029 -0.115 -0.127  0.136  0.012 -0.094  0.195 -0.111  0.099  0.147  0.042  0.143  0.106  0.054  0.155]
norm.weight sorted [0.031 0.161 0.18  0.201 0.202 0.208 0.208 0.209 0.212 0.212] [0.336 0.337 0.337 0.338 0.339 0.342 0.342 0.343 0.346 0.354]
head rown pct [0.866 1.11  1.316 1.475 1.646] coln pct [0.918 0.988 1.072 1.148 1.551]
head sv [5.503 5.461 5.098 4.965 4.42  0.672 0.358 0.11  0.09  0.088 0.085]
head bias pct [-1.463 -0.76  -0.02   0.728  1.181]
```

</details>

### Turn 10 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
w = W['conv_proj.weight']
print('t0 absmax', np.abs(w[:,:,0]).max(), 't2 absmax', np.abs(w[:,:,2]).max(), 'exact zeros count', (w==0).sum(), w.size)
c = w[:,:,1]  # 96,3,7,7
print('center std', c.std(), 'per-ch std', c.std(axis=(0,2,3)))
# noise estimate via second differences
d2h = c[:,:,:-2,:] - 2*c[:,:,1:-1,:] + c[:,:,2:,:]
d2w = c[:,:,:,:-2] - 2*c[:,:,:,1:-1] + c[:,:,:,2:]
print('global d2 sigma est h', np.sqrt((d2h**2).mean()/6), 'w', np.sqrt((d2w**2).mean()/6), 'median-based', np.median(np.abs(d2h))/0.6745/np.sqrt(6), np.median(np.abs(d2w))/0.6745/np.sqrt(6))
# per filter
pf = np.sqrt(((d2h**2).mean(axis=(1,2,3)) + (d2w**2).mean(axis=(1,2,3)))/12)
fn = np.linalg.norm(c.reshape(96,-1),axis=1)
fstd = c.reshape(96,-1).std(1)
o = np.argsort(fn)
print('per filter (sorted by norm): norm, std, d2-noise-est')
print(np.c_[fn[o], fstd[o], pf[o]])
# gray component (mean over rgb) and color-difference components
g = c.mean(1); 
d2 = g[:,:-2,:]-2*g[:,1:-1,:]+g[:,2:,:]
print('gray comp std', g.std(), 'd2 noise est', np.sqrt((d2**2).mean()/6))
for a,b in [(0,1),(0,2),(1,2)]:
    df = (c[:,a]-c[:,b])/np.sqrt(2)
    d2 = df[:,:-2,:]-2*df[:,1:-1,:]+df[:,2:,:]
    print('diff', a,b,'std', df.std(), 'd2 noise est', np.sqrt((d2**2).mean()/6), 'median', np.median(np.abs(d2))/0.6745/np.sqrt(6))
# comparisons: pool conv kernels noise
for i in [0,1,2,5,10,14]:
    for n in 'qkv':
        k = W[f'blocks.{i}.attn.pool_{n}.pool.weight'][:,0]
        print(i, n, 'std', k.std(), 'median abs/0.6745', np.median(np.abs(k))/0.6745, 'per-t fro', np.sqrt((k**2).sum(axis=(0,2,3))))
```

<details><summary>Sandbox output of code run 10 (4,228 characters)</summary>

```
t0 absmax 0.0 t2 absmax 0.0 exact zeros count 28224 42336
center std 0.13216951 per-ch std [0.1276 0.1432 0.1236]
global d2 sigma est h 0.09289804 w 0.0873272 median-based 0.06464860115712356 0.061756054352234725
per filter (sorted by norm): norm, std, d2-noise-est
[[0.6555 0.0539 0.0301]
 [0.7173 0.0257 0.015 ]
 [0.851  0.07   0.0364]
 [0.8787 0.0724 0.0275]
 [0.9209 0.0755 0.0276]
 [0.932  0.0766 0.0483]
 [0.9937 0.0815 0.0387]
 [1.0267 0.0844 0.0536]
 [1.0623 0.0876 0.0276]
 [1.1389 0.0938 0.0622]
 [1.1477 0.0946 0.0591]
 [1.1577 0.0948 0.0406]
 [1.2059 0.0995 0.0437]
 [1.2189 0.1005 0.0527]
 [1.237  0.102  0.0571]
 [1.2401 0.1022 0.0528]
 [1.2478 0.1028 0.0784]
 [1.279  0.1055 0.0593]
 [1.2827 0.1058 0.0218]
 [1.285  0.1057 0.0889]
 [1.3352 0.1097 0.0214]
 [1.384  0.1141 0.0722]
 [1.3851 0.1142 0.0848]
 [1.3926 0.1146 0.0762]
 [1.3928 0.1149 0.0762]
 [1.3937 0.1149 0.0962]
 [1.4009 0.1155 0.0762]
 [1.4307 0.1178 0.066 ]
 [1.4322 0.1181 0.0701]
 [1.434  0.1183 0.0956]
 [1.4363 0.1185 0.0726]
 [1.4651 0.1208 0.0758]
 [1.4666 0.1209 0.0938]
 [1.4698 0.1212 0.0206]
 [1.4826 0.1223 0.0744]
 [1.5078 0.1243 0.1088]
 [1.5084 0.1244 0.0814]
 [1.5263 0.1258 0.0869]
 [1.5418 0.1271 0.0912]
 [1.5564 0.1284 0.1077]
 [1.5596 0.1286 0.1184]
 [1.5723 0.1297 0.0765]
 [1.5735 0.1293 0.0926]
 [1.5784 0.1302 0.0788]
 [1.5882 0.131  0.0929]
 [1.5901 0.1311 0.1196]
 [1.5969 0.1316 0.0913]
 [1.5978 0.1318 0.117 ]
 [1.5985 0.1318 0.1089]
 [1.6207 0.1337 0.0902]
 [1.634  0.1347 0.1041]
 [1.6379 0.135  0.0767]
 [1.6383 0.1351 0.1016]
 [1.641  0.1353 0.1005]
 [1.6504 0.1361 0.1014]
 [1.6543 0.1364 0.0692]
 [1.6611 0.137  0.1009]
 [1.6923 0.1395 0.0923]
 [1.6933 0.1396 0.0831]
 [1.7002 0.1402 0.0594]
 [1.7055 0.1407 0.0251]
 [1.7159 0.1415 0.1055]
 [1.7291 0.1426 0.0604]
 [1.7411 0.1436 0.1262]
 [1.7588 0.145  0.1179]
 [1.7599 0.1451 0.126 ]
 [1.767  0.1457 0.0216]
 [1.7671 0.1456 0.1148]
 [1.7786 0.1467 0.0643]
 [1.7791 0.1467 0.0727]
 [1.781  0.1469 0.0812]
 [1.7819 0.147  0.1079]
 [1.7835 0.1471 0.1105]
 [1.7856 0.1473 0.1039]
 [1.8028 0.1487 0.144 ]
 [1.818  0.1499 0.0944]
 [1.8364 0.1515 0.1063]
 [1.8484 0.1524 0.1251]
 [1.8494 0.1525 0.1075]
 [1.8542 0.1529 0.1242]
 [1.8743 0.1545 0.1506]
 [1.8977 0.1564 0.1318]
 [1.8984 0.1565 0.138 ]
 [1.9468 0.1604 0.0174]
 [1.9542 0.1612 0.1061]
 [1.9761 0.1629 0.103 ]
 [1.9798 0.1632 0.1125]
 [1.9875 0.1639 0.1327]
 [1.9988 0.1648 0.1153]
 [2.0017 0.1649 0.0887]
 [2.0122 0.166  0.1247]
 [2.0353 0.1678 0.1214]
 [2.0771 0.1713 0.0949]
 [2.0825 0.1718 0.1146]
 [2.1119 0.1741 0.0179]
 [2.2616 0.1865 0.1611]]
gray comp std 0.10798807 d2 noise est 0.090761244
diff 0 1 std 0.09429063276325506 d2 noise est 0.025890588483188592 median 0.022239644852941522
diff 0 2 std 0.09868133724871697 d2 noise est 0.022869226622042337 median 0.020044196429009023
diff 1 2 std 0.083575284726754 d2 noise est 0.02393042084398334 median 0.02110249166461034
0 q std 0.08691083 median abs/0.6745 0.0 per-t fro [0.     4.4249 0.    ]
0 k std 0.08986955 median abs/0.6745 0.0 per-t fro [0.    4.581 0.   ]
0 v std 0.10195324 median abs/0.6745 0.0 per-t fro [0.     5.1941 0.    ]
1 q std 0.07476149 median abs/0.6745 0.0 per-t fro [0.     3.8064 0.    ]
1 k std 0.09128032 median abs/0.6745 0.0 per-t fro [0.     4.6515 0.    ]
1 v std 0.08216482 median abs/0.6745 0.0 per-t fro [0.     4.1842 0.    ]
2 q std 0.086479865 median abs/0.6745 0.0 per-t fro [0.     4.4037 0.    ]
2 k std 0.09798778 median abs/0.6745 0.0 per-t fro [0.     4.9916 0.    ]
2 v std 0.08885371 median abs/0.6745 0.0 per-t fro [0.     4.5247 0.    ]
5 q std 0.07844285 median abs/0.6745 0.0 per-t fro [0.     3.9941 0.    ]
5 k std 0.0820302 median abs/0.6745 0.0 per-t fro [0.     4.1763 0.    ]
5 v std 0.081827246 median abs/0.6745 0.0 per-t fro [0.    4.166 0.   ]
10 q std 0.081815 median abs/0.6745 0.0 per-t fro [0.     4.1675 0.    ]
10 k std 0.08250068 median abs/0.6745 0.0 per-t fro [0.    4.205 0.   ]
10 v std 0.08434994 median abs/0.6745 0.0 per-t fro [0.     4.2944 0.    ]
14 q std 0.09035913 median abs/0.6745 0.0 per-t fro [0.     4.6235 0.    ]
14 k std 0.076581344 median abs/0.6745 0.0 per-t fro [0.     3.9009 0.    ]
14 v std 0.08225798 median abs/0.6745 0.0 per-t fro [0.    4.188 0.   ]
```

</details>

### Turn 11 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for i in range(16):
    for n in 'qkv':
        k = W[f'blocks.{i}.attn.pool_{n}.pool.weight'][:,0]
        t = np.abs(k).max(axis=(0,2,3))
        c = k[:,1]  # 96,3,3
        prof = np.sqrt((c**2).mean(0))
        mean = c.mean(0)
        rn = np.linalg.norm(c.reshape(96,-1),axis=1)
        print(i, n, 'tmax', t, 'rms 3x3', prof.ravel(), 'mean 3x3', mean.ravel(), 'rn min/med/max %.3f %.3f %.3f'%(rn.min(), np.median(rn), rn.max()))
```

<details><summary>Sandbox output of code run 11 (9,525 characters)</summary>

```
0 q tmax [0.    0.555 0.   ] rms 3x3 [0.089 0.145 0.098 0.131 0.24  0.186 0.097 0.167 0.137] mean 3x3 [ 0.002  0.001 -0.006  0.008  0.026 -0.003 -0.016 -0.026 -0.007] rn min/med/max 0.048 0.414 0.880
0 k tmax [0.    0.635 0.   ] rms 3x3 [0.263 0.161 0.139 0.177 0.125 0.103 0.161 0.107 0.096] mean 3x3 [-0.05  -0.038 -0.004 -0.016  0.005 -0.014 -0.006  0.002  0.002] rn min/med/max 0.166 0.426 1.239
0 v tmax [0.    0.852 0.   ] rms 3x3 [0.346 0.165 0.151 0.194 0.11  0.102 0.177 0.099 0.101] mean 3x3 [ 0.032  0.016  0.007  0.02   0.01   0.011  0.006  0.002 -0.004] rn min/med/max 0.225 0.475 1.131
1 q tmax [0.    0.462 0.   ] rms 3x3 [0.114 0.102 0.105 0.112 0.192 0.14  0.101 0.145 0.128] mean 3x3 [-0.011 -0.014 -0.006  0.012  0.008  0.003  0.005  0.019  0.001] rn min/med/max 0.073 0.372 0.743
1 k tmax [0.    0.566 0.   ] rms 3x3 [0.152 0.126 0.149 0.143 0.146 0.152 0.169 0.166 0.207] mean 3x3 [-0.015  0.011 -0.005 -0.012 -0.013 -0.007 -0.004 -0.031 -0.03 ] rn min/med/max 0.115 0.449 0.929
1 v tmax [0.   0.59 0.  ] rms 3x3 [0.134 0.105 0.151 0.111 0.117 0.137 0.153 0.147 0.202] mean 3x3 [-0.014 -0.018 -0.006  0.006 -0.004  0.005 -0.016 -0.004  0.002] rn min/med/max 0.095 0.353 0.923
2 q tmax [0.    0.771 0.   ] rms 3x3 [0.09  0.146 0.093 0.146 0.246 0.162 0.095 0.164 0.14 ] mean 3x3 [ 0.003  0.012  0.001  0.007 -0.002  0.01   0.001 -0.004  0.018] rn min/med/max 0.160 0.430 1.003
2 k tmax [0.    0.513 0.   ] rms 3x3 [0.155 0.155 0.198 0.146 0.139 0.166 0.178 0.159 0.216] mean 3x3 [-0.     0.009 -0.01   0.007  0.019  0.008  0.022  0.027  0.008] rn min/med/max 0.129 0.460 1.046
2 v tmax [0.    0.583 0.   ] rms 3x3 [0.153 0.115 0.176 0.113 0.095 0.146 0.167 0.158 0.223] mean 3x3 [ 0.002 -0.006 -0.011  0.003 -0.008 -0.018  0.005 -0.004 -0.014] rn min/med/max 0.105 0.390 0.981
3 q tmax [0.    0.365 0.   ] rms 3x3 [0.103 0.122 0.115 0.109 0.165 0.118 0.115 0.137 0.152] mean 3x3 [-0.003  0.012  0.009 -0.01  -0.009 -0.005 -0.003  0.002  0.006] rn min/med/max 0.099 0.358 0.735
3 k tmax [0.    0.507 0.   ] rms 3x3 [0.068 0.075 0.101 0.076 0.15  0.195 0.095 0.196 0.29 ] mean 3x3 [0.001 0.008 0.012 0.003 0.014 0.03  0.001 0.018 0.023] rn min/med/max 0.116 0.465 0.716
3 v tmax [0.    0.539 0.   ] rms 3x3 [0.063 0.089 0.112 0.093 0.135 0.161 0.107 0.172 0.226] mean 3x3 [-0.013 -0.015 -0.022  0.001  0.002  0.001  0.003  0.036  0.029] rn min/med/max 0.060 0.382 0.811
4 q tmax [0.    0.617 0.   ] rms 3x3 [0.072 0.128 0.076 0.112 0.333 0.119 0.089 0.139 0.095] mean 3x3 [ 0.015  0.041 -0.     0.003  0.006 -0.003 -0.011  0.008  0.001] rn min/med/max 0.109 0.456 0.656
4 k tmax [0.    0.486 0.   ] rms 3x3 [0.1   0.146 0.124 0.095 0.235 0.181 0.127 0.174 0.173] mean 3x3 [ 0.012  0.006  0.021  0.011  0.03   0.025  0.003 -0.     0.001] rn min/med/max 0.107 0.458 0.730
4 v tmax [0.    0.573 0.   ] rms 3x3 [0.089 0.128 0.107 0.089 0.204 0.171 0.09  0.178 0.17 ] mean 3x3 [ 0.015  0.005  0.002  0.011  0.004 -0.019  0.009 -0.006 -0.023] rn min/med/max 0.069 0.350 1.095
5 q tmax [0.    0.705 0.   ] rms 3x3 [0.075 0.125 0.068 0.095 0.302 0.097 0.08  0.136 0.078] mean 3x3 [-0.002  0.001 -0.002  0.005 -0.026  0.002  0.005  0.029  0.019] rn min/med/max 0.094 0.406 0.804
5 k tmax [0.    0.616 0.   ] rms 3x3 [0.088 0.084 0.12  0.074 0.076 0.168 0.087 0.145 0.291] mean 3x3 [-0.019 -0.009 -0.     0.009  0.001  0.008  0.008 -0.001 -0.006] rn min/med/max 0.096 0.385 0.704
5 v tmax [0.    0.697 0.   ] rms 3x3 [0.071 0.107 0.155 0.097 0.082 0.155 0.139 0.14  0.248] mean 3x3 [-0.006 -0.011 -0.013 -0.009  0.004  0.011 -0.009  0.011  0.037] rn min/med/max 0.111 0.391 1.092
6 q tmax [0.    0.908 0.   ] rms 3x3 [0.099 0.147 0.081 0.133 0.29  0.125 0.096 0.154 0.101] mean 3x3 [ 0.009 -0.001 -0.004  0.007  0.024  0.     0.012  0.01  -0.007] rn min/med/max 0.110 0.420 1.053
6 k tmax [0.    0.396 0.   ] rms 3x3 [0.11  0.124 0.117 0.143 0.178 0.116 0.127 0.194 0.131] mean 3x3 [-0.021 -0.015 -0.001 -0.007 -0.016  0.003  0.002 -0.011  0.005] rn min/med/max 0.153 0.391 0.664
6 v tmax [0.    0.691 0.   ] rms 3x3 [0.106 0.161 0.1   0.102 0.168 0.127 0.118 0.212 0.153] mean 3x3 [-0.002 -0.009 -0.009  0.008  0.004  0.007  0.003  0.017  0.011] rn min/med/max 0.109 0.367 1.237
7 q tmax [0.    0.945 0.   ] rms 3x3 [0.079 0.136 0.076 0.122 0.283 0.112 0.081 0.135 0.094] mean 3x3 [ 0.007  0.019 -0.     0.007  0.037  0.009 -0.003  0.018  0.006] rn min/med/max 0.104 0.392 1.041
7 k tmax [0.    0.506 0.   ] rms 3x3 [0.123 0.141 0.174 0.103 0.13  0.186 0.113 0.153 0.198] mean 3x3 [-0.005 -0.     0.008  0.005  0.018  0.033 -0.001  0.021  0.02 ] rn min/med/max 0.145 0.422 0.707
7 v tmax [0.    0.714 0.   ] rms 3x3 [0.092 0.145 0.161 0.093 0.135 0.159 0.106 0.191 0.22 ] mean 3x3 [-0.004  0.    -0.009 -0.006  0.011  0.018 -0.013  0.022  0.026] rn min/med/max 0.190 0.369 1.254
8 q tmax [0.    0.818 0.   ] rms 3x3 [0.085 0.13  0.094 0.111 0.271 0.113 0.095 0.147 0.094] mean 3x3 [ 0.005  0.012  0.007  0.005 -0.041 -0.008 -0.002  0.003  0.003] rn min/med/max 0.142 0.396 0.859
8 k tmax [0.   0.45 0.  ] rms 3x3 [0.129 0.144 0.168 0.106 0.138 0.179 0.099 0.121 0.154] mean 3x3 [-0.001  0.002 -0.001  0.001  0.005  0.003 -0.004 -0.005  0.001] rn min/med/max 0.140 0.405 0.669
8 v tmax [0.    0.712 0.   ] rms 3x3 [0.083 0.168 0.156 0.075 0.132 0.171 0.091 0.153 0.177] mean 3x3 [-0.013 -0.034 -0.03  -0.001 -0.008 -0.009  0.016  0.034  0.037] rn min/med/max 0.128 0.333 1.310
9 q tmax [0.    0.626 0.   ] rms 3x3 [0.09  0.148 0.088 0.106 0.249 0.112 0.113 0.15  0.105] mean 3x3 [ 0.012  0.006  0.007  0.007 -0.012 -0.002 -0.013 -0.003 -0.013] rn min/med/max 0.160 0.389 0.775
9 k tmax [0.    0.395 0.   ] rms 3x3 [0.1   0.106 0.133 0.091 0.13  0.168 0.102 0.158 0.203] mean 3x3 [-0.007  0.012  0.016  0.001  0.013  0.024  0.012  0.021  0.013] rn min/med/max 0.200 0.397 0.637
9 v tmax [0.    0.881 0.   ] rms 3x3 [0.101 0.125 0.134 0.087 0.132 0.158 0.094 0.184 0.214] mean 3x3 [-0.013 -0.02  -0.028  0.003  0.035  0.036  0.007  0.046  0.063] rn min/med/max 0.178 0.351 1.586
10 q tmax [0.    0.833 0.   ] rms 3x3 [0.1   0.136 0.1   0.105 0.259 0.101 0.118 0.158 0.124] mean 3x3 [ 0.011  0.018  0.013  0.004 -0.02   0.008  0.002  0.016  0.02 ] rn min/med/max 0.198 0.404 1.178
10 k tmax [0.    0.434 0.   ] rms 3x3 [0.109 0.155 0.195 0.101 0.141 0.175 0.104 0.134 0.145] mean 3x3 [-0.009 -0.005 -0.005  0.002  0.015  0.031  0.008  0.024  0.046] rn min/med/max 0.186 0.423 0.617
10 v tmax [0.    0.639 0.   ] rms 3x3 [0.103 0.192 0.197 0.098 0.121 0.141 0.093 0.161 0.164] mean 3x3 [-0.002 -0.02  -0.026  0.017  0.001 -0.01   0.006  0.016  0.017] rn min/med/max 0.155 0.363 1.310
11 q tmax [0.    1.006 0.   ] rms 3x3 [0.114 0.171 0.119 0.139 0.25  0.114 0.132 0.183 0.127] mean 3x3 [ 0.012 -0.011  0.     0.009  0.009  0.004 -0.006 -0.01  -0.007] rn min/med/max 0.144 0.406 1.382
11 k tmax [0.    0.397 0.   ] rms 3x3 [0.103 0.106 0.118 0.098 0.153 0.161 0.092 0.147 0.168] mean 3x3 [-0.011 -0.019 -0.025 -0.004  0.    -0.011  0.008  0.021  0.006] rn min/med/max 0.139 0.375 0.710
11 v tmax [0.   0.74 0.  ] rms 3x3 [0.111 0.155 0.158 0.082 0.151 0.15  0.114 0.154 0.178] mean 3x3 [-0.007 -0.027 -0.019 -0.002 -0.042 -0.042  0.016 -0.022 -0.022] rn min/med/max 0.120 0.318 1.424
12 q tmax [0.   1.54 0.  ] rms 3x3 [0.16  0.189 0.145 0.149 0.248 0.131 0.157 0.186 0.159] mean 3x3 [-0.033 -0.009 -0.016 -0.001  0.037 -0.004 -0.008 -0.024 -0.033] rn min/med/max 0.181 0.438 2.410
12 k tmax [0.    0.553 0.   ] rms 3x3 [0.101 0.13  0.135 0.094 0.118 0.143 0.083 0.173 0.189] mean 3x3 [-0.006 -0.006 -0.02  -0.006 -0.009  0.002  0.004 -0.     0.005] rn min/med/max 0.107 0.346 0.919
12 v tmax [0.    0.809 0.   ] rms 3x3 [0.113 0.173 0.148 0.087 0.1   0.135 0.091 0.179 0.19 ] mean 3x3 [ 0.034  0.035  0.015  0.032 -0.016 -0.037  0.019 -0.029 -0.042] rn min/med/max 0.132 0.362 1.510
13 q tmax [0.    1.288 0.   ] rms 3x3 [0.139 0.196 0.126 0.132 0.264 0.133 0.139 0.213 0.157] mean 3x3 [-0.022 -0.011 -0.008 -0.026  0.027 -0.017 -0.025  0.001 -0.014] rn min/med/max 0.174 0.413 1.986
13 k tmax [0.    0.563 0.   ] rms 3x3 [0.09  0.115 0.103 0.095 0.119 0.157 0.083 0.153 0.182] mean 3x3 [-0.018 -0.013  0.007 -0.022 -0.001  0.006 -0.011  0.002  0.005] rn min/med/max 0.145 0.302 0.926
13 v tmax [0.    0.751 0.   ] rms 3x3 [0.082 0.135 0.12  0.093 0.106 0.144 0.078 0.151 0.158] mean 3x3 [ 0.009  0.024  0.016  0.011 -0.013 -0.019 -0.004 -0.029 -0.021] rn min/med/max 0.082 0.326 1.425
14 q tmax [0.    1.163 0.   ] rms 3x3 [0.1   0.128 0.103 0.101 0.266 0.191 0.104 0.196 0.137] mean 3x3 [0.01  0.036 0.04  0.012 0.046 0.039 0.013 0.036 0.014] rn min/med/max 0.124 0.244 1.686
14 k tmax [0.    0.801 0.   ] rms 3x3 [0.078 0.163 0.078 0.083 0.243 0.089 0.085 0.17  0.099] mean 3x3 [-0.007  0.002 -0.008 -0.007  0.009 -0.009 -0.005 -0.017 -0.023] rn min/med/max 0.141 0.344 0.838
14 v tmax [0.    1.292 0.   ] rms 3x3 [0.053 0.177 0.073 0.047 0.294 0.048 0.062 0.206 0.078] mean 3x3 [-0.013 -0.035 -0.012 -0.008  0.028  0.003 -0.003  0.051  0.006] rn min/med/max 0.120 0.395 1.456
15 q tmax [0. 0. 0.] rms 3x3 [0. 0. 0. 0. 0. 0. 0. 0. 0.] mean 3x3 [-0.  0.  0. -0.  0.  0. -0. -0.  0.] rn min/med/max 0.000 0.000 0.000
15 k tmax [0.    0.745 0.   ] rms 3x3 [0.082 0.154 0.094 0.108 0.241 0.118 0.126 0.205 0.1  ] mean 3x3 [ 0.001 -0.007  0.003  0.008  0.038 -0.002  0.001 -0.006 -0.   ] rn min/med/max 0.127 0.370 0.939
15 v tmax [0.    0.834 0.   ] rms 3x3 [0.091 0.206 0.098 0.137 0.232 0.132 0.109 0.255 0.101] mean 3x3 [-0.007  0.031  0.021  0.039 -0.092 -0.017  0.02  -0.017  0.017] rn min/med/max 0.314 0.449 1.172
```

</details>

### Turn 12 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
names = list(W.keys())
print(len(names))
hashes = {}
for n in names:
    x = W[n]
    flat = x.ravel()
    nz = (flat == 0).mean()
    uq = len(np.unique(flat))/flat.size
    mx = np.abs(flat).max()
    nmax = (np.abs(flat) == mx).sum()
    bits = flat.view(np.uint32)
    lowbits = (bits & 0x1FFF) == 0  # fp16-representable-ish
    fl = (lowbits.mean())
    flag = ''
    if x.dtype != np.float32: flag += ' DTYPE '+str(x.dtype)
    if not np.isfinite(flat).all(): flag += ' NONFINITE'
    expected_zero = ('pool.weight' in n) or n=='conv_proj.weight' or 'rel_pos' in n
    if (nz > 0 and not expected_zero) or uq < 0.98 and flat.size < 5000 or nmax > 1 or fl > 0.01: flag += ' <<<'
    if flag or expected_zero:
        print(f'{n:45s} zero {nz:.4f} uniq {uq:.4f} nmax {nmax} lowbits0 {fl:.4f} {flag}')
    h = hash(flat.tobytes()); 
    if h in hashes: print('DUPLICATE', n, hashes[h])
    hashes[h] = n
# near-duplicates: correlation between same-shaped tensors
from collections import defaultdict
by = defaultdict(list)
for n in names: by[W[n].shape].append(n)
for s, ns in by.items():
    if len(ns) < 2 or np.prod(s) < 50: continue
    X = np.array([W[n].ravel() for n in ns], dtype=np.float64)
    if X.shape[1] > 400000:
        idx = np.random.RandomState(0).choice(X.shape[1], 400000, replace=False); X = X[:, idx]
    C = np.corrcoef(X)
    np.fill_diagonal(C, 0)
    C = np.nan_to_num(C)
    i, j = np.unravel_index(np.abs(C).argmax(), C.shape)
    hi = np.argwhere(np.triu(np.abs(C) > 0.3))
    print(s, len(ns), 'max |corr|', C[i,j], ns[i], ns[j], ' n>0.3:', len(hi))
```

<details><summary>Sandbox output of code run 12 (12,019 characters)</summary>

```
397
conv_proj.weight                              zero 0.6667 uniq 0.3333 nmax 1 lowbits0 0.6668  <<<
blocks.0.attn.rel_pos_h                       zero 0.0000 uniq 0.9999 nmax 1 lowbits0 0.0001 
blocks.0.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0002 
blocks.0.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.0.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.0.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.0.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.1.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.1.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.1.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.1.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6674  <<<
blocks.1.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.1.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.2.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0002 
blocks.2.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.2.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.2.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.2.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.2.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6674  <<<
blocks.3.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.3.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.3.attn.rel_pos_t                       zero 0.0000 uniq 0.9993 nmax 1 lowbits0 0.0000 
blocks.3.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.3.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.3.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.4.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.4.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.4.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.4.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.4.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6674  <<<
blocks.4.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.5.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.5.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.5.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0007 
blocks.5.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.5.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.5.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.6.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.6.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.6.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.6.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.6.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.6.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.7.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.7.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.7.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0007 
blocks.7.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.7.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.7.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.8.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.8.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.8.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.8.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.8.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.8.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.9.attn.rel_pos_h                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.9.attn.rel_pos_w                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.9.attn.rel_pos_t                       zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.9.attn.pool_q.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.9.attn.pool_k.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.9.attn.pool_v.pool.weight              zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.10.attn.rel_pos_h                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.10.attn.rel_pos_w                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.10.attn.rel_pos_t                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.10.attn.pool_q.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.10.attn.pool_k.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.10.attn.pool_v.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.11.attn.rel_pos_h                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.11.attn.rel_pos_w                      zero 0.0000 uniq 0.9996 nmax 1 lowbits0 0.0000 
blocks.11.attn.rel_pos_t                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.11.attn.pool_q.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.11.attn.pool_k.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
blocks.11.attn.pool_v.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.12.attn.rel_pos_h                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0008 
blocks.12.attn.rel_pos_w                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.12.attn.rel_pos_t                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.12.attn.pool_q.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.12.attn.pool_k.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.12.attn.pool_v.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.13.attn.rel_pos_h                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.13.attn.rel_pos_w                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.13.attn.rel_pos_t                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0007 
blocks.13.attn.pool_q.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.13.attn.pool_k.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.13.attn.pool_v.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.14.attn.rel_pos_h                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0004 
blocks.14.attn.rel_pos_w                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.14.attn.rel_pos_t                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.14.attn.pool_q.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.14.attn.pool_k.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6674  <<<
blocks.14.attn.pool_v.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.15.attn.rel_pos_h                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.15.attn.rel_pos_w                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.15.attn.rel_pos_t                      zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0000 
blocks.15.attn.pool_q.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.15.attn.pool_q.norm_act.0.bias         zero 0.0000 uniq 1.0000 nmax 1 lowbits0 0.0104  <<<
blocks.15.attn.pool_k.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6667  <<<
blocks.15.attn.pool_v.pool.weight             zero 0.6667 uniq 0.3337 nmax 1 lowbits0 0.6671  <<<
(96,) 106 max |corr| -0.9280161855216714 blocks.5.attn.pool_q.norm_act.0.bias blocks.5.attn.pool_v.norm_act.0.bias  n>0.3: 103
(111, 96) 2 max |corr| 0.25328994981032177 blocks.0.attn.rel_pos_h blocks.0.attn.rel_pos_w  n>0.3: 0
(15, 96) 16 max |corr| 0.1363224888963985 blocks.9.attn.rel_pos_t blocks.11.attn.rel_pos_t  n>0.3: 0
(96, 1, 3, 3, 3) 48 max |corr| -0.19821076167813304 blocks.11.attn.pool_v.pool.weight blocks.12.attn.pool_v.pool.weight  n>0.3: 0
(384,) 68 max |corr| 0.9642413263863516 blocks.13.norm1.bias blocks.14.norm1.bias  n>0.3: 635
(192,) 13 max |corr| 0.9128863139774727 blocks.2.norm2.bias blocks.3.norm1.bias  n>0.3: 45
(55, 96) 4 max |corr| 0.2438909981690791 blocks.2.attn.rel_pos_w blocks.2.attn.rel_pos_h  n>0.3: 0
(576,) 2 max |corr| -0.06260669648336939 blocks.1.attn.qkv.bias blocks.2.attn.qkv.bias  n>0.3: 0
(192, 192) 2 max |corr| -0.008358479018984084 blocks.1.attn.project.0.weight blocks.2.attn.project.0.weight  n>0.3: 0
(768, 192) 2 max |corr| 0.010606073113822405 blocks.1.mlp.0.weight blocks.2.mlp.0.weight  n>0.3: 0
(768,) 15 max |corr| 0.918696988594512 blocks.15.mlp.3.bias blocks.14.mlp.3.bias  n>0.3: 31
(192, 768) 2 max |corr| -0.0018906663834531666 blocks.2.mlp.3.weight blocks.1.mlp.3.weight  n>0.3: 0
(27, 96) 24 max |corr| 0.270229403965074 blocks.14.attn.rel_pos_h blocks.14.attn.rel_pos_w  n>0.3: 0
(1152,) 11 max |corr| -0.07153394646383535 blocks.5.attn.qkv.bias blocks.11.attn.qkv.bias  n>0.3: 0
(384, 384) 11 max |corr| -0.008390285273952648 blocks.8.attn.project.0.weight blocks.13.attn.project.0.weight  n>0.3: 0
(1536, 384) 11 max |corr| 0.040670380457135356 blocks.7.mlp.0.weight blocks.8.mlp.0.weight  n>0.3: 0
(1536,) 11 max |corr| -0.06205681563850116 blocks.5.mlp.0.bias blocks.11.mlp.0.bias  n>0.3: 0
(384, 1536) 11 max |corr| 0.014248592596630397 blocks.12.mlp.3.weight blocks.9.mlp.3.weight  n>0.3: 0
(1152, 384) 10 max |corr| -0.005298005215975086 blocks.8.attn.qkv.weight blocks.12.attn.qkv.weight  n>0.3: 0
(2304,) 2 max |corr| -0.001917153010033693 blocks.15.attn.qkv.bias blocks.14.attn.qkv.bias  n>0.3: 0
(768, 768) 2 max |corr| 0.0013236804115119196 blocks.14.attn.project.0.weight blocks.15.attn.project.0.weight  n>0.3: 0
(3072, 768) 2 max |corr| 0.025291235417108864 blocks.14.mlp.0.weight blocks.15.mlp.0.weight  n>0.3: 0
(3072,) 2 max |corr| 0.0011288927392125625 blocks.14.mlp.0.bias blocks.15.mlp.0.bias  n>0.3: 0
(768, 3072) 2 max |corr| 0.00034960795277604186 blocks.15.mlp.3.weight blocks.14.mlp.3.weight  n>0.3: 0
(13, 96) 2 max |corr| -0.004630448331094923 blocks.15.attn.rel_pos_h blocks.15.attn.rel_pos_w  n>0.3: 0
```

</details>

### Turn 13 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
labels = ['gq','gk','gv','pq','pk','pv','Rh','Rw','Rt','Wq','Wk','Wv','Pc','bq','bv','bk','Bq','Bk','Bv']
allC = []
for i in range(16):
    p = f'blocks.{i}.attn.'; H = heads[i]
    qkv = W[p+'qkv.weight'].reshape(3, H, 96, -1); qb = W[p+'qkv.bias'].reshape(3, H, 96)
    proj = W[p+'project.0.weight'].reshape(-1, H, 96)
    f = [np.abs(W[p+'pool_q.norm_act.0.weight']), np.abs(W[p+'pool_k.norm_act.0.weight']), np.abs(W[p+'pool_v.norm_act.0.weight']),
         np.linalg.norm(W[p+'pool_q.pool.weight'].reshape(96,-1),axis=1), np.linalg.norm(W[p+'pool_k.pool.weight'].reshape(96,-1),axis=1), np.linalg.norm(W[p+'pool_v.pool.weight'].reshape(96,-1),axis=1),
         np.linalg.norm(W[p+'rel_pos_h'],axis=0), np.linalg.norm(W[p+'rel_pos_w'],axis=0), np.linalg.norm(W[p+'rel_pos_t'],axis=0),
         np.sqrt((qkv[0]**2).sum(axis=(0,2))), np.sqrt((qkv[1]**2).sum(axis=(0,2))), np.sqrt((qkv[2]**2).sum(axis=(0,2))),
         np.sqrt((proj**2).sum(axis=(0,1))),
         np.abs(W[p+'pool_q.norm_act.0.bias']), np.abs(W[p+'pool_v.norm_act.0.bias']), np.abs(W[p+'pool_k.norm_act.0.bias']),
         np.sqrt((qb[0]**2).sum(0)), np.sqrt((qb[1]**2).sum(0)), np.sqrt((qb[2]**2).sum(0))]
    C = np.corrcoef(np.array(f)); allC.append(C)
allC = np.array(allC)
pairs = [(0,1),(0,6),(0,7),(0,8),(6,7),(6,8),(7,8),(0,3),(1,4),(2,5),(0,9),(1,10),(2,11),(2,12),(0,12),(0,13),(2,14),(13,14),(1,15),(9,16),(10,17),(11,18),(1,6),(1,7),(1,8),(3,6),(4,6),(0,2),(9,10),(3,9),(4,10),(5,11)]
print('blk  ' + ' '.join(f'{labels[a]}-{labels[b]:>2}'.rjust(6) for a,b in pairs))
for i in range(16):
    print(f'{i:3d}  ' + ' '.join(f'{allC[i,a,b]:6.2f}' for a,b in pairs))
```

<details><summary>Sandbox output of code run 13 (3,893 characters)</summary>

```
blk   gq-gk  gq-Rh  gq-Rw  gq-Rt  Rh-Rw  Rh-Rt  Rw-Rt  gq-pq  gk-pk  gv-pv  gq-Wq  gk-Wk  gv-Wv  gv-Pc  gq-Pc  gq-bq  gv-bv  bq-bv  gk-bk  Wq-Bq  Wk-Bk  Wv-Bv  gk-Rh  gk-Rw  gk-Rt  pq-Rh  pk-Rh  gq-gv  Wq-Wk  pq-Wq  pk-Wk  pv-Wv
  0   -0.28  -0.60  -0.61  -0.45   0.90   0.64   0.60  -0.71   0.23  -0.41  -0.28  -0.17  -0.55  -0.09   0.01  -0.38  -0.05   0.37   0.40  -0.23  -0.15   0.11   0.44   0.38   0.59   0.61   0.26   0.20   0.15   0.43   0.31   0.51
  1    0.30  -0.08  -0.01  -0.39   0.47   0.18   0.23  -0.12  -0.24  -0.29  -0.11  -0.04  -0.55  -0.00   0.22  -0.32   0.01   0.89  -0.42  -0.05  -0.02   0.33   0.20   0.15  -0.16   0.13   0.33   0.22   0.02   0.00   0.42   0.13
  2   -0.58  -0.48  -0.33  -0.50   0.37   0.29   0.31  -0.11  -0.36  -0.59  -0.02   0.22   0.02  -0.10   0.21  -0.39   0.25   0.80   0.29  -0.04   0.34   0.07   0.29   0.25   0.68   0.14   0.05  -0.67   0.14   0.11  -0.11   0.36
  3    0.15  -0.36  -0.06  -0.16   0.46   0.02   0.11  -0.04  -0.14  -0.65  -0.42  -0.18  -0.61  -0.35  -0.10   0.01   0.10   0.72   0.07   0.32  -0.01   0.54  -0.07  -0.18  -0.13   0.21  -0.16  -0.60  -0.10  -0.05   0.43   0.36
  4   -0.35  -0.32  -0.18  -0.29   0.05   0.19   0.02  -0.14  -0.20  -0.61  -0.19   0.38  -0.53  -0.38   0.57  -0.36   0.18   0.91   0.39  -0.35   0.29   0.16  -0.05  -0.13   0.07   0.02   0.09  -0.52   0.38   0.09  -0.07   0.44
  5   -0.39  -0.32  -0.22  -0.15   0.19   0.10   0.01  -0.05   0.03  -0.68  -0.16   0.37  -0.37  -0.20   0.52  -0.33   0.29   0.90   0.43  -0.11   0.19   0.11   0.00  -0.01  -0.25  -0.04   0.00  -0.32   0.46   0.40   0.40   0.26
  6   -0.36  -0.41  -0.29  -0.25   0.24   0.04   0.11  -0.18   0.12  -0.66  -0.07   0.14  -0.46  -0.21   0.48  -0.26   0.27   0.91   0.33  -0.09   0.07   0.42   0.11   0.06   0.21   0.09   0.22  -0.41   0.14   0.11   0.38   0.15
  7   -0.64  -0.33  -0.34  -0.29   0.38   0.00  -0.06  -0.12  -0.10  -0.68   0.09   0.10  -0.33  -0.34   0.37  -0.16   0.30   0.79   0.28  -0.13   0.27   0.05   0.14   0.17   0.22   0.02  -0.03  -0.47   0.11   0.40   0.46   0.10
  8   -0.39  -0.26  -0.13  -0.25   0.01   0.10  -0.00  -0.17  -0.10  -0.56   0.21   0.12  -0.48   0.11   0.41  -0.33   0.13   0.81   0.40  -0.00   0.43   0.04   0.30   0.13   0.04  -0.08   0.02  -0.15  -0.14   0.36   0.25   0.34
  9   -0.35  -0.22  -0.16  -0.25  -0.02  -0.07   0.06  -0.39   0.01  -0.68  -0.01   0.45  -0.23   0.17   0.27  -0.19  -0.18   0.42   0.33  -0.14   0.49   0.21   0.20   0.01  -0.17   0.05   0.06  -0.14  -0.27   0.04   0.27   0.41
 10   -0.50  -0.20  -0.19  -0.31   0.33  -0.01   0.08  -0.42   0.16  -0.63   0.08   0.32  -0.11   0.20   0.35  -0.09  -0.15   0.61   0.25  -0.01   0.11   0.20   0.23   0.22   0.11   0.10   0.20  -0.04  -0.19   0.09   0.28   0.49
 11   -0.50  -0.18  -0.05  -0.27   0.20   0.11   0.17  -0.45   0.20  -0.53   0.16   0.41  -0.51   0.17   0.28  -0.30   0.08   0.79   0.17   0.31   0.27   0.65  -0.30  -0.07  -0.04  -0.02   0.15  -0.12  -0.05   0.12   0.38   0.58
 12   -0.39  -0.21  -0.04  -0.03   0.63   0.17   0.40  -0.28  -0.09  -0.62   0.05  -0.00  -0.17   0.25   0.48  -0.04  -0.35   0.16  -0.01  -0.10   0.26   0.47  -0.11  -0.21  -0.14   0.06  -0.07   0.06  -0.25   0.32   0.43   0.44
 13   -0.10  -0.06  -0.20  -0.13   0.26   0.23   0.31  -0.51  -0.23  -0.66  -0.38  -0.23  -0.39   0.13   0.47  -0.04  -0.29   0.64  -0.05   0.15   0.38   0.48  -0.07  -0.12  -0.13   0.03  -0.01   0.03   0.01   0.28   0.42   0.37
 14   -0.46   0.11   0.12  -0.01   0.55   0.56   0.50  -0.65  -0.08  -0.55  -0.08  -0.16  -0.88   0.12   0.57  -0.38   0.03   0.83   0.01   0.47   0.25   0.52  -0.21  -0.26  -0.26  -0.18   0.07   0.09   0.01  -0.38   0.65   0.43
 15    0.51  -0.07  -0.08   0.06   0.06   0.00  -0.07  -0.00  -0.25  -0.77  -0.34  -0.64  -0.74   0.40   0.12  -0.65   0.42  -0.05  -0.10   0.36   0.48   0.51  -0.04  -0.09  -0.11   0.03  -0.02   0.11   0.49  -0.03   0.30   0.76
```

</details>

### Turn 14 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for i in range(16):
    p = f'blocks.{i}.attn.'
    bq = W[p+'pool_q.norm_act.0.bias']; bv = W[p+'pool_v.norm_act.0.bias']; bk = W[p+'pool_k.norm_act.0.bias']
    gq = W[p+'pool_q.norm_act.0.weight']; gv = W[p+'pool_v.norm_act.0.weight']; gk = W[p+'pool_k.norm_act.0.weight']
    s = bq + bv
    print(f'{i:2d} corr(bq,bv) {np.corrcoef(bq,bv)[0,1]:6.3f}  std bq {bq.std():.3f} bv {bv.std():.3f} sum {s.std():.3f} diff {(bq-bv).std():.3f} | mean bq {bq.mean():.3f} bv {bv.mean():.3f} | corr(gq,gv) {np.corrcoef(gq,gv)[0,1]:.3f} corr(gq,gk) {np.corrcoef(gq,gk)[0,1]:.3f} corr(bq,bk) {np.corrcoef(bq,bk)[0,1]:.3f} corr(bv,bk) {np.corrcoef(bv,bk)[0,1]:.3f}')
for i in [11,12,13]:
    p = f'blocks.{i}.attn.'
    bq = W[p+'pool_q.norm_act.0.bias']; bv = W[p+'pool_v.norm_act.0.bias']
    o = np.argsort(-np.abs(bv))[:12]
    print(i, 'top |bv| idx', o); print('   bv', bv[o]); print('   bq', bq[o])
    o = np.argsort(-np.abs(bq))[:12]
    print(i, 'top |bq| idx', o); print('   bq', bq[o]); print('   bv', bv[o])
```

<details><summary>Sandbox output of code run 14 (4,121 characters)</summary>

```
 0 corr(bq,bv) -0.104  std bq 0.274 bv 0.213 sum 0.329 diff 0.365 | mean bq -0.032 bv 0.022 | corr(gq,gv) 0.192 corr(gq,gk) -0.258 corr(bq,bk) 0.550 corr(bv,bk) -0.114
 1 corr(bq,bv) -0.859  std bq 0.194 bv 0.160 sum 0.100 diff 0.342 | mean bq -0.021 bv 0.031 | corr(gq,gv) 0.235 corr(gq,gk) 0.311 corr(bq,bk) 0.830 corr(bv,bk) -0.830
 2 corr(bq,bv) -0.818  std bq 0.202 bv 0.157 sum 0.116 diff 0.342 | mean bq 0.045 bv -0.010 | corr(gq,gv) -0.664 corr(gq,gk) -0.578 corr(bq,bk) -0.181 corr(bv,bk) 0.214
 3 corr(bq,bv) -0.486  std bq 0.158 bv 0.150 sum 0.156 diff 0.266 | mean bq -0.003 bv 0.028 | corr(gq,gv) -0.595 corr(gq,gk) 0.154 corr(bq,bk) 0.642 corr(bv,bk) -0.686
 4 corr(bq,bv) -0.894  std bq 0.168 bv 0.143 sum 0.076 diff 0.303 | mean bq -0.034 bv 0.028 | corr(gq,gv) -0.523 corr(gq,gk) -0.347 corr(bq,bk) 0.835 corr(bv,bk) -0.781
 5 corr(bq,bv) -0.928  std bq 0.160 bv 0.140 sum 0.060 diff 0.295 | mean bq 0.002 bv -0.033 | corr(gq,gv) -0.311 corr(gq,gk) -0.393 corr(bq,bk) 0.810 corr(bv,bk) -0.795
 6 corr(bq,bv) -0.888  std bq 0.100 bv 0.110 sum 0.050 diff 0.203 | mean bq -0.008 bv -0.004 | corr(gq,gv) -0.407 corr(gq,gk) -0.358 corr(bq,bk) 0.781 corr(bv,bk) -0.725
 7 corr(bq,bv) -0.594  std bq 0.124 bv 0.101 sum 0.104 diff 0.201 | mean bq 0.038 bv -0.010 | corr(gq,gv) -0.475 corr(gq,gk) -0.643 corr(bq,bk) -0.559 corr(bv,bk) 0.241
 8 corr(bq,bv) -0.816  std bq 0.119 bv 0.103 sum 0.069 diff 0.212 | mean bq 0.030 bv -0.005 | corr(gq,gv) -0.150 corr(gq,gk) -0.385 corr(bq,bk) 0.239 corr(bv,bk) -0.323
 9 corr(bq,bv) -0.728  std bq 0.094 bv 0.112 sum 0.078 diff 0.192 | mean bq 0.036 bv 0.042 | corr(gq,gv) -0.142 corr(gq,gk) -0.345 corr(bq,bk) 0.669 corr(bv,bk) -0.534
10 corr(bq,bv) -0.584  std bq 0.099 bv 0.119 sum 0.101 diff 0.194 | mean bq 0.023 bv -0.055 | corr(gq,gv) -0.038 corr(gq,gk) -0.499 corr(bq,bk) 0.511 corr(bv,bk) -0.058
11 corr(bq,bv) -0.867  std bq 0.102 bv 0.084 sum 0.051 diff 0.179 | mean bq -0.003 bv 0.037 | corr(gq,gv) -0.128 corr(gq,gk) -0.498 corr(bq,bk) 0.168 corr(bv,bk) -0.199
12 corr(bq,bv) -0.035  std bq 0.057 bv 0.139 sum 0.149 diff 0.152 | mean bq -0.020 bv 0.134 | corr(gq,gv) 0.062 corr(gq,gk) -0.394 corr(bq,bk) 0.030 corr(bv,bk) 0.087
13 corr(bq,bv)  0.316  std bq 0.084 bv 0.120 sum 0.167 diff 0.123 | mean bq -0.029 bv 0.133 | corr(gq,gv) 0.030 corr(gq,gk) -0.098 corr(bq,bk) -0.556 corr(bv,bk) 0.005
14 corr(bq,bv) -0.845  std bq 0.156 bv 0.070 sum 0.103 diff 0.218 | mean bq -0.014 bv 0.000 | corr(gq,gv) 0.084 corr(gq,gk) -0.466 corr(bq,bk) -0.344 corr(bv,bk) 0.312
15 corr(bq,bv)  0.044  std bq 0.377 bv 0.029 sum 0.379 diff 0.377 | mean bq 0.007 bv -0.049 | corr(gq,gv) 0.110 corr(gq,gk) 0.507 corr(bq,bk) 0.130 corr(bv,bk) 0.025
11 top |bv| idx [77 57 94 34 11 36  9 88 51 26 27 37]
   bv [-0.39   0.354  0.268 -0.223  0.205  0.131  0.128  0.122  0.12  -0.12   0.11   0.108]
   bq [ 0.515 -0.347 -0.425  0.219 -0.086  0.026 -0.12  -0.007 -0.116  0.184 -0.132 -0.131]
11 top |bq| idx [77 94 57 72 34 50 26 27 37 46  9 51]
   bq [ 0.515 -0.425 -0.347  0.256  0.219  0.203  0.184 -0.132 -0.131  0.123 -0.12  -0.116]
   bv [-0.39   0.268  0.354 -0.094 -0.223 -0.065 -0.12   0.11   0.108  0.069  0.128  0.12 ]
12 top |bv| idx [52 57 91 72 40 93 46 51 44 63 58 65]
   bv [-1.152  0.252  0.247  0.244  0.224  0.222  0.22   0.218  0.215  0.211  0.201  0.197]
   bq [-0.12  -0.079 -0.102 -0.102 -0.059 -0.054 -0.025 -0.109 -0.045 -0.055 -0.073 -0.061]
12 top |bq| idx [ 6 18 36 50 52 86 51 72 91 76 13 69]
   bq [ 0.191  0.172 -0.122  0.122 -0.12   0.115 -0.109 -0.102 -0.102 -0.095 -0.09  -0.086]
   bv [-0.007  0.071  0.175  0.061 -1.152  0.104  0.218  0.244  0.247  0.154  0.138  0.17 ]
13 top |bv| idx [70 52 12 21 68 67 82 73 49 14 36 27]
   bv [-0.936  0.267  0.259  0.22   0.22   0.218  0.214  0.213  0.212  0.209  0.207  0.202]
   bq [-0.479 -0.156 -0.207 -0.059 -0.079 -0.054 -0.033 -0.056 -0.086 -0.175 -0.168 -0.011]
13 top |bq| idx [70 62 12 16 14 36 91 52 81 89 94 13]
   bq [-0.479 -0.212 -0.207 -0.175 -0.175 -0.168 -0.168 -0.156 -0.155  0.153  0.133 -0.126]
   bv [-0.936  0.059  0.259  0.176  0.209  0.207  0.178  0.267  0.181  0.043  0.053  0.189]
```

</details>

### Turn 15 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cosm(R, S=None):
    S = R if S is None else S
    a = R/np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12); b = S/np.maximum(np.linalg.norm(S,axis=1,keepdims=True),1e-12)
    return a@b.T
# 1. h-w cross: diagonal vs anti-diagonal
for i in range(15):
    Rh = W[f'blocks.{i}.attn.rel_pos_h']; Rw = W[f'blocks.{i}.attn.rel_pos_w']; Rt = W[f'blocks.{i}.attn.rel_pos_t']
    used = np.linalg.norm(Rh,axis=1) > 1e-2
    L = used.sum()
    C = cosm(Rh[:L], Rw[:L])
    d = np.diag(C).mean(); ad = np.diag(C[:, ::-1]).mean()
    d1 = np.diag(C,1).mean(); dm1 = np.diag(C,-1).mean()
    print(f'{i:2d} L={L} hw diag cos mean {d:.3f} anti {ad:.3f} offdiag+1 {d1:.3f} -1 {dm1:.3f}')
# 2. Gram of t tables: compare block vs others, flipped or not
G = {}
for i in range(15):
    Rt = W[f'blocks.{i}.attn.rel_pos_t']
    G[i] = cosm(Rt)
iu = np.triu_indices(15, 1)
print('t-table gram similarity: corr with mean of others (unflipped / flipped)')
for i in range(15):
    others = np.mean([G[j] for j in range(15) if j != i], axis=0)
    a = np.corrcoef(G[i][iu], others[iu])[0,1]; b = np.corrcoef(G[i][::-1, ::-1][iu], others[iu])[0,1]
    # antisymmetric part only
    A = lambda M: (M - M[::-1, ::-1])/2
    c = np.corrcoef(A(G[i])[iu], A(others)[iu])[0,1]
    print(f'{i:2d} unflipped {a:.3f} flipped {b:.3f}  antisym-part corr {c:.3f}')
# 3. Gram for h and w in stage 3 (blocks 4-13), L=26
Gh = {i: cosm(W[f'blocks.{i}.attn.rel_pos_h'][:26]) for i in range(4,14)}
Gw = {i: cosm(W[f'blocks.{i}.attn.rel_pos_w'][:26]) for i in range(4,14)}
iu = np.triu_indices(26, 1)
A = lambda M: (M - M[::-1, ::-1])/2
for i in range(4,14):
    oh = np.mean([Gh[j] for j in range(4,14) if j != i], axis=0); ow = np.mean([Gw[j] for j in range(4,14) if j != i], axis=0)
    print(f'{i:2d} h: vs h-others {np.corrcoef(Gh[i][iu], oh[iu])[0,1]:.3f} vs w-others {np.corrcoef(Gh[i][iu], ow[iu])[0,1]:.3f} antisym {np.corrcoef(A(Gh[i])[iu], A(oh)[iu])[0,1]:.3f} | w: vs w-others {np.corrcoef(Gw[i][iu], ow[iu])[0,1]:.3f} vs h-others {np.corrcoef(Gw[i][iu], oh[iu])[0,1]:.3f} antisym {np.corrcoef(A(Gw[i])[iu], A(ow)[iu])[0,1]:.3f}')
```

<details><summary>Sandbox output of code run 15 (3,076 characters)</summary>

```
 0 L=104 hw diag cos mean 0.188 anti 0.119 offdiag+1 -0.068 -1 -0.063
 1 L=54 hw diag cos mean 0.166 anti 0.176 offdiag+1 0.136 -1 0.142
 2 L=52 hw diag cos mean 0.234 anti 0.084 offdiag+1 0.071 -1 0.069
 3 L=27 hw diag cos mean 0.262 anti 0.192 offdiag+1 0.207 -1 0.220
 4 L=26 hw diag cos mean 0.062 anti 0.061 offdiag+1 0.017 -1 0.035
 5 L=26 hw diag cos mean 0.108 anti 0.039 offdiag+1 0.056 -1 0.122
 6 L=26 hw diag cos mean 0.185 anti 0.190 offdiag+1 0.172 -1 0.193
 7 L=26 hw diag cos mean -0.019 anti -0.001 offdiag+1 -0.001 -1 -0.039
 8 L=26 hw diag cos mean 0.199 anti 0.175 offdiag+1 0.156 -1 0.176
 9 L=26 hw diag cos mean 0.054 anti 0.061 offdiag+1 0.019 -1 0.032
10 L=26 hw diag cos mean 0.200 anti 0.166 offdiag+1 0.128 -1 0.188
11 L=26 hw diag cos mean 0.056 anti 0.055 offdiag+1 0.042 -1 0.019
12 L=26 hw diag cos mean 0.245 anti 0.200 offdiag+1 0.197 -1 0.253
13 L=26 hw diag cos mean 0.205 anti 0.116 offdiag+1 0.050 -1 0.130
14 L=26 hw diag cos mean 0.253 anti 0.215 offdiag+1 0.192 -1 0.182
t-table gram similarity: corr with mean of others (unflipped / flipped)
 0 unflipped 0.453 flipped 0.453  antisym-part corr 0.011
 1 unflipped 0.797 flipped 0.792  antisym-part corr 0.173
 2 unflipped 0.836 flipped 0.836  antisym-part corr 0.011
 3 unflipped 0.948 flipped 0.946  antisym-part corr 0.065
 4 unflipped 0.873 flipped 0.871  antisym-part corr 0.102
 5 unflipped 0.897 flipped 0.898  antisym-part corr -0.055
 6 unflipped 0.868 flipped 0.865  antisym-part corr 0.081
 7 unflipped 0.911 flipped 0.908  antisym-part corr 0.282
 8 unflipped 0.941 flipped 0.927  antisym-part corr 0.449
 9 unflipped 0.802 flipped 0.805  antisym-part corr -0.124
10 unflipped 0.872 flipped 0.883  antisym-part corr -0.235
11 unflipped 0.772 flipped 0.769  antisym-part corr 0.047
12 unflipped 0.665 flipped 0.667  antisym-part corr -0.021
13 unflipped 0.779 flipped 0.782  antisym-part corr -0.069
14 unflipped 0.757 flipped 0.742  antisym-part corr 0.284
 4 h: vs h-others 0.883 vs w-others 0.841 antisym 0.084 | w: vs w-others 0.866 vs h-others 0.892 antisym 0.151
 5 h: vs h-others 0.951 vs w-others 0.921 antisym 0.228 | w: vs w-others 0.851 vs h-others 0.873 antisym -0.324
 6 h: vs h-others 0.944 vs w-others 0.938 antisym 0.129 | w: vs w-others 0.863 vs h-others 0.885 antisym -0.129
 7 h: vs h-others 0.880 vs w-others 0.889 antisym -0.442 | w: vs w-others 0.968 vs h-others 0.957 antisym 0.128
 8 h: vs h-others 0.913 vs w-others 0.918 antisym -0.071 | w: vs w-others 0.944 vs h-others 0.915 antisym 0.284
 9 h: vs h-others 0.943 vs w-others 0.928 antisym 0.141 | w: vs w-others 0.861 vs h-others 0.860 antisym 0.022
10 h: vs h-others 0.853 vs w-others 0.852 antisym -0.362 | w: vs w-others 0.941 vs h-others 0.930 antisym -0.036
11 h: vs h-others 0.816 vs w-others 0.792 antisym 0.111 | w: vs w-others 0.861 vs h-others 0.822 antisym 0.219
12 h: vs h-others 0.765 vs w-others 0.763 antisym 0.176 | w: vs w-others 0.819 vs h-others 0.768 antisym 0.188
13 h: vs h-others 0.640 vs w-others 0.649 antisym -0.181 | w: vs w-others 0.812 vs h-others 0.762 antisym 0.137
```

</details>

### Turn 16 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
for i in range(16):
    p = f'blocks.{i}.attn.'; H = heads[i]
    qkv = W[p+'qkv.weight'].reshape(3, H, 96, -1).astype(np.float64)
    proj = W[p+'project.0.weight'].reshape(-1, H, 96).astype(np.float64)
    gq = W[p+'pool_q.norm_act.0.weight']; gk = W[p+'pool_k.norm_act.0.weight']; gv = W[p+'pool_v.norm_act.0.weight']
    print('=== block', i)
    # q-k diag affinity: sum_d gq gk (wq[h,d].wk[h',d]) normalized
    for (a, b, ga, gb, nm) in [(0,1,gq,gk,'q-k'), (0,2,gq,gv,'q-v'), (1,2,gk,gv,'k-v')]:
        M = np.zeros((H,H)); Z = np.zeros((H,H))
        for h in range(H):
            for h2 in range(H):
                A = qkv[a,h]; B = qkv[b,h2]
                dots = (A*B).sum(1)/np.linalg.norm(A,axis=1)/np.linalg.norm(B,axis=1)  # per-dim cos
                wgt = np.abs(ga*gb)
                M[h,h2] = (dots*np.sign(ga*gb)*wgt).sum()/wgt.sum()
                Z[h,h2] = np.sqrt((dots**2).mean())
        print(f' {nm} weighted per-dim cos (rows: first head, cols: second head); rms cos')
        for h in range(H): print('   ', M[h], '   ', Z[h])
    # OV: top singular value of proj[:,h,:] diag(g) W[part][h']
    for part, g, nm in [(2, gv, 'proj-v'), (0, gq, 'proj-q'), (1, gk, 'proj-k')]:
        S = np.zeros((H,H))
        for h in range(H):
            for h2 in range(H):
                OV = (proj[:,h,:]*g[None,:]) @ qkv[part,h2]
                s = np.linalg.svd(OV, compute_uv=False)
                S[h,h2] = s[0]/np.sqrt((s**2).mean())
        print(f' {nm} top-sv/rms-sv (rows: proj head, cols: {nm[-1]} head)')
        for h in range(H): print('   ', S[h])
```

<details><summary>Sandbox output of code run 16 (20,033 characters)</summary>

```
=== block 0
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [0.12]     [0.4]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [0.03]     [0.44]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [0.06]     [0.38]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [3.21]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [3.61]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [4.52]
=== block 1
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [0.03 0.02]     [0.3  0.14]
    [-0.02  0.03]     [0.15 0.43]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.04 -0.  ]     [0.36 0.15]
    [ 0.02 -0.09]     [0.16 0.5 ]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.  ]     [0.26 0.17]
    [0.02 0.04]     [0.15 0.41]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [5.92 3.77]
    [4.69 3.39]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [4.77 4.05]
    [4.13 3.4 ]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [4.04 3.62]
    [4.68 4.27]
=== block 2
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [0.02 0.  ]     [0.24 0.11]
    [-0.02  0.03]     [0.1  0.26]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.05 -0.01]     [0.35 0.1 ]
    [-0.   -0.04]     [0.09 0.32]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.06  0.  ]     [0.26 0.11]
    [-0.01  0.04]     [0.12 0.23]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [11.15  6.46]
    [6.81 5.46]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [4.77 4.46]
    [4.51 4.84]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [8.21 6.08]
    [5.84 5.19]
=== block 3
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.03 -0.01  0.01 -0.02]     [0.38 0.12 0.12 0.12]
    [-0.02  0.05 -0.01 -0.02]     [0.12 0.28 0.14 0.13]
    [ 0.01 -0.03  0.01 -0.  ]     [0.11 0.12 0.3  0.13]
    [ 0.03  0.02 -0.03  0.04]     [0.12 0.14 0.14 0.28]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.09  0.01 -0.02  0.01]     [0.36 0.13 0.13 0.13]
    [ 0.02 -0.06 -0.05 -0.01]     [0.13 0.32 0.14 0.14]
    [-0.   -0.03 -0.08  0.02]     [0.13 0.13 0.37 0.16]
    [-0.01 -0.02  0.02 -0.06]     [0.12 0.14 0.14 0.33]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.03  0.03  0.   -0.01]     [0.29 0.13 0.1  0.1 ]
    [ 0.03 -0.01  0.   -0.01]     [0.12 0.27 0.1  0.13]
    [-0.   -0.01 -0.01 -0.01]     [0.11 0.12 0.29 0.12]
    [ 0.02 -0.01 -0.01  0.03]     [0.11 0.14 0.12 0.28]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [3.45 3.59 3.65 4.15]
    [3.39 3.75 3.77 3.85]
    [3.47 3.46 3.91 3.86]
    [3.55 3.69 4.02 4.39]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [4.08 5.09 4.5  4.5 ]
    [4.1  4.19 4.46 4.54]
    [4.3  4.53 4.78 4.76]
    [3.98 4.69 4.8  4.98]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [4.25 4.46 3.99 3.98]
    [4.11 4.09 3.84 4.22]
    [4.11 4.21 3.87 4.27]
    [4.23 4.08 4.12 4.26]
=== block 4
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01  0.   -0.01 -0.  ]     [0.45 0.09 0.11 0.08]
    [0.01 0.01 0.01 0.  ]     [0.08 0.24 0.08 0.1 ]
    [-0.01  0.01  0.02 -0.  ]     [0.1  0.08 0.32 0.09]
    [0.02 0.   0.01 0.04]     [0.09 0.09 0.1  0.25]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.   -0.02  0.01]     [0.33 0.1  0.11 0.08]
    [-0.01 -0.01 -0.01 -0.  ]     [0.07 0.26 0.08 0.08]
    [-0.   -0.01 -0.02 -0.01]     [0.11 0.08 0.24 0.08]
    [ 0.    0.    0.01 -0.  ]     [0.09 0.09 0.09 0.24]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.03 -0.   -0.01 -0.  ]     [0.28 0.09 0.1  0.09]
    [-0.02  0.03  0.    0.01]     [0.09 0.18 0.07 0.1 ]
    [0.01 0.01 0.01 0.01]     [0.1  0.07 0.22 0.09]
    [-0.    0.   -0.    0.04]     [0.07 0.08 0.07 0.21]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [6.37 5.06 5.42 5.37]
    [4.54 4.97 5.37 4.99]
    [5.09 5.03 6.12 4.74]
    [4.76 4.76 5.11 4.64]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [5.21 4.72 5.41 5.09]
    [4.97 5.17 5.46 5.07]
    [5.44 4.93 5.76 5.4 ]
    [5.15 5.08 5.46 5.04]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [6.84 5.85 6.39 5.31]
    [6.29 5.69 6.11 5.55]
    [6.6  6.18 5.84 5.61]
    [7.16 6.21 6.78 5.06]
=== block 5
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.03  0.    0.01 -0.01]     [0.23 0.09 0.07 0.08]
    [ 0.01  0.05  0.   -0.01]     [0.09 0.38 0.09 0.08]
    [ 0.    0.01  0.04 -0.01]     [0.07 0.1  0.26 0.07]
    [ 0.02  0.   -0.01  0.01]     [0.09 0.09 0.07 0.17]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.   -0.01 -0.    0.01]     [0.24 0.08 0.08 0.08]
    [-0.   -0.02  0.   -0.  ]     [0.08 0.29 0.08 0.08]
    [-0.01  0.01  0.    0.02]     [0.07 0.09 0.25 0.08]
    [ 0.01 -0.01  0.   -0.01]     [0.07 0.08 0.08 0.15]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.    0.01 -0.01  0.01]     [0.13 0.07 0.07 0.07]
    [-0.    0.02  0.    0.01]     [0.08 0.21 0.09 0.09]
    [-0.    0.01  0.01 -0.  ]     [0.07 0.07 0.17 0.07]
    [-0.   -0.01 -0.    0.01]     [0.07 0.07 0.07 0.11]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.74 4.75 4.52 4.63]
    [5.5  6.16 5.31 5.31]
    [4.49 4.57 5.   4.63]
    [4.83 4.4  4.63 4.73]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [4.7  4.85 4.79 5.05]
    [4.73 4.93 4.95 5.25]
    [4.79 4.92 4.88 5.52]
    [4.85 5.16 5.29 5.78]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [6.6  5.61 6.2  5.84]
    [5.74 5.88 5.87 5.56]
    [6.04 5.77 5.95 5.89]
    [6.31 5.74 5.73 5.66]
=== block 6
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [0.01 0.01 0.01 0.01]     [0.18 0.06 0.07 0.08]
    [-0.    0.04 -0.01 -0.01]     [0.07 0.27 0.09 0.08]
    [-0.   -0.01  0.01  0.01]     [0.08 0.09 0.2  0.08]
    [ 0.01 -0.    0.   -0.02]     [0.09 0.06 0.07 0.24]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.    0.02 -0.02  0.  ]     [0.18 0.09 0.07 0.08]
    [-0.    0.   -0.01 -0.01]     [0.08 0.27 0.09 0.06]
    [-0.    0.   -0.01 -0.  ]     [0.07 0.08 0.19 0.06]
    [ 0.   -0.01 -0.01 -0.01]     [0.07 0.06 0.07 0.17]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.   -0.01 -0.01]     [0.1  0.06 0.08 0.08]
    [-0.01 -0.01  0.   -0.01]     [0.07 0.16 0.08 0.07]
    [-0.01  0.   -0.02 -0.01]     [0.07 0.07 0.14 0.07]
    [ 0.    0.01 -0.   -0.01]     [0.07 0.06 0.06 0.14]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [5.56 5.05 4.67 4.91]
    [4.88 6.03 4.89 4.91]
    [4.8  4.82 4.46 5.15]
    [5.2  5.46 4.96 6.03]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [5.93 5.43 5.41 5.32]
    [5.5  5.89 5.49 5.38]
    [5.55 5.59 5.6  5.32]
    [5.56 5.83 5.96 5.4 ]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [6.53 5.78 5.74 5.62]
    [6.13 5.88 5.58 5.73]
    [6.18 5.7  5.4  5.51]
    [6.03 6.4  5.66 5.88]
=== block 7
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.    0.   -0.  ]     [0.17 0.1  0.09 0.07]
    [-0.01  0.   -0.01 -0.02]     [0.09 0.14 0.07 0.1 ]
    [-0.   -0.01 -0.02  0.01]     [0.09 0.09 0.11 0.08]
    [-0.01 -0.01 -0.01  0.01]     [0.08 0.11 0.07 0.24]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.   -0.    0.01]     [0.21 0.07 0.07 0.07]
    [ 0.02  0.01  0.01 -0.01]     [0.06 0.18 0.08 0.09]
    [-0.    0.    0.02  0.01]     [0.07 0.07 0.21 0.07]
    [ 0.01  0.   -0.    0.02]     [0.06 0.08 0.07 0.21]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.01  0.01 -0.01 -0.  ]     [0.15 0.07 0.08 0.07]
    [ 0.01  0.01  0.01 -0.01]     [0.07 0.11 0.08 0.1 ]
    [ 0.01  0.   -0.    0.  ]     [0.07 0.07 0.11 0.07]
    [ 0.   -0.02  0.   -0.01]     [0.07 0.07 0.08 0.16]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.95 4.62 4.6  4.63]
    [4.71 4.27 4.54 4.48]
    [4.73 4.71 4.86 4.65]
    [4.61 4.68 4.72 4.36]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [5.66 5.88 5.85 5.86]
    [5.59 5.69 5.62 5.82]
    [5.8  5.66 5.98 5.83]
    [5.69 5.58 5.78 5.9 ]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [5.89 5.79 5.75 5.35]
    [5.55 5.78 6.22 5.65]
    [6.26 6.07 6.34 5.84]
    [5.76 6.05 5.77 5.14]
=== block 8
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.01 -0.01 -0.01]     [0.09 0.06 0.08 0.09]
    [-0.   -0.02  0.    0.  ]     [0.07 0.22 0.09 0.07]
    [ 0.   -0.    0.01  0.01]     [0.07 0.09 0.15 0.1 ]
    [-0.   -0.    0.01  0.02]     [0.07 0.07 0.09 0.18]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.03 -0.01  0.    0.  ]     [0.13 0.06 0.07 0.07]
    [ 0.01  0.02 -0.    0.  ]     [0.06 0.27 0.07 0.07]
    [ 0.01 -0.    0.02  0.01]     [0.06 0.07 0.14 0.07]
    [ 0.   -0.   -0.    0.03]     [0.07 0.06 0.06 0.16]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.01  0.01 -0.   -0.01]     [0.09 0.07 0.06 0.07]
    [ 0.    0.01  0.01 -0.01]     [0.06 0.14 0.06 0.07]
    [-0.01 -0.01 -0.01  0.  ]     [0.06 0.07 0.09 0.06]
    [-0.    0.03  0.01  0.  ]     [0.06 0.07 0.06 0.12]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.54 4.67 4.44 4.67]
    [4.51 4.48 4.45 4.72]
    [5.22 5.08 5.71 5.37]
    [4.75 4.82 4.53 4.82]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [6.28 5.54 6.22 5.71]
    [6.76 5.52 6.66 6.26]
    [5.94 5.61 5.82 5.32]
    [5.91 5.57 5.96 5.36]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [5.92 5.43 5.96 5.66]
    [5.95 5.5  5.93 6.04]
    [6.12 5.97 6.09 5.9 ]
    [5.81 5.41 5.5  4.95]
=== block 9
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.   -0.01  0.02]     [0.11 0.07 0.08 0.08]
    [-0.01  0.02  0.03  0.  ]     [0.07 0.1  0.09 0.07]
    [-0.    0.    0.01 -0.01]     [0.08 0.07 0.13 0.09]
    [-0.    0.02 -0.02  0.02]     [0.08 0.07 0.08 0.15]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.03  0.    0.   -0.01]     [0.14 0.06 0.06 0.07]
    [ 0.01 -0.02 -0.01 -0.01]     [0.06 0.13 0.07 0.07]
    [ 0.   -0.   -0.01  0.  ]     [0.07 0.06 0.18 0.06]
    [ 0.   -0.   -0.01 -0.02]     [0.06 0.06 0.06 0.17]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.01  0.   -0.   -0.  ]     [0.1  0.07 0.06 0.06]
    [-0.01 -0.01 -0.    0.01]     [0.05 0.09 0.06 0.06]
    [ 0. -0. -0. -0.]     [0.06 0.06 0.11 0.06]
    [ 0.01  0.01 -0.01  0.  ]     [0.05 0.06 0.06 0.08]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.27 4.43 4.45 4.47]
    [4.53 4.88 4.43 4.6 ]
    [4.81 4.81 4.84 4.85]
    [4.57 4.73 4.95 5.1 ]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [5.31 5.34 5.86 5.92]
    [5.52 5.27 5.81 5.63]
    [5.47 5.61 5.7  6.24]
    [6.53 6.09 5.86 6.99]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [5.67 5.89 5.54 5.44]
    [5.99 6.28 5.6  6.17]
    [5.99 5.98 6.03 6.59]
    [6.62 6.19 5.63 5.9 ]
=== block 10
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.02 -0.01  0.01 -0.01]     [0.12 0.08 0.07 0.09]
    [-0.01 -0.02  0.   -0.01]     [0.08 0.11 0.07 0.09]
    [-0.02 -0.01  0.01 -0.  ]     [0.07 0.07 0.14 0.08]
    [-0.03 -0.01 -0.01 -0.02]     [0.1  0.08 0.07 0.09]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01  0.   -0.01  0.  ]     [0.12 0.07 0.07 0.07]
    [-0.01  0.02  0.   -0.01]     [0.07 0.1  0.06 0.05]
    [-0.01  0.01 -0.01 -0.01]     [0.06 0.06 0.19 0.06]
    [ 0.01 -0.01 -0.    0.01]     [0.07 0.07 0.07 0.11]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.   -0.    0.01 -0.01]     [0.09 0.06 0.07 0.07]
    [-0.   -0.01  0.01 -0.01]     [0.06 0.09 0.07 0.06]
    [-0.   -0.01 -0.01  0.  ]     [0.06 0.05 0.1  0.06]
    [ 0.01 -0.    0.   -0.  ]     [0.07 0.07 0.07 0.08]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.09 4.51 4.33 4.21]
    [4.06 4.22 4.14 4.03]
    [4.63 4.93 5.44 4.47]
    [4.2  4.02 4.06 4.06]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [5.66 6.1  6.83 6.59]
    [5.92 5.81 6.1  5.89]
    [6.32 6.01 5.99 6.01]
    [5.88 5.42 5.77 5.98]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [5.87 6.24 5.78 6.2 ]
    [6.   6.26 5.72 5.9 ]
    [6.04 6.19 6.08 6.07]
    [5.84 6.46 5.68 5.66]
=== block 11
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.04  0.   -0.01  0.01]     [0.11 0.08 0.07 0.07]
    [-0.01  0.    0.01 -0.01]     [0.07 0.14 0.08 0.08]
    [-0.    0.01  0.02 -0.01]     [0.07 0.07 0.1  0.07]
    [ 0.   -0.01 -0.01  0.02]     [0.07 0.07 0.06 0.08]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.    0.   -0.01]     [0.1  0.06 0.06 0.07]
    [-0.01 -0.    0.01 -0.  ]     [0.06 0.14 0.06 0.06]
    [0.   0.   0.01 0.  ]     [0.05 0.07 0.13 0.06]
    [ 0.    0.   -0.01  0.01]     [0.06 0.06 0.05 0.09]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01  0.01 -0.    0.  ]     [0.07 0.06 0.06 0.06]
    [0.01 0.01 0.01 0.  ]     [0.07 0.09 0.06 0.05]
    [-0.01 -0.   -0.    0.  ]     [0.06 0.06 0.08 0.06]
    [-0.01  0.01  0.01 -0.01]     [0.06 0.07 0.06 0.08]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.55 4.67 4.35 4.41]
    [5.34 4.96 5.12 5.02]
    [4.17 4.46 4.7  4.33]
    [4.61 4.78 4.61 4.88]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [6.24 6.38 5.84 6.41]
    [6.81 6.76 5.8  6.39]
    [5.96 5.32 5.65 5.63]
    [5.99 5.43 5.55 6.37]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [7.64 6.96 6.2  6.92]
    [6.39 6.65 6.17 6.84]
    [6.55 7.73 6.21 6.79]
    [6.54 6.77 5.89 6.59]
=== block 12
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.    0.01  0.  ]     [0.08 0.07 0.06 0.07]
    [-0.   -0.   -0.01 -0.  ]     [0.06 0.09 0.06 0.07]
    [-0.01  0.    0.03  0.  ]     [0.06 0.06 0.08 0.07]
    [ 0.   -0.   -0.    0.01]     [0.06 0.07 0.06 0.08]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.    0.    0.01 -0.  ]     [0.09 0.06 0.06 0.06]
    [ 0.   -0.    0.    0.02]     [0.06 0.09 0.05 0.07]
    [0. 0. 0. 0.]     [0.05 0.06 0.09 0.06]
    [-0.01  0.    0.    0.02]     [0.05 0.06 0.06 0.09]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.01  0.    0.  ]     [0.08 0.07 0.05 0.06]
    [-0.   -0.01  0.    0.01]     [0.06 0.06 0.06 0.06]
    [-0.   -0.   -0.01 -0.  ]     [0.06 0.05 0.06 0.06]
    [ 0.   -0.    0.01  0.01]     [0.06 0.07 0.06 0.06]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.33 4.41 4.4  4.41]
    [4.43 4.53 4.19 4.25]
    [4.33 4.23 4.83 4.27]
    [4.31 4.31 4.32 4.49]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [9.1  8.73 8.81 9.28]
    [9.52 6.81 7.16 7.05]
    [7.98 7.53 6.9  7.23]
    [8.85 6.58 7.03 7.45]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [6.4  6.27 6.75 6.76]
    [6.79 5.99 6.16 6.43]
    [6.57 6.61 6.85 6.73]
    [5.88 6.8  6.46 6.04]
=== block 13
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.03  0.01 -0.01 -0.01]     [0.2  0.09 0.07 0.07]
    [ 0.01  0.03  0.01 -0.  ]     [0.08 0.15 0.08 0.07]
    [-0.   -0.02  0.02 -0.01]     [0.07 0.07 0.11 0.06]
    [-0.01  0.   -0.    0.01]     [0.07 0.07 0.06 0.07]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.  0. -0. -0.]     [0.08 0.06 0.05 0.06]
    [ 0.01  0.01  0.   -0.  ]     [0.06 0.08 0.05 0.06]
    [-0.01 -0.   -0.    0.01]     [0.06 0.05 0.05 0.05]
    [ 0.   -0.01 -0.    0.  ]     [0.06 0.07 0.06 0.07]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.01 -0.    0.   -0.01]     [0.09 0.07 0.07 0.06]
    [-0.    0.    0.01 -0.  ]     [0.07 0.08 0.05 0.06]
    [ 0.01 -0.    0.01  0.  ]     [0.06 0.06 0.06 0.06]
    [ 0.01  0.01 -0.01 -0.01]     [0.06 0.06 0.05 0.06]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.89 4.79 4.77 4.89]
    [4.86 5.24 5.08 4.94]
    [4.55 4.37 4.37 4.28]
    [5.04 4.58 4.88 4.8 ]
 proj-q top-sv/rms-sv (rows: proj head, cols: q head)
    [6.39 6.54 6.98 6.52]
    [6.01 6.4  6.69 5.88]
    [5.13 5.65 5.58 5.55]
    [5.27 5.74 5.76 5.64]
 proj-k top-sv/rms-sv (rows: proj head, cols: k head)
    [5.97 6.63 5.74 5.79]
    [6.8  7.26 6.11 6.42]
    [5.28 5.72 5.57 5.9 ]
    [5.88 5.99 5.5  5.42]
=== block 14
 q-k weighted per-dim cos (rows: first head, cols: second head); rms cos
    [ 0.02 -0.01 -0.01 -0.    0.   -0.01  0.   -0.01]     [0.11 0.07 0.07 0.07 0.06 0.08 0.07 0.07]
    [ 0.   -0.   -0.   -0.01 -0.   -0.01 -0.    0.01]     [0.07 0.12 0.07 0.08 0.07 0.08 0.07 0.08]
    [ 0.    0.01  0.03 -0.   -0.   -0.    0.01 -0.02]     [0.07 0.07 0.11 0.07 0.06 0.09 0.09 0.08]
    [-0.01 -0.01 -0.01 -0.01 -0.01 -0.   -0.   -0.01]     [0.07 0.08 0.08 0.13 0.08 0.08 0.07 0.07]
    [ 0.   -0.01  0.   -0.01  0.01 -0.   -0.   -0.01]     [0.08 0.08 0.07 0.08 0.14 0.08 0.06 0.07]
    [-0.    0.   -0.01  0.    0.01  0.02  0.   -0.01]     [0.07 0.07 0.09 0.08 0.06 0.15 0.08 0.08]
    [-0.    0.01  0.01 -0.01  0.    0.    0.01  0.01]     [0.08 0.09 0.09 0.07 0.07 0.09 0.11 0.08]
    [-0.01  0.    0.   -0.    0.   -0.    0.01  0.02]     [0.07 0.09 0.08 0.07 0.06 0.08 0.08 0.11]
 q-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.01 -0.01 -0.    0.    0.   -0.    0.   -0.01]     [0.05 0.05 0.06 0.05 0.05 0.05 0.05 0.05]
    [-0.01 -0.01 -0.    0.    0.   -0.   -0.01 -0.  ]     [0.06 0.06 0.05 0.05 0.05 0.05 0.05 0.05]
    [ 0.    0.   -0.    0.    0.01 -0.   -0.01 -0.  ]     [0.05 0.05 0.05 0.06 0.05 0.06 0.06 0.05]
    [-0.    0.   -0.01  0.01 -0.    0.02 -0.    0.01]     [0.05 0.05 0.05 0.06 0.06 0.05 0.05 0.05]
    [ 0.01  0.   -0.    0.    0.   -0.    0.01  0.  ]     [0.04 0.05 0.05 0.06 0.05 0.05 0.05 0.05]
    [ 0.    0.   -0.    0.    0.   -0.01 -0.    0.01]     [0.05 0.05 0.05 0.06 0.06 0.06 0.06 0.06]
    [ 0.01 -0.01  0.01 -0.    0.01  0.    0.   -0.  ]     [0.05 0.05 0.06 0.05 0.05 0.06 0.06 0.05]
    [ 0.01  0.    0.    0.   -0.01  0.    0.01  0.  ]     [0.05 0.05 0.06 0.05 0.05 0.05 0.06 0.06]
 k-v weighted per-dim cos (rows: first head, cols: second head); rms cos
    [-0.01 -0.01  0.01 -0.   -0.    0.01 -0.01  0.01]     [0.07 0.06 0.06 0.06 0.06 0.07 0.06 0.06]
    [-0.01 -0.01  0.   -0.01 -0.   -0.01 -0.    0.01]     [0.05 0.06 0.05 0.06 0.05 0.06 0.05 0.06]
    [ 0.   -0.   -0.   -0.01  0.    0.01  0.01  0.01]     [0.06 0.06 0.06 0.05 0.05 0.06 0.06 0.06]
    [-0.01 -0.    0.01 -0.01  0.01  0.    0.   -0.  ]     [0.05 0.05 0.05 0.06 0.05 0.06 0.05 0.06]
    [-0.   -0.01 -0.   -0.01 -0.   -0.01  0.    0.01]     [0.05 0.05 0.05 0.06 0.06 0.05 0.05 0.05]
    [-0.    0.    0.01 -0.01  0.01  0.    0.    0.01]     [0.05 0.05 0.06 0.05 0.05 0.07 0.06 0.06]
    [ 0.01  0.    0.01  0.    0.   -0.01 -0.01  0.  ]     [0.06 0.06 0.06 0.06 0.06 0.05 0.06 0.05]
    [ 0.01  0.    0.   -0.02  0.01 -0.    0.   -0.  ]     [0.06 0.06 0.06 0.06 0.06 0.06 0.05 0.07]
 proj-v top-sv/rms-sv (rows: proj head, cols: v head)
    [4.19 4.18 4.12 4.08 4.2  3.99 4.01 4.07]
    [4.81 5.25 4.71 4.58 5.09 4.85 4.79 4.88]
    [4.   4.31 4.4  4.22 4.06 4.08 3.93 4.02]
    [4.1  4.07 4.02 4.16 4.15 4.08 4.16 4.15]
    [4.44 4.64 4.51 4.47 4.75 4.52 4.36 4.32]
    [4.21 4.42 4.27 4.09 4.18 4.43 4.05 4.35]
    [3.95 4.23 4.16 4.1  4.15 4.12 4.05 4.12]
    [4.05 4.2  3.99 
[output cut at 20000 characters]
```

</details>

### Turn 17 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def nrm(A): return A/np.linalg.norm(A,axis=1,keepdims=True)
for i in range(16):
    p = f'blocks.{i}.attn.'; H = heads[i]; n = H*96
    w = W[p+'qkv.weight'].astype(np.float64)
    q, k, v = nrm(w[:n]), nrm(w[n:2*n]), nrm(w[2*n:])
    out = []
    for a, b, nm in [(q,k,'qk'),(q,v,'qv'),(k,v,'kv')]:
        C = np.abs(a@b.T)
        am = C.argmax(1)
        frac = (am == np.arange(n)).mean()
        diag = np.diag(C)
        thr = np.percentile(C, 99.9)
        strong = diag > thr
        # among rows with a strong off-diagonal max, where is it?
        offmax = C.copy(); np.fill_diagonal(offmax, 0)
        nstrong_off = (offmax.max(1) > max(thr, 0.25)).sum()
        out.append(f'{nm}: argmax=diag {frac:.3f}, diag>p99.9 {strong.mean():.3f}, mean diag {diag.mean():.3f} (bg {C.mean():.3f}), rows w/ strong offdiag {nstrong_off}')
    print(i, ' | '.join(out))
```

<details><summary>Sandbox output of code run 17 (4,656 characters)</summary>

```
0 qk: argmax=diag 0.292, diag>p99.9 0.062, mean diag 0.321 (bg 0.126), rows w/ strong offdiag 3 | qv: argmax=diag 0.365, diag>p99.9 0.083, mean diag 0.347 (bg 0.101), rows w/ strong offdiag 2 | kv: argmax=diag 0.281, diag>p99.9 0.062, mean diag 0.315 (bg 0.103), rows w/ strong offdiag 4
1 qk: argmax=diag 0.229, diag>p99.9 0.120, mean diag 0.289 (bg 0.119), rows w/ strong offdiag 13 | qv: argmax=diag 0.260, diag>p99.9 0.135, mean diag 0.344 (bg 0.120), rows w/ strong offdiag 9 | kv: argmax=diag 0.188, diag>p99.9 0.125, mean diag 0.259 (bg 0.118), rows w/ strong offdiag 12
2 qk: argmax=diag 0.203, diag>p99.9 0.125, mean diag 0.194 (bg 0.084), rows w/ strong offdiag 13 | qv: argmax=diag 0.385, diag>p99.9 0.151, mean diag 0.276 (bg 0.080), rows w/ strong offdiag 8 | kv: argmax=diag 0.188, diag>p99.9 0.078, mean diag 0.182 (bg 0.088), rows w/ strong offdiag 8
3 qk: argmax=diag 0.310, diag>p99.9 0.253, mean diag 0.241 (bg 0.083), rows w/ strong offdiag 37 | qv: argmax=diag 0.305, diag>p99.9 0.232, mean diag 0.255 (bg 0.083), rows w/ strong offdiag 44 | kv: argmax=diag 0.240, diag>p99.9 0.221, mean diag 0.202 (bg 0.080), rows w/ strong offdiag 37
4 qk: argmax=diag 0.406, diag>p99.9 0.294, mean diag 0.248 (bg 0.062), rows w/ strong offdiag 22 | qv: argmax=diag 0.401, diag>p99.9 0.292, mean diag 0.219 (bg 0.059), rows w/ strong offdiag 29 | kv: argmax=diag 0.263, diag>p99.9 0.193, mean diag 0.171 (bg 0.062), rows w/ strong offdiag 42
5 qk: argmax=diag 0.299, diag>p99.9 0.229, mean diag 0.196 (bg 0.057), rows w/ strong offdiag 40 | qv: argmax=diag 0.346, diag>p99.9 0.260, mean diag 0.190 (bg 0.055), rows w/ strong offdiag 39 | kv: argmax=diag 0.169, diag>p99.9 0.133, mean diag 0.118 (bg 0.056), rows w/ strong offdiag 73
6 qk: argmax=diag 0.232, diag>p99.9 0.185, mean diag 0.161 (bg 0.055), rows w/ strong offdiag 51 | qv: argmax=diag 0.302, diag>p99.9 0.201, mean diag 0.166 (bg 0.053), rows w/ strong offdiag 52 | kv: argmax=diag 0.109, diag>p99.9 0.089, mean diag 0.100 (bg 0.054), rows w/ strong offdiag 75
7 qk: argmax=diag 0.133, diag>p99.9 0.107, mean diag 0.119 (bg 0.054), rows w/ strong offdiag 56 | qv: argmax=diag 0.302, diag>p99.9 0.206, mean diag 0.164 (bg 0.052), rows w/ strong offdiag 35 | kv: argmax=diag 0.096, diag>p99.9 0.078, mean diag 0.098 (bg 0.054), rows w/ strong offdiag 70
8 qk: argmax=diag 0.130, diag>p99.9 0.104, mean diag 0.119 (bg 0.053), rows w/ strong offdiag 40 | qv: argmax=diag 0.245, diag>p99.9 0.195, mean diag 0.141 (bg 0.049), rows w/ strong offdiag 44 | kv: argmax=diag 0.081, diag>p99.9 0.057, mean diag 0.081 (bg 0.050), rows w/ strong offdiag 40
9 qk: argmax=diag 0.044, diag>p99.9 0.065, mean diag 0.085 (bg 0.051), rows w/ strong offdiag 43 | qv: argmax=diag 0.245, diag>p99.9 0.180, mean diag 0.125 (bg 0.048), rows w/ strong offdiag 17 | kv: argmax=diag 0.060, diag>p99.9 0.049, mean diag 0.067 (bg 0.049), rows w/ strong offdiag 30
10 qk: argmax=diag 0.055, diag>p99.9 0.049, mean diag 0.078 (bg 0.049), rows w/ strong offdiag 34 | qv: argmax=diag 0.164, diag>p99.9 0.117, mean diag 0.104 (bg 0.046), rows w/ strong offdiag 12 | kv: argmax=diag 0.042, diag>p99.9 0.039, mean diag 0.068 (bg 0.047), rows w/ strong offdiag 36
11 qk: argmax=diag 0.031, diag>p99.9 0.029, mean diag 0.079 (bg 0.050), rows w/ strong offdiag 38 | qv: argmax=diag 0.117, diag>p99.9 0.091, mean diag 0.091 (bg 0.046), rows w/ strong offdiag 15 | kv: argmax=diag 0.018, diag>p99.9 0.026, mean diag 0.057 (bg 0.047), rows w/ strong offdiag 60
12 qk: argmax=diag 0.026, diag>p99.9 0.010, mean diag 0.064 (bg 0.050), rows w/ strong offdiag 32 | qv: argmax=diag 0.044, diag>p99.9 0.031, mean diag 0.070 (bg 0.045), rows w/ strong offdiag 4 | kv: argmax=diag 0.016, diag>p99.9 0.013, mean diag 0.050 (bg 0.046), rows w/ strong offdiag 46
13 qk: argmax=diag 0.120, diag>p99.9 0.099, mean diag 0.100 (bg 0.050), rows w/ strong offdiag 43 | qv: argmax=diag 0.016, diag>p99.9 0.018, mean diag 0.052 (bg 0.044), rows w/ strong offdiag 12 | kv: argmax=diag 0.010, diag>p99.9 0.010, mean diag 0.054 (bg 0.048), rows w/ strong offdiag 62
14 qk: argmax=diag 0.064, diag>p99.9 0.049, mean diag 0.091 (bg 0.046), rows w/ strong offdiag 90 | qv: argmax=diag 0.005, diag>p99.9 0.003, mean diag 0.045 (bg 0.041), rows w/ strong offdiag 18 | kv: argmax=diag 0.003, diag>p99.9 0.003, mean diag 0.049 (bg 0.044), rows w/ strong offdiag 54
15 qk: argmax=diag 0.568, diag>p99.9 0.370, mean diag 0.262 (bg 0.054), rows w/ strong offdiag 53 | qv: argmax=diag 0.003, diag>p99.9 0.001, mean diag 0.047 (bg 0.043), rows w/ strong offdiag 30 | kv: argmax=diag 0.004, diag>p99.9 0.003, mean diag 0.047 (bg 0.046), rows w/ strong offdiag 137
```

</details>

### Turn 18 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def nrm(A): return A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
def match(a, b):
    C = a@b.T
    n = C.shape[0]
    Ca = np.abs(C)
    am = Ca.argmax(1)
    d = np.diag(C)
    return (am == np.arange(n)).mean(), np.abs(d).mean(), Ca.mean(), d.mean()
for i in range(16):
    p = f'blocks.{i}.'; H = heads[i]; n = H*96
    w = W[p+'attn.qkv.weight'].astype(np.float64)
    q, k, v = nrm(w[:n]), nrm(w[n:2*n]), nrm(w[2*n:])
    P = W[p+'attn.project.0.weight'].astype(np.float64)
    m0 = W[p+'mlp.0.weight'].astype(np.float64); m3 = W[p+'mlp.3.weight'].astype(np.float64)
    s = f'{i:2d} '
    if m0.shape[1] == m3.shape[0]:
        r = match(nrm(m0), nrm(m3.T)); s += f'mlp in-out: argmax=diag {r[0]:.3f} |diag| {r[1]:.3f} bg {r[2]:.3f} signed diag mean {r[3]:.3f} | '
    else:
        s += 'mlp dims differ | '
    if P.shape[0] == w.shape[1]:
        for nm, x in [('v',v),('q',q),('k',k)]:
            r = match(nrm(P.T), x); s += f'proj-{nm}: {r[0]:.3f} |d| {r[1]:.3f} bg {r[2]:.3f} sd {r[3]:.3f} | '
    print(s)
# for dimension-changing blocks: mlp.0 in dim = out dim (mlp is dim_out -> 4*dim_out -> dim_out) check shapes
for i in [1,3,14]:
    print(i, W[f'blocks.{i}.mlp.0.weight'].shape, W[f'blocks.{i}.mlp.3.weight'].shape, W[f'blocks.{i}.attn.project.0.weight'].shape, W[f'blocks.{i}.project.weight'].shape)
```

<details><summary>Sandbox output of code run 18 (3,185 characters)</summary>

```
 0 mlp in-out: argmax=diag 0.232 |diag| 0.412 bg 0.107 signed diag mean -0.385 | proj-v: 0.906 |d| 0.745 bg 0.078 sd -0.093 | proj-q: 0.396 |d| 0.294 bg 0.079 sd 0.029 | proj-k: 0.240 |d| 0.227 bg 0.081 sd -0.032 | 
 1 mlp in-out: argmax=diag 0.102 |diag| 0.173 bg 0.064 signed diag mean -0.088 | 
 2 mlp in-out: argmax=diag 0.176 |diag| 0.209 bg 0.067 signed diag mean -0.192 | proj-v: 0.750 |d| 0.380 bg 0.063 sd -0.007 | proj-q: 0.219 |d| 0.188 bg 0.066 sd 0.019 | proj-k: 0.083 |d| 0.109 bg 0.062 sd -0.003 | 
 3 mlp in-out: argmax=diag 0.098 |diag| 0.117 bg 0.048 signed diag mean -0.050 | 
 4 mlp in-out: argmax=diag 0.177 |diag| 0.154 bg 0.049 signed diag mean -0.042 | proj-v: 0.438 |d| 0.188 bg 0.045 sd -0.005 | proj-q: 0.560 |d| 0.243 bg 0.046 sd 0.004 | proj-k: 0.122 |d| 0.088 bg 0.046 sd -0.013 | 
 5 mlp in-out: argmax=diag 0.166 |diag| 0.147 bg 0.049 signed diag mean -0.009 | proj-v: 0.375 |d| 0.160 bg 0.045 sd -0.026 | proj-q: 0.732 |d| 0.311 bg 0.047 sd 0.050 | proj-k: 0.169 |d| 0.101 bg 0.047 sd -0.001 | 
 6 mlp in-out: argmax=diag 0.176 |diag| 0.146 bg 0.050 signed diag mean 0.031 | proj-v: 0.453 |d| 0.193 bg 0.046 sd -0.026 | proj-q: 0.708 |d| 0.304 bg 0.047 sd -0.019 | proj-k: 0.151 |d| 0.095 bg 0.047 sd -0.001 | 
 7 mlp in-out: argmax=diag 0.184 |diag| 0.147 bg 0.051 signed diag mean 0.054 | proj-v: 0.513 |d| 0.222 bg 0.045 sd -0.030 | proj-q: 0.740 |d| 0.319 bg 0.047 sd -0.015 | proj-k: 0.049 |d| 0.070 bg 0.046 sd -0.004 | 
 8 mlp in-out: argmax=diag 0.155 |diag| 0.134 bg 0.051 signed diag mean 0.068 | proj-v: 0.466 |d| 0.164 bg 0.043 sd 0.004 | proj-q: 0.695 |d| 0.295 bg 0.046 sd 0.075 | proj-k: 0.042 |d| 0.065 bg 0.045 sd 0.001 | 
 9 mlp in-out: argmax=diag 0.175 |diag| 0.139 bg 0.052 signed diag mean 0.087 | proj-v: 0.466 |d| 0.169 bg 0.042 sd -0.068 | proj-q: 0.609 |d| 0.258 bg 0.045 sd 0.016 | proj-k: 0.013 |d| 0.050 bg 0.043 sd 0.005 | 
10 mlp in-out: argmax=diag 0.123 |diag| 0.131 bg 0.051 signed diag mean 0.098 | proj-v: 0.461 |d| 0.169 bg 0.042 sd -0.002 | proj-q: 0.589 |d| 0.246 bg 0.044 sd 0.034 | proj-k: 0.010 |d| 0.049 bg 0.043 sd 0.001 | 
11 mlp in-out: argmax=diag 0.189 |diag| 0.149 bg 0.050 signed diag mean 0.129 | proj-v: 0.461 |d| 0.173 bg 0.042 sd 0.001 | proj-q: 0.328 |d| 0.137 bg 0.044 sd -0.008 | proj-k: 0.010 |d| 0.047 bg 0.044 sd -0.002 | 
12 mlp in-out: argmax=diag 0.326 |diag| 0.172 bg 0.047 signed diag mean 0.159 | proj-v: 0.516 |d| 0.197 bg 0.042 sd 0.020 | proj-q: 0.174 |d| 0.104 bg 0.045 sd -0.015 | proj-k: 0.005 |d| 0.046 bg 0.044 sd -0.003 | 
13 mlp in-out: argmax=diag 0.451 |diag| 0.197 bg 0.046 signed diag mean 0.177 | proj-v: 0.362 |d| 0.147 bg 0.041 sd -0.008 | proj-q: 0.010 |d| 0.061 bg 0.050 sd -0.008 | proj-k: 0.005 |d| 0.049 bg 0.045 sd 0.005 | 
14 mlp in-out: argmax=diag 0.086 |diag| 0.103 bg 0.044 signed diag mean 0.040 | 
15 mlp in-out: argmax=diag 0.227 |diag| 0.186 bg 0.050 signed diag mean -0.026 | proj-v: 0.807 |d| 0.236 bg 0.038 sd -0.164 | proj-q: 0.007 |d| 0.054 bg 0.046 sd -0.000 | proj-k: 0.000 |d| 0.041 bg 0.040 sd 0.002 | 
1 (768, 192) (192, 768) (192, 192) (192, 96)
3 (1536, 384) (384, 1536) (384, 384) (384, 192)
14 (3072, 768) (768, 3072) (768, 768) (768, 384)
```

</details>

### Turn 19 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def nrm(A): return A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
def sgn(a, b, g=None):
    d = (a*b).sum(1)
    strong = np.abs(d) > 0.2
    if g is not None: d = d*np.sign(g)
    return f'n={strong.sum():4d} pos={(d[strong]>0).mean() if strong.sum() else float("nan"):.2f}'
for i in range(16):
    p = f'blocks.{i}.'; H = heads[i]; n = H*96
    w = W[p+'attn.qkv.weight'].astype(np.float64)
    q, k, v = nrm(w[:n]), nrm(w[n:2*n]), nrm(w[2*n:])
    gq = np.tile(W[p+'attn.pool_q.norm_act.0.weight'], H); gk = np.tile(W[p+'attn.pool_k.norm_act.0.weight'], H); gv = np.tile(W[p+'attn.pool_v.norm_act.0.weight'], H)
    P = W[p+'attn.project.0.weight'].astype(np.float64)
    m0 = W[p+'mlp.0.weight'].astype(np.float64); m3 = W[p+'mlp.3.weight'].astype(np.float64)
    s = f'{i:2d} qk[{sgn(q,k)}] qk*g[{sgn(q,k,gq*gk)}] qv[{sgn(q,v)}] qv*g[{sgn(q,v,gq*gv)}] kv[{sgn(k,v)}] mlp[{sgn(nrm(m0), nrm(m3.T))}]'
    if P.shape[0] == w.shape[1]:
        s += f' Pv[{sgn(nrm(P.T), v)}] Pv*g[{sgn(nrm(P.T), v, gv)}] Pq[{sgn(nrm(P.T), q)}] Pq*g[{sgn(nrm(P.T), q, gq)}]'
    print(s)
```

<details><summary>Sandbox output of code run 19 (3,138 characters)</summary>

```
 0 qk[n=  58 pos=0.59] qk*g[n=  58 pos=0.60] qv[n=  55 pos=0.53] qv*g[n=  55 pos=0.53] kv[n=  63 pos=0.48] mlp[n= 331 pos=0.03] Pv[n=  89 pos=0.44] Pv*g[n=  89 pos=0.44] Pq[n=  53 pos=0.57] Pq*g[n=  53 pos=0.58]
 1 qk[n= 103 pos=0.52] qk*g[n= 103 pos=0.52] qv[n= 110 pos=0.54] qv*g[n= 110 pos=0.55] kv[n=  84 pos=0.50] mlp[n= 295 pos=0.21]
 2 qk[n=  80 pos=0.55] qk*g[n=  80 pos=0.54] qv[n= 105 pos=0.46] qv*g[n= 105 pos=0.45] kv[n=  69 pos=0.51] mlp[n= 386 pos=0.03] Pv[n= 151 pos=0.50] Pv*g[n= 151 pos=0.52] Pq[n=  72 pos=0.56] Pq*g[n=  72 pos=0.56]
 3 qk[n= 172 pos=0.54] qk*g[n= 172 pos=0.54] qv[n= 170 pos=0.43] qv*g[n= 170 pos=0.43] kv[n= 131 pos=0.58] mlp[n= 263 pos=0.13]
 4 qk[n= 179 pos=0.51] qk*g[n= 179 pos=0.51] qv[n= 178 pos=0.50] qv*g[n= 178 pos=0.50] kv[n= 132 pos=0.56] mlp[n= 445 pos=0.32] Pv[n= 153 pos=0.49] Pv*g[n= 153 pos=0.49] Pq[n= 215 pos=0.53] Pq*g[n= 215 pos=0.53]
 5 qk[n= 135 pos=0.59] qk*g[n= 135 pos=0.59] qv[n= 155 pos=0.52] qv*g[n= 155 pos=0.52] kv[n=  78 pos=0.56] mlp[n= 400 pos=0.41] Pv[n= 122 pos=0.39] Pv*g[n= 122 pos=0.42] Pq[n= 274 pos=0.58] Pq*g[n= 274 pos=0.58]
 6 qk[n= 103 pos=0.51] qk*g[n= 103 pos=0.50] qv[n= 137 pos=0.48] qv*g[n= 137 pos=0.48] kv[n=  60 pos=0.45] mlp[n= 365 pos=0.61] Pv[n= 165 pos=0.43] Pv*g[n= 165 pos=0.43] Pq[n= 267 pos=0.46] Pq*g[n= 267 pos=0.46]
 7 qk[n=  66 pos=0.52] qk*g[n=  66 pos=0.52] qv[n= 129 pos=0.58] qv*g[n= 129 pos=0.58] kv[n=  48 pos=0.54] mlp[n= 385 pos=0.69] Pv[n= 181 pos=0.45] Pv*g[n= 181 pos=0.45] Pq[n= 272 pos=0.47] Pq*g[n= 272 pos=0.47]
 8 qk[n=  58 pos=0.45] qk*g[n=  58 pos=0.45] qv[n= 102 pos=0.58] qv*g[n= 102 pos=0.58] kv[n=  34 pos=0.38] mlp[n= 341 pos=0.77] Pv[n= 144 pos=0.51] Pv*g[n= 144 pos=0.51] Pq[n= 258 pos=0.64] Pq*g[n= 258 pos=0.64]
 9 qk[n=  33 pos=0.67] qk*g[n=  33 pos=0.67] qv[n=  91 pos=0.36] qv*g[n=  91 pos=0.36] kv[n=  25 pos=0.48] mlp[n= 405 pos=0.84] Pv[n= 139 pos=0.24] Pv*g[n= 139 pos=0.24] Pq[n= 215 pos=0.52] Pq*g[n= 215 pos=0.52]
10 qk[n=  22 pos=0.45] qk*g[n=  22 pos=0.45] qv[n=  50 pos=0.48] qv*g[n=  50 pos=0.48] kv[n=  17 pos=0.35] mlp[n= 308 pos=0.89] Pv[n= 140 pos=0.49] Pv*g[n= 140 pos=0.49] Pq[n= 215 pos=0.59] Pq*g[n= 215 pos=0.59]
11 qk[n=  20 pos=0.70] qk*g[n=  20 pos=0.70] qv[n=  36 pos=0.56] qv*g[n=  36 pos=0.56] kv[n=  11 pos=0.73] mlp[n= 408 pos=0.96] Pv[n= 147 pos=0.52] Pv*g[n= 147 pos=0.52] Pq[n= 106 pos=0.54] Pq*g[n= 106 pos=0.54]
12 qk[n=   8 pos=0.88] qk*g[n=   8 pos=0.88] qv[n=  11 pos=0.64] qv*g[n=  11 pos=0.64] kv[n=   5 pos=1.00] mlp[n= 581 pos=0.98] Pv[n= 172 pos=0.58] Pv*g[n= 172 pos=0.58] Pq[n=  38 pos=0.32] Pq*g[n=  38 pos=0.32]
13 qk[n=  48 pos=0.62] qk*g[n=  48 pos=0.62] qv[n=   7 pos=0.57] qv*g[n=   7 pos=0.57] kv[n=   7 pos=0.57] mlp[n= 747 pos=0.97] Pv[n= 105 pos=0.39] Pv*g[n= 105 pos=0.39] Pq[n=   6 pos=0.33] Pq*g[n=   6 pos=0.33]
14 qk[n=  64 pos=0.69] qk*g[n=  64 pos=0.69] qv[n=   1 pos=1.00] qv*g[n=   1 pos=1.00] kv[n=   1 pos=0.00] mlp[n= 374 pos=0.70]
15 qk[n= 489 pos=0.59] qk*g[n= 489 pos=0.59] qv[n=   0 pos=nan] qv*g[n=   0 pos=nan] kv[n=   3 pos=1.00] mlp[n=1205 pos=0.41] Pv[n= 540 pos=0.13] Pv*g[n= 540 pos=0.13] Pq[n=   4 pos=0.50] Pq*g[n=   4 pos=0.50]
```

</details>

### Turn 20 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
heads = [1,2,2,4,4,4,4,4,4,4,4,4,4,4,8,8]
def c(a,b): return np.corrcoef(a,b)[0,1]
print('blk | mlp0.b~W0@n2b | qb~Wq@n1b kb~ vb~ | projb~P@(bv+bq) P@bv P@bq | mlp3.b~W3@1  W3@relu(-b0)| W0@n2b mean, b0 mean')
for i in range(16):
    p = f'blocks.{i}.'; H = heads[i]; n = H*96
    n1b = W[p+'norm1.bias']; n2b = W[p+'norm2.bias']; n1w = W[p+'norm1.weight']; n2w = W[p+'norm2.weight']
    m0 = W[p+'mlp.0.weight']; b0 = W[p+'mlp.0.bias']; m3 = W[p+'mlp.3.weight']; b3 = W[p+'mlp.3.bias']
    qw = W[p+'attn.qkv.weight']; qb = W[p+'attn.qkv.bias']
    P = W[p+'attn.project.0.weight']; pb = W[p+'attn.project.0.bias']
    bq = np.tile(W[p+'attn.pool_q.norm_act.0.bias'], H); bv = np.tile(W[p+'attn.pool_v.norm_act.0.bias'], H)
    pre = m0@n2b
    x = qw@n1b
    act = np.maximum(pre + b0, 0)
    print(f'{i:2d} | {c(b0, pre):6.3f} | {c(qb[:n], x[:n]):6.3f} {c(qb[n:2*n], x[n:2*n]):6.3f} {c(qb[2*n:], x[2*n:]):6.3f} | {c(pb, P@(bv+bq)):6.3f} {c(pb, P@bv):6.3f} {c(pb, P@bq):6.3f} | {c(b3, m3.sum(1)):6.3f} {c(b3, m3@act):6.3f} | {pre.mean():6.3f} {b0.mean():6.3f}')
```

<details><summary>Sandbox output of code run 20 (1,866 characters)</summary>

```
blk | mlp0.b~W0@n2b | qb~Wq@n1b kb~ vb~ | projb~P@(bv+bq) P@bv P@bq | mlp3.b~W3@1  W3@relu(-b0)| W0@n2b mean, b0 mean
 0 | -0.092 | -0.119  0.324 -0.183 |  0.664  0.666  0.490 | -0.552 -0.249 |  0.466 -0.462
 1 | -0.110 | -0.049  0.149 -0.160 |  0.123  0.253 -0.214 | -0.260  0.251 | -0.104 -0.799
 2 | -0.151 |  0.062 -0.069 -0.238 | -0.450  0.526 -0.526 |  0.416 -0.438 | -0.002 -0.205
 3 |  0.338 |  0.308  0.208  0.134 | -0.387 -0.172 -0.314 |  0.589  0.181 | -0.713 -0.904
/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3037: RuntimeWarning: invalid value encountered in divide
  c /= stddev[:, None]
/usr/local/lib/python3.14/site-packages/numpy/lib/_function_base_impl.py:3038: RuntimeWarning: invalid value encountered in divide
  c /= stddev[None, :]
 4 |  0.529 |  0.110 -0.048  0.085 | -0.144 -0.051 -0.029 | -0.072    nan | -0.953 -0.759
 5 |  0.403 |  0.148 -0.012  0.172 | -0.051  0.105 -0.117 | -0.265 -0.000 | -1.046 -0.708
 6 |  0.322 |  0.134 -0.148  0.029 |  0.282  0.233 -0.127 | -0.559  0.167 | -1.121 -0.691
 7 |  0.197 |  0.178 -0.096 -0.095 |  0.190  0.156  0.044 | -0.664  0.678 | -1.132 -0.676
 8 |  0.021 |  0.037 -0.155 -0.142 |  0.024  0.200 -0.154 | -0.700  0.720 | -1.228 -0.657
 9 |  0.065 | -0.093 -0.215 -0.194 |  0.396  0.261  0.161 | -0.751  0.786 | -1.315 -0.650
10 |  0.024 | -0.022 -0.333 -0.147 |  0.262  0.385 -0.230 | -0.752  0.661 | -1.818 -0.647
11 |  0.050 | -0.047 -0.279 -0.217 |  0.104  0.204 -0.121 | -0.717  0.845 | -1.679 -0.674
12 |  0.021 | -0.103 -0.249 -0.311 | -0.151 -0.048 -0.294 | -0.755  0.788 | -1.541 -0.678
13 | -0.083 | -0.332 -0.366 -0.151 |  0.175  0.295 -0.331 | -0.146  0.313 | -1.485 -0.713
14 |  0.048 | -0.511 -0.235 -0.218 | -0.353  0.266 -0.364 | -0.346  0.234 | -1.902 -0.803
15 |  0.475 |  0.132  0.194  0.426 | -0.157 -0.212 -0.128 | -0.629 -0.248 | -1.787 -0.922
```

</details>

### Turn 21 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for i in range(9, 14):
    m3 = W[f'blocks.{i}.mlp.3.weight']; b3 = W[f'blocks.{i}.mlp.3.bias']
    rs = m3.sum(1)
    idx = [101, 381, 334, 339, 8, 94, 253, 276, 2, 144, 96, 16, 180, 307]
    print(i, 'b3 ', b3[idx]); print('   rs ', rs[idx])
    mask = np.ones(384, bool); mask[[101,381]] = False
    print('   std excl 101,381:', b3[mask].std(), 'corr(b3, rs) excl:', np.corrcoef(b3[mask], rs[mask])[0,1], 'slope b3~rs', np.polyfit(rs[mask], b3[mask], 1)[0], ' rs std', rs[mask].std())
b12 = W['blocks.12.mlp.3.bias']; b13 = W['blocks.13.mlp.3.bias']; b11 = W['blocks.11.mlp.3.bias']
mask = np.ones(384, bool); mask[[101,381]] = False
print('corr excl: 11-12', np.corrcoef(b11[mask], b12[mask])[0,1], '12-13', np.corrcoef(b12[mask], b13[mask])[0,1], '11-13', np.corrcoef(b11[mask], b13[mask])[0,1])
# also compare to other writers in block 13/14
for n in ['blocks.13.attn.project.0.bias','blocks.12.attn.project.0.bias','blocks.13.norm2.bias','blocks.14.norm1.bias','blocks.13.norm1.bias']:
    x = W[n]; print(n, 'corr with b12', np.corrcoef(x[mask], b12[mask])[0,1], 'b13', np.corrcoef(x[mask], b13[mask])[0,1], 'b11', np.corrcoef(x[mask], b11[mask])[0,1])
```

<details><summary>Sandbox output of code run 21 (2,441 characters)</summary>

```
9 b3  [ 4.145  1.439 -0.009  0.176 -0.36  -0.113 -0.007 -0.03   0.102  0.116 -0.021  0.334  0.349  0.321]
   rs  [-276.831  -33.984   15.677  -21.884    6.765  -11.183  -12.192   21.807   -7.894   -6.459  -11.061   -6.971   -4.087    7.14 ]
   std excl 101,381: 0.13409975 corr(b3, rs) excl: 0.032689505697778044 slope b3~rs 0.0006447426159109993  rs std 6.799077
10 b3  [ 5.556  1.735  0.194  0.483 -0.232 -0.302  0.004 -0.138  0.631  0.176 -0.128  0.357  0.395  0.432]
   rs  [-249.897  -35.636    2.704  -15.957    2.037   -6.763  -12.285   38.105  -20.734    0.331  -10.544   -4.807   -0.228  -23.292]
   std excl 101,381: 0.17177239 corr(b3, rs) excl: -0.2872157086335215 slope b3~rs -0.004660389169378397  rs std 10.586182
11 b3  [ 6.003  1.746  0.501  0.49   0.042 -0.238 -0.351 -0.177  0.511  0.458 -0.469  0.598  0.583  0.55 ]
   rs  [-231.747  -33.64    18.774  -18.65    15.915   -2.534  -21.252   35.09   -22.4      8.919  -11.646   -9.013   -1.613  -10.518]
   std excl 101,381: 0.19211783 corr(b3, rs) excl: -0.1897671816395702 slope b3~rs -0.003676384716792245  rs std 9.916715
12 b3  [ 6.437  1.949  0.753  1.085  0.038 -0.539 -0.162 -0.375  0.324  0.602 -0.599  0.39   0.515  0.408]
   rs  [-319.907  -36.991   17.748   -5.057    8.35   -18.312    1.795   18.374  -24.385    8.012  -15.914  -16.02    -8.238   -6.641]
   std excl 101,381: 0.20506744 corr(b3, rs) excl: -0.11082106239072732 slope b3~rs -0.002315050351757149  rs std 9.816543
13 b3  [ 2.61   0.814  1.39  -0.232  0.788 -0.756 -0.717 -0.281  0.317 -0.099 -0.717  0.33   0.564  0.592]
   rs  [-188.454  -40.214   15.566  -24.678   17.488  -20.255  -11.906  -19.582    4.597  -16.183   -8.905  -20.655    0.742   12.115]
   std excl 101,381: 0.23592998 corr(b3, rs) excl: 0.3402993480070492 slope b3~rs 0.007975652546092296  rs std 10.066488
corr excl: 11-12 0.8605784230729391 12-13 0.5325020661599669 11-13 0.5050339758160015
blocks.13.attn.project.0.bias corr with b12 0.4012441430490191 b13 0.29591062920118855 b11 0.3244219599920532
blocks.12.attn.project.0.bias corr with b12 0.16424004687555627 b13 0.2816680271349931 b11 0.18378478608922094
blocks.13.norm2.bias corr with b12 -0.12796825806299153 b13 -0.420780450208676 b11 -0.28040209234542846
blocks.14.norm1.bias corr with b12 -0.5007185411044648 b13 -0.13490046616344625 b11 -0.4641759010274178
blocks.13.norm1.bias corr with b12 -0.48494271445000425 b13 -0.17531893621840544 b11 -0.4742419635014136
```

</details>

### Turn 22 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
rng = np.random.RandomState(0)
def cov_sim(A, B):
    CA = A.T@A; CB = B.T@B
    return (CA*CB).sum()/np.linalg.norm(CA)/np.linalg.norm(CB)
def z(A, B, n=200):
    s = cov_sim(A, B)
    null = np.array([cov_sim(A[:, rng.permutation(A.shape[1])], B) for _ in range(n)])
    return s, (s-null.mean())/null.std()
print('blk  hw sim,z   ht sim,z   wt sim,z   | corr colnorm: h-gq w-gq t-gq | h-|bq| ')
for i in range(15):
    p = f'blocks.{i}.attn.'
    Rh, Rw, Rt = [W[p+f'rel_pos_{n}'].astype(np.float64) for n in 'hwt']
    gq = np.abs(W[p+'pool_q.norm_act.0.weight']); bq = np.abs(W[p+'pool_q.norm_act.0.bias'])
    a = z(Rh, Rw); b = z(Rh, Rt); c = z(Rw, Rt)
    cn = [np.linalg.norm(R, axis=0) for R in (Rh, Rw, Rt)]
    print(f'{i:2d}  {a[0]:.3f} {a[1]:6.1f}   {b[0]:.3f} {b[1]:6.1f}   {c[0]:.3f} {c[1]:6.1f}  | {np.corrcoef(cn[0],gq)[0,1]:6.3f} {np.corrcoef(cn[1],gq)[0,1]:6.3f} {np.corrcoef(cn[2],gq)[0,1]:6.3f} | {np.corrcoef(cn[0],bq)[0,1]:6.3f} {np.corrcoef(cn[1],bq)[0,1]:6.3f} {np.corrcoef(cn[2],bq)[0,1]:6.3f}')
```

<details><summary>Sandbox output of code run 22 (1,489 characters)</summary>

```
blk  hw sim,z   ht sim,z   wt sim,z   | corr colnorm: h-gq w-gq t-gq | h-|bq| 
 0  0.817   49.1   0.447   27.1   0.436   20.7  | -0.603 -0.610 -0.455 |  0.678  0.734  0.440
 1  0.485   26.7   0.151    7.2   0.115    4.4  | -0.081 -0.014 -0.388 |  0.171 -0.103  0.250
 2  0.384   16.8   0.153    5.1   0.214   11.0  | -0.477 -0.326 -0.503 |  0.199  0.091 -0.001
 3  0.181   12.3   0.061    2.3   0.049    1.0  | -0.363 -0.060 -0.158 |  0.089 -0.123 -0.162
 4  0.071    1.3   0.139    6.9   0.047    0.6  | -0.319 -0.176 -0.289 | -0.052 -0.081  0.007
 5  0.071    2.3   0.066    1.6   0.046    0.1  | -0.316 -0.223 -0.155 |  0.067 -0.118 -0.057
 6  0.149    5.9   0.033   -0.8   0.031   -0.8  | -0.409 -0.294 -0.254 |  0.059 -0.014 -0.096
 7  0.139    7.4   0.065    1.7   0.085    3.2  | -0.328 -0.340 -0.293 |  0.189 -0.019  0.160
 8  0.181    6.7   0.034   -0.6   0.039   -0.3  | -0.255 -0.126 -0.252 |  0.129 -0.170  0.024
 9  0.050   -0.2   0.053    0.6   0.064    1.1  | -0.221 -0.164 -0.249 | -0.077 -0.055 -0.143
10  0.309   15.8   0.066    1.1   0.152    4.4  | -0.203 -0.186 -0.306 |  0.052  0.059 -0.067
11  0.118    2.8   0.209    9.6   0.166    4.4  | -0.180 -0.045 -0.269 | -0.222 -0.120 -0.075
12  0.544   25.8   0.211    6.8   0.210    4.8  | -0.205 -0.035 -0.029 | -0.112 -0.110 -0.042
13  0.316   14.7   0.159    4.6   0.154    5.9  | -0.063 -0.199 -0.127 | -0.066 -0.066 -0.120
14  0.230   10.0   0.101    2.5   0.106    3.6  |  0.110  0.119 -0.009 | -0.247 -0.230 -0.115
```

</details>

### Turn 23 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cosm(R):
    a = R/np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12)
    return a@a.T
for i in range(15):
    for n in 'hwt':
        R = W[f'blocks.{i}.attn.rel_pos_{n}'].astype(np.float64)
        L = (np.linalg.norm(R,axis=1) > 1e-2).sum()
        C = cosm(R[:L])
        lags = [np.diag(C, k).mean() for k in range(1, min(L, 13))]
        print(i, n, L, np.array(lags))
```

<details><summary>Sandbox output of code run 23 (3,626 characters)</summary>

```
0 h 104 [-0.04  0.24 -0.05  0.23 -0.07  0.2  -0.07  0.22 -0.07  0.17 -0.08  0.15]
0 w 104 [-0.05  0.18 -0.05  0.17 -0.06  0.16 -0.06  0.16 -0.08  0.12 -0.05  0.1 ]
0 t 15 [ 0.2  -0.02 -0.02 -0.13 -0.09 -0.07 -0.06 -0.04 -0.08 -0.13 -0.1  -0.1 ]
1 h 54 [ 0.4   0.52  0.28  0.33  0.15  0.17  0.05  0.06 -0.03 -0.05 -0.1  -0.11]
1 w 54 [ 0.36  0.4   0.21  0.21  0.12  0.1   0.03  0.02 -0.02 -0.04 -0.06 -0.1 ]
1 t 15 [0.51 0.31 0.23 0.16 0.16 0.15 0.2  0.42 0.5  0.45 0.51 0.54]
2 h 52 [ 0.2   0.57  0.07  0.53 -0.03  0.3  -0.11  0.25 -0.16  0.1  -0.22  0.06]
2 w 52 [ 0.17  0.5   0.06  0.5  -0.05  0.23 -0.14  0.2  -0.2   0.05 -0.26  0.04]
2 t 15 [ 0.37  0.16  0.09 -0.   -0.01 -0.03  0.03  0.11  0.09  0.21  0.31  0.22]
3 h 27 [0.74 0.57 0.42 0.32 0.23 0.16 0.11 0.07 0.03 0.02 0.05 0.12]
3 w 27 [ 0.71  0.51  0.34  0.2   0.1   0.01 -0.04 -0.05 -0.02  0.    0.02  0.04]
3 t 15 [ 0.52  0.33  0.11 -0.03 -0.09 -0.13  0.02  0.21  0.36  0.41  0.42  0.42]
4 h 26 [ 0.55  0.56  0.23  0.19 -0.07 -0.13 -0.31 -0.33 -0.35 -0.34 -0.22 -0.13]
4 w 26 [ 0.65  0.54  0.27  0.14 -0.08 -0.19 -0.35 -0.39 -0.46 -0.38 -0.29 -0.09]
4 t 15 [0.55 0.28 0.14 0.06 0.02 0.12 0.32 0.58 0.64 0.61 0.49 0.46]
5 h 26 [ 0.77  0.65  0.42  0.27  0.08 -0.04 -0.19 -0.26 -0.32 -0.31 -0.27 -0.15]
5 w 26 [ 0.67  0.53  0.25  0.14 -0.   -0.03 -0.15 -0.14 -0.19 -0.13 -0.12  0.01]
5 t 15 [ 0.56  0.25  0.01 -0.19 -0.32 -0.24 -0.01  0.12  0.21  0.22  0.16  0.17]
6 h 26 [ 0.74  0.56  0.32  0.14  0.   -0.13 -0.23 -0.34 -0.4  -0.44 -0.4  -0.3 ]
6 w 26 [ 0.73  0.53  0.3   0.12 -0.03 -0.17 -0.27 -0.36 -0.4  -0.43 -0.43 -0.37]
6 t 15 [ 0.41  0.15 -0.03 -0.23 -0.26 -0.16  0.07  0.21  0.3   0.24  0.23  0.17]
7 h 26 [ 0.78  0.61  0.4   0.21  0.04 -0.12 -0.24 -0.34 -0.38 -0.38 -0.33 -0.27]
7 w 26 [ 0.79  0.58  0.32  0.11 -0.05 -0.18 -0.27 -0.32 -0.31 -0.26 -0.2  -0.15]
7 t 15 [ 0.64  0.29  0.08 -0.01 -0.04  0.    0.2   0.53  0.67  0.71  0.72  0.69]
8 h 26 [ 0.77  0.6   0.37  0.22  0.05 -0.08 -0.2  -0.25 -0.33 -0.36 -0.42 -0.41]
8 w 26 [ 0.76  0.58  0.32  0.13 -0.05 -0.17 -0.27 -0.32 -0.34 -0.3  -0.27 -0.23]
8 t 15 [ 0.57  0.24  0.02 -0.16 -0.26 -0.25 -0.12  0.11  0.31  0.37  0.42  0.4 ]
9 h 26 [ 0.68  0.5   0.28  0.13 -0.01 -0.16 -0.25 -0.35 -0.36 -0.37 -0.31 -0.25]
9 w 26 [ 0.7   0.52  0.28  0.11  0.   -0.1  -0.15 -0.21 -0.21 -0.24 -0.23 -0.26]
9 t 15 [ 0.67  0.38  0.08 -0.14 -0.32 -0.48 -0.44 -0.29  0.02  0.2   0.3   0.41]
10 h 26 [ 0.68  0.54  0.33  0.21  0.06 -0.06 -0.18 -0.22 -0.26 -0.27 -0.26 -0.24]
10 w 26 [ 0.63  0.54  0.29  0.18 -0.01 -0.08 -0.19 -0.2  -0.3  -0.29 -0.35 -0.3 ]
10 t 15 [ 0.53  0.26  0.07 -0.06 -0.2  -0.24 -0.16 -0.08  0.04  0.16  0.29  0.26]
11 h 26 [ 0.48  0.37  0.13  0.04 -0.02 -0.1  -0.12 -0.18 -0.15 -0.2  -0.18 -0.17]
11 w 26 [ 0.68  0.53  0.31  0.13 -0.   -0.16 -0.2  -0.32 -0.35 -0.41 -0.41 -0.41]
11 t 15 [ 0.38  0.14 -0.09 -0.14 -0.19 -0.15  0.    0.1   0.21  0.29  0.29  0.27]
12 h 26 [ 0.4   0.21  0.07 -0.03 -0.09 -0.2  -0.18 -0.22 -0.18 -0.2  -0.13 -0.05]
12 w 26 [ 0.44  0.29  0.15  0.   -0.08 -0.22 -0.17 -0.23 -0.2  -0.25 -0.19 -0.18]
12 t 15 [ 0.17  0.06 -0.04 -0.11 -0.15 -0.26  0.12 -0.02  0.02  0.13  0.12  0.09]
13 h 26 [ 0.32  0.25  0.02 -0.04 -0.07 -0.13 -0.05 -0.12 -0.05 -0.12 -0.11 -0.07]
13 w 26 [ 0.39  0.27  0.1  -0.01 -0.04 -0.17 -0.14 -0.22 -0.16 -0.15 -0.16 -0.1 ]
13 t 15 [ 0.28  0.06 -0.05 -0.18 -0.35 -0.23 -0.08 -0.06  0.02  0.13  0.16  0.02]
14 h 26 [ 0.6   0.52  0.34  0.26  0.11  0.   -0.15 -0.28 -0.4  -0.44 -0.48 -0.47]
14 w 26 [ 0.54  0.46  0.22  0.15 -0.03 -0.12 -0.25 -0.32 -0.37 -0.36 -0.3  -0.28]
14 t 15 [ 0.29  0.11 -0.13 -0.3  -0.27 -0.23 -0.05 -0.05  0.06  0.14  0.03  0.18]
```

</details>

### Turn 24 · model

```python
import numpy as np, itertools
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def cosm(R):
    a = R/np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12)
    return a@a.T
G = {i: cosm(W[f'blocks.{i}.attn.rel_pos_t'].astype(np.float64)) for i in range(15)}
iu = np.triu_indices(15, 1)
def score(Gm, T): return np.corrcoef(Gm[iu], T[iu])[0,1]
for b in range(1, 15):
    others = [j for j in range(3, 15) if j != b]
    T = np.mean([G[j] for j in others], axis=0)
    T = (T + T[::-1, ::-1])/2  # symmetrize template? keep both
    base = score(G[b], T)
    best = []
    for i, j in itertools.combinations(range(15), 2):
        perm = np.arange(15); perm[i], perm[j] = j, i
        best.append((score(G[b][np.ix_(perm, perm)], T), ('swap', i, j)))
    for s in range(1, 15):
        perm = np.roll(np.arange(15), s)
        best.append((score(G[b][np.ix_(perm, perm)], T), ('roll', s)))
    best.sort(reverse=True)
    print(b, 'base %.3f' % base, 'best alt:', [(round(x,3), y) for x, y in best[:3]])
print('row norms t by block')
for b in range(15):
    print(b, np.linalg.norm(W[f'blocks.{b}.attn.rel_pos_t'], axis=1))
```

<details><summary>Sandbox output of code run 24 (3,140 characters)</summary>

```
1 base 0.786 best alt: [(np.float64(0.79), ('swap', 9, 13)), (np.float64(0.789), ('swap', 3, 5)), (np.float64(0.787), ('swap', 4, 5))]
2 base 0.817 best alt: [(np.float64(0.825), ('swap', 9, 11)), (np.float64(0.823), ('swap', 9, 10)), (np.float64(0.818), ('swap', 0, 14))]
3 base 0.936 best alt: [(np.float64(0.935), ('swap', 12, 13)), (np.float64(0.934), ('swap', 2, 3)), (np.float64(0.933), ('swap', 1, 2))]
4 base 0.840 best alt: [(np.float64(0.846), ('swap', 1, 9)), (np.float64(0.844), ('swap', 3, 13)), (np.float64(0.844), ('swap', 4, 13))]
5 base 0.914 best alt: [(np.float64(0.911), ('swap', 2, 3)), (np.float64(0.91), ('swap', 11, 12)), (np.float64(0.908), ('swap', 1, 2))]
6 base 0.872 best alt: [(np.float64(0.871), ('swap', 12, 13)), (np.float64(0.865), ('swap', 2, 3)), (np.float64(0.865), ('swap', 11, 12))]
7 base 0.901 best alt: [(np.float64(0.904), ('swap', 2, 11)), (np.float64(0.903), ('swap', 2, 12)), (np.float64(0.903), ('swap', 2, 10))]
8 base 0.949 best alt: [(np.float64(0.95), ('swap', 2, 3)), (np.float64(0.949), ('swap', 11, 12)), (np.float64(0.946), ('swap', 0, 1))]
9 base 0.823 best alt: [(np.float64(0.829), ('swap', 13, 14)), (np.float64(0.824), ('swap', 12, 14)), (np.float64(0.823), ('swap', 1, 2))]
10 base 0.885 best alt: [(np.float64(0.884), ('swap', 12, 13)), (np.float64(0.883), ('swap', 1, 2)), (np.float64(0.882), ('swap', 2, 3))]
11 base 0.796 best alt: [(np.float64(0.805), ('swap', 1, 11)), (np.float64(0.798), ('swap', 1, 12)), (np.float64(0.798), ('swap', 12, 13))]
12 base 0.655 best alt: [(np.float64(0.751), ('swap', 6, 14)), (np.float64(0.705), ('swap', 8, 14)), (np.float64(0.66), ('swap', 12, 13))]
13 base 0.792 best alt: [(np.float64(0.793), ('swap', 0, 14)), (np.float64(0.789), ('swap', 11, 12)), (np.float64(0.788), ('swap', 2, 3))]
14 base 0.764 best alt: [(np.float64(0.778), ('swap', 1, 9)), (np.float64(0.771), ('swap', 1, 12)), (np.float64(0.767), ('swap', 1, 10))]
row norms t by block
0 [0.6  0.55 0.43 0.45 0.41 0.37 0.59 0.41 0.31 0.37 0.29 0.33 0.35 0.43 0.45]
1 [1.03 0.76 0.8  0.96 0.93 1.09 0.75 1.48 0.64 0.99 1.01 0.91 0.83 0.95 1.2 ]
2 [0.81 0.72 0.71 0.6  0.6  0.65 0.67 1.25 0.71 0.69 0.58 0.61 0.65 0.78 0.71]
3 [0.79 0.78 0.92 1.07 1.   1.23 1.32 2.37 1.11 1.2  0.99 0.97 0.92 0.88 0.82]
4 [0.86 0.97 0.88 0.98 0.93 1.2  1.32 2.01 1.19 1.21 0.96 1.13 0.96 0.96 0.73]
5 [0.98 0.98 1.12 0.95 1.12 1.24 1.67 2.17 1.57 1.26 1.03 1.07 1.13 0.85 0.73]
6 [0.77 0.86 0.87 0.85 0.88 1.05 1.61 1.69 1.55 0.99 0.79 0.81 0.83 0.78 0.7 ]
7 [1.12 1.32 1.34 1.32 1.15 1.2  1.45 1.7  1.56 1.18 1.2  1.35 1.32 1.41 1.21]
8 [0.8  0.83 0.9  0.86 0.86 1.11 1.3  1.44 1.18 0.88 0.89 0.92 0.95 0.97 0.89]
9 [1.   1.08 1.05 1.05 1.06 0.92 1.06 1.5  0.99 1.05 1.07 1.15 1.13 1.07 1.09]
10 [1.08 1.01 0.96 0.97 0.93 0.86 0.99 1.26 0.79 0.78 0.78 0.87 1.03 0.99 0.96]
11 [0.76 0.73 0.68 0.55 0.65 0.72 0.95 1.56 0.94 0.69 0.69 0.72 0.71 0.94 0.59]
12 [1.22 0.89 0.9  0.84 0.87 0.85 0.93 1.14 0.71 0.68 0.71 0.64 0.79 0.87 1.05]
13 [0.82 0.83 0.73 0.73 0.57 0.69 1.01 1.29 0.94 0.77 0.72 0.73 0.83 0.83 0.97]
14 [0.96 0.78 0.78 0.84 0.75 0.84 0.91 1.48 0.96 0.76 0.76 0.73 0.94 0.98 0.88]
```

</details>

### Turn 25 · model

```python
import numpy as np
from scipy import stats
np.set_printoptions(linewidth=250, precision=4, suppress=True)
k = W['blocks.15.attn.pool_q.pool.weight'][:,0]
print('outer exact zero:', np.abs(k[:,0]).max(), np.abs(k[:,2]).max())
c = k[:,1].ravel().astype(np.float64)
s = c.std()
print('n', c.size, 'mean', c.mean(), 'std', s, 'max/std', c.max()/s, 'min/std', c.min()/s, 'kurtosis', stats.kurtosis(c, fisher=False), 'skew', stats.skew(c))
# candidates
rng = np.random.RandomState(0)
def ih_cdf_factory(n):
    # empirical cdf from large sample of sum of n uniforms(-1,1), normalized to unit std
    x = rng.uniform(-1,1,size=(2000000,n)).sum(1); x /= x.std(); x.sort()
    return lambda v: np.searchsorted(x, v)/x.size
z = c/s
for name, cdf in [('uniform', lambda v: stats.uniform(-np.sqrt(3), 2*np.sqrt(3)).cdf(v)), ('IH2', ih_cdf_factory(2)), ('IH3', ih_cdf_factory(3)), ('IH4', ih_cdf_factory(4)), ('gauss', stats.norm.cdf)]:
    print(name, stats.kstest(z, cdf))
print('quantiles of |z|: ', np.percentile(np.abs(z), [50, 75, 90, 95, 99, 99.9]))
x = rng.uniform(-1,1,size=(2000000,3)).sum(1); x/=x.std()
print('IH3 quantiles |z|:', np.percentile(np.abs(x), [50, 75, 90, 95, 99, 99.9]), 'kurt', stats.kurtosis(x, fisher=False))
print('gauss            :', stats.halfnorm.ppf([.5,.75,.9,.95,.99,.999]))
print('uniform          :', np.sqrt(3)*np.array([.5,.75,.9,.95,.99,.999]))
# per-position std in the 3x3
print('per-position std (3x3):', k[:,1].std(0))
# dead rel_pos
for n in ['blocks.15.attn.rel_pos_h','blocks.15.attn.rel_pos_w','blocks.15.attn.rel_pos_t']:
    r = W[n].ravel().astype(np.float64)
    print(n, 'std', r.std(), 'kurt', stats.kurtosis(r, fisher=False), 'max/std', np.abs(r).max()/r.std(), 'KS gauss', stats.kstest(r/r.std(), stats.norm.cdf).pvalue)
# unused rows
r = np.concatenate([W[f'blocks.{i}.attn.rel_pos_{n}'][-1] for i in range(4,15) for n in 'hw']).astype(np.float64)
print('unused rows: std', r.std(), 'kurt', stats.kurtosis(r, fisher=False), 'max/std', np.abs(r).max()/r.std())
for i in [0,1,2,4,9,14]:
    for n in 'hw':
        R = W[f'blocks.{i}.attn.rel_pos_{n}']; rn = np.linalg.norm(R,axis=1); dead = R[rn<1e-2]
        print(i, n, 'dead rows std', dead.std(), dead.shape)
```

<details><summary>Sandbox output of code run 25 (2,423 characters)</summary>

```
outer exact zero: 0.0 0.0
n 864 mean 1.348981964750035e-06 std 0.00010039550339169754 max/std 2.7646146380046077 min/std -2.3543842970299753 kurtosis 2.4505635711235283 skew 0.014611333562129519
uniform KstestResult(statistic=np.float64(0.05515914970156044), pvalue=np.float64(0.010018148414378928), statistic_location=np.float64(-0.6428734892586588), statistic_sign=np.int8(-1))
IH2 KstestResult(statistic=np.float64(0.02620348148148155), pvalue=np.float64(0.5839455590024432), statistic_location=np.float64(0.5557747451628777), statistic_sign=np.int8(-1))
IH3 KstestResult(statistic=np.float64(0.026211981481481517), pvalue=np.float64(0.5835302061997738), statistic_location=np.float64(0.5557747451628777), statistic_sign=np.int8(-1))
IH4 KstestResult(statistic=np.float64(0.02977448148148154), pvalue=np.float64(0.41977166386384135), statistic_location=np.float64(0.5557747451628777), statistic_sign=np.int8(-1))
gauss KstestResult(statistic=np.float64(0.036049055402048835), pvalue=np.float64(0.2064586639228274), statistic_location=np.float64(0.5557747451628777), statistic_sign=np.int8(-1))
quantiles of |z|:  [0.7218 1.2072 1.6486 1.8718 2.2544 2.6295]
IH3 quantiles |z|: [0.7055 1.1828 1.6618 1.9378 2.3766 2.7075] kurt 2.5974786350112122
gauss            : [0.6745 1.1503 1.6449 1.96   2.5758 3.2905]
uniform          : [0.866  1.299  1.5588 1.6454 1.7147 1.7303]
per-position std (3x3): [[0.0001 0.0001 0.0001]
 [0.0001 0.0001 0.0001]
 [0.0001 0.0001 0.0001]]
blocks.15.attn.rel_pos_h std 1.0344723263696134e-05 kurt 2.938132409058996 max/std 3.6525327772437137 KS gauss 0.9400570099542042
blocks.15.attn.rel_pos_w std 1.0378732917858558e-05 kurt 3.181705963995662 max/std 4.09448138768259 KS gauss 0.8640302163761684
blocks.15.attn.rel_pos_t std 1.0392811690618462e-05 kurt 3.097529812627598 max/std 3.88419469736979 KS gauss 0.9665814835674246
unused rows: std 1.023374637715745e-05 kurt 2.9792869983278862 max/std 3.6546869864348093
0 h dead rows std 1.0217062e-05 (7, 96)
0 w dead rows std 1.054754e-05 (7, 96)
1 h dead rows std 1.0214299e-05 (1, 96)
1 w dead rows std 1.0104726e-05 (1, 96)
2 h dead rows std 9.472162e-06 (3, 96)
2 w dead rows std 1.00364e-05 (3, 96)
4 h dead rows std 1.1799718e-05 (1, 96)
4 w dead rows std 1.01076785e-05 (1, 96)
9 h dead rows std 9.5251735e-06 (1, 96)
9 w dead rows std 1.1766259e-05 (1, 96)
14 h dead rows std 9.615724e-06 (1, 96)
14 w dead rows std 9.927533e-06 (1, 96)
```

</details>

### Turn 26 · model

```python
import numpy as np
from scipy import stats
from collections import defaultdict
np.set_printoptions(linewidth=250, precision=3, suppress=True)
fam = defaultdict(list)
for n in W:
    if n.startswith('blocks.'):
        parts = n.split('.'); fam['.'.join(parts[2:])].append((int(parts[1]), n))
for f, lst in fam.items():
    print('==', f)
    for b, n in sorted(lst):
        x = W[n].astype(np.float64).ravel()
        if 'pool.weight' in f:
            x = W[n][:,0,1].astype(np.float64).ravel()
        print(f'  {b:2d} mean {x.mean():8.4f} std {x.std():7.4f} skew {stats.skew(x):6.2f} kurt {stats.kurtosis(x, fisher=False):7.2f} med|x| {np.median(np.abs(x)):7.4f} absmax {np.abs(x).max():6.3f} neg {np.mean(x<0):.3f}')
```

<details><summary>Sandbox output of code run 26 (20,033 characters)</summary>

```
== norm1.weight
   0 mean   0.9542 std  0.4671 skew   0.25 kurt    2.66 med|x|  0.9089 absmax  2.123 neg 0.021
   1 mean   1.7033 std  0.5696 skew  -0.39 kurt    2.80 med|x|  1.7614 absmax  2.815 neg 0.000
   2 mean   0.9771 std  0.3148 skew   0.45 kurt    3.96 med|x|  0.9654 absmax  2.268 neg 0.000
   3 mean   1.2570 std  0.3285 skew   0.96 kurt    4.98 med|x|  1.2022 absmax  2.430 neg 0.000
   4 mean   1.0599 std  0.3451 skew   0.28 kurt    7.69 med|x|  1.0886 absmax  3.297 neg 0.005
   5 mean   1.0989 std  0.2703 skew   1.04 kurt   16.48 med|x|  1.1004 absmax  3.385 neg 0.000
   6 mean   1.1379 std  0.2985 skew  -0.16 kurt    4.18 med|x|  1.1445 absmax  2.140 neg 0.000
   7 mean   1.1209 std  0.3265 skew   0.23 kurt    4.85 med|x|  1.1138 absmax  2.392 neg 0.000
   8 mean   1.1694 std  0.2935 skew  -0.08 kurt    5.22 med|x|  1.1764 absmax  2.378 neg 0.000
   9 mean   1.1754 std  0.2661 skew  -0.84 kurt    4.91 med|x|  1.1999 absmax  1.856 neg 0.000
  10 mean   1.2153 std  0.2632 skew  -1.37 kurt    6.47 med|x|  1.2595 absmax  1.842 neg 0.003
  11 mean   1.2083 std  0.2677 skew  -1.02 kurt    5.44 med|x|  1.2258 absmax  1.991 neg 0.000
  12 mean   1.2221 std  0.2491 skew  -1.57 kurt    6.96 med|x|  1.2720 absmax  1.739 neg 0.000
  13 mean   1.2257 std  0.2323 skew  -1.62 kurt    7.09 med|x|  1.2624 absmax  1.674 neg 0.000
  14 mean   1.2186 std  0.1620 skew  -2.01 kurt   11.85 med|x|  1.2348 absmax  1.586 neg 0.000
  15 mean   1.0273 std  0.4378 skew  -0.29 kurt    2.85 med|x|  1.0499 absmax  2.380 neg 0.012
== norm1.bias
   0 mean   0.0366 std  0.4308 skew   0.21 kurt    2.24 med|x|  0.3449 absmax  1.148 neg 0.479
   1 mean   0.0178 std  0.8630 skew  -0.01 kurt    2.43 med|x|  0.6110 absmax  1.925 neg 0.448
   2 mean   0.0264 std  0.3383 skew   1.20 kurt    8.89 med|x|  0.1927 absmax  2.053 neg 0.469
   3 mean  -0.0104 std  0.4003 skew   0.32 kurt    5.85 med|x|  0.2377 absmax  1.697 neg 0.557
   4 mean   0.0434 std  0.2530 skew  -0.88 kurt   10.69 med|x|  0.1478 absmax  1.819 neg 0.422
   5 mean   0.0356 std  0.2280 skew  -1.15 kurt   12.20 med|x|  0.1310 absmax  1.651 neg 0.427
   6 mean   0.0344 std  0.1934 skew  -1.28 kurt   13.90 med|x|  0.1025 absmax  1.403 neg 0.401
   7 mean   0.0348 std  0.1651 skew  -0.86 kurt   10.88 med|x|  0.0896 absmax  1.004 neg 0.388
   8 mean   0.0383 std  0.1711 skew  -1.65 kurt   16.79 med|x|  0.0933 absmax  1.346 neg 0.372
   9 mean   0.0394 std  0.1840 skew  -3.58 kurt   41.90 med|x|  0.0909 absmax  1.995 neg 0.391
  10 mean   0.0468 std  0.1683 skew  -2.25 kurt   24.77 med|x|  0.0985 absmax  1.574 neg 0.359
  11 mean   0.0472 std  0.1918 skew  -3.83 kurt   44.92 med|x|  0.0994 absmax  2.108 neg 0.341
  12 mean   0.0499 std  0.1925 skew  -3.91 kurt   46.18 med|x|  0.1095 absmax  2.152 neg 0.339
  13 mean   0.0449 std  0.2345 skew  -4.98 kurt   52.47 med|x|  0.1162 absmax  2.519 neg 0.357
  14 mean   0.0409 std  0.2625 skew  -4.71 kurt   52.49 med|x|  0.1274 absmax  2.992 neg 0.383
  15 mean   0.0394 std  0.2632 skew   0.69 kurt   10.83 med|x|  0.1420 absmax  2.256 neg 0.441
== norm2.weight
   0 mean   1.3661 std  0.5175 skew   0.15 kurt    3.81 med|x|  1.3905 absmax  2.935 neg 0.000
   1 mean   0.8963 std  0.2352 skew  -0.62 kurt    4.72 med|x|  0.8948 absmax  1.410 neg 0.005
   2 mean   0.8369 std  0.2409 skew   0.02 kurt    2.71 med|x|  0.8290 absmax  1.395 neg 0.000
   3 mean   0.5709 std  0.2130 skew  -1.04 kurt    4.17 med|x|  0.5995 absmax  0.985 neg 0.026
   4 mean   0.6433 std  0.1726 skew  -1.92 kurt    7.74 med|x|  0.6736 absmax  1.108 neg 0.013
   5 mean   0.6864 std  0.1629 skew  -2.27 kurt   10.34 med|x|  0.7168 absmax  1.166 neg 0.010
   6 mean   0.7389 std  0.1619 skew  -2.16 kurt   10.89 med|x|  0.7585 absmax  1.189 neg 0.005
   7 mean   0.7921 std  0.1606 skew  -1.59 kurt   10.96 med|x|  0.8064 absmax  1.353 neg 0.005
   8 mean   0.8717 std  0.1926 skew  -1.17 kurt    9.92 med|x|  0.8850 absmax  1.562 neg 0.005
   9 mean   0.9518 std  0.2230 skew  -1.07 kurt    9.52 med|x|  0.9640 absmax  1.828 neg 0.005
  10 mean   1.1471 std  0.2679 skew  -1.09 kurt    9.54 med|x|  1.1484 absmax  2.153 neg 0.008
  11 mean   1.1775 std  0.2710 skew  -1.21 kurt   10.11 med|x|  1.1873 absmax  2.292 neg 0.008
  12 mean   1.1819 std  0.2579 skew  -1.82 kurt   11.41 med|x|  1.2047 absmax  2.072 neg 0.008
  13 mean   1.1696 std  0.2516 skew  -2.10 kurt   11.77 med|x|  1.1918 absmax  1.819 neg 0.005
  14 mean   0.2953 std  0.2139 skew  -0.20 kurt    1.77 med|x|  0.3377 absmax  0.741 neg 0.120
  15 mean   0.3019 std  0.1924 skew  -0.40 kurt    2.03 med|x|  0.3473 absmax  0.802 neg 0.103
== norm2.bias
   0 mean   0.0075 std  0.3215 skew  -0.09 kurt    2.94 med|x|  0.2141 absmax  0.882 neg 0.479
   1 mean   0.1252 std  0.2715 skew   0.56 kurt    4.30 med|x|  0.1789 absmax  1.327 neg 0.344
   2 mean   0.0367 std  0.2379 skew   1.31 kurt    9.62 med|x|  0.1456 absmax  1.503 neg 0.469
   3 mean   0.1088 std  0.1357 skew  -0.34 kurt    6.31 med|x|  0.1090 absmax  0.714 neg 0.180
   4 mean   0.0959 std  0.1571 skew  -0.29 kurt    5.81 med|x|  0.1081 absmax  0.796 neg 0.260
   5 mean   0.0822 std  0.1760 skew  -0.01 kurt    5.73 med|x|  0.1064 absmax  0.838 neg 0.305
   6 mean   0.0742 std  0.1872 skew  -0.15 kurt    4.32 med|x|  0.1285 absmax  0.841 neg 0.344
   7 mean   0.0628 std  0.2007 skew  -0.54 kurt    6.39 med|x|  0.1306 absmax  1.182 neg 0.370
   8 mean   0.0542 std  0.2272 skew  -0.31 kurt    4.78 med|x|  0.1466 absmax  1.165 neg 0.388
   9 mean   0.0579 std  0.2327 skew  -0.06 kurt    3.22 med|x|  0.1704 absmax  0.835 neg 0.424
  10 mean   0.0641 std  0.3288 skew  -0.41 kurt    3.89 med|x|  0.2343 absmax  1.494 neg 0.393
  11 mean   0.0598 std  0.3101 skew  -0.28 kurt    3.35 med|x|  0.2204 absmax  1.125 neg 0.398
  12 mean   0.0663 std  0.2897 skew  -0.17 kurt    3.01 med|x|  0.2080 absmax  0.888 neg 0.393
  13 mean   0.0684 std  0.2860 skew  -0.43 kurt    4.48 med|x|  0.1742 absmax  1.326 neg 0.391
  14 mean   0.0281 std  0.1902 skew   0.57 kurt    5.42 med|x|  0.0930 absmax  1.180 neg 0.457
  15 mean   0.0485 std  0.1455 skew   0.73 kurt    7.46 med|x|  0.0793 absmax  1.184 neg 0.414
== attn.rel_pos_h
   0 mean   0.0010 std  0.0630 skew   0.05 kurt    5.70 med|x|  0.0352 absmax  0.508 neg 0.496
   1 mean   0.0010 std  0.0781 skew   0.03 kurt    4.03 med|x|  0.0496 absmax  0.390 neg 0.495
   2 mean  -0.0054 std  0.0876 skew  -0.05 kurt    4.75 med|x|  0.0503 absmax  0.457 neg 0.533
   3 mean  -0.0047 std  0.1602 skew   0.17 kurt    3.50 med|x|  0.0967 absmax  0.616 neg 0.516
   4 mean   0.0026 std  0.1111 skew  -0.07 kurt    5.81 med|x|  0.0573 absmax  0.633 neg 0.484
   5 mean   0.0178 std  0.1551 skew  -0.41 kurt    5.51 med|x|  0.0853 absmax  0.822 neg 0.434
   6 mean  -0.0024 std  0.1417 skew   0.09 kurt    5.41 med|x|  0.0718 absmax  0.690 neg 0.505
   7 mean  -0.0072 std  0.1419 skew  -0.10 kurt    5.69 med|x|  0.0716 absmax  0.748 neg 0.523
   8 mean  -0.0145 std  0.1380 skew   0.09 kurt    4.34 med|x|  0.0754 absmax  0.553 neg 0.553
   9 mean   0.0039 std  0.1202 skew  -0.12 kurt    4.05 med|x|  0.0697 absmax  0.633 neg 0.471
  10 mean  -0.0024 std  0.1315 skew  -0.01 kurt    5.39 med|x|  0.0756 absmax  0.771 neg 0.507
  11 mean   0.0027 std  0.0882 skew  -0.05 kurt    6.27 med|x|  0.0524 absmax  0.592 neg 0.493
  12 mean   0.0014 std  0.0929 skew   0.07 kurt    4.08 med|x|  0.0575 absmax  0.499 neg 0.503
  13 mean  -0.0058 std  0.0889 skew   0.10 kurt    3.37 med|x|  0.0557 absmax  0.326 neg 0.535
  14 mean  -0.0000 std  0.0994 skew  -0.17 kurt    6.83 med|x|  0.0497 absmax  0.553 neg 0.496
  15 mean  -0.0000 std  0.0000 skew   0.13 kurt    2.94 med|x|  0.0000 absmax  0.000 neg 0.510
== attn.rel_pos_w
   0 mean   0.0002 std  0.0632 skew   0.01 kurt    8.11 med|x|  0.0349 absmax  0.614 neg 0.497
   1 mean   0.0009 std  0.0704 skew   0.07 kurt    3.78 med|x|  0.0438 absmax  0.369 neg 0.496
   2 mean  -0.0046 std  0.0804 skew  -0.06 kurt    4.04 med|x|  0.0483 absmax  0.403 neg 0.527
   3 mean  -0.0117 std  0.1349 skew   0.00 kurt    5.40 med|x|  0.0789 absmax  0.749 neg 0.543
   4 mean  -0.0036 std  0.1063 skew   0.22 kurt    8.05 med|x|  0.0555 absmax  0.625 neg 0.517
   5 mean  -0.0008 std  0.1278 skew  -0.10 kurt    8.16 med|x|  0.0613 absmax  0.742 neg 0.489
   6 mean   0.0000 std  0.1399 skew  -0.17 kurt    7.58 med|x|  0.0597 absmax  0.756 neg 0.501
   7 mean  -0.0122 std  0.1478 skew  -0.24 kurt    6.68 med|x|  0.0742 absmax  0.856 neg 0.530
   8 mean  -0.0064 std  0.1341 skew   0.14 kurt    5.39 med|x|  0.0713 absmax  0.708 neg 0.529
   9 mean  -0.0034 std  0.1188 skew  -0.10 kurt    8.48 med|x|  0.0608 absmax  0.733 neg 0.517
  10 mean  -0.0020 std  0.1193 skew   0.25 kurt    7.89 med|x|  0.0631 absmax  0.709 neg 0.512
  11 mean   0.0149 std  0.1099 skew  -0.13 kurt    5.71 med|x|  0.0593 absmax  0.525 neg 0.426
  12 mean  -0.0019 std  0.0892 skew  -0.02 kurt    3.80 med|x|  0.0557 absmax  0.430 neg 0.502
  13 mean  -0.0016 std  0.0858 skew   0.03 kurt    3.72 med|x|  0.0536 absmax  0.371 neg 0.512
  14 mean  -0.0013 std  0.0973 skew   0.06 kurt    7.16 med|x|  0.0494 absmax  0.643 neg 0.508
  15 mean  -0.0000 std  0.0000 skew   0.04 kurt    3.18 med|x|  0.0000 absmax  0.000 neg 0.498
== attn.rel_pos_t
   0 mean  -0.0002 std  0.0441 skew   0.04 kurt    5.34 med|x|  0.0256 absmax  0.229 neg 0.499
   1 mean   0.0080 std  0.0993 skew   0.19 kurt    6.14 med|x|  0.0639 absmax  0.620 neg 0.464
   2 mean  -0.0065 std  0.0745 skew   0.03 kurt    4.90 med|x|  0.0402 absmax  0.359 neg 0.542
   3 mean  -0.0009 std  0.1178 skew   0.61 kurt   15.57 med|x|  0.0486 absmax  1.145 neg 0.509
   4 mean   0.0140 std  0.1139 skew   0.02 kurt   12.40 med|x|  0.0510 absmax  0.868 neg 0.446
   5 mean  -0.0088 std  0.1266 skew  -0.89 kurt   16.65 med|x|  0.0594 absmax  1.025 neg 0.552
   6 mean  -0.0075 std  0.1069 skew  -0.05 kurt   20.34 med|x|  0.0505 absmax  0.920 neg 0.551
   7 mean  -0.0140 std  0.1352 skew   0.75 kurt   14.98 med|x|  0.0647 absmax  1.066 neg 0.587
   8 mean   0.0053 std  0.1021 skew   0.40 kurt   10.20 med|x|  0.0555 absmax  0.767 neg 0.449
   9 mean  -0.0152 std  0.1103 skew   0.22 kurt    8.44 med|x|  0.0575 absmax  0.576 neg 0.601
  10 mean  -0.0021 std  0.0978 skew   0.12 kurt    8.52 med|x|  0.0497 absmax  0.711 neg 0.498
  11 mean   0.0028 std  0.0843 skew   0.00 kurt    6.49 med|x|  0.0483 absmax  0.578 neg 0.503
  12 mean  -0.0124 std  0.0896 skew  -0.13 kurt    3.84 med|x|  0.0573 absmax  0.387 neg 0.558
  13 mean  -0.0024 std  0.0864 skew   0.07 kurt    3.55 med|x|  0.0557 absmax  0.443 neg 0.515
  14 mean   0.0023 std  0.0926 skew  -0.04 kurt    6.05 med|x|  0.0531 absmax  0.550 neg 0.487
  15 mean  -0.0000 std  0.0000 skew   0.07 kurt    3.10 med|x|  0.0000 absmax  0.000 neg 0.507
== attn.qkv.weight
   0 mean   0.0003 std  0.0826 skew   0.04 kurt    3.83 med|x|  0.0504 absmax  0.533 neg 0.503
   1 mean  -0.0001 std  0.0825 skew   0.01 kurt    3.69 med|x|  0.0518 absmax  0.530 neg 0.502
   2 mean  -0.0001 std  0.0794 skew  -0.01 kurt    3.74 med|x|  0.0508 absmax  0.659 neg 0.499
   3 mean   0.0000 std  0.0799 skew  -0.00 kurt    3.56 med|x|  0.0517 absmax  0.670 neg 0.500
   4 mean  -0.0001 std  0.0782 skew   0.00 kurt    3.52 med|x|  0.0508 absmax  0.782 neg 0.501
   5 mean   0.0001 std  0.0781 skew  -0.00 kurt    3.29 med|x|  0.0513 absmax  0.640 neg 0.500
   6 mean  -0.0000 std  0.0795 skew  -0.01 kurt    3.35 med|x|  0.0523 absmax  0.906 neg 0.500
   7 mean   0.0001 std  0.0799 skew   0.00 kurt    3.24 med|x|  0.0530 absmax  0.663 neg 0.500
   8 mean  -0.0001 std  0.0800 skew   0.00 kurt    3.21 med|x|  0.0530 absmax  0.627 neg 0.500
   9 mean   0.0000 std  0.0794 skew  -0.01 kurt    3.17 med|x|  0.0529 absmax  0.685 neg 0.499
  10 mean   0.0000 std  0.0792 skew  -0.01 kurt    3.17 med|x|  0.0528 absmax  0.587 neg 0.500
  11 mean   0.0000 std  0.0794 skew   0.00 kurt    3.25 med|x|  0.0529 absmax  0.821 neg 0.500
  12 mean   0.0001 std  0.0795 skew  -0.02 kurt    3.25 med|x|  0.0532 absmax  0.919 neg 0.499
  13 mean  -0.0000 std  0.0803 skew   0.01 kurt    3.31 med|x|  0.0536 absmax  0.875 neg 0.500
  14 mean   0.0000 std  0.0806 skew  -0.00 kurt    3.30 med|x|  0.0535 absmax  0.777 neg 0.499
  15 mean   0.0001 std  0.0792 skew  -0.00 kurt    3.16 med|x|  0.0526 absmax  0.519 neg 0.500
== attn.qkv.bias
   0 mean   0.0066 std  0.3877 skew   0.70 kurt   32.86 med|x|  0.0374 absmax  3.000 neg 0.493
   1 mean  -0.0042 std  0.5216 skew   0.76 kurt   13.89 med|x|  0.1440 absmax  3.818 neg 0.516
   2 mean  -0.0096 std  0.5613 skew  -1.51 kurt   27.71 med|x|  0.1419 absmax  5.627 neg 0.509
   3 mean   0.0207 std  0.4683 skew   0.43 kurt   10.55 med|x|  0.1665 absmax  3.465 neg 0.482
   4 mean  -0.0156 std  0.5649 skew  -0.51 kurt   11.65 med|x|  0.1865 absmax  4.142 neg 0.498
   5 mean   0.0054 std  0.4596 skew   0.55 kurt   14.23 med|x|  0.1774 absmax  4.015 neg 0.494
   6 mean  -0.0082 std  0.5168 skew   0.01 kurt   10.33 med|x|  0.2013 absmax  3.570 neg 0.492
   7 mean  -0.0030 std  0.5679 skew   0.64 kurt   10.38 med|x|  0.1918 absmax  4.557 neg 0.520
   8 mean  -0.0141 std  0.4783 skew   0.69 kurt   12.15 med|x|  0.1627 absmax  3.320 neg 0.539
   9 mean   0.0053 std  0.3692 skew   0.88 kurt   15.19 med|x|  0.1317 absmax  2.758 neg 0.502
  10 mean  -0.0088 std  0.3276 skew   1.69 kurt   26.00 med|x|  0.1203 absmax  3.218 neg 0.533
  11 mean  -0.0030 std  0.3182 skew  -1.38 kurt   21.52 med|x|  0.1148 absmax  2.767 neg 0.507
  12 mean   0.0256 std  0.3071 skew   3.67 kurt   32.64 med|x|  0.0843 absmax  2.880 neg 0.504
  13 mean   0.0105 std  0.3682 skew   2.40 kurt   28.21 med|x|  0.1100 absmax  3.979 neg 0.492
  14 mean  -0.0240 std  0.4227 skew  -0.42 kurt    6.51 med|x|  0.1301 absmax  1.969 neg 0.507
  15 mean  -0.0041 std  0.7021 skew  -0.20 kurt    5.10 med|x|  0.3127 absmax  3.331 neg 0.485
== attn.project.0.weight
   0 mean   0.0002 std  0.0863 skew   0.07 kurt    3.73 med|x|  0.0546 absmax  0.626 neg 0.503
   1 mean  -0.0001 std  0.0764 skew  -0.29 kurt   11.72 med|x|  0.0439 absmax  1.344 neg 0.498
   2 mean   0.0001 std  0.0787 skew   0.06 kurt    8.18 med|x|  0.0479 absmax  1.312 neg 0.500
   3 mean   0.0000 std  0.0715 skew  -0.01 kurt    3.50 med|x|  0.0465 absmax  0.583 neg 0.500
   4 mean   0.0000 std  0.0735 skew   0.02 kurt    3.54 med|x|  0.0483 absmax  0.664 neg 0.499
   5 mean  -0.0000 std  0.0731 skew   0.00 kurt    3.47 med|x|  0.0478 absmax  0.573 neg 0.500
   6 mean  -0.0000 std  0.0746 skew  -0.00 kurt    3.62 med|x|  0.0488 absmax  0.879 neg 0.499
   7 mean  -0.0000 std  0.0743 skew  -0.00 kurt    3.34 med|x|  0.0492 absmax  0.608 neg 0.500
   8 mean  -0.0000 std  0.0743 skew  -0.02 kurt    3.72 med|x|  0.0491 absmax  0.829 neg 0.500
   9 mean  -0.0001 std  0.0752 skew   0.01 kurt    4.05 med|x|  0.0498 absmax  1.290 neg 0.500
  10 mean  -0.0000 std  0.0760 skew  -0.03 kurt    3.78 med|x|  0.0504 absmax  0.909 neg 0.500
  11 mean   0.0000 std  0.0762 skew   0.02 kurt    4.78 med|x|  0.0503 absmax  1.209 neg 0.501
  12 mean   0.0001 std  0.0797 skew   0.03 kurt    4.82 med|x|  0.0530 absmax  1.187 neg 0.500
  13 mean   0.0001 std  0.0814 skew   0.11 kurt    5.53 med|x|  0.0539 absmax  1.175 neg 0.500
  14 mean   0.0000 std  0.0730 skew  -0.00 kurt    4.33 med|x|  0.0485 absmax  1.369 neg 0.500
  15 mean   0.0000 std  0.0774 skew  -0.02 kurt    3.47 med|x|  0.0518 absmax  0.983 neg 0.500
== attn.project.0.bias
   0 mean   0.0091 std  0.7113 skew   0.08 kurt    5.32 med|x|  0.4122 absmax  2.652 neg 0.490
   1 mean   0.0185 std  0.2614 skew  -2.40 kurt   21.50 med|x|  0.1447 absmax  2.042 neg 0.458
   2 mean   0.0128 std  0.3448 skew  -2.49 kurt   25.16 med|x|  0.1812 absmax  2.813 neg 0.505
   3 mean  -0.0078 std  0.2150 skew   3.02 kurt   32.20 med|x|  0.1069 absmax  2.096 neg 0.518
   4 mean  -0.0005 std  0.1881 skew   3.80 kurt   46.19 med|x|  0.1048 absmax  2.154 neg 0.510
   5 mean  -0.0003 std  0.1479 skew   3.41 kurt   42.03 med|x|  0.0772 absmax  1.650 neg 0.500
   6 mean  -0.0023 std  0.1712 skew   0.91 kurt    8.67 med|x|  0.1164 absmax  1.216 neg 0.508
   7 mean  -0.0017 std  0.1722 skew   0.69 kurt    6.58 med|x|  0.1080 absmax  1.082 neg 0.536
   8 mean   0.0002 std  0.2012 skew   1.49 kurt   12.31 med|x|  0.1249 absmax  1.561 neg 0.490
   9 mean   0.0013 std  0.1933 skew   0.89 kurt    7.50 med|x|  0.1157 absmax  1.113 neg 0.513
  10 mean   0.0025 std  0.1718 skew   1.60 kurt   15.80 med|x|  0.0989 absmax  1.401 neg 0.479
  11 mean   0.0053 std  0.1791 skew   3.32 kurt   34.17 med|x|  0.0931 absmax  1.873 neg 0.505
  12 mean   0.0055 std  0.1792 skew   2.98 kurt   32.25 med|x|  0.1067 absmax  1.869 neg 0.500
  13 mean   0.0035 std  0.1905 skew   1.22 kurt   16.88 med|x|  0.0970 absmax  1.599 neg 0.505
  14 mean   0.0112 std  0.2950 skew -15.92 kurt  368.02 med|x|  0.1073 absmax  6.788 neg 0.432
  15 mean   0.0172 std  0.3044 skew -15.94 kurt  367.53 med|x|  0.1081 absmax  6.996 neg 0.435
== attn.pool_q.pool.weight
   0 mean  -0.0022 std  0.1505 skew   0.13 kurt    3.88 med|x|  0.0711 absmax  0.555 neg 0.521
   1 mean   0.0019 std  0.1295 skew  -0.12 kurt    3.19 med|x|  0.0817 absmax  0.462 neg 0.484
   2 mean   0.0051 std  0.1497 skew  -0.02 kurt    4.45 med|x|  0.0854 absmax  0.771 neg 0.484
   3 mean  -0.0002 std  0.1277 skew   0.09 kurt    2.65 med|x|  0.0935 absmax  0.365 neg 0.503
   4 mean   0.0067 std  0.1495 skew  -0.10 kurt    5.83 med|x|  0.0645 absmax  0.617 neg 0.461
   5 mean   0.0034 std  0.1358 skew   0.02 kurt    6.25 med|x|  0.0559 absmax  0.705 neg 0.481
   6 mean   0.0055 std  0.1484 skew   0.04 kurt    6.00 med|x|  0.0695 absmax  0.908 neg 0.490
   7 mean   0.0111 std  0.1377 skew   0.43 kurt    6.63 med|x|  0.0648 absmax  0.945 neg 0.457
   8 mean  -0.0019 std  0.1378 skew   0.12 kurt    5.36 med|x|  0.0692 absmax  0.818 neg 0.512
   9 mean  -0.0012 std  0.1373 skew  -0.03 kurt    4.10 med|x|  0.0762 absmax  0.626 neg 0.497
  10 mean   0.0080 std  0.1416 skew   0.24 kurt    5.07 med|x|  0.0833 absmax  0.833 neg 0.472
  11 mean  -0.0000 std  0.1557 skew   0.18 kurt    6.59 med|x|  0.0946 absmax  1.006 neg 0.507
  12 mean  -0.0102 std  0.1721 skew  -1.28 kurt   11.98 med|x|  0.1082 absmax  1.540 neg 0.500
  13 mean  -0.0105 std  0.1719 skew  -0.98 kurt    9.23 med|x|  0.0959 absmax  1.288 neg 0.529
  14 mean   0.0272 std  0.1549 skew   1.27 kurt   11.93 med|x|  0.0633 absmax  1.163 neg 0.435
  15 mean   0.0000 std  0.0001 skew   0.01 kurt    2.45 med|x|  0.0001 absmax  0.000 neg 0.501
== attn.pool_q.norm_act.0.weight
   0 mean   1.0686 std  0.4800 skew  -0.63 kurt    3.28 med|x|  1.0938 absmax  2.278 neg 0.021
   1 mean   0.3844 std  0.2380 skew  -0.34 kurt    2.08 med|x|  0.4225 absmax  0.863 neg 0.094
   2 mean   0.7991 std  0.3761 skew   0.54 kurt    2.91 med|x|  0.7974 absmax  1.925 neg 0.000
   3 mean   0.2970 std  0.1730 skew   0.26 kurt    2.12 med|x|  0.2842 absmax  0.661 neg 0.010
   4 mean   0.4380 std  0.2064 skew   0.60 kurt    2.73 med|x|  0.3775 absmax  0.932 neg 0.000
   5 mean   0.4086 std  0.1877 skew   0.15 kurt    2.76 med|x|  0.3756 absmax  0.824 neg 0.031
   6 mean   0.4599 std  0.2304 skew   1.04 kurt    4.41 med|x|  0.4120 absmax  1.227 neg 0.000
   7 mean   0.5004 std  0.2542 skew   1.29 kurt    4.64 med|x|  0.4340 absmax  1.411 neg 0.000
   8 mean   0.4541 std  0.2190 skew   1.06 kurt    4.99 med|x|  0.4024 absmax  1.295 neg 0.021
   9 mean   0.4184 std  0.2048 skew   1.18 kurt    4.67 med|x|  0.3840 absmax  1.088 neg 0.000
  10 mean   0.4395 std  0.2399 skew   1.58 kurt    5.97 med|x|  0.3437 absmax  1.425 neg 0.000
  11 mean   0.5677 std  0.2537 skew   0.95 kurt    4.90 med|x|  0.5552 absmax  1.400 neg 0.010
  12 mean   0.6271 std  0.2673 skew   1.96 kurt   11.37 med|x|  0.6122 absmax  2.060 neg 0.000
  13 mean   0.6473 std  0.2223 skew   0.24 kurt    4.24 med|x|  0.6622 absmax  1.399 neg 0.000
  14 mean   0.3908 std  0.1916 skew   0.48 kurt    4.46 med|x|  0.3965 absmax  1.177 neg 0.010
  15 mean   0.8501 std  0.2220 skew  -0.96 kurt    3.44 med|x|  0.9069 absmax
[output cut at 20000 characters]
```

</details>

### Turn 27 · model

```python
import numpy as np
from scipy import stats
from collections import defaultdict
np.set_printoptions(linewidth=250, precision=3, suppress=True)
fam = defaultdict(list)
for n in W:
    if n.startswith('blocks.'):
        parts = n.split('.'); fam['.'.join(parts[2:])].append((int(parts[1]), n))
skip = ['norm1.weight','norm1.bias','norm2.weight','norm2.bias','attn.rel_pos_h','attn.rel_pos_w','attn.rel_pos_t','attn.qkv.weight','attn.qkv.bias','attn.project.0.weight','attn.project.0.bias','attn.pool_q.pool.weight','attn.pool_q.norm_act.0.weight']
for f, lst in fam.items():
    if f in skip: continue
    print('==', f)
    for b, n in sorted(lst):
        x = W[n].astype(np.float64).ravel()
        if 'pool.weight' in f:
            x = W[n][:,0,1].astype(np.float64).ravel()
        print(f' {b:2d} m {x.mean():7.4f} s {x.std():6.4f} sk {stats.skew(x):5.2f} k {stats.kurtosis(x, fisher=False):6.2f} med {np.median(np.abs(x)):6.4f} max {np.abs(x).max():5.2f} neg {np.mean(x<0):.2f}')
```

<details><summary>Sandbox output of code run 27 (13,232 characters)</summary>

```
== attn.pool_q.norm_act.0.bias
  0 m -0.0315 s 0.2745 sk  1.55 k  17.05 med 0.0781 max  1.39 neg 0.66
  1 m -0.0208 s 0.1944 sk  0.83 k   8.25 med 0.0420 max  0.85 neg 0.61
  2 m  0.0445 s 0.2017 sk  1.70 k  20.92 med 0.0652 max  1.32 neg 0.34
  3 m -0.0033 s 0.1580 sk  3.10 k  24.15 med 0.0379 max  1.08 neg 0.52
  4 m -0.0342 s 0.1680 sk  0.19 k  16.04 med 0.0520 max  0.89 neg 0.81
  5 m  0.0022 s 0.1597 sk -2.24 k  11.98 med 0.0439 max  0.75 neg 0.36
  6 m -0.0083 s 0.0996 sk -1.39 k  20.46 med 0.0202 max  0.59 neg 0.56
  7 m  0.0381 s 0.1239 sk -1.67 k   9.03 med 0.0701 max  0.51 neg 0.22
  8 m  0.0296 s 0.1194 sk  0.32 k   9.65 med 0.0451 max  0.50 neg 0.30
  9 m  0.0362 s 0.0944 sk  1.31 k  13.48 med 0.0365 max  0.50 neg 0.25
 10 m  0.0230 s 0.0994 sk  0.02 k   8.02 med 0.0486 max  0.41 neg 0.29
 11 m -0.0032 s 0.1018 sk  0.61 k  12.60 med 0.0320 max  0.52 neg 0.57
 12 m -0.0199 s 0.0569 sk  1.14 k   5.07 med 0.0419 max  0.19 neg 0.71
 13 m -0.0293 s 0.0843 sk -1.66 k  10.04 med 0.0490 max  0.48 neg 0.59
 14 m -0.0143 s 0.1557 sk  0.63 k  11.05 med 0.0304 max  0.70 neg 0.62
 15 m  0.0074 s 0.3770 sk -0.22 k   6.33 med 0.1535 max  1.48 neg 0.50
== attn.pool_k.pool.weight
  0 m -0.0133 s 0.1553 sk -0.21 k   3.79 med 0.0960 max  0.63 neg 0.54
  1 m -0.0117 s 0.1578 sk -0.09 k   3.06 med 0.1079 max  0.57 neg 0.53
  2 m  0.0100 s 0.1695 sk  0.01 k   2.80 med 0.1175 max  0.51 neg 0.47
  3 m  0.0124 s 0.1552 sk  0.03 k   3.66 med 0.0890 max  0.51 neg 0.45
  4 m  0.0120 s 0.1559 sk -0.03 k   2.72 med 0.1151 max  0.49 neg 0.46
  5 m -0.0011 s 0.1421 sk -0.10 k   5.20 med 0.0730 max  0.62 neg 0.50
  6 m -0.0068 s 0.1401 sk  0.09 k   2.69 med 0.0984 max  0.40 neg 0.53
  7 m  0.0109 s 0.1497 sk  0.05 k   2.84 med 0.1024 max  0.51 neg 0.48
  8 m  0.0001 s 0.1399 sk -0.05 k   2.51 med 0.1021 max  0.45 neg 0.51
  9 m  0.0117 s 0.1363 sk -0.03 k   2.70 med 0.0962 max  0.39 neg 0.47
 10 m  0.0117 s 0.1426 sk -0.02 k   2.68 med 0.0997 max  0.43 neg 0.47
 11 m -0.0039 s 0.1302 sk  0.14 k   2.86 med 0.0852 max  0.40 neg 0.52
 12 m -0.0040 s 0.1337 sk  0.10 k   3.82 med 0.0786 max  0.55 neg 0.50
 13 m -0.0050 s 0.1261 sk  0.49 k   4.45 med 0.0798 max  0.56 neg 0.55
 14 m -0.0074 s 0.1325 sk  0.33 k   7.41 med 0.0692 max  0.80 neg 0.54
 15 m  0.0040 s 0.1454 sk  0.17 k   4.75 med 0.0911 max  0.75 neg 0.48
== attn.pool_k.norm_act.0.weight
  0 m  1.2949 s 1.0059 sk  1.49 k   7.03 med 1.1659 max  5.28 neg 0.03
  1 m  2.1166 s 1.2755 sk  0.35 k   2.67 med 1.9984 max  5.69 neg 0.02
  2 m  1.2381 s 0.9728 sk  0.38 k   1.89 med 0.9441 max  3.08 neg 0.08
  3 m  3.4950 s 1.3705 sk  0.31 k   3.70 med 3.5212 max  7.37 neg 0.00
  4 m  2.9677 s 1.3388 sk -0.37 k   2.41 med 3.2095 max  5.52 neg 0.02
  5 m  2.7750 s 1.1541 sk  0.13 k   3.29 med 2.8198 max  6.27 neg 0.00
  6 m  2.8886 s 1.3100 sk -0.11 k   2.41 med 2.9957 max  5.63 neg 0.02
  7 m  2.5707 s 1.0928 sk  0.65 k   4.37 med 2.6502 max  6.70 neg 0.00
  8 m  2.7617 s 1.0903 sk  0.30 k   4.15 med 2.8304 max  7.06 neg 0.00
  9 m  2.2266 s 1.0446 sk  0.61 k   3.63 med 2.0682 max  5.90 neg 0.00
 10 m  2.2004 s 0.9523 sk  0.75 k   4.17 med 2.1262 max  5.14 neg 0.01
 11 m  1.5434 s 0.8201 sk  1.38 k   5.56 med 1.4503 max  4.43 neg 0.00
 12 m  1.2274 s 0.4391 sk  1.82 k  14.21 med 1.2573 max  3.83 neg 0.00
 13 m  1.4288 s 0.4503 sk  2.49 k  17.66 med 1.4167 max  4.28 neg 0.00
 14 m  2.1309 s 1.2033 sk  1.87 k   6.46 med 1.8254 max  6.78 neg 0.01
 15 m  0.8477 s 0.1669 sk -0.28 k   3.75 med 0.8849 max  1.40 neg 0.00
== attn.pool_k.norm_act.0.bias
  0 m -0.0204 s 0.4153 sk  0.41 k   3.59 med 0.2174 max  1.12 neg 0.53
  1 m -0.4126 s 1.9891 sk -0.30 k   4.91 med 0.5725 max  5.74 neg 0.65
  2 m -0.0218 s 0.4613 sk -0.01 k   3.59 med 0.2557 max  1.33 neg 0.49
  3 m  0.0668 s 2.6417 sk  0.18 k   5.78 med 0.8164 max  9.08 neg 0.45
  4 m -0.0644 s 1.0277 sk -0.25 k  10.66 med 0.2909 max  4.81 neg 0.51
  5 m -0.0934 s 0.7934 sk  0.64 k   9.37 med 0.2211 max  3.57 neg 0.59
  6 m -0.0712 s 0.8565 sk  0.29 k   7.85 med 0.3164 max  3.21 neg 0.61
  7 m -0.0700 s 0.4616 sk  0.77 k   4.94 med 0.2587 max  1.57 neg 0.66
  8 m  0.0741 s 0.5261 sk -0.04 k   5.28 med 0.2331 max  1.93 neg 0.39
  9 m  0.0281 s 0.3472 sk  2.39 k  13.97 med 0.1403 max  2.00 neg 0.55
 10 m -0.0255 s 0.3311 sk  0.59 k   7.35 med 0.1981 max  1.51 neg 0.56
 11 m -0.1242 s 0.3456 sk  0.02 k   3.11 med 0.2072 max  0.90 neg 0.66
 12 m -0.0111 s 0.3312 sk -0.03 k   3.25 med 0.2070 max  1.00 neg 0.47
 13 m -0.3720 s 0.6580 sk -0.09 k   2.88 med 0.4668 max  1.89 neg 0.73
 14 m  0.0186 s 0.4094 sk  0.24 k   3.19 med 0.2726 max  1.37 neg 0.48
 15 m  0.0059 s 0.3762 sk -0.04 k   2.64 med 0.2736 max  0.91 neg 0.46
== attn.pool_v.pool.weight
  0 m  0.0112 s 0.1764 sk -0.23 k   4.56 med 0.1156 max  0.85 neg 0.45
  1 m -0.0054 s 0.1422 sk  0.04 k   3.72 med 0.0891 max  0.59 neg 0.52
  2 m -0.0057 s 0.1538 sk -0.06 k   3.14 med 0.1041 max  0.58 neg 0.49
  3 m  0.0025 s 0.1371 sk  0.15 k   3.24 med 0.0854 max  0.54 neg 0.52
  4 m -0.0001 s 0.1426 sk -0.14 k   3.97 med 0.0840 max  0.57 neg 0.47
  5 m  0.0016 s 0.1417 sk  0.14 k   4.00 med 0.0889 max  0.70 neg 0.50
  6 m  0.0033 s 0.1430 sk  0.12 k   4.09 med 0.0850 max  0.69 neg 0.48
  7 m  0.0051 s 0.1505 sk -0.18 k   4.30 med 0.0994 max  0.71 neg 0.49
  8 m -0.0006 s 0.1393 sk  0.43 k   4.77 med 0.0848 max  0.71 neg 0.50
  9 m  0.0143 s 0.1415 sk  0.73 k   6.11 med 0.0938 max  0.88 neg 0.47
 10 m -0.0002 s 0.1461 sk  0.11 k   4.09 med 0.0922 max  0.64 neg 0.49
 11 m -0.0186 s 0.1410 sk -0.48 k   5.02 med 0.0842 max  0.74 neg 0.56
 12 m  0.0012 s 0.1402 sk  0.63 k   5.57 med 0.0954 max  0.81 neg 0.50
 13 m -0.0029 s 0.1219 sk -0.65 k   7.14 med 0.0877 max  0.75 neg 0.52
 14 m  0.0020 s 0.1425 sk  1.08 k  11.88 med 0.0568 max  1.29 neg 0.53
 15 m -0.0004 s 0.1625 sk  0.01 k   4.14 med 0.0988 max  0.83 neg 0.47
== attn.pool_v.norm_act.0.weight
  0 m  0.9650 s 0.4704 sk  0.36 k   3.80 med 0.9179 max  2.26 neg 0.03
  1 m  0.4132 s 0.3570 sk  0.61 k   2.58 med 0.3665 max  1.39 neg 0.12
  2 m  0.5226 s 0.3634 sk  0.34 k   2.46 med 0.4804 max  1.51 neg 0.05
  3 m  0.9687 s 0.3482 sk -0.23 k   2.80 med 1.0131 max  1.73 neg 0.00
  4 m  0.6449 s 0.2842 sk -0.42 k   2.33 med 0.7082 max  1.22 neg 0.01
  5 m  0.9413 s 0.3334 sk  0.21 k   4.50 med 0.9656 max  2.03 neg 0.01
  6 m  0.8299 s 0.3177 sk -0.62 k   3.41 med 0.8600 max  1.60 neg 0.01
  7 m  1.0274 s 0.3772 sk -0.62 k   3.36 med 1.0578 max  1.72 neg 0.00
  8 m  1.1564 s 0.2962 sk -1.44 k   6.65 med 1.1913 max  1.80 neg 0.00
  9 m  1.2775 s 0.3605 sk -0.49 k   3.14 med 1.3091 max  1.94 neg 0.00
 10 m  1.3901 s 0.2937 sk -1.88 k   8.77 med 1.4499 max  2.05 neg 0.00
 11 m  1.3297 s 0.3200 sk -0.97 k   4.55 med 1.3798 max  1.95 neg 0.00
 12 m  2.0109 s 0.3455 sk -1.35 k   8.40 med 2.0241 max  2.64 neg 0.00
 13 m  2.1810 s 0.3943 sk -1.88 k   8.34 med 2.2818 max  2.66 neg 0.00
 14 m  2.0243 s 0.4011 sk -1.53 k   8.11 med 2.1035 max  2.74 neg 0.00
 15 m  1.3134 s 0.2963 sk -1.88 k   8.95 med 1.3413 max  1.73 neg 0.01
== attn.pool_v.norm_act.0.bias
  0 m  0.0216 s 0.2131 sk  0.69 k  14.88 med 0.0968 max  1.18 neg 0.43
  1 m  0.0306 s 0.1604 sk  0.49 k   5.98 med 0.0396 max  0.59 neg 0.41
  2 m -0.0096 s 0.1569 sk -1.08 k  13.53 med 0.0460 max  0.88 neg 0.55
  3 m  0.0285 s 0.1503 sk -0.23 k  11.88 med 0.0528 max  0.72 neg 0.43
  4 m  0.0284 s 0.1430 sk  0.06 k  19.44 med 0.0361 max  0.83 neg 0.28
  5 m -0.0328 s 0.1403 sk  1.52 k  11.22 med 0.0609 max  0.64 neg 0.78
  6 m -0.0041 s 0.1098 sk  0.26 k  14.62 med 0.0284 max  0.55 neg 0.56
  7 m -0.0096 s 0.1014 sk  0.67 k   7.21 med 0.0373 max  0.38 neg 0.57
  8 m -0.0052 s 0.1027 sk -0.87 k   6.54 med 0.0485 max  0.39 neg 0.50
  9 m  0.0422 s 0.1117 sk -0.92 k  13.10 med 0.0538 max  0.53 neg 0.19
 10 m -0.0547 s 0.1186 sk  2.61 k  21.01 med 0.0751 max  0.71 neg 0.85
 11 m  0.0366 s 0.0835 sk -0.93 k  11.42 med 0.0482 max  0.39 neg 0.22
 12 m  0.1338 s 0.1392 sk -8.18 k  75.81 med 0.1502 max  1.15 neg 0.02
 13 m  0.1334 s 0.1199 sk -7.35 k  65.94 med 0.1543 max  0.94 neg 0.01
 14 m  0.0001 s 0.0703 sk -0.60 k   9.72 med 0.0311 max  0.34 neg 0.54
 15 m -0.0486 s 0.0287 sk -0.30 k   3.60 med 0.0466 max  0.14 neg 0.97
== mlp.0.weight
  0 m -0.0003 s 0.0881 sk -0.04 k   4.29 med 0.0485 max  0.55 neg 0.50
  1 m -0.0193 s 0.0835 sk -0.23 k   5.01 med 0.0495 max  0.72 neg 0.59
  2 m -0.0010 s 0.0473 sk -0.48 k  15.59 med 0.0071 max  0.93 neg 0.46
  3 m -0.0127 s 0.0818 sk -0.08 k   3.86 med 0.0515 max  0.70 neg 0.56
  4 m -0.0095 s 0.0834 sk -0.03 k   3.47 med 0.0542 max  0.58 neg 0.54
  5 m -0.0069 s 0.0842 sk -0.03 k   3.24 med 0.0556 max  0.53 neg 0.53
  6 m -0.0056 s 0.0844 sk -0.03 k   3.19 med 0.0561 max  0.65 neg 0.52
  7 m -0.0040 s 0.0845 sk -0.01 k   3.18 med 0.0562 max  0.73 neg 0.52
  8 m -0.0026 s 0.0842 sk -0.02 k   3.26 med 0.0560 max  1.02 neg 0.51
  9 m -0.0022 s 0.0835 sk -0.01 k   3.11 med 0.0557 max  0.83 neg 0.51
 10 m -0.0018 s 0.0829 sk -0.02 k   3.17 med 0.0551 max  0.81 neg 0.51
 11 m -0.0014 s 0.0832 sk -0.01 k   3.12 med 0.0555 max  0.57 neg 0.51
 12 m -0.0016 s 0.0846 sk -0.01 k   3.12 med 0.0565 max  0.75 neg 0.51
 13 m -0.0018 s 0.0855 sk -0.01 k   3.11 med 0.0571 max  0.88 neg 0.51
 14 m -0.0023 s 0.0778 sk -0.02 k   3.23 med 0.0513 max  0.63 neg 0.51
 15 m -0.0055 s 0.0787 sk -0.05 k   3.16 med 0.0523 max  0.60 neg 0.52
== mlp.0.bias
  0 m -0.4617 s 0.2983 sk  0.30 k   3.57 med 0.4918 max  1.17 neg 0.98
  1 m -0.7992 s 0.3341 sk -0.61 k   3.19 med 0.7688 max  1.93 neg 1.00
  2 m -0.2052 s 0.3373 sk -1.44 k   3.79 med 0.0189 max  1.89 neg 0.99
  3 m -0.9039 s 0.4485 sk -1.43 k   4.10 med 0.7599 max  2.32 neg 1.00
  4 m -0.7592 s 0.2353 sk -1.36 k   5.71 med 0.7113 max  2.04 neg 1.00
  5 m -0.7080 s 0.1856 sk -0.49 k   4.28 med 0.6916 max  1.44 neg 1.00
  6 m -0.6909 s 0.1946 sk -0.68 k   4.86 med 0.6684 max  1.52 neg 1.00
  7 m -0.6764 s 0.1894 sk -0.36 k   6.17 med 0.6550 max  1.54 neg 1.00
  8 m -0.6570 s 0.1890 sk  0.24 k   7.49 med 0.6455 max  1.34 neg 0.99
  9 m -0.6496 s 0.1860 sk  0.46 k   9.58 med 0.6417 max  1.46 neg 1.00
 10 m -0.6470 s 0.2120 sk  1.61 k  14.66 med 0.6399 max  1.31 neg 0.99
 11 m -0.6736 s 0.2261 sk  1.32 k  13.93 med 0.6662 max  1.44 neg 0.99
 12 m -0.6783 s 0.2119 sk  0.56 k  10.68 med 0.6631 max  1.44 neg 1.00
 13 m -0.7125 s 0.2562 sk -0.68 k   7.58 med 0.6669 max  1.98 neg 1.00
 14 m -0.8031 s 0.2909 sk -0.57 k   2.42 med 0.7108 max  1.61 neg 1.00
 15 m -0.9219 s 0.3506 sk  0.19 k   2.01 med 0.9363 max  1.67 neg 1.00
== mlp.3.weight
  0 m -0.0002 s 0.0947 sk -0.05 k   4.89 med 0.0489 max  0.64 neg 0.50
  1 m  0.0002 s 0.0788 sk  0.11 k   5.12 med 0.0481 max  1.11 neg 0.50
  2 m  0.0000 s 0.0527 sk -0.09 k  43.13 med 0.0062 max  1.50 neg 0.50
  3 m  0.0001 s 0.0731 sk  0.06 k   4.12 med 0.0472 max  1.06 neg 0.50
  4 m -0.0000 s 0.0770 sk -0.01 k   5.04 med 0.0500 max  1.54 neg 0.50
  5 m -0.0001 s 0.0821 sk -0.04 k   9.98 med 0.0535 max  2.64 neg 0.50
  6 m -0.0000 s 0.0869 sk  0.28 k  15.44 med 0.0569 max  2.96 neg 0.50
  7 m -0.0001 s 0.0911 sk  0.29 k  18.11 med 0.0592 max  2.86 neg 0.50
  8 m -0.0001 s 0.0948 sk  0.12 k  13.74 med 0.0619 max  2.88 neg 0.50
  9 m -0.0002 s 0.0983 sk -0.09 k  10.84 med 0.0640 max  2.85 neg 0.50
 10 m -0.0002 s 0.1037 sk  0.06 k   7.00 med 0.0674 max  2.43 neg 0.50
 11 m -0.0001 s 0.1056 sk -0.03 k   7.53 med 0.0689 max  2.47 neg 0.50
 12 m -0.0002 s 0.1062 sk -0.42 k  11.40 med 0.0690 max  2.81 neg 0.50
 13 m -0.0003 s 0.1037 sk -0.54 k  14.77 med 0.0677 max  2.81 neg 0.50
 14 m -0.0001 s 0.0893 sk  0.04 k   3.55 med 0.0594 max  1.25 neg 0.50
 15 m  0.0000 s 0.0915 sk  0.07 k   3.65 med 0.0608 max  1.29 neg 0.50
== mlp.3.bias
  0 m -0.0117 s 0.8359 sk  0.05 k   2.21 med 0.6081 max  1.73 neg 0.49
  1 m  0.0033 s 0.4653 sk -6.68 k  78.17 med 0.1522 max  5.13 neg 0.49
  2 m -0.0094 s 0.4973 sk -9.29 k 114.23 med 0.1465 max  6.06 neg 0.49
  3 m  0.0068 s 0.3226 sk  6.32 k  70.12 med 0.1389 max  3.71 neg 0.52
  4 m  0.0061 s 0.2687 sk  8.20 k 114.01 med 0.1043 max  3.86 neg 0.54
  5 m  0.0058 s 0.2348 sk  8.59 k 124.84 med 0.0960 max  3.47 neg 0.53
  6 m  0.0057 s 0.2557 sk 10.30 k 157.22 med 0.0869 max  4.00 neg 0.54
  7 m  0.0074 s 0.2703 sk 11.36 k 179.79 med 0.0800 max  4.37 neg 0.51
  8 m  0.0081 s 0.2617 sk 10.90 k 170.54 med 0.0836 max  4.18 neg 0.53
  9 m  0.0091 s 0.2607 sk 10.79 k 167.52 med 0.0831 max  4.14 neg 0.55
 10 m  0.0139 s 0.3427 sk 11.34 k 180.09 med 0.1121 max  5.56 neg 0.52
 11 m  0.0137 s 0.3719 sk 11.12 k 176.49 med 0.1306 max  6.00 neg 0.52
 12 m  0.0143 s 0.3993 sk 11.15 k 176.01 med 0.1263 max  6.44 neg 0.53
 13 m  0.0072 s 0.2735 sk  2.55 k  25.06 med 0.1289 max  2.61 neg 0.52
 14 m  0.0153 s 0.3664 sk -19.87 k 494.99 med 0.1033 max  9.08 neg 0.43
 15 m  0.0234 s 0.3313 sk -22.05 k 567.20 med 0.0844 max  8.49 neg 0.39
== project.weight
  1 m -0.0000 s 0.0778 sk -0.01 k   3.66 med 0.0491 max  0.52 neg 0.50
  3 m -0.0008 s 0.0710 sk  0.10 k   4.15 med 0.0444 max  0.65 neg 0.51
 14 m -0.0004 s 0.0781 sk -0.00 k   4.42 med 0.0515 max  0.98 neg 0.50
== project.bias
  1 m  0.0033 s 0.3383 sk -3.05 k  28.73 med 0.1523 max  2.86 neg 0.45
  3 m -0.0081 s 0.3437 sk  3.33 k  34.70 med 0.1522 max  3.42 neg 0.53
 14 m  0.0215 s 0.4553 sk -11.29 k 246.74 med 0.1700 max  9.46 neg 0.48
```

</details>

### Turn 28 · model

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
for dim in [96, 192, 384, 768]:
    names = [n for n in W if W[n].shape == (dim,) and 'pool_' not in n and 'class_token' not in n and 'conv_proj' not in n]
    if dim == 96: names = [n for n in W if W[n].shape == (96,) and 'pool_' not in n]
    X = np.array([np.clip(W[n], -1.0, 3.0) if 'weight' in n else np.clip(W[n], -1.5, 1.5) for n in names], dtype=np.float64)
    # rank transform for robustness
    from scipy.stats import rankdata
    R = np.array([rankdata(x) for x in X])
    C = np.corrcoef(R); np.fill_diagonal(C, 0)
    print('=== dim', dim)
    for i, n in enumerate(names):
        o = np.argsort(-np.abs(C[i]))[:3]
        print(f'{n:35s} -> ' + ', '.join(f'{names[j]} ({C[i,j]:.2f})' for j in o))
```

<details><summary>Sandbox output of code run 28 (13,591 characters)</summary>

```
=== dim 96
conv_proj.bias                      -> blocks.0.norm1.bias (-0.95), blocks.0.norm2.bias (-0.76), blocks.0.attn.project.0.bias (0.67)
pos_encoding.class_token            -> blocks.0.attn.project.0.bias (0.30), conv_proj.bias (-0.17), blocks.0.norm1.bias (0.14)
blocks.0.norm1.weight               -> blocks.1.norm1.weight (0.81), blocks.0.norm2.weight (0.63), blocks.0.norm1.bias (0.21)
blocks.0.norm1.bias                 -> conv_proj.bias (-0.95), blocks.0.norm2.bias (0.73), blocks.0.attn.project.0.bias (-0.65)
blocks.0.norm2.weight               -> blocks.1.norm1.weight (0.70), blocks.0.norm1.weight (0.63), blocks.0.norm2.bias (0.18)
blocks.0.norm2.bias                 -> conv_proj.bias (-0.76), blocks.0.norm1.bias (0.73), blocks.0.attn.project.0.bias (-0.72)
blocks.0.attn.project.0.bias        -> blocks.0.norm2.bias (-0.72), conv_proj.bias (0.67), blocks.0.norm1.bias (-0.65)
blocks.0.mlp.3.bias                 -> blocks.1.norm1.bias (-0.53), blocks.0.attn.project.0.bias (-0.29), blocks.0.norm1.bias (0.29)
blocks.1.norm1.weight               -> blocks.0.norm1.weight (0.81), blocks.0.norm2.weight (0.70), blocks.0.norm1.bias (0.20)
blocks.1.norm1.bias                 -> blocks.0.norm2.bias (0.66), conv_proj.bias (-0.58), blocks.0.norm1.bias (0.54)
=== dim 192
blocks.1.norm2.weight               -> blocks.2.norm1.weight (0.56), blocks.2.norm2.weight (0.42), blocks.1.project.bias (0.35)
blocks.1.norm2.bias                 -> blocks.2.norm1.bias (0.83), blocks.2.norm2.bias (0.66), blocks.3.norm1.bias (0.60)
blocks.1.attn.project.0.bias        -> blocks.2.attn.project.0.bias (0.27), blocks.1.norm2.weight (0.27), blocks.2.norm1.weight (0.24)
blocks.1.mlp.3.bias                 -> blocks.3.norm1.bias (-0.47), blocks.2.norm2.bias (-0.40), blocks.2.norm1.bias (-0.33)
blocks.1.project.bias               -> blocks.2.norm1.bias (-0.42), blocks.1.norm2.weight (0.35), blocks.1.norm2.bias (-0.34)
blocks.2.norm1.weight               -> blocks.2.norm2.weight (0.74), blocks.1.norm2.weight (0.56), blocks.2.norm1.bias (0.48)
blocks.2.norm1.bias                 -> blocks.1.norm2.bias (0.83), blocks.2.norm2.bias (0.79), blocks.3.norm1.bias (0.75)
blocks.2.norm2.weight               -> blocks.2.norm1.weight (0.74), blocks.1.norm2.bias (0.48), blocks.2.norm1.bias (0.47)
blocks.2.norm2.bias                 -> blocks.3.norm1.bias (0.95), blocks.2.norm1.bias (0.79), blocks.1.norm2.bias (0.66)
blocks.2.attn.project.0.bias        -> blocks.3.norm1.bias (-0.37), blocks.2.norm2.bias (-0.34), blocks.1.norm2.weight (0.29)
blocks.2.mlp.3.bias                 -> blocks.3.norm1.bias (-0.34), blocks.1.mlp.3.bias (0.29), blocks.2.norm2.bias (-0.25)
blocks.3.norm1.weight               -> blocks.2.norm1.bias (0.42), blocks.1.norm2.bias (0.41), blocks.2.norm1.weight (0.34)
blocks.3.norm1.bias                 -> blocks.2.norm2.bias (0.95), blocks.2.norm1.bias (0.75), blocks.1.norm2.bias (0.60)
=== dim 384
blocks.0.mlp.0.bias                 -> blocks.11.norm1.weight (-0.15), blocks.3.norm2.weight (-0.14), blocks.4.norm2.weight (-0.13)
blocks.3.norm2.weight               -> blocks.4.norm2.weight (0.74), blocks.4.norm1.weight (0.61), blocks.5.norm2.weight (0.37)
blocks.3.norm2.bias                 -> blocks.4.norm2.bias (0.67), blocks.4.norm1.bias (0.54), blocks.5.norm2.bias (0.53)
blocks.3.attn.project.0.bias        -> blocks.4.norm1.bias (-0.41), blocks.5.norm1.bias (-0.37), blocks.6.norm1.bias (-0.36)
blocks.3.mlp.3.bias                 -> blocks.4.mlp.3.bias (0.71), blocks.5.mlp.3.bias (0.54), blocks.6.mlp.3.bias (0.46)
blocks.3.project.bias               -> blocks.3.norm2.weight (0.33), blocks.4.norm1.bias (-0.31), blocks.4.norm2.weight (0.30)
blocks.4.norm1.weight               -> blocks.5.norm1.weight (0.71), blocks.6.norm1.weight (0.69), blocks.3.norm2.weight (0.61)
blocks.4.norm1.bias                 -> blocks.5.norm1.bias (0.82), blocks.6.norm1.bias (0.70), blocks.7.norm1.bias (0.55)
blocks.4.norm2.weight               -> blocks.3.norm2.weight (0.74), blocks.5.norm2.weight (0.66), blocks.4.norm1.weight (0.55)
blocks.4.norm2.bias                 -> blocks.5.norm2.bias (0.88), blocks.6.norm2.bias (0.79), blocks.7.norm2.bias (0.69)
blocks.4.attn.project.0.bias        -> blocks.5.attn.project.0.bias (0.58), blocks.6.attn.project.0.bias (0.38), blocks.7.attn.project.0.bias (0.36)
blocks.4.mlp.3.bias                 -> blocks.5.mlp.3.bias (0.76), blocks.3.mlp.3.bias (0.71), blocks.6.mlp.3.bias (0.64)
blocks.5.norm1.weight               -> blocks.6.norm1.weight (0.83), blocks.7.norm1.weight (0.72), blocks.4.norm1.weight (0.71)
blocks.5.norm1.bias                 -> blocks.6.norm1.bias (0.89), blocks.4.norm1.bias (0.82), blocks.7.norm1.bias (0.76)
blocks.5.norm2.weight               -> blocks.6.norm2.weight (0.79), blocks.4.norm2.weight (0.66), blocks.7.norm2.weight (0.65)
blocks.5.norm2.bias                 -> blocks.6.norm2.bias (0.92), blocks.4.norm2.bias (0.88), blocks.7.norm2.bias (0.84)
blocks.5.attn.project.0.bias        -> blocks.6.attn.project.0.bias (0.65), blocks.7.attn.project.0.bias (0.59), blocks.4.attn.project.0.bias (0.58)
blocks.5.mlp.3.bias                 -> blocks.4.mlp.3.bias (0.76), blocks.6.mlp.3.bias (0.75), blocks.7.mlp.3.bias (0.60)
blocks.6.norm1.weight               -> blocks.7.norm1.weight (0.85), blocks.5.norm1.weight (0.83), blocks.8.norm1.weight (0.80)
blocks.6.norm1.bias                 -> blocks.5.norm1.bias (0.89), blocks.7.norm1.bias (0.86), blocks.8.norm1.bias (0.74)
blocks.6.norm2.weight               -> blocks.7.norm2.weight (0.81), blocks.5.norm2.weight (0.79), blocks.8.norm2.weight (0.69)
blocks.6.norm2.bias                 -> blocks.5.norm2.bias (0.92), blocks.7.norm2.bias (0.91), blocks.8.norm2.bias (0.83)
blocks.6.attn.project.0.bias        -> blocks.7.attn.project.0.bias (0.73), blocks.5.attn.project.0.bias (0.65), blocks.8.attn.project.0.bias (0.50)
blocks.6.mlp.3.bias                 -> blocks.5.mlp.3.bias (0.75), blocks.7.mlp.3.bias (0.74), blocks.4.mlp.3.bias (0.64)
blocks.7.norm1.weight               -> blocks.8.norm1.weight (0.89), blocks.6.norm1.weight (0.85), blocks.9.norm1.weight (0.83)
blocks.7.norm1.bias                 -> blocks.8.norm1.bias (0.89), blocks.6.norm1.bias (0.86), blocks.9.norm1.bias (0.80)
blocks.7.norm2.weight               -> blocks.6.norm2.weight (0.81), blocks.8.norm2.weight (0.80), blocks.9.norm2.weight (0.72)
blocks.7.norm2.bias                 -> blocks.8.norm2.bias (0.93), blocks.6.norm2.bias (0.91), blocks.9.norm2.bias (0.86)
blocks.7.attn.project.0.bias        -> blocks.6.attn.project.0.bias (0.73), blocks.8.attn.project.0.bias (0.68), blocks.5.attn.project.0.bias (0.59)
blocks.7.mlp.3.bias                 -> blocks.6.mlp.3.bias (0.74), blocks.8.mlp.3.bias (0.69), blocks.5.mlp.3.bias (0.60)
blocks.8.norm1.weight               -> blocks.7.norm1.weight (0.89), blocks.9.norm1.weight (0.87), blocks.6.norm1.weight (0.80)
blocks.8.norm1.bias                 -> blocks.9.norm1.bias (0.92), blocks.7.norm1.bias (0.89), blocks.10.norm1.bias (0.84)
blocks.8.norm2.weight               -> blocks.9.norm2.weight (0.84), blocks.7.norm2.weight (0.80), blocks.10.norm2.weight (0.79)
blocks.8.norm2.bias                 -> blocks.7.norm2.bias (0.93), blocks.9.norm2.bias (0.91), blocks.10.norm2.bias (0.88)
blocks.8.attn.project.0.bias        -> blocks.9.attn.project.0.bias (0.78), blocks.10.attn.project.0.bias (0.71), blocks.7.attn.project.0.bias (0.68)
blocks.8.mlp.3.bias                 -> blocks.9.mlp.3.bias (0.73), blocks.7.mlp.3.bias (0.69), blocks.10.mlp.3.bias (0.54)
blocks.9.norm1.weight               -> blocks.8.norm1.weight (0.87), blocks.10.norm1.weight (0.86), blocks.7.norm1.weight (0.83)
blocks.9.norm1.bias                 -> blocks.8.norm1.bias (0.92), blocks.10.norm1.bias (0.91), blocks.11.norm1.bias (0.86)
blocks.9.norm2.weight               -> blocks.10.norm2.weight (0.87), blocks.8.norm2.weight (0.84), blocks.11.norm2.weight (0.80)
blocks.9.norm2.bias                 -> blocks.10.norm2.bias (0.92), blocks.8.norm2.bias (0.91), blocks.7.norm2.bias (0.86)
blocks.9.attn.project.0.bias        -> blocks.8.attn.project.0.bias (0.78), blocks.10.attn.project.0.bias (0.77), blocks.7.attn.project.0.bias (0.57)
blocks.9.mlp.3.bias                 -> blocks.8.mlp.3.bias (0.73), blocks.10.mlp.3.bias (0.69), blocks.11.mlp.3.bias (0.59)
blocks.10.norm1.weight              -> blocks.9.norm1.weight (0.86), blocks.11.norm1.weight (0.82), blocks.8.norm1.weight (0.79)
blocks.10.norm1.bias                -> blocks.11.norm1.bias (0.92), blocks.9.norm1.bias (0.91), blocks.12.norm1.bias (0.87)
blocks.10.norm2.weight              -> blocks.9.norm2.weight (0.87), blocks.11.norm2.weight (0.87), blocks.12.norm2.weight (0.80)
blocks.10.norm2.bias                -> blocks.9.norm2.bias (0.92), blocks.11.norm2.bias (0.91), blocks.8.norm2.bias (0.88)
blocks.10.attn.project.0.bias       -> blocks.9.attn.project.0.bias (0.77), blocks.8.attn.project.0.bias (0.71), blocks.11.attn.project.0.bias (0.53)
blocks.10.mlp.3.bias                -> blocks.11.mlp.3.bias (0.82), blocks.12.mlp.3.bias (0.73), blocks.9.mlp.3.bias (0.69)
blocks.11.norm1.weight              -> blocks.10.norm1.weight (0.82), blocks.9.norm1.weight (0.82), blocks.12.norm1.weight (0.75)
blocks.11.norm1.bias                -> blocks.12.norm1.bias (0.94), blocks.10.norm1.bias (0.92), blocks.13.norm1.bias (0.90)
blocks.11.norm2.weight              -> blocks.10.norm2.weight (0.87), blocks.12.norm2.weight (0.85), blocks.9.norm2.weight (0.80)
blocks.11.norm2.bias                -> blocks.10.norm2.bias (0.91), blocks.12.norm2.bias (0.90), blocks.9.norm2.bias (0.84)
blocks.11.attn.project.0.bias       -> blocks.10.attn.project.0.bias (0.53), blocks.9.attn.project.0.bias (0.52), blocks.8.attn.project.0.bias (0.43)
blocks.11.mlp.3.bias                -> blocks.12.mlp.3.bias (0.85), blocks.10.mlp.3.bias (0.82), blocks.9.mlp.3.bias (0.59)
blocks.12.norm1.weight              -> blocks.13.norm1.weight (0.77), blocks.11.norm1.weight (0.75), blocks.14.norm1.weight (0.67)
blocks.12.norm1.bias                -> blocks.13.norm1.bias (0.96), blocks.11.norm1.bias (0.94), blocks.14.norm1.bias (0.90)
blocks.12.norm2.weight              -> blocks.11.norm2.weight (0.85), blocks.13.norm2.weight (0.82), blocks.10.norm2.weight (0.80)
blocks.12.norm2.bias                -> blocks.13.norm2.bias (0.91), blocks.11.norm2.bias (0.90), blocks.10.norm2.bias (0.83)
blocks.12.attn.project.0.bias       -> blocks.13.attn.project.0.bias (0.61), blocks.11.attn.project.0.bias (0.38), blocks.14.norm1.bias (-0.31)
blocks.12.mlp.3.bias                -> blocks.11.mlp.3.bias (0.85), blocks.10.mlp.3.bias (0.73), blocks.14.norm1.bias (-0.55)
blocks.13.norm1.weight              -> blocks.12.norm1.weight (0.77), blocks.11.norm1.weight (0.75), blocks.14.norm1.weight (0.67)
blocks.13.norm1.bias                -> blocks.12.norm1.bias (0.96), blocks.14.norm1.bias (0.95), blocks.11.norm1.bias (0.90)
blocks.13.norm2.weight              -> blocks.12.norm2.weight (0.82), blocks.11.norm2.weight (0.75), blocks.10.norm2.weight (0.66)
blocks.13.norm2.bias                -> blocks.12.norm2.bias (0.91), blocks.11.norm2.bias (0.83), blocks.10.norm2.bias (0.76)
blocks.13.attn.project.0.bias       -> blocks.12.attn.project.0.bias (0.61), blocks.14.norm1.bias (-0.41), blocks.12.mlp.3.bias (0.37)
blocks.13.mlp.3.bias                -> blocks.12.mlp.3.bias (0.55), blocks.10.norm2.bias (-0.54), blocks.11.norm2.bias (-0.54)
blocks.14.norm1.weight              -> blocks.12.norm1.weight (0.67), blocks.13.norm1.weight (0.67), blocks.11.norm1.weight (0.61)
blocks.14.norm1.bias                -> blocks.13.norm1.bias (0.95), blocks.12.norm1.bias (0.90), blocks.11.norm1.bias (0.83)
=== dim 768
blocks.1.mlp.0.bias                 -> blocks.15.norm2.weight (-0.10), blocks.14.norm2.weight (-0.09), norm.weight (-0.08)
blocks.2.mlp.0.bias                 -> blocks.15.norm2.bias (-0.11), blocks.15.norm2.weight (-0.06), blocks.1.mlp.0.bias (0.05)
blocks.14.norm2.weight              -> blocks.15.norm2.weight (0.90), norm.weight (0.54), blocks.15.norm1.weight (0.39)
blocks.14.norm2.bias                -> blocks.15.norm2.bias (0.57), blocks.15.mlp.3.bias (-0.21), blocks.14.project.bias (0.21)
blocks.14.attn.project.0.bias       -> norm.bias (-0.72), blocks.15.attn.project.0.bias (0.59), blocks.15.norm1.bias (-0.56)
blocks.14.mlp.3.bias                -> blocks.15.mlp.3.bias (0.51), norm.bias (-0.41), blocks.14.attn.project.0.bias (0.29)
blocks.14.project.bias              -> blocks.15.norm1.bias (-0.75), norm.bias (-0.71), blocks.14.attn.project.0.bias (0.48)
blocks.15.norm1.weight              -> norm.weight (0.43), blocks.14.norm2.weight (0.39), blocks.15.norm2.weight (0.35)
blocks.15.norm1.bias                -> blocks.14.project.bias (-0.75), norm.bias (0.65), blocks.14.attn.project.0.bias (-0.56)
blocks.15.norm2.weight              -> blocks.14.norm2.weight (0.90), norm.weight (0.55), blocks.15.norm1.weight (0.35)
blocks.15.norm2.bias                -> blocks.14.norm2.bias (0.57), blocks.15.norm1.bias (0.34), blocks.15.mlp.3.bias (-0.23)
blocks.15.attn.project.0.bias       -> blocks.14.attn.project.0.bias (0.59), norm.bias (-0.53), blocks.15.mlp.3.bias (0.32)
blocks.15.mlp.3.bias                -> blocks.14.mlp.3.bias (0.51), norm.bias (-0.42), blocks.14.attn.project.0.bias (0.41)
norm.weight                         -> blocks.15.norm2.weight (0.55), blocks.14.norm2.weight (0.54), blocks.15.norm1.weight (0.43)
norm.bias                           -> blocks.14.attn.project.0.bias (-0.72), blocks.14.project.bias (-0.71), blocks.15.norm1.bias (0.65)
```

</details>

### Harness

The investigation is over. Reply now with your diagnosis and your repair in a ```repair block.

### Turn 29 · model

**Diagnosis**

The damage is in every `Conv3d` kernel, not in one block: `conv_proj.weight` and all 48 `blocks.*.attn.pool_{q,k,v}.pool.weight` tensors have their two outer temporal slices (t=0 and t=2) exactly zero, with everything sitting in the centre slice.

Why I think this is the bug and not how the model was trained:

- **The dead kernel gives it away.** `blocks.15.attn.pool_q.pool.weight` never receives gradient (only the class token is read after block 15), so it is just decayed initialisation. Its centre slice is not uniformly distributed, as a single decayed Kaiming-uniform slice would be: kurtosis is 2.45 and the maximum is 2.76σ, where a uniform distribution cannot exceed 1.73σ. It fits the sum of three independent uniforms instead.
- **The scale matches too.** The dead relative-position tables give a decay factor of about 5.2e-4 (std 1.03e-5 against the 0.02 init). A fan-in-27 Kaiming-uniform kernel decayed by that factor and summed over three slices should have std 9.95e-5; the observed value is 1.004e-4.
- **So the kernels were genuinely 3D** and were collapsed after training by summing over time into the centre tap. That keeps the response to a static clip but removes all local temporal mixing, which fits a loss on motion-dependent tasks such as ejection fraction.

Nothing else looked wrong. I checked the q/k/v row alignment, projection and MLP hidden-unit pairings, residual-stream channel profiles across blocks, LayerNorm and bias families, the unused relative-position rows, and looked for duplicates, quantisation and non-finite values. Two things looked odd but I judged them natural and left them alone: block 2's MLP has many near-dead units, and block 13's `mlp.3.bias` is smaller on the two dominant channels than the trend predicts.

**Repair**

The collapse cannot be undone exactly: only the temporal sum of each kernel element survives. I redistribute each sum over the three taps as (¼, ½, ¼). This preserves the sum exactly, so static responses are unchanged. The split itself is a judgement call rather than something measured:

- the spatial profiles of these same kernels are centre-heavy along stride-1 axes, which argues against a flat ⅓ split;
- the fact that the collapse hurt at all argues against leaving everything in the centre;
- for the stride-2 `conv_proj`, this split gives every input frame equal total weight.

The function only touches 5-D kernels whose outer temporal slices are exactly zero. I did not get to run it on `W` before the session ended, so it is untested.

```repair
import numpy as np

def repair_weights(W):
    out = {}
    for name, arr in W.items():
        a = arr
        if (isinstance(a, np.ndarray) and a.ndim == 5 and a.shape[2] == 3
                and (name == 'conv_proj.weight' or name.endswith('pool.weight'))):
            outer_zero = (not np.any(a[:, :, 0])) and (not np.any(a[:, :, 2]))
            if outer_zero:
                c = a[:, :, 1].astype(np.float64)
                new = np.empty(a.shape, dtype=np.float64)
                new[:, :, 0] = 0.25 * c
                new[:, :, 1] = 0.5 * c
                new[:, :, 2] = 0.25 * c
                new = new.astype(a.dtype)
                if np.all(np.isfinite(new)):
                    a = new
        out[name] = a
    return out
```

## Final answer

**Diagnosis**

The damage is in every `Conv3d` kernel, not in one block: `conv_proj.weight` and all 48 `blocks.*.attn.pool_{q,k,v}.pool.weight` tensors have their two outer temporal slices (t=0 and t=2) exactly zero, with everything sitting in the centre slice.

Why I think this is the bug and not how the model was trained:

- **The dead kernel gives it away.** `blocks.15.attn.pool_q.pool.weight` never receives gradient (only the class token is read after block 15), so it is just decayed initialisation. Its centre slice is not uniformly distributed, as a single decayed Kaiming-uniform slice would be: kurtosis is 2.45 and the maximum is 2.76σ, where a uniform distribution cannot exceed 1.73σ. It fits the sum of three independent uniforms instead.
- **The scale matches too.** The dead relative-position tables give a decay factor of about 5.2e-4 (std 1.03e-5 against the 0.02 init). A fan-in-27 Kaiming-uniform kernel decayed by that factor and summed over three slices should have std 9.95e-5; the observed value is 1.004e-4.
- **So the kernels were genuinely 3D** and were collapsed after training by summing over time into the centre tap. That keeps the response to a static clip but removes all local temporal mixing, which fits a loss on motion-dependent tasks such as ejection fraction.

Nothing else looked wrong. I checked the q/k/v row alignment, projection and MLP hidden-unit pairings, residual-stream channel profiles across blocks, LayerNorm and bias families, the unused relative-position rows, and looked for duplicates, quantisation and non-finite values. Two things looked odd but I judged them natural and left them alone: block 2's MLP has many near-dead units, and block 13's `mlp.3.bias` is smaller on the two dominant channels than the trend predicts.

**Repair**

The collapse cannot be undone exactly: only the temporal sum of each kernel element survives. I redistribute each sum over the three taps as (¼, ½, ¼). This preserves the sum exactly, so static responses are unchanged. The split itself is a judgement call rather than something measured:

- the spatial profiles of these same kernels are centre-heavy along stride-1 axes, which argues against a flat ⅓ split;
- the fact that the collapse hurt at all argues against leaving everything in the centre;
- for the stride-2 `conv_proj`, this split gives every input frame equal total weight.

The function only touches 5-D kernels whose outer temporal slices are exactly zero. I did not get to run it on `W` before the session ended, so it is untested.

```repair
import numpy as np

def repair_weights(W):
    out = {}
    for name, arr in W.items():
        a = arr
        if (isinstance(a, np.ndarray) and a.ndim == 5 and a.shape[2] == 3
                and (name == 'conv_proj.weight' or name.endswith('pool.weight'))):
            outer_zero = (not np.any(a[:, :, 0])) and (not np.any(a[:, :, 2]))
            if outer_zero:
                c = a[:, :, 1].astype(np.float64)
                new = np.empty(a.shape, dtype=np.float64)
                new[:, :, 0] = 0.25 * c
                new[:, :, 1] = 0.5 * c
                new[:, :, 2] = 0.25 * c
                new = new.astype(a.dtype)
                if np.all(np.isfinite(new)):
                    a = new
        out[name] = a
    return out
```

## Repair submitted

```python
import numpy as np

def repair_weights(W):
    out = {}
    for name, arr in W.items():
        a = arr
        if (isinstance(a, np.ndarray) and a.ndim == 5 and a.shape[2] == 3
                and (name == 'conv_proj.weight' or name.endswith('pool.weight'))):
            outer_zero = (not np.any(a[:, :, 0])) and (not np.any(a[:, :, 2]))
            if outer_zero:
                c = a[:, :, 1].astype(np.float64)
                new = np.empty(a.shape, dtype=np.float64)
                new[:, :, 0] = 0.25 * c
                new[:, :, 1] = 0.5 * c
                new[:, :, 2] = 0.25 * c
                new = new.astype(a.dtype)
                if np.all(np.isfinite(new)):
                    a = new
        out[name] = a
    return out
```
